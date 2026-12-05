# SPDX-License-Identifier: MIT
"""Two-rank dense row-shard GEMM -> AllGather specialization for registered symmetric peer memory."""

from dataclasses import replace

from ..core.ir import BF16, I32, I64, IRBuilder, Op, PtrType


def example_spec():
    from ..instances.common.gemm_universal import (
        DataSpec,
        TileSpec,
        TraitSpec,
        UniversalGemmSpec,
    )

    return UniversalGemmSpec(
        name="dist_reference",
        wave_size=64,
        batched=False,
        tile=TileSpec(
            tile_m=64,
            tile_n=64,
            tile_k=16,
            warp_m=2,
            warp_n=2,
            warp_k=1,
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=16,
        ),
        trait=TraitSpec(pipeline="mem", epilogue="default", split_k=1),
        data=DataSpec(dtype_a="bf16", dtype_b="bf16", dtype_c="bf16", dtype_acc="fp32"),
    )


def lower_peer_gather(graph, spec, *, ranks, arch, same_lsa_team):
    """Return (reference, fused producer, acquire/consume worker), or None to keep the reference."""
    from ..instances.common.gemm_universal import build_universal_gemm

    ops = graph.topological_ops()
    if ranks != 2 or arch != "gfx942" or not same_lsa_team or len(ops) != 2:
        return None
    gemm, gather = ops
    if (
        gemm.kind != "matmul"
        or gather.kind != "all_gather"
        or any(op.side_effects for op in ops)
        or gemm.attrs
        or dict(gather.attrs) != {"axis": 0, "placement": "rank_rows"}
        or set(gemm.inputs) != set(graph.inputs)
        or len(gemm.inputs) != 2
        or len(gemm.outputs) != 1
        or gather.inputs != gemm.outputs
        or len(gather.outputs) != 1
        or graph.outputs != gather.outputs
        or replace(spec, name="dist_reference") != example_spec()
    ):
        return None
    a, b = (graph.tensors[k] for k in gemm.inputs)
    c, y = (graph.tensors[k] for k in (gemm.outputs[0], gather.outputs[0]))
    # B uses the builder's RCR physical [N,K] storage.
    if (
        any(
            v.dtype != "bf16" or v.layout != "contiguous" or v.strides
            for v in (a, b, c, y)
        )
        or any(v.shape != (64, 64) for v in (a, b, c))
        or y.shape != (128, 64)
    ):
        return None
    ref = build_universal_gemm(spec, arch)
    pub = build_universal_gemm(replace(spec, name="dist_peer_gather"), arch)
    prologue = IRBuilder("registered_addresses", capture_loc=False)
    window = prologue.param("window", I64)
    peer = prologue.param("lsa_peer", I32)
    out_offset = prologue.param("peer_output_offset", I64)
    flag_offset = prologue.param("peer_flags_offset", I64)
    epoch = prologue.param("epoch", I32)
    other_c = prologue.comm_peer_ptr(window, peer, out_offset, BF16)
    ready = prologue.comm_peer_ptr(window, peer, flag_offset, I32)
    stored = 0

    def duplicate_stores(region):
        nonlocal stored
        rewritten = []
        for op in region.ops:
            for child in op.regions:
                if not duplicate_stores(child):
                    return False
            rewritten.append(op)
            if any(v.name == "%C" for v in op.operands):
                if (
                    op.name != "memref.global_store_typed"
                    or op.operands[0].name != "%C"
                ):
                    return False
                rewritten.append(
                    Op(op.name, [other_c, *op.operands[1:]], attrs=dict(op.attrs))
                )
                stored += 1
        region.ops[:] = rewritten
        return True

    if not duplicate_stores(pub.body) or not stored:
        return None
    writer = next(
        op.result
        for op in pub.body.ops
        if op.name == "gpu.thread_id" and op.attrs["axis"] == "x"
    )
    for param in prologue.kernel.params:
        param.declared_before = tuple(pub.params)
        pub.params.append(param)
    pub.body.ops[:0] = prologue.kernel.body.ops
    suffix = IRBuilder("publish", capture_loc=False)
    suffix.global_flag_store(ready, writer, epoch, scope="system", ordering="release")
    pub.body.ops.extend(suffix.kernel.body.ops)

    # Simple independent reader. Each lane acquires every writer before reading
    # arbitrary payload locations, avoiding cross-wave assumptions.
    reader = IRBuilder("dist_acquire_tile", capture_loc=False)
    flags = reader.param("flags", PtrType(I32, "global"))
    data = reader.param("data", PtrType(BF16, "global"))
    result = reader.param("result", PtrType(BF16, "global"))
    needed = reader.param("epoch", I32)
    tid = reader.thread_id_x()
    with reader.scf_for(
        reader.const_i32(0), reader.const_i32(256), reader.const_i32(1)
    ) as idx:
        reader.global_flag_wait_eq(flags, idx, needed, scope="system")
    for part in range(16):
        idx = reader.add(tid, reader.const_i32(256 * part))
        reader.global_store(
            result, idx, reader.global_load(data, idx, BF16, align=2), align=2
        )
    reader.ret()
    return ref, pub, reader.kernel
