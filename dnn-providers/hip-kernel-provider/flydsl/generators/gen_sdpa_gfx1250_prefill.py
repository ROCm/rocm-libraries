# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Compile the exact AITER gfx1250 m32x8 prefill cohort offline with FlyDSL."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import _gfx1250_env as env
from ._codeobject import GeneratorError, arg_records, describe
from ._extract_hsaco import hsaco_from_compiled
from ._gfx1250_codeobject import verify_launch, verify_target
from ._gfx1250_parallel import compile_all
from ._instances import Instance, instances_for
from ._manifest import refresh_source_md, sha256, write_op_manifest

OP = "sdpa_gfx1250_prefill"

# The canonical AIW58 ABI: native dispatch uses the same ordered slots.
_PARAMS = (
    ("Q", "ptr"),
    ("K", "ptr"),
    ("V", "ptr"),
    ("B", "ptr"),
    ("O", "ptr"),
    ("LSE", "ptr"),
    ("seqinfo_q0", "ptr"),
    ("seqinfo_q1", "ptr"),
    ("seqinfo_k0", "ptr"),
    ("seqinfo_k1", "ptr"),
    ("varlen_bits", "i32"),
    ("num_seqlens", "i32"),
    ("max_seqlen_q", "i32"),
    ("max_seqlen_k", "i32"),
    ("window_left", "i32"),
    ("window_right", "i32"),
    ("philox_seed_ptr", "ptr"),
    ("philox_offset1", "ptr"),
    ("philox_offset2", "i64"),
    ("philox_seed_output", "ptr"),
    ("philox_offset_output", "ptr"),
    ("idropout_p", "i32"),
    ("dropout_scale", "f32"),
    ("num_head_q", "i32"),
    ("num_head_k", "i32"),
    ("hdim_qk", "i32"),
    ("hdim_vo", "i32"),
    ("sm_scale", "f32"),
    *((f"stride_{t}_{a}", "i64") for t in "qkvo" for a in ("batch", "head", "seq")),
    ("stride_b_batch", "i64"),
    ("stride_b_head", "i64"),
    ("stride_b_seq_q", "i64"),
    ("SINK", "ptr"),
    ("sink_stride", "i64"),
    ("stride_b_seq_k", "i64"),
    ("num_head_v", "i32"),
    ("lse_stride_b", "i64"),
    ("lse_stride_h", "i64"),
    ("lse_stride_s", "i64"),
    ("seqinfo_v1", "ptr"),
    ("seqinfo_o1", "ptr"),
    ("seqinfo_lse", "ptr"),
    ("q_off_mul", "i64"),
    ("k_off_mul", "i64"),
    ("v_off_mul", "i64"),
    ("o_off_mul", "i64"),
    ("lse_off_mul", "i64"),
)
_SIZES = {"ptr": 8, "i64": 8, "i32": 4, "f32": 4}


def _signature(params=None) -> tuple[tuple, tuple]:
    """The (kind, size, offset) layout and the names of the parameter list: each argument
    at the next offset its own size aligns to."""
    layout, names, offset = [], [], 0
    for name, kind in _PARAMS if params is None else params:
        size = _SIZES[kind]
        offset = (offset + size - 1) // size * size
        layout.append(("global_buffer" if kind == "ptr" else "by_value", size, offset))
        names.append(name)
        offset += size
    return tuple(layout), tuple(names)


_EXPECTED_SIGNATURE, _SEMANTIC_ARG_NAMES = _signature()
_KERNARG_SEGMENT_SIZE = _EXPECTED_SIGNATURE[-1][2] + _EXPECTED_SIGNATURE[-1][1]
_GRID_RULE = "kvheads_by_packed_qtiles_by_batch"


def _build_one(instance: Instance) -> tuple[bytes, dict]:
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.compiler.kernel_function import CompilationContext
    from kernels.attention_gfx1250_prefill import aot

    knobs = instance.knobs
    launch = aot.build_prefill(
        dtype={"bf16": "bf16", "f16": "fp16"}[instance.dtype],
        qk_hdim=knobs["head_dim"],
        v_hdim=knobs["head_dim_v"],
        gqa_ratio=knobs["gqa_ratio"],
        num_q_tiles_per_wave=knobs["query_tiles"],
        masked=bool(knobs["causal"]),
        has_sink=bool(knobs["has_sink"]),
        return_lse=True,
        n_block=knobs["block_n"],
        aligned_causal=bool(knobs.get("aligned_causal", 0)),
        single_kv_tile=bool(knobs.get("single_kv_tile", 0)),
        ring_head_carry=0 if knobs.get("carry_zero") else None,
    )
    for attribute, expected in (
        ("block_size", knobs["block_threads"]),
        ("num_q_tiles_per_wave", knobs["query_tiles"]),
        ("n_block", knobs["block_n"]),
        ("block_m", knobs["block_m"]),
    ):
        if getattr(launch, attribute, None) != expected:
            raise GeneratorError(
                f"{instance.name}: builder {attribute} disagrees with instance {expected}"
            )
    null = flyc.from_c_void_p(fx.Uint8, 0)
    # Every argument is typed and dynamic; the nonzero scalar placeholders do not
    # dispatch or allocate tensors. The null pointers are not dereferenced offline.
    values = {
        "ptr": null,
        "i32": fx.Int32(1),
        "i64": fx.Int64(1),
        "f32": fx.Float32(1.0),
    }
    args = [values[kind] for _, kind in _PARAMS]
    args.append(fx.Stream(None))
    options = launch.compile_hints["llvm_options"]
    with CompilationContext.compile_hints({"llvm_options": options}):
        compiled = flyc.compile(launch, *args, compile_only=True)
    return hsaco_from_compiled(compiled, instance.name), options


def _compile(task: tuple) -> tuple[bytes, dict]:
    instance, keep_ir = task
    env.set_dump_dir(keep_ir / instance.name if keep_ir is not None else None)
    try:
        return _build_one(instance)
    except Exception as exc:
        raise GeneratorError(f"{instance.name}: {exc}") from exc


# Pre-existing VGPR spills in shipped carry_zero1 schedules; every other instance must be 0.
_ALLOWED_VGPR_SPILLS: dict[str, int] = {
    "sdpa_gfx1250_prefill_bf16_d128_gqa_ratio1_query_tiles2_causal0_bm256_bn128_bt256_carry_zero1": 7,
    "sdpa_gfx1250_prefill_bf16_d128_gqa_ratio1_query_tiles2_causal1_bm256_bn128_bt256_carry_zero1": 166,
    "sdpa_gfx1250_prefill_bf16_d128_gqa_ratio4_query_tiles2_causal0_bm256_bn128_bt256_carry_zero1": 7,
    "sdpa_gfx1250_prefill_bf16_d128_gqa_ratio4_query_tiles2_causal1_bm256_bn128_bt256_carry_zero1": 154,
    "sdpa_gfx1250_prefill_bf16_d128_gqa_ratio8_query_tiles2_causal1_bm256_bn128_bt256_carry_zero1": 154,
    "sdpa_gfx1250_prefill_bf16_d128_gqa_ratio16_query_tiles2_causal1_bm256_bn128_bt256_carry_zero1": 151,
}


def generate(arch: str, out_root: Path, keep_ir: Path | None = None) -> Path:
    env.prepare(arch)
    provenance = env.provenance(arch)
    instances = instances_for(OP, arch)
    op_dir = out_root / OP / arch
    op_dir.mkdir(parents=True, exist_ok=True)
    built = compile_all(
        _compile, [(row, keep_ir) for row in instances], arch, lambda task: task[0].name
    )
    records = []
    for instance, (blob, options) in zip(instances, built):
        filename = f"{instance.name}.hsaco"
        where = f"{arch}/{OP}/{filename}"
        described = describe(blob, where)
        verify_target(blob, described, where)
        if (
            described["signature"] != _EXPECTED_SIGNATURE
            or described["kernarg_segment_size"] != _KERNARG_SEGMENT_SIZE
        ):
            raise GeneratorError(
                f"{where}: compiled kernarg layout differs from the canonical AIW58 ABI"
            )
        if described["group_segment_fixed_size"] > 327680:
            raise GeneratorError(f"{where}: LDS use exceeds gfx1250's 320KiB limit")
        spills = described.get("vgpr_spill_count") or 0
        allowed = _ALLOWED_VGPR_SPILLS.get(instance.name, 0)
        if spills > allowed:
            raise GeneratorError(f"{where}: {spills} VGPRs spilled; allowed {allowed}")
        launch_metadata = verify_launch(blob, described["symbol"], 256, where)
        record = instance.to_record()
        record.update(launch_metadata)
        record.update(
            file=filename,
            symbol=described["symbol"],
            bytes=len(blob),
            sha256=sha256(blob),
            kernarg_segment_size=described["kernarg_segment_size"],
            lds_bytes=described["group_segment_fixed_size"],
            vgprs=described["vgpr_count"],
            vgpr_spills=described["vgpr_spill_count"],
            llvm_options=options,
            block=[256, 1, 1],
            grid_rule=_GRID_RULE,
            named_args=described["named_args"],
            args=arg_records(_SEMANTIC_ARG_NAMES, described["signature"]),
        )
        (op_dir / filename).write_bytes(blob)
        records.append(record)
    write_op_manifest(op_dir, arch, OP, provenance, records)
    source_md = refresh_source_md(op_dir)
    print(f"wrote {len(records)} object(s) to {op_dir}")
    print(f"refreshed {source_md}")
    return op_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, choices=(env.TARGET,))
    parser.add_argument("--out-dir", type=Path, default=env.CONTENT_DIR)
    parser.add_argument("--keep-ir", type=Path)
    args = parser.parse_args(argv)
    try:
        generate(args.arch, args.out_dir, args.keep_ir)
    except (GeneratorError, env.FlydslEnvError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
