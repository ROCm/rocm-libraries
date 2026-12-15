#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/gfx1250_lowering_emit.py -- Python reference emitter for the
# gfx1250 lowering surface.
#
# gfx1250 kernels are authored in Python (there is no cpp/instances/gfx1250/),
# so no instance-builder family in this gate exercises the gfx1250 *lowerer*.
# That left the target-specific places Gfx1250Backend diverges from its Gfx12RdnaBackend
# parent covered only by the ROCKE_BACKEND=both pytest lane, and invisible to
# check_byte_identity.py -- the tree's stated definition-of-done. This family
# closes that: one config per divergence, built from the smallest kernel that
# reaches it, byte-compared against gfx1250_lowering_emit.c.
#
# The gfx950 twins are deliberately included. Several divergences are a
# *choice between two encodings*, so a lowering that ignored the backend and
# always picked the gfx1250 form would still pass a gfx1250-only family. Pairing
# each with its gfx950 counterpart pins both sides of the choice.
#
# arch is per-config (see _spec), llvm_flavor = AUTO, matching the C side.
from rocke.core.arch import ArchTarget
from rocke.core.arch.target import _gfx1250_scale_combination_valid
from rocke.core.ir import BF16, F16, F32, I16, I32, I64, IRBuilder, KernelDef, PtrType

from _emit_common import run_emit


def _frag_operands(b, elem, n):
    """Load the three MMA fragments: A and B as <n x elem>, C as <8 x float>.

    Loading them (rather than materializing constants) keeps the operands
    opaque to the lowerer, so the WMMA call site is the only thing the config
    is testing.
    """
    a_ptr = b.param("A", PtrType(elem, "global"), noalias=True, readonly=True, align=16)
    b_ptr = b.param("B", PtrType(elem, "global"), noalias=True, readonly=True, align=16)
    c_ptr = b.param("C", PtrType(F32, "global"), noalias=True, align=16)
    tid = b.thread_id_x()
    a = b.global_load_vN(a_ptr, tid, dtype=elem, n=n)
    bb = b.global_load_vN(b_ptr, tid, dtype=elem, n=n)
    c = b.global_load_vN(c_ptr, tid, dtype=F32, n=8)
    return tid, c_ptr, a, bb, c


def _wmma_k32(elem):
    """K=32 f16/bf16 WMMA: the gfx1250 8-operand signature.

    bf16 is the interesting half: gfx11/gfx12 bitcast the operands to
    <16 x i16> before the call, while gfx1250 takes <16 x bfloat> directly.
    """

    def build(b: IRBuilder) -> None:
        tid, c_ptr, a, bb, c = _frag_operands(b, elem, 16)
        suffix = "f16" if elem is F16 else "bf16"
        d = b.mma(f"wmma_gfx1250_f32_16x16x32_{suffix}", a, bb, c)
        b.global_store(c_ptr, tid, d)
        b.ret()

    return build


def _wmma_k64(a_kind, b_kind):
    """K=64 fp8/bf8 WMMA: the gfx1250 6-operand signature.

    The fragments arrive as <8 x i32> (32 packed bytes per lane), so the
    dtype pair lives only in the op_id and the mangled intrinsic name.
    """

    def build(b: IRBuilder) -> None:
        tid, c_ptr, a, bb, c = _frag_operands(b, I32, 8)
        d = b.mma(f"wmma_gfx1250_f32_16x16x64_{a_kind}_{b_kind}", a, bb, c)
        b.global_store(c_ptr, tid, d)
        b.ret()

    return build


def _wmma_scaled(a_kind, b_kind, scale_mode, scale_a="e8m0", scale_b="e8m0"):
    """K=128 scaled WMMA, parameterized by operand dtypes and scale mode."""
    scale_ty = {"scale": I32, "scale16": I64}[scale_mode]
    block_k = 16 if scale_mode == "scale16" else 32
    atom = ArchTarget.from_gfx("gfx1250").mma.op_for_shape(
        family="wmma_scaled",
        a_dtype=a_kind,
        b_dtype=b_kind,
        c_dtype="fp32",
        scales=(scale_a, scale_b, block_k),
        m=16,
        n=16,
        k=128,
    )
    assert atom is not None
    op_id = atom.op_id

    def build(b: IRBuilder) -> None:
        a_ptr = b.param(
            "A", PtrType(I32, "global"), noalias=True, readonly=True, align=16
        )
        b_ptr = b.param(
            "B", PtrType(I32, "global"), noalias=True, readonly=True, align=16
        )
        c_ptr = b.param("C", PtrType(F32, "global"), noalias=True, align=16)
        scale_ptr = b.param(
            "scale",
            PtrType(scale_ty, "global"),
            noalias=True,
            readonly=True,
            align=16,
        )
        tid = b.thread_id_x()
        a_lo = b.global_load_vN(a_ptr, tid, dtype=I32, n=8)
        eight = b.const_i32(8)
        hi_idx = b.add(tid, eight)
        a_hi = b.global_load_vN(a_ptr, hi_idx, dtype=I32, n=8)
        a = b.vec_concat(a_lo, a_hi)
        b_lo = b.global_load_vN(b_ptr, tid, dtype=I32, n=8)
        b_hi = b.global_load_vN(b_ptr, hi_idx, dtype=I32, n=8)
        bb = b.vec_concat(b_lo, b_hi)
        c = b.global_load_vN(c_ptr, tid, dtype=F32, n=8)
        scale = b.global_load(scale_ptr, tid, dtype=scale_ty)
        d = b.mma(op_id, a, bb, c, scale, scale)
        b.global_store(c_ptr, tid, d)
        b.ret()

    return build


def _tr16_b128(elem):
    """ds_load_tr16_b128.

    gfx1250 has per-element-type opcodes (.v8f16 / .v8bf16) that land in the
    right type. gfx950 has no wide transpose read and raises.
    """

    def build(b: IRBuilder) -> None:
        out = b.param("out", PtrType(elem, "global"), noalias=True, align=16)
        smem = b.smem_alloc(elem, [64, 8], name_hint="tile")
        tid = b.thread_id_x()
        zero = b.const_i32(0)
        v = b.ds_read_tr16_b128(smem, tid, zero, dtype=elem)
        b.global_store(out, tid, v)
        b.ret()

    return build


def build_barrier_drains(b: IRBuilder) -> None:
    """The two LDS workgroup barriers.

    An s_barrier does not drain outstanding LDS traffic, so each barrier is
    preceded by a wait. gfx9/10/11 spend one monolithic s_waitcnt on it;
    gfx1250 emits split s_wait_loadcnt / s_wait_dscnt (and for the LDS-only
    barrier, dscnt alone -- the VMEM chain deliberately stays in flight).
    Both barriers are here so the drain_vmem=True and =False paths are
    distinguished.
    """
    out = b.param("out", PtrType(F16, "global"), noalias=True, align=16)
    smem = b.smem_alloc(F16, [64, 8], name_hint="tile")
    tid = b.thread_id_x()
    zero = b.const_i32(0)
    b.sync()
    v = b.smem_load_vN(smem, tid, zero, dtype=F16, n=8)
    b.sync_lds_only()
    b.global_store(out, tid, v)
    b.ret()


def build_wait_counters(b: IRBuilder) -> None:
    """The two wait-counter facts.

    ``s_wait_asynccnt`` lowers to nothing on a backend with no async-DMA
    counter and to the intrinsic on gfx1250; ``s_waitcnt`` is the mirror
    image, since llvm.amdgcn.s.waitcnt is not selectable on gfx1250. A config
    that emitted both, or neither, on one arch would be wrong on the other.
    """
    b.s_wait_asynccnt(0)
    b.s_waitcnt(vmcnt=0, lgkmcnt=0)
    b.s_wait_asynccnt(3)
    b.s_waitcnt(lgkmcnt=0)
    b.ret()


def build_standalone_controls(b: IRBuilder) -> None:
    barrier = b.smem_alloc(I64, [1], name_hint="named_barrier")
    barrier_ptr = b.smem_addr_of(barrier)
    members = b.const_i32(2)
    b.s_wait_tensorcnt(3)
    b.s_barrier_signal(1)
    b.s_barrier_wait(1)
    b.s_barrier_init(barrier_ptr, members)
    b.s_barrier_signal_var(barrier_ptr, members)
    b.s_barrier_join(barrier_ptr)
    b.s_wakeup_barrier(barrier_ptr)
    b.s_barrier_leave(1)
    b.s_delay_alu(0x1234)
    b.s_wait_alu(0x2345)
    b.s_clause(0x3456)
    b.s_wait_xcnt(0x4567)
    b.ret()


def build_async_store(b: IRBuilder) -> None:
    out = b.param("out", PtrType(I32, "global"), noalias=True, align=16)
    smem = b.smem_alloc(I32, [4], name_hint="store_src")
    lds_ptr = b.smem_addr_of(smem)
    for width in (1, 4, 8, 16):
        b.global_store_async_from_lds(
            out,
            lds_ptr,
            width_bytes=width,
            offset_bytes=width,
            cachepolicy=3,
        )
    b.ret()


def _global_tr16(elem):
    def build(b: IRBuilder) -> None:
        src = b.param(
            "src", PtrType(elem, "global"), noalias=True, readonly=True, align=16
        )
        out = b.param("out", PtrType(elem, "global"), noalias=True, align=16)
        zero = b.const_i32(0)
        value = b.global_load_tr16_b128(src, dtype=elem)
        b.global_store(out, zero, value)
        b.ret()

    return build


def build_tensor_transfers(b: IRBuilder) -> None:
    d4 = b.zero_vec(I32, 4)
    d8 = b.zero_vec(I32, 8)
    b.tensor_load_to_lds(d4, d8, d4, d4, d8, cachepolicy=5)
    b.tensor_store_from_lds(d4, d8, d4, d4, d8, cachepolicy=5)
    b.s_wait_tensorcnt(0)
    b.ret()


def build_tdm_descriptor(b: IRBuilder) -> None:
    """A real rank-2 TDM descriptor, not the zeroed placeholder above.

    ``build_tensor_transfers`` pins the intrinsic's *call shape* with zeroed
    descriptor groups. This pins the descriptor's *construction* by
    ``IRBuilder.tdm_descriptor_2d`` from an i64 global address: the GROUP0 /
    GROUP1 bit packing, the ``readfirstlane`` on every word (the descriptor is
    read as SGPRs, so a VGPR-resident word is silently wrong) and the LDS pad
    fields. That is the half where a wrong bit gives garbage or a hang rather
    than a compile error, so it is the half worth pinning across the two engines.

    Built at a 1-byte element width on purpose: every 8-bit defect found in
    this load path so far has been a 2-bytes-per-element assumption. The pad is
    a 128-byte row with an 80-byte gap: interval 4, amount 19.
    """
    gaddr = b.const_i64(0)
    lds = b.const_i64(0)
    dim0 = b.const_i32(4096)
    dim1 = b.const_i32(8192)
    pitch = b.const_i32(8192)
    groups = b.tdm_descriptor_2d(
        gaddr,
        lds,
        elem_bytes=1,
        tensor_dim0=dim0,
        tensor_dim1=dim1,
        row_stride=pitch,
        tile_dim0=128,
        tile_dim1=128,
        pad_interval=4,
        pad_amount=19,
    )
    b.tensor_load_to_lds(*groups, cachepolicy=0)
    b.s_wait_tensorcnt(0)
    b.ret()


def _tdm_descriptor(runtime_pitch: bool):
    """A full rank-2 TDM descriptor fed by ``global_addr_of``.

    Pins the ``global_addr_of`` lowering and ``tdm_descriptor_2d`` on its i64
    address. ``runtime_pitch`` switches the row pitch between a constant and the
    kernel's ``K`` argument.
    """

    def build(b: IRBuilder) -> None:
        a_ptr = b.param(
            "A", PtrType(BF16, "global"), noalias=True, readonly=True, align=16
        )
        k_dim = b.param("K", I32)
        smem = b.smem_alloc(BF16, [64, 48], name_hint="tile")
        zero = b.const_i32(0)
        gaddr = b.global_addr_of(a_ptr, zero)
        lds = b.smem_addr_of(smem)
        rows = b.const_i32(64)
        pitch = k_dim if runtime_pitch else b.const_i32(4096)
        groups = b.tdm_descriptor_2d(
            gaddr,
            lds,
            elem_bytes=2,
            tensor_dim0=k_dim,
            tensor_dim1=rows,
            row_stride=pitch,
            tile_dim0=32,
            tile_dim1=64,
            pad_interval=3,
            pad_amount=7,
        )
        b.tensor_load_to_lds(*groups, cachepolicy=0)
        b.s_wait_tensorcnt(0)
        b.ret()

    return build


# (builder, arch). Each gfx1250 config that tests a *choice* of encoding is
# followed by its gfx950 twin, so the pair pins both branches.
CONFIGS = [
    (_wmma_k32(F16), "gfx1250"),
    (_wmma_k32(BF16), "gfx1250"),
    (_wmma_k64("fp8", "fp8"), "gfx1250"),
    (_wmma_k64("fp8", "bf8"), "gfx1250"),
    (_wmma_k64("bf8", "fp8"), "gfx1250"),
    (_wmma_k64("bf8", "bf8"), "gfx1250"),
    (_wmma_scaled("fp8", "fp8", "scale"), "gfx1250"),
    (_wmma_scaled("fp8", "fp8", "scale16"), "gfx1250"),
    (_wmma_scaled("fp4", "fp4", "scale"), "gfx1250"),
    (_wmma_scaled("fp4", "fp4", "scale16"), "gfx1250"),
    (_tr16_b128(F16), "gfx1250"),
    (_tr16_b128(BF16), "gfx1250"),
    (build_barrier_drains, "gfx1250"),
    (build_barrier_drains, "gfx950"),
    (build_wait_counters, "gfx1250"),
    (build_wait_counters, "gfx950"),
    (build_standalone_controls, "gfx1250"),
    (build_async_store, "gfx1250"),
    (_global_tr16(F16), "gfx1250"),
    (_global_tr16(BF16), "gfx1250"),
    (_global_tr16(I16), "gfx1250"),
    (build_tensor_transfers, "gfx1250"),
]


# Matrix pairs with E8M0 scales; retain the original config indices above.
_SCALED_PAIRS = [("fp6", "fp6"), ("bf6", "bf6")]
CONFIGS.extend(
    (_wmma_scaled(a, b, mode), "gfx1250")
    for mode in ("scale", "scale16")
    for a, b in _SCALED_PAIRS
)


# Homogeneous BF8 belongs to the eight-bit example contract.
CONFIGS.extend(
    (_wmma_scaled("bf8", "bf8", mode), "gfx1250") for mode in ("scale", "scale16")
)


def _scale_coordinates(block_k):
    atom = ArchTarget.from_gfx("gfx1250").mma.op_for_shape(
        family="wmma_scaled",
        a_dtype="fp8",
        b_dtype="fp8",
        c_dtype="fp32",
        m=16,
        n=16,
        k=128,
        scales=("e8m0", "e8m0", block_k),
    )

    def build(b):
        out = b.param("coords", PtrType(I32, "global"), noalias=True, align=16)
        lane = b.thread_id_x()
        for layout in (atom.a_scale_layout(), atom.b_scale_layout()):
            for slot in range(layout.frag_len):
                x, y = layout.coord(b, lane, slot)
                b.global_store(out, lane, x)
                b.global_store(out, lane, y)
        b.ret()

    return build


CONFIGS.extend((_scale_coordinates(block), "gfx1250") for block in (32, 16))

# Appended last on purpose: inserting into the list above renumbers every
# later config and churns the C mirror for no reason.


CONFIGS.extend(
    (_wmma_scaled(a, b, mode), "gfx1250")
    for mode in ("scale", "scale16")
    for a in ("fp8", "bf8", "fp6", "bf6", "fp4")
    for b in ("fp8", "bf8", "fp6", "bf6", "fp4")
    if a != b
)


# Keep the supported FP4 scale cases in their original order.
_MATRIX_DTYPES = ("fp8", "bf8", "fp6", "bf6", "fp4")
_SCALE_DTYPES = ("e8m0", "e5m3", "e4m3")
_SCALE_PAIRS = [
    (a, b, sa, sb)
    for a in _MATRIX_DTYPES
    for b in _MATRIX_DTYPES
    for sa in _SCALE_DTYPES
    for sb in _SCALE_DTYPES
    if (sa, sb) != ("e8m0", "e8m0") and _gfx1250_scale_combination_valid(a, b, sa, sb)
]

CONFIGS.extend(
    (_wmma_scaled(a, b, mode, sa, sb), "gfx1250")
    for mode in ("scale", "scale16")
    for a, b, sa, sb in _SCALE_PAIRS
)


def build_data_prefetch(b: IRBuilder) -> None:
    """Every data-prefetch op once, over each pointer space s_prefetch_data
    accepts, with non-default immediates so a dropped attr shows up."""
    src = b.param("src", PtrType(F32, "global"), readonly=True, align=16)
    table = b.param("table", PtrType(I32, "global"), addr_space="constant")
    flat = b.param("flat", PtrType(F32, "private"))
    nbytes = b.param("nbytes", I32)
    lines = b.const_i32(4)
    b.enable_scalar_prefetch()
    b.s_prefetch_data(src, lines)
    b.s_prefetch_data(table, lines)
    b.s_prefetch_data(flat, lines)
    rsrc = b.buffer_rsrc(src, nbytes)
    b.s_buffer_prefetch_data(rsrc, lines, offset=256)
    b.global_prefetch(src, cachepolicy=3)
    b.flat_prefetch(flat, cachepolicy=5)
    b.ret()


CONFIGS.append((build_data_prefetch, "gfx1250"))


def build_cluster(b: IRBuilder) -> None:
    """Every cluster read on every axis, stored so the pure reads stay live,
    then cluster_size and one cluster barrier."""
    out = b.param("out", PtrType(I32, "global"))
    tid = b.thread_id_x()
    for axis in ("x", "y", "z"):
        cid = b.cluster_id(axis)
        b.global_store(out, tid, cid)
        cwid = b.cluster_workgroup_id(axis)
        b.global_store(out, tid, cwid)
        cwmax = b.cluster_workgroup_max_id(axis)
        b.global_store(out, tid, cwmax)
    flat = b.cluster_workgroup_flat_id()
    b.global_store(out, tid, flat)
    max_flat = b.cluster_workgroup_max_flat_id()
    b.global_store(out, tid, max_flat)
    size = b.cluster_size("y")
    b.global_store(out, tid, size)
    b.cluster_barrier()
    b.ret()


CONFIGS.append((build_cluster, "gfx1250"))


def build_cluster_dims(b: IRBuilder) -> None:
    """A 2x2x1 cluster shape: the only effect is the "amdgpu-cluster-dims"
    function attribute, so the body just reads the cluster-local flat id."""
    out = b.param("out", PtrType(I32, "global"))
    b.set_cluster_dims(2, 2, 1)
    tid = b.thread_id_x()
    flat = b.cluster_workgroup_flat_id()
    b.global_store(out, tid, flat)
    b.ret()


CONFIGS.append((build_cluster_dims, "gfx1250"))


def build_multicast(b: IRBuilder) -> None:
    """Every cluster multicast width once, with non-default immediates so a
    dropped attr shows up; the sync results are stored so they stay live."""
    src = b.param("src", PtrType(I32, "global"), readonly=True, align=16)
    out = b.param("out", PtrType(I32, "global"))
    mask = b.param("mask", I32)
    local = b.smem_addr_of(b.smem_alloc(I32, [64], name_hint="stage"))
    tid = b.thread_id_x()
    v1 = b.cluster_load(src, mask)
    b.global_store(out, tid, v1)
    v2 = b.cluster_load(src, mask, width_bytes=8, cachepolicy=1)
    b.global_store(out, tid, b.vec_extract(v2, 1))
    v4 = b.cluster_load(src, mask, width_bytes=16, cachepolicy=8)
    b.global_store(out, tid, b.vec_extract(v4, 3))
    b.cluster_load_async_to_lds(src, local, mask, width_bytes=1)
    b.cluster_load_async_to_lds(src, local, mask, width_bytes=4, offset_bytes=16)
    b.cluster_load_async_to_lds(src, local, mask, width_bytes=8, cachepolicy=3)
    b.cluster_load_async_to_lds(
        src, local, mask, width_bytes=16, offset_bytes=-32, cachepolicy=31
    )
    b.ret()


CONFIGS.append((build_multicast, "gfx1250"))


def build_tdm(b: IRBuilder) -> None:
    """Two packed TDM descriptors: the load takes the smem (i64) LDS address
    with padding and a workgroup mask set; the store takes an i32 LDS address
    with the defaults, so both address paths and every flag field show up."""
    src = b.param("src", PtrType(I16, "global"), readonly=True, align=16)
    dst = b.param("dst", PtrType(I16, "global"), align=16)
    dim0 = b.param("dim0", I32)
    dim1 = b.param("dim1", I32)
    stride = b.param("stride", I32)
    lds32 = b.param("lds32", I32)
    lds = b.smem_addr_of(b.smem_alloc(I16, [64 * 16], name_hint="tile"))
    b.tensor_load_to_lds(
        *b.tdm_descriptor_2d(
            src,
            lds,
            elem_bytes=2,
            tensor_dim0=dim0,
            tensor_dim1=dim1,
            row_stride=stride,
            tile_dim0=64,
            tile_dim1=16,
            workgroup_mask=3,
            pad_interval=2,
            pad_amount=5,
        )
    )
    b.s_wait_tensorcnt(0)
    b.tensor_store_from_lds(
        *b.tdm_descriptor_2d(
            dst,
            lds32,
            elem_bytes=2,
            tensor_dim0=dim0,
            tensor_dim1=dim1,
            row_stride=stride,
            tile_dim0=0xFFFF,
            tile_dim1=16,
        ),
        cachepolicy=5,
    )
    b.s_wait_tensorcnt(0)
    b.ret()


CONFIGS.append((build_tdm, "gfx1250"))


def build_buffer_store_cachepolicy(b: IRBuilder) -> None:
    """The f16/bf16 buffer stores with their optional cache-policy immediate:
    every store form with a non-zero value (it reaches the intrinsic's aux
    operand) and one default store (no attribute, aux 0)."""
    src = b.param("src", PtrType(F16, "global"), readonly=True, align=16)
    dst = b.param("dst", PtrType(F16, "global"), align=16)
    nbytes = b.param("nbytes", I32)
    rs = b.buffer_rsrc(src, nbytes)
    rd = b.buffer_rsrc(dst, nbytes)
    c0 = b.const_i32(0)
    off = b.mul(b.thread_id_x(), b.const_i32(16))
    h8 = b.buffer_load_vN(rs, off, c0, F16, 8)
    b.buffer_store_vN_f16(rd, off, c0, h8, 4, cachepolicy=1)
    h2 = b.buffer_load_vN(rs, off, c0, F16, 2)
    b.buffer_store_vN_f16(rd, off, c0, h2, 1, cachepolicy=24)
    b.buffer_store_vN_f16(rd, off, c0, h8, 4)
    h1 = b.buffer_load_f16(rs, off, c0)
    b.buffer_store_f16(rd, off, c0, h1, cachepolicy=3)
    g8 = b.buffer_load_vN(rs, off, c0, BF16, 8)
    b.buffer_store_vN_bf16(rd, off, c0, g8, 4, cachepolicy=1)
    g4 = b.buffer_load_vN(rs, off, c0, BF16, 4)
    b.buffer_store_vN_bf16(rd, off, c0, g4, 2, cachepolicy=17)
    g1 = b.buffer_load_bf16(rs, off, c0)
    b.buffer_store_bf16(rd, off, c0, g1, cachepolicy=31)
    b.ret()


CONFIGS.append((build_buffer_store_cachepolicy, "gfx1250"))


def build_buffer_load_scalar(b: IRBuilder) -> None:
    """The dtype-generic scalar buffer load for every element type (the
    16-bit ones through the i16 intrinsic, the 32-bit ones through i32)."""
    src = b.param("src", PtrType(I32, "global"), readonly=True, align=16)
    dst = b.param("dst", PtrType(I32, "global"), align=16)
    nbytes = b.param("nbytes", I32)
    rs = b.buffer_rsrc(src, nbytes)
    rd = b.buffer_rsrc(dst, nbytes)
    c0 = b.const_i32(0)
    off = b.mul(b.thread_id_x(), b.const_i32(4))
    h = b.buffer_load(rs, off, c0, F16)
    g = b.buffer_load(rs, off, c0, BF16)
    f = b.buffer_load(rs, off, c0, F32)
    i = b.buffer_load(rs, off, c0, I32)
    b.buffer_store_f16(rd, off, c0, h)
    b.buffer_store_bf16(rd, off, c0, g)
    b.buffer_store_f32(rd, off, c0, f)
    b.buffer_store_f32(rd, off, c0, b.bitcast(i, F32))
    b.ret()


CONFIGS.append((build_buffer_load_scalar, "gfx1250"))


# The TDM descriptor builder, then the TDM descriptor lowered with a fixed and
# with a runtime row pitch. Appended last so no earlier index moves.
CONFIGS.append((build_tdm_descriptor, "gfx1250"))
CONFIGS.append((_tdm_descriptor(False), "gfx1250"))
CONFIGS.append((_tdm_descriptor(True), "gfx1250"))


def build_tdm_gather(b: IRBuilder) -> None:
    """A gather-mode TDM load of 8 rows fed by ``global_addr_of``.

    Each lane holds the element offset of one row (or the out-of-bounds index
    for the lanes past 20); ``readlane`` moves the offsets of lanes 8..15 into
    the descriptor, as the conv wavelet load does. Pins
    ``tdm_descriptor_gather``: the gather bits of group 0, groups 2 / 3 and the
    LDS padding.
    """
    a_ptr = b.param("A", PtrType(BF16, "global"), noalias=True, readonly=True, align=16)
    k_dim = b.param("K", I32)
    smem = b.smem_alloc(BF16, [8, 40], name_hint="tile")
    lane = b.lane_id()
    off = b.mul(lane, k_dim)
    valid = b.cmp_lt(lane, b.const_i32(20))
    idx = b.select(valid, off, b.const_i32(-1))
    rows = [b.readlane(idx, b.const_i32(8 + i)) for i in range(8)]
    gaddr = b.global_addr_of(a_ptr, b.const_i32(0))
    lds = b.smem_addr_of(smem)
    groups = b.tdm_descriptor_gather(
        gaddr,
        lds,
        elem_bytes=2,
        row_indices=rows,
        tile_dim0=32,
        pad_interval=3,
        pad_amount=3,
    )
    b.tensor_load_to_lds(*groups, cachepolicy=0)
    b.s_wait_tensorcnt(0)
    b.ret()


# The gather descriptor. Appended last so no earlier index moves.
CONFIGS.append((build_tdm_gather, "gfx1250"))


def _spec(idx: int):
    """Config selector: the (builder, arch) pair the shared driver expects."""
    if not 0 <= idx < len(CONFIGS):
        raise SystemExit(f"unknown config index {idx}")
    return CONFIGS[idx]


def _build(build_fn, *, arch: str = "gfx1250") -> KernelDef:
    b = IRBuilder("gfx1250_lowering")
    b.kernel.attrs["max_workgroup_size"] = 64
    build_fn(b)
    return b.kernel


def main() -> int:
    return run_emit(
        _spec,
        _build,
        usage="usage: gfx1250_lowering_emit.py <config_index> [ll|ir|verify]\n",
        arch="gfx1250",
    )


if __name__ == "__main__":
    raise SystemExit(main())
