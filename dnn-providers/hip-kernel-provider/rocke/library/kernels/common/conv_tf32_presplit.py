# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""TF32 global pre-split: split an fp32 operand tensor once, ahead of the conv.

An emulated TF32 conv (gfx950 BF16x3) splits every fp32 operand element ``x``
into ``big = bf16(x)`` and ``small = bf16(x - big)``. The pre-split LDS tiles
(``_tf32_presplit_store``) do that once per LDS store, but an element that
several workgroups load (a filter tap, an N tile) is split again by each. This
pre-pass splits a whole operand tensor once, in global memory, into a
workspace of the tensor's own byte size; a conv kernel built with the matching
``tf32_global_presplit_*`` flag then loads the bf16 halves where it loaded the
fp32 element and skips the split.

Layout (the *pre-split image*): the tensor's flat element range is cut into
chunks of ``group`` consecutive elements; chunk ``j`` occupies the bytes of
fp32 elements ``[j * group, (j + 1) * group)`` and holds the ``group`` bf16
``big`` halves followed by the ``group`` bf16 ``small`` halves. A conv loader
whose vector width is ``group`` therefore reads one chunk at exactly the byte
address of the fp32 vector it replaces, and finds ``big`` in the low and
``small`` in the high half of the loaded register vector. ``group`` is the
consuming loader's vector width, so it is a property of the conv kernel (see
``tf32_global_presplit_groups`` of the conv spec).

The split is :func:`_tf32_presplit_vec` / :func:`_tf32_presplit_elem`, the
in-kernel pre-split tile's own, so the conv result is bit-for-bit that of the
in-kernel split.

Each thread owns ``vec`` consecutive elements (a multiple of ``group``): one
vector load, the split, one store of ``2 * vec`` bf16. ``vec`` must divide the
element count, which a tensor whose fastest axis is a multiple of ``vec``
guarantees.

Kernel signature::

    x_ptr    : f32 global ptr, readonly    -- the fp32 tensor [elems]
    ws_ptr   : bf16 global ptr, writeonly  -- its pre-split image [2 * elems]
    elems    : i32 -- element count
    x_bytes  : i32 -- source byte size (ABI boundary)
    ws_bytes : i32 -- image byte size (ABI boundary)

Grid: ``(ceil(elems / (vec * block_size)), 1, 1)``; block ``(block_size, 1, 1)``.
"""

from __future__ import annotations

from dataclasses import dataclass

from rocke.core.ir import BF16, F32, I32, IRBuilder, KernelDef, PtrType
from rocke.helpers.spec import SignatureBuilder, ceil_div, kernel_name_join

from kernels.common._conv_implicit_gemm_common import (
    _tf32_presplit_elem,
    _tf32_presplit_vec,
)

# Chunk widths a conv loader reads fp32 with (elements).
TF32_PRESPLIT_GROUPS = (1, 2, 4)
# Elements per thread (at most one 16-byte load).
TF32_PRESPLIT_VECS = (1, 2, 4)
# Workspace region alignment (bytes) of each pre-split image.
TF32_PRESPLIT_ALIGN = 256


@dataclass(frozen=True)
class Tf32PresplitSpec:
    """One pre-split binary: the chunk width and the elements per thread."""

    group: int = 4
    vec: int = 4
    block_size: int = 256
    name: str = "conv_tf32_presplit"

    def kernel_name(self) -> str:
        return kernel_name_join(
            self.name, f"g{self.group}", f"v{self.vec}", f"b{self.block_size}"
        )

    def validate(self) -> None:
        if self.group not in TF32_PRESPLIT_GROUPS:
            raise ValueError(f"group must be 1, 2 or 4 (got {self.group})")
        if self.vec not in TF32_PRESPLIT_VECS:
            raise ValueError(f"vec must be 1, 2 or 4 (got {self.vec})")
        if self.vec % self.group:
            raise ValueError(
                f"vec must be a multiple of group (got vec {self.vec}, "
                f"group {self.group})"
            )
        if self.block_size not in (64, 128, 256, 512, 1024):
            raise ValueError(
                f"block_size must be 64, 128, 256, 512 or 1024 (got {self.block_size})"
            )


def tf32_presplit_interleave(big: list, small: list, group: int) -> list:
    """The pre-split image of one thread's lanes: per chunk of ``group``
    lanes, its ``big`` halves then its ``small`` halves."""
    out = []
    for j in range(0, len(big), group):
        out += big[j : j + group] + small[j : j + group]
    return out


def build_conv_tf32_presplit(
    spec: Tf32PresplitSpec,
    *,
    arch: str = "gfx950",
) -> KernelDef:
    spec.validate()
    vec = spec.vec
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = spec.block_size

    x_ptr = b.param(
        "x_ptr", PtrType(F32, "global"), noalias=True, readonly=True, align=16
    )
    ws_ptr = b.param(
        "ws_ptr", PtrType(BF16, "global"), noalias=True, writeonly=True, align=16
    )
    elems = b.param("elems", I32)
    _x_bytes = b.param("x_bytes", I32)  # ABI boundary
    _ws_bytes = b.param("ws_bytes", I32)  # ABI boundary

    gid = b.add(b.mul(b.block_id_x(), b.const_i32(spec.block_size)), b.thread_id_x())
    idx = b.mul(gid, b.const_i32(vec))

    with b.scf_if(b.cmp_lt(idx, elems)):
        if vec == 1:
            big, small = _tf32_presplit_elem(b, b.global_load_f32(x_ptr, idx))
            big_l, small_l = [big], [small]
        else:
            v = b.global_load_vN(x_ptr, idx, F32, vec)
            big, small = _tf32_presplit_vec(b, v, vec)
            big_l = [b.vec_extract(big, i) for i in range(vec)]
            small_l = [b.vec_extract(small, i) for i in range(vec)]
        lanes = tf32_presplit_interleave(big_l, small_l, spec.group)
        b.global_store_vN(ws_ptr, b.add(idx, idx), b.vec_pack(lanes, BF16), 2 * vec)
    return b.kernel


def tf32_presplit_grid(spec: Tf32PresplitSpec, elems: int) -> tuple[int, int, int]:
    return (max(1, ceil_div(elems, spec.vec * spec.block_size)), 1, 1)


def tf32_presplit_signature(spec: Tf32PresplitSpec) -> list:
    return (
        SignatureBuilder()
        .ptr("x_ptr", "fp32")
        .ptr("ws_ptr", "bf16")
        .scalar("elems", "i32")
        .scalar("x_bytes", "i32")
        .scalar("ws_bytes", "i32")
        .build()
    )


def tf32_presplit_vec(elems: int, group: int) -> int:
    """The widest per-thread ``vec`` (at most 4, the 16-byte load) that is a
    multiple of ``group`` and divides ``elems``; ``group`` itself when none
    wider does (``elems`` is a multiple of ``group`` by construction)."""
    if elems % group:
        raise ValueError(
            f"a pre-split image needs elems ({elems}) to be a multiple of the "
            f"group ({group})"
        )
    return next(
        (v for v in (4, 2, 1) if v % group == 0 and elems % v == 0),
        group,
    )


def tf32_presplit_spec_for(elems: int, group: int) -> Tf32PresplitSpec:
    """The pre-split binary for a tensor of ``elems`` elements read in chunks
    of ``group``."""
    return Tf32PresplitSpec(group=group, vec=tf32_presplit_vec(elems, group))


def tf32_presplit_image_nbytes(elems: int) -> int:
    """Bytes of one pre-split image (the fp32 tensor's own size), rounded up
    to :data:`TF32_PRESPLIT_ALIGN` so images can be packed in one workspace."""
    return ceil_div(4 * elems, TF32_PRESPLIT_ALIGN) * TF32_PRESPLIT_ALIGN


def tf32_presplit_identity_groups(ident) -> tuple[int, int]:
    """``(group_a, group_b)``: the chunk width of each operand image an AOT
    binary with ``tf32_global_presplit_*`` reads, i.e. its load width for the
    operand. The forward identity's vector widths are its load widths; the
    wgrad K-outer loader narrows them on small tiles; a dgrad binary's widths
    are the builder's choice for the probe problem it was built against (B can
    be narrower than the identity's vector width), so ask its spec."""
    if ident.direction == "wgrad":
        from kernels.common.conv_implicit_gemm_wgrad import (
            tf32_global_presplit_identity_groups,
        )

        a, b = tf32_global_presplit_identity_groups(ident)
        return (a or ident.vector_size_a, b or ident.vector_size_b)
    if ident.direction == "dgrad":
        from kernels.common.conv_implicit_gemm_dgrad import _dgrad_sync_load_vecs
        from kernels.conv.aot_jobs import job_for_identity, spec_for_job

        vec_a, vec_b, _ = _dgrad_sync_load_vecs(
            spec_for_job(job_for_identity(ident), ident.dtype_a)
        )
        return vec_a, vec_b
    return ident.vector_size_a, ident.vector_size_b
