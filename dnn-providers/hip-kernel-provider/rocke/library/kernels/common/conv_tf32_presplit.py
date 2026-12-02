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


# ---------------------------------------------------------------------------
# Zero-halo image pre-pass (``WgradConvSpec.x_halo_image``)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HaloPadSpec:
    """One halo pre-pass binary: copies an [N, D, H, W, C] tensor into the
    interior of a zero-filled [N, D + 2 pD, H + 2 pH, W + 2 pW, C] image,
    optionally BF16x3 pre-split on the way (``group`` > 0: the image is then
    the pre-split image of the haloed tensor, per chunk of ``group`` elements
    the bf16 ``big`` halves then the ``small`` halves; ``group`` = 0: a plain
    fp32 copy). Each thread owns ``vec`` consecutive elements of a haloed row
    (``vec`` divides C, and ``group`` divides ``vec`` when set)."""

    group: int = 0
    vec: int = 4
    block_size: int = 256
    name: str = "conv_halo_pad"

    def kernel_name(self) -> str:
        return kernel_name_join(
            self.name,
            f"g{self.group}" if self.group else "f32",
            f"v{self.vec}",
            f"b{self.block_size}",
        )

    def validate(self) -> None:
        if self.group not in (0,) + TF32_PRESPLIT_GROUPS:
            raise ValueError(f"group must be 0, 1, 2 or 4 (got {self.group})")
        if self.vec not in TF32_PRESPLIT_VECS:
            raise ValueError(f"vec must be 1, 2 or 4 (got {self.vec})")
        if self.group and self.vec % self.group:
            raise ValueError(
                f"vec must be a multiple of group (got vec {self.vec}, "
                f"group {self.group})"
            )
        if self.block_size not in (64, 128, 256, 512, 1024):
            raise ValueError(
                f"block_size must be 64, 128, 256, 512 or 1024 (got {self.block_size})"
            )


def build_conv_halo_pad(spec: HaloPadSpec, *, arch: str = "gfx950") -> KernelDef:
    spec.validate()
    vec = spec.vec
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = spec.block_size

    x_ptr = b.param(
        "x_ptr", PtrType(F32, "global"), noalias=True, readonly=True, align=16
    )
    ws_ptr = b.param(
        "ws_ptr",
        PtrType(BF16 if spec.group else F32, "global"),
        noalias=True,
        writeonly=True,
        align=16,
    )
    # Source extents (elements): rows of the source tensor are W * C long.
    dims = b.param("dims", I32)  # D (1 for 2-D)
    hgt = b.param("hgt", I32)  # H
    wc = b.param("wc", I32)  # W * C
    pd = b.param("pd", I32)
    ph = b.param("ph", I32)
    lead = b.param("lead", I32)  # pW * C
    wpc = b.param("wpc", I32)  # (W + 2 pW) * C
    dpn = b.param("dpn", I32)  # D + 2 pD
    hpn = b.param("hpn", I32)  # H + 2 pH
    _x_bytes = b.param("x_bytes", I32)  # ABI boundary
    _ws_bytes = b.param("ws_bytes", I32)  # ABI boundary

    # Grid (H + 2 pH, D + 2 pD, N): one block per haloed row.
    hp = b.block_id_x()
    dp = b.block_id_y()
    n = b.block_id_z()
    row_ok = b.land(
        b.land(b.cmp_ge(hp, ph), b.cmp_lt(hp, b.add(ph, hgt))),
        b.land(b.cmp_ge(dp, pd), b.cmp_lt(dp, b.add(pd, dims))),
    )
    dst_row = b.mul(b.add(b.mul(n, dpn), dp), hpn)
    dst_row = b.mul(b.add(dst_row, hp), wpc)
    src_row = b.mul(
        b.add(b.mul(b.add(b.mul(n, dims), b.sub(dp, pd)), hgt), b.sub(hp, ph)), wc
    )
    lead_end = b.add(lead, wc)
    zeros_n = 2 * vec if spec.group else vec
    zero_t = BF16 if spec.group else F32
    zero_v = b.vec_pack([b.const_f32(0.0)] * vec, F32) if vec > 1 else b.const_f32(0.0)
    step = b.const_i32(spec.block_size * vec)
    e_lo = b.mul(b.thread_id_x(), b.const_i32(vec))
    for_op = b.scf_for(e_lo, wpc, step, iv_name="e")
    with for_op as e:
        inside = b.land(row_ok, b.land(b.cmp_ge(e, lead), b.cmp_lt(e, lead_end)))
        dst = b.add(dst_row, e)
        dst_idx = b.add(dst, dst) if spec.group else dst
        with b.scf_if(inside):
            src = b.add(src_row, b.sub(e, lead))
            if not spec.group:
                if vec == 1:
                    b.global_store_vN(ws_ptr, dst_idx, b.global_load_f32(x_ptr, src), 1)
                else:
                    b.global_store_vN(
                        ws_ptr, dst_idx, b.global_load_vN(x_ptr, src, F32, vec), vec
                    )
            else:
                if vec == 1:
                    big, small = _tf32_presplit_elem(b, b.global_load_f32(x_ptr, src))
                    big_l, small_l = [big], [small]
                else:
                    v = b.global_load_vN(x_ptr, src, F32, vec)
                    big, small = _tf32_presplit_vec(b, v, vec)
                    big_l = [b.vec_extract(big, i) for i in range(vec)]
                    small_l = [b.vec_extract(small, i) for i in range(vec)]
                lanes = tf32_presplit_interleave(big_l, small_l, spec.group)
                b.global_store_vN(ws_ptr, dst_idx, b.vec_pack(lanes, BF16), 2 * vec)
        with b.scf_if(b.lnot(inside)):
            if spec.group:
                z = b.vec_pack([b.trunc_f32_to_bf16(b.const_f32(0.0))] * zeros_n, BF16)
                b.global_store_vN(ws_ptr, dst_idx, z, zeros_n)
            elif vec == 1:
                b.global_store_vN(ws_ptr, dst_idx, zero_v, 1)
            else:
                b.global_store_vN(ws_ptr, dst_idx, zero_v, vec)
    return b.kernel


def halo_pad_grid(h: int, d: int, n: int, ph: int, pd: int) -> tuple[int, int, int]:
    return (h + 2 * ph, d + 2 * pd, n)


def halo_pad_signature(spec: HaloPadSpec) -> list:
    return (
        SignatureBuilder()
        .ptr("x_ptr", "fp32")
        .ptr("ws_ptr", "bf16" if spec.group else "fp32")
        .scalar("dims", "i32")
        .scalar("hgt", "i32")
        .scalar("wc", "i32")
        .scalar("pd", "i32")
        .scalar("ph", "i32")
        .scalar("lead", "i32")
        .scalar("wpc", "i32")
        .scalar("dpn", "i32")
        .scalar("hpn", "i32")
        .scalar("x_bytes", "i32")
        .scalar("ws_bytes", "i32")
        .build()
    )


def halo_pad_spec_for(c: int, group: int) -> HaloPadSpec:
    """The halo binary for channel count ``c`` (the widest ``vec`` <= 4 that
    divides ``c``, a multiple of ``group`` when pre-splitting)."""
    vec = next(
        (v for v in (4, 2, 1) if c % v == 0 and (not group or v % group == 0)), 0
    )
    if not vec:
        raise ValueError(f"no halo pre-pass vector width for C={c}, group={group}")
    return HaloPadSpec(group=group, vec=vec)


def halo_pad_image_nbytes(n: int, d: int, h: int, w: int, c: int) -> int:
    """Bytes of the haloed image (fp32 or pre-split: 4 bytes per element),
    ``d``, ``h``, ``w`` already extended by the halos."""
    return ceil_div(4 * n * d * h * w * c, TF32_PRESPLIT_ALIGN) * TF32_PRESPLIT_ALIGN


def halo_problem(problem):
    """``problem`` as the halo-image wgrad kernel sees it: the input extents
    grown by the pads, the pads 0. The output extents are unchanged."""
    from dataclasses import replace

    kw = dict(Hi=problem.Hi + 2 * problem.pH, Wi=problem.Wi + 2 * problem.pW)
    kw.update(pH=0, pW=0)
    if problem.is_3d:
        kw.update(Di=problem.Di + 2 * problem.pD, pD=0)
    return replace(problem, **kw)


def halo_pad_launch_values(problem, src, ws, x_bytes: int, ws_bytes: int) -> dict:
    """Kernel arguments of the halo pre-pass of ``problem``'s X tensor."""
    d = problem.Di if problem.is_3d else 1
    pd = problem.pD if problem.is_3d else 0
    c, w = problem.C, problem.Wi
    return {
        "x_ptr": src,
        "ws_ptr": ws,
        "dims": d,
        "hgt": problem.Hi,
        "wc": w * c,
        "pd": pd,
        "ph": problem.pH,
        "lead": problem.pW * c,
        "wpc": (w + 2 * problem.pW) * c,
        "dpn": d + 2 * pd,
        "hpn": problem.Hi + 2 * problem.pH,
        "x_bytes": x_bytes,
        "ws_bytes": ws_bytes,
    }


def halo_pad_problem_grid(problem) -> tuple[int, int, int]:
    d = problem.Di if problem.is_3d else 1
    pd = problem.pD if problem.is_3d else 0
    return halo_pad_grid(problem.Hi, d, problem.N, problem.pH, pd)


def halo_image_nbytes(problem) -> int:
    """Bytes of the (fp32 or pre-split) halo image of ``problem``'s X."""
    hp = halo_problem(problem)
    d = hp.Di if hp.is_3d else 1
    return halo_pad_image_nbytes(hp.N, d, hp.Hi, hp.Wi, hp.C)


HALO_INT32_MAX = 2**31 - 1


@dataclass(frozen=True)
class HaloImage:
    """The zero-halo X image an ``x_halo_image`` wgrad kernel reads, and the
    launch contract that makes its unmasked loader safe.

    The uniform-decode loader of an ``x_halo_image`` kernel emits no bounds
    mask: every tap read of a valid output row must land inside the image.
    That holds only if the X kernarg really is the image of the tensor
    ``[N, D + 2 pD, H + 2 pH, W + 2 pW, C]`` built with the problem's own pads
    (the BF16x3 pre-split image of it, with ``tf32_global_presplit_b``), and
    the kernel launches on :func:`halo_problem`. A plain tensor, or an image
    built with other pads, would give in-bounds but wrong interior reads and
    reads past the allocation at the far edge, with no hardware containment
    where the loads are plain global loads or fold an offset into a 64-bit
    base.

    The only way to a launchable X operand is therefore this object: the
    launch plan builds the image with the halo pre-pass (``_halo_pad_launch``
    of ``benchmark_implicit_gemm_conv``), wraps the workspace in a
    ``HaloImage`` (:meth:`plan` checks the byte count against the haloed
    extents and the i32 bytes kernarg), and ``_cached_bind`` refuses an
    ``x_halo_image`` binary without one and re-checks the problem and buffer it
    is about to launch (:meth:`check_launch`). Image sizes past the i32
    kernarg are split into batch slices, one ``HaloImage`` each.
    """

    problem: object  # the un-haloed ConvProblem the image was built for
    ptr: int
    nbytes: int
    presplit_group: int = 0  # 0: fp32 image; >0: pre-split in chunks of this

    @classmethod
    def plan(cls, problem, ptr, nbytes: int, presplit_group: int = 0) -> "HaloImage":
        """The image of ``problem``'s X held in the ``nbytes`` at ``ptr``;
        raises ``ValueError`` if that is not exactly the haloed image."""
        want = halo_image_nbytes(problem)
        if want > HALO_INT32_MAX:
            raise ValueError(f"halo image of {want} bytes exceeds i32")
        if nbytes != want:
            raise ValueError(
                f"X buffer of {nbytes} bytes is not the halo image of "
                f"{problem.short()} ({want} bytes: [N, D+2pD, H+2pH, W+2pW, C] "
                f"with pads ({problem.pD if problem.is_3d else 0}, {problem.pH}, "
                f"{problem.pW}))"
            )
        return cls(problem, ptr, nbytes, presplit_group)

    @property
    def kernel_problem(self):
        """The problem the kernel launches on."""
        return halo_problem(self.problem)

    def check_launch(self, kernel_problem, x_ptr, x_nbytes: int, identity=None) -> None:
        """Raise ``ValueError`` unless a launch on ``kernel_problem`` with the
        X operand ``(x_ptr, x_nbytes)`` reads exactly this image, pre-split as
        ``identity`` expects (when given)."""
        if kernel_problem != self.kernel_problem:
            raise ValueError(
                "x_halo_image kernel must launch on the haloed problem "
                f"{self.kernel_problem.short()}, not {kernel_problem.short()}"
            )
        if x_ptr != self.ptr or x_nbytes != self.nbytes:
            raise ValueError(
                "x_halo_image kernel X operand is not the halo image "
                f"({x_nbytes} bytes, image {self.nbytes})"
            )
        if identity is not None:
            if bool(identity.tf32_global_presplit_b) != bool(self.presplit_group):
                raise ValueError(
                    "x_halo_image image and kernel disagree on the X pre-split: "
                    f"kernel tf32_global_presplit_b={identity.tf32_global_presplit_b}, "
                    f"image group={self.presplit_group}"
                )
            if self.presplit_group:
                want = tf32_presplit_identity_groups(identity)[1]
                if want != self.presplit_group:
                    raise ValueError(
                        f"x_halo_image X image is pre-split in chunks of "
                        f"{self.presplit_group}, the kernel reads chunks of {want}"
                    )
