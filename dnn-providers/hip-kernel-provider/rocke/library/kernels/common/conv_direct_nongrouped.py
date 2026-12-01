# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Direct non-grouped (``groups == 1``) convolution, NHWC layout.

Why a second direct-conv family
-------------------------------
:mod:`kernels.common.conv_direct_grouped` draws all of its parallelism from the
``groups`` axis: one wave owns one convolution group, and the accumulator tile is
``ceil(kpg/16)`` M-tiles deep.

This module is the ``groups == 1`` counterpart.  It keeps the property that
makes a direct conv beat implicit GEMM on 3x3 stride<=2 shapes: the input tile
is staged in LDS **once per channel chunk, with its halo**, and all ``KH*KW``
filter taps read shifted sub-tiles out of that one staged copy.  An
implicit-GEMM formulation re-reads the activations once per tap, so its A-side
traffic is ~``KH*KW`` times larger, and the L2 has to absorb that redundancy.

Shape of the computation
------------------------
Per workgroup, with M = output channels and N = output pixels::

    tile_k          output channels   (M, multiple of 32)
    tile_h x tile_w output pixels     (N, tile_w a multiple of 32)
    ck              input channels reduced per LDS stage

    for c0 in range(0, C, ck):          # runtime scf.for, accumulators carried
        stage X[(tile_h-1)*s+KH, (tile_w-1)*s+KW, ck] -> LDS   (halo included)
        stage W[tile_k, KH, KW, ck]                   -> LDS   (fragment order)
        for (r, s) in taps:             # Python-unrolled
            for m_tile, n_tile, k_atom:
                acc = mfma_f32_32x32xK(W_lds, X_lds, acc)

LDS layouts
-----------
``X`` is stored ``[pos][c]`` with ``pos = ih_lds * LDS_IN_W + iw_lds`` and a
channel stride of ``ck + lds_pad`` elements.  The pad is what keeps the 32 lanes of a
``ds_read_b128`` on distinct bank quads: with ``ck=16, pad=8`` the stride is
24 halves = 12 dwords, so lanes 0..7 land on bank quads 0,12,24,4,16,28,8,20 --
eight distinct quads covering the full 128-byte LDS service width.

fp32 storage (``dtype`` ``"fp32"`` / ``"tf32"``) keeps the same rule in bytes,
not elements: the pixel stride must be an *odd* number of 16-byte quads, so the
pad is 16 bytes = 4 floats (``ck + 4``; ``ck + 8`` floats is an even quad count
and 2-way conflicts). Re-derived for gfx950's 64 banks x 4 B, where a
``ds_read_b128`` serves 16 lanes per phase against a 256-byte bank window, with
:func:`rocke.analysis.lds.predict_lds_conflicts` on the B-fragment read (lane
address ``lane_lo * stride * c_stride + lane_hi * FRAG``, both 16-byte halves of
an 8-float fragment): pad 4 is conflict-free for the 32-wide atoms at stride 1,
and 2-way at stride 2 -- the floor every pad hits there, as for 16-bit (an even
multiplier of the pixel stride). The 16-wide atoms are 2-way at any pad with
fp32: their ``lane_hi`` lanes sit 32 bytes over and share a phase with the
``lane_hi = 0`` lanes. gfx942 predicts the same multiplicities. The pad is a
spec field (``lds_pad``, in elements); :func:`nongrouped_knobs` sweeps 4 for
fp32 storage, and the fp32 kernel name carries any other pad.

``W`` is stored **pre-swizzled into MFMA fragment order**: fragment slot
``((tap * M_TILES + m_tile) * KATOMS + k_atom) * 64 + lane`` holds exactly the
``FRAG`` elements that ``lane`` feeds to the MFMA.  Both the staging store and the
consuming read are then linear in ``lane``, so no padding is needed and neither
side can bank-conflict.  The staging thread's global read is ``FRAG`` contiguous
channels of one ``k_out`` row, which is what the KRSC layout makes contiguous.
An 8-float fragment is 32 bytes -- two ``ds_read_b128`` at a 32-byte lane stride,
which is 2-way conflicted -- so with fp32 storage the array is split into
``FRAG / 4`` planes of 16 bytes per slot (plane ``h`` holds floats ``4h..4h+3``
of every slot), and each ``ds_read_b128`` / ``ds_write_b128`` is again linear in
``lane`` at a 16-byte stride. 16-bit fragments are at most 16 bytes: one plane,
the layout above.

fp32 storage and TF32
---------------------
``problem.dtype`` ``"fp32"`` / ``"tf32"`` stores fp32 tensors (twice the LDS
bytes and global traffic of the 16-bit kernels for the same tile) and builds the
same K-contiguous ``FRAG``-element fragments. Each logical ``tile x tile`` atom
is then issued by :func:`kernels.common.conv_direct_grouped._mma_f32_logical`:
``"tf32"`` feeds TF32 operands (gfx950: one emulated 16x16x32 / 32x32x16 xf32
atom per 8-element fragment, three bf16 MFMAs; gfx942: native 16x16x8 / 32x32x4
xf32 atoms, 2 elements each), ``"fp32"`` the exact fp32 atoms (16x16x4 / 32x32x2).
A 4-element fragment (the 32x32x8 / 16x16x16 atoms) on gfx950 TF32 is
zero-padded to the 8-element atom -- correct but half wasted, so the sweep uses
the 8-element (wide-K) atoms for fp32 storage on both arches.

AOT kernel arguments
--------------------
The kernel takes the direct-conv kernarg block of
:func:`kernels.common.conv_abi.conv_direct_arg_names` (``direction="fwd"``):
batch, input and output extents, ``C`` (``p_total_c``), ``K`` (``p_total_k``)
and the NHWC / NHWK strides are runtime values, so one binary serves any image
size and any channel counts its tile divides. The filter (``KH``/``KW``),
``stride`` and ``PAD`` shape the staged halo and the unrolled tap loop, so they
stay build-time capabilities, like the tile geometry. Unlike the grouped
kernels this family does not bake ``C``/``K`` either: they only set the channel
loop's trip count and the store / staging masks.

Split-C and grouped modes
-------------------------
``split_c > 1`` splits the channel loop over that many workgroups per output
tile; each writes an fp32 partial sum into a packed ``[split_c, N, Ho, Wo, K]``
workspace bound to ``D``, and :func:`build_direct_conv_split_reduce` folds
the slabs into the output. It fills the device on small maps with deep
channel loops (7x7..12x12, C >= 512).

Conv + bias
-----------
``bias=True`` adds a per-output-channel bias (``kernels.conv.conv_bias``):
the kernel takes the ``Bias`` / ``Bias_bytes`` tail after the direct-conv
block and adds ``bias[k]`` to the fp32 accumulators before the one rounding to
the output dtype. With ``split_c > 1`` the conv pass declares the tail but
does not read it -- its slabs stay raw partial sums -- and the fold
(:class:`DirectSplitReduceSpec` with ``bias=True``) adds ``bias[k]`` exactly
once: the two passes launch with one shared kernarg block, so both carry the
tail.

``grouped=True`` serves ``groups > 1`` with the same pipeline: ``p_groups``
and the per-group channel counts are runtime, and a workgroup owns
``group_merge`` consecutive groups, run as one dense problem whose weights
are block-diagonal (off-diagonal fragments are staged as zeros). Merging is
what fills an MFMA from cpg = 4 or 8. The merged group is the innermost
coordinate of the cell axis, so the groups of one pixel tile -- which share
every cache line of its input pixels -- run back to back.

Software pipeline
-----------------
The global loads for chunk ``i+1`` are issued immediately after the barrier that
publishes chunk ``i``, and travel to the next iteration as loop-carried registers.
The MFMAs of chunk ``i`` therefore cover the DRAM latency of chunk ``i+1``.  The
tail iteration loads one chunk past ``C``; the result is discarded, and buffer
loads clamp rather than fault, so no masking is needed on that path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Tuple

from rocke.core.ir import (
    F32,
    IRBuilder,
    KernelDef,
    Value,
)
from rocke.helpers.io import smem_load_fragment

from kernels.common.conv_direct_grouped import (
    DirectConvProblem,
    _buf_load_vN,
    _buf_store_vN,
    _elem_bytes,
    _f32_mma_plan,
    _io_type,
    _is_f32_storage,
    _load_elems,
    _mfma,
    _mma_f32_logical,
    _store_from_f32,
    _trunc_f32,
    emit_direct_params,
)
from kernels.conv.conv_bias import add_conv_bias, conv_bias_rsrc, load_conv_bias_vec_f32

# Global load width for the activation staging path, in halves (dwordx4).
_X_LOAD_VEC = 8
# Bytes of one dwordx4 global access / ds_read_b128: the staging vector and the
# LDS alignment unit, whatever the element width.
_VEC_BYTES = 16
_NONGROUPED_DTYPES = ("fp16", "bf16", "fp32", "tf32")


def _x_load_vec(dtype: str) -> int:
    """Elements per activation staging load (one dwordx4): 8 halves, 4 floats."""
    return _VEC_BYTES // _elem_bytes(dtype)


def default_lds_pad(dtype: str) -> int:
    """The bank-conflict-free activation pad for ``dtype``, in elements (16 bytes).

    See the module docstring: 8 halves for fp16 / bf16, 4 floats for fp32 / tf32.
    """
    return _VEC_BYTES // _elem_bytes(dtype)


# Kernel-name flag per dtype. fp16 has none (the historical names); fp32 storage
# needs one or its binaries would collide with the fp16 names.
_DTYPE_FLAG = {"fp16": "", "bf16": "bf16", "fp32": "fp32", "tf32": "tf32"}

# Byte offset every masked-out buffer access is redirected to (see
# build_direct_conv_nongrouped): the staging loads that fall outside the image
# or past K, and the epilogue stores that fall outside the output. A buffer
# access whose offset is at or past num_records is dropped (a load returns
# zero), so every operand tensor must end at or below this offset, and
# ``_OOB_BASE + chunk offset`` must still fit in i32 --
# DirectNongroupedConvSpec.validate() enforces both. The tensor sizes are
# runtime values in the AOT kernel, so this is a launch-time contract: the
# spec has to be validated against the problem it is launched on.
_OOB_BASE = 0x7F000000
_I32_MAX = (1 << 31) - 1

# Atom name -> (tile, K, frag). All supported atoms are square (M == N == tile),
# which is what lets one code path serve them: a lane's operand row/column is
# ``lane % tile`` and its K slice is ``(lane // tile) * frag``. ``frag`` is the
# per-lane operand width in elements (halves, or floats with fp32 storage), and
# ``tile * tile / 64`` accumulator floats per lane follow from the shape.
#
# The 16-wide atoms exist for output widths that are not a multiple of 32: with
# a 32-wide pixel tile the last tile in each row computes columns past ``Wo``,
# and that wasted MFMA work is spread over every block of the row.
_ATOMS = {
    "32x32x16": (32, 16, 8),
    "32x32x8": (32, 8, 4),
    "16x16x32": (16, 32, 8),
    "16x16x16": (16, 16, 4),
}


@dataclass(frozen=True)
class DirectNongroupedConvSpec:
    """One concrete non-grouped direct-conv kernel configuration.

    ``problem.groups`` must be 1; the grouped families in
    :mod:`kernels.common.conv_direct_grouped` cover ``groups > 1``.
    """

    problem: DirectConvProblem
    name: str = "direct_conv_nongrouped"

    tile_h: int = 16  # output rows per workgroup
    tile_w: int = 32  # output cols per workgroup (multiple of 32)
    tile_k: int = 128  # output channels per workgroup (multiple of 32)
    ck: int = 16  # input channels staged per LDS chunk

    waves_m: int = 2  # waves splitting tile_k
    waves_n: int = 4  # waves splitting tile_h (each keeps all tile_w columns)

    atom: str = "32x32x16"
    wave_size: int = 64
    # Extra elements on the LDS activation channel stride. 8 is the conflict-free
    # pad for 16-bit dtypes; fp32 storage wants 4 (default_lds_pad), which
    # nongrouped_knobs sweeps.
    lds_pad: int = 8

    # Grid swizzle. The launch grid is flattened to 1-D and remapped so that the
    # workgroups a single XCD receives share operands. ``swizzle_wgm`` is the
    # number of *channel* tiles grouped per spatial cell: wgm = n_k_tiles walks
    # every output-channel tile of one spatial cell back to back (activation tile
    # loaded into that XCD's L2 once), wgm = 1 walks every spatial cell of one
    # channel tile (weight slab loaded once). Intermediate values trade between.
    chiplet_swizzle: bool = True
    swizzle_wgm: int = 8
    chiplet_chunk: int = 64
    num_xcds: int = 8

    # Ping-pong the staged tiles across two LDS buffers. Single-buffered, the
    # channel loop needs two barriers per chunk with nothing but ds_writes
    # between them; ping-ponged, chunk i+1 is written while chunk i is still
    # feeding MFMAs and one barrier per chunk suffices. Costs 2x LDS.
    double_buffer: bool = False
    # ``iglp_opt`` level for the channel loop, or None to leave the backend
    # scheduler alone. 0 is the canned GEMM MFMA/memory interleave.
    iglp: "int | None" = None
    # ``amdgpu-waves-per-eu`` occupancy hint. The prefetch registers carried
    # across the channel loop can push register use high enough to leave one
    # wave per SIMD, which leaves nothing to cover the barriers per chunk.
    waves_per_eu: "int | None" = None
    # Split the input-channel reduction over ``split_c`` workgroups per output
    # tile. Each writes its fp32 partial sum into slab ``split`` of an
    # ``[split_c, N, Ho, Wo, K]`` workspace bound to ``D``, and
    # :func:`build_direct_conv_split_reduce` folds the slabs into the output.
    # This is the lever for small images with many channels (7x7..12x12 maps,
    # C >= 512), where one workgroup per output tile leaves most CUs idle and
    # each walks a long serial channel loop.
    split_c: int = 1
    # Grouped convolution (``groups >= 1``, channel counts per group runtime).
    # A workgroup owns ``group_merge`` consecutive groups and runs them as one
    # dense problem of ``group_merge * cpg`` input and ``group_merge * kpg``
    # output channels whose weights are block-diagonal: the off-diagonal
    # weight fragments are staged as zeros. Merging is what lets a small
    # ``cpg`` (4, 8) fill an MFMA's K and M; it multiplies the MFMA work by
    # ``group_merge`` but not the memory traffic, and these layers are
    # memory-bound. ``grouped=False`` is the dense (``groups == 1``) kernel.
    grouped: bool = False
    group_merge: int = 1
    # Conv + bias forward: take the Bias / Bias_bytes kernarg tail and add
    # bias[k] to the fp32 accumulators before the store. A split_c > 1 conv
    # pass only declares the tail (the fold adds the bias; see the module
    # docstring).
    bias: bool = False

    # ---- derived geometry -------------------------------------------------

    @property
    def atom_tile(self) -> int:
        """MFMA M == N (channels per M-tile, pixels per N-tile)."""
        return _ATOMS[self.atom][0]

    @property
    def atom_k(self) -> int:
        return _ATOMS[self.atom][1]

    @property
    def frag(self) -> int:
        """Elements per lane in an A/B operand fragment."""
        return _ATOMS[self.atom][2]

    @property
    def elem_bytes(self) -> int:
        """Bytes per stored element: 2 for fp16 / bf16, 4 for fp32 / tf32."""
        return _elem_bytes(self.problem.dtype)

    @property
    def x_load_vec(self) -> int:
        """Elements per activation staging load (one dwordx4)."""
        return _x_load_vec(self.problem.dtype)

    @property
    def w_planes(self) -> int:
        """LDS planes of the weight array: one per 16 bytes of a fragment."""
        return max(1, self.frag * self.elem_bytes // _VEC_BYTES)

    @property
    def acc_per_lane(self) -> int:
        t = self.atom_tile
        return t * t // self.wave_size

    @property
    def n_col_blocks(self) -> int:
        return self.tile_w // self.atom_tile

    @property
    def merged_c(self) -> int:
        """Input channels one workgroup reduces over (``cpg`` x merge)."""
        return self.problem.cpg * (self.group_merge if self.grouped else 1)

    @property
    def merged_k(self) -> int:
        """Output channels one workgroup's channel tiles span."""
        return self.problem.kpg * (self.group_merge if self.grouped else 1)

    @property
    def w_vec(self) -> int:
        """Channels per weight staging load. A merged block's fragment can
        straddle two groups when ``cpg`` is 4, so it is loaded (and masked) in
        halves of 4 channels."""
        return 4 if self.grouped and self.group_merge > 1 else self.frag

    @property
    def m_tiles_total(self) -> int:
        return self.tile_k // self.atom_tile

    @property
    def k_atoms(self) -> int:
        return self.ck // self.atom_k

    @property
    def rows_per_wave(self) -> int:
        return self.tile_h // self.waves_n

    @property
    def m_tiles_per_wave(self) -> int:
        return self.m_tiles_total // self.waves_m

    @property
    def n_tiles_per_wave(self) -> int:
        return self.rows_per_wave * self.n_col_blocks

    @property
    def threads_per_block(self) -> int:
        return self.waves_m * self.waves_n * self.wave_size

    @property
    def lds_in_h(self) -> int:
        p = self.problem
        return (self.tile_h - 1) * p.stride + (p.KH - 1) * p.dil_h + 1

    @property
    def lds_in_w(self) -> int:
        p = self.problem
        return (self.tile_w - 1) * p.stride + (p.KW - 1) * p.dil_w + 1

    @property
    def c_stride(self) -> int:
        """LDS channel stride of the staged activation tile, in elements."""
        return self.ck + self.lds_pad

    @property
    def lds_x_halves(self) -> int:
        """Elements of the staged activation tile (halves for 16-bit dtypes)."""
        return self.lds_in_h * self.lds_in_w * self.c_stride

    @property
    def lds_w_halves(self) -> int:
        """Elements of the staged weight tile (halves for 16-bit dtypes)."""
        p = self.problem
        return self.tile_k * p.KH * p.KW * self.ck

    @property
    def lds_bytes(self) -> int:
        # + one scratch fragment per array (see build_direct_conv_nongrouped).
        one = self.lds_x_halves + self.x_load_vec + self.lds_w_halves + self.frag
        return self.elem_bytes * one * (2 if self.double_buffer else 1)

    @property
    def acc_vgprs(self) -> int:
        """f32 accumulator registers per lane."""
        return self.m_tiles_per_wave * self.n_tiles_per_wave * self.acc_per_lane

    @property
    def tile_counts(self) -> Tuple[int, int, int]:
        """``(n_w_tiles, n_h_tiles, n_k_tiles)``."""
        p = self.problem
        return (
            (p.Wo + self.tile_w - 1) // self.tile_w,
            (p.Ho + self.tile_h - 1) // self.tile_h,
            (self.merged_k + self.tile_k - 1) // self.tile_k,
        )

    def grid(self) -> Tuple[int, int, int]:
        n_wt, n_ht, n_kt = self.tile_counts
        n_mg = self.problem.groups // self.group_merge if self.grouped else 1
        return (n_wt * n_ht * self.problem.N * n_mg * n_kt * self.split_c, 1, 1)

    @property
    def workspace_bytes(self) -> int:
        """Bytes of the fp32 ``[split_c, N, Ho, Wo, K]`` partial-sum workspace
        a ``split_c > 1`` kernel writes (0 when it writes the output directly)."""
        if self.split_c == 1:
            return 0
        p = self.problem
        return 4 * self.split_c * p.N * p.Ho * p.Wo * p.total_k

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        return kernel_name_join(
            self.name,
            p.short(),
            f"d{p.dil_h}x{p.dil_w}" if p.is_dilated else "",
            f"t{self.tile_h}x{self.tile_w}x{self.tile_k}",
            f"ck{self.ck}",
            f"w{self.waves_m}x{self.waves_n}",
            f"a{self.atom}",
            f"g{self.swizzle_wgm}" if self.chiplet_swizzle else "gnone",
            "db" if self.double_buffer else "",
            f"iglp{self.iglp}" if self.iglp is not None else "",
            f"we{self.waves_per_eu}" if self.waves_per_eu is not None else "",
            f"sc{self.split_c}" if self.split_c > 1 else "",
            f"grp{self.group_merge}" if self.grouped else "",
            # fp32 storage only: a pad other than the conflict-free default.
            # (16-bit names never carried the pad; they keep their names.)
            (
                f"p{self.lds_pad}"
                if p.dtype in ("fp32", "tf32")
                and self.lds_pad != default_lds_pad(p.dtype)
                else ""
            ),
            "cbias" if self.bias else "",
            _DTYPE_FLAG.get(p.dtype, p.dtype),
        )

    def validate(self) -> None:
        p = self.problem
        if p.dtype not in _NONGROUPED_DTYPES:
            raise ValueError(
                f"DirectNongroupedConvSpec: unsupported dtype {p.dtype!r} "
                f"(expected one of {list(_NONGROUPED_DTYPES)})"
            )
        if _is_f32_storage(p.dtype) and (self.grouped or self.split_c != 1):
            # The grouped-halo and split-C variants stage and reduce 16-bit
            # data only; fp32 storage is wired through the plain kernel.
            raise ValueError(
                f"DirectNongroupedConvSpec: {p.dtype} storage supports the plain "
                f"kernel only (grouped=False, split_c=1); got grouped="
                f"{self.grouped}, split_c={self.split_c}"
            )
        if not self.grouped and p.groups != 1:
            raise ValueError(
                f"DirectNongroupedConvSpec is the groups==1 family (got groups={p.groups}); "
                f"use conv_direct_grouped for grouped shapes"
            )
        if self.grouped and p.groups < 1:
            raise ValueError(f"grouped=True needs groups >= 1 (got groups={p.groups})")
        if self.grouped and (self.group_merge < 1 or p.groups % self.group_merge != 0):
            raise ValueError(
                f"group_merge {self.group_merge} must be positive and divide "
                f"groups {p.groups}"
            )
        if not self.grouped and self.group_merge != 1:
            raise ValueError(f"group_merge {self.group_merge} needs grouped=True")
        if self.atom not in _ATOMS:
            raise ValueError(
                f"unknown atom {self.atom!r}; expected one of {list(_ATOMS)}"
            )
        if (
            self.tile_h <= 0
            or self.tile_w <= 0
            or self.tile_k <= 0
            or self.ck <= 0
            or self.waves_m <= 0
            or self.waves_n <= 0
            or self.wave_size <= 0
            or p.stride <= 0
            or p.cpg <= 0
            or p.kpg <= 0
        ):
            # Checked before any derived geometry: those divide by these. A
            # positive C is also what lets the kernel assume its channel loop
            # runs at least once.
            raise ValueError(
                "DirectNongroupedConvSpec: tile, wave, stride and channel "
                "parameters must be positive"
            )
        if p.dil_h < 1 or p.dil_w < 1:
            raise ValueError(
                f"DirectNongroupedConvSpec: dilation must be positive "
                f"(got {p.dil_h}x{p.dil_w})"
            )
        t = self.atom_tile
        if self.tile_w % t != 0:
            raise ValueError(f"tile_w must be a multiple of {t} (got {self.tile_w})")
        if self.tile_k % t != 0:
            raise ValueError(f"tile_k must be a multiple of {t} (got {self.tile_k})")
        if self.tile_h % self.waves_n != 0:
            raise ValueError(
                f"tile_h {self.tile_h} not divisible by waves_n {self.waves_n}"
            )
        if self.m_tiles_total % self.waves_m != 0:
            raise ValueError(
                f"tile_k/{self.atom_tile} = {self.m_tiles_total} not divisible by "
                f"waves_m {self.waves_m}"
            )
        if self.ck % self.atom_k != 0:
            raise ValueError(f"ck {self.ck} not divisible by atom K {self.atom_k}")
        # Elements per dwordx4: 8 halves, 4 floats.
        xv = self.x_load_vec
        if self.ck % xv != 0:
            raise ValueError(f"ck {self.ck} not divisible by {xv}")
        if self.merged_c % self.ck != 0:
            raise ValueError(f"C {self.merged_c} not divisible by ck {self.ck}")
        if self.merged_k % self.atom_tile != 0:
            raise ValueError(
                f"K {self.merged_k} must be a multiple of {self.atom_tile} "
                f"(got {self.merged_k})"
            )
        if self.merged_c % xv != 0:
            raise ValueError(f"C {self.merged_c} must be a multiple of {xv}")
        if self.grouped and p.cpg % self.w_vec != 0:
            raise ValueError(
                f"cpg {p.cpg} must be a multiple of the {self.w_vec}-channel "
                f"weight load"
            )
        if self.threads_per_block > 1024:
            raise ValueError(f"threads_per_block {self.threads_per_block} > 1024")
        if self.lds_pad < 0 or self.lds_pad % xv != 0:
            # A negative pad shrinks the pixel stride below the ck elements each
            # pixel stages, so neighbouring pixels overlap in LDS. The 16-byte
            # LDS store/load is emitted with align 16, so the pixel stride
            # (ck + lds_pad elements) must be a multiple of 16 bytes: 8 halves,
            # 4 floats.
            raise ValueError(
                f"lds_pad must be a non-negative multiple of {xv} to keep "
                f"ds_read_b128 aligned (got {self.lds_pad})"
            )
        if self.swizzle_wgm < 1:
            raise ValueError(f"swizzle_wgm must be >= 1 (got {self.swizzle_wgm})")
        if self.iglp is not None and self.iglp < 0:
            raise ValueError(f"iglp must be None or >= 0 (got {self.iglp})")
        if self.waves_per_eu is not None and self.waves_per_eu < 1:
            raise ValueError(
                f"waves_per_eu must be None or >= 1 (got {self.waves_per_eu})"
            )
        if self.grid()[0] > _I32_MAX:
            # The kernel decodes its tile from a flat 1-D block id and computes
            # the workgroup count in i32; past gridDim.x's 2**31 - 1 limit both
            # the launch and that product would overflow. (The D-size bound
            # below implies this one; it is checked on its own so the reason
            # names the real limit.)
            raise ValueError(
                f"flattened grid of {self.grid()[0]} workgroups exceeds "
                f"{_I32_MAX}: grow the tile or split the batch"
            )
        eb = self.elem_bytes
        a_bytes = eb * p.N * p.H * p.W * p.total_c
        b_bytes = eb * p.total_k * p.KH * p.KW * p.cpg
        d_bytes = eb * p.N * p.Ho * p.Wo * p.total_k
        if max(a_bytes, b_bytes, d_bytes) > _OOB_BASE:
            # Masked staging loads and epilogue stores go to _OOB_BASE and rely
            # on it being past num_records; a larger tensor would hand the
            # loads real data and take the stores.
            raise ValueError(
                f"tensors must fit below the {_OOB_BASE:#x}-byte masked-access "
                f"offset (A {a_bytes} B, B {b_bytes} B, D {d_bytes} B)"
            )
        # fp32 storage also reads a fragment as dwordx4 pieces up to 16 bytes
        # past the chunk offset (_load_elems); 16-bit loads are one access.
        tail = _VEC_BYTES if eb == 4 else 0
        if _OOB_BASE + eb * (p.total_c + self.ck) + tail > _I32_MAX:
            # The last prefetch runs one chunk (two when double-buffered) past C.
            raise ValueError(
                f"C {p.cpg} too large: the masked-load offset plus the channel "
                f"offset would overflow i32"
            )
        if self.split_c < 1:
            raise ValueError(f"split_c must be >= 1 (got {self.split_c})")
        if self.merged_c // self.ck < self.split_c:
            # Every split owns at least one whole chunk: the channel loop
            # assumes it runs at least once.
            raise ValueError(
                f"C {self.merged_c} has {self.merged_c // self.ck} chunks of "
                f"ck={self.ck}, fewer than split_c={self.split_c}"
            )
        if self.workspace_bytes > _OOB_BASE:
            raise ValueError(
                f"split_c={self.split_c} workspace of {self.workspace_bytes} B "
                f"exceeds the {_OOB_BASE:#x}-byte masked-access offset"
            )
        if self.acc_vgprs > 256:
            # A lane cannot hold more than the 256-entry accumulator file; past
            # that the config is not merely slow, it makes the backend
            # scheduler blow up (a 2048-accumulator tile hung the compiler).
            raise ValueError(
                f"accumulator tile needs {self.acc_vgprs} registers per lane "
                f"(max 256): shrink tile_k/tile_h/tile_w or add waves"
            )


def is_valid_nongrouped_spec(
    spec: DirectNongroupedConvSpec, arch: str = "gfx950"
) -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for ``spec`` on ``arch`` without raising."""
    from rocke.core.arch import ArchTarget

    try:
        target = ArchTarget.from_gfx(arch)
    except KeyError as e:  # pragma: no cover - arch table lookup
        return False, str(e)

    # Everything past the arch lookup stays inside the try: the arch-table
    # queries are part of the no-raise contract too, not just validate().
    try:
        spec.validate()
        p = spec.problem
        if p.stride not in (1, 2):
            return False, f"stride {p.stride} is not supported (expected 1 or 2)"
        t, k = spec.atom_tile, spec.atom_k
        if _is_f32_storage(p.dtype):
            # The logical atom is issued on the arch's fp32 / TF32 catalog atoms
            # (split, or zero-padded) -- see _mma_f32_logical.
            if _f32_mma_plan(arch, p.dtype, t, spec.frag) is None:
                return (
                    False,
                    f"no {t}x{t} {p.dtype} MMA atom on {arch} for the "
                    f"{spec.atom} fragment",
                )
        else:
            ab = "bf16" if p.dtype == "bf16" else "f16"
            if not target.mma.has_shape(
                a_dtype=ab, b_dtype=ab, c_dtype="fp32", m=t, n=t, k=k
            ):
                return False, f"missing mfma_f32_{spec.atom}_{ab} on {arch}"
        if spec.wave_size != target.wave_size:
            return (
                False,
                f"wave_size {spec.wave_size} != {arch} wave {target.wave_size}",
            )
        if spec.threads_per_block > target.max_threads_per_block:
            return (
                False,
                f"threads_per_block {spec.threads_per_block} exceeds arch limit",
            )
        if not target.fits_lds(spec.lds_bytes):
            return (
                False,
                f"LDS {spec.lds_bytes} B exceeds {target.lds_capacity_bytes} B",
            )
    except (ValueError, KeyError) as e:
        return False, str(e)
    return True, "ok"


# ---------------------------------------------------------------------------
# Register budget
# ---------------------------------------------------------------------------

# SIMDs per CU on CDNA: a block's waves are spread over them, so a block of
# more than four waves puts several on one SIMD and they split its registers.
_SIMDS_PER_CU = 4
# Share of a wave's register budget the estimate of nongrouped_live_regs may
# fill. The estimate counts only the big arrays; addresses, loop state and the
# scheduler's temporaries take the rest. Calibrated on the gfx950 AOT grid
# (both strides, waves_per_eu unset): past 0.8 configs start to spill, below it
# none do.
_REG_BUDGET_FILL = 0.8


def _is_emulated_tf32(spec: DirectNongroupedConvSpec, arch: "str | None") -> bool:
    """True when ``spec`` issues TF32 through the BF16x3 emulation on ``arch``."""
    if arch is None or spec.problem.dtype != "tf32":
        return False
    try:
        plan = _f32_mma_plan(arch, "tf32", spec.atom_tile, spec.frag)
    except KeyError:
        return False
    return plan is not None and not plan[0].is_native


def nongrouped_live_regs(
    spec: DirectNongroupedConvSpec, arch: "str | None" = None
) -> int:
    """Estimated registers per lane live across the channel loop.

    The accumulators, the prefetched staging loads carried to the next
    iteration, and the operand fragments of one ``(k_atom, s)`` step: the
    activation fragments of every input row of the wave window (all ``KH`` tap
    rows reuse them) and one weight fragment per channel tile.

    Registers follow bytes: a fragment of ``frag`` elements costs ``frag / 2``
    registers with 16-bit storage and ``frag`` with fp32 storage; a staging load
    is one dwordx4 (4 registers) either way. With ``arch`` given, TF32 on an
    emulating arch (gfx950: BF16x3) adds the split of every live operand
    fragment -- a bf16 "big" and a bf16 "small" half, together as many
    registers as the fp32 fragment -- since the backend splits each fragment
    once and reuses it across the taps and tiles that share it.
    """
    p = spec.problem
    threads = spec.threads_per_block
    xv = spec.x_load_vec
    x_vecs = spec.lds_in_h * spec.lds_in_w * (spec.ck // xv)
    w_slots = p.KH * p.KW * spec.m_tiles_total * spec.k_atoms * spec.wave_size
    x_passes = -(-x_vecs // threads)
    w_passes = -(-w_slots // threads)
    frag_regs = spec.frag * spec.elem_bytes // 4
    prefetch = x_passes * (xv * spec.elem_bytes // 4) + w_passes * frag_regs
    in_rows = (spec.rows_per_wave - 1) * p.stride + (p.KH - 1) * p.dil_h + 1
    b_frags = in_rows * spec.n_col_blocks * frag_regs
    a_frags = spec.m_tiles_per_wave * frag_regs
    split = b_frags + a_frags if _is_emulated_tf32(spec, arch) else 0
    return spec.acc_vgprs + prefetch + b_frags + a_frags + split


def nongrouped_register_reason(
    spec: DirectNongroupedConvSpec, arch: str = "gfx950"
) -> "str | None":
    """Why ``spec`` would spill registers on ``arch``, or None if it fits.

    Not a validity rule -- a spilling kernel is still correct -- but a spilled
    MFMA loop is slow and takes the backend scheduler a minute or more to
    compile, so a sweep should not spend a build on it. Two limits:

    * the accumulators must leave room in the accumulator register file: a tile
      that fills all of it spills even with plenty of the unified budget left;
    * :func:`nongrouped_live_regs` must fit ``_REG_BUDGET_FILL`` of the
      registers one wave gets when the block's waves share the SIMDs.

    ``waves_per_eu`` is not modelled: the backend treats it as a hint and
    mostly overrides it, so it neither predicts nor prevents a spill.
    """
    from rocke.core.arch import ArchTarget

    limits = ArchTarget.from_gfx(arch).limits
    if spec.acc_vgprs >= limits.agprs:
        return (
            f"{spec.acc_vgprs} accumulator registers fill the {limits.agprs}-entry "
            f"accumulator file"
        )
    waves = spec.threads_per_block // spec.wave_size
    budget = limits.vgprs // -(-waves // _SIMDS_PER_CU)
    live = nongrouped_live_regs(spec, arch)
    if live > _REG_BUDGET_FILL * budget:
        return (
            f"~{live} live registers per lane exceed {_REG_BUDGET_FILL:.0%} of the "
            f"{budget} a wave gets with {waves} waves per block"
        )
    return None


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------

# Swept geometry. ``tile_w`` is not in this table because the useful values
# depend on ``Wo``: when ``Wo`` is not a multiple of ``tile_w``, the last tile in
# each row spends MFMA work on pixels past the image edge.
# ``tile_h`` stops at 8 because a shorter tile re-reads a larger share of halo
# rows per output row (``KH - 1`` extra rows amortised over ``tile_h``).
_SWEEP_TILE_H = (8, 16)
_SWEEP_TILE_K = (32, 64, 128, 256)
_SWEEP_CK = (16, 32, 64)
# fp32 storage doubles the staged bytes: ck=64 mostly fails fits_lds (and what
# fits leaves little room for tile_k), so the fp32 / tf32 grid stops at 32.
_SWEEP_CK_F32 = (16, 32)
_SWEEP_WAVES = ((2, 2), (1, 4), (2, 4), (4, 2), (1, 8))
# Per MFMA tile size, the atoms to sweep in order of preference: the widest-K
# atom the target has wins (fewer MFMAs per chunk), so gfx950 sweeps
# 32x32x16 / 16x16x32 and gfx942 -- which has neither -- 32x32x8 / 16x16x16.
# fp32 storage takes the first whose 8-element fragment the arch issues without
# zero-padding: the wide-K atoms on both arches (gfx950 TF32: one emulated
# xf32 atom; gfx942 TF32: four native xf32 atoms; fp32: the exact fp32 atoms).
_SWEEP_ATOMS = (("32x32x16", "32x32x8"), ("16x16x32", "16x16x16"))


def _sweep_ck(dtype: str) -> "tuple[int, ...]":
    return _SWEEP_CK_F32 if _is_f32_storage(dtype) else _SWEEP_CK


def _sweep_atoms(arch: str, dtype: str) -> "list[str]":
    """The preferred supported atom of each tile size on ``arch``."""
    from rocke.core.arch import ArchTarget

    target = ArchTarget.from_gfx(arch)
    f32 = _is_f32_storage(dtype)
    ab = "bf16" if dtype == "bf16" else "f16"
    out = []
    for prefs in _SWEEP_ATOMS:
        for atom in prefs:
            t, k, frag = _ATOMS[atom]
            if f32:
                plan = _f32_mma_plan(arch, dtype, t, frag)
                ok = plan is not None and plan[2] == 0
            else:
                ok = target.mma.has_shape(
                    a_dtype=ab, b_dtype=ab, c_dtype="fp32", m=t, n=t, k=k
                )
            if ok:
                out.append(atom)
                break
    return out


def tile_w_candidates(Wo: int, atom_tile: int, max_mult: int = 6) -> "list[int]":
    """Widths worth trying for ``Wo`` with an ``atom_tile``-wide MFMA N dimension.

    Prefers widths that tile ``Wo`` with no wasted columns; if none do, falls
    back to the widths with the least waste (all of them: at Wo=56 a 16-, a 32-
    and a 64-wide tile all compute 64 columns) so the shape is still covered.
    """
    cands = [atom_tile * m for m in range(1, max_mult + 1)]
    exact = [w for w in cands if Wo % w == 0]
    if exact:
        return exact
    least = min(-(-Wo // w) * w for w in cands)
    return [w for w in cands if -(-Wo // w) * w == least]


def nongrouped_knobs(
    arch: str,
    dtype: str,
    *,
    Wo: "int | None" = None,
    iglp: "tuple[int | None, ...]" = (0,),
    waves_per_eu: "tuple[int | None, ...]" = (None, 3),
    swizzle_wgm: "tuple[int, ...]" = (8,),
) -> "Iterator[dict]":
    """The swept :class:`DirectNongroupedConvSpec` geometry, as spec kwargs.

    With ``Wo`` the widths are the :func:`tile_w_candidates` of that output
    width -- what a sweep for one shape needs. Without it every width up to
    six atoms is produced: the shape-independent grid an AOT cache builds, since
    a cached binary serves any ``Wo`` and the run side picks the widths that fit
    the shape. Unvalidated: :func:`is_valid_nongrouped_spec` drops what a given
    problem or arch cannot run.

    fp32 / tf32 knobs also set ``lds_pad`` to the 4-float conflict-free pad
    (:func:`default_lds_pad`); 16-bit knobs leave it at the spec default.
    """
    import itertools

    extra = {"lds_pad": default_lds_pad(dtype)} if _is_f32_storage(dtype) else {}
    for atom in _sweep_atoms(arch, dtype):
        at = _ATOMS[atom][0]
        widths = (
            tile_w_candidates(Wo, at)
            if Wo is not None
            else [at * m for m in range(1, 7)]
        )
        for tw in widths:
            for th, tk, ck, (wm, wn), wgm, ig, we in itertools.product(
                _SWEEP_TILE_H,
                _SWEEP_TILE_K,
                _sweep_ck(dtype),
                _SWEEP_WAVES,
                swizzle_wgm,
                iglp,
                waves_per_eu,
            ):
                yield dict(
                    tile_h=th,
                    tile_w=tw,
                    tile_k=tk,
                    ck=ck,
                    waves_m=wm,
                    waves_n=wn,
                    atom=atom,
                    swizzle_wgm=wgm,
                    iglp=ig,
                    waves_per_eu=we,
                    **extra,
                )


# Split-C grid: the degrees, and the geometry they are crossed with. A split
# pays off when the unsplit grid leaves CUs idle -- small maps (one or two
# pixel tiles per row) with deep channel loops -- so only the narrow tiles
# those shapes want are crossed with it. The heights let a 12-row map fit one
# tile (or three) instead of padding it to 16 rows.
_SPLIT_C = (2, 4, 8, 16)
_SPLIT_TILE_H = (4, 8, 12)
_SPLIT_TILE_K = (32, 64)
_SPLIT_CK = (32, 64)
_SPLIT_WIDTH_ATOMS = (1, 2)


def nongrouped_split_knobs(
    arch: str,
    dtype: str,
    *,
    Wo: "int | None" = None,
    waves_per_eu: "tuple[int | None, ...]" = (None, 3),
) -> "Iterator[dict]":
    """The ``split_c > 1`` part of the swept grid, as spec kwargs.

    As :func:`nongrouped_knobs`, ``Wo`` narrows the widths to those that fit
    one shape; without it the shape-independent AOT widths are produced.
    """
    import itertools

    if _is_f32_storage(dtype):
        return  # fp32 / tf32 storage runs the plain kernel only (see validate)

    for atom in _sweep_atoms(arch, dtype):
        at = _ATOMS[atom][0]
        widths = [at * m for m in _SPLIT_WIDTH_ATOMS]
        if Wo is not None:
            widths = [w for w in widths if w in tile_w_candidates(Wo, at)]
        for tw in widths:
            for sc, th, tk, ck, (wm, wn), we in itertools.product(
                _SPLIT_C,
                _SPLIT_TILE_H,
                _SPLIT_TILE_K,
                _SPLIT_CK,
                _SWEEP_WAVES,
                waves_per_eu,
            ):
                yield dict(
                    tile_h=th,
                    tile_w=tw,
                    tile_k=tk,
                    ck=ck,
                    waves_m=wm,
                    waves_n=wn,
                    atom=atom,
                    swizzle_wgm=8,
                    iglp=0,
                    waves_per_eu=we,
                    split_c=sc,
                )


# Grouped grid (``grouped=True``): memory-bound layers, so narrow channel
# tiles and short pixel tiles, crossed with the merge degrees that fill an
# MFMA from a small cpg (4 x 8, 8 x 4, ...).
_GROUPED_MERGE = (1, 2, 4, 8, 16)
_GROUPED_TILE_H = (4, 8, 16)
_GROUPED_TILE_K = (32, 64)
_GROUPED_CK = (16, 32, 64)
_GROUPED_WAVES = ((1, 2), (2, 2), (1, 4), (2, 4))


def grouped_knobs(
    arch: str,
    dtype: str,
    *,
    Wo: "int | None" = None,
    waves_per_eu: "tuple[int | None, ...]" = (None, 3),
) -> "Iterator[dict]":
    """The swept ``grouped=True`` geometry, as spec kwargs (see
    :func:`nongrouped_knobs` for ``Wo``)."""
    import itertools

    if _is_f32_storage(dtype):
        return  # fp32 / tf32 storage runs the plain kernel only (see validate)

    for atom in _sweep_atoms(arch, dtype):
        at = _ATOMS[atom][0]
        widths = [at, 2 * at]
        if Wo is not None:
            widths = [w for w in widths if w in tile_w_candidates(Wo, at)] or [
                tile_w_candidates(Wo, at)[0]
            ]
        for tw in widths:
            for gm, th, tk, ck, (wm, wn), we in itertools.product(
                _GROUPED_MERGE,
                _GROUPED_TILE_H,
                _GROUPED_TILE_K,
                _GROUPED_CK,
                _GROUPED_WAVES,
                waves_per_eu,
            ):
                yield dict(
                    tile_h=th,
                    tile_w=tw,
                    tile_k=tk,
                    ck=ck,
                    waves_m=wm,
                    waves_n=wn,
                    atom=atom,
                    swizzle_wgm=8,
                    iglp=0,
                    waves_per_eu=we,
                    grouped=True,
                    group_merge=gm,
                )


def nongrouped_specs(
    problem: DirectConvProblem,
    *,
    arch: str = "gfx950",
    name: str = "direct_conv_nongrouped",
    iglp: "tuple[int | None, ...]" = (0,),
    waves_per_eu: "tuple[int | None, ...]" = (None, 3),
    swizzle_wgm: "tuple[int, ...]" = (8,),
    split: bool = False,
) -> "list[DirectNongroupedConvSpec]":
    """Every valid :class:`DirectNongroupedConvSpec` worth benchmarking for ``problem``.

    Deduplicated by kernel name, so callers can compile the list directly.
    ``split`` adds the ``split_c > 1`` grid: those kernels need the second pass
    of :func:`build_direct_conv_split_reduce`, so only callers that launch it
    ask for them.
    """
    import itertools

    out: "list[DirectNongroupedConvSpec]" = []
    seen = set()
    for knobs in itertools.chain(
        nongrouped_knobs(
            arch,
            problem.dtype,
            Wo=problem.Wo,
            iglp=iglp,
            waves_per_eu=waves_per_eu,
            swizzle_wgm=swizzle_wgm,
        ),
        (
            nongrouped_split_knobs(
                arch, problem.dtype, Wo=problem.Wo, waves_per_eu=waves_per_eu
            )
            if split
            else ()
        ),
    ):
        spec = DirectNongroupedConvSpec(problem=problem, name=name, **knobs)
        ok, _ = is_valid_nongrouped_spec(spec, arch=arch)
        if not ok:
            continue
        key = spec.kernel_name()
        if key in seen:
            continue
        seen.add(key)
        out.append(spec)
    return out


def build_direct_conv_nongrouped(
    spec: DirectNongroupedConvSpec, arch: str = "gfx950"
) -> KernelDef:
    """Build the IR for one non-grouped NHWC direct convolution kernel.

    AOT: the binary bakes the filter, ``stride``, ``PAD``, the dilation, dtype
    and the tile geometry of ``spec``; batch, extents and channel counts are kernargs (see
    the module docstring). ``spec.problem`` only has to pass the validator --
    the emitted IR does not depend on its ``N``/``H``/``W``/``C``/``K``.
    """
    ok, why = is_valid_nongrouped_spec(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid DirectNongroupedConvSpec for {arch}: {why}")

    p = spec.problem
    io_type = _io_type(p.dtype)
    dtype = p.dtype
    # fp32 storage ("fp32" / "tf32"): 4-byte elements, dwordx4-sized LDS and
    # global pieces, and the logical atom issued by _mma_f32_logical. The
    # 16-bit path below is emitted exactly as before.
    F32S = _is_f32_storage(dtype)
    EB = spec.elem_bytes
    XV = spec.x_load_vec  # elements per staging load: 8 halves / 4 floats
    WPL = spec.w_planes  # weight LDS planes (16 bytes of a fragment each)
    WV = spec.frag // WPL  # elements per plane per slot

    KH, KW, S, PAD = p.KH, p.KW, p.stride, p.PAD
    DH, DW = p.dil_h, p.dil_w
    N_TAPS = KH * KW

    TH, TW, TK, CK = spec.tile_h, spec.tile_w, spec.tile_k, spec.ck
    THREADS = spec.threads_per_block
    WAVE = spec.wave_size
    FRAG = spec.frag
    AK = spec.atom_k
    AT = spec.atom_tile  # MFMA M == N
    ACC = spec.acc_per_lane
    QUADS = ACC // 4  # accumulator slots come in quads of consecutive channels
    NCB = spec.n_col_blocks
    M_TILES = spec.m_tiles_total
    KATOMS = spec.k_atoms
    ROWS_W = spec.rows_per_wave
    MT_W = spec.m_tiles_per_wave
    NT_W = spec.n_tiles_per_wave
    CSTRIDE = spec.c_stride
    LDS_IN_H, LDS_IN_W = spec.lds_in_h, spec.lds_in_w

    # Staging pass counts.
    X_CV = CK // XV  # channel vectors per staged pixel
    X_VECS = LDS_IN_H * LDS_IN_W * X_CV
    X_PASSES = (X_VECS + THREADS - 1) // THREADS
    W_SLOTS = N_TAPS * M_TILES * KATOMS * WAVE
    W_PASSES = (W_SLOTS + THREADS - 1) // THREADS
    W_VEC = spec.w_vec
    # Weight plane stride (elements): plane h holds elements h*WV..h*WV+WV-1
    # of every slot's fragment. One plane (the whole fragment) for 16-bit.
    W_PLANE = W_SLOTS * WV

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    if spec.waves_per_eu is not None:
        b.kernel.attrs["waves_per_eu"] = spec.waves_per_eu

    params = emit_direct_params(b, io_type=io_type, bias=spec.bias)
    A = params["A"]
    Bp = params["B"]
    D = params["D"]
    A_bytes = params["A_bytes"]
    B_bytes = params["B_bytes"]
    D_bytes = params["D_bytes"]
    p_N = params["p_N"]
    p_Hi = params["p_Hi"]
    p_Wi = params["p_Wi"]
    p_Ho = params["p_Ho"]
    p_Wo = params["p_Wo"]
    # groups == 1, so the totals are the full channel counts.
    C = params["p_total_c"]
    K = params["p_total_k"]
    GROUPED = spec.grouped
    GM = spec.group_merge
    if GROUPED:
        # Per-group channel counts, and the merged block's: C_W is the weight
        # row length, C_M / K_M the channels a workgroup reduces / produces.
        p_G = params["p_groups"]
        cpg_v = b.div(C, p_G)
        kpg_v = b.div(K, p_G)
        C_M = b.mul(cpg_v, b.const_i32(GM)) if GM > 1 else cpg_v
        K_M = b.mul(kpg_v, b.const_i32(GM)) if GM > 1 else kpg_v
        C_W = cpg_v
    else:
        C_M, K_M, C_W = C, K, C

    c0 = b.const_i32(0)
    c1 = b.const_i32(1)
    c_half = b.const_i32(EB)  # bytes per element
    # Predication for the staging loads is loop-invariant, so it is folded into
    # the *base* offset once, before the channel loop, rather than re-selected
    # every iteration. validate() guarantees ``_OOB_BASE`` is at or past the
    # end of every operand tensor and leaves headroom for ``+ c_off`` without
    # wrapping i32, so ``base + c_off`` stays out of range for the whole loop.
    # A buffer load whose voffset exceeds num_records returns zero, which is
    # exactly the value a padded pixel or an out-of-range filter row needs --
    # so the masked *value* select disappears from the loop as well. The
    # epilogue redirects its masked stores to the same offset.
    oob_base = b.const_i32(_OOB_BASE)

    a_rsrc = b.buffer_rsrc(A, A_bytes)
    b_rsrc = b.buffer_rsrc(Bp, B_bytes)
    d_rsrc = b.buffer_rsrc(D, D_bytes)

    # The staging loops are sized in whole thread-passes, so the last pass can
    # own slots past the end of the tile. Those slots write into a scratch tail
    # instead of running off the array (and over the neighbouring allocation).
    DB = spec.double_buffer
    x_stage = spec.lds_x_halves + XV
    w_stage = spec.lds_w_halves + FRAG
    x_dump = spec.lds_x_halves
    w_dump = spec.lds_w_halves
    nbuf = 2 if DB else 1
    X_smem = b.smem_alloc(io_type, [1, x_stage * nbuf], name_hint="lds_x")
    W_smem = b.smem_alloc(io_type, [1, w_stage * nbuf], name_hint="lds_w")

    # ---- thread / wave decomposition -------------------------------------
    tid = b.thread_id_x()
    lane = b.mod(tid, b.const_i32(WAVE))
    wave_id = b.div(tid, b.const_i32(WAVE))
    wave_m = b.div(wave_id, b.const_i32(spec.waves_n))
    wave_n = b.mod(wave_id, b.const_i32(spec.waves_n))
    lane_lo = b.mod(lane, b.const_i32(AT))  # M row / N column inside the atom
    lane_hi = b.div(lane, b.const_i32(AT))  # K slice inside the atom

    # ---- grid decode ------------------------------------------------------
    # Flat 1-D grid of (spatial cell x channel tile). The tile *sizes* are
    # build-time, but how many tiles the problem needs follows the runtime
    # extents, so the counts are a handful of scalar divides once per
    # workgroup. The swizzle decides which of the two axes a single XCD walks
    # contiguously; see DirectNongroupedConvSpec.
    n_wt = b.div(b.add(p_Wo, b.const_i32(TW - 1)), b.const_i32(TW))
    n_ht = b.div(b.add(p_Ho, b.const_i32(TH - 1)), b.const_i32(TH))
    n_kt = b.div(b.add(K_M, b.const_i32(TK - 1)), b.const_i32(TK))
    n_hw = b.mul(n_wt, n_ht)
    n_cells = b.mul(n_hw, p_N)
    if GROUPED:
        # Merged group innermost on the cell axis: (n * n_hw + st) * n_mg + mg.
        # The groups of one pixel tile share every cache line of its input
        # pixels (a group owns only cpg * 2 bytes of each), so they run back
        # to back and each line is fetched from DRAM once.
        n_mg = b.div(p_G, b.const_i32(GM)) if GM > 1 else p_G
        n_cells = b.mul(n_cells, n_mg)
    SPLIT = spec.split_c
    # A split kernel's cell axis is split-major: ``split * n_cells + cell``, so
    # the swizzle treats the splits as more spatial cells of the same grid.
    n_cols = b.mul(n_cells, b.const_i32(SPLIT)) if SPLIT > 1 else n_cells

    wgid = b.block_id_x()
    if spec.chiplet_swizzle:
        from rocke.helpers.grid import chiplet_aware_super_tile_dynamic

        # A swizzle_wgm above the runtime channel-tile count needs no clamp:
        # the swizzle sizes its last group as min(wgm, tiles left).
        sw = chiplet_aware_super_tile_dynamic(
            b,
            wgid,
            num_pid_m=n_kt,
            num_pid_n=n_cols,
            wgm=spec.swizzle_wgm,
            num_xcds=spec.num_xcds,
            chunk_size=spec.chiplet_chunk,
        )
        k_tile, cell = sw.row, sw.col
    else:
        k_tile = b.mod(wgid, n_kt)
        cell = b.div(wgid, n_kt)
    if SPLIT > 1:
        split = b.div(cell, n_cells)
        cell = b.mod(cell, n_cells)

    if GROUPED:
        mg = b.mod(cell, n_mg)
        cell = b.div(cell, n_mg)
        # Channel offsets of the block's merged group in X (and D) and K.
        a_ch_base = b.mul(mg, C_M)
        k_glob_base = b.mul(mg, K_M)
    n_img = b.div(cell, n_hw)
    st = b.mod(cell, n_hw)
    w_tile = b.mod(st, n_wt)
    h_tile = b.div(st, n_wt)

    # Output-tile origins.
    out_h0 = b.mul(h_tile, b.const_i32(TH))
    out_w0 = b.mul(w_tile, b.const_i32(TW))
    k_base = b.mul(k_tile, b.const_i32(TK))

    # Input origin of the staged (halo-inclusive) activation tile.
    in_h0 = b.sub(b.mul(out_h0, b.const_i32(S)), b.const_i32(PAD))
    in_w0 = b.sub(b.mul(out_w0, b.const_i32(S)), b.const_i32(PAD))

    # ---- staging metadata (channel-independent; hoisted out of the C loop) --

    def _x_pass_meta():
        """Per-pass (global byte offset base, LDS element index) for X."""
        meta = []
        img_base = b.mul(n_img, params["p_A_stride_n"])
        if GROUPED:
            img_base = b.add(img_base, a_ch_base)
        for j in range(X_PASSES):
            v = b.add(tid, b.const_i32(j * THREADS))
            cv = b.mod(v, b.const_i32(X_CV))
            pos = b.div(v, b.const_i32(X_CV))
            ih_l = b.div(pos, b.const_i32(LDS_IN_W))
            iw_l = b.mod(pos, b.const_i32(LDS_IN_W))
            ih = b.add(in_h0, ih_l)
            iw = b.add(in_w0, iw_l)
            ok_h = b.land(b.cmp_ge(ih, c0), b.cmp_lt(ih, p_Hi))
            ok_w = b.land(b.cmp_ge(iw, c0), b.cmp_lt(iw, p_Wi))
            valid = b.land(ok_h, ok_w)
            if X_VECS % THREADS != 0:
                in_tile = b.cmp_lt(v, b.const_i32(X_VECS))
                valid = b.land(valid, in_tile)
            else:
                in_tile = None
            # base = n*stride_n + ih*stride_hi + iw*stride_wi + cv*VEC; the
            # chunk offset is added per iteration.
            pix_off = b.add(
                b.mul(ih, params["p_A_stride_hi"]), b.mul(iw, params["p_A_stride_wi"])
            )
            elems = b.add(b.add(img_base, pix_off), b.mul(cv, b.const_i32(XV)))
            lds_idx = b.add(
                b.mul(pos, b.const_i32(CSTRIDE)), b.mul(cv, b.const_i32(XV))
            )
            if in_tile is not None:
                lds_idx = b.select(in_tile, lds_idx, b.const_i32(x_dump))
            base = b.select(valid, b.mul(elems, c_half), oob_base)
            meta.append((base, lds_idx))
        return meta

    def _w_pass_meta():
        """Per-pass (global byte offset base, LDS element index) for W.

        Slot ``g`` decodes to the MFMA fragment that lane ``g % 64`` consumes for
        ``(tap, m_tile, k_atom)``, so the LDS index is simply ``g * FRAG``.
        """
        meta = []
        for j in range(W_PASSES):
            g = b.add(tid, b.const_i32(j * THREADS))
            g_lane = b.mod(g, b.const_i32(WAVE))
            rest = b.div(g, b.const_i32(WAVE))
            katom = b.mod(rest, b.const_i32(KATOMS))
            rest2 = b.div(rest, b.const_i32(KATOMS))
            m_tile = b.mod(rest2, b.const_i32(M_TILES))
            tap = b.div(rest2, b.const_i32(M_TILES))
            r = b.div(tap, b.const_i32(KW))
            s = b.mod(tap, b.const_i32(KW))

            k_out = b.add(
                k_base,
                b.add(
                    b.mul(m_tile, b.const_i32(AT)),
                    b.mod(g_lane, b.const_i32(AT)),
                ),
            )
            c_in_chunk = b.add(
                b.mul(katom, b.const_i32(AK)),
                b.mul(b.div(g_lane, b.const_i32(AT)), b.const_i32(FRAG)),
            )
            valid = b.cmp_lt(k_out, K_M)
            if W_SLOTS % THREADS != 0:
                in_tile = b.cmp_lt(g, b.const_i32(W_SLOTS))
                valid = b.land(valid, in_tile)
            else:
                in_tile = None
            if GROUPED and GM > 1:
                # Block-diagonal weights: k_out's group owns merged channels
                # [grp_k*cpg, (grp_k+1)*cpg). Each 4-channel piece of the
                # fragment is loaded from its own offset relative to that
                # span, and masked per chunk (see issue_stage_loads).
                grp_k = b.div(k_out, kpg_v)
                k_glob = b.add(k_out, k_glob_base)
                krs = b.add(
                    b.mul(b.add(b.mul(k_glob, b.const_i32(KH)), r), b.const_i32(KW)),
                    s,
                )
                c_rel0 = b.sub(c_in_chunk, b.mul(grp_k, cpg_v))
                pieces = []
                for h in range(FRAG // W_VEC):
                    c_rel = b.add(c_rel0, b.const_i32(h * W_VEC))
                    elems = b.add(b.mul(krs, C_W), c_rel)
                    pieces.append((elems, c_rel))
                lds_idx = b.mul(g, b.const_i32(FRAG))
                if in_tile is not None:
                    lds_idx = b.select(in_tile, lds_idx, b.const_i32(w_dump))
                meta.append((valid, pieces, lds_idx))
                continue
            if GROUPED:
                k_out = b.add(k_out, k_glob_base)
            # base = ((k_out*KH + r)*KW + s)*C + c_in_chunk (KRSC)
            krs_h = b.mul(k_out, b.const_i32(KH))
            krs_hr = b.add(krs_h, r)
            krs_w = b.mul(krs_hr, b.const_i32(KW))
            krs = b.add(krs_w, s)
            elems = b.add(b.mul(krs, C_W), c_in_chunk)
            if WPL == 1:
                lds_idx = b.mul(g, b.const_i32(FRAG))
                if in_tile is not None:
                    lds_idx = b.select(in_tile, lds_idx, b.const_i32(w_dump))
                base = b.select(valid, b.mul(elems, c_half), oob_base)
                meta.append((base, lds_idx))
                continue
            # fp32 storage, 8-element fragment: one LDS index per plane. An
            # out-of-tile slot dumps plane h into the scratch tail at h * WV.
            slot = b.mul(g, b.const_i32(WV))
            idxs = []
            for h in range(WPL):
                idx = slot if h == 0 else b.add(slot, b.const_i32(h * W_PLANE))
                if in_tile is not None:
                    idx = b.select(in_tile, idx, b.const_i32(w_dump + h * WV))
                idxs.append(idx)
            base = b.select(valid, b.mul(elems, c_half), oob_base)
            meta.append((base, idxs))
        return meta

    x_meta = _x_pass_meta()
    w_meta = _w_pass_meta()

    x_dwords = _X_LOAD_VEC // 2
    w_dwords = FRAG // 2

    def issue_stage_loads(c_off: Value):
        """Issue the global loads for one channel chunk; returns raw registers.

        fp32 storage: one dwordx4 per activation vector, and one per weight
        plane (``WPL`` per pass, flattened pass-major).
        """
        if F32S:
            xs = [
                _load_elems(b, dtype, a_rsrc, b.add(base, c_off), c0, XV)
                for base, _ in x_meta
            ]
            ws = []
            for base, _ in w_meta:
                voff = b.add(base, c_off)
                for h in range(WPL):
                    v = voff if h == 0 else b.add(voff, b.const_i32(h * WV * EB))
                    ws.append(_load_elems(b, dtype, b_rsrc, v, c0, WV))
            return xs, ws
        xs = [
            _buf_load_vN(b, dtype, a_rsrc, b.add(base, c_off), c0, x_dwords)
            for base, _ in x_meta
        ]
        if GROUPED and GM > 1:
            # Merged channel of the chunk's first element; a piece belongs to
            # k_out's group iff its relative channel lands in [0, cpg).
            c_el = b.div(c_off, c_half)
            ws = []
            for valid, pieces, _ in w_meta:
                parts = []
                for elems, c_rel in pieces:
                    rel = b.add(c_rel, c_el)
                    ok = b.land(valid, b.land(b.cmp_ge(rel, c0), b.cmp_lt(rel, cpg_v)))
                    off = b.select(ok, b.mul(b.add(elems, c_el), c_half), oob_base)
                    parts.append(_buf_load_vN(b, dtype, b_rsrc, off, c0, W_VEC // 2))
                v = parts[0]
                for part in parts[1:]:
                    v = b.vec_concat(v, part)
                ws.append(v)
            return xs, ws
        ws = [
            _buf_load_vN(b, dtype, b_rsrc, b.add(base, c_off), c0, w_dwords)
            for base, _ in w_meta
        ]
        return xs, ws

    def commit_stage(xs, ws, x_buf=None, w_buf=None):
        for (_, lds_idx), val in zip(x_meta, xs):
            idx = lds_idx if x_buf is None else b.add(lds_idx, x_buf)
            b.smem_store_vN(X_smem, [c0, idx], val, XV)
        if WPL > 1:
            for j, (_, idxs) in enumerate(w_meta):
                for h, lds_idx in enumerate(idxs):
                    idx = lds_idx if w_buf is None else b.add(lds_idx, w_buf)
                    b.smem_store_vN(W_smem, [c0, idx], ws[j * WPL + h], WV)
            return
        for meta_w, val in zip(w_meta, ws):
            lds_idx = meta_w[-1]
            idx = lds_idx if w_buf is None else b.add(lds_idx, w_buf)
            b.smem_store_vN(W_smem, [c0, idx], val, FRAG)

    # ---- per-lane LDS read bases -----------------------------------------
    # X: idx = wave row term + lane term + compile-time term.
    x_wave_term = b.mul(
        b.mul(wave_n, b.const_i32(ROWS_W * S)), b.const_i32(LDS_IN_W * CSTRIDE)
    )
    x_lane_term = b.add(
        b.mul(lane_lo, b.const_i32(S * CSTRIDE)), b.mul(lane_hi, b.const_i32(FRAG))
    )
    x_read_base = b.add(x_wave_term, x_lane_term)
    # W: idx = wave_m block + lane*WV + compile-time term (WV == FRAG unless
    # the fragment is split into planes).
    w_read_base = b.add(
        b.mul(wave_m, b.const_i32(MT_W * KATOMS * WAVE * WV)),
        b.mul(lane, b.const_i32(WV)),
    )

    def _lds_frag(smem: Value, idx: Value, plane_stride: int) -> Value:
        """An fp32 fragment from 16-byte pieces ``plane_stride`` elements apart.

        Each piece is one ``ds_read_b128`` (align 16, which is all the pixel
        stride guarantees); the pieces are concatenated in K order.
        """
        return smem_load_fragment(
            b,
            smem,
            c0,
            idx,
            dtype=io_type,
            n=FRAG,
            max_elems=min(FRAG, XV),
            stride=plane_stride,
        )

    def read_a_frag(base: Value, tap: int, mt: int, katom: int) -> Value:
        off = ((tap * M_TILES + mt) * KATOMS + katom) * WAVE * WV
        idx = b.add(base, b.const_i32(off))
        if F32S:
            return _lds_frag(W_smem, idx, W_PLANE)
        return b.smem_load_vN(W_smem, c0, idx, dtype=io_type, n=FRAG)

    def read_b_frag(base: Value, in_row: int, cb: int, s: int, katom: int) -> Value:
        """One activation fragment, addressed by *input* row inside the wave window.

        Taps share activations: output row ``row`` at tap row ``r`` reads input
        row ``row * stride + r * dil_h``, so the ``KH`` taps of a column only
        need ``(ROWS_W - 1) * stride + (KH - 1) * dil_h + 1`` distinct fragments
        instead of ``ROWS_W * KH``.  Indexing by input row is what makes that
        reuse expressible. Filter column ``s`` sits ``s * dil_w`` columns in.
        """
        pos = in_row * LDS_IN_W + cb * AT * S + s * DW
        off = pos * CSTRIDE + katom * AK
        idx = b.add(base, b.const_i32(off))
        if F32S:
            return _lds_frag(X_smem, idx, XV)
        return b.smem_load_vN(X_smem, c0, idx, dtype=io_type, n=FRAG)

    # ---- main channel loop ------------------------------------------------
    zero_acc = b.zero_vec_f32(ACC)
    n_acc = MT_W * NT_W
    n_in_rows = (ROWS_W - 1) * S + (KH - 1) * DH + 1

    def emit_mfmas(accs, x_base, w_base):
        """One channel chunk of MFMAs against the staged tiles.

        Filter-column (``s``) outermost: every activation fragment loaded for
        one ``(s, k_atom)`` is consumed by all ``KH`` tap rows and all ``MT_W``
        channel tiles.
        """
        for katom in range(KATOMS):
            for s_c in range(KW):
                b_frags = [
                    [read_b_frag(x_base, ir, cb, s_c, katom) for cb in range(NCB)]
                    for ir in range(n_in_rows)
                ]
                for r_c in range(KH):
                    tap = r_c * KW + s_c
                    a_frags = [
                        read_a_frag(w_base, tap, mt, katom) for mt in range(MT_W)
                    ]
                    for row in range(ROWS_W):
                        bf_row = b_frags[row * S + r_c * DH]
                        for cb in range(NCB):
                            nt = row * NCB + cb
                            for mt in range(MT_W):
                                idx = mt * NT_W + nt
                                if F32S:
                                    accs[idx] = _mma_f32_logical(
                                        b,
                                        arch,
                                        dtype,
                                        AT,
                                        a_frags[mt],
                                        bf_row[cb],
                                        accs[idx],
                                    )
                                    continue
                                accs[idx] = _mfma(
                                    b,
                                    dtype,
                                    spec.atom,
                                    a_frags[mt],
                                    bf_row[cb],
                                    accs[idx],
                                )

    c_ck_bytes = b.const_i32(CK * EB)
    if SPLIT > 1:
        # Split ``split`` owns chunks [split*T/S, (split+1)*T/S) of the T
        # chunks of C; validate() keeps T >= S, so every split owns one.
        t_chunks = b.div(C_M, b.const_i32(CK))
        c_split = b.const_i32(SPLIT)
        chunk_lo = b.div(b.mul(split, t_chunks), c_split)
        chunk_hi = b.div(b.mul(b.add(split, c1), t_chunks), c_split)
        c_start = b.mul(chunk_lo, c_ck_bytes)
        xs0, ws0 = issue_stage_loads(c_start)
    else:
        xs0, ws0 = issue_stage_loads(c0)

    if DB:
        # Prologue: publish chunk 0 into buffer 0 and have chunk 1 in flight.
        commit_stage(xs0, ws0)
        xs0, ws0 = issue_stage_loads(
            b.add(c_start, c_ck_bytes) if SPLIT > 1 else c_ck_bytes
        )

    iter_args: List[Tuple[str, Value]] = [(f"acc{i}", zero_acc) for i in range(n_acc)]
    iter_args += [(f"xs{i}", v) for i, v in enumerate(xs0)]
    iter_args += [(f"ws{i}", v) for i, v in enumerate(ws0)]

    # Runtime trip count. validate() guarantees C is a positive whole number of
    # chunks, so the clamp to one chunk never changes it. It is there for LLVM:
    # unable to prove the loop runs at all, it keeps a zero-trip guard and
    # schedules the prefetch loads late in the body.
    if SPLIT > 1:
        n_chunks = b.smax(b.sub(chunk_hi, chunk_lo), c1)
    else:
        n_chunks = b.smax(b.div(C_M, b.const_i32(CK)), c1)
    loop = b.scf_for_iter(
        c0,
        n_chunks,
        c1,
        iter_args,
        iv_name="c_iter",
        elide_trailing_barrier=False,
    )
    with loop as (c_iv, carried):
        accs = list(carried[:n_acc])
        xs = list(carried[n_acc : n_acc + X_PASSES])
        ws = list(carried[n_acc + X_PASSES :])

        if spec.iglp is not None:
            b.iglp_opt(spec.iglp)

        if DB:
            # Parity of the induction variable picks the live buffer; every
            # fragment offset stays a compile-time constant off these bases.
            par = b.mod(c_iv, b.const_i32(2))
            cur_x = b.mul(par, b.const_i32(x_stage))
            cur_w = b.mul(par, b.const_i32(w_stage))
            nxt_x = b.sub(b.const_i32(x_stage), cur_x)
            nxt_w = b.sub(b.const_i32(w_stage), cur_w)

            b.sync()
            # Stage chunk i+1 into the idle buffer while chunk i still feeds MFMAs.
            commit_stage(xs, ws, nxt_x, nxt_w)
            c_off = b.mul(b.add(c_iv, b.const_i32(2)), c_ck_bytes)
            if SPLIT > 1:
                c_off = b.add(c_off, c_start)
            xs_n, ws_n = issue_stage_loads(c_off)
            emit_mfmas(accs, b.add(x_read_base, cur_x), b.add(w_read_base, cur_w))
        else:
            # Publish the chunk prefetched during the previous iteration.
            b.sync()
            commit_stage(xs, ws)
            b.sync()
            c_off = b.mul(b.add(c_iv, c1), c_ck_bytes)
            if SPLIT > 1:
                c_off = b.add(c_off, c_start)
            xs_n, ws_n = issue_stage_loads(c_off)
            emit_mfmas(accs, x_read_base, w_read_base)

        b.scf_yield(*accs, *xs_n, *ws_n)

    accs_out = list(loop.results[:n_acc])

    # ---- epilogue ---------------------------------------------------------
    # Square-atom accumulator: slot i -> row = (i//4)*(AT//4) + lane_hi*4 + (i%4),
    # col = lane_lo.  Slots 4q..4q+3 are four consecutive output channels, so a
    # quad packs into one dwordx2 store.  (AT=32 -> 4 quads spaced 8 channels
    # apart; AT=16 -> a single quad.)
    k_lane_base = b.add(
        b.add(k_base, b.mul(wave_m, b.const_i32(MT_W * AT))),
        b.mul(lane_hi, b.const_i32(4)),
    )
    # Output channel index = local (bounded by the merged K) + the group base.
    k_store = (lambda k: b.add(k, k_glob_base)) if GROUPED else (lambda k: k)
    row_base = b.add(out_h0, b.mul(wave_n, b.const_i32(ROWS_W)))
    if SPLIT > 1:
        # D is the fp32 workspace: slab ``split`` of a packed
        # [split_c, N, Ho, Wo, K] array, whatever the output's strides.
        img_out_base = b.add(b.mul(split, p_N), n_img)
        c_f32 = b.const_i32(4)
    else:
        img_out_base = b.mul(n_img, params["p_D_stride_n"])
    # Conv + bias: bias[k .. k+4) of every quad this lane stores, as fp32,
    # loaded once ahead of the stores. A split_c > 1 pass leaves its
    # partial sums raw (the fold adds the bias).
    bias_q = None
    if spec.bias and SPLIT == 1:
        bias_rsrc = conv_bias_rsrc(b, params["Bias"], params["Bias_bytes"])
        bias_q = [
            [
                load_conv_bias_vec_f32(
                    b,
                    bias_rsrc,
                    k_store(
                        b.add(
                            b.add(k_lane_base, b.const_i32(mt * AT)),
                            b.const_i32(q * (AT // 4)),
                        )
                    ),
                    4,
                    io_type,
                    c0,
                )
                for q in range(QUADS)
            ]
            for mt in range(MT_W)
        ]

    for mt in range(MT_W):
        k_mt = b.add(k_lane_base, b.const_i32(mt * AT))
        for row in range(ROWS_W):
            out_h = b.add(row_base, b.const_i32(row))
            h_ok = b.cmp_lt(out_h, p_Ho)
            if SPLIT > 1:
                row_off = b.mul(b.add(b.mul(img_out_base, p_Ho), out_h), p_Wo)
            else:
                row_off = b.add(img_out_base, b.mul(out_h, params["p_D_stride_ho"]))
            for cb in range(NCB):
                nt = row * NCB + cb
                acc = accs_out[mt * NT_W + nt]
                out_w = b.add(b.add(out_w0, b.const_i32(cb * AT)), lane_lo)
                hw_ok = b.land(h_ok, b.cmp_lt(out_w, p_Wo))
                if SPLIT > 1:
                    base_off = b.mul(b.add(row_off, out_w), K)
                else:
                    base_off = b.add(row_off, b.mul(out_w, params["p_D_stride_wo"]))
                for q in range(QUADS):
                    k_out = b.add(k_mt, b.const_i32(q * (AT // 4)))
                    valid = b.land(hw_ok, b.cmp_lt(k_out, K_M))
                    k_out = k_store(k_out)
                    if SPLIT > 1:
                        ws_off = b.mul(b.add(base_off, k_out), c_f32)
                        safe = b.select(valid, ws_off, oob_base)
                        quad = b.vec_pack(
                            [b.vec_extract(acc, 4 * q + j) for j in range(4)], F32
                        )
                        b.buffer_store_vN_f32(d_rsrc, safe, c0, quad, 4)
                        continue
                    d_off = b.mul(b.add(base_off, k_out), c_half)
                    # Same sentinel as the staging loads: validate() keeps D
                    # at or below _OOB_BASE, so the redirected store lies
                    # past num_records and the hardware drops it.
                    safe = b.select(valid, d_off, oob_base)
                    quad = b.vec_pack(
                        [b.vec_extract(acc, 4 * q + j) for j in range(4)], F32
                    )
                    if bias_q is not None:
                        quad = add_conv_bias(b, quad, bias_q[mt][q])
                    if F32S:
                        _store_from_f32(b, dtype, d_rsrc, safe, c0, quad, 4)
                        continue
                    _buf_store_vN(
                        b, dtype, d_rsrc, safe, c0, _trunc_f32(b, dtype, quad), 2
                    )

    return b.kernel


# ---------------------------------------------------------------------------
# Split-C reduction
# ---------------------------------------------------------------------------

# Output elements per thread of the reduction: one dwordx4 store of 16-bit
# outputs, read as two dwordx4 fp32 loads per slab. validate() requires K to be
# a multiple of the atom tile (>= 16), so a vector never straddles two pixels.
_REDUCE_VEC = 8


@dataclass(frozen=True)
class DirectSplitReduceSpec:
    """The second pass of a ``split_c > 1`` :class:`DirectNongroupedConvSpec`.

    Sums the ``split_c`` fp32 slabs of the packed ``[split_c, N, Ho, Wo, K]``
    workspace (bound to ``A``) and writes the output (``D``, NHWK through the
    ``p_D_stride_*`` kernargs) in ``dtype``. It takes the forward direct-conv
    kernarg block, so one :class:`ConvArgs` launches both passes; ``B`` is
    unused. ``split_c`` is baked: the fold is ``split_c`` independent loads,
    unrolled, and MUST match the conv pass that filled the workspace.

    ``bias`` is the fold of a conv + bias forward: it takes the ``Bias`` /
    ``Bias_bytes`` tail (the same shared kernarg block as the conv pass, which
    declares it too but leaves its partial sums raw) and adds ``bias[k]``,
    ``k = elem % K``, to the sum before the one rounding -- exactly once per
    output element.
    """

    dtype: str = "fp16"
    split_c: int = 2
    threads: int = 256
    name: str = "direct_conv_split_reduce"
    bias: bool = False

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        return kernel_name_join(
            self.name,
            f"sc{self.split_c}",
            f"b{self.threads}",
            "cbias" if self.bias else "",
            "bf16" if self.dtype == "bf16" else "",
        )

    def validate(self) -> None:
        if self.dtype not in ("fp16", "bf16"):
            raise ValueError(f"DirectSplitReduceSpec: unsupported dtype {self.dtype!r}")
        if self.split_c < 2:
            raise ValueError(f"split_c must be >= 2 (got {self.split_c})")
        if self.threads <= 0 or self.threads % 64 != 0 or self.threads > 1024:
            raise ValueError(
                f"threads must be a positive multiple of 64 up to 1024 "
                f"(got {self.threads})"
            )

    def grid(self, problem: DirectConvProblem) -> Tuple[int, int, int]:
        per_block = self.threads * _REDUCE_VEC
        total = problem.N * problem.Ho * problem.Wo * problem.total_k
        return ((total + per_block - 1) // per_block, 1, 1)


def build_direct_conv_split_reduce(
    spec: DirectSplitReduceSpec, arch: str = "gfx950"
) -> KernelDef:
    """Build the IR of the split-C fold (see :class:`DirectSplitReduceSpec`).

    ``arch`` is accepted for the builder-table signature; the kernel uses no
    arch-specific instruction.
    """
    spec.validate()
    dtype = spec.dtype
    io_type = _io_type(dtype)
    SPLIT = spec.split_c
    THREADS = spec.threads

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    params = emit_direct_params(b, io_type=io_type, bias=spec.bias)
    p_N, p_Ho, p_Wo = params["p_N"], params["p_Ho"], params["p_Wo"]
    K = params["p_total_k"]

    c0 = b.const_i32(0)
    oob_base = b.const_i32(_OOB_BASE)
    ws_rsrc = b.buffer_rsrc(params["A"], params["A_bytes"])
    d_rsrc = b.buffer_rsrc(params["D"], params["D_bytes"])

    gid = b.add(b.mul(b.block_id_x(), b.const_i32(THREADS)), b.thread_id_x())
    elem = b.mul(gid, b.const_i32(_REDUCE_VEC))
    hw = b.mul(p_Ho, p_Wo)
    total = b.mul(b.mul(p_N, hw), K)
    valid = b.cmp_lt(elem, total)

    # The fp32 slabs are packed; ``elem`` indexes one of them directly.
    slab_bytes = b.mul(total, b.const_i32(4))
    elem_bytes = b.mul(elem, b.const_i32(4))
    ws_off = b.select(valid, elem_bytes, oob_base)
    ws_off_hi = b.select(valid, b.add(elem_bytes, b.const_i32(16)), oob_base)
    # The slab offset goes in soffset, summed by the hardware after the select:
    # added to _OOB_BASE in IR it would pass INT32_MAX once a slab nears 16 MiB.
    # All loads first, then the adds: the slabs' loads are independent, so
    # issuing them back to back overlaps their latencies.
    halves = []
    for s in range(SPLIT):
        soff = c0 if s == 0 else b.mul(slab_bytes, b.const_i32(s))
        lo = b.buffer_load_vN(ws_rsrc, ws_off, soff, F32, 4)
        hi = b.buffer_load_vN(ws_rsrc, ws_off_hi, soff, F32, 4)
        halves.append((lo, hi))
    sum_lo, sum_hi = halves[0]
    for lo, hi in halves[1:]:
        sum_lo = b.fadd(sum_lo, lo)
        sum_hi = b.fadd(sum_hi, hi)

    # Packed element -> (n, ho, wo, k) -> strided output offset.
    pix = b.div(elem, K)
    k = b.mod(elem, K)
    n = b.div(pix, hw)
    rem = b.mod(pix, hw)
    ho = b.div(rem, p_Wo)
    wo = b.mod(rem, p_Wo)
    d_elems = b.add(
        b.add(b.mul(n, params["p_D_stride_n"]), b.mul(ho, params["p_D_stride_ho"])),
        b.add(b.mul(wo, params["p_D_stride_wo"]), k),
    )
    d_off = b.select(valid, b.mul(d_elems, b.const_i32(2)), oob_base)
    total_sum = b.vec_concat(sum_lo, sum_hi)
    if spec.bias:
        # The vector's 8 elements are channels k .. k+7 of one pixel (K is a
        # multiple of 16, elem of 8): bias[k .. k+8) once, after the fold.
        bias_rsrc = conv_bias_rsrc(b, params["Bias"], params["Bias_bytes"])
        bias_v = load_conv_bias_vec_f32(b, bias_rsrc, k, _REDUCE_VEC, io_type, c0)
        total_sum = add_conv_bias(b, total_sum, bias_v)
    out = _trunc_f32(b, dtype, total_sum)
    _buf_store_vN(b, dtype, d_rsrc, d_off, c0, out, 4)
    return b.kernel
