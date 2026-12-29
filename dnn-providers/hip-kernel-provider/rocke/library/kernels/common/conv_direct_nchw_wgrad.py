# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Native-NCHW direct-style backward-weight (wgrad) convolution (gfx950, gfx942).

A C++-mirrored kernel family: the C++ twin lives at
``library/cpp/instances/common/conv_direct_nchw_wgrad.cpp`` and is gated by
``tools/check_byte_identity.py`` like every other family, with a ``.py``/``.c``
parity pair under ``library/tests/parity/``. Runtime dispatch selection is
**deliberately not yet wired**: this family is not registered in
``library/dispatch/grouped_convolution.py`` or its instance JSONs, so
``algorithm="auto"`` never reaches it. Callers build and launch it explicitly
(directly via :func:`build_direct_conv_nchw_wgrad`, or through the AOT sweep
in ``kernels/conv/direct_variants.py`` / ``kernels/conv/direct_aot_jobs.py``
with variant ``"direct_nchw_wgrad"``), not via the request-level dispatcher.
The filter, stride and padding are compiled in; the problem extents (``N``,
``C``, ``K``, ``H``, ``W``, ``Ho``, ``Wo``) are kernargs, so one binary serves
every shape its knobs fit (:func:`is_valid_direct_nchw_wgrad_spec` on the real
problem, :func:`check_direct_nchw_wgrad_launch` on its launch values).
``groups == 1`` (the ``grouped`` binaries: ``groups > 1``, not depthwise,
every group's k tiles in the grid, one trailing ``groups`` kernarg), fp16 /
bf16, ``gfx950`` and ``gfx942`` (see *gfx942* below). A dilated filter
(``problem.dil_h`` / ``dil_w``, baked like the filter; stride 1 only) puts tap
``(y, x)`` at window offset ``(y*dil_h, x*dil_w)``: the window spans the
dilated filter extent and only build-time LDS offsets change (a dilation-1
binary is emitted exactly as before). The
column padding may differ from the row padding (``problem.PAD_W``, the 1 x R
filters of 1-D signals): the halos are its columns. A halo wider than 8
columns (up to ``_MAX_HALO``; the large dilations) is staged as
``ceil(halo / 8)`` whole aligned runs per side in the body's unit pass, each
all-in or all-out of the row; the window then starts ``col_lead`` columns
before the left halo. The large dilated 3x3 rows take ``y_groups == KH``: a
workgroup's window is then one filter row's ``tile_h`` rows, not the dilated
span.

Algorithm
---------
::

    dW[k, c, y, x] = sum_{n, ho, wo} dY[n, k, ho, wo] * X[n, c, ho*S-P+y, wo*S-P+x]

A workgroup owns a ``tile_m x tile_c`` block of ``(k, c)`` for all the filter
taps of ``KH / y_groups`` filter rows, and walks a list of *spatial tiles*
(``tile_h x tile_w`` output positions of one image) -- the reduction. Per
spatial tile it stages, **once**:

* the ``dY`` tile ``[k][ho][wo]`` (reduction innermost): aligned 8-wide ``wo``
  runs, one ``buffer_load_dwordx4`` + ``ds_write_b128`` each, no transpose;
* the ``X`` *window* the tile's taps read: ``(tile_h-1)*S + rows`` input rows
  of ``S*tile_w`` aligned body columns (whole 8-element runs, one
  ``dwordx4`` each, entirely inside or outside the image) plus the left /
  right halo columns (one narrow aligned load per row and channel), stored
  ``[row][col][c]`` with ``c`` innermost (padded by ``lds_pad``).

Every tap then reads the same LDS window: the tap ``(y, x)`` is the build-time
LDS offset ``(y*LDS_W + x) * c_stride``, the stride ``S`` only scales the
per-lane position offsets. No per-tap global reload, no stride-2
over-fetch, no even-element picking, no runtime shuffles.

MFMA feed (``v_mfma_f32_16x16x32_{f16,bf16}``, ``dY`` = A, ``X`` = B):

* A: lane ``l`` needs ``k = l % 16`` and 8 consecutive reduction positions;
  ``dY`` is position-contiguous in LDS, so that is one ``ds_read_b128``,
  shared by every tap.
* B: lane ``l`` needs ``c = l % 16`` and the same 8 positions shifted by the
  tap. In the ``[row][col][c]`` window a position is an LDS row, so the
  fragment is two ``ds_read_b64_tr_b16`` transpose reads (the
  ``conv_direct_wgrad_tiled`` access pattern) whose per-lane row is
  ``position * S + tap`` -- 8-byte aligned at any tap and any stride.

gfx942 has neither the 16x16x32 16-bit MFMA nor ``ds_read_b64_tr_b16``: the
same kernel (same LDS layout, staging and epilogue, the knobs mean the same)
issues each MFMA as two ``v_mfma_f32_16x16x16`` over the fragment halves
(:class:`kernels.common.conv_direct_nchw_common.K32Mfma`) and reads each B
fragment as eight 16-bit LDS reads, lane ``l`` element ``j`` at position
``group start + j`` and channel ``l % 16`` (16 lanes read one 32-byte channel
run); its 64 KiB of LDS drops the larger windows (``target.fits_lds``).

Moving ``c`` innermost is a register transpose of the NCHW staging loads:
each staging thread loads ``stage_group`` (``G``) channels' runs and writes
``G``-channel vectors per position (``G = 4``: ``ds_write_b64``; ``G = 8``:
``ds_write_b128``), the ``stage_group`` lever of the native NCHW dgrad kernel.

Parallelism: ``y_groups`` spreads filter rows over workgroups, ``split`` (a
kernarg) splits the spatial-tile list, and the partials meet in a
caller-zeroed KCYX ``dW`` through packed 16-bit atomics, the numerics of the
NHWC implicit-GEMM wgrad. ``waves_t`` splits a workgroup's taps over waves
that share the staged window. With ``xcd_remap`` (default) the grid is 1-D
and renumbered so the workgroups of one spatial slice share an XCD's L2
(:meth:`DirectNchwWgradSpec.launch_grid`).

Levers (see the spec fields): pinning the register
prefetch ahead of the MFMAs (the scheduler otherwise sinks it), an LDS-staged
epilogue whose atomics cover contiguous KCYX runs (the per-lane one strides
18 bytes), the "2row" k-step map with model-picked pads that makes the X
transpose reads bank-conflict free, ``waves_per_eu`` / ``prefetch`` for two
waves per SIMD, double-buffered LDS and a plain-store split-1 epilogue.

Preconditions (checked by :func:`is_valid_direct_nchw_wgrad_spec`): ``W`` and
``Wo`` multiples of 8, ``tile_w`` a power of two >= 8, ``tile_h * tile_w`` a
multiple of 32, halo widths <= 8. The ``w_tail`` binaries serve the rows with
``W % 8`` or ``Wo % 8`` instead (and only those): the commit zeroes every
staged ``dY`` element at or past column ``Wo`` and every ``X`` element at or
past column ``W`` (a run crossing the row end holds the next row's columns);
with ``W`` (``Wo``) odd the run that ends ``X`` (``dY``) reads its last element
as zero, so the workgroups whose tiles read it (their split against the
element's window) add its products to ``dW`` after the epilogue
(:func:`kernels.common.conv_direct_nchw_common.tail_end_load`).
``tile_m | K`` and ``tile_c | C`` likewise: the ``c_tail`` binaries serve the
rows where either fails instead (and only those, ``C`` and ``K`` multiples of
8, "lds" epilogue): the tile grid is rounded up, the ``dY`` channels at or
past ``K`` and the ``X`` staging groups at or past ``C`` read zero, and the
epilogue skips the ``dW`` entries of those channels. The ``c_mask`` binaries
serve the rows with ``C`` or ``K`` not a multiple of 8 (and only those, the
small-channel stems and heads): the same rounded-up grid and masks, but the
``X`` loads masked per channel, and (``C * KH * KW`` odd) the "direct"
epilogue picking each packed atomic's pairing per ``k`` and skipping the
``k >= K`` / ``c >= C`` lanes.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import List, Tuple

from rocke.core.ir import BF16, F16, F32, I32, IRBuilder, KernelDef, PtrType, Value
from rocke.helpers.magic_division import (
    calculate_magic_numbers,
    do_magic_division_dynamic,
)
from rocke.helpers.spec import SignatureBuilder, ceil_div, kernel_name_join

from kernels.common.conv_direct_grouped import (
    DirectConvProblem,
    DirectConvProblem3d,
    _depth_reason,
)

# Masked loads are redirected past every operand's num_records (reads zero).
from kernels.common.conv_direct_nchw_common import I32_MAX as _I32_MAX
from kernels.common.conv_direct_nchw_common import OOB_BASE as _OOB_BASE
from kernels.common.conv_direct_nchw_common import check_nchw_problem, check_positive
from kernels.common.conv_direct_nchw_common import halo_vec as _halo_vec
from kernels.common.conv_direct_nchw_common import (
    K32Mfma,
    WideHalo,
    k32_mfma_reason,
    max_operand_bytes,
    nchw_wgrad_arch_reason,
    tail_end_load,
    tail_has,
)

_ATOM = 16  # mfma 16x16x32
_AK = 32  # reduction depth of one MFMA
_RUN = 8  # 16-bit elements in one dwordx4
_WAVE = 64
# The ``num_xcds`` kernarg a host passes when it does not know the device's
# XCD count: the 8 of gfx950 and the 304-CU gfx942 part.
DEFAULT_NUM_XCDS = 8
_DY_PAD = 8  # dY row stride = tile_h*tile_w + 8: conflict-free ds_read_b128
# Widest halo (columns per side) the multi-run halo staging takes.
_MAX_HALO = 64

# Test / profiling-only fault injection: a set of names among
# ``"halo_unmasked"`` (halo loads skip the image-column check, so padding
# columns read the neighbouring row) and ``"rows_unmasked"`` (window rows skip
# the image-row check) -- the mutation check of the test module -- and the
# profiling cuts ``"no_epilogue"`` (no dW writes), ``"no_mfma"``,
# ``"no_loads"`` (X window loads read zero) and ``"no_b_reads"`` (a register
# stand-in for every X fragment read). Empty in every real build.
_MUTATIONS: frozenset = frozenset()


@dataclass(frozen=True)
class DirectNchwWgradSpec(WideHalo):
    """One direct-style native-NCHW wgrad configuration.

    ``tile_m`` output channels x ``tile_c`` input channels x (``KH/y_groups *
    KW`` taps) per workgroup; ``tile_h x tile_w`` output positions per
    reduction step. Waves: ``waves_m`` split ``tile_m``, ``waves_c`` split
    ``tile_c``, ``waves_t`` split the workgroup's taps.
    """

    problem: DirectConvProblem
    name: str = "conv_direct_nchw_wgrad"
    tile_m: int = 64
    tile_c: int = 64
    tile_h: int = 4
    tile_w: int = 32
    waves_m: int = 2
    waves_c: int = 2
    waves_t: int = 1
    y_groups: int = 1
    stage_group: int = 4
    lds_pad: int = 8
    waves_per_eu: int = 0
    # MFMA issue order: "row" groups by X window row (each X fragment read
    # once, shared by every k step / filter row on it); "ks" walks k steps.
    mfma_order: str = "row"
    # Register-prefetch the next spatial tile's global loads (else load,
    # wait and stage at the top of every tile).
    prefetch: bool = True
    # Flatten the grid and renumber block ids so the workgroups of one
    # spatial slice share an XCD (and its L2).
    xcd_remap: bool = True
    # dW epilogue: "lds" stages each (m atom, c atom) slab of the
    # accumulators in LDS as [k][c][tap] and issues packed atomics over
    # contiguous KCYX runs (64 lanes = 256 contiguous bytes); "direct" has
    # every lane add its own (k, c, tap pair) values straight from the
    # accumulators (lanes 18 bytes apart). "lds" needs y_groups == 1 (a
    # workgroup's taps of one (k, c) are then a contiguous run).
    epilogue: str = "lds"
    # k-step -> tile positions: "row" = 32 consecutive positions (4 groups of
    # 8 in one row when tile_w >= 32); "2row" = 16 columns of rows r and
    # r + tile_h/2, lane groups g alternating between them, so the two groups
    # of a half-wave sit tile_h/2 window rows apart -- with the matching pads
    # (``lds_pad``, ``lds_wpad``) the X transpose reads are bank-conflict
    # free (see :func:`x_read_conflict_ways`), and k steps one row apart
    # still share X fragments across filter rows.
    kmap: str = "row"
    # Extra positions per X window row (the row stride is lds_w + lds_wpad).
    lds_wpad: int = 0
    # 2: double-buffered LDS (needs prefetch): tile t+1 is staged into the
    # other buffer under tile t's MFMAs, the loads of t+2 are in flight, one
    # barrier per tile. 1: stage, barrier, MFMA, barrier.
    lds_buffers: int = 1
    # False: plain dword stores instead of packed atomics ("lds" epilogue
    # only). Each (k, c, tap) then has one writer, so the host must launch
    # with split == 1 -- and need not zero dW (no memset launch).
    atomic: bool = True
    # Rows with W % 8 or Wo % 8 (and only those): staged elements past the
    # row end are zeroed at commit time.
    w_tail: bool = False
    # Rows with K % tile_m or C % tile_c (and only those): edge tiles load
    # zeros past K / C and write no dW there.
    c_tail: bool = False
    # Rows with C % 8 or K % 8 (and only those): as c_tail, every X channel
    # load masked on its own; C may be odd ("direct" epilogue: per-k pairing).
    c_mask: bool = False
    # Rows with groups > 1 (and only those; not depthwise): every group's k
    # tiles in the grid (group-major), the C / K kernargs stay the totals and
    # a trailing ``groups`` kernarg gives the per-group counts; dY / X / dW
    # offset by the group (dW is [groups * kpg][cpg][KH][KW]).
    grouped: bool = False
    # Row-pipelined mode (dense "same" 3x3 stride 1 only): the LDS-DMA row
    # ring of :mod:`kernels.common.conv_direct_wgrad_tiled` with NCHW
    # operands (:mod:`kernels.common.conv_direct_nchw_wgrad_pp`). ``tile_m`` /
    # ``tile_c`` / ``waves_m`` / ``waves_c`` as above, ``tile_w`` the strip
    # (32, or 64 with the dY rows kept in LDS), ``tile_h`` the input rows per
    # segment (0: picked at run time);
    # ``pp_depth`` rows in flight, ``pp_pong`` the two-half ping-pong. The
    # knobs it does not read stay at their defaults (``PP_IGNORED_KNOBS``).
    pp: bool = False
    pp_depth: int = 2
    pp_pong: bool = True
    # Two-stage mode (Stage 1 of a two-stage launch): ``dW`` is an fp32
    # KCYX workspace the host zeroes, every partial is added with an f32
    # atomic (no 16-bit rounding of partials, so the result does not depend on
    # the split's order beyond fp32 rounding), and Stage 2 -- rocKE's
    # ``direct_wgrad_reduce`` at one replica -- casts it into the 16-bit dW.
    two_stage: bool = False
    # A 3-D problem (``DirectConvProblem3d``, NCDHW operands, ``two_stage``
    # only): a workgroup computes the taps of one filter plane ``z``; the tile
    # list walks the output planes of every image as if each were an image, the
    # split axis of the grid carries ``KD`` planes per split, and split ``i``
    # stores its partials whole into slab ``i`` of an fp32 ``[split][K][C][ZYX]``
    # workspace (no atomics, no zero fill); Stage 2 sums the slabs.

    # ---- derived ----------------------------------------------------------

    @property
    def S(self) -> int:
        return self.problem.stride

    @property
    def is_3d(self) -> bool:
        return isinstance(self.problem, DirectConvProblem3d)

    @property
    def rows_per_group(self) -> int:
        return self.problem.KH // self.y_groups

    @property
    def wg_taps(self) -> int:
        return self.rows_per_group * self.problem.KW

    @property
    def taps_per_wave(self) -> int:
        return self.wg_taps // self.waves_t

    @property
    def mt_w(self) -> int:
        return self.tile_m // (self.waves_m * _ATOM)

    @property
    def ct_w(self) -> int:
        return self.tile_c // (self.waves_c * _ATOM)

    @property
    def threads(self) -> int:
        return self.waves_m * self.waves_c * self.waves_t * _WAVE

    @property
    def halo_l(self) -> int:
        return self.problem.PAD_W

    @property
    def halo_r(self) -> int:
        p = self.problem
        return max(0, (p.KW - 1) * p.dil_w + 1 - p.PAD_W - self.S)

    @staticmethod
    def halo_vec(h: int) -> int:
        return _halo_vec(h)

    @property
    def lds_h(self) -> int:
        # The workgroup's filter rows at their dilated offsets.
        return (
            (self.tile_h - 1) * self.S
            + (self.rows_per_group - 1) * self.problem.dil_h
            + 1
        )

    @property
    def lds_w(self) -> int:
        if self.wide_halo:
            nl, nr = self.halo_runs
            return self.S * self.tile_w + _RUN * (nl + nr)
        return self.halo_l + self.S * self.tile_w + self.halo_r

    @property
    def lds_w_stride(self) -> int:
        return self.lds_w + self.lds_wpad

    @property
    def c_stride(self) -> int:
        return self.tile_c + self.lds_pad

    @property
    def dy_stride(self) -> int:
        return self.tile_h * self.tile_w + _DY_PAD

    @property
    def lds_x_elems(self) -> int:
        return self.lds_h * self.lds_w_stride * self.c_stride

    @property
    def lds_dy_elems(self) -> int:
        return self.tile_m * self.dy_stride

    @property
    def epi_elems(self) -> int:
        """LDS elements (16-bit) of one "lds" epilogue slab (it reuses the X
        buffer); a two-stage slab holds f32 values, two elements each."""
        if self.epilogue != "lds":
            return 0
        n = self.waves_m * _ATOM * self.waves_c * _ATOM * self.wg_taps
        return 2 * n if self.two_stage else n

    @property
    def x_buf_elems(self) -> int:
        # + one dump slot for a partial last staging pass.
        return max(self.lds_x_elems + _RUN, self.epi_elems)

    @property
    def x_buf_stride(self) -> int:
        return ceil_div(self.lds_x_elems + _RUN, _RUN) * _RUN

    @property
    def dy_buf_stride(self) -> int:
        return self.lds_dy_elems + _RUN

    @property
    def lds_bytes(self) -> int:
        if self.pp:
            from kernels.common.conv_direct_nchw_wgrad_pp import pp_lds_bytes

            return pp_lds_bytes(self)
        nb = self.lds_buffers
        return 2 * (
            max(nb * self.x_buf_stride, self.epi_elems) + nb * self.dy_buf_stride
        )

    @property
    def k_steps(self) -> int:
        return self.tile_h * self.tile_w // _AK

    @property
    def acc_vgprs(self) -> int:
        return self.mt_w * self.ct_w * self.taps_per_wave * 4

    def n_tiles_hw(self) -> Tuple[int, int]:
        if self.pp:
            from kernels.common.conv_direct_nchw_wgrad_pp import pp_n_tiles_hw

            return pp_n_tiles_hw(self)
        p = self.problem
        return ceil_div(p.Ho, self.tile_h), ceil_div(p.Wo, self.tile_w)

    @property
    def n_tiles(self) -> int:
        nh, nw = self.n_tiles_hw()
        planes = self.problem.Do if self.is_3d else 1
        return self.problem.N * planes * nh * nw

    @property
    def c_k_per_group(self) -> Tuple[int, int]:
        """``(C, K)`` one workgroup's channel tiles span: per group if
        ``grouped``, else the totals."""
        p = self.problem
        if self.grouped:
            return p.cpg, p.kpg
        return p.total_c, p.total_k

    def grid(self, split: int) -> Tuple[int, int, int]:
        """The 3-D (c x y-group, k, split) tile grid; see :meth:`launch_grid`."""
        p = self.problem
        if self.is_3d:
            split *= p.KD
        if self.grouped:
            # Group-major k tiles: (k tiles of one group) * groups.
            cg, kg = self.c_k_per_group
            return (
                ceil_div(cg, self.tile_c) * self.y_groups,
                ceil_div(kg, self.tile_m) * p.groups,
                split,
            )
        if self.c_tail or self.c_mask or self.pp:
            return (
                ceil_div(p.total_c, self.tile_c) * self.y_groups,
                ceil_div(p.total_k, self.tile_m),
                split,
            )
        return (
            p.total_c // self.tile_c * self.y_groups,
            p.total_k // self.tile_m,
            split,
        )

    def launch_grid(self, split: int) -> Tuple[int, int, int]:
        """The grid to launch: :meth:`grid`, flattened to 1-D with ``xcd_remap``."""
        gx, gy, gz = self.grid(split)
        return (gx * gy * gz, 1, 1) if self.xcd_remap else (gx, gy, gz)

    def kernel_name(self) -> str:
        # The problem extents are kernargs: only the baked geometry is named.
        p = self.problem
        return kernel_name_join(
            self.name,
            (f"f{p.KD}x" if self.is_3d else "f") + f"{p.KH}x{p.KW}s{p.stride}p{p.PAD}",
            f"d{p.dil_h}x{p.dil_w}" if p.is_dilated else "",
            f"t{self.tile_m}x{self.tile_c}",
            f"s{self.tile_h}x{self.tile_w}",
            f"w{self.waves_m}x{self.waves_c}x{self.waves_t}",
            f"g{self.stage_group}",
            f"p{self.lds_pad}",
            f"yg{self.y_groups}" if self.y_groups > 1 else "",
            f"wpe{self.waves_per_eu}" if self.waves_per_eu else "",
            "oks" if self.mfma_order == "ks" else "",
            "" if self.prefetch else "nopf",
            "" if self.xcd_remap else "noxcd",
            "" if self.epilogue == "lds" else "edir",
            "k2r" if self.kmap == "2row" else "",
            f"wp{self.lds_wpad}" if self.lds_wpad else "",
            "db" if self.lds_buffers == 2 else "",
            "" if self.atomic else "st",
            "ts" if self.two_stage else "",
            "wt" if self.w_tail else "",
            "ct" if self.c_tail else "",
            "cm" if self.c_mask else "",
            "gr" if self.grouped else "",
            (f"pp{self.pp_depth}" + ("h" if self.pp_pong else "")) if self.pp else "",
            "bf16" if p.dtype == "bf16" else "",
        )

    def validate(self) -> None:
        p = self.problem
        if self.pp:
            from kernels.common.conv_direct_nchw_wgrad_pp import pp_validate

            pp_validate(self)
            return
        check_nchw_problem(p, grouped=self.grouped, depth=self.is_3d)
        if self.is_3d:
            why = _depth_reason(p)
            if why is None and p.up:
                why = "a transposed problem has no wgrad"
            if why is None and not (
                self.two_stage and self.grouped and self.epilogue == "direct"
            ):
                why = "the 3-D wgrad is two_stage, grouped, with the direct epilogue"
            if why is not None:
                raise ValueError(why)
        if p.PAD_W < 0:
            raise ValueError("negative column padding")
        if self.w_tail:
            if not (p.W % _RUN or p.Wo % _RUN):
                raise ValueError(
                    f"w_tail binaries serve W or Wo % {_RUN} != 0 only "
                    f"(W {p.W}, Wo {p.Wo})"
                )
        elif p.W % _RUN or p.Wo % _RUN:
            raise ValueError(f"W {p.W} and Wo {p.Wo} must be multiples of {_RUN}")
        # Every one of these divides somewhere in the derived geometry.
        check_positive(
            tile_m=self.tile_m,
            tile_c=self.tile_c,
            tile_h=self.tile_h,
            tile_w=self.tile_w,
            waves_m=self.waves_m,
            waves_c=self.waves_c,
            waves_t=self.waves_t,
            y_groups=self.y_groups,
        )
        if self.halo_l > _MAX_HALO or self.halo_r > _MAX_HALO:
            raise ValueError(f"halo wider than {_MAX_HALO} columns")
        tw = self.tile_w
        if tw < _RUN or tw & (tw - 1):
            raise ValueError(f"tile_w {tw} must be a power of two >= 8")
        if self.tile_h < 1 or (self.tile_h * tw) % _AK:
            raise ValueError("tile_h * tile_w must be a positive multiple of 32")
        if self.y_groups < 1 or p.KH % self.y_groups:
            raise ValueError(f"y_groups {self.y_groups} must divide KH = {p.KH}")
        if self.waves_t < 1 or self.wg_taps % self.waves_t:
            raise ValueError(
                f"waves_t {self.waves_t} must divide the {self.wg_taps} taps"
            )
        tpw, kw = self.taps_per_wave, p.KW
        if tpw % kw and kw % tpw:
            # Keeps every tap offset a build-time constant past a per-wave base.
            raise ValueError("taps per wave must be a multiple or a divisor of KW")
        cc, kk = self.c_k_per_group
        k_rem, c_rem = kk % self.tile_m, cc % self.tile_c
        ct = self.c_tail or self.c_mask
        if self.tile_m % (self.waves_m * _ATOM) or (k_rem and not ct):
            raise ValueError("tile_m must divide K and be a multiple of waves_m*16")
        if self.tile_c % (self.waves_c * _ATOM) or (c_rem and not ct):
            raise ValueError("tile_c must divide C and be a multiple of waves_c*16")
        if self.c_mask:
            n_t = p.KH * p.KW
            if self.c_tail:
                raise ValueError("c_mask and c_tail are exclusive")
            if not (cc % _RUN or kk % _RUN) and not self.is_3d:
                raise ValueError(
                    f"c_mask binaries serve C or K % {_RUN} != 0 only "
                    f"(K {kk}, C {cc})"
                )
            if not self.atomic:
                raise ValueError("c_mask needs the atomic epilogue")
            if self.epilogue == "lds" and (cc * n_t) % 2:
                raise ValueError("c_mask: the lds epilogue needs C * KH * KW even")
            if (p.total_k * cc * n_t) % 2:
                # The last packed atomic would reach past dW.
                raise ValueError("c_mask: K * C * KH * KW must be even")
        if self.c_tail:
            if not (k_rem or c_rem):
                raise ValueError(
                    "c_tail binaries serve K % tile_m or C % tile_c != 0 only "
                    f"(K {kk}, C {cc})"
                )
            if cc % _RUN or kk % _RUN:
                # Whole staging groups per channel tail.
                raise ValueError(f"c_tail: C and K must be multiples of {_RUN}")
            if self.epilogue != "lds":
                raise ValueError("c_tail needs the lds epilogue")
        g = self.stage_group
        if g not in (4, 8) or self.tile_c % g:
            raise ValueError("stage_group must be 4 or 8 and divide tile_c")
        if self.lds_pad < 0 or self.lds_pad % g:
            raise ValueError("lds_pad must be a non-negative multiple of stage_group")
        if self.c_k_per_group[0] % 2 and not self.c_mask:
            raise ValueError("C must be even (packed 16-bit dW atomics)")
        if self.acc_vgprs > 256:
            raise ValueError(
                f"{self.acc_vgprs} accumulator registers per lane (max 256)"
            )
        if self.threads > 1024:
            raise ValueError("too many threads")
        if self.waves_per_eu < 0:
            raise ValueError("waves_per_eu must be >= 0")
        if self.epilogue not in ("lds", "direct"):
            raise ValueError(f"epilogue {self.epilogue!r} must be 'lds' or 'direct'")
        if self.epilogue == "lds" and self.y_groups != 1:
            raise ValueError("the lds epilogue needs y_groups == 1")
        if self.kmap not in ("row", "2row"):
            raise ValueError(f"kmap {self.kmap!r} must be 'row' or '2row'")
        if self.kmap == "2row" and (self.tile_w % 16 or self.tile_h % 2):
            raise ValueError("kmap '2row' needs tile_w % 16 == 0 and an even tile_h")
        if self.lds_buffers not in (1, 2) or (
            self.lds_buffers == 2 and not self.prefetch
        ):
            raise ValueError("lds_buffers must be 1, or 2 with prefetch")
        if not self.atomic and self.epilogue != "lds":
            raise ValueError("atomic=False needs the lds epilogue")
        if self.two_stage and not self.atomic:
            raise ValueError("two_stage adds into the fp32 workspace: needs atomic")
        if self.lds_wpad < 0:
            raise ValueError("lds_wpad must be >= 0")
        if self.mfma_order not in ("row", "ks"):
            raise ValueError(f"mfma_order {self.mfma_order!r} must be 'row' or 'ks'")
        eb = 2
        # Masked loads add a per-channel soffset to the OOB base.
        if (
            max_operand_bytes(p, eb) + eb * self.stage_group * p.H * p.W + 64
            > _OOB_BASE
        ):
            raise ValueError("tensors must fit below the masked-access offset")


def kstep_origin(spec: DirectNchwWgradSpec, ks: int) -> Tuple[int, int]:
    """Build-time (row, col) of k step ``ks`` (lane group 0's first position)."""
    tw = spec.tile_w
    if spec.kmap == "2row":
        halves = tw // 16
        return ks // halves, 16 * (ks % halves)
    if tw >= _AK:
        return (ks * _AK) // tw, (ks * _AK) % tw
    return ks * (_AK // tw), 0


def kstep_group_pos(spec: DirectNchwWgradSpec, ks: int, g: int) -> Tuple[int, int]:
    """Tile (row, col) of the first of lane group ``g``'s 8 positions."""
    rk, ck = kstep_origin(spec, ks)
    if spec.kmap == "2row":
        return rk + (g % 2) * (spec.tile_h // 2), ck + 8 * (g // 2)
    if spec.tile_w >= _AK:
        return rk, ck + 8 * g
    return rk + (8 * g) // spec.tile_w, (8 * g) % spec.tile_w


def x_read_conflict_ways(spec: DirectNchwWgradSpec, banks: int = 64) -> int:
    """Worst LDS bank-conflict degree of the X transpose reads (model; gfx950:
    gfx942 reads its B fragments without the transpose).

    ``ds_read_b64_tr_b16`` is serviced a 32-lane half-wave per pass over
    ``banks`` 4-byte banks; returns the largest number of distinct dwords
    one bank serves in one pass, over every read the kernel issues (any
    k step, tap, ``rd`` half and c atom; wave-uniform offsets excluded).
    """
    p = spec.problem
    S, CS, LW = spec.S, spec.c_stride, spec.lds_w_stride
    worst = 1
    for ks in range(spec.k_steps):
        for y in range(spec.rows_per_group):
            for x in range(p.KW):
                for rd in range(2):
                    for half in range(2):
                        hit: dict = {}
                        for lane in range(32 * half, 32 * half + 32):
                            g, q, c4 = lane // 16, (lane // 4) % 4, lane % 4
                            r, c = kstep_group_pos(spec, ks, g)
                            pos = (
                                (r * S + y * p.dil_h) * LW
                                + (c + rd * 4 + q) * S
                                + x * p.dil_w
                                + spec.col_lead
                            )
                            d = (pos * CS + c4 * 4) // 2
                            for w in range(2):
                                hit.setdefault((d + w) % banks, set()).add(d + w)
                        worst = max(worst, max(len(v) for v in hit.values()))
    return worst


def conflict_free_pads(
    spec: DirectNchwWgradSpec, pads=range(0, 65, 4), wpads=range(0, 16)
) -> Tuple[int, int, int]:
    """``(ways, lds_pad, lds_wpad)`` minimising the modelled X-read conflicts,
    then the X window's LDS footprint."""
    from dataclasses import replace

    best = None
    for pad in pads:
        if pad % spec.stage_group:
            continue
        for wp in wpads:
            s2 = replace(spec, lds_pad=pad, lds_wpad=wp)
            key = (x_read_conflict_ways(s2), s2.lds_x_elems, pad, wp)
            if best is None or key < best:
                best = key
            if best[0] == 1 and key[0] == 1:
                break
    return best[0], best[2], best[3]


def is_valid_direct_nchw_wgrad_spec(
    spec: DirectNchwWgradSpec, arch: str = "gfx950"
) -> Tuple[bool, str]:
    """``(ok, reason)`` for ``spec`` on ``arch`` without raising."""
    from rocke.core.arch import ArchTarget

    try:
        target = ArchTarget.from_gfx(arch)
        spec.validate()
        # The 16x16x32 MFMA, or (gfx942) two 16x16x16 per K=32 step.
        why = k32_mfma_reason(target, arch, spec.problem.dtype)
        if why:
            return False, why
        if target.wave_size != _WAVE:
            return False, f"needs wave64 (absent on {arch})"
        why = nchw_wgrad_arch_reason(arch)
        if why:
            return False, why
        if spec.pp and 1 not in target.async_lds_dwords:
            return False, f"pp needs buffer_load ... lds (absent on {arch})"
        if spec.threads > target.max_threads_per_block:
            return False, f"{spec.threads} threads exceed the arch limit"
        if not target.fits_lds(spec.lds_bytes):
            return (
                False,
                f"LDS {spec.lds_bytes} B exceeds {target.lds_capacity_bytes} B",
            )
    except (ValueError, KeyError) as e:
        return False, str(e)
    return True, "ok"


def direct_nchw_wgrad_signature(spec: DirectNchwWgradSpec) -> list:
    """The kernel's arguments. ``dW`` is the fp32 KCYX workspace of a ``two_stage``
    binary (Stage 1 adds every split's partials there; a cast writes the 16-bit dW)."""
    dt = "bf16" if spec.problem.dtype == "bf16" else "f16"
    sig = (
        SignatureBuilder()
        .ptr("dY", dt)
        .ptr("X", dt)
        .ptr("dW", "f32" if spec.two_stage else dt)
        .scalar("dY_bytes", "i32")
        .scalar("X_bytes", "i32")
        .scalar("split", "i32")
        .scalar("N", "i32")
        .scalar("C", "i32")
        .scalar("K", "i32")
        .scalar("H", "i32")
        .scalar("W", "i32")
        .scalar("Ho", "i32")
        .scalar("Wo", "i32")
        .scalar("nwt_magic", "i32")
        .scalar("nwt_shift", "i32")
        .scalar("nht_magic", "i32")
        .scalar("nht_shift", "i32")
        .scalar("num_xcds", "i32")
    )
    if spec.grouped:
        # Grouped binaries only: C / K are the totals, this the group count.
        sig = sig.scalar("groups", "i32")
    if spec.is_3d:
        sig = sig.scalar("Di", "i32").scalar("Do", "i32")
    return sig.build()


class _IntOps:
    """Python-int twin of the IRBuilder ops :func:`xcd_remap` emits (every
    operand is non-negative, so ``//`` matches the kernel's signed division)."""

    @staticmethod
    def const_i32(v: int) -> int:
        return v

    @staticmethod
    def add(a: int, b: int) -> int:
        return a + b

    @staticmethod
    def mul(a: int, b: int) -> int:
        return a * b

    @staticmethod
    def div(a: int, b: int) -> int:
        return a // b

    @staticmethod
    def mod(a: int, b: int) -> int:
        return a % b

    @staticmethod
    def smin(a: int, b: int) -> int:
        return min(a, b)


def xcd_remap(ops, lin, n_blocks, xcds):
    """The logical block id of dispatch id ``lin`` in an ``n_blocks`` grid.

    Dispatch deals block ids round-robin over the device's ``xcds`` XCDs
    (the ``num_xcds`` kernarg); XCD ``x`` gets ``n_blocks // xcds`` ids plus
    one of the ``n_blocks % xcds`` tail ids when ``x`` is below the tail, and
    the remap hands it the contiguous logical run that starts after the runs
    of XCDs ``0..x-1``.
    Those runs tile ``[0, n_blocks)`` exactly for any ``n_blocks``, tail
    included: a bijection, so no tile is skipped or accumulated twice.

    ``ops`` is the kernel's ``IRBuilder`` (the emitted IR) or :class:`_IntOps`
    (the same arithmetic on host ints, which the tests enumerate)."""
    xcd = ops.mod(lin, xcds)
    pos = ops.div(lin, xcds)
    per_x = ops.div(n_blocks, xcds)
    rem = ops.mod(n_blocks, xcds)
    return ops.add(ops.add(ops.mul(xcd, per_x), ops.smin(xcd, rem)), pos)


def xcd_remap_host(lin: int, n_blocks: int, xcds: int = DEFAULT_NUM_XCDS) -> int:
    """:func:`xcd_remap` on host ints."""
    return xcd_remap(_IntOps, lin, n_blocks, xcds)


def check_direct_nchw_wgrad_launch(
    spec: DirectNchwWgradSpec, dY_bytes: int, X_bytes: int, split: int
) -> None:
    """Host-side launch guard of a binary built from ``spec``; ``ValueError``
    with the reason when the launch is unsafe.

    ``spec.problem`` is the launched problem (its extents are the N, C, K,
    H, W, Ho, Wo kernargs), so the size kernargs must agree with it:
    ``dY_bytes`` and ``X_bytes`` (each operand's buffer bound) are exactly
    the bytes ``spec.problem`` implies -- larger defeats the hardware bounds
    check, smaller silently reads zeros -- and ``split`` (the spatial-tile
    partition) is at least 1, exactly 1 without atomics (plain stores have
    one writer per dW element), keeps the launched grid within i32 block
    ids, and keeps ``n_tiles + split - 1`` (the kernel's i32 tile-partition
    numerator) within i32. dW has no size kernarg: its bound comes from the
    C and K kernargs."""
    p = spec.problem
    eb = 2
    di, do = (p.D, p.Do) if spec.is_3d else (1, 1)
    for name, have, want in (
        ("dY_bytes", dY_bytes, eb * p.N * p.total_k * do * p.Ho * p.Wo),
        ("X_bytes", X_bytes, eb * p.N * p.total_c * di * p.H * p.W),
    ):
        if isinstance(have, bool) or not isinstance(have, int) or have != want:
            raise ValueError(f"{name} {have!r} != {want} implied by the spec")
    check_positive(split=split)
    if not spec.atomic and split != 1:
        raise ValueError(f"split {split} needs atomic=True (plain stores race)")
    gx, gy, gz = spec.grid(split)
    if gx * gy * gz > _I32_MAX:
        raise ValueError(f"split {split} makes a grid past the i32 block ids")
    # The kernel's i32 ``per = (n_tiles + split - 1) / split`` must not wrap.
    # (Capping split at n_tiles would also do, but it refuses valid launches
    # whose extra blocks are empty.)
    if spec.n_tiles + split - 1 > _I32_MAX:
        raise ValueError(
            f"split {split} overflows the kernel's i32 tile partition "
            f"({spec.n_tiles} spatial tiles)"
        )


def direct_nchw_wgrad_launch_values(
    spec: DirectNchwWgradSpec,
    dY_ptr: int,
    X_ptr: int,
    dW_ptr: int,
    dY_bytes: int,
    X_bytes: int,
    split: int,
    num_xcds: int = DEFAULT_NUM_XCDS,
) -> dict:
    """The launch values of a binary built from ``spec``, after
    :func:`check_direct_nchw_wgrad_launch`; ``spec.problem`` supplies the
    runtime extents and ``num_xcds`` is the device's XCD count (the block
    remap's; any count >= 1 is correct, the device's keeps a slice on one L2).

    The spatial-tile decode divides by the tile counts along ``Wo`` and
    ``Ho`` once per tile; their magic-division pairs come from the host.
    """
    check_direct_nchw_wgrad_launch(spec, dY_bytes, X_bytes, split)
    if isinstance(num_xcds, bool) or not isinstance(num_xcds, int) or num_xcds < 1:
        raise ValueError(f"num_xcds {num_xcds!r} must be an int >= 1")
    p = spec.problem
    nht, nwt = spec.n_tiles_hw()
    nwt_m, nwt_s = calculate_magic_numbers(nwt)
    nht_m, nht_s = calculate_magic_numbers(nht)
    out = {
        "dY": int(dY_ptr),
        "X": int(X_ptr),
        "dW": int(dW_ptr),
        "dY_bytes": int(dY_bytes),
        "X_bytes": int(X_bytes),
        "split": int(split),
        "N": int(p.N),
        "C": int(p.total_c),
        "K": int(p.total_k),
        "H": int(p.H),
        "W": int(p.W),
        "Ho": int(p.Ho),
        "Wo": int(p.Wo),
        # The multipliers are uint32 bit patterns in an i32 slot.
        "nwt_magic": nwt_m - (1 << 32) if nwt_m >= 1 << 31 else nwt_m,
        "nwt_shift": nwt_s,
        "nht_magic": nht_m - (1 << 32) if nht_m >= 1 << 31 else nht_m,
        "nht_shift": nht_s,
        "num_xcds": int(num_xcds),
    }
    if spec.grouped:
        out["groups"] = int(p.groups)
    if spec.is_3d:
        out["Di"], out["Do"] = int(p.D), int(p.Do)
    return out


def build_direct_conv_nchw_wgrad(
    spec: DirectNchwWgradSpec, arch: str = "gfx950"
) -> KernelDef:
    """Build the IR of one direct-style native-NCHW wgrad kernel.

    Only the filter, stride, padding and dtype of ``spec.problem`` are baked;
    the extents are kernargs (:func:`direct_nchw_wgrad_signature`).
    """
    ok, why = is_valid_direct_nchw_wgrad_spec(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid DirectNchwWgradSpec for {arch}: {why}")
    if spec.pp:
        from kernels.common.conv_direct_nchw_wgrad_pp import (
            build_direct_conv_nchw_wgrad_pp,
        )

        return build_direct_conv_nchw_wgrad_pp(spec, arch)

    from rocke.core.arch import ArchTarget

    p = spec.problem
    dtype = p.dtype
    io = BF16 if dtype == "bf16" else F16
    EB = 2
    S, P = p.stride, p.PAD
    KW = p.KW
    # Dilation: tap (y, x) at window offset (y*DH, x*DW).
    DH, DW = p.dil_h, p.dil_w
    T = p.KH * KW
    YG = spec.rows_per_group
    TM, TC, TH, TW = spec.tile_m, spec.tile_c, spec.tile_h, spec.tile_w
    G = spec.stage_group
    THREADS = spec.threads
    MT_W, CT_W, TPW = spec.mt_w, spec.ct_w, spec.taps_per_wave
    # LDS_W is the window's row stride in positions (lds_w + lds_wpad).
    LDS_H, LDS_W, CS = spec.lds_h, spec.lds_w_stride, spec.c_stride
    DYS = spec.dy_stride
    HALO_L, HALO_R = spec.halo_l, spec.halo_r
    KSTEPS = spec.k_steps
    WT = spec.w_tail
    # c_mask runs the c_tail grid and masks, plus per-channel X masks.
    CM = spec.c_mask
    CT = spec.c_tail or CM
    GR = spec.grouped

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    if spec.waves_per_eu:
        b.kernel.attrs["waves_per_eu"] = (spec.waves_per_eu, 8)

    dY = b.param("dY", PtrType(io, "global"), noalias=True, readonly=True, align=16)
    X = b.param("X", PtrType(io, "global"), noalias=True, readonly=True, align=16)
    TS = spec.two_stage
    # two_stage: dW is the fp32 KCYX workspace (Stage 1 of a two-stage launch).
    dW = b.param("dW", PtrType(F32 if TS else io, "global"), noalias=True, align=4)
    dY_bytes = b.param("dY_bytes", I32)
    X_bytes = b.param("X_bytes", I32)
    split = b.param("split", I32)
    # Runtime extents (wave-uniform kernargs, so all the shape math is scalar).
    N, C, K, H, W, Ho, Wo = (
        b.param(n, I32) for n in ("N", "C", "K", "H", "W", "Ho", "Wo")
    )
    # Magic-division pairs of the tile counts along Wo / Ho (host-computed):
    # the per-tile decode is then scalar mul-hi / add / shift.
    nwt_m, nwt_s, nht_m, nht_s = (
        b.param(n, I32) for n in ("nwt_magic", "nwt_shift", "nht_magic", "nht_shift")
    )
    # The device's XCD count, for the block remap (xcd_remap).
    num_xcds = b.param("num_xcds", I32)
    # Image strides span every group; C / K below are per group (grouped).
    C_img, K_img = C, K
    if GR:
        n_groups = b.param("groups", I32)
        C = b.div(C_img, n_groups)
        K = b.div(K_img, n_groups)
    D3 = spec.is_3d
    if D3:
        Di, Do = b.param("Di", I32), b.param("Do", I32)

    def ci(v: int) -> Value:
        return b.const_i32(v)

    c0, c1 = ci(0), ci(1)
    HW, HoWo = b.mul(H, W), b.mul(Ho, Wo)
    if D3:
        # One plane; HW / HoWo stay the distance between two channels.
        HW_plane, HoWo_plane = HW, HoWo
        HW, HoWo = b.mul(HW, Di), b.mul(HoWo, Do)
    NHT = b.div(b.add(Ho, ci(TH - 1)), ci(TH))
    NWT = b.div(b.add(Wo, ci(TW - 1)), ci(TW))
    N_TILES = b.mul(N, b.mul(NHT, NWT))
    if D3:
        N_TILES = b.mul(N_TILES, Do)
    # The (c x y-group, k) tile grid of :meth:`DirectNchwWgradSpec.grid`.
    if CT:
        GX = b.mul(b.div(b.add(C, ci(TC - 1)), ci(TC)), ci(spec.y_groups))
        GY = b.div(b.add(K, ci(TM - 1)), ci(TM))
    else:
        GX = b.mul(b.div(C, ci(TC)), ci(spec.y_groups))
        GY = b.div(K, ci(TM))
    if GR:
        # Group-major k tiles: tile by of group by / (k tiles of one).
        GYG = GY
        GY = b.mul(GYG, n_groups)
    oob = ci(_OOB_BASE)
    dy_rsrc = b.buffer_rsrc(dY, dY_bytes)
    x_rsrc = b.buffer_rsrc(X, X_bytes)

    NBUF = spec.lds_buffers
    XB, DB = spec.x_buf_stride, spec.dy_buf_stride
    x_lds = b.smem_alloc(io, [1, max(NBUF * XB, spec.epi_elems)], name_hint="lds_x")
    dy_lds = b.smem_alloc(io, [1, NBUF * DB], name_hint="lds_dy")
    x_dump = ci(spec.lds_x_elems)
    dy_dump = ci(spec.lds_dy_elems)

    tid = b.thread_id_x()
    lane = b.mod(tid, ci(_WAVE))
    wave_id = b.readfirstlane(b.div(tid, ci(_WAVE)))
    wave_m = b.mod(wave_id, ci(spec.waves_m))
    rest_w = b.div(wave_id, ci(spec.waves_m))
    wave_c = b.mod(rest_w, ci(spec.waves_c))
    wave_t = b.div(rest_w, ci(spec.waves_c))

    if spec.xcd_remap:
        # 1-D grid. Dispatch deals block ids round-robin over the XCDs;
        # renumber so each XCD gets a contiguous run of logical ids, i.e. the
        # (c, y-group, k) tiles of the same spatial slice, which then share
        # that XCD's L2 for the X window and the dY tile.
        n_xy = b.mul(GX, GY)
        lin = b.block_id_x()
        n_blocks = b.mul(split, n_xy)
        if D3:
            n_blocks = b.mul(n_blocks, ci(p.KD))
        lin = xcd_remap(b, lin, n_blocks, num_xcds)
        bx = b.mod(lin, GX)
        rest = b.div(lin, GX)
        by = b.mod(rest, GY)
        z = b.div(rest, GY)
    else:
        bx, by, z = b.block_id_x(), b.block_id_y(), b.block_id_z()
    if D3:
        kz = b.mod(z, ci(p.KD))
        z = b.div(z, ci(p.KD))
    if spec.y_groups > 1:
        y_grp = b.mod(bx, ci(spec.y_groups))
        c_tile = b.div(bx, ci(spec.y_groups))
        y0 = b.mul(y_grp, ci(YG))
    else:
        c_tile = bx
        y0 = c0
    if GR:
        grp = b.div(by, GYG)
        by = b.mod(by, GYG)
        g_k0 = b.mul(grp, K)  # the group's first output channel
        # The group's dY / X channel planes.
        dy_g = b.mul(g_k0, HoWo)
        x_g = b.mul(b.mul(grp, C), HW)
    m_base = b.mul(by, ci(TM))
    c_base = b.mul(c_tile, ci(TC))

    # ---- spatial-tile slice of this split ----------------------------------
    per = b.div(b.add(N_TILES, b.sub(split, c1)), split)
    t_lo = b.mul(z, per)
    t_hi = b.smin(b.add(t_lo, per), N_TILES)

    # ---- staging units ------------------------------------------------------
    def passes(n_units: int):
        out = []
        for j in range(ceil_div(n_units, THREADS)):
            u = b.add(tid, ci(j * THREADS)) if j else tid
            in_tile = b.cmp_lt(u, ci(n_units)) if n_units % THREADS else None
            out.append((u, in_tile))
        return out

    # dY units (k, row, v), v fastest: one dwordx4 + one ds_write_b128.
    NVY = TW // _RUN
    dy_units = []
    # c_tail: per dY unit "channel < K", per X unit "staging group < C"
    # (loop invariant; C % G == 0, so a group is all in or all out).
    dy_kok: List[Value] = []
    x_cok: List[Value] = []
    # c_mask: first channel of each X unit (channel g of it: < C each).
    x_c0: List[Value] = []
    for u, in_tile in passes(TM * TH * NVY):
        v = b.mod(u, ci(NVY))
        r2 = b.div(u, ci(NVY))
        row = b.mod(r2, ci(TH))
        k = b.div(r2, ci(TH))
        # Loop-invariant part of the element offset: channel, row and run.
        src = b.add(
            b.add(b.mul(b.add(m_base, k), HoWo), b.mul(row, Wo)), b.mul(v, ci(_RUN))
        )
        dst = b.add(b.mul(k, ci(DYS)), b.add(b.mul(row, ci(TW)), b.mul(v, ci(_RUN))))
        if in_tile is not None:
            dst = b.select(in_tile, dst, dy_dump)
        if CT:
            dy_kok.append(b.cmp_lt(b.add(m_base, k), K))
        dy_units.append((src, row, v, dst, in_tile))

    # X body units (cg, wr, v), v fastest: G dwordx4 (one per channel), then
    # 8 G-wide LDS vectors at [wr][HALO_L + 8v + e][cg*G].
    NVX = S * TW // _RUN
    NCG = TC // G
    # Wide halos: runs v in [0, NL + NVX + NR) from column S*wo0 - 8*NL at LDS
    # column 8*v (the halo runs are whole runs of the body pass); the unit's
    # run index is then v - NL.
    WIDE = spec.wide_halo
    NL, NR = spec.halo_runs
    NVW = NVX + NL + NR if WIDE else NVX
    x_body = []
    for u, in_tile in passes(NCG * LDS_H * NVW):
        v = b.mod(u, ci(NVW))
        r2 = b.div(u, ci(NVW))
        cg = b.mod(r2, ci(NCG))
        wr = b.div(r2, ci(NCG))
        vv = b.sub(v, ci(NL)) if WIDE else v
        # Loop-invariant part of the element offset: channel, window row, run.
        src = b.add(
            b.add(b.mul(b.add(c_base, b.mul(cg, ci(G))), HW), b.mul(wr, W)),
            b.mul(vv, ci(_RUN)),
        )
        dst0 = b.add(
            b.mul(
                b.add(
                    b.mul(wr, ci(LDS_W)),
                    (
                        b.mul(v, ci(_RUN))
                        if WIDE
                        else b.add(b.mul(v, ci(_RUN)), ci(HALO_L))
                    ),
                ),
                ci(CS),
            ),
            b.mul(cg, ci(G)),
        )
        if in_tile is not None:
            dst0 = b.select(in_tile, dst0, x_dump)
            step = b.select(in_tile, ci(CS), c0)
        else:
            step = None
        dsts = []
        for e in range(_RUN):
            if e == 0:
                dsts.append(dst0)
            elif step is None:
                dsts.append(b.add(dst0, ci(e * CS)))
            else:
                dsts.append(b.add(dst0, b.mul(step, ci(e))))
        if CT:
            c_first = b.add(c_base, b.mul(cg, ci(G)))
            x_cok.append(b.cmp_lt(c_first, C))
            if CM:
                x_c0.append(c_first)
        x_body.append((src, wr, vv, list(range(_RUN)), dsts, _RUN, in_tile))

    # X halo units (cg, wr) per side: G aligned hv-wide loads, the h columns
    # next to the body are written.
    x_halo = []
    x_halo_cok: List[Value] = []
    x_halo_c0: List[Value] = []
    for side, h in (("l", HALO_L), ("r", HALO_R)):
        if not h or WIDE:
            continue
        hv = spec.halo_vec(h)
        for u, in_tile in passes(NCG * LDS_H):
            cg = b.mod(u, ci(NCG))
            wr = b.div(u, ci(NCG))
            src = b.add(b.mul(b.add(c_base, b.mul(cg, ci(G))), HW), b.mul(wr, W))
            if side == "l":
                elems = list(range(hv - h, hv))
                col0 = 0  # LDS columns [0, h)
                wofs = -hv
            else:
                elems = list(range(h))
                col0 = HALO_L + S * TW
                wofs = S * TW
            base = b.add(
                b.mul(b.add(b.mul(wr, ci(LDS_W)), ci(col0)), ci(CS)), b.mul(cg, ci(G))
            )
            dsts = []
            for i, _e in enumerate(elems):
                d = b.add(base, ci(i * CS)) if i else base
                if in_tile is not None:
                    d = b.select(in_tile, d, x_dump)
                dsts.append(d)
            if CT:
                c_first = b.add(c_base, b.mul(cg, ci(G)))
                x_halo_cok.append(b.cmp_lt(c_first, C))
                if CM:
                    x_halo_c0.append(c_first)
            x_halo.append((src, wr, (side, wofs), elems, dsts, hv, in_tile))

    x_cok += x_halo_cok
    x_c0 += x_halo_c0
    # Per-channel soffsets of the G staging loads of one unit.
    x_soff = [b.mul(HW, ci(g * EB)) if g else c0 for g in range(G)]

    def tile_origin(t: Value):
        r2 = do_magic_division_dynamic(b, t, nwt_m, nwt_s)
        tw_i = b.sub(t, b.mul(r2, NWT))
        n = do_magic_division_dynamic(b, r2, nht_m, nht_s)
        th_i = b.sub(r2, b.mul(n, NHT))
        return n, b.mul(th_i, ci(TH)), b.mul(tw_i, ci(TW))

    def issue_loads(t: Value):
        n, ho0, wo0 = tile_origin(t)
        live = b.cmp_lt(t, t_hi)
        if D3:
            # The tile's image index counts output planes.
            plane, n = n, b.div(n, Do)
            d_out = b.sub(plane, b.mul(n, Do))
            d_in = b.add(b.sub(b.mul(d_out, ci(S)), ci(P)), kz)
        # dY
        dy_n = b.mul(n, b.mul(K_img, HoWo))
        if GR:
            dy_n = b.add(dy_n, dy_g)
        if D3:
            dy_n = b.add(dy_n, b.mul(d_out, HoWo_plane))
            d_ok = b.land(b.cmp_ge(d_in, c0), b.cmp_lt(d_in, Di))
        dy_img = b.add(dy_n, b.add(b.mul(ho0, Wo), wo0))
        dys = []
        for ui, (src, row, v, _dst, in_tile) in enumerate(dy_units):
            ho = b.add(ho0, row)
            wo = b.add(wo0, b.mul(v, ci(_RUN)))
            ok = b.land(live, b.land(b.cmp_lt(ho, Ho), b.cmp_lt(wo, Wo)))
            if in_tile is not None:
                ok = b.land(ok, in_tile)
            if CT:
                ok = b.land(ok, dy_kok[ui])
            e = b.add(dy_img, src)
            off = b.select(ok, b.mul(e, ci(EB)), oob)
            dys.append(b.buffer_load_vN(dy_rsrc, off, c0, io, _RUN))
        # X window: rows h = S*ho0 - P + y0 + wr, body columns from S*wo0.
        h0 = b.add(b.sub(b.mul(ho0, ci(S)), ci(P)), b.mul(y0, ci(DH)) if DH > 1 else y0)
        w0 = b.mul(wo0, ci(S))
        # Image, first window row and first body column (wave-uniform).
        x_n = b.mul(n, b.mul(C_img, HW))
        if GR:
            x_n = b.add(x_n, x_g)
        if D3:
            x_n = b.add(x_n, b.mul(d_in, HW_plane))
            live = b.land(live, d_ok)
        x_img = b.add(b.add(x_n, b.mul(h0, W)), w0)
        xs = []
        for ui, (src, wr, kind, _elems, _dsts, width, in_tile) in enumerate(
            x_body + x_halo
        ):
            h = b.add(h0, wr)
            ok = live
            if "rows_unmasked" not in _MUTATIONS:
                ok = b.land(ok, b.land(b.cmp_ge(h, c0), b.cmp_lt(h, H)))
            if not isinstance(kind, tuple):  # body unit: kind is its run index v
                col = b.mul(kind, ci(_RUN))
                w = b.add(w0, col)
                ok = b.land(ok, b.cmp_lt(w, W))
                if WIDE:  # the left halo runs
                    ok = b.land(ok, b.cmp_ge(w, c0))
                e = b.add(x_img, src)
            else:
                side, wofs = kind
                w = b.add(w0, ci(wofs))
                if "halo_unmasked" not in _MUTATIONS:
                    wok = b.cmp_ge(w, c0) if side == "l" else b.cmp_lt(w, W)
                    ok = b.land(ok, wok)
                e = b.add(b.add(x_img, src), ci(wofs))
            if in_tile is not None:
                ok = b.land(ok, in_tile)
            if CT:
                ok = b.land(ok, x_cok[ui])
            if "no_loads" in _MUTATIONS:  # profiling only: every load reads zero
                ok = b.cmp_lt(t_hi, c0)
            off = b.select(ok, b.mul(e, ci(EB)), oob)
            for g in range(G):
                o = off
                if CM and g:
                    # Channel g of the unit (channel 0: x_cok).
                    o = b.select(b.cmp_lt(b.add(x_c0[ui], ci(g)), C), off, oob)
                xs.append(b.buffer_load_vN(x_rsrc, o, x_soff[g], io, width))
        return dys, xs

    if D3:
        last_grp = b.cmp_eq(grp, b.sub(n_groups, c1))
        dy_end = tail_end_load(b, dtype, dy_rsrc, dY_bytes)
        x_end = tail_end_load(b, dtype, x_rsrc, X_bytes)

        def _dy_last(ui, last_img, do1, ho0) -> Value:
            """dY unit ``ui`` is the last row of the last channel and plane."""
            row = dy_units[ui][1]
            k = b.add(m_base, b.div(b.div(_unit_id(ui), ci(NVY)), ci(TH)))
            at = b.land(
                b.cmp_eq(k, b.sub(K, c1)), b.cmp_eq(b.add(ho0, row), b.sub(Ho, c1))
            )
            return b.land(
                b.land(at, last_grp), b.land(last_img, b.cmp_eq(do1, b.sub(Do, c1)))
            )

        def _unit_id(ui) -> Value:
            return b.add(tid, ci(ui * THREADS)) if ui else tid

        x_first = []  # first channel of each X unit
        for units in (x_body, x_halo):
            per_pass = {}
            for unit in units:
                side = unit[2][0] if isinstance(unit[2], tuple) else "b"
                j = per_pass.get(side, 0)
                per_pass[side] = j + 1
                u = _unit_id(j)
                cg = b.mod(b.div(u, ci(NVW)) if side == "b" else u, ci(NCG))
                x_first.append(b.add(c_base, b.mul(cg, ci(G))))

        def _x_last_c(ui, g) -> Value:
            """Channel ``g`` of X unit ``ui`` is X's last channel."""
            return b.land(last_grp, b.cmp_eq(b.add(x_first[ui], ci(g)), b.sub(C, c1)))

    def commit(dys, xs, yo=None, xo=None, t=None) -> None:
        """Stage one tile's loads; ``yo`` / ``xo``: runtime buffer offsets.
        ``t``: the tile the loads belong to (``w_tail`` masks)."""
        if WT:
            # Columns left in the row from each unit's first load column of
            # tile t; element e is kept only when e < that.
            _n, _h, wo0 = tile_origin(t)
            w0 = b.mul(wo0, ci(S))
            zero = b.vec_extract(b.zero_vec(io, 2), 0)
            if D3:
                np1 = b.div(_n, Do)
                do1 = b.sub(_n, b.mul(np1, Do))
                di1 = b.add(b.sub(b.mul(do1, ci(S)), ci(P)), kz)
                last_img = b.cmp_eq(np1, b.sub(N, c1))
                h1 = b.add(b.sub(b.mul(_h, ci(S)), ci(P)), y0)

            def _ends(vals, rem, last, tail):
                """3-D: ``vals`` with the tensor's last element, which its run
                may read as zero (tail_end_load), put back in the run that
                ends the tensor (``last``)."""
                at = b.sub(rem, c1)
                return [
                    b.select(b.land(last, b.cmp_eq(ci(e), at)), tail, x)
                    for e, x in vals
                ]

            def _masked(vals, rem):
                return [
                    b.select(b.cmp_lt(ci(e), rem), x, zero) for e, x in enumerate(vals)
                ]

        for ui, ((_s, _r, v, dst, _it), val) in enumerate(zip(dy_units, dys)):
            d = dst if yo is None else b.add(dst, yo)
            if WT:
                rem = b.sub(Wo, b.add(wo0, b.mul(v, ci(_RUN))))
                vals = [b.vec_extract(val, e) for e in range(_RUN)]
                if D3:
                    vals = _ends(
                        enumerate(vals), rem, _dy_last(ui, last_img, do1, _h), dy_end
                    )
                val = b.vec_pack(_masked(vals, rem), io)
            b.smem_store_vN(dy_lds, [c0, d], val, _RUN)
        i = 0
        for _s, _wr, kind, elems, dsts, _w, _it in x_body + x_halo:
            runs = xs[i : i + G]
            ui = i // G
            i += G
            if WT:
                if isinstance(kind, tuple):  # halo: (side, column offset)
                    col = b.add(w0, ci(kind[1]))
                else:  # body: run index
                    col = b.add(w0, b.mul(kind, ci(_RUN)))
                rem = b.sub(W, col)
            for e, d in zip(elems, dsts):
                vals = [b.vec_extract(r, e) for r in runs]
                if WT and D3:
                    x_last = b.land(
                        b.land(last_img, b.cmp_eq(di1, b.sub(Di, c1))),
                        b.cmp_eq(b.add(h1, _wr), b.sub(H, c1)),
                    )
                    vals = [
                        _ends([(e, x)], rem, b.land(x_last, _x_last_c(ui, g)), x_end)[0]
                        for g, x in enumerate(vals)
                    ]
                if WT:
                    keep = b.cmp_lt(ci(e), rem)
                    vals = [b.select(keep, x, zero) for x in vals]
                vec = b.vec_pack(vals, io)
                d = d if xo is None else b.add(d, xo)
                b.smem_store_vN(x_lds, [c0, d], vec, G)

    # ---- MFMA fragment addresses ---------------------------------------------
    lane_lo = b.mod(lane, ci(_ATOM))
    lane_g = b.div(lane, ci(_ATOM))  # 8-position group of the fragment
    lane_q = b.mod(b.div(lane, ci(4)), ci(4))
    lane_c4 = b.mod(lane, ci(4))
    # Lane group g = lane / 16 holds the 8 positions starting at tile
    # (row, col) = group_pos(ks, g): a build-time part from the k step plus
    # a lane part from g (see :func:`kstep_group_pos`).
    if spec.kmap == "2row":
        rowg = b.mul(b.mod(lane_g, ci(2)), ci(TH // 2))
        colg = b.mul(b.div(lane_g, ci(2)), ci(_RUN))
    elif TW >= _AK:
        rowg, colg = c0, b.mul(lane_g, ci(_RUN))
    else:
        rowg = b.div(b.mul(lane_g, ci(_RUN)), ci(TW))
        colg = b.mod(b.mul(lane_g, ci(_RUN)), ci(TW))
    # A (dY): [k][row*TW + col], k = lane % 16, the group's 8 positions.
    a_base = b.add(
        b.mul(b.add(b.mul(wave_m, ci(MT_W * _ATOM)), lane_lo), ci(DYS)),
        b.add(b.mul(rowg, ci(TW)), colg),
    )
    # B (X), transpose reads: lane reads position (group start + rd*4 + q),
    # channels c4*4 .. +3. Without them (gfx942): position group start + j
    # (j in the read's build-time offset), channel lane % 16.
    TR = ArchTarget.from_gfx(arch).memory.has_ds_read_tr
    tap0 = b.mul(wave_t, ci(TPW))
    y_w = b.div(tap0, ci(KW))
    x_w = b.mod(tap0, ci(KW))
    # The wave's first tap at its dilated window offset.
    y_wo = b.mul(y_w, ci(DH)) if DH > 1 else y_w
    x_wo = b.mul(x_w, ci(DW)) if DW > 1 else x_w
    if spec.col_lead:
        x_wo = b.add(x_wo, ci(spec.col_lead))
    b_base = b.add(
        b.add(
            b.mul(
                b.add(
                    b.mul(b.add(b.mul(rowg, ci(S)), y_wo), ci(LDS_W)),
                    b.add(b.mul(b.add(colg, lane_q) if TR else colg, ci(S)), x_wo),
                ),
                ci(CS),
            ),
            b.mul(lane_c4, ci(4)) if TR else lane_lo,
        ),
        b.mul(wave_c, ci(CT_W * _ATOM)),
    )

    def ks_pos(ks: int) -> Tuple[int, int]:
        return kstep_origin(spec, ks)

    # 16x16x32, or (gfx942) two 16x16x16 over the fragment halves.
    mfma = K32Mfma(b, arch, dtype)

    def acc_i(mt: int, t: int, ct: int) -> int:
        return (mt * TPW + t) * CT_W + ct

    def _trunc(v: Value) -> Value:
        return b.trunc_f32_to_bf16(v) if dtype == "bf16" else b.trunc_f32_to_f16(v)

    if "no_b_reads" in _MUTATIONS:
        # A lane-varying stand-in operand so the MFMAs cannot be folded.
        lane_h = _trunc(b.sitofp_f32(lane))
        lane_vec = mfma.pack([lane_h] * _RUN)

    # Fragment-read bases of the buffer the MFMAs of this tile read.
    cur = {"a": a_base, "b": None}

    def read_a(ks: int, mt: int) -> Value:
        rk, ck = ks_pos(ks)
        off = mt * _ATOM * DYS + rk * TW + ck
        return mfma.operand(
            b.smem_load_vN(dy_lds, c0, b.add(cur["a"], ci(off)), dtype=io, n=_RUN)
        )

    def read_b(wrow: int, ck: int, xx: int, ct: int) -> Value:
        if "no_b_reads" in _MUTATIONS:  # profiling only
            return lane_vec
        if not TR:
            # Eight 16-bit reads: element j at position group start + j.
            elems = []
            for j in range(_RUN):
                off = (wrow * LDS_W + (ck + j) * S + xx) * CS + ct * _ATOM
                v = b.smem_load_vN(x_lds, c0, b.add(cur["b"], ci(off)), dtype=io, n=1)
                elems.append(b.vec_extract(v, 0))
            return mfma.pack(elems)
        frs = []
        for rd in range(2):
            off = (wrow * LDS_W + (ck + rd * 4) * S + xx) * CS + ct * _ATOM
            frs.append(
                b.ds_read_tr16_b64(x_lds, c0, b.add(cur["b"], ci(off)), dtype=io)
            )
        return mfma.operand(b.vec_concat(frs[0], frs[1]))

    def emit_mfmas(accs: List[Value]) -> None:
        if "no_mfma" in _MUTATIONS:  # profiling only
            return
        if spec.mfma_order == "ks":
            for ks in range(KSTEPS):
                a_fr = [read_a(ks, mt) for mt in range(MT_W)]
                rk, ck = ks_pos(ks)
                for t in range(TPW):
                    for ct in range(CT_W):
                        b_fr = read_b(rk * S + t // KW * DH, ck, t % KW * DW, ct)
                        for mt in range(MT_W):
                            i = acc_i(mt, t, ct)
                            accs[i] = mfma(a_fr[mt], b_fr, accs[i])
            return
        # "row": one X fragment per (window row, column phase, tap column,
        # c atom), shared by every (k step, filter row) pair that lands on it
        # -- at stride 1 a window row serves up to KH k steps.
        a_fr = {}
        uses = {}
        for ks in range(KSTEPS):
            rk, ck = ks_pos(ks)
            for t in range(TPW):
                uses.setdefault((rk * S + t // KW * DH, ck, t % KW * DW), []).append(
                    (ks, t)
                )
        for key in sorted(uses):
            wrow, ck, xx = key
            for ct in range(CT_W):
                b_fr = read_b(wrow, ck, xx, ct)
                for ks, t in uses[key]:
                    for mt in range(MT_W):
                        if (ks, mt) not in a_fr:
                            a_fr[(ks, mt)] = read_a(ks, mt)
                        i = acc_i(mt, t, ct)
                        accs[i] = mfma(a_fr[(ks, mt)], b_fr, accs[i])

    n_acc = MT_W * TPW * CT_W
    iter_args = [(f"acc{i}", b.zero_vec_f32(4)) for i in range(n_acc)]
    if spec.prefetch:
        # Register prefetch: the next tile's global loads are in flight
        # under this tile's MFMAs (two barriers per tile).
        dy0, xs0 = issue_loads(t_lo)
        n_dy = len(dy0)
        iter_args += [(f"y{i}", v) for i, v in enumerate(dy0)]
        iter_args += [(f"x{i}", v) for i, v in enumerate(xs0)]
    cur["b"] = b_base
    if NBUF == 2:
        # Prologue: stage tile t_lo into buffer 0, loads of t_lo + 1 in flight.
        commit(dy0, xs0, t=t_lo)
        dy1, xs1 = issue_loads(b.add(t_lo, c1))
        iter_args = iter_args[:n_acc]
        iter_args += [(f"y{i}", v) for i, v in enumerate(dy1)]
        iter_args += [(f"x{i}", v) for i, v in enumerate(xs1)]
        b.sync(fence="workgroup")
    loop = b.scf_for_iter(
        t_lo, t_hi, c1, iter_args, iv_name="tile", elide_trailing_barrier=False
    )
    with loop as (tv, carried):
        accs = list(carried[:n_acc])
        if NBUF == 2:
            dys = list(carried[n_acc : n_acc + n_dy])
            xs = list(carried[n_acc + n_dy :])
            par = b.land(b.sub(tv, t_lo), c1)
            nxt = b.sub(c1, par)
            # Tile tv + 1 into the buffer the previous tile's MFMAs read
            # (released by the barrier that ended that tile).
            yo, xo = b.mul(nxt, ci(DB)), b.mul(nxt, ci(XB))
            commit(dys, xs, yo=yo, xo=xo, t=b.add(tv, c1) if WT else None)
            dyn, xsn = issue_loads(b.add(tv, ci(2)))
            b.sched_barrier(0)
            cur["a"] = b.add(a_base, b.mul(par, ci(DB)))
            cur["b"] = b.add(b_base, b.mul(par, ci(XB)))
            emit_mfmas(accs)
            # LDS-only barrier: a workgroup fence would also wait for the
            # tile tv + 2 loads (vmcnt(0)) and serialise the prefetch.
            b.s_waitcnt(lgkmcnt=0)
            b.s_barrier_bare()
            b.scf_yield(*accs, *dyn, *xsn)
        else:
            if spec.prefetch:
                dys = list(carried[n_acc : n_acc + n_dy])
                xs = list(carried[n_acc + n_dy :])
            else:
                # No prefetch registers: the loads of this tile are waited
                # for here; other workgroups on the CU cover the latency.
                dys, xs = issue_loads(tv)
            b.sync(fence="workgroup")
            commit(dys, xs, t=tv)
            b.sync(fence="workgroup")
            if spec.prefetch:
                dyn, xsn = issue_loads(b.add(tv, c1))
                # Pin the loads ahead of the MFMAs: left alone the scheduler
                # sinks them past most of the MFMA stream and the prefetch
                # hides nothing.
                b.sched_barrier(0)
                emit_mfmas(accs)
                b.scf_yield(*accs, *dyn, *xsn)
            else:
                emit_mfmas(accs)
                b.scf_yield(*accs)
    accs_out = list(loop.results[:n_acc])

    # ---- epilogue: packed 16-bit atomics into KCYX dW -------------------------
    # Lane holds, per (mt, ct) and slot i, dW[k, c, tap] for the wave's taps
    # [t0, t0 + TPW): k = lane_g*4 + i (+ tile), c = lane % 16 (+ tile). The
    # KCYX flat index k*C*T + c*T + tap; the pair alignment is the parity of
    # c*T + t0, picked per lane between two build-time pairings.
    t0 = b.add(b.mul(y0, ci(KW)), tap0)

    def _pairs(par: int) -> List[int]:
        return [s for s in range(-1, TPW) if (par + s) % 2 == 0]

    p0, p1 = _pairs(0), _pairs(1)
    n_pairs = max(len(p0), len(p1))
    pad0 = [False] * len(p0) + [True] * (n_pairs - len(p0))
    pad1 = [False] * len(p1) + [True] * (n_pairs - len(p1))
    p0 = p0 + [p0[0]] * (n_pairs - len(p0))
    p1 = p1 + [p1[0]] * (n_pairs - len(p1))

    zero16 = b.vec_extract(b.zero_vec(io, 2), 0)
    has_work = b.cmp_lt(t_lo, t_hi)
    if "no_epilogue" in _MUTATIONS:  # profiling only: drop the dW writes
        has_work = b.land(has_work, b.cmp_lt(split, c0))
    if not spec.atomic:
        dw_rsrc = b.buffer_rsrc(dW, b.mul(b.mul(K_img, C), ci(EB * T)))
    if CT:
        ct_lim = b.mul(C, ci(T))  # KCYX elements of one k

    def tail_end_fix() -> None:
        """``w_tail``: with ``W`` (``Wo``) odd the last element of ``X``
        (``dY``) was staged as zero (tail_end_load). The workgroups whose
        tiles read it add its lost products to their ``dW`` slice (their
        k / c tile, their filter rows) after their epilogue: wave 0, the
        items by lane, the loads issued together; atomics (each lane's under
        its own condition), or a read-add-store of the workgroup's own
        stores (``atomic`` False: one writer per element)."""
        n1 = b.sub(N, c1)
        # Wave 0 does the items, by lane (nothing per thread kept live
        # across the main loop for it).
        ti = b.lane_id()
        wave0 = b.cmp_eq(wave_id, c0)
        last_g = b.cmp_eq(grp, b.sub(n_groups, c1)) if GR else None

        def _u(cond):
            return b.land(cond, last_g) if GR else cond

        def tile_of(ho, wo):
            return b.add(
                b.mul(b.add(b.mul(n1, NHT), b.div(ho, ci(TH))), NWT), b.div(wo, ci(TW))
            )

        def _in_wg(ho, wo):
            t = tile_of(ho, wo)
            return b.land(b.cmp_ge(t, t_lo), b.cmp_lt(t, t_hi))

        def _apply(items, val_of):
            """items: (ok, k_row, c, tap, load rsrc, load offset); adds
            val_of(loaded value) to dW[k_row, c, tap] where ok."""
            vals = [
                b.cast_to_f32(b.buffer_load(rs, b.select(ok, o, oob), c0, io))
                for ok, _k, _c, _t, rs, o in items
            ]
            for (ok, k_row, c, tap, _rs, _o), v in zip(items, vals):
                ok = b.land(ok, wave0)
                e = b.add(b.mul(b.add(b.mul(k_row, C), c), ci(T)), tap)
                val = val_of(v)
                if not spec.atomic:
                    o = b.select(ok, b.mul(e, ci(EB)), oob)
                    cur = b.cast_to_f32(b.buffer_load(dw_rsrc, o, c0, io))
                    out = _trunc(b.fadd(cur, val))
                    if dtype == "bf16":
                        b.buffer_store_bf16(dw_rsrc, o, c0, out)
                    else:
                        b.buffer_store_f16(dw_rsrc, o, c0, out)
                    continue
                if TS:
                    with b.scf_if(ok):
                        b.global_atomic_add(dW, e, val)
                    continue
                with b.scf_if(ok):
                    odd = b.cmp_ne(b.land(e, c1), c0)
                    v16 = _trunc(val)
                    pk = b.vec_pack(
                        [b.select(odd, zero16, v16), b.select(odd, v16, zero16)], io
                    )
                    base = b.sub(e, b.land(e, c1))
                    if dtype == "bf16":
                        b.global_atomic_add_pk_bf16(dW, base, pk)
                    else:
                        b.global_atomic_add_pk_f16(dW, base, pk)

        def taps(it, n_lead):
            """Item ``it`` -> (lead index, filter row rr, column s, ok)."""
            lead = b.mod(it, ci(n_lead))
            rs_ = b.div(it, ci(n_lead))
            r = b.div(rs_, ci(KW)) if KW > 1 else rs_
            s_ = b.mod(rs_, ci(KW)) if KW > 1 else c0
            rr = b.add(y0, r)
            return lead, rr, s_, b.cmp_lt(rs_, ci(YG * KW))

        # X's last element (W odd): dW[k, C-1, rr, s] += X * dY[N-1, k, ho, wo]
        # for the (ho, wo) of this workgroup's tiles. Its outputs: rows
        # (H - 1 + P - rr*DH) / S over this group's filter rows, columns
        # likewise; the tiles between those of the window's corners.
        hi = b.sub(b.add(H, ci(P - 1)), b.mul(y0, ci(DH)))
        ho_hi = b.smin(b.div(hi, ci(S)), b.sub(Ho, c1))
        ho_lo = b.div(b.smax(b.sub(hi, ci((YG - 1) * DH)), c0), ci(S))
        wi = b.add(W, ci(p.PAD_W - 1))
        wo_hi = b.smin(b.div(wi, ci(S)), b.sub(Wo, c1))
        wo_lo = b.div(b.smax(b.sub(wi, ci((KW - 1) * DW)), c0), ci(S))
        span = b.land(
            b.cmp_lt(tile_of(ho_lo, wo_lo), t_hi), b.cmp_ge(tile_of(ho_hi, wo_hi), t_lo)
        )
        x_end = b.land(b.cmp_ne(b.land(W, c1), c0), tail_has(b, c_base, TC, C))
        with b.scf_if(_u(b.land(b.land(x_end, span), has_work))):
            if not spec.atomic:
                b.sync(fence="workgroup")  # the epilogue's stores
            x = b.cast_to_f32(tail_end_load(b, dtype, x_rsrc, X_bytes))
            dy_n = b.mul(n1, b.mul(K_img, HoWo))
            if GR:
                dy_n = b.add(dy_n, dy_g)
            items = []
            for j in range(ceil_div(TM * YG * KW, _WAVE)):
                it = b.add(ti, ci(j * _WAVE)) if j else ti
                kk, rr, s_, ok = taps(it, TM)
                k = b.add(m_base, kk)
                ok = b.land(ok, b.cmp_lt(k, K))
                k_row = b.add(g_k0, k) if GR else k
                hn = b.sub(b.add(H, ci(P - 1)), b.mul(rr, ci(DH)))
                wn = b.sub(b.add(W, ci(p.PAD_W - 1)), b.mul(s_, ci(DW)))
                ho = b.div(hn, ci(S)) if S > 1 else hn
                wo = b.div(wn, ci(S)) if S > 1 else wn
                ok = b.land(ok, b.land(b.cmp_ge(hn, c0), b.cmp_lt(ho, Ho)))
                ok = b.land(ok, b.land(b.cmp_ge(wn, c0), b.cmp_lt(wo, Wo)))
                if S > 1:
                    rem = b.add(b.mod(hn, ci(S)), b.mod(wn, ci(S)))
                    ok = b.land(ok, b.cmp_eq(rem, c0))
                ok = b.land(ok, _in_wg(ho, wo))
                el = b.add(b.add(dy_n, b.mul(k, HoWo)), b.add(b.mul(ho, Wo), wo))
                tap = b.add(b.mul(rr, ci(KW)), s_)
                items.append((ok, k_row, b.sub(C, c1), tap, dy_rsrc, b.mul(el, ci(EB))))
            _apply(items, lambda v: b.fmul(x, v))
        # dY's last element (Wo odd): dW[K-1, c, rr, s] += dY * X[N-1, c, h, w]
        # (the X tail element's product is in the X fix already); only the
        # workgroup whose split holds dY's last tile.
        dy_end = b.land(b.cmp_ne(b.land(Wo, c1), c0), tail_has(b, m_base, TM, K))
        dy_end = b.land(dy_end, _in_wg(b.sub(Ho, c1), b.sub(Wo, c1)))
        with b.scf_if(_u(b.land(dy_end, has_work))):
            if not spec.atomic:
                b.sync(fence="workgroup")  # the epilogue's / X fix's stores
            dy = b.cast_to_f32(tail_end_load(b, dtype, dy_rsrc, dY_bytes))
            x_n = b.mul(n1, b.mul(C_img, HW))
            if GR:
                x_n = b.add(x_n, x_g)
            k_row = b.sub(K, c1)
            if GR:
                k_row = b.add(g_k0, k_row)
            x_odd = b.cmp_ne(b.land(W, c1), c0)
            items = []
            for j in range(ceil_div(TC * YG * KW, _WAVE)):
                it = b.add(ti, ci(j * _WAVE)) if j else ti
                cc, rr, s_, ok = taps(it, TC)
                c = b.add(c_base, cc)
                ok = b.land(ok, b.cmp_lt(c, C))
                h = b.add(b.mul(b.sub(Ho, c1), ci(S)), b.sub(b.mul(rr, ci(DH)), ci(P)))
                w = b.add(
                    b.mul(b.sub(Wo, c1), ci(S)), b.sub(b.mul(s_, ci(DW)), ci(p.PAD_W))
                )
                ok = b.land(ok, b.land(b.cmp_ge(h, c0), b.cmp_lt(h, H)))
                ok = b.land(ok, b.land(b.cmp_ge(w, c0), b.cmp_lt(w, W)))
                both = b.land(
                    b.land(x_odd, b.cmp_eq(c, b.sub(C, c1))),
                    b.land(b.cmp_eq(h, b.sub(H, c1)), b.cmp_eq(w, b.sub(W, c1))),
                )
                ok = b.land(ok, b.lnot(both))
                el = b.add(b.add(x_n, b.mul(c, HW)), b.add(b.mul(h, W), w))
                tap = b.add(b.mul(rr, ci(KW)), s_)
                items.append((ok, k_row, c, tap, x_rsrc, b.mul(el, ci(EB))))
            _apply(items, lambda v: b.fmul(dy, v))

    def _atomic(idx: Value, pk: Value) -> None:
        if not spec.atomic:
            b.buffer_store_vN(dw_rsrc, b.mul(idx, ci(EB)), c0, pk)
            return
        if dtype == "bf16":
            b.global_atomic_add_pk_bf16(dW, idx, pk)
        else:
            b.global_atomic_add_pk_f16(dW, idx, pk)

    def _direct_pairs(_v, odd: Value, flat0: Value) -> None:
        """The packed atomics of one lane's (k, c) tap run ("direct" epilogue):
        dword-aligned pairs, the pairing picked by the parity ``odd``."""
        for q in range(n_pairs):
            s0, s1 = p0[q], p1[q]
            lo = b.select(
                odd,
                zero16 if pad1[q] else _v(s1),
                zero16 if pad0[q] else _v(s0),
            )
            hi = b.select(
                odd,
                zero16 if pad1[q] else _v(s1 + 1),
                zero16 if pad0[q] else _v(s0 + 1),
            )
            idx = b.select(odd, b.add(flat0, ci(s1)), b.add(flat0, ci(s0)))
            _atomic(idx, b.vec_pack([lo, hi], io))

    with b.scf_if(has_work):
        m_wave = b.add(m_base, b.mul(wave_m, ci(MT_W * _ATOM)))
        if spec.epilogue == "lds":
            # Per (mt, ct) slab: rows wave_m*16 + r (k), columns wave_c*16 + l
            # (c), all WG_T taps; then one packed atomic per contiguous dword
            # of each (row, wave_c) run of 16 c x WG_T taps in KCYX.
            WG_T = spec.wg_taps
            WC16 = spec.waves_c * _ATOM
            RUN_D = _ATOM * WG_T // 2  # dwords per (row, wave_c) run
            n_dw = spec.waves_m * _ATOM * spec.waves_c * RUN_D
            row0 = b.add(b.mul(wave_m, ci(_ATOM)), b.mul(lane_g, ci(4)))
            col = b.add(b.mul(wave_c, ci(_ATOM)), lane_lo)
            for mt in range(MT_W):
                for ct in range(CT_W):
                    b.sync(fence="workgroup")
                    for i in range(4):
                        base_i = b.add(
                            b.mul(
                                b.add(b.mul(b.add(row0, ci(i)), ci(WC16)), col),
                                ci(WG_T),
                            ),
                            tap0,
                        )
                        for t in range(TPW):
                            if TS:
                                # f32 slab: element j at 16-bit index 2j.
                                v = b.vec_extract(accs_out[acc_i(mt, t, ct)], i)
                                b.smem_store_vN_f32(
                                    x_lds,
                                    [c0, b.mul(b.add(base_i, ci(t)), ci(2))],
                                    v,
                                    1,
                                )
                                continue
                            v = _trunc(b.vec_extract(accs_out[acc_i(mt, t, ct)], i))
                            b.smem_store_vN(x_lds, [c0, b.add(base_i, ci(t))], v, 1)
                    b.sync(fence="workgroup")
                    for j in range(ceil_div(n_dw, THREADS)):
                        d = b.add(tid, ci(j * THREADS)) if j else tid
                        seg = b.div(d, ci(RUN_D))
                        off = b.mod(d, ci(RUN_D))
                        row = b.div(seg, ci(spec.waves_c))
                        wcb = b.mod(seg, ci(spec.waves_c))
                        lds_i = b.add(
                            b.mul(
                                b.add(b.mul(row, ci(WC16)), b.mul(wcb, ci(_ATOM))),
                                ci(WG_T),
                            ),
                            b.mul(off, ci(2)),
                        )
                        k = b.add(
                            b.add(m_base, ci(mt * _ATOM)),
                            b.add(
                                b.mul(b.div(row, ci(_ATOM)), ci(MT_W * _ATOM)),
                                b.mod(row, ci(_ATOM)),
                            ),
                        )
                        cg = b.add(
                            b.add(c_base, ci(ct * _ATOM)), b.mul(wcb, ci(CT_W * _ATOM))
                        )
                        k_row = b.add(g_k0, k) if GR else k
                        idx = b.add(
                            b.add(b.mul(k_row, b.mul(C, ci(T))), b.mul(cg, ci(T))),
                            b.mul(off, ci(2)),
                        )
                        ok = b.cmp_lt(d, ci(n_dw)) if n_dw % THREADS else None
                        if CT:
                            # Skip k >= K and the channels at or past C (the
                            # run is c-major: element cg*T + 2*off; C even).
                            ct_ok = b.land(
                                b.cmp_lt(k, K),
                                b.cmp_lt(
                                    b.add(b.mul(cg, ci(T)), b.mul(off, ci(2))), ct_lim
                                ),
                            )
                            ok = ct_ok if ok is None else b.land(ok, ct_ok)

                        def _emit_run() -> None:
                            if TS:
                                pr = b.smem_load_vN_f32(
                                    x_lds, c0, b.mul(lds_i, ci(2)), n=2
                                )
                                b.global_atomic_add(dW, idx, b.vec_extract(pr, 0))
                                b.global_atomic_add(
                                    dW, b.add(idx, c1), b.vec_extract(pr, 1)
                                )
                                return
                            _atomic(
                                idx, b.smem_load_vN(x_lds, c0, lds_i, dtype=io, n=2)
                            )

                        if ok is not None:
                            with b.scf_if(ok):
                                _emit_run()
                        else:
                            _emit_run()
        else:
            for ct in range(CT_W):
                c = b.add(
                    b.add(c_base, b.mul(wave_c, ci(CT_W * _ATOM))),
                    b.add(ci(ct * _ATOM), lane_lo),
                )
                ctap = b.add(b.mul(c, ci(T)), t0)
                if D3:
                    ctap = b.add(b.mul(c, ci(p.KD * T)), b.add(b.mul(kz, ci(T)), t0))
                if not CM:
                    odd = b.cmp_ne(b.mod(ctap, ci(2)), c0)
                for mt in range(MT_W):
                    for i in range(4):
                        k = b.add(
                            b.add(m_wave, ci(mt * _ATOM + i)), b.mul(lane_g, ci(4))
                        )
                        k_row = b.add(g_k0, k) if GR else k
                        if D3:
                            # Slab z of the workspace, [K][C][ZYX].
                            slab_k = b.add(b.mul(z, K_img), k_row)
                            flat0 = b.add(b.mul(slab_k, b.mul(C, ci(p.KD * T))), ctap)
                        else:
                            flat0 = b.add(b.mul(k_row, b.mul(C, ci(T))), ctap)
                        if TS:
                            # One f32 atomic per tap (no pairing).
                            live = (
                                b.scf_if(b.land(b.cmp_lt(k, K), b.cmp_lt(c, C)))
                                if CM
                                else contextlib.nullcontext()
                            )
                            with live:
                                for t in range(TPW):
                                    at = b.add(flat0, ci(t)) if t else flat0
                                    v = b.vec_extract(accs_out[acc_i(mt, t, ct)], i)
                                    if D3:
                                        b.global_store(dW, at, v, align=4)
                                    else:
                                        b.global_atomic_add(dW, at, v)
                            continue
                        vals = [
                            _trunc(b.vec_extract(accs_out[acc_i(mt, t, ct)], i))
                            for t in range(TPW)
                        ]

                        def _v(t: int) -> Value:
                            return vals[t] if 0 <= t < TPW else zero16

                        live_kc = contextlib.nullcontext()
                        if CM:
                            # C * T may be odd: the pairing follows the parity
                            # of the whole flat index; lanes past K / C skip.
                            odd = b.cmp_ne(b.mod(flat0, ci(2)), c0)
                            live_kc = b.scf_if(b.land(b.cmp_lt(k, K), b.cmp_lt(c, C)))
                        with live_kc:
                            _direct_pairs(_v, odd, flat0)
    if WT and not D3:  # 3-D: put back as the runs are staged
        tail_end_fix()
    return b.kernel


__all__ = [
    "DEFAULT_NUM_XCDS",
    "DirectNchwWgradSpec",
    "conflict_free_pads",
    "kstep_group_pos",
    "kstep_origin",
    "x_read_conflict_ways",
    "xcd_remap",
    "xcd_remap_host",
    "build_direct_conv_nchw_wgrad",
    "is_valid_direct_nchw_wgrad_spec",
    "check_direct_nchw_wgrad_launch",
    "direct_nchw_wgrad_launch_values",
    "direct_nchw_wgrad_signature",
]
