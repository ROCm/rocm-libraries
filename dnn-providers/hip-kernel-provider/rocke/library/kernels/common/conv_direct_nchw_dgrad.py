# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Native-NCHW backward-data (dgrad) direct convolution (gfx950, stride 1/2).

A productionized AOT-buildable kernel family: a C++ mirror lives at
``library/cpp/instances/common/conv_direct_nchw_dgrad.cpp`` and is gated by
``tools/check_byte_identity.py`` like every other family, with a ``.py``/``.c``
parity pair under ``library/tests/parity/``. Runtime dispatch selection is
**deliberately not yet wired**: this family is not registered in
``library/dispatch/grouped_convolution.py`` or its instance JSONs, so
``algorithm="auto"`` never reaches it. Callers build and launch it explicitly
(directly via :func:`build_direct_conv_nchw_dgrad`, or through the AOT sweep
in ``kernels/conv/direct_variants.py`` / ``kernels/conv/direct_aot_jobs.py``
with variant ``"direct_nchw_dgrad"``), not via the request-level dispatcher.

It consumes the output gradient ``dY`` in NKHW and produces the input
gradient ``dX`` in NCHW directly -- no host transpose of the activations
(transpose ``dY`` NKHW -> NHWK, production NHWC implicit-GEMM dgrad,
transpose ``dX`` NHWC -> NCHW is the pipeline an NCHW caller has without this
family). ``groups == 1`` (the ``grouped`` binaries: ``groups > 1``, not
depthwise, every group's C tiles in the grid, ``C`` / ``K`` per group from
the ``p_groups`` kernarg, weights repacked per group), fp16 / bf16 storage,
stride 1 or 2 (a dilated filter: stride 1 only, see below).

Algorithm: stride-phase direct dgrad
------------------------------------
``dX[n, c, h, w] = sum_{k, r, s} dY[n, k, ho, wo] * W[k, c, r, s]`` with
``h = ho*S - PAD + r``. Split the ``dX`` grid into its ``S x S`` stride phases
``h = S*i + ph``, ``w = S*j + pw``. For one phase only the taps with
``(ph + PAD - r) % S == 0`` contribute, and they read
``ho = i + d_r`` with the build-time constant ``d_r = (ph + PAD - r) // S``
(same for ``w``). Every phase is therefore a small dense stride-1 correlation
of ``dY`` over the phase grid ``(i, j)`` -- no zero-insertion, no wasted MACs.
At stride 1 there is one phase and this *is* the forward conv of ``dY`` with
the transposed weights (pad ``KH - 1 - PAD``).

Dilation (``problem.dil_h`` / ``dil_w``, baked like the filter): tap ``r``
sits at ``r*dil``, so ``d_r = (ph + PAD - r*dil) // S`` (:func:`phase_taps`)
and everything downstream -- window span, halos, LDS offsets -- follows from
those offsets; a dilation-1 binary is emitted exactly as before. The offsets
straddle 0 whenever ``0 <= PAD <= (KH-1)*dil`` (every "same" padding). At
stride 2 an even dilation would leave whole phases without a tap (their
``dX`` rows are zero, which the zero accumulators would store correctly), but
no corpus row has a strided dilated filter, so the spec takes stride 1 only.
A halo wider than 8 columns (up to ``_MAX_HALO``; the large dilations) is
staged as ``ceil(halo / 8)`` whole aligned runs per side in the body's unit
pass (one pass, the body's register footprint), each all-in or all-out of the
row; the window then starts at ``j0 - 8 * ceil(halo_l / 8)`` and the taps read
``col_lead`` columns further in. With ``row_bands`` (``dil_h > 1``) the
window is the ``KH`` bands of ``tile_i`` rows the taps read -- band ``b`` =
``dY`` rows ``i0 + d_h[0] + b*dil_h ..`` -- instead of the whole span
``tile_i + d_h[1] - d_h[0]``: the tap at row offset ``d`` reads window row
``(d - d_h[0]) / dil_h * tile_i + i``.

One workgroup owns a ``tile_i x tile_j`` block of the phase grid, *all*
``S*S`` phases of it (a ``S*tile_i x S*tile_j`` block of ``dX``) and
``tile_c`` input channels. The ``dY`` window all phases read is staged once
per ``ck``-deep chunk of the reduction channels ``k``:

* **dY staging** (NKHW source): the window is ``tile_i + span_h`` rows of
  ``tile_j + span_w`` columns. ``tile_j`` is a multiple of 8 and the
  workgroup's first column ``j0`` is too, so the window body is whole aligned
  8-element runs along ``wo`` (one ``buffer_load_dwordx4`` each, always
  all-in or all-out of the image -- no partial vector, no scalar fallback),
  and the ``|d|``-wide halo columns on either side come from one narrow
  aligned load per row (a dword at stride 1/2 with a 3x3 filter). The LDS
  tile is ``[row][col][k]`` (``k`` contiguous, padded), which the MFMA reads
  with plain ``ds_read_b128`` at any tap offset -- no ``ds_read_tr`` alignment
  copies. Moving ``k`` innermost is a transpose; ``stage_group`` (``G``)
  picks how: each staging thread loads ``G`` channels' runs and writes
  ``G``-channel vectors per position (``G=8``: an 8x8 register transpose and
  ``ds_write_b128``; ``G=1``: the per-element ``ds_write_b16`` scatter the
  non-grouped NCHW forward's ``pos_c`` layout used).
* **W staging**: weights repacked once at plan time to ``[C][KH][KW][K]``
  (``k`` contiguous). Each MFMA fragment is one contiguous vector load into
  the forward kernel's fragment-slot LDS layout.
* **MFMA**: operands swapped (``dY`` fragment is the A operand), so the
  accumulator rows are phase-grid positions and each lane holds 4
  consecutive ``j`` of one ``c``.
* **Epilogue** (NCHW destination, no LDS): stride 1 stores the 4 values as
  one ``dwordx2``. Stride 2 holds the ``pw = 0`` and ``pw = 1`` accumulators
  of the same 4 ``j`` in the same lane, so it interleaves them in registers
  into 8 consecutive ``w`` and stores one ``dwordx4`` -- the stride-2 scatter
  along ``w`` (NCHW's vector axis) never reaches memory. Masked per-element
  stores only on tiles that cross the image edge.

Runtime preconditions (checked on the host, *not* by the binary:
:func:`is_valid_direct_nchw_dgrad_spec` on the spec's problem, and
:func:`~kernels.common.conv_direct_nchw_common.check_nchw_launch` on the problem
a binary is launched with): ``Wo % 8 == 0`` so every 8-wide ``dY`` run is
entirely inside or outside a row, and every operand ends below the
masked-access offset. The ``w_tail`` binaries serve the
other widths instead (and only those): the commit zeroes every staged element
at or past column ``Wo`` (the next row's first columns); with ``Wo`` odd the
run that ends ``dY`` reads its last element as zero, so the tiles that hold its
``dX`` add its products after the epilogue, and run first (the ``w_tail``
binaries walk the tiles in reverse;
:func:`kernels.common.conv_direct_nchw_common.tail_end_load`). Likewise
``K % ck == 0``: the ``c_tail`` binaries serve ``K % ck != 0`` instead (and only
those, ``K % 8 == 0``): ``ceil(K / ck)`` chunks, the dY staging groups and W
fragments at or past channel ``K`` take the out-of-bounds offset (read zero).
The ``c_mask`` binaries serve ``K % 8 != 0`` (and only those, the small-K
heads): the same chunking, masked per dY channel load, and the weights
repacked with ``K`` zero-padded to a multiple of 8 (:func:`repack_weights_cyxk`
with ``k_align`` = :attr:`DirectNchwDgradSpec.weight_k_align`). A small ``C``
(the output channels) needs nothing: the ``C`` tile is rounded up and masked.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from rocke.core.ir import F32 as _F32, I32, IRBuilder, KernelDef, Value
from rocke.helpers.spec import ceil_div

from kernels.common.conv_direct_grouped import (
    DirectConvProblem,
    _buf_store_vN,
    _io_type,
    _trunc_f32,
    emit_direct_params,
)
from kernels.common.conv_direct_nchw_common import (
    NCHW_DEFAULT_ATOM,
    ALIGN as _ALIGN,
    OOB_BASE as _OOB_BASE,
    NchwMfmaTiling,
    NchwStageEmitter,
    check_nchw_problem,
    WideHalo,
    is_valid_nchw_mfma_spec,
    max_operand_bytes,
    tail_end_load,
    tail_in,
    volume_image,
)

# Widest halo (columns per side) the multi-run halo staging takes.
_MAX_HALO = 64


def phase_taps(
    n_taps: int, pad: int, stride: int, dil: int = 1
) -> List[List[Tuple[int, int]]]:
    """Per stride phase ``p``, the ``(tap, d)`` pairs that reach it.

    Output coordinate ``S*i + p`` receives tap ``t`` (at filter offset
    ``t*dil``) from input coordinate ``i + d`` with ``d = (p + pad - t*dil) /
    S`` whenever that division is exact.
    """
    out = []
    for ph in range(stride):
        out.append(
            [
                (t, (ph + pad - t * dil) // stride)
                for t in range(n_taps)
                if (ph + pad - t * dil) % stride == 0
            ]
        )
    return out


def repack_weights_cyxk(W_kcyx, k_align: int = 1, groups: int = 1):
    """Plan-time repack of numpy KCYX weights into this kernel's ``[C][KH][KW][K]``
    (a C-contiguous copy), ``K`` zero-padded to a multiple of ``k_align`` (the
    spec's :attr:`DirectNchwDgradSpec.weight_k_align`). Grouped
    (``[groups * kpg, cpg, KH, KW]``): ``[groups * cpg][KH][KW][kpg]``, each
    group's ``kpg`` padded."""
    if groups > 1:
        kpg, cpg, kh, kw = W_kcyx.shape[0] // groups, *W_kcyx.shape[1:]
        W = W_kcyx.reshape(groups, kpg, cpg, kh, kw).transpose(0, 2, 3, 4, 1)
        W = W.reshape(groups * cpg, kh, kw, kpg)
    else:
        W = W_kcyx.transpose(1, 2, 3, 0)
    pad = -W.shape[3] % k_align
    if not pad:
        return W.copy()
    import numpy as np

    out = np.zeros(W.shape[:3] + (W.shape[3] + pad,), dtype=W.dtype)
    out[..., : W.shape[3]] = W
    return out


@dataclass(frozen=True)
class DirectNchwDgradSpec(WideHalo, NchwMfmaTiling):
    """One native-NCHW dgrad kernel configuration.

    ``problem`` is the *forward* problem (``H``/``W`` are ``dX``'s extents,
    ``Ho``/``Wo`` are ``dY``'s; ``cpg`` = C, ``kpg`` = K). Tile sizes are in
    phase-grid units: a workgroup writes ``stride*tile_i`` rows and
    ``stride*tile_j`` columns of ``dX``.
    """

    problem: DirectConvProblem
    name: str = "conv_direct_nchw_dgrad"
    a_is_dy = True  # A is dY (check_nchw_launch)

    tile_i: int = 8
    tile_j: int = 32
    tile_c: int = 64
    ck: int = 32

    waves_m: int = 2  # split tile_c
    waves_n: int = 2  # split tile_i

    atom: str = NCHW_DEFAULT_ATOM
    wave_size: int = 64
    lds_pad: int = 8
    # Channels per dY staging unit: G runs are loaded and written as G-wide
    # LDS vectors per position (8: register transpose + ds_write_b128;
    # 1: per-element ds_write_b16 scatter).
    stage_group: int = 8
    # Rows with Wo % 8 != 0 (and only those): every staged dY element at or
    # past column Wo is zeroed at commit time.
    w_tail: bool = False
    # Rows with K % ck != 0 (and only those): ceil(K / ck) chunks, the loads
    # of dY / W channels at or past K read zero (last chunk zero-filled).
    c_tail: bool = False
    # Rows with K % 8 != 0 (and only those; the small-K heads): as c_tail,
    # but every dY channel load is masked on its own and W is repacked with K
    # zero-padded to a multiple of 8 (weight_k_align).
    c_mask: bool = False
    # Rows with groups > 1 (and only those; not depthwise): the C tiles of
    # every group in the grid (group-major), C / K per group = p_total_c /
    # p_total_k over the p_groups kernarg, dY / W / dX offset by the group
    # (W repacked per group, repack_weights_cyxk with groups).
    grouped: bool = False
    # Dilated filters (dil_h > 1, stride 1): stage the KH bands of tile_i dY
    # rows the taps read instead of the whole dilated row span.
    row_bands: bool = False
    # Read the weights in the graph's KCYX layout (no per-call CYXK repack): a
    # chunk is ck rows (K) of tile_c * KH * KW contiguous elements; a staging
    # unit is FRAG rows x one 8-element run (FRAG 16-byte loads), transposed in
    # registers into the fragments of its 8 (c, tap) positions. Not with
    # c_mask / row_bands; C * KH * KW % 8 == 0 (aligned W rows).
    w_kcyx: bool = False
    # Few input channels at stride 2 (the stems; C baked, 1..4): the tap-GEMM
    # kernel of kernels.common.conv_direct_nchw_dgrad_tapgemm (Z = dY x W over
    # the (tap, channel) pairs, then the per-phase overlap-add from LDS).
    tap_gemm: int = 0
    # tap_gemm column-group form (K == ck * tg_kchunks, every chunk's A
    # fragments in registers): N tiles per group (0: the chunked form, all
    # N tiles at once).
    tg_ng: int = 0
    # tg_ng form: dY chunks staged one after the other into one LDS slot.
    # 0 is 1, as the C++ normalized() reads a zero-filled spec.
    tg_kchunks: int = 1
    # Store dX as fp32 (the accumulators, unrounded): the partial images of a
    # 3-D stem's depth taps, which one later launch sums and rounds once.
    # Not with tap_gemm / w_tail (their epilogues read or write dX in dtype).
    fp32_out: bool = False
    # The images are the planes of NCDHW volumes, dY read and dX written in
    # place (DirectNchwFwdSpec.volume): the plane count is the p_groups
    # kernarg. w_tail serves every Wo and c_mask every K (also with w_kcyx).
    volume: bool = False
    # volume: split the K chunks over this many workgroups per dX tile; each
    # writes an fp32 slab of a packed [split_c, *dX] workspace bound to D,
    # folded into dX by direct_split_reduce (an elementwise sum).
    split_c: int = 1

    def __post_init__(self) -> None:
        if self.tg_kchunks == 0:
            object.__setattr__(self, "tg_kchunks", 1)

    # ---- derived ----------------------------------------------------------

    @property
    def taps_h(self):
        p = self.problem
        return phase_taps(p.KH, p.PAD, self.S, p.dil_h)

    @property
    def taps_w(self):
        p = self.problem
        return phase_taps(p.KW, p.PAD_W, self.S, p.dil_w)

    def _span(self, taps) -> Tuple[int, int]:
        ds = [d for ph in taps for (_, d) in ph]
        if not ds:
            return 0, 0
        return min(ds), max(ds)

    @property
    def d_h(self) -> Tuple[int, int]:
        return self._span(self.taps_h)

    @property
    def d_w(self) -> Tuple[int, int]:
        return self._span(self.taps_w)

    @property
    def m_tiles_total(self) -> int:
        return self.tile_c // self.atom_tile

    @property
    def lds_h(self) -> int:
        if self.row_bands:
            return self.problem.KH * self.tile_i
        lo, hi = self.d_h
        return self.tile_i + hi - lo

    @property
    def lds_w(self) -> int:
        if self.wide_halo:
            nl, nr = self.halo_runs
            return self.tile_j + _ALIGN * (nl + nr)
        lo, hi = self.d_w
        return self.tile_j + hi - lo

    @property
    def halo_l(self) -> int:
        return max(0, -self.d_w[0])

    @property
    def halo_r(self) -> int:
        return max(0, self.d_w[1])

    @property
    def weight_k_align(self) -> int:
        """``K`` multiple the repacked weights are zero-padded to
        (:func:`repack_weights_cyxk`)."""
        return _ALIGN if self.c_mask else 1

    @property
    def lds_x_elems(self) -> int:
        return self.lds_h * self.lds_w * self.c_stride

    @property
    def lds_w_elems(self) -> int:
        p = self.problem
        return self.tile_c * p.KH * p.KW * self.ck

    @property
    def lds_bytes(self) -> int:
        if self.tap_gemm:
            from kernels.common.conv_direct_nchw_dgrad_tapgemm import (
                tapgemm_lds_bytes,
            )

            return tapgemm_lds_bytes(self)
        # + one dump slot per tile for a partial last staging pass.
        return 2 * (self.lds_x_elems + _ALIGN + self.lds_w_elems + self.frag)

    @property
    def n_phases(self) -> int:
        return self.S * self.S

    @property
    def acc_vgprs(self) -> int:
        return (
            self.n_phases
            * self.rows_per_wave
            * self.n_col_blocks
            * self.m_tiles_per_wave
            * self.acc_per_lane
        )

    def phase_grid(self) -> Tuple[int, int]:
        p = self.problem
        return ceil_div(p.H, self.S), ceil_div(p.W, self.S)

    def grid(self) -> Tuple[int, int, int]:
        hp, wp = self.phase_grid()
        p = self.problem
        c_tiles = (
            p.groups * ceil_div(p.cpg, self.tile_c)
            if self.grouped
            else 1 if self.tap_gemm else ceil_div(p.total_c, self.tile_c)
        )
        n = ceil_div(wp, self.tile_j) * ceil_div(hp, self.tile_i) * p.N * c_tiles
        return (n * self.split_c, 1, 1)

    @property
    def workspace_bytes(self) -> int:
        """The fp32 slabs of a ``split_c`` launch."""
        if self.split_c == 1:
            return 0
        p = self.problem
        return 4 * self.split_c * p.N * p.total_c * p.H * p.W

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        return kernel_name_join(
            self.name,
            f"f{p.KH}x{p.KW}s{p.stride}p{p.PAD}",
            f"d{p.dil_h}x{p.dil_w}" if p.is_dilated else "",
            f"t{self.tile_i}x{self.tile_j}x{self.tile_c}",
            f"ck{self.ck}",
            f"w{self.waves_m}x{self.waves_n}",
            f"a{self.atom}",
            f"g{self.stage_group}",
            f"lp{self.lds_pad}",
            "wt" if self.w_tail else "",
            "ct" if self.c_tail else "",
            "cm" if self.c_mask else "",
            "gr" if self.grouped else "",
            "rb" if self.row_bands else "",
            "wk" if self.w_kcyx else "",
            f"tg{self.tap_gemm}" if self.tap_gemm else "",
            f"ng{self.tg_ng}" if self.tg_ng else "",
            f"kc{self.tg_kchunks}" if self.tg_kchunks != 1 else "",
            "fo" if self.fp32_out else "",
            f"sc{self.split_c}" if self.split_c > 1 else "",
            "vol" if self.volume else "",
            "bf16" if p.dtype == "bf16" else "",
        )

    def validate(self) -> None:
        p = self.problem
        if (self.tg_ng or self.tg_kchunks != 1) and not self.tap_gemm:
            raise ValueError("tg_ng / tg_kchunks take tap_gemm")
        if self.volume and (self.tap_gemm or self.fp32_out or self.grouped):
            raise ValueError("volume: no tap_gemm / fp32_out / grouped")
        if self.split_c not in (1, 2, 4, 8, 16) or (
            self.split_c > 1 and not self.volume
        ):
            raise ValueError("split_c must be 1/2/4/8/16 and needs volume")
        if self.fp32_out and (self.tap_gemm or self.w_tail):
            raise ValueError("fp32_out: no tap_gemm / w_tail")
        if self.tap_gemm:
            from kernels.common.conv_direct_nchw_dgrad_tapgemm import tapgemm_reason

            check_nchw_problem(p, grouped=self.grouped)
            if self.w_kcyx:
                raise ValueError("w_kcyx: no tap_gemm")
            why = tapgemm_reason(self)
            if why:
                raise ValueError(why)
            if max_operand_bytes(p, 2) + 2 * self.ck * p.Ho * p.Wo > _OOB_BASE:
                raise ValueError("tensors must fit below the masked-access offset")
            return
        if self.row_bands and (self.S != 1 or p.KH < 2 or p.dil_h < 2):
            raise ValueError(
                "row_bands: a dilated filter (dil_h > 1, KH > 1), stride 1"
            )
        check_nchw_problem(p, grouped=self.grouped)
        self.check_tiling("tile_c", self.tile_c)
        if self.w_kcyx and (
            (self.c_mask and not self.volume)
            or self.row_bands
            or (p.cpg * p.KH * p.KW) % _ALIGN
        ):
            raise ValueError("w_kcyx: no c_mask / row_bands, C * KH * KW % 8 == 0")
        if self.c_mask:
            if self.c_tail:
                raise ValueError("c_mask and c_tail are exclusive")
            if not p.kpg % _ALIGN and not self.volume:
                raise ValueError(
                    f"c_mask binaries serve K % {_ALIGN} != 0 only (K {p.kpg})"
                )
        elif self.c_tail:
            if not p.kpg % self.ck:
                raise ValueError(
                    f"c_tail binaries serve K % ck != 0 only (K {p.kpg}, ck {self.ck})"
                )
            if p.kpg % _ALIGN:
                # Whole W fragments and staging groups per channel tail.
                raise ValueError(f"c_tail: K {p.kpg} must be a multiple of {_ALIGN}")
        elif p.kpg % self.ck:
            raise ValueError(f"K {p.kpg} not divisible by ck {self.ck}")
        if not self.c_mask and (p.kpg // self.ck) % self.split_c:
            raise ValueError(f"K / ck not divisible by split_c {self.split_c}")
        if self.workspace_bytes > _OOB_BASE:
            raise ValueError("split_c workspace must fit below the masked offset")
        if self.w_tail:
            if not p.Wo % _ALIGN and not self.volume:
                raise ValueError(
                    f"w_tail binaries serve Wo % {_ALIGN} != 0 only (Wo {p.Wo})"
                )
        elif p.Wo % _ALIGN:
            raise ValueError(
                f"Wo {p.Wo} must be a multiple of {_ALIGN} (whole dY runs)"
            )
        if not (self.d_w[0] <= 0 <= self.d_w[1]):
            raise ValueError(f"column tap offsets {self.d_w} must straddle 0")
        if max(self.halo_l, self.halo_r) > _MAX_HALO:
            raise ValueError(f"halo wider than {_MAX_HALO} columns")
        if self.threads_per_block > 1024:
            raise ValueError("too many threads")
        if self.acc_vgprs > 256:
            raise ValueError(f"accumulators need {self.acc_vgprs} registers per lane")
        eb = 2
        if max_operand_bytes(p, eb) + eb * self.ck * p.Ho * p.Wo > _OOB_BASE:
            raise ValueError("tensors must fit below the masked-access offset")
        if self.fp32_out and 4 * p.N * p.total_c * p.H * p.W > _OOB_BASE:
            raise ValueError("fp32 dX must fit below the masked-access offset")


def is_valid_direct_nchw_dgrad_spec(spec: DirectNchwDgradSpec, arch: str = "gfx950"):
    return is_valid_nchw_mfma_spec(spec, arch)


def build_direct_conv_nchw_dgrad(
    spec: DirectNchwDgradSpec, arch: str = "gfx950"
) -> KernelDef:
    """Build the IR of one native-NCHW dgrad kernel.

    Kernargs: the direct-conv forward ABI (:func:`emit_direct_params`) with
    ``A`` = dY (NKHW), ``B`` = W repacked to ``[C][KH][KW][K]``, ``D`` = dX
    (NCHW); launch values from ``ConvArgs.from_problem(forward_problem)``.
    """
    ok, why = is_valid_direct_nchw_dgrad_spec(spec, arch)
    if not ok:
        raise ValueError(f"invalid DirectNchwDgradSpec for {arch}: {why}")
    if spec.tap_gemm:
        from kernels.common.conv_direct_nchw_dgrad_tapgemm import (
            build_nchw_dgrad_tapgemm,
        )

        return build_nchw_dgrad_tapgemm(spec, arch)

    p = spec.problem
    dtype = p.dtype
    io = _io_type(dtype)
    EB = 2
    KW, S = p.KW, spec.S
    TI, TJ, TC, CK = spec.tile_i, spec.tile_j, spec.tile_c, spec.ck
    THREADS = spec.threads_per_block
    WAVE = spec.wave_size
    AT, AK, FRAG = spec.atom_tile, spec.atom_k, spec.frag
    ACC = spec.acc_per_lane
    QUADS = ACC // 4
    NCB = spec.n_col_blocks
    MT_W = spec.m_tiles_per_wave
    ROWS_W = spec.rows_per_wave
    KATOMS = spec.k_atoms
    CSTRIDE = spec.c_stride
    LDS_H, LDS_W = spec.lds_h, spec.lds_w
    DH_LO, _ = spec.d_h
    DW_LO, _ = spec.d_w
    G = spec.stage_group
    HALO_L, HALO_R = spec.halo_l, spec.halo_r
    HV_L = spec._halo_vec(HALO_L) if HALO_L else 0
    HV_R = spec._halo_vec(HALO_R) if HALO_R else 0
    TAPS_H, TAPS_W = spec.taps_h, spec.taps_w
    KH = p.KH
    N_TAPS = KH * KW
    WT = spec.w_tail
    # c_mask runs the c_tail chunking with per-channel dY masks.
    CM = spec.c_mask
    CT = spec.c_tail or CM
    GR = spec.grouped
    RB = spec.row_bands
    DH = p.dil_h
    WK = spec.w_kcyx
    VOL = spec.volume
    SC = spec.split_c

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    params = emit_direct_params(b, io_type=io)
    dY, Wt, dX = params["A"], params["B"], params["D"]
    p_Hi, p_Wi = params["p_Hi"], params["p_Wi"]
    p_Ho, p_Wo = params["p_Ho"], params["p_Wo"]
    C = params["p_total_c"]
    K = params["p_total_k"]
    # Image strides span every group; C / K below are per group (grouped).
    C_img, K_img = C, K
    if GR:
        C = b.div(C_img, params["p_groups"])
        K = b.div(K_img, params["p_groups"])

    c0 = b.const_i32(0)
    c1 = b.const_i32(1)
    c_eb = b.const_i32(EB)
    oob = b.const_i32(_OOB_BASE)
    dy_rsrc = b.buffer_rsrc(dY, params["A_bytes"])
    w_rsrc = b.buffer_rsrc(Wt, params["B_bytes"])
    dx_rsrc = b.buffer_rsrc(dX, params["D_bytes"])

    # NKHW / NCHW strides from runtime extents.
    dy_k_stride = b.mul(p_Ho, p_Wo)
    dy_n_stride = b.mul(K_img, dy_k_stride)
    dx_c_stride = b.mul(p_Hi, p_Wi)
    dx_n_stride = b.mul(C_img, dx_c_stride)
    if VOL:
        # Channel strides span the volume's planes; *_plane one plane.
        dy_plane, dx_plane = dy_k_stride, dx_c_stride
        n_planes = params["p_groups"]
        dy_k_stride = b.mul(dy_plane, n_planes)
        dx_c_stride = b.mul(dx_plane, n_planes)
    # Channel stride of the repacked weights: K, padded to weight_k_align.
    if CM:
        K_W = b.mul(
            b.div(b.add(K, b.const_i32(_ALIGN - 1)), b.const_i32(_ALIGN)),
            b.const_i32(_ALIGN),
        )
    else:
        K_W = K

    x_stage = spec.lds_x_elems + _ALIGN
    w_stage = spec.lds_w_elems + FRAG
    X_smem = b.smem_alloc(io, [1, x_stage], name_hint="lds_dy")
    W_smem = b.smem_alloc(io, [1, w_stage], name_hint="lds_w")
    x_dump = b.const_i32(spec.lds_x_elems)

    tid = b.thread_id_x()
    lane = b.mod(tid, b.const_i32(WAVE))
    wave_id = b.div(tid, b.const_i32(WAVE))
    wave_m = b.div(wave_id, b.const_i32(spec.waves_n))
    wave_n = b.mod(wave_id, b.const_i32(spec.waves_n))
    lane_lo = b.mod(lane, b.const_i32(AT))
    lane_hi = b.div(lane, b.const_i32(AT))

    # ---- grid decode: c tile fastest (the dY window is shared by c tiles) --
    hp = b.div(b.add(p_Hi, b.const_i32(S - 1)), b.const_i32(S))
    wp = b.div(b.add(p_Wi, b.const_i32(S - 1)), b.const_i32(S))
    n_jt = b.div(b.add(wp, b.const_i32(TJ - 1)), b.const_i32(TJ))
    n_it = b.div(b.add(hp, b.const_i32(TI - 1)), b.const_i32(TI))
    n_ct = b.div(b.add(C, b.const_i32(TC - 1)), b.const_i32(TC))
    if GR:
        # Group-major C tiles: tile c_tile of group c_tile / (C tiles of one).
        n_ctg = n_ct
        n_ct = b.mul(n_ctg, params["p_groups"])
    wgid = b.block_id_x()
    if SC > 1:
        # Split index outermost: wgid = s_idx * tiles + tile.
        n_wg = b.mul(b.mul(n_ct, b.mul(n_jt, n_it)), params["p_N"])
        s_idx = b.div(wgid, n_wg)
        wgid = b.mod(wgid, n_wg)
        if WT:
            wgid = b.sub(b.sub(n_wg, c1), wgid)
    elif WT:
        # Tiles in reverse: the tiles that hold the dX of dY's last element
        # (tail_end_fix) start first, off the tail of the grid.
        n_wg = b.mul(b.mul(n_ct, b.mul(n_jt, n_it)), params["p_N"])
        wgid = b.sub(b.sub(n_wg, c1), wgid)
    c_tile = b.mod(wgid, n_ct)
    cell = b.div(wgid, n_ct)
    if GR:
        grp = b.div(c_tile, n_ctg)
        c_tile = b.mod(c_tile, n_ctg)
        g_c0 = b.mul(grp, C)  # the group's first dX channel
    n_ij = b.mul(n_jt, n_it)
    n_img = b.div(cell, n_ij)
    st = b.mod(cell, n_ij)
    j_tile = b.mod(st, n_jt)
    i_tile = b.div(st, n_jt)
    i0 = b.mul(i_tile, b.const_i32(TI))
    j0 = b.mul(j_tile, b.const_i32(TJ))
    c_base = b.mul(c_tile, b.const_i32(TC))

    if VOL:
        dy_img = volume_image(b, n_img, n_planes, dy_n_stride, dy_plane)
    else:
        dy_img = b.mul(n_img, dy_n_stride)
    if GR:
        # The group's dY channel planes.
        dy_img = b.add(dy_img, b.mul(b.mul(grp, K), dy_k_stride))
    row0 = b.add(i0, b.const_i32(DH_LO))  # first staged dY row

    # ---- dY staging metadata ----------------------------------------------
    # A unit is (channel group kg, window row, 8-run v): G loads of 8 wo each,
    # written as up to 8 G-wide LDS vectors at [row][col][kg*G].
    n_kg = CK // G
    NV = TJ // _ALIGN

    stage = NchwStageEmitter(
        b,
        spec,
        tid=tid,
        c0=c0,
        c1=c1,
        c_eb=c_eb,
        oob=oob,
        x_rsrc=dy_rsrc,
        w_rsrc=w_rsrc,
        X_smem=X_smem,
        W_smem=W_smem,
        x_stride=dy_k_stride,
    )

    def _row_meta(u, n_inner):
        """Split ``u`` = (kg, row, inner) with inner fastest."""
        return stage.row_meta(
            u,
            n_inner,
            row0=row0,
            h_bound=p_Ho,
            img=dy_img,
            row_w=p_Wo,
            bands=(TI, DH) if RB else None,
        )

    # w_tail: per x unit (in x_units order), Wo minus its first load column;
    # element e is kept only when e < that.
    x_rem: List[Value] = []
    # c_tail: channel group of each x unit (in x_units order) and first
    # chunk-relative channel of each W slot; masked against the chunk's
    # channels left (K % 8 == 0: whole groups / fragments).
    x_kg: List[Value] = []
    w_kin: List[Value] = []

    # Body: columns [j0, j0+TJ) of the phase grid == dY columns (offset 0).
    # Wide halos: runs v in [0, NL + NV + NR) from dY column j0 - 8*NL, LDS
    # column 8*v (the halo runs are whole runs of the body pass).
    WIDE = spec.wide_halo
    NL, NR = spec.halo_runs
    NVW = NV + NL + NR if WIDE else NV
    body = []
    for u, in_tile in stage.unit_passes(n_kg * LDS_H * NVW):
        v, row, kg, ok_h, src = _row_meta(u, NVW)
        wo0 = b.add(j0, b.mul(v, b.const_i32(_ALIGN)))
        if WIDE:
            wo0 = b.sub(wo0, b.const_i32(_ALIGN * NL))
        if WT:
            x_rem.append(b.sub(p_Wo, wo0))
        if CT:
            x_kg.append(kg)
        valid = b.land(ok_h, b.cmp_lt(wo0, p_Wo))
        if WIDE:
            valid = b.land(valid, b.cmp_ge(wo0, c0))
        if in_tile is not None:
            valid = b.land(valid, in_tile)
        off = b.select(valid, b.mul(b.add(src, wo0), c_eb), oob)
        if WIDE:
            col0 = b.mul(v, b.const_i32(_ALIGN))
        else:
            col0 = b.add(b.mul(v, b.const_i32(_ALIGN)), b.const_i32(-DW_LO))
        dst0 = b.add(
            b.mul(b.add(b.mul(row, b.const_i32(LDS_W)), col0), b.const_i32(CSTRIDE)),
            b.mul(kg, b.const_i32(G)),
        )
        if in_tile is not None:
            dst0 = b.select(in_tile, dst0, x_dump)
            step = b.select(in_tile, b.const_i32(CSTRIDE), c0)
        else:
            step = None
        dsts = []
        for e in range(_ALIGN):
            if e == 0:
                dsts.append(dst0)
            elif step is None:
                dsts.append(b.add(dst0, b.const_i32(e * CSTRIDE)))
            else:
                dsts.append(b.add(dst0, b.mul(step, b.const_i32(e))))
        body.append((off, list(range(_ALIGN)), dsts, _ALIGN))

    # Halo columns: one aligned HV-wide load per (kg, row), only the |d|
    # columns adjacent to the body are written.
    halos = []
    for side, h, hv in (("l", HALO_L, HV_L), ("r", HALO_R, HV_R)):
        if not h or WIDE:
            continue
        for u, in_tile in stage.unit_passes(n_kg * LDS_H):
            _, row, kg, ok_h, src = _row_meta(u, 1)
            if side == "l":
                wo0 = b.sub(j0, b.const_i32(hv))
                valid = b.land(ok_h, b.cmp_ge(wo0, c0))
                elems = list(range(hv - h, hv))
                col0 = b.const_i32(-DW_LO - hv)
            else:
                wo0 = b.add(j0, b.const_i32(TJ))
                valid = b.land(ok_h, b.cmp_lt(wo0, p_Wo))
                elems = list(range(h))
                col0 = b.const_i32(-DW_LO + TJ)
            if WT:
                x_rem.append(b.sub(p_Wo, wo0))
            if CT:
                x_kg.append(kg)
            if in_tile is not None:
                valid = b.land(valid, in_tile)
            off = b.select(valid, b.mul(b.add(src, wo0), c_eb), oob)
            base = b.add(
                b.mul(
                    b.add(b.mul(row, b.const_i32(LDS_W)), col0), b.const_i32(CSTRIDE)
                ),
                b.mul(kg, b.const_i32(G)),
            )
            dsts = []
            for e in elems:
                d = b.add(base, b.const_i32(e * CSTRIDE))
                if in_tile is not None:
                    d = b.select(in_tile, d, x_dump)
                dsts.append(d)
            halos.append((off, elems, dsts, hv))

    stage.x_units = body + halos

    # ---- W staging metadata: fragment-slot layout, [C][KH][KW][K] source --
    if WT:
        stage.x_rem = x_rem
    if CT:
        stage.x_grp = x_kg
        stage.c_mask = CM
    if WK:
        # KCYX: the rows of the chunk's K channels, [K][C][taps].
        stage.stage_w_rows(
            c_base,
            C,
            row_off=b.mul(grp, K) if GR else None,
            red_in=w_kin if CT else None,
        )
    else:
        stage.stage_w(
            c_base,
            C,
            K_W,
            m_row_off=g_c0 if GR else None,
            red_in=w_kin if CT else None,
        )
    if CT:
        stage.w_red_in = w_kin
        stage.w_row_mask = CM
    assert not WT or len(x_rem) == len(stage.x_units)
    assert not CT or (
        len(x_kg) == len(stage.x_units) and len(w_kin) == len(stage.w_meta)
    )

    def dx_image() -> Value:
        """Element offset of the workgroup's dX image (in its split-C slab)."""
        if not VOL:
            return b.mul(n_img, dx_n_stride)
        img = volume_image(b, n_img, n_planes, dx_n_stride, dx_plane)
        if SC > 1:
            img = b.add(img, b.mul(s_idx, b.mul(params["p_N"], dx_n_stride)))
        return img

    def tail_end_fix() -> None:
        """``w_tail``, Wo odd: dY's last element read as zero (tail_end_load).
        The tiles that hold its dX -- the last image's, near the bottom
        right; first in the (reversed) tile order -- add its products after
        their epilogue, (c, tap) items by lane (every wave the same, the
        loads issued together); a uniform branch for every other tile."""

        # Its dX: rows (Ho - 1)*S - PAD + r*DH, columns likewise; the tiles
        # count rows / columns in units of S (h // S).
        def span(n_out, pad, k, d):
            lo = b.sub(b.mul(b.sub(n_out, c1), b.const_i32(S)), b.const_i32(pad))
            hi = b.add(lo, b.const_i32((k - 1) * d))
            return b.div(lo, b.const_i32(S)), b.div(hi, b.const_i32(S))

        hq_lo, hq_hi = span(p_Ho, p.PAD, KH, DH)
        wq_lo, wq_hi = span(p_Wo, p.PAD_W, KW, p.dil_w)
        hit = b.land(
            b.cmp_ne(b.land(p_Wo, c1), c0),
            b.cmp_eq(n_img, b.sub(params["p_N"], c1)),
        )
        hit = b.land(
            hit,
            b.land(
                b.land(
                    b.cmp_le(i0, hq_hi), b.cmp_gt(b.add(i0, b.const_i32(TI)), hq_lo)
                ),
                b.land(
                    b.cmp_le(j0, wq_hi), b.cmp_gt(b.add(j0, b.const_i32(TJ)), wq_lo)
                ),
            ),
        )
        if GR:
            hit = b.land(hit, b.cmp_eq(grp, b.sub(params["p_groups"], c1)))
        if SC > 1:
            hit = b.land(hit, b.cmp_eq(s_idx, b.const_i32(SC - 1)))
        with b.scf_if(hit):
            b.sync(fence="workgroup")  # the epilogue's stores
            dy = b.cast_to_f32(tail_end_load(b, dtype, dy_rsrc, params["A_bytes"]))
            dx_img = dx_image()
            # Every wave does all the items, by lane (nothing per thread kept
            # live across the main loop for it): the loads and the sums
            # before a barrier, the stores after, so the waves store the
            # same values. Batches of at most 8 items per lane; no two items
            # share an output.
            ti = b.lane_id()
            w_fix = w_rsrc
            if RB:
                # row_bands: W's resource rebuilt from an opaque size, so the
                # main loop's own W resource is not kept live past the loop
                # (that changed this family's main-loop schedule).
                nb = b.inline_asm("", "=s,0", [params["B_bytes"]], I32)
                w_fix = b.buffer_rsrc(Wt, nb)
            items = []  # (ok, w offset, dx offset)
            for j in range(ceil_div(TC * N_TAPS, WAVE)):
                it = b.add(ti, b.const_i32(j * WAVE)) if j else ti
                cc = b.mod(it, b.const_i32(TC))
                tap = b.div(it, b.const_i32(TC))
                r = b.div(tap, b.const_i32(KW)) if KW > 1 else tap
                s_ = b.mod(tap, b.const_i32(KW)) if KW > 1 else c0
                c = b.add(c_base, cc)
                ok = b.land(b.cmp_lt(tap, b.const_i32(N_TAPS)), b.cmp_lt(c, C))
                c_row = b.add(g_c0, c) if GR else c
                h = b.add(
                    b.mul(b.sub(p_Ho, c1), b.const_i32(S)),
                    b.sub(b.mul(r, b.const_i32(DH)), b.const_i32(p.PAD)),
                )
                w = b.add(
                    b.mul(b.sub(p_Wo, c1), b.const_i32(S)),
                    b.sub(b.mul(s_, b.const_i32(p.dil_w)), b.const_i32(p.PAD_W)),
                )
                ok = b.land(ok, b.land(b.cmp_ge(h, c0), b.cmp_lt(h, p_Hi)))
                ok = b.land(ok, b.land(b.cmp_ge(w, c0), b.cmp_lt(w, p_Wi)))
                hq = b.div(h, b.const_i32(S)) if S > 1 else h
                wq = b.div(w, b.const_i32(S)) if S > 1 else w
                ok = b.land(ok, tail_in(b, b.sub(hq, i0), TI))
                ok = b.land(ok, tail_in(b, b.sub(wq, j0), TJ))
                if WK:
                    # KCYX: row K-1 of the group, column (c, tap).
                    k_row = b.sub(b.mul(b.add(grp, c1), K), c1) if GR else b.sub(K, c1)
                    w_el = b.add(
                        b.mul(b.add(b.mul(k_row, C), c), b.const_i32(N_TAPS)), tap
                    )
                else:
                    w_el = b.add(
                        b.mul(b.add(b.mul(c_row, b.const_i32(N_TAPS)), tap), K_W),
                        b.sub(K, c1),
                    )
                x_el = b.add(
                    b.add(dx_img, b.mul(c_row, dx_c_stride)), b.add(b.mul(h, p_Wi), w)
                )
                items.append((ok, w_el, x_el))
            eb_x = b.const_i32(4) if SC > 1 else c_eb
            for q in range(0, len(items), 8):
                batch = items[q : q + 8]
                xs = [b.select(ok, b.mul(xe, eb_x), oob) for ok, _we, xe in batch]
                ws = [
                    b.buffer_load(w_fix, b.select(ok, b.mul(we, c_eb), oob), c0, io)
                    for ok, we, _xe in batch
                ]
                xv = [b.buffer_load(dx_rsrc, o, c0, _F32 if SC > 1 else io) for o in xs]
                outs = []
                for wv, cur in zip(ws, xv):
                    if SC > 1:
                        outs.append(b.fadd(cur, b.fmul(dy, b.cast_to_f32(wv))))
                        continue
                    out = b.fadd(b.cast_to_f32(cur), b.fmul(dy, b.cast_to_f32(wv)))
                    outs.append(
                        b.trunc_f32_to_bf16(out)
                        if dtype == "bf16"
                        else b.trunc_f32_to_f16(out)
                    )
                b.s_waitcnt(vmcnt=0)
                b.sync(fence="workgroup")  # every wave's loads before a store
                for o, out in zip(xs, outs):
                    if SC > 1:
                        b.buffer_store_f32(dx_rsrc, o, c0, out)
                    elif dtype == "bf16":
                        b.buffer_store_bf16(dx_rsrc, o, c0, out)
                    else:
                        b.buffer_store_f16(dx_rsrc, o, c0, out)

    # ---- LDS read bases ---------------------------------------------------
    stage.read_bases(wave_m, wave_n, lane, lane_lo, lane_hi, ROWS_W * LDS_W)

    def read_x(lrow: int, lcol: int, katom: int) -> Value:
        return stage.read_x(
            (lrow * LDS_W + lcol + spec.col_lead) * CSTRIDE + katom * AK
        )

    # Accumulator index: (ph, pw, row, cb, mt).
    acc_idx: Dict[Tuple[int, int, int, int, int], int] = {}
    for ph in range(S):
        for pw in range(S):
            for r in range(ROWS_W):
                for cb in range(NCB):
                    for mt in range(MT_W):
                        acc_idx[(ph, pw, r, cb, mt)] = len(acc_idx)
    n_acc = len(acc_idx)

    # Group the (pw, s, d_s) users by column offset d_s so each dY fragment
    # column is read once per k atom.
    by_dw: Dict[int, List[Tuple[int, int]]] = {}
    for pw in range(S):
        for s, dw in TAPS_W[pw]:
            by_dw.setdefault(dw, []).append((pw, s))

    def emit_mfmas(accs):
        for katom in range(KATOMS):
            wf: Dict[Tuple[int, int], Value] = {}
            for dw in sorted(by_dw):
                xf: Dict[Tuple[int, int], Value] = {}
                for pw, s in by_dw[dw]:
                    for ph in range(S):
                        for r, dh in TAPS_H[ph]:
                            tap = r * KW + s
                            for mt in range(MT_W):
                                if (tap, mt) not in wf:
                                    wf[(tap, mt)] = stage.read_w(tap, mt, katom)
                            for row in range(ROWS_W):
                                if RB:
                                    lrow = (dh - DH_LO) // DH * TI + row
                                else:
                                    lrow = row + dh - DH_LO
                                for cb in range(NCB):
                                    key = (lrow, cb)
                                    if key not in xf:
                                        xf[key] = read_x(
                                            lrow, cb * AT + dw - DW_LO, katom
                                        )
                                    for mt in range(MT_W):
                                        ix = acc_idx[(ph, pw, row, cb, mt)]
                                        accs[ix] = stage.mfma(
                                            xf[key], wf[(tap, mt)], accs[ix]
                                        )

    split = (s_idx, SC) if SC > 1 else None
    accs_out = stage.chunk_loop(
        n_acc, K, emit_mfmas, iv_name="k_iter", c_tail=CT, split=split
    )

    # ---- epilogue: NCHW, w-contiguous vector stores -----------------------
    c_wave = b.add(c_base, b.mul(wave_m, b.const_i32(MT_W * AT)))
    i_wave = b.add(i0, b.mul(wave_n, b.const_i32(ROWS_W)))
    dx_img = dx_image()
    lane_j = b.mul(lane_hi, b.const_i32(4))
    VW = 4 * S  # elements per lane per quad
    F32 = spec.fp32_out or SC > 1
    c_oeb = b.const_i32(4) if F32 else c_eb
    for mt in range(MT_W):
        c_out = b.add(b.add(c_wave, b.const_i32(mt * AT)), lane_lo)
        c_ok = b.cmp_lt(c_out, C)
        c_row = b.add(g_c0, c_out) if GR else c_out
        c_off = b.add(dx_img, b.mul(c_row, dx_c_stride))
        for ph in range(S):
            for row in range(ROWS_W):
                h = b.add(
                    b.mul(b.add(i_wave, b.const_i32(row)), b.const_i32(S)),
                    b.const_i32(ph),
                )
                hc_ok = b.land(c_ok, b.cmp_lt(h, p_Hi))
                row_off = b.add(c_off, b.mul(h, p_Wi))
                for cb in range(NCB):
                    vals_pw = [
                        accs_out[acc_idx[(ph, pw, row, cb, mt)]] for pw in range(S)
                    ]
                    if not F32:
                        vals_pw = [_trunc_f32(b, dtype, v) for v in vals_pw]
                    for q in range(QUADS):
                        j = b.add(
                            j0, b.add(b.const_i32(cb * AT + q * (AT // 4)), lane_j)
                        )
                        w0 = b.mul(j, b.const_i32(S)) if S > 1 else j
                        comps = [
                            b.vec_extract(vals_pw[e % S], 4 * q + e // S)
                            for e in range(VW)
                        ]
                        vec = None if F32 else b.vec_pack(comps, io)
                        d_el = b.add(row_off, w0)
                        full = b.land(
                            hc_ok, b.cmp_lt(b.add(w0, b.const_i32(VW - 1)), p_Wi)
                        )
                        br = b.scf_if_else(full)
                        with br as (then_ctx, else_ctx):
                            with then_ctx:
                                if F32:
                                    for e in range(0, VW, 4):
                                        de = b.add(d_el, b.const_i32(e)) if e else d_el
                                        b.buffer_store_vN_f32(
                                            dx_rsrc,
                                            b.mul(de, c_oeb),
                                            c0,
                                            b.vec_pack(comps[e : e + 4], _F32),
                                            4,
                                        )
                                else:
                                    _buf_store_vN(
                                        b,
                                        dtype,
                                        dx_rsrc,
                                        b.mul(d_el, c_eb),
                                        c0,
                                        vec,
                                        VW // 2,
                                    )
                            with else_ctx:
                                for e in range(VW):
                                    we = b.add(w0, b.const_i32(e)) if e else w0
                                    ok_e = b.land(hc_ok, b.cmp_lt(we, p_Wi))
                                    de = b.add(d_el, b.const_i32(e)) if e else d_el
                                    o = b.select(ok_e, b.mul(de, c_oeb), oob)
                                    if F32:
                                        b.buffer_store_f32(dx_rsrc, o, c0, comps[e])
                                    elif dtype == "bf16":
                                        b.buffer_store_bf16(dx_rsrc, o, c0, comps[e])
                                    else:
                                        b.buffer_store_f16(dx_rsrc, o, c0, comps[e])
    if WT:
        tail_end_fix()
    return b.kernel
