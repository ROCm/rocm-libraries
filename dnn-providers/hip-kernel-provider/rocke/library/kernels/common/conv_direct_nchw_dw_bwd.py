# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Native-NCHW depthwise dgrad and wgrad direct convolution (gfx950, VALU).

The backward pair of :mod:`kernels.common.conv_direct_nchw_dw_fwd`
(``groups == C``, one input and one output channel per group, fp16 / bf16,
stride 1 or 2, no dilation, any padding). Both reuse the forward's plane
tiling, LDS window staging (fp32, element-masked loads: any extent, padding and
alignment) and bank-conflict model; AOT-buildable (variants
``"direct_nchw_dw_dgrad"`` / ``"direct_nchw_dw_wgrad"``), not dispatch-wired.
The C++ mirror is ``library/cpp/instances/common/conv_direct_nchw_dw.cpp``
(parity pair ``library/tests/parity/conv_direct_nchw_dw_emit.{py,c}``).

**dgrad** (:class:`DirectNchwDwDgradSpec`, built by the forward builder): a
workgroup owns ``planes`` planes and one ``tile_h x tile_w`` tile of dX of
each and stages the dY window that tile reads. ``dX[iy, ix]`` gathers the taps
``(kh, kw)`` with ``(iy + PAD - kh) % S == 0`` (and the same along ``w``) from
``dY[(iy + PAD - kh) / S, ...]``. ``tile_h``, ``rows``, ``tile_w`` and ``vec``
are multiples of ``S``, so the phase of every output a thread holds, and
therefore which taps it gathers from which window row and column, is a
build-time constant: no zero-insertion, no atomics, no wasted FMA. At stride 1
this is the forward on dY with the filter rotated by 180 degrees and the
paddings ``KH-1-PAD`` / ``KW-1-PAD_W``. W is read as is (``[C][1][KH][KW]``).
Kernargs: the direct-conv forward block of the forward problem (``A`` = dY,
``B`` = W, ``D`` = dX), as the native-NCHW dense dgrad.

**wgrad** (:class:`DirectNchwDwWgradSpec`): ``dW[c, kh, kw] = sum_{n, oy, ox}
dY[n, c, oy, ox] * X[n, c, oy*S - PAD + kh, ox*S - PAD_W + kw]``. A workgroup
owns one channel and one partition of the channel's work units (a unit is a
``tile_h x tile_w`` dY tile of ``planes`` consecutive images); it loops over
its contiguous run of units, stages each unit's X window in LDS as the
forward does, holds its ``rows x vec`` dY values in registers and accumulates
every tap in fp32 (``KH * KW`` accumulators per thread). The partition then
reduces its threads (ds_swizzle butterfly in each 32-lane half, the halves in
LDS) and stores one fp32 partial slot ``ws[part][tap][c]`` with a plain store;
the existing depthwise fold (``direct_wgrad_fold``, :class:`~kernels.common.
conv_direct_dw_wgrad.DwWgradFoldSpec`) sums the partitions into the fp32 dW
(``[C][KH][KW]``, written whole, no zeroing). No atomics: the partition
boundaries, the per-thread order and the reduction tree are fixed, so dW is
bitwise deterministic. Kernargs: the direct-conv wgrad block (``A`` = dY,
``B`` = X, ``D`` = the slots), the workspace contract of the other
partial-slot wgrad kernels (``n_partitions`` / ``workspace_bytes``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, List, Tuple

from rocke.core.ir import F32, IRBuilder, KernelDef, Value
from rocke.helpers.spec import ceil_div

from kernels.common.conv_direct_grouped import (
    _io_type,
    _scalar_load,
    emit_direct_params,
)
from kernels.common.conv_direct_nchw_common import OOB_BASE
from kernels.common.conv_direct_nchw_dw_fwd import (
    _V,
    DirectNchwDwFwdSpec,
    _build_window_kernel,
    _stage_window,
    is_valid_direct_nchw_dw_fwd_spec,
)

# ---------------------------------------------------------------------------
# dgrad
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DirectNchwDwDgradSpec(DirectNchwDwFwdSpec):
    """One native-NCHW depthwise dgrad configuration: ``tile_h x tile_w``
    dX outputs of ``planes`` planes per workgroup, ``rows x vec`` per
    thread (all multiples of the stride)."""

    name: str = "conv_direct_nchw_dw_dgrad"

    dgrad: ClassVar[bool] = True

    @property
    def win_y0(self) -> int:
        """First dY window row relative to ``oy0 / S`` (``oy0`` the tile's
        first dX row, a multiple of S): the lowest ``(r + PAD - kh) / S``
        over ``r >= 0`` and the taps of ``r`` 's phase, ``ceil((PAD - KH +
        1) / S)``."""
        p = self.problem
        return -((p.KH - 1 - p.PAD) // self.S)

    @property
    def win_x0(self) -> int:
        p = self.problem
        return -((p.KW - 1 - p.PAD_W) // self.S)

    @property
    def win_h(self) -> int:
        return (self.tile_h - 1 + self.problem.PAD) // self.S - self.win_y0 + 1

    @property
    def win_w(self) -> int:
        return (self.tile_w - 1 + self.problem.PAD_W) // self.S - self.win_x0 + 1

    @property
    def seg(self) -> int:
        return (self.vec - 1 + self.problem.PAD_W) // self.S - self.win_x0 + 1

    @property
    def x_row_step(self) -> int:
        return self.rows // self.S

    @property
    def x_col_step(self) -> int:
        return self.vec // self.S

    @property
    def thread_rows(self) -> int:
        return (self.rows - 1 + self.problem.PAD) // self.S - self.win_y0 + 1

    @property
    def out_hw(self) -> Tuple[int, int]:
        return self.problem.H, self.problem.W

    # Host contract of the native-NCHW dgrad harness: W is not repacked
    # (repack_weights_cyxk of a depthwise W with k_align 1 is the identity).
    @property
    def weight_k_align(self) -> int:
        return 1

    def validate(self) -> None:
        super().validate()
        S = self.S
        # vec (4 or 8) is always a multiple of the stride (1 or 2).
        if self.rows % S:
            raise ValueError(f"rows must be a multiple of the stride {S}")
        if self.x_col_step % _V:
            raise ValueError(
                f"vec / stride must be a multiple of {_V} (whole 16-byte LDS reads)"
            )


def is_valid_direct_nchw_dw_dgrad_spec(
    spec: DirectNchwDwDgradSpec, arch: str = "gfx950"
):
    return is_valid_direct_nchw_dw_fwd_spec(spec, arch)


def build_direct_conv_nchw_dw_dgrad(
    spec: DirectNchwDwDgradSpec, arch: str = "gfx950"
) -> KernelDef:
    """Build the IR of one native-NCHW depthwise dgrad kernel."""
    if not isinstance(spec, DirectNchwDwDgradSpec):
        raise TypeError("expected a DirectNchwDwDgradSpec")
    return _build_window_kernel(spec, arch)


# ---------------------------------------------------------------------------
# wgrad
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DirectNchwDwWgradSpec(DirectNchwDwFwdSpec):
    """One native-NCHW depthwise wgrad configuration.

    A work unit is one ``tile_h x tile_w`` dY tile of ``planes`` consecutive
    images of one channel; ``rows x vec`` dY outputs per thread. The grid is
    ``(C, n_partitions)``; ``target_blocks`` sizes the partition count
    (``min(units, ceil(target_blocks / C))``, the same rule in the kernel).
    """

    name: str = "conv_direct_nchw_dw_wgrad"
    target_blocks: int = 1024

    @property
    def red_elems(self) -> int:
        """LDS fp32 elements of the cross-half-wave reduction."""
        return 2 * self.n_waves * self.taps

    @property
    def lds_bytes(self) -> int:
        return 4 * (self.lds_x_elems + self.red_elems)

    def n_units(self) -> int:
        p = self.problem
        return (
            ceil_div(p.N, self.planes)
            * ceil_div(p.Ho, self.tile_h)
            * ceil_div(p.Wo, self.tile_w)
        )

    def n_partitions(self) -> int:
        p = self.problem
        return min(self.n_units(), ceil_div(self.target_blocks, p.total_c))

    def workspace_bytes(self) -> int:
        return self.n_partitions() * self.taps * self.problem.total_c * 4

    def grid(self) -> Tuple[int, int, int]:
        return (self.problem.total_c, self.n_partitions(), 1)

    def launch_geometry(self):
        return self.grid(), (self.threads_per_block, 1, 1)

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        return kernel_name_join(super().kernel_name(), f"tb{self.target_blocks}")

    def validate(self) -> None:
        if self.dot2 or self.mfma:
            # The wgrad builder maps threads the scalar way; the C++ wgrad spec
            # has no dot2 / mfma fields and always builds the scalar kernel.
            raise ValueError("the depthwise wgrad has no dot2 / mfma path")
        super().validate()
        if self.target_blocks < 1:
            raise ValueError("target_blocks must be >= 1")
        if self.wave_size != 64:
            raise ValueError("the half-wave butterfly assumes wave64")


def is_valid_direct_nchw_dw_wgrad_spec(
    spec: DirectNchwDwWgradSpec, arch: str = "gfx950"
):
    return is_valid_direct_nchw_dw_fwd_spec(spec, arch)


def build_direct_conv_nchw_dw_wgrad(
    spec: DirectNchwDwWgradSpec, arch: str = "gfx950"
) -> KernelDef:
    """Build the IR of one native-NCHW depthwise wgrad pass (see the module
    docstring); its partial slots are folded by ``direct_wgrad_fold``."""
    ok, why = is_valid_direct_nchw_dw_wgrad_spec(spec, arch)
    if not ok:
        raise ValueError(f"invalid DirectNchwDwWgradSpec for {arch}: {why}")

    p = spec.problem
    dtype = p.dtype
    KH, KW, S = p.KH, p.KW, spec.S
    PAD, PAD_W = p.PAD, p.PAD_W
    TH, TW, RY, RX, P = spec.tile_h, spec.tile_w, spec.rows, spec.vec, spec.planes
    T, NW = spec.threads_per_block, spec.n_waves
    WH, RS = spec.win_h, spec.row_stride
    KK = spec.taps
    TPR, TPP = spec.threads_per_row, spec.threads_per_plane
    SEGV = spec.seg_reads

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = T
    if spec.waves_per_eu:
        b.kernel.attrs["waves_per_eu"] = (spec.waves_per_eu, 8)
    params = emit_direct_params(b, direction="wgrad", io_type=_io_type(dtype))
    p_N, C = params["p_N"], params["p_total_c"]
    p_H, p_W = params["p_Hi"], params["p_Wi"]
    p_Ho, p_Wo = params["p_Ho"], params["p_Wo"]
    ws = params["D"]

    def k(v: int) -> Value:
        return b.const_i32(v)

    c0 = k(0)
    eb = k(2)
    oob = k(OOB_BASE)
    dy_rsrc = b.buffer_rsrc(params["A"], params["A_bytes"])
    x_rsrc = b.buffer_rsrc(params["B"], params["B_bytes"])

    X_lds = b.smem_alloc(F32, [1, spec.lds_x_elems], name_hint="lds_x")
    R_lds = b.smem_alloc(F32, [1, spec.red_elems], name_hint="lds_red")
    x_dump = k(spec.lds_x_elems - _V)

    tid = b.thread_id_x()
    lane = b.mod(tid, k(64))
    wave = b.div(tid, k(64))
    pc = b.div(tid, k(TPP))
    rem = b.mod(tid, k(TPP))
    ty = b.div(rem, k(TPR))
    tx = b.mod(rem, k(TPR))

    # Workgroup -> (channel, partition); the partition's contiguous unit run.
    c = b.block_id_x()
    part = b.block_id_y()
    n_tw = b.div(b.add(p_Wo, k(TW - 1)), k(TW))
    n_th = b.div(b.add(p_Ho, k(TH - 1)), k(TH))
    n_ng = b.div(b.add(p_N, k(P - 1)), k(P))
    n_units = b.mul(b.mul(n_ng, n_th), n_tw)
    tb_per_c = b.div(b.add(k(spec.target_blocks), b.sub(C, k(1))), C)
    n_part = b.smin(n_units, tb_per_c)
    u0 = b.div(b.mul(part, n_units), n_part)
    u1 = b.div(b.mul(b.add(part, k(1)), n_units), n_part)

    x_base = b.add(
        b.mul(b.add(b.mul(pc, k(WH)), b.mul(ty, k(spec.x_row_step))), k(RS)),
        b.mul(tx, k(spec.x_col_step)),
    )
    plane_hw = b.mul(p_Ho, p_Wo)
    zero = b.const_f32(0.0)

    def read4(idx: Value) -> List[Value]:
        v = b.smem_load_vN(X_lds, c0, idx, dtype=F32, n=_V)
        return [b.vec_extract(v, t) for t in range(_V)]

    loop = b.scf_for_iter(
        u0,
        u1,
        k(1),
        [(f"dwa{t}", zero) for t in range(KK)],
        iv_name="dwu",
        elide_trailing_barrier=False,
    )
    with loop as (u, acc_in):
        acc = list(acc_in)
        tw_i = b.mod(u, n_tw)
        rest = b.div(u, n_tw)
        th_i = b.mod(rest, n_th)
        n0 = b.mul(b.div(rest, n_th), k(P))
        oy0 = b.mul(th_i, k(TH))
        ox0 = b.mul(tw_i, k(TW))
        iy0 = b.sub(b.mul(oy0, k(S)), k(PAD))
        ix0 = b.sub(b.mul(ox0, k(S)), k(PAD_W))

        def plane(pj: Value):
            n = b.add(n0, pj)
            return b.add(b.mul(n, C), c), lambda: b.cmp_lt(n, p_N)

        # The previous unit's window reads are done before it is replaced.
        b.sync()
        _stage_window(
            b,
            spec,
            X_lds,
            x_rsrc,
            lane,
            wave,
            iy0,
            ix0,
            p_H,
            p_W,
            plane,
            x_dump,
            (c0, eb, oob),
        )

        # The thread's dY outputs (zero outside the image / past N).
        n_t = b.add(n0, pc)
        nok = b.cmp_lt(n_t, p_N)
        dy_plane = b.mul(b.add(b.mul(n_t, C), c), plane_hw)
        oy_t = b.add(oy0, b.mul(ty, k(RY)))
        ox_t = b.add(ox0, b.mul(tx, k(RX)))
        oxs = []
        for jx in range(RX):
            ox = b.add(ox_t, k(jx))
            oxs.append((ox, b.cmp_lt(ox, p_Wo)))
        dy: List[List[Value]] = []
        for i in range(RY):
            oy = b.add(oy_t, k(i))
            rok = b.land(nok, b.cmp_lt(oy, p_Ho))
            dy_row = b.add(dy_plane, b.mul(oy, p_Wo))
            vals = []
            for ox, cok in oxs:
                off = b.select(b.land(rok, cok), b.mul(b.add(dy_row, ox), eb), oob)
                vals.append(b.cast_to_f32(_scalar_load(b, dtype, dy_rsrc, off, c0)))
            dy.append(vals)
        b.sync()

        for lrow in range(spec.thread_rows):
            rb = b.add(x_base, k(lrow * RS))
            seg: List[Value] = []
            for t in range(SEGV):
                seg += read4(b.add(rb, k(t * _V)))
            for i in range(RY):
                kh = lrow - i * S
                if not 0 <= kh < KH:
                    continue
                for kw in range(KW):
                    a = acc[kh * KW + kw]
                    for jx in range(RX):
                        a = b.fma(dy[i][jx], seg[jx * S + kw], a)
                    acc[kh * KW + kw] = a
        b.scf_yield(*acc)
    acc = list(loop.results)

    # ---- reduce the workgroup's threads, store the partition's slot ---------
    for m in (1, 2, 4, 8, 16):
        acc = [b.fadd(a, b.warp_shuffle_xor(a, m)) for a in acc]
    half = b.add(b.mul(wave, k(2)), b.div(lane, k(32)))
    with b.scf_if(b.cmp_eq(b.mod(lane, k(32)), c0)):
        r_base = b.mul(half, k(KK))
        for t in range(KK):
            b.smem_store_vN(R_lds, [c0, b.add(r_base, k(t))], acc[t], 1)
    b.sync()
    slot = b.mul(part, k(KK))
    for t0 in range(0, KK, T):
        tap = b.add(tid, k(t0))
        with b.scf_if(b.cmp_lt(tap, k(KK))):
            tot = None
            for h in range(2 * NW):
                v = b.smem_load_vN(R_lds, c0, b.add(tap, k(h * KK)), dtype=F32, n=1)
                v = b.vec_extract(v, 0)
                tot = v if tot is None else b.fadd(tot, v)
            b.global_store(ws, b.add(b.mul(b.add(slot, tap), C), c), tot, align=4)

    return b.kernel
