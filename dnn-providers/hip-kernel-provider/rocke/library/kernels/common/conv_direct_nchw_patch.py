# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Native-NCHW "patch" convolutions (gfx950): filters that tile the input in
whole stride steps.

Serves ``KH = mH * S_h`` and ``KW = mW * S_w`` with ``m`` in {1, 2}: the
patchify stems (4x4 stride 4, 16x16 stride 16, ``m = 1``: every input element
feeds exactly one output position) and the 1 x 16 stride-8 audio layers
(``m = 2``: two overlapping 1 x 8 halves). The direct native-NCHW families
(:mod:`kernels.common.conv_direct_nchw_fwd` / ``_dgrad`` / ``_wgrad``) take
stride 1 or 2 around a halo; here there is no halo at all. Each direction is
one implicit GEMM whose MFMA operands are read straight from global memory
(L1 / L2 serve the reuse between waves), ``mfma_f32_32x32x8`` (four 16-bit
elements per lane per operand), fp32 accumulation. AOT-buildable, not
dispatch-wired (like the other native-NCHW families); the C++ mirror is
``library/cpp/instances/common/conv_direct_nchw_patch.cpp`` (parity pair
``library/tests/parity/conv_direct_nchw_patch_emit.{py,c}``).

* **fwd**: ``Y[(n, ho, wo), k] = sum_{(c, r, kw)} X[n, c, ho*S - PH + r,
  wo*S - PW + kw] * W[k, (c, r, kw)]``. A = the X patches (rows = output
  positions), B = W as torch stores it (KCYX: the reduction ``(c, r, kw)`` is
  contiguous; no repack, :attr:`DirectNchwPatchFwdSpec.weight_layout`). A
  lane's four reduction elements are four consecutive ``kw`` of one input row:
  one 8-byte load, 8-byte aligned (``S``, ``PW``, ``KW``, ``W`` multiples of
  4) and so wholly inside or outside the row and the buffer (the range check
  of a buffer load is per dword: a group never straddles the end, so no valid
  element is dropped); padding loads take the out-of-range offset.
* **dgrad**: output-stationary over the stride phases. ``dX[n, c, ih*S_h + qh
  - PH, iw*S_w + qw - PW]`` (phase ``(qh, qw)``) is the sum of ``dY[n, k, ih -
  ah, iw - aw] * W[k, c, qh + ah*S_h, qw + aw*S_w]`` over ``k`` and the ``mH
  x mW`` shifts ``(ah, aw)``: one GEMM, rows = ``(c, qh, qw)``, columns = the
  phase-grid positions ``(n, ih, iw)``, reduction ``(ah, aw, k)``. Each dX
  element is the output of exactly one (row, column) pair, so it is written
  once by a plain store -- for ``m = 2`` too: no atomics, no zeroing, no
  second pass. W takes the dgrad repack ``[C][KH][KW][K]``
  (:func:`kernels.common.conv_direct_nchw_dgrad.repack_weights_cyxk`; ``k``
  contiguous: 8-byte loads); dY is gathered per element (``k`` is its slowest
  axis; the lanes of one load read consecutive positions). A lane's four
  accumulator rows are four consecutive ``qw``, i.e. four consecutive dX
  columns: one 8-byte store where all four are in the image.
* **wgrad**: ``dW[k, (c, r, kw)] = sum_{(n, ho, wo)} dY[n, k, ho, wo] *
  X[n, c, ho*S - PH + r, wo*S - PW + kw]``: rows = ``k``, columns = ``(c, r,
  kw)`` (``C`` baked), the reduction = the output positions, walked as (image,
  output row) rows in eight-column steps and split into partitions. Every
  workgroup stores its partition's fp32 tile with plain stores into the slot
  ``ws[part][(c, r, kw)][k]``, which ``direct_wgrad_fold`` sums into the fp32
  dW (deterministic, no atomics, no zeroing; the depthwise NCHW wgrad's
  scheme). Both operands are gathered per element (the reduction runs along
  ``wo``: unit stride in dY, stride ``S`` in X).

1-D rows (``H == 1``, ``KH == 1``, no row padding: the front end folds the
audio rows' stride ``(1, 8)`` into one stride 8, exact as ``Ho == 1``) have a
single output row, so the row stride is moot: the dgrad takes ``S_h = 1``
there (:func:`patch_row_step`); fwd and wgrad never read it (``ho == 0``).

N, C (fwd / dgrad), K and the extents are runtime kernargs (the direct-conv
block, :func:`kernels.common.conv_direct_grouped.emit_direct_params`); the
filter, stride and padding are baked, the wgrad also bakes ``C`` (its fold
bakes ``C * KH * KW``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from rocke.core.ir import F32, IRBuilder, KernelDef, Value
from rocke.helpers.spec import ceil_div

from kernels.common.conv_direct_grouped import (
    DirectConvProblem,
    _buf_load_vN,
    _buf_store_vN,
    _io_type,
    _trunc_f32,
    emit_direct_params,
)

_DTYPES = ("fp16", "bf16")
_OOB_BASE = 0x7F000000
_AT = 32  # MFMA 32x32x8: output tile
_AK = 8  # reduction depth of one MFMA
_FRAG = 4  # 16-bit elements per lane per operand
_WAVE = 64


def patch_row_step(p: DirectConvProblem) -> int:
    """Row stride the dgrad's phases take: 1 on a 1-D row (``H == KH == 1``,
    no row padding, a single output row), the problem's stride otherwise."""
    if p.KH == 1 and p.H == 1 and p.PAD == 0:
        return 1
    return p.stride


@dataclass(frozen=True)
class _PatchSpec:
    """GEMM tiling shared by the three directions.

    A wave computes ``tm x tn`` MFMA tiles (32 x 32 each); a workgroup has
    ``waves_m x waves_n`` waves; ``ku`` reduction steps of 8 run per loop
    iteration (their loads issued together).
    """

    problem: DirectConvProblem
    tm: int = 2
    tn: int = 2
    waves_m: int = 2
    waves_n: int = 2
    ku: int = 2
    wave_size: int = 64
    name: str = ""

    @property
    def threads_per_block(self) -> int:
        return self.waves_m * self.waves_n * self.wave_size

    @property
    def block_m(self) -> int:
        return self.waves_m * self.tm * _AT

    @property
    def block_n(self) -> int:
        return self.waves_n * self.tn * _AT

    @property
    def acc_vgprs(self) -> int:
        return self.tm * self.tn * _AT * _AT // _WAVE

    def launch_geometry(self):
        return self.grid(), (self.threads_per_block, 1, 1)

    def _name_parts(self) -> List[str]:
        p = self.problem
        return [
            f"f{p.KH}x{p.KW}s{p.stride}p{p.PAD}",
            f"pw{p.PAD_W}" if p.PAD_W != p.PAD else "",
            f"t{self.tm}x{self.tn}",
            f"w{self.waves_m}x{self.waves_n}",
            f"ku{self.ku}",
        ]

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        return kernel_name_join(
            self.name,
            *self._name_parts(),
            "bf16" if self.problem.dtype == "bf16" else "",
        )

    def _validate_common(self) -> None:
        p = self.problem
        if p.dtype not in _DTYPES:
            raise ValueError(f"unsupported dtype {p.dtype!r} (16-bit storage only)")
        if p.groups != 1:
            raise ValueError("groups==1 only")
        if p.is_dilated:
            raise ValueError("no dilation")
        if p.PAD < 0 or p.PAD_W < 0:
            raise ValueError("negative padding")
        if self.wave_size != _WAVE:
            raise ValueError("wave64 only")
        if self.tm not in (1, 2, 4) or self.tn not in (1, 2, 4):
            raise ValueError("tm / tn must be 1, 2 or 4")
        if self.waves_m < 1 or self.waves_n < 1 or self.threads_per_block > 1024:
            raise ValueError("waves_m x waves_n: 1 .. 16 waves")
        if self.ku not in (1, 2, 4):
            raise ValueError("ku must be 1, 2 or 4")
        if self.acc_vgprs > 128:
            raise ValueError(f"accumulators need {self.acc_vgprs} registers per lane")
        eb = 2
        big = max(
            eb * p.N * p.total_c * p.H * p.W,
            eb * p.total_c * p.total_k * p.KH * p.KW,
            eb * p.N * p.total_k * p.Ho * p.Wo,
        )
        if big >= _OOB_BASE:
            raise ValueError("tensors must fit below the masked-access offset")


@dataclass(frozen=True)
class DirectNchwPatchFwdSpec(_PatchSpec):
    """Forward: rows = output positions ``(n, ho, wo)``, columns = ``k``."""

    name: str = "conv_direct_nchw_patch_fwd"
    # The harness / plan bind W as torch stores it (KCYX), not the KRSC repack
    # of the direct NCHW forward.
    weight_layout = "kcyx"
    weight_c_align = 1
    split_c = 1
    workspace_bytes = 0

    def gemm_dims(self) -> Tuple[int, int]:
        p = self.problem
        return p.N * p.Ho * p.Wo, p.total_k

    def grid(self) -> Tuple[int, int, int]:
        m, n = self.gemm_dims()
        return (ceil_div(m, self.block_m) * ceil_div(n, self.block_n), 1, 1)

    def validate(self) -> None:
        self._validate_common()
        p = self.problem
        S = p.stride
        if S % _FRAG or p.KW % _FRAG or p.PAD_W % _FRAG or p.W % _FRAG:
            raise ValueError(
                "stride, KW, column padding and W must be multiples of 4 "
                "(whole aligned 4-element patch runs)"
            )
        if (p.cpg * p.KH * p.KW) % _AK:
            raise ValueError("C * KH * KW must be a multiple of 8")


@dataclass(frozen=True)
class DirectNchwPatchDgradSpec(_PatchSpec):
    """Dgrad: rows = ``(c, qh, qw)``, columns = phase-grid positions."""

    name: str = "conv_direct_nchw_patch_dgrad"
    # W in the direct NCHW dgrad's [C][KH][KW][K] repack, K not padded.
    weight_k_align = 1

    @property
    def row_step(self) -> int:
        return patch_row_step(self.problem)

    def phase_grid(self) -> Tuple[int, int]:
        p = self.problem
        sh = self.row_step
        return ceil_div(p.H + p.PAD, sh), ceil_div(p.W + p.PAD_W, p.stride)

    def gemm_dims(self) -> Tuple[int, int]:
        p = self.problem
        hq, wq = self.phase_grid()
        return p.total_c * self.row_step * p.stride, p.N * hq * wq

    def grid(self) -> Tuple[int, int, int]:
        m, n = self.gemm_dims()
        return (ceil_div(m, self.block_m) * ceil_div(n, self.block_n), 1, 1)

    def validate(self) -> None:
        self._validate_common()
        p = self.problem
        S, sh = p.stride, self.row_step
        if S % _FRAG or p.PAD_W % _FRAG or p.W % _FRAG:
            raise ValueError(
                "stride, column padding and W must be multiples of 4 "
                "(whole aligned 4-column dX runs)"
            )
        if p.KW % S or p.KW // S not in (1, 2):
            raise ValueError(f"KW {p.KW} must be 1 or 2 strides ({S})")
        if p.KH % sh or p.KH // sh not in (1, 2):
            raise ValueError(
                f"KH {p.KH} must be 1 or 2 row strides ({sh}; a 1-D row: H == 1)"
            )
        if p.kpg % _AK:
            raise ValueError(f"K {p.kpg} must be a multiple of 8")


@dataclass(frozen=True)
class DirectNchwPatchWgradSpec(_PatchSpec):
    """Wgrad: rows = ``k``, columns = ``(c, r, kw)`` (C baked), partial slots
    folded by ``direct_wgrad_fold``."""

    name: str = "conv_direct_nchw_patch_wgrad"
    ku: int = 1
    # Workgroups the partition count aims at (tiles x partitions).
    target_blocks: int = 1024

    def _name_parts(self) -> List[str]:
        return super()._name_parts() + [
            f"c{self.problem.cpg}",
            f"tb{self.target_blocks}",
        ]

    @property
    def taps(self) -> int:
        p = self.problem
        return p.cpg * p.KH * p.KW

    def tiles(self) -> int:
        p = self.problem
        return ceil_div(p.total_k, self.block_m) * ceil_div(self.taps, self.block_n)

    def n_partitions(self) -> int:
        p = self.problem
        return max(1, min(self.target_blocks // self.tiles(), p.N * p.Ho))

    def fold_channels(self) -> int:
        return self.problem.total_k

    def workspace_bytes(self) -> int:
        return 4 * self.n_partitions() * self.problem.total_k * self.taps

    def grid(self) -> Tuple[int, int, int]:
        return (self.tiles() * self.n_partitions(), 1, 1)

    def validate(self) -> None:
        self._validate_common()
        p = self.problem
        if p.kpg % _FRAG:
            raise ValueError(f"K {p.kpg} must be a multiple of 4")
        if self.target_blocks < 1:
            raise ValueError("target_blocks >= 1")
        if self.workspace_bytes() >= _OOB_BASE:
            raise ValueError("partial-slot workspace must fit below 2 GiB")


def _is_valid(spec: _PatchSpec, arch: str):
    from rocke.core.arch import ArchTarget

    try:
        target = ArchTarget.from_gfx(arch)
        spec.validate()
        ab = "bf16" if spec.problem.dtype == "bf16" else "f16"
        if not target.mma.has_shape(
            a_dtype=ab, b_dtype=ab, c_dtype="fp32", m=_AT, n=_AT, k=_AK
        ):
            return False, f"missing mfma 32x32x8 {ab} on {arch}"
        if spec.wave_size != target.wave_size:
            return False, "wave size mismatch"
        if spec.threads_per_block > target.max_threads_per_block:
            return False, "too many threads for arch"
    except (ValueError, KeyError) as e:
        return False, str(e)
    return True, "ok"


def is_valid_direct_nchw_patch_fwd_spec(spec, arch: str = "gfx950"):
    return _is_valid(spec, arch)


def is_valid_direct_nchw_patch_dgrad_spec(spec, arch: str = "gfx950"):
    return _is_valid(spec, arch)


def is_valid_direct_nchw_patch_wgrad_spec(spec, arch: str = "gfx950"):
    return _is_valid(spec, arch)


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


class _Ctx:
    """IR helpers of one patch kernel."""

    def __init__(self, b: IRBuilder, spec: _PatchSpec):
        self.b, self.spec = b, spec
        self.dtype = spec.problem.dtype
        self.io = _io_type(self.dtype)
        self.c0 = b.const_i32(0)
        self.oob = b.const_i32(_OOB_BASE)
        tid = b.thread_id_x()
        lane = b.mod(tid, self.ci(_WAVE))
        wave = b.div(tid, self.ci(_WAVE))
        self.wm = b.div(wave, self.ci(spec.waves_n))
        self.wn = b.mod(wave, self.ci(spec.waves_n))
        self.lo = b.mod(lane, self.ci(_AT))
        self.hi = b.div(lane, self.ci(_AT))

    def ci(self, v: int) -> Value:
        return self.b.const_i32(v)

    def cdiv(self, a: Value, d: int) -> Value:
        b = self.b
        return b.div(b.add(a, self.ci(d - 1)), self.ci(d))

    def in_range(self, x: Value, n: Value) -> Value:
        b = self.b
        return b.land(b.cmp_ge(x, self.c0), b.cmp_lt(x, n))

    def wave_origin(self, t_m: Value, t_n: Value) -> Tuple[Value, Value]:
        b, s = self.b, self.spec
        m_w = b.add(b.mul(t_m, self.ci(s.block_m)), b.mul(self.wm, self.ci(s.tm * _AT)))
        n_w = b.add(b.mul(t_n, self.ci(s.block_n)), b.mul(self.wn, self.ci(s.tn * _AT)))
        return m_w, n_w

    def load4(self, rsrc: Value, elem: Value, ok: Value) -> Value:
        """Four consecutive elements (one aligned 8-byte load), zero if not ok."""
        b = self.b
        voff = b.select(ok, b.mul(elem, self.ci(2)), self.oob)
        return _buf_load_vN(b, self.dtype, rsrc, voff, self.c0, 2)

    def gather4(self, rsrc: Value, elems, oks) -> Value:
        """Four elements, one 16-bit load each (zero where not ok)."""
        b = self.b
        comps = []
        for e, ok in zip(elems, oks):
            voff = b.select(ok, b.mul(e, self.ci(2)), self.oob)
            if self.dtype == "bf16":
                comps.append(b.buffer_load_bf16(rsrc, voff, self.c0))
            else:
                comps.append(b.buffer_load_f16(rsrc, voff, self.c0))
        return b.vec_pack(comps, self.io)

    def mfma(self, a: Value, bv: Value, acc: Value) -> Value:
        suffix = "bf16" if self.dtype == "bf16" else "f16"
        return getattr(self.b, f"mfma_f32_32x32x8_{suffix}")(a, bv, acc)

    def mfmas(self, accs: List[Value], frags) -> None:
        tn = self.spec.tn
        for a_fr, b_fr in frags:
            for i, a in enumerate(a_fr):
                for j, bv in enumerate(b_fr):
                    accs[i * tn + j] = self.mfma(a, bv, accs[i * tn + j])

    def store4(self, rsrc: Value, elem: Value, full: Value, comps, scalar) -> None:
        """Four consecutive 16-bit outputs: one 8-byte store when ``full``,
        else ``scalar()`` -> [(ok, elem)] per element."""
        b = self.b
        with b.scf_if_else(full) as (then_ctx, else_ctx):
            with then_ctx:
                _buf_store_vN(
                    b,
                    self.dtype,
                    rsrc,
                    b.mul(elem, self.ci(2)),
                    self.c0,
                    b.vec_pack(comps, self.io),
                    2,
                )
            with else_ctx:
                for (ok, el), v in zip(scalar(), comps):
                    o = b.select(ok, b.mul(el, self.ci(2)), self.oob)
                    if self.dtype == "bf16":
                        b.buffer_store_bf16(rsrc, o, self.c0, v)
                    else:
                        b.buffer_store_f16(rsrc, o, self.c0, v)


def build_direct_conv_nchw_patch_fwd(
    spec: DirectNchwPatchFwdSpec, arch: str = "gfx950"
) -> KernelDef:
    """Kernargs: the direct-conv forward block, ``A`` = X (NCHW), ``B`` = W
    (KCYX, as torch stores it), ``D`` = Y (NKHW)."""
    ok, why = is_valid_direct_nchw_patch_fwd_spec(spec, arch)
    if not ok:
        raise ValueError(f"invalid DirectNchwPatchFwdSpec for {arch}: {why}")
    p = spec.problem
    KH, KW, S, PH, PW = p.KH, p.KW, p.stride, p.PAD, p.PAD_W
    KHW = KH * KW
    TM, TN, KU = spec.tm, spec.tn, spec.ku
    STEP = _AK * KU

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = spec.threads_per_block
    x = _Ctx(b, spec)
    ci, c0, c1 = x.ci, x.c0, x.ci(1)
    params = emit_direct_params(b, io_type=x.io)
    H, W = params["p_Hi"], params["p_Wi"]
    Ho, Wo = params["p_Ho"], params["p_Wo"]
    C, K = params["p_total_c"], params["p_total_k"]
    x_rsrc = b.buffer_rsrc(params["A"], params["A_bytes"])
    w_rsrc = b.buffer_rsrc(params["B"], params["B_bytes"])
    y_rsrc = b.buffer_rsrc(params["D"], params["D_bytes"])
    HW = b.mul(H, W)
    HoWo = b.mul(Ho, Wo)
    M = b.mul(params["p_N"], HoWo)
    RED = b.mul(C, ci(KHW))

    # k tile fastest: neighbouring workgroups read the same X patches.
    tiles_n = x.cdiv(K, spec.block_n)
    bid = b.block_id_x()
    m_w, n_w = x.wave_origin(b.div(bid, tiles_n), b.mod(bid, tiles_n))

    def decode(m: Value):
        n_img = b.div(m, HoWo)
        rem = b.mod(m, HoWo)
        return n_img, b.div(rem, Wo), b.mod(rem, Wo)

    rows = []  # (valid, h0, w0, X element of tap (0, 0, 0))
    for i in range(TM):
        m = b.add(m_w, b.add(ci(i * _AT), x.lo))
        n_img, ho, wo = decode(m)
        h0 = b.sub(b.mul(ho, ci(S)), ci(PH))
        w0 = b.sub(b.mul(wo, ci(S)), ci(PW))
        xb = b.add(b.mul(n_img, b.mul(C, HW)), b.add(b.mul(h0, W), w0))
        rows.append((b.cmp_lt(m, M), h0, w0, xb))
    cols = []  # (valid, k, W element of (k, 0))
    for j in range(TN):
        k = b.add(n_w, b.add(ci(j * _AT), x.lo))
        cols.append((b.cmp_lt(k, K), k, b.mul(k, RED)))

    zero = b.zero_vec_f32(_AT * _AT // _WAVE)
    n_iter = x.cdiv(RED, STEP)
    loop = b.scf_for_iter(
        c0,
        n_iter,
        c1,
        [(f"acc{i}", zero) for i in range(TM * TN)],
        iv_name="red_it",
        elide_trailing_barrier=False,
    )
    with loop as (it, carried):
        accs = list(carried)
        g0 = b.add(b.mul(it, ci(STEP)), b.mul(x.hi, ci(_FRAG)))
        frags = []
        for u in range(KU):
            # This lane's four reduction elements: (c, r, kw .. kw + 3).
            g = b.add(g0, ci(u * _AK)) if u else g0
            gv = b.cmp_lt(g, RED)
            c = b.div(g, ci(KHW))
            rr = b.mod(g, ci(KHW))
            r = b.div(rr, ci(KW)) if KH > 1 else c0
            kw = b.mod(rr, ci(KW)) if KH > 1 else rr
            roff = b.add(b.mul(c, HW), b.add(b.mul(r, W), kw))
            a_fr = []
            for mv, h0, w0, xb in rows:
                ok = b.land(
                    b.land(mv, gv),
                    b.land(x.in_range(b.add(h0, r), H), x.in_range(b.add(w0, kw), W)),
                )
                a_fr.append(x.load4(x_rsrc, b.add(xb, roff), ok))
            b_fr = [
                x.load4(w_rsrc, b.add(wb, g), b.land(kv, gv)) for kv, _k, wb in cols
            ]
            frags.append((a_fr, b_fr))
        x.mfmas(accs, frags)
        b.scf_yield(*accs)
    accs = list(loop.results)

    # ---- epilogue: NKHW; a lane holds 4 consecutive positions of one k ----
    wo4 = b.cmp_eq(b.mod(Wo, ci(_FRAG)), c0)
    for i in range(TM):
        for j in range(TN):
            kv, k, _wb = cols[j]
            vals = _trunc_f32(b, x.dtype, accs[i * TN + j])
            for q in range(4):
                mq = b.add(m_w, b.add(ci(i * _AT + q * 8), b.mul(x.hi, ci(_FRAG))))
                n_img, ho, wo = decode(mq)

                def y_el(n_img, ho, wo, k=k):
                    return b.add(
                        b.mul(b.add(b.mul(n_img, K), k), HoWo), b.add(b.mul(ho, Wo), wo)
                    )

                full = b.land(
                    b.land(kv, wo4),
                    b.land(
                        b.cmp_lt(b.add(mq, ci(3)), M),
                        b.cmp_lt(b.add(wo, ci(3)), Wo),
                    ),
                )

                def scalar(mq=mq, kv=kv, y_el=y_el):
                    out = []
                    for e in range(4):
                        me = b.add(mq, ci(e)) if e else mq
                        out.append((b.land(kv, b.cmp_lt(me, M)), y_el(*decode(me))))
                    return out

                comps = [b.vec_extract(vals, 4 * q + e) for e in range(4)]
                x.store4(y_rsrc, y_el(n_img, ho, wo), full, comps, scalar)
    return b.kernel


def build_direct_conv_nchw_patch_dgrad(
    spec: DirectNchwPatchDgradSpec, arch: str = "gfx950"
) -> KernelDef:
    """Kernargs: the direct-conv forward block of the forward problem, ``A`` =
    dY (NKHW), ``B`` = W repacked to ``[C][KH][KW][K]``, ``D`` = dX (NCHW)."""
    ok, why = is_valid_direct_nchw_patch_dgrad_spec(spec, arch)
    if not ok:
        raise ValueError(f"invalid DirectNchwPatchDgradSpec for {arch}: {why}")
    p = spec.problem
    KH, KW, S, PH, PW = p.KH, p.KW, p.stride, p.PAD, p.PAD_W
    SH = spec.row_step
    MH, MW = KH // SH, KW // S
    NQ = SH * S  # phases per channel
    TM, TN, KU = spec.tm, spec.tn, spec.ku
    STEP = _AK * KU

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = spec.threads_per_block
    x = _Ctx(b, spec)
    ci, c0, c1 = x.ci, x.c0, x.ci(1)
    params = emit_direct_params(b, io_type=x.io)
    H, W = params["p_Hi"], params["p_Wi"]
    Ho, Wo = params["p_Ho"], params["p_Wo"]
    C, K = params["p_total_c"], params["p_total_k"]
    dy_rsrc = b.buffer_rsrc(params["A"], params["A_bytes"])
    w_rsrc = b.buffer_rsrc(params["B"], params["B_bytes"])
    dx_rsrc = b.buffer_rsrc(params["D"], params["D_bytes"])
    HoWo = b.mul(Ho, Wo)
    Hq = x.cdiv(b.add(H, ci(PH)), SH) if SH > 1 else b.add(H, ci(PH))
    Wq = x.cdiv(b.add(W, ci(PW)), S)
    HqWq = b.mul(Hq, Wq)
    NC = b.mul(C, ci(NQ))
    MP = b.mul(params["p_N"], HqWq)

    # Row (channel-phase) tile fastest: neighbouring workgroups read the same
    # dY positions.
    tiles_m = x.cdiv(NC, spec.block_m)
    bid = b.block_id_x()
    m_w, n_w = x.wave_origin(b.mod(bid, tiles_m), b.div(bid, tiles_m))

    def decode_row(j: Value):
        c = b.div(j, ci(NQ))
        q = b.mod(j, ci(NQ))
        return c, b.div(q, ci(S)), b.mod(q, ci(S))

    shifts = [(ah, aw) for ah in range(MH) for aw in range(MW)]
    rows = []  # (valid, [W' element of (row, shift, k=0)])
    for i in range(TM):
        j = b.add(m_w, b.add(ci(i * _AT), x.lo))
        c, qh, qw = decode_row(j)
        wr = []
        for ah, aw in shifts:
            r = b.add(qh, ci(ah * SH)) if ah else qh
            s = b.add(qw, ci(aw * S)) if aw else qw
            wr.append(b.mul(b.add(b.mul(b.add(b.mul(c, ci(KH)), r), ci(KW)), s), K))
        rows.append((b.cmp_lt(j, NC), wr))
    cols = []  # (valid, n, ih, iw, [(ok, dY element of k=0)] per shift)
    for jj in range(TN):
        pp = b.add(n_w, b.add(ci(jj * _AT), x.lo))
        pv = b.cmp_lt(pp, MP)
        n_img = b.div(pp, HqWq)
        rem = b.mod(pp, HqWq)
        ih, iw = b.div(rem, Wq), b.mod(rem, Wq)
        per = []
        for ah, aw in shifts:
            ho = b.sub(ih, ci(ah)) if ah else ih
            wo = b.sub(iw, ci(aw)) if aw else iw
            okp = b.land(pv, b.land(x.in_range(ho, Ho), x.in_range(wo, Wo)))
            el = b.add(b.mul(n_img, b.mul(K, HoWo)), b.add(b.mul(ho, Wo), wo))
            per.append((okp, el))
        cols.append((pv, n_img, ih, iw, per))

    accs = [b.zero_vec_f32(_AT * _AT // _WAVE) for _ in range(TM * TN)]
    n_iter = x.cdiv(K, STEP)
    for si in range(len(shifts)):
        loop = b.scf_for_iter(
            c0,
            n_iter,
            c1,
            [(f"acc{si}_{i}", a) for i, a in enumerate(accs)],
            iv_name=f"k_it{si}",
            elide_trailing_barrier=False,
        )
        with loop as (it, carried):
            accs = list(carried)
            k0 = b.add(b.mul(it, ci(STEP)), b.mul(x.hi, ci(_FRAG)))
            frags = []
            for u in range(KU):
                k = b.add(k0, ci(u * _AK)) if u else k0
                kv = b.cmp_lt(k, K)  # K % 8 == 0: all four or none
                a_fr = [
                    x.load4(w_rsrc, b.add(wr[si], k), b.land(jv, kv)) for jv, wr in rows
                ]
                b_fr = []
                for _pv, _n, _ih, _iw, per in cols:
                    okp, el = per[si]
                    ok = b.land(okp, kv)
                    b_fr.append(
                        x.gather4(
                            dy_rsrc,
                            [
                                b.add(el, b.mul(b.add(k, ci(e)), HoWo))
                                for e in range(_FRAG)
                            ],
                            [ok] * _FRAG,
                        )
                    )
                frags.append((a_fr, b_fr))
            x.mfmas(accs, frags)
            b.scf_yield(*accs)
        accs = list(loop.results)

    # ---- epilogue: NCHW; a lane holds 4 consecutive qw (dX columns) ----------
    w4 = b.cmp_eq(b.mod(W, ci(_FRAG)), c0)

    def dx_at(n_img, c, h, w):
        return b.add(
            b.mul(b.add(b.mul(n_img, C), c), b.mul(H, W)), b.add(b.mul(h, W), w)
        )

    for i in range(TM):
        for jj in range(TN):
            pv, n_img, ih, iw, _per = cols[jj]
            vals = _trunc_f32(b, x.dtype, accs[i * TN + jj])
            for q in range(4):
                jq = b.add(m_w, b.add(ci(i * _AT + q * 8), b.mul(x.hi, ci(_FRAG))))

                def hw(j, ih=ih, iw=iw):
                    c, qh, qw = decode_row(j)
                    h = b.sub(b.add(b.mul(ih, ci(SH)), qh), ci(PH))
                    w = b.sub(b.add(b.mul(iw, ci(S)), qw), ci(PW))
                    return c, h, w

                c, h, w = hw(jq)
                full = b.land(
                    b.land(b.land(pv, w4), b.cmp_lt(jq, NC)),
                    b.land(
                        x.in_range(h, H),
                        b.land(b.cmp_ge(w, c0), b.cmp_lt(b.add(w, ci(_FRAG - 1)), W)),
                    ),
                )

                def scalar(jq=jq, pv=pv, n_img=n_img, hw=hw):
                    out = []
                    for e in range(4):
                        je = b.add(jq, ci(e)) if e else jq
                        ce, he, we = hw(je)
                        ok = b.land(
                            b.land(pv, b.cmp_lt(je, NC)),
                            b.land(x.in_range(he, H), x.in_range(we, W)),
                        )
                        out.append((ok, dx_at(n_img, ce, he, we)))
                    return out

                comps = [b.vec_extract(vals, 4 * q + e) for e in range(4)]
                x.store4(dx_rsrc, dx_at(n_img, c, h, w), full, comps, scalar)
    return b.kernel


def build_direct_conv_nchw_patch_wgrad(
    spec: DirectNchwPatchWgradSpec, arch: str = "gfx950"
) -> KernelDef:
    """Kernargs: the direct-conv wgrad block, ``A`` = dY (NKHW), ``B`` = X
    (NCHW), ``D`` = the fp32 partial slots ``ws[part][(c, r, kw)][k]``
    (``spec.n_partitions()`` of them, ``spec.workspace_bytes()``)."""
    ok, why = is_valid_direct_nchw_patch_wgrad_spec(spec, arch)
    if not ok:
        raise ValueError(f"invalid DirectNchwPatchWgradSpec for {arch}: {why}")
    p = spec.problem
    KH, KW, S, PH, PW = p.KH, p.KW, p.stride, p.PAD, p.PAD_W
    KHW = KH * KW
    CB = p.cpg  # baked
    T = spec.taps
    TM, TN, KU = spec.tm, spec.tn, spec.ku
    STEP = _AK * KU

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = spec.threads_per_block
    x = _Ctx(b, spec)
    ci, c0, c1 = x.ci, x.c0, x.ci(1)
    params = emit_direct_params(b, direction="wgrad", io_type=x.io)
    H, W = params["p_Hi"], params["p_Wi"]
    Ho, Wo = params["p_Ho"], params["p_Wo"]
    K = params["p_total_k"]
    dy_rsrc = b.buffer_rsrc(params["A"], params["A_bytes"])
    x_rsrc = b.buffer_rsrc(params["B"], params["B_bytes"])
    ws_rsrc = b.buffer_rsrc(params["D"], params["D_bytes"])

    # Partitions over the N * Ho (image, output row) rows: as n_partitions().
    tiles_m = x.cdiv(K, spec.block_m)
    TILES_N = ceil_div(T, spec.block_n)
    tiles = b.mul(tiles_m, ci(TILES_N))
    R = b.mul(params["p_N"], Ho)
    parts = b.smax(b.smin(b.div(ci(spec.target_blocks), tiles), R), c1)
    bid = b.block_id_x()
    tile = b.mod(bid, tiles)
    part = b.div(bid, tiles)
    m_w, n_w = x.wave_origin(b.div(tile, ci(TILES_N)), b.mod(tile, ci(TILES_N)))
    r_lo = b.div(b.mul(part, R), parts)
    r_hi = b.div(b.mul(b.add(part, c1), R), parts)

    ks = []  # (valid, k)
    for i in range(TM):
        k = b.add(m_w, b.add(ci(i * _AT), x.lo))
        ks.append((b.cmp_lt(k, K), k))
    taps = []  # (valid, c, r, kw)
    for j in range(TN):
        t = b.add(n_w, b.add(ci(j * _AT), x.lo))
        c = b.div(t, ci(KHW))
        rr = b.mod(t, ci(KHW))
        r = b.div(rr, ci(KW)) if KH > 1 else c0
        kw = b.mod(rr, ci(KW)) if KH > 1 else rr
        taps.append((b.cmp_lt(t, ci(T)), t, c, r, kw))

    zero = b.zero_vec_f32(_AT * _AT // _WAVE)
    n_wc = x.cdiv(Wo, STEP)
    outer = b.scf_for_iter(
        r_lo,
        r_hi,
        c1,
        [(f"acc{i}", zero) for i in range(TM * TN)],
        iv_name="row",
        elide_trailing_barrier=False,
    )
    with outer as (row, carried):
        n_img = b.div(row, Ho)
        ho = b.mod(row, Ho)
        a_rows = [
            (kv, b.mul(b.add(b.mul(b.add(b.mul(n_img, K), k), Ho), ho), Wo))
            for kv, k in ks
        ]
        b_rows = []
        for tv, _t, c, r, kw in taps:
            h = b.add(b.sub(b.mul(ho, ci(S)), ci(PH)), r)
            okh = b.land(tv, x.in_range(h, H))
            w0 = b.sub(kw, ci(PW))
            el = b.add(b.mul(b.add(b.mul(n_img, ci(CB)), c), b.mul(H, W)), b.mul(h, W))
            b_rows.append((okh, w0, b.add(el, w0)))
        inner = b.scf_for_iter(
            c0,
            n_wc,
            c1,
            [(f"iacc{i}", a) for i, a in enumerate(carried)],
            iv_name="wc",
            elide_trailing_barrier=False,
        )
        with inner as (wc, icarried):
            accs = list(icarried)
            wo0 = b.add(b.mul(wc, ci(STEP)), b.mul(x.hi, ci(_FRAG)))
            frags = []
            for u in range(KU):
                wos = [
                    b.add(wo0, ci(u * _AK + e)) if u * _AK + e else wo0
                    for e in range(_FRAG)
                ]
                wok = [b.cmp_lt(wo, Wo) for wo in wos]
                a_fr = [
                    x.gather4(
                        dy_rsrc,
                        [b.add(el, wo) for wo in wos],
                        [b.land(kv, ok) for ok in wok],
                    )
                    for kv, el in a_rows
                ]
                b_fr = []
                for okh, w0, el in b_rows:
                    oks, els = [], []
                    for wo, ok in zip(wos, wok):
                        ws_ = b.mul(wo, ci(S))
                        oks.append(
                            b.land(b.land(okh, ok), x.in_range(b.add(w0, ws_), W))
                        )
                        els.append(b.add(el, ws_))
                    b_fr.append(x.gather4(x_rsrc, els, oks))
                frags.append((a_fr, b_fr))
            x.mfmas(accs, frags)
            b.scf_yield(*accs)
        b.scf_yield(*inner.results)
    accs = list(outer.results)

    # ---- epilogue: slot ws[part][t][k]; a lane holds 4 consecutive k --------
    k4 = b.cmp_eq(b.mod(K, ci(_FRAG)), c0)
    slot = b.mul(b.mul(part, ci(T)), K)
    for i in range(TM):
        for j in range(TN):
            tv, t, _c, _r, _kw = taps[j]
            acc = accs[i * TN + j]
            for q in range(4):
                kq = b.add(m_w, b.add(ci(i * _AT + q * 8), b.mul(x.hi, ci(_FRAG))))
                el = b.add(slot, b.add(b.mul(t, K), kq))
                comps = [b.vec_extract(acc, 4 * q + e) for e in range(4)]
                full = b.land(b.land(tv, k4), b.cmp_lt(b.add(kq, ci(3)), K))
                with b.scf_if_else(full) as (then_ctx, else_ctx):
                    with then_ctx:
                        b.buffer_store_vN_f32(
                            ws_rsrc,
                            b.mul(el, ci(4)),
                            c0,
                            b.vec_pack(comps, F32),
                            4,
                        )
                    with else_ctx:
                        for e in range(4):
                            ok = b.land(tv, b.cmp_lt(b.add(kq, ci(e)), K))
                            o = b.select(ok, b.mul(b.add(el, ci(e)), ci(4)), x.oob)
                            b.buffer_store_f32(ws_rsrc, o, c0, comps[e])
    return b.kernel
