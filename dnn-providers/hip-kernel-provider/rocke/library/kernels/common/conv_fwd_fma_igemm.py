# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Forward convolution as an implicit GEMM on scalar fused multiply-adds.

The convolution is the GEMM ``out[m][k] = sum_r A[m][r] * B[k][r]``:

* ``m`` runs over the output positions, ``M = N * Do * Ho * Wo``;
* ``k`` runs over the output channels of one group, ``kpg = K / groups``;
* ``r`` runs over the filter taps and the input channels of one group,
  ``Z * Y * X * cpg`` with ``cpg = C / groups``.

Neither operand is materialised: every thread gathers its part of the ``A``
and ``B`` tiles straight from the input and the weights, with the padding
read as zeros. No matrix instruction is used, so one builder serves fp32, fp16
and bf16 and does not read the arch; the accumulation is fp32.

One block computes a ``TILE_M x tile_n`` output tile in ``TILE_C``-channel
steps of ``r``. Its 256 threads each load ``LOAD_A`` input and ``LOAD_B``
weight values per step into shared memory, then each thread accumulates an
``8 x (tile_n / 16)`` register tile from it in an inner loop over the step's
channels. The shared tiles are double buffered: the loads of step ``it + 1``
are issued before the multiply-adds of step ``it``.

Layouts: ``channels_last`` selects N[D]HWC input / output with K[Z]YXC
weights; otherwise NC[D]HW input / output with KC[Z]YX weights. The depth
extents are always kernargs, so a 1-D or 2-D problem passes 1 for the unused
ones (and stride 1, padding 0, dilation 1).

Fused tail, each enabled by a spec flag: a per-output-channel bias, an
activation selected at launch (``p_act``, the ``ACT_*`` values), and a
residual operand of the output's shape added before or after the activation.

Kernel signature::

    A        : dtype global ptr, readonly  -- input
    B        : dtype global ptr, readonly  -- weights
    D        : dtype global ptr, writeonly -- output
    bias     : dtype global ptr, readonly  -- [K]            (has_bias)
    residual : dtype global ptr, readonly  -- output's shape (has_residual)
    p_N p_C p_Di p_Hi p_Wi           : i32 -- input extents
    p_K p_Z p_Y p_X                  : i32 -- filter extents
    p_Do p_Ho p_Wo                   : i32 -- output extents
    p_sD p_sH p_sW                   : i32 -- strides
    p_pD p_pH p_pW                   : i32 -- leading paddings
    p_dD p_dH p_dW                   : i32 -- dilations
    p_groups                         : i32
    p_act                            : i32 -- activation mode  (has_act)
    p_act_p0 p_act_p1 p_act_p2       : f32 -- its parameters   (has_act)
    p_has_bias                       : i32 -- 0: bias not read (has_act)
    p_residual_after_act             : i32 -- 0: add before    (has_residual)

Grid: ``(ceil(M / TILE_M), groups * ceil(kpg / tile_n), 1)``; block
``(256, 1, 1)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from rocke.core.ir import F32, I32, I64, IRBuilder, KernelDef, PtrType
from rocke.helpers.activations import (
    LN2,
    LOG2E,
    SOFTPLUS_THRESHOLD,
    _sigmoid_via_exp2,
    _tanh_via_exp2,
)
from rocke.helpers.fuse import dtype_to_ir
from rocke.helpers.spec import SignatureBuilder, ceil_div, kernel_name_join

TILE_M = 128  # output positions per block
TILE_C = 16  # reduction (channel) elements per step
MICRO_M = 8  # output positions per thread
BLOCK_SIZE = 256
LOAD_A = TILE_M * TILE_C // BLOCK_SIZE  # input values a thread loads per step
ROW_STEP = TILE_M // MICRO_M  # distance between a thread's output positions
COL_STEP = 16  # distance between a thread's output channels (tile_n / micro_n)
TILE_N_CHOICES = (32, 64, 128)  # output channels per block, one binary each
INNER_CHANNELS = {32: 1, 64: 1, 128: 2}  # channels per inner-loop iteration
LDS_PAD = 4  # extra row elements, so a tile row is not a power of two

# ``p_act`` values.
ACT_RELU = 0  # v <= p0 ? p2 * (v - p0) + p0 : min(v, p1)
ACT_SIGMOID = 1
ACT_TANH = 2
ACT_ELU = 3  # v > 0 ? v : p0 * expm1(v)
ACT_GELU = 4  # 0.5 * v * (1 + erf(v / sqrt(2)))
ACT_GELU_APPROX_TANH = 5
ACT_SWISH = 6  # v * sigmoid(p0 * v)
ACT_SOFTPLUS = 7  # log1p(exp(p0 * v)) / p0
ACT_IDENTITY = 8

_DTYPE_BYTES = {"fp32": 4, "fp16": 2, "bf16": 2}

# OCML f32 erf minimax polynomials, highest power first: erf(x) = x + x * P(x^2)
# for |x| < 1, and erf(x) = 1 - exp(-(x + x * Q(x))) above. The coefficients are
# the source's, written as the shortest decimals that give the same fp32 values.
# Source: amd/device-libs/ocml/src/erfF.cl.
_ERF_BELOW_ONE = (
    -0.0005618018,
    0.004913816,
    -0.026707515,
    0.11280011,
    -0.37612295,
    0.1283791,
)
_ERF_ABOVE_ONE = (
    1.699881e-05,
    -0.00037867785,
    0.0038578159,
    -0.024181698,
    0.10666826,
    0.6349333,
    0.12868941,
)

# OCML f32 expm1: x = n * ln2 + t with ln2 = _LN2_HIGH - _LN2_LOW, and
# expm1(t) = t + t^2 * P(t), P highest power first.
# Source: amd/device-libs/ocml/src/expm1F.cl.
_LN2_HIGH = 0.6931472
_LN2_LOW = 1.9046542e-09
_EXPM1_POLY = (
    0.0001995105,
    0.00139305,
    0.0083332,
    0.04166651,
    0.16666667,
    0.5,
)
_EXPM1_MIN_N = -24.0  # 2^n - 1 is exact in fp32 down to here
_EXPM1_SATURATED = -18.0  # expm1(x) rounds to -1 below


@dataclass(frozen=True)
class ConvFwdFmaIgemmSpec:
    """One binary: element type, layout, output-channel tile and fused tail."""

    dtype: str = "fp32"
    channels_last: bool = True
    tile_n: int = 128
    has_bias: bool = False
    has_act: bool = False
    has_residual: bool = False
    name: str = "conv_fwd_fma_igemm"

    def kernel_name(self) -> str:
        parts = [f"n{self.tile_n}", "nhwc" if self.channels_last else "nchw"]
        if self.has_bias:
            parts.append("bias")
        if self.has_act:
            parts.append("act")
        if self.has_residual:
            parts.append("res")
        return kernel_name_join(self.name, *parts, self.dtype)

    def validate(self) -> None:
        if self.dtype not in _DTYPE_BYTES:
            raise ValueError(f"dtype must be fp32, fp16 or bf16 (got {self.dtype})")
        if self.tile_n not in TILE_N_CHOICES:
            raise ValueError(f"tile_n must be 32, 64 or 128 (got {self.tile_n})")
        if self.has_act and not self.has_bias:
            raise ValueError("has_act requires has_bias")
        if self.has_residual and not self.has_act:
            raise ValueError("has_residual requires has_act")


def _horner(b: IRBuilder, x, coeffs):
    """The polynomial of ``coeffs`` (highest power first) at ``x``."""
    acc = b.const_f32(coeffs[0])
    for coeff in coeffs[1:]:
        acc = b.fma(x, acc, b.const_f32(coeff))
    return acc


def _erf(b: IRBuilder, x):
    """``erf(x)``: one polynomial below ``|x| = 1``, one in the exponent of
    ``1 - exp`` above."""
    ax = b.fabs(x)
    below = b.fma(ax, _horner(b, b.fmul(ax, ax), _ERF_BELOW_ONE), ax)
    exponent = b.fma(ax, _horner(b, ax, _ERF_ABOVE_ONE), ax)
    above = b.fsub(
        b.const_f32(1.0), b.exp2(b.fmul(b.fneg(exponent), b.const_f32(LOG2E)))
    )
    magnitude = b.select(b.fcmp("olt", ax, b.const_f32(1.0)), below, above)
    return b.select(b.fcmp("olt", x, b.const_f32(0.0)), b.fneg(magnitude), magnitude)


def _expm1_nonpositive(b: IRBuilder, x):
    """``expm1(x)`` for ``x <= 0``, as ``2^n * expm1(t) + (2^n - 1)`` with
    ``x = n * ln2 + t``. A positive ``x`` gives an unspecified value."""
    n = b.fmin(
        b.fmax(b.rint_f32(b.fmul(x, b.const_f32(LOG2E))), b.const_f32(_EXPM1_MIN_N)),
        b.const_f32(0.0),
    )
    neg_n = b.fneg(n)
    t = b.fma(
        neg_n,
        b.const_f32(-_LN2_LOW),
        b.fma(neg_n, b.const_f32(_LN2_HIGH), x),
    )
    expm1_t = b.fma(t, b.fmul(t, _horner(b, t, _EXPM1_POLY)), t)
    # n is an integer in [-24, 0], so the i8 conversion is exact.
    two_n = b.ldexp(b.const_f32(1.0), b.sext(b.cvt_f32_to_i8_sat(n), I32))
    value = b.fma(two_n, expm1_t, b.fsub(two_n, b.const_f32(1.0)))
    return b.select(
        b.fcmp("olt", x, b.const_f32(_EXPM1_SATURATED)), b.const_f32(-1.0), value
    )


def _activation_modes(b: IRBuilder, p0, p1, p2):
    """``(mode, emitter)`` per activation, in the order the kernel tests
    ``p_act``. A mode that is not listed leaves the value unchanged."""

    def relu(v):
        ramp = b.fadd(b.fmul(p2, b.fsub(v, p0)), p0)
        return b.select(
            b.fcmp("ole", v, p0), ramp, b.select(b.fcmp("oge", v, p1), p1, v)
        )

    def sigmoid(v):
        return _sigmoid_via_exp2(b, v)

    def tanh(v):
        return _tanh_via_exp2(b, v)

    def elu(v):
        return b.select(
            b.fcmp("ogt", v, b.const_f32(0.0)),
            v,
            b.fmul(p0, _expm1_nonpositive(b, v)),
        )

    def gelu(v):
        return b.fmul(
            b.fmul(b.const_f32(0.5), v),
            b.fadd(
                b.const_f32(1.0),
                _erf(b, b.fmul(v, b.const_f32(0.7071067811865476))),
            ),
        )

    def gelu_tanh(v):
        v3 = b.fmul(b.fmul(v, v), v)
        inner = b.fmul(
            b.const_f32(0.7978845608028654),
            b.fadd(v, b.fmul(b.const_f32(0.044715), v3)),
        )
        return b.fmul(
            b.fmul(b.const_f32(0.5), v),
            b.fadd(b.const_f32(1.0), _tanh_via_exp2(b, inner)),
        )

    def swish(v):
        return b.fmul(v, _sigmoid_via_exp2(b, b.fmul(p0, v)))

    def softplus(v):
        s = b.fmul(p0, v)
        e = b.exp2(b.fmul(s, b.const_f32(LOG2E)))
        ln = b.fmul(b.log2(b.fadd(b.const_f32(1.0), e)), b.const_f32(LN2))
        return b.select(
            b.fcmp("ogt", s, b.const_f32(SOFTPLUS_THRESHOLD)), v, b.fdiv(ln, p0)
        )

    return [
        (ACT_RELU, relu),
        (ACT_SIGMOID, sigmoid),
        (ACT_TANH, tanh),
        (ACT_ELU, elu),
        (ACT_GELU, gelu),
        (ACT_GELU_APPROX_TANH, gelu_tanh),
        (ACT_SWISH, swish),
        (ACT_SOFTPLUS, softplus),
    ]


def _activate(b: IRBuilder, vals: List, act, p0, p1, p2) -> List:
    """Apply the activation ``act`` selects to every value of ``vals``: one
    branch per mode, taken by the whole block."""
    modes = _activation_modes(b, p0, p1, p2)

    def from_mode(index: int) -> List:
        if index == len(modes):
            return list(vals)
        mode, emit = modes[index]
        branch = b.scf_if_else(
            b.cmp_eq(act, b.const_i32(mode)), result_types=[F32] * len(vals)
        )
        with branch as (then_ctx, else_ctx):
            with then_ctx:
                b.scf_yield(*[emit(v) for v in vals])
            with else_ctx:
                b.scf_yield(*from_mode(index + 1))
        return list(branch.results)

    return from_mode(0)


def supports_conv_fwd_fma_igemm(
    spec: ConvFwdFmaIgemmSpec, *, arch: str = "gfx1151"  # noqa: ARG001
) -> Tuple[bool, str]:
    """``(ok, reason)``: whether ``spec`` is one the builder accepts."""
    try:
        spec.validate()
    except ValueError as e:
        return False, str(e)
    return True, "ok"


def build_conv_fwd_fma_igemm(
    spec: ConvFwdFmaIgemmSpec, *, arch: str = "gfx1151"  # noqa: ARG001
) -> KernelDef:
    spec.validate()
    elem_t = dtype_to_ir(spec.dtype)
    elem_bytes = _DTYPE_BYTES[spec.dtype]
    tile_n = spec.tile_n
    micro_n = tile_n // COL_STEP
    load_b = tile_n * TILE_C // BLOCK_SIZE  # weight values a thread loads per step
    b_threads_per_row = TILE_C // load_b
    inner_c = INNER_CHANNELS[tile_n]
    cl = spec.channels_last

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = BLOCK_SIZE

    ptr_t = PtrType(elem_t, "global")
    A = b.param("A", ptr_t, noalias=True, readonly=True, align=elem_bytes)
    B = b.param("B", ptr_t, noalias=True, readonly=True, align=elem_bytes)
    D = b.param("D", ptr_t, noalias=True, writeonly=True, align=elem_bytes)
    bias = None
    if spec.has_bias:
        bias = b.param("bias", ptr_t, noalias=True, readonly=True, align=elem_bytes)
    residual = None
    if spec.has_residual:
        residual = b.param(
            "residual", ptr_t, noalias=True, readonly=True, align=elem_bytes
        )
    p_N = b.param("p_N", I32)
    p_C = b.param("p_C", I32)
    p_Di = b.param("p_Di", I32)
    p_Hi = b.param("p_Hi", I32)
    p_Wi = b.param("p_Wi", I32)
    p_K = b.param("p_K", I32)
    p_Z = b.param("p_Z", I32)
    p_Y = b.param("p_Y", I32)
    p_X = b.param("p_X", I32)
    p_Do = b.param("p_Do", I32)
    p_Ho = b.param("p_Ho", I32)
    p_Wo = b.param("p_Wo", I32)
    p_sD = b.param("p_sD", I32)
    p_sH = b.param("p_sH", I32)
    p_sW = b.param("p_sW", I32)
    p_pD = b.param("p_pD", I32)
    p_pH = b.param("p_pH", I32)
    p_pW = b.param("p_pW", I32)
    p_dD = b.param("p_dD", I32)
    p_dH = b.param("p_dH", I32)
    p_dW = b.param("p_dW", I32)
    p_groups = b.param("p_groups", I32)
    p_act = p_act_p0 = p_act_p1 = p_act_p2 = p_has_bias = None
    if spec.has_act:
        p_act = b.param("p_act", I32)
        p_act_p0 = b.param("p_act_p0", F32)
        p_act_p1 = b.param("p_act_p1", F32)
        p_act_p2 = b.param("p_act_p2", F32)
        p_has_bias = b.param("p_has_bias", I32)
    p_residual_after_act = None
    if spec.has_residual:
        p_residual_after_act = b.param("p_residual_after_act", I32)

    c0 = b.const_i32(0)
    c1 = b.const_i32(1)
    zero = b.const_f32(0.0)
    zero64 = b.const_i64(0)
    elem_bytes64 = b.const_i64(elem_bytes)

    def ci(value: int):
        return b.const_i32(value)

    def i64(v):
        return b.sext(v, I64)

    # ---- block: its group, output-channel tile and output-position tile ----
    tid = b.thread_id_x()
    cpg = b.div(p_C, p_groups)
    kpg = b.div(p_K, p_groups)
    blocks_per_group = b.div(b.add(kpg, ci(tile_n - 1)), ci(tile_n))
    bid_y = b.block_id_y()
    group = b.div(bid_y, blocks_per_group)
    k0 = b.mul(b.mod(bid_y, blocks_per_group), ci(tile_n))

    # Element offsets are 64-bit: a tensor may hold more than 2^31 elements.
    Hi64 = i64(p_Hi)
    Wi64 = i64(p_Wi)
    C64 = i64(p_C)
    K64 = i64(p_K)
    cpg64 = i64(cpg)
    kpg64 = i64(kpg)
    group64 = i64(group)
    sp_in = b.mul(b.mul(i64(p_Di), Hi64), Wi64)
    sp_out = b.mul(b.mul(i64(p_Do), i64(p_Ho)), i64(p_Wo))
    M = b.mul(i64(p_N), sp_out)
    m0 = b.mul(i64(b.block_id_x()), b.const_i64(TILE_M))
    taps = b.mul(b.mul(p_Z, p_Y), p_X)
    taps64 = i64(taps)

    # ---- the thread's A-tile row: one output position, LOAD_A channels ----
    if cl:
        a_row = b.lshr(tid, c1)
        a_col = b.mul(b.land(tid, c1), ci(LOAD_A))
    else:
        a_row = b.land(tid, ci(TILE_M - 1))
        a_col = b.mul(b.lshr(tid, ci(7)), ci(LOAD_A))
    am = b.add(m0, i64(a_row))
    am_ok = b.cmp_lt(am, M)
    # A row past the last output position gathers from position 0, masked.
    rest = b.select(am_ok, am, zero64)
    Wo64 = i64(p_Wo)
    Ho64 = i64(p_Ho)
    Do64 = i64(p_Do)
    aow = b.trunc(b.mod(rest, Wo64), I32)
    rest = b.div(rest, Wo64)
    aoh = b.trunc(b.mod(rest, Ho64), I32)
    rest = b.div(rest, Ho64)
    aod = b.trunc(b.mod(rest, Do64), I32)
    an = b.div(rest, Do64)
    di0 = b.sub(b.mul(aod, p_sD), p_pD)
    hi0 = b.sub(b.mul(aoh, p_sH), p_pH)
    wi0 = b.sub(b.mul(aow, p_sW), p_pW)
    group_c = b.mul(group64, cpg64)
    if cl:
        a_base = b.add(b.mul(b.mul(an, sp_in), C64), group_c)
    else:
        a_base = b.mul(b.add(b.mul(an, C64), group_c), sp_in)

    # ---- the thread's B-tile row: one output channel, load_b channels ----
    b_row = b.lshr(tid, ci(b_threads_per_row.bit_length() - 1))
    b_col = b.mul(b.land(tid, ci(b_threads_per_row - 1)), ci(load_b))
    bk = b.add(k0, b_row)
    bk_ok = b.cmp_lt(bk, kpg)
    group_k = b.mul(group64, kpg64)
    b_base = b.mul(b.mul(b.add(group_k, i64(b.select(bk_ok, bk, c0))), taps64), cpg64)

    # ---- the thread's register tile ----
    if cl:
        tn = b.land(tid, ci(COL_STEP - 1))
        tm = b.lshr(tid, ci(4))
    else:
        tm = b.land(tid, ci(ROW_STEP - 1))
        tn = b.lshr(tid, ci(4))

    a_tile = b.smem_alloc_f32([2, TILE_C, TILE_M + LDS_PAD], name_hint="a_tile")
    b_tile = b.smem_alloc_f32([2, TILE_C, tile_n + LDS_PAD], name_hint="b_tile")

    chunks = b.div(b.add(cpg, ci(TILE_C - 1)), ci(TILE_C))
    steps = b.mul(taps, chunks)
    # Dilated filter extent along x and y, where the walk over the taps wraps.
    x_extent = b.mul(p_X, p_dW)
    y_extent = b.mul(p_Y, p_dH)

    # The thread's first channel of a step is part of its two origin pointers,
    # so a step adds only what changes with the step.
    if cl:
        a_first = b.add(a_base, i64(a_col))
        b_first = b.add(b_base, i64(b_col))
    else:
        a_first = b.add(a_base, b.mul(i64(a_col), sp_in))
        b_first = b.add(b_base, b.mul(i64(b_col), taps64))
    a_origin = b.global_ptr_add(A, b.mul(a_first, elem_bytes64))
    b_origin = b.global_ptr_add(B, b.mul(b_first, elem_bytes64))
    # Bytes between two channels of one position (channels-first layouts).
    a_channel_bytes = b.mul(sp_in, elem_bytes64)
    b_channel_bytes = b.mul(taps64, elem_bytes64)

    def advance(at: List) -> List:
        """The step after ``at``: the next chunk of the tap, else the first
        chunk of the next tap. A step is ``(first channel, tap, dilated z, y, x
        of the tap)``, so the walk needs no division."""
        chan0, tap, zd, yd, xd = at
        chan_next = b.add(chan0, ci(TILE_C))
        new_tap = b.cmp_ge(chan_next, cpg)
        x_next = b.add(xd, p_dW)
        x_wraps = b.cmp_ge(x_next, x_extent)
        new_row = b.land(new_tap, x_wraps)
        y_next = b.add(yd, p_dH)
        y_wraps = b.cmp_ge(y_next, y_extent)
        new_plane = b.land(new_row, y_wraps)
        return [
            b.select(new_tap, c0, chan_next),
            b.select(new_tap, b.add(tap, c1), tap),
            b.select(new_plane, b.add(zd, p_dD), zd),
            b.select(new_row, b.select(y_wraps, c0, y_next), yd),
            b.select(new_tap, b.select(x_wraps, c0, x_next), xd),
        ]

    def load(at: List) -> Tuple[List, List]:
        """The thread's input and weight values of step ``at``, as f32."""
        chan0, tap, zd, yd, xd = at
        di = b.add(di0, zd)
        hi = b.add(hi0, yd)
        wi = b.add(wi0, xd)
        a_ok = am_ok
        for coord, extent in ((di, p_Di), (hi, p_Hi), (wi, p_Wi)):
            a_ok = b.land(a_ok, b.cmp_ge(coord, c0))
            a_ok = b.land(a_ok, b.cmp_lt(coord, extent))
        # A padded tap gathers from spatial position 0, masked.
        a_sp = b.select(
            a_ok,
            b.add(b.mul(b.add(b.mul(i64(di), Hi64), i64(hi)), Wi64), i64(wi)),
            zero64,
        )
        tap64 = i64(tap)
        chan64 = i64(chan0)
        if cl:
            a_step = b.add(b.mul(a_sp, C64), chan64)
            b_step = b.add(b.mul(tap64, cpg64), chan64)
        else:
            a_step = b.add(a_sp, b.mul(chan64, sp_in))
            b_step = b.add(tap64, b.mul(chan64, taps64))
        a_ptr = b.global_ptr_add(a_origin, b.mul(a_step, elem_bytes64))
        b_ptr = b.global_ptr_add(b_origin, b.mul(b_step, elem_bytes64))

        def places(ptr, count: int, channel_bytes) -> List:
            """``(pointer, index)`` of each of the thread's ``count`` elements."""
            if cl:
                return [(ptr, ci(i)) for i in range(count)]
            out = [(ptr, c0)]
            for _ in range(1, count):
                ptr = b.global_ptr_add(ptr, channel_bytes)
                out.append((ptr, c0))
            return out

        # (places, first channel, in range) of the input and the weight values.
        elements = (
            (places(a_ptr, LOAD_A, a_channel_bytes), a_col, a_ok),
            (places(b_ptr, load_b, b_channel_bytes), b_col, bk_ok),
        )

        def gather_all(masked: bool) -> List:
            if masked:
                # A partial chunk reads only the elements that exist.
                out = []
                for where, col, ok in elements:
                    left = b.sub(b.sub(cpg, chan0), col)
                    for i, (ptr, index) in enumerate(where):
                        keep = b.land(ok, b.cmp_lt(ci(i), left))
                        one = b.scf_if_else(keep, result_types=[F32])
                        with one as (read_ctx, skip_ctx):
                            with read_ctx:
                                b.scf_yield(
                                    b.cast_to_f32(
                                        b.global_load(
                                            ptr, index, elem_t, align=elem_bytes
                                        )
                                    )
                                )
                            with skip_ctx:
                                b.scf_yield(zero)
                        out.append(one.results[0])
                return out
            # Every load of the step is issued before the first value is
            # used, so the loads are in flight together.
            raw = []
            keeps = []
            for where, _, ok in elements:
                for ptr, index in where:
                    raw.append(b.global_load(ptr, index, elem_t, align=elem_bytes))
                    keeps.append(ok)
            return [
                b.select(keep, b.cast_to_f32(v), zero) for keep, v in zip(keeps, raw)
            ]

        # Only the last chunk of a group can be partial; the test is the same
        # for every thread of the block.
        whole = b.cmp_le(b.add(chan0, ci(TILE_C)), cpg)
        branch = b.scf_if_else(whole, result_types=[F32] * (LOAD_A + load_b))
        with branch as (then_ctx, else_ctx):
            with then_ctx:
                b.scf_yield(*gather_all(False))
            with else_ctx:
                b.scf_yield(*gather_all(True))
        vals = list(branch.results)
        return vals[:LOAD_A], vals[LOAD_A:]

    def store(buf, ra: List, rb: List) -> None:
        for i, v in enumerate(ra):
            b.smem_store_vN_f32(a_tile, [buf, b.add(a_col, ci(i)), a_row], v, 1)
        for i, v in enumerate(rb):
            b.smem_store_vN_f32(b_tile, [buf, b.add(b_col, ci(i)), b_row], v, 1)

    def compute(buf, acc: List) -> List:
        """``acc[i * micro_n + j] += a[i] * b[j]`` over the step's channels, in an
        inner loop of ``inner_c`` channels per iteration."""
        inner = b.scf_for_iter(
            c0,
            ci(TILE_C),
            ci(inner_c),
            [(f"sub{n}", v) for n, v in enumerate(acc)],
            iv_name="kk",
            elide_trailing_barrier=False,
        )
        with inner as (kk, sub):
            sub = list(sub)
            for u in range(inner_c):
                chan = b.add(kk, ci(u)) if u else kk
                av = [
                    b.vec_extract(
                        b.smem_load_vN_f32(
                            a_tile, buf, chan, b.add(tm, ci(i * ROW_STEP)), n=1
                        ),
                        0,
                    )
                    for i in range(MICRO_M)
                ]
                bv = [
                    b.vec_extract(
                        b.smem_load_vN_f32(
                            b_tile, buf, chan, b.add(tn, ci(j * COL_STEP)), n=1
                        ),
                        0,
                    )
                    for j in range(micro_n)
                ]
                sub = [
                    b.fma(av[i], bv[j], sub[i * micro_n + j])
                    for i in range(MICRO_M)
                    for j in range(micro_n)
                ]
            b.scf_yield(*sub)
        return list(inner.results)

    # ---- reduction loop, software pipelined over the two shared buffers ----
    n_acc = MICRO_M * micro_n
    n_load = LOAD_A + load_b
    first = [c0] * 5
    ra, rb = load(first)
    store(c0, ra, rb)
    b.sync(fence="compiler")
    init = [(f"acc{i}x{j}", zero) for i in range(MICRO_M) for j in range(micro_n)]
    init += [(name, c0) for name in ("chan", "tap", "zd", "yd", "xd")]
    loop = b.scf_for_iter(
        c0, steps, c1, init, iv_name="it", elide_trailing_barrier=False
    )
    with loop as (it, carried):
        carried = list(carried)
        buf = b.land(it, c1)
        nxt = b.add(it, c1)
        more = b.cmp_lt(nxt, steps)
        ahead_at = advance(carried[n_acc:])
        ahead = b.scf_if_else(more, result_types=[F32] * n_load)
        with ahead as (then_ctx, else_ctx):
            with then_ctx:
                ra, rb = load(ahead_at)
                b.scf_yield(*ra, *rb)
            with else_ctx:
                b.scf_yield(*([zero] * n_load))
        loaded = list(ahead.results)
        acc = compute(buf, carried[:n_acc])
        with b.scf_if(more):
            store(b.xor(buf, c1), loaded[:LOAD_A], loaded[LOAD_A:])
        b.sync(fence="compiler")
        b.scf_yield(*acc, *ahead_at)
    acc = list(loop.results)[:n_acc]

    # ---- epilogue: bias, residual, activation, store ----
    ks = [b.add(b.add(k0, tn), ci(j * COL_STEP)) for j in range(micro_n)]
    k_ok = [b.cmp_lt(k, kpg) for k in ks]
    group_k32 = b.mul(group, kpg)

    if spec.has_bias:
        bias_on = b.cmp_ne(p_has_bias, c0) if spec.has_act else None
        bias_vals = []
        for j in range(micro_n):
            read = k_ok[j] if bias_on is None else b.land(k_ok[j], bias_on)
            branch = b.scf_if_else(read, result_types=[F32])
            with branch as (then_ctx, else_ctx):
                with then_ctx:
                    b.scf_yield(
                        b.cast_to_f32(
                            b.global_load(
                                bias,
                                b.add(group_k32, ks[j]),
                                elem_t,
                                align=elem_bytes,
                            )
                        )
                    )
                with else_ctx:
                    b.scf_yield(zero)
            bias_vals.append(branch.results[0])
        acc = [
            b.fadd(acc[i * micro_n + j], bias_vals[j])
            for i in range(MICRO_M)
            for j in range(micro_n)
        ]

    # Output (and residual) element offset of each of the thread's values.
    m_ok = []
    out_off = []
    for i in range(MICRO_M):
        m = b.add(m0, i64(b.add(tm, ci(i * ROW_STEP))))
        m_ok.append(b.cmp_lt(m, M))
        if cl:
            row = b.add(b.mul(m, K64), group_k)
            out_off.append([b.add(row, i64(k)) for k in ks])
        else:
            n = b.div(m, sp_out)
            row = b.add(
                b.mul(b.add(b.mul(n, K64), group_k), sp_out),
                b.sub(m, b.mul(n, sp_out)),
            )
            out_off.append([b.add(row, b.mul(i64(k), sp_out)) for k in ks])

    # With a residual the rows are finished one at a time: a row's residual
    # values are held across the activation of that row only.
    if spec.has_act and not spec.has_residual:
        acc = _activate(b, acc, p_act, p_act_p0, p_act_p1, p_act_p2)
    after = b.cmp_ne(p_residual_after_act, c0) if spec.has_residual else None
    for i in range(MICRO_M):
        row = acc[i * micro_n : (i + 1) * micro_n]
        with b.scf_if(m_ok[i]):
            if spec.has_residual:
                res = []
                for j in range(micro_n):
                    branch = b.scf_if_else(k_ok[j], result_types=[F32])
                    with branch as (then_ctx, else_ctx):
                        with then_ctx:
                            ptr = b.global_ptr_add(
                                residual, b.mul(out_off[i][j], elem_bytes64)
                            )
                            b.scf_yield(
                                b.cast_to_f32(
                                    b.global_load(ptr, c0, elem_t, align=elem_bytes)
                                )
                            )
                        with else_ctx:
                            b.scf_yield(zero)
                    res.append(branch.results[0])
                row = [b.select(after, v, b.fadd(v, r)) for v, r in zip(row, res)]
                row = _activate(b, row, p_act, p_act_p0, p_act_p1, p_act_p2)
                row = [b.select(after, b.fadd(v, r), v) for v, r in zip(row, res)]
            for j in range(micro_n):
                with b.scf_if(k_ok[j]):
                    ptr = b.global_ptr_add(D, b.mul(out_off[i][j], elem_bytes64))
                    b.global_store(
                        ptr, c0, b.cast_f32_to(row[j], elem_t), align=elem_bytes
                    )
    return b.kernel


def conv_fwd_fma_igemm_grid(
    spec: ConvFwdFmaIgemmSpec, M: int, kpg: int, groups: int
) -> Tuple[int, int, int]:
    """Launch grid for ``M`` output positions and ``kpg`` output channels in
    each of ``groups`` groups."""
    return (max(1, ceil_div(M, TILE_M)), groups * ceil_div(kpg, spec.tile_n), 1)


def conv_fwd_fma_igemm_signature(spec: ConvFwdFmaIgemmSpec) -> list:
    sig = (
        SignatureBuilder()
        .ptr("A", spec.dtype)
        .ptr("B", spec.dtype)
        .ptr("D", spec.dtype)
    )
    if spec.has_bias:
        sig = sig.ptr("bias", spec.dtype)
    if spec.has_residual:
        sig = sig.ptr("residual", spec.dtype)
    for name in (
        "p_N",
        "p_C",
        "p_Di",
        "p_Hi",
        "p_Wi",
        "p_K",
        "p_Z",
        "p_Y",
        "p_X",
        "p_Do",
        "p_Ho",
        "p_Wo",
        "p_sD",
        "p_sH",
        "p_sW",
        "p_pD",
        "p_pH",
        "p_pW",
        "p_dD",
        "p_dH",
        "p_dW",
        "p_groups",
    ):
        sig = sig.scalar(name, "i32")
    if spec.has_act:
        sig = (
            sig.scalar("p_act", "i32")
            .scalar("p_act_p0", "f32")
            .scalar("p_act_p1", "f32")
            .scalar("p_act_p2", "f32")
            .scalar("p_has_bias", "i32")
        )
    if spec.has_residual:
        sig = sig.scalar("p_residual_after_act", "i32")
    return sig.build()
