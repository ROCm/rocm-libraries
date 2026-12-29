# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU test that the scalar static divide helpers are exact for every 32-bit dividend.

``scalarStaticDivideAndRemainder`` and ``scalarStaticCeilDivide`` divide by a
compile-time constant with a multiply by ``floor(2^33 / divisor) + 1`` and a
shift by 33. That quotient alone is one too large for some dividends above
``(2^33 - 1) // (magic * divisor - 2^33)`` (for divisor 384, from 33,554,687 on),
so the helpers correct it once. The kernel writer divides K by DepthU (unroll
loop count, tail count) and M and N by the macro tile (NumWorkGroups) with
them, and K, M and N go up to 2^32 - 1.

The test emits each helper for gfx942, runs the emitted instructions through a
one-lane emulator of just the scalar opcodes involved, and compares quotient,
remainder and ceiling with Python integer division.
"""

import random
import re

import pytest

from rocisa import rocIsa
from rocisa.container import ContinuousRegister, sgpr
from rocisa.functions import scalarStaticCeilDivide, scalarStaticDivideAndRemainder
from toolchain_test_helpers import cxx_compiler

pytestmark = pytest.mark.unit

U32 = 0xFFFFFFFF
SHIFT = 33

# The non-power-of-2 divisors of the GPU test (test_scalar_static_divide.py),
# the DepthU and MacroTile values kernels are built with, and the largest
# divisor an int holds.
GPU_TEST_DIVISORS = [3, 5, 7, 11, 13, 96, 160, 192, 272, 320, 97, 1009, 1023, 65537, 100003]
KERNEL_DIVISORS = [24, 48, 72, 80, 96, 120, 144, 160, 192, 320, 384, 448, 640, 768, 896, 960,
                   3, 5, 6, 9, 10, 12, 20, 28, 36, 40, 56]
NON_POW2_DIVISORS = sorted(set(GPU_TEST_DIVISORS + KERNEL_DIVISORS + [(1 << 31) - 1]))
# Powers of 2 take the shift/AND path and are a control.
POW2_DIVISORS = [1, 2, 16, 32, 64, 128, 256, 1 << 30]

# Smallest dividend whose magic quotient is one too large, or None if none is below 2^32.
FIRST_OVERSHOOT = {
    3: None, 9: None, 5: 2863311534, 6: 2147483651, 12: 2147483651, 10: 1073741829,
    20: 1073741839, 40: 1073741839, 24: 536870927, 48: 536870927, 28: 429496731,
    36: 306783395, 56: 178957015, 72: 134217791, 96: 134217791, 144: 134217791,
    192: 134217791, 80: 178957039, 120: 97612919, 160: 67108959, 320: 67109119,
    640: 67109119, 384: 33554687, 768: 33554687, 448: 22369983, 896: 22370431,
    960: 19174079,
}

TMP = 12  # s[12:13], the aligned scratch pair every call below hands the helper
TMP_RES = ContinuousRegister(TMP, 2)

# (name, mode, qReg, rReg, dReg). mode is doRemainder (0 for the quotient, 1 for
# quotient and remainder, 2 for the remainder) or "ceil". The first block is CALLS
# of test_scalar_static_divide.py, with the register aliasing the kernel writer's
# call sites use. The second is how the kernel writer spells the K / DepthU,
# K % DepthU and Size / MacroTile calls.
LAYOUTS = [
    ("quotient_and_remainder", 1, 16, 17, 18),
    ("quotient_only", 0, 19, 20, 18),
    ("remainder_only", 2, 21, 22, 18),
    ("ceil", "ceil", 23, None, 18),
    ("alias_q_eq_r", 1, 24, 24, 25),
    ("alias_q_eq_tmp_lo", 2, TMP, 26, 27),
    ("alias_q_eq_d", 0, 28, 29, 28),
    ("unroll_count", 0, "LoopCounterL", -1, "SizesSum+0"),
    ("tail_count", 2, 14, "LoopCounterL", "SizesSum+0"),
    ("work_groups", 1, "NumWorkGroups0", 15, "SizesFree+0"),
]


def _is_pow2(divisor):
    return divisor & (divisor - 1) == 0


def _magic(divisor):
    return ((1 << SHIFT) // divisor) + 1


def _magic_quotient(dividend, divisor):
    """The multiply and shift alone, without a correction."""
    return (dividend * _magic(divisor)) >> SHIFT


def _exactness_limit(divisor):
    """A sufficient bound, up to which the magic quotient is exact for every dividend. The
    first overshoot lies higher (for 384 the bound is 33,554,431, the overshoot 33,554,687)."""
    return ((1 << SHIFT) - 1) // (_magic(divisor) * divisor - (1 << SHIFT))


def _overshoot_from(divisor, quotient):
    """Smallest remainder r for which the magic quotient of quotient * divisor + r
    is one too large. With excess = magic * divisor - 2^33, it is the first r with
    r * magic >= 2^33 - quotient * excess. No r does when the result is >= divisor."""
    magic = _magic(divisor)
    excess = magic * divisor - (1 << SHIFT)
    return -(-((1 << SHIFT) - quotient * excess) // magic)


def _first_overshoot(divisor):
    """Smallest dividend whose magic quotient is one too large, None above 2^32 - 1."""
    magic = _magic(divisor)
    excess = magic * divisor - (1 << SHIFT)
    # Some remainder below the divisor overshoots once quotient * excess >= magic - excess.
    quotient = max(0, -(-(magic - excess) // excess))
    first = quotient * divisor + _overshoot_from(divisor, quotient)
    return first if first <= U32 else None


def _dividends(divisor):
    """Edges of the 32-bit range and of the magic quotient's exact range, and a
    seeded sample weighted toward the top of the range."""
    rng = random.Random(divisor)
    top = U32 // divisor
    values = {0, 1, divisor - 1, divisor, divisor + 1, (1 << 31) - 1, 1 << 31,
              (1 << 32) - divisor, U32 - 1, U32}
    for k in range(max(top - 3, 0), top + 1):
        values.update((k * divisor - 1, k * divisor, k * divisor + 1))
    values.update(rng.getrandbits(32) for _ in range(1000))
    values.update(U32 - rng.getrandbits(28) for _ in range(1000))
    if not _is_pow2(divisor):
        limit = _exactness_limit(divisor)
        values.update((limit - 1, limit, limit + 1))
        first = _first_overshoot(divisor)
        if first is not None:
            values.update((first - 1, first, first + 1))
            # Dividends whose magic quotient is one too large.
            for _ in range(1000):
                k = rng.randint(first // divisor, top)
                values.add(k * divisor + rng.randint(_overshoot_from(divisor, k), divisor - 1))
    return sorted(v for v in values if 0 <= v <= U32)


# ---------------------------------------------------------------------------
# One-lane SALU emulator
# ---------------------------------------------------------------------------
# Each op maps (src0, src1, SCC in) to (result, SCC). An SCC of None leaves SCC as it is.
ALU = {
    "s_mul_hi_u32": lambda a, b, c: ((a * b) >> 32, None),
    "s_mul_i32": lambda a, b, c: ((a * b) & U32, None),  # low half, the same signed or unsigned
    "s_add_u32": lambda a, b, c: ((a + b) & U32, a + b > U32),
    "s_addc_u32": lambda a, b, c: ((a + b + c) & U32, a + b + c > U32),
    "s_sub_u32": lambda a, b, c: ((a - b) & U32, b > a),
    "s_subb_u32": lambda a, b, c: ((a - b - c) & U32, b + c > a),
    "s_and_b32": lambda a, b, c: (a & b, (a & b) != 0),
    "s_lshr_b32": lambda a, b, c: (a >> (b & 31), (a >> (b & 31)) != 0),
}
CARRY_IN = ("s_addc_u32", "s_subb_u32")
CMP = {
    "s_cmp_ge_u32": lambda a, b: a >= b,
    "s_cmp_lg_u32": lambda a, b: a != b,
}
_SGPR = re.compile(r"^s(\d+|\[sgpr\w+(\+\d+)?\])$")
_SGPR_PAIR = re.compile(r"^s\[(\d+):(\d+)\]$")


def _source(token):
    """A reader of one source operand, which is an SGPR or a decimal or hex immediate."""
    if _SGPR.match(token):
        return lambda regs: regs[token]
    value = int(token, 0) & U32
    return lambda regs: value


def _pair(token):
    lo, hi = map(int, _SGPR_PAIR.match(token).groups())
    assert hi == lo + 1, token
    return f"s{lo}", f"s{hi}"


def _compile(asm):
    """The emitted text as a list of (op, destinations, sources). A line the
    emulator does not model raises."""
    program = []
    for line in asm.splitlines():
        line = line.split("//")[0].strip()
        if not line:
            continue
        op, _, rest = line.partition(" ")
        operands = [x.strip() for x in rest.split(",")]
        if op in ALU or op == "s_mov_b32":
            assert _SGPR.match(operands[0]), line
            program.append((op, (operands[0],), tuple(map(_source, operands[1:]))))
        elif op in CMP:
            program.append((op, (), tuple(map(_source, operands))))
        elif op == "s_lshr_b64":
            program.append((op, _pair(operands[0]), (_pair(operands[1]), _source(operands[2]))))
        else:
            raise AssertionError(f"emulator does not model: {line}")
    return program


def _run(program, regs):
    """Run a compiled sequence on the SGPR file ``regs``, which maps operand text to
    value, and return the registers it wrote. A register or an SCC read before it
    holds a value raises."""
    scc = None
    written = set()
    for op, dst, src in program:
        if op in CMP:
            scc = CMP[op](src[0](regs), src[1](regs))
            continue
        if op == "s_lshr_b64":
            (lo, hi), shift = src
            value = (regs[hi] << 32 | regs[lo]) >> (shift(regs) & 63)
            regs[dst[0]], regs[dst[1]] = value & U32, value >> 32
            scc = value != 0
        elif op == "s_mov_b32":
            regs[dst[0]] = src[0](regs)
        else:
            assert scc is not None or op not in CARRY_IN, f"{op} before SCC is set"
            regs[dst[0]], new_scc = ALU[op](src[0](regs), src[1](regs), scc)
            if new_scc is not None:
                scc = new_scc
        written.update(dst)
    return written


def _emit(divisor, mode, q, r, d):
    if mode == "ceil":
        return str(scalarStaticCeilDivide(sgpr(q), sgpr(d), divisor, TMP_RES))
    return str(scalarStaticDivideAndRemainder(q, r, d, divisor, TMP_RES, mode))


@pytest.fixture(scope="module", autouse=True)
def _gfx942():
    from rocisa_test_state import preserve_rocisa_kernel_state

    with preserve_rocisa_kernel_state():
        ri = rocIsa.getInstance()
        ri.init((9, 4, 2), cxx_compiler())
        ri.setKernel((9, 4, 2), 64)
        yield


@pytest.mark.parametrize("divisor", NON_POW2_DIVISORS + POW2_DIVISORS)
@pytest.mark.parametrize("name,mode,q,r,d", LAYOUTS, ids=[layout[0] for layout in LAYOUTS])
def test_divide_matches_python(name, mode, q, r, d, divisor):
    program = _compile(_emit(divisor, mode, q, r, d))
    q_reg, d_reg = str(sgpr(q)), str(sgpr(d))
    r_reg = str(sgpr(r)) if mode in (1, 2) else None
    scratch = {str(sgpr(TMP)), str(sgpr(TMP + 1))}
    results = {q_reg, r_reg} - {None}
    wrong = []
    for dividend in _dividends(divisor):
        regs = {d_reg: dividend}
        written = _run(program, regs)
        assert written <= results | scratch, f"writes {sorted(written - results - scratch)}"
        if d_reg not in results:
            assert regs[d_reg] == dividend, "the dividend register changed"
        quotient, remainder = divmod(dividend, divisor)
        if mode == "ceil":
            got, want = regs[q_reg], quotient + (remainder != 0)
        elif mode == 0:
            got, want = regs[q_reg], quotient
        elif mode == 2 or q_reg == r_reg:
            got, want = regs[r_reg], remainder
        else:
            got, want = (regs[q_reg], regs[r_reg]), (quotient, remainder)
        if got != want:
            wrong.append(f"{dividend} / {divisor}: got {got}, want {want}")
    assert not wrong, f"{len(wrong)} wrong, first: " + "; ".join(wrong[:5])


@pytest.mark.parametrize("divisor", NON_POW2_DIVISORS)
def test_dividends_cross_the_magic_quotient_exact_range(divisor):
    """The cases above reach the dividends the correction exists for."""
    limit, first = _exactness_limit(divisor), _first_overshoot(divisor)
    if divisor in FIRST_OVERSHOOT:
        assert first == FIRST_OVERSHOOT[divisor]
    assert _magic_quotient(min(limit, U32), divisor) == min(limit, U32) // divisor
    if first is None:
        assert all(_magic_quotient(n, divisor) == n // divisor for n in _dividends(divisor))
        return
    assert limit < first
    assert _magic_quotient(first - 1, divisor) == (first - 1) // divisor
    assert _magic_quotient(first, divisor) == first // divisor + 1
    overshoots = [n for n in _dividends(divisor) if _magic_quotient(n, divisor) != n // divisor]
    assert len(overshoots) >= 500 and first in overshoots


@pytest.mark.parametrize("divisor", [-3, -96])
def test_negative_divisor_is_refused(divisor):
    with pytest.raises(RuntimeError, match="divisor"):
        scalarStaticDivideAndRemainder(16, 17, 18, divisor, TMP_RES, 1)
    with pytest.raises(RuntimeError, match="divisor"):
        scalarStaticCeilDivide(sgpr(23), sgpr(18), divisor, TMP_RES)


@pytest.mark.parametrize("d", [TMP, TMP + 1])
@pytest.mark.parametrize("mode", [0, 1, 2])
def test_dividend_in_the_scratch_pair_is_refused(mode, d):
    """The correction reads the dividend after the scratch pair has been written."""
    with pytest.raises(RuntimeError, match="tmpSgprRes"):
        scalarStaticDivideAndRemainder(16, 17, d, 384, TMP_RES, mode)


@pytest.mark.parametrize("divisor", [0, -(1 << 31)])
@pytest.mark.parametrize("mode", [0, 1, 2, "ceil"])
def test_nonpositive_divisor_is_refused_before_the_bit_tests(mode, divisor):
    """0 and INT_MIN pass the power-of-two test, so they are refused before it."""
    quotient, dividend = sgpr(23), sgpr(18)
    if mode == "ceil":
        with pytest.raises(RuntimeError, match="divisor"):
            scalarStaticCeilDivide(quotient, dividend, divisor, TMP_RES)
    else:
        with pytest.raises(RuntimeError, match="divisor"):
            scalarStaticDivideAndRemainder(16, 17, 18, divisor, TMP_RES, mode)


@pytest.mark.parametrize("d", [TMP, TMP + 1])
def test_ceiling_dividend_in_the_scratch_pair_is_refused(d):
    """The ceiling reads the dividend after the scratch pair has been written."""
    quotient, dividend = sgpr(23), sgpr(d)
    with pytest.raises(RuntimeError, match="tmpSgprRes"):
        scalarStaticCeilDivide(quotient, dividend, 384, TMP_RES)
