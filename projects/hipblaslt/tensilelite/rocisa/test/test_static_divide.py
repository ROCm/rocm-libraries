# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Division by a compile-time constant must be exact for every 32-bit dividend.

Each helper's emitted instructions are run through a small one-lane interpreter and compared
with Python integer division. A fixed 33-bit shift used to make floor(2^31 / 160) come out as
13421773, so a Stream-K GEMM with N = 2^31 and a 160-wide macro tile launched a workgroup on a
tile past the end of B (ROCm/rocm-libraries#16672).
"""

import os
import random
import re
import shutil

import pytest

import rocisa
from rocisa.container import ContinuousRegister, sgpr
from rocisa.functions import (
    scalarStaticCeilDivide,
    scalarStaticDivideAndRemainder,
    scalarStaticRemainder,
    vectorStaticDivideAndRemainder,
    vectorStaticRemainder,
)

MASK32 = 0xFFFFFFFF
MASK64 = 0xFFFFFFFFFFFFFFFF

# Registers used by the emitted code. Dividend, quotient and remainder are kept apart from the
# temporaries so that a helper that clobbers its input would be caught.
DIVIDEND, QUOTIENT, REMAINDER, TMP = 10, 11, 12, 20
MAGIC_SGPR = 30


@pytest.fixture(scope="module", autouse=True)
def isa():
    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
    search_path = os.pathsep.join(
        [os.path.join(rocm_path, "bin"), os.path.join(rocm_path, "lib", "llvm", "bin")]
    )
    assembler = shutil.which("amdclang++", path=search_path) or "amdclang++"
    ri = rocisa.rocIsa.getInstance()
    ri.init((9, 5, 0), assembler, False)
    ri.setKernel((9, 5, 0), 64)
    yield


_REG = re.compile(r"^([sv])(?:(\d+)|\[(\d+):(\d+)\])$")


class Lane:
    """One lane of SGPRs and VGPRs plus SCC, enough for the static-division helpers."""

    def __init__(self):
        self.regs = {}
        self.scc = 0

    def _reg(self, text):
        m = _REG.match(text)
        if not m:
            return None
        kind = m.group(1)
        lo = int(m.group(2) if m.group(2) is not None else m.group(3))
        hi = lo if m.group(2) is not None else int(m.group(4))
        return kind, lo, hi

    def read(self, text):
        reg = self._reg(text)
        if reg is None:
            return int(text, 0) & MASK32
        kind, lo, hi = reg
        value = 0
        for i in range(hi, lo - 1, -1):
            value = (value << 32) | self.regs[(kind, i)]
        return value

    def write(self, text, value):
        kind, lo, hi = self._reg(text)
        for i in range(lo, hi + 1):
            self.regs[(kind, i)] = value & MASK32
            value >>= 32

    def run(self, code):
        for line in str(code).splitlines():
            line = line.split("//")[0].strip()
            if not line:
                continue
            op, _, rest = line.partition(" ")
            args = [a.strip() for a in rest.split(",")]
            self.step(op, args)

    def step(self, op, a):
        r = self.read
        if op in ("s_mov_b32", "v_mov_b32"):
            self.write(a[0], r(a[1]))
        elif op in ("s_mul_i32", "v_mul_lo_u32"):
            self.write(a[0], r(a[1]) * r(a[2]))
        elif op in ("s_mul_hi_u32", "v_mul_hi_u32"):
            self.write(a[0], (r(a[1]) * r(a[2])) >> 32)
        elif op == "s_lshr_b64":
            value = r(a[1]) >> (r(a[2]) & 63)
            self.write(a[0], value)
            self.scc = int(value != 0)
        elif op == "v_lshrrev_b64":
            self.write(a[0], r(a[2]) >> (r(a[1]) & 63))
        elif op == "s_lshr_b32":
            value = r(a[1]) >> (r(a[2]) & 31)
            self.write(a[0], value)
            self.scc = int(value != 0)
        elif op == "v_lshrrev_b32":
            self.write(a[0], r(a[2]) >> (r(a[1]) & 31))
        elif op == "s_and_b32":
            value = r(a[1]) & r(a[2])
            self.write(a[0], value)
            self.scc = int(value != 0)
        elif op == "v_and_b32":
            self.write(a[0], r(a[1]) & r(a[2]))
        elif op == "s_sub_u32":
            self.scc = int(r(a[2]) > r(a[1]))
            self.write(a[0], r(a[1]) - r(a[2]))
        elif op == "v_sub_u32":
            self.write(a[0], r(a[1]) - r(a[2]))
        elif op == "s_add_u32":
            value = r(a[1]) + r(a[2])
            self.scc = int(value > MASK32)
            self.write(a[0], value)
        elif op == "v_add_u32":
            self.write(a[0], r(a[1]) + r(a[2]))
        elif op == "s_addc_u32":
            value = r(a[1]) + r(a[2]) + self.scc
            self.scc = int(value > MASK32)
            self.write(a[0], value)
        elif op == "s_cmp_lg_u32":
            self.scc = int(r(a[0]) != r(a[1]))
        else:
            raise AssertionError(f"interpreter does not model {op}")


def _dividends(divisor, rng):
    edges = {0, 1, divisor - 1, divisor, divisor + 1, MASK32, MASK32 - 1}
    for x in (1 << 24, 1 << 26, 1 << 31, 1 << 32):
        edges.update({x - 1, x, x + 1})
    # Multiples of the divisor next to the top of the range and next to 2^31, and the values
    # just below and above them: the quotient changes there.
    for top in ((MASK32 // divisor) * divisor, ((1 << 31) // divisor) * divisor):
        for k in range(4):
            base = top - k * divisor
            edges.update({base - 1, base, base + 1})
    edges.update(rng.getrandbits(32) for _ in range(16))
    return sorted(x for x in edges if 0 <= x <= MASK32)


_DIVISORS = sorted(
    {d for d in range(3, 1025) if d & (d - 1)}
    | {1023 * 1024, 65535, 65537, 1000003, 3 << 20, 0x7FFFFFFF}
)


def _emit(kind, divisor):
    tmp = ContinuousRegister(TMP, 3)
    if kind == "scalarStaticDivideAndRemainder":
        return scalarStaticDivideAndRemainder(QUOTIENT, REMAINDER, DIVIDEND, divisor, tmp, 1)
    if kind == "scalarStaticCeilDivide":
        return scalarStaticCeilDivide(sgpr(QUOTIENT), sgpr(DIVIDEND), divisor, tmp)
    if kind == "scalarStaticRemainder":
        return scalarStaticRemainder(QUOTIENT, REMAINDER, DIVIDEND, divisor, tmp)
    if kind == "vectorStaticDivideAndRemainder":
        return vectorStaticDivideAndRemainder(
            QUOTIENT, REMAINDER, DIVIDEND, divisor, ContinuousRegister(TMP, 2), True
        )
    if kind == "vectorStaticRemainder":
        return vectorStaticRemainder(
            QUOTIENT,
            REMAINDER,
            DIVIDEND,
            divisor,
            ContinuousRegister(TMP, 2),
            ContinuousRegister(MAGIC_SGPR, 1),
        )
    raise AssertionError(kind)


_KINDS = [
    "scalarStaticDivideAndRemainder",
    "scalarStaticCeilDivide",
    "scalarStaticRemainder",
    "vectorStaticDivideAndRemainder",
    "vectorStaticRemainder",
]


def _check(kind, divisor, dividend, lane):
    prefix = "v" if kind.startswith("vector") else "s"
    q, rem = divmod(dividend, divisor)
    if kind == "scalarStaticCeilDivide":
        return lane.read(f"s{QUOTIENT}") == q + (rem != 0)
    # Every other helper writes both the quotient and the remainder.
    return lane.read(f"{prefix}{QUOTIENT}") == q and lane.read(f"{prefix}{REMAINDER}") == rem


@pytest.mark.parametrize("kind", _KINDS)
def test_exact_for_every_32bit_dividend(kind):
    rng = random.Random(16672)
    failures = []
    for divisor in _DIVISORS:
        code = _emit(kind, divisor)
        prefix = "v" if kind.startswith("vector") else "s"
        for dividend in _dividends(divisor, rng):
            lane = Lane()
            lane.write(f"{prefix}{DIVIDEND}", dividend)
            lane.run(code)
            if not _check(kind, divisor, dividend, lane):
                failures.append((divisor, dividend))
            if lane.read(f"{prefix}{DIVIDEND}") != dividend:
                failures.append((divisor, dividend, "dividend clobbered"))
        if len(failures) > 20:
            break
    assert not failures, failures[:20]


def test_streamk_tile_count_for_n_2_pow_31():
    """The case from #16672: ceil(2^31 / 160) is 13421773, not 13421774."""
    lane = Lane()
    lane.write(f"s{DIVIDEND}", 1 << 31)
    lane.run(scalarStaticCeilDivide(sgpr(QUOTIENT), sgpr(DIVIDEND), 160, ContinuousRegister(TMP, 2)))
    assert lane.read(f"s{QUOTIENT}") == 13421773


def test_rounded_up_magic_keeps_instruction_count():
    """Divisors whose rounded-up multiplier is exact keep the mul_hi/mul/shift sequence."""
    code = str(scalarStaticDivideAndRemainder(QUOTIENT, REMAINDER, DIVIDEND, 160, ContinuousRegister(TMP, 2), 0))
    ops = [l.split()[0] for l in code.splitlines() if l.strip() and not l.strip().startswith("//")]
    assert ops == ["s_mul_hi_u32", "s_mul_i32", "s_lshr_b64", "s_mov_b32"]
