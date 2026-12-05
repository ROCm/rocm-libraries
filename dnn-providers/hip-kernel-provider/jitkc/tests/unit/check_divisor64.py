#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""std.index.divisor64's arithmetic, op for op in 64-bit wrapping integers, against exact division (no GPU).

The device self-test (tests/std/selftest/index64.jitkc, jitkc_test_std) checks the emitted code on edge values;
this checks the algorithm where a GPU run cannot reach: every divisor 1 .. 2^16 and the 2^12 divisors on each side
of every power of two up to 2^32, each against the edge dividends (0, 1, d - 1, d, d + 1, the multiples of d
around 2^31, 2^32 and 2^63, 2^63 - 1) and random 63-bit dividends.

  check_divisor64.py [--quick]
"""
import random
import sys

M64 = (1 << 64) - 1
M32 = (1 << 32) - 1


def setup(d):
    """divisor64(d): (m, l), as std/index.lua computes them."""
    l = 64 - (64 if d - 1 == 0 else 64 - (d - 1).bit_length())  # 64 - ctlz64(d - 1)
    a = ((1 << l) - d) & M64
    r0 = (a << 32) & M64
    qh = r0 // d
    r1 = ((r0 - qh * d) << 32) & M64
    ql = r1 // d
    return ((qh << 32) + ql + 1) & M64, l


def mulhi64(a, b):
    """The four-product high half, with the same wrapping adds as std/index.lua."""
    al, ah, bl, bh = a & M32, a >> 32, b & M32, b >> 32
    t = (al * bl) & M64
    u = (ah * bl + (t >> 32)) & M64
    v = (al * bh + (u & M32)) & M64
    return (ah * bh + (u >> 32) + (v >> 32)) & M64


def divide(m, l, x):
    return ((mulhi64(m, x) + x) & M64) >> l


def main():
    quick = "--quick" in sys.argv
    rng = random.Random(7)
    divisors = set(range(1, (1 << 12 if quick else 1 << 16) + 1))
    for k in range(1, 33):
        for o in range(-(1 << (6 if quick else 12)), (1 << (6 if quick else 12)) + 1):
            d = (1 << k) + o
            if 1 <= d < (1 << 32):
                divisors.add(d)
    divisors.update(rng.randrange(1, 1 << 32) for _ in range(20000))
    top = (1 << 63) - 1
    checked = bad = 0
    for d in sorted(divisors):
        m, l = setup(d)
        xs = {0, 1, d - 1, d, d + 1, top, top - 1, 1 << 62}
        for edge in ((1 << 31), (1 << 32), top):
            q = edge // d
            xs.update(
                v for v in (q * d - 1, q * d, q * d + d - 1, q * d + d) if 0 <= v <= top
            )
        xs.update(rng.randrange(0, top + 1) for _ in range(4))
        for x in xs:
            checked += 1
            if divide(m, l, x) != x // d:
                bad += 1
                if bad <= 10:
                    print(
                        "FAIL d=%d x=%d: %d, want %d" % (d, x, divide(m, l, x), x // d)
                    )
    print(
        "%s divisor64: %d divisors, %d (divisor, dividend) pairs, %d wrong"
        % ("PASS" if bad == 0 else "FAIL", len(divisors), checked, bad)
    )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
