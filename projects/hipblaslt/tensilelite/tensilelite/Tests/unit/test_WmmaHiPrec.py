# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""WmmaHiPrec FlipNegate and DoubleStep.

FlipNegate negates C on every WMMA and flips one operand on every other K step, so the accumulator
holds +S or -S along the K chain. Every step XORs the operand with the mask in sgprHiPrecParity and
then toggles it; one coin per wave seeds the mask. After the loop an accumulator is negated exactly
when the mask is 0. These tests replay that bookkeeping with exact fractions for both coins and
every chain length.
"""
from fractions import Fraction
import random

import pytest

from tensilelite.Common.ValidParameters import validParameters
from tensilelite.KernelWriterAssembly import KernelWriterAssembly
from tensilelite.SolutionStructs.Naming import getKernelNameMin, getSolutionNameFull, getSolutionNameMin

FLIP = 0x80808080


def test_values_registered():
  assert validParameters["WmmaHiPrec"] == [0, "FlipNegate", "DoubleStep"]


@pytest.mark.parametrize("name", [getKernelNameMin, getSolutionNameMin, getSolutionNameFull])
def test_bf16_default_keeps_stock_name(name):
  state = dict(ProblemType=dict(DataType=7, DestDataType=7, ComputeDataType=0,
                                HighPrecisionAccumulate=True, GroupedGemm=False),
               GlobalSplitU=1, WorkGroupMappingXCC=1, UseCustomMainLoopSchedule=False,
               SpaceFillingAlgo=[])
  stock = name(state, False)
  assert "BBS" in stock
  assert name(dict(state, WmmaHiPrec=0), False) == stock


@pytest.mark.parametrize("value", [0, "FlipNegate", "DoubleStep"])
def test_a_kernel_uses_one_value(value):
  kw = KernelWriterAssembly.__new__(KernelWriterAssembly)
  assert kw._hiPrecFlipNegate({"WmmaHiPrec": value}) == (value == "FlipNegate")
  assert kw._hiPrecDoubleStep({"WmmaHiPrec": value}) == (value == "DoubleStep")


# ---- DoubleStep ---------------------------------------------------------------------------------

def _roundDown(x, bits):
  """x rounded toward -infinity to `bits` significant bits."""
  if x == 0:
    return x
  e = abs(x).numerator.bit_length() - abs(x).denominator.bit_length()
  ulp = Fraction(2) ** (e - bits)
  return (x // ulp) * ulp


def _doubleStep(products, rnd=lambda x: x):
  """Per K step: C = P - C, then (operand negated) C = -P - C; finally C * -1/2."""
  c = Fraction(0)
  for p in products:
    c = rnd(p - c)
    c = rnd(-p - c)
  return c * Fraction(-1, 2)


def test_doublestep_is_exact_without_rounding():
  rng = random.Random(10)
  for n in range(1, 12):
    products = [Fraction(rng.randint(-64, 64), 8) for _ in range(n)]
    assert _doubleStep(products) == sum(products)


def test_doublestep_cancels_one_sided_rounding():
  """With every WMMA rounding toward -inf, the plain sum ends up too low; DoubleStep's two
  roundings per step land on accumulators of opposite sign and cancel on average."""
  rng = random.Random(11)
  bits = 10
  errPlain, errDouble = Fraction(0), Fraction(0)
  for _ in range(200):
    products = [Fraction(rng.randint(-256, 768), 256) for _ in range(48)]
    exact = sum(products)
    c = Fraction(0)
    for p in products:
      c = _roundDown(c + p, bits)
    errPlain += c - exact
    errDouble += _doubleStep(products, lambda x: _roundDown(x, bits)) - exact
  assert errPlain < 0
  assert abs(errDouble) * 8 < abs(errPlain)


# ---- FlipNegate ---------------------------------------------------------------------------------

def _flipNegate(coin, products):
  """Run one wave's step bookkeeping; return (accumulator, final sgprHiPrecParity)."""
  mask = coin * FLIP
  acc = Fraction(0)
  for p in products:
    acc = (-p if mask else p) - acc  # neg_lo:[0,0,1]
    mask ^= FLIP
  return acc, mask


@pytest.mark.parametrize("coin", [0, 1])
@pytest.mark.parametrize("n", range(1, 10))
def test_flipnegate_restores_the_sum(coin, n):
  rng = random.Random(100 * n + coin)
  products = [Fraction(rng.randint(-99, 99), rng.randint(1, 9)) for _ in range(n)]
  acc, mask = _flipNegate(coin, products)
  assert (-acc if mask == 0 else acc) == sum(products)  # wmmaHiPrecUnsign
  assert acc == -_flipNegate(1 - coin, products)[0]


@pytest.mark.parametrize("coin", [0, 1])
def test_flipnegate_sign_alternates_along_k(coin):
  signs = [1 if _flipNegate(coin, [Fraction(1)] * n)[0] > 0 else -1 for n in range(1, 9)]
  assert signs[0] == (-1 if coin else 1)
  assert all(a == -b for a, b in zip(signs, signs[1:]))
