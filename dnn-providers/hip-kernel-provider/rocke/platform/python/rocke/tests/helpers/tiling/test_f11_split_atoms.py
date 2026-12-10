# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Atoms split out of `OnlineSoftmax` (AICK-3607, F11 step 3): `fastmath.Exp2` and `reduce.WaveAll`."""

from __future__ import annotations

import pytest

from rocke.tiling.fastmath import Exp2
from rocke.tiling.reduce import WaveAll


class Rec:
    """A builder that records each op as `(name, args)` and returns the record index."""

    def __init__(self):
        self.ops = []

    def __getattr__(self, name):
        def op(*args):
            self.ops.append((name, args))
            return len(self.ops) - 1

        return op


def test_exp2_fast_emits_one_native_exp():
    b = Rec()
    Exp2("fast")(b, "x")
    assert b.ops == [("exp2_fast", ("x",))]


def test_exp2_exact_emits_the_guarded_exp():
    b = Rec()
    Exp2("exact")(b, "x")
    assert b.ops == [("exp2", ("x",))]


def test_exp2_refuses_an_unknown_mode():
    with pytest.raises(ValueError, match="mode"):
        Exp2("approx")


def test_wave_all_is_one_ballot_of_the_predicate():
    b = Rec()
    out = WaveAll()(b, "p")
    names = [n for n, _ in b.ops]
    assert names == [
        "const_i32",
        "const_i32",
        "select",
        "wave_all",
        "const_i32",
        "cmp_ne",
    ]
    assert b.ops[2][1] == ("p", 0, 1)
    assert b.ops[3][1] == (2,)
    assert out == len(b.ops) - 1
