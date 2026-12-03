# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The cf32 / f32 planners refuse bad input up front with a ValueError.

A fractional extent used to be truncated by ``int()`` (a plan for another
problem), and a recipe without a body set on a "cost" rule target escaped as a
``KeyError`` from the route table. No device needed.
"""

from __future__ import annotations

import numpy as np
import pytest

from rocke.dispatch.gemm.cf32 import plan_cf32_gemm, plan_f32_gemm

PLANNERS = (plan_f32_gemm, plan_cf32_gemm)


@pytest.mark.parametrize("plan", PLANNERS, ids=lambda f: f.__name__)
@pytest.mark.parametrize(
    "mnk, message",
    [
        ((256.5, 256, 256), r"M=256\.5, expected an int"),
        ((256, 256.0, 256), r"N=256\.0, expected an int"),
        ((256, 256, True), r"K=True, expected an int"),
        (("256", 256, 256), r"M='256', expected an int"),
    ],
)
def test_planner_refuses_non_integer_extents(plan, mnk, message):
    with pytest.raises(ValueError, match=message):
        plan(*mnk, arch="gfx950")


@pytest.mark.parametrize("plan", PLANNERS, ids=lambda f: f.__name__)
def test_planner_takes_numpy_integer_extents(plan):
    a = plan(np.int64(256), np.int32(256), np.int64(256), arch="gfx950")
    b = plan(256, 256, 256, arch="gfx950")
    assert (a.body, a.grid, a.M, a.N, a.K) == (b.body, b.grid, b.M, b.N, b.K)


@pytest.mark.parametrize("plan", PLANNERS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("arch", ("gfx950", "gfx942"))
def test_planner_refuses_an_unknown_recipe(plan, arch):
    with pytest.raises(ValueError, match=r"recipe='x7', expected one of"):
        plan(256, 256, 256, arch=arch, recipe="x7")


@pytest.mark.parametrize("plan", PLANNERS, ids=lambda f: f.__name__)
def test_planner_refuses_a_recipe_without_a_body_set(plan):
    # gfx942 has body sets for the split recipes only, not for "cvt"
    with pytest.raises(ValueError, match=r"recipe='cvt', expected one of .* on gfx942"):
        plan(256, 256, 256, arch="gfx942", recipe="cvt")
    assert plan(256, 256, 256, arch="gfx950", recipe="cvt").body


@pytest.mark.parametrize("plan", PLANNERS, ids=lambda f: f.__name__)
def test_planner_refuses_an_unknown_epi(plan):
    with pytest.raises(ValueError, match=r"epi='scale', expected one of"):
        plan(256, 256, 256, arch="gfx950", epi="scale")
