# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""On-GPU checks of the tiled 2D ``use_boundary_tile_mask`` knob (gfx942, gfx950).

Each case launches the production tiled 2D spec twice through the factory, once
with the knob off (the default arm) and once with it on (the factory spec with
only that field, and the mask phase split the knob replaces, changed), torch-free
on ``rocke.runtime`` device arrays, against the FP64 numpy paged reference. Both
arms must be finite and meet the repo attention tolerance, so a knob-on run that
is merely equal to a broken knob-off run cannot pass. On an interior tile the
mask is ``select(true, s, -inf) == s`` and the reduction order is unchanged, so
the outputs are bitwise equal, except where the default arm is the mask phase
split (a different loop with the same arithmetic): there only the tolerance
holds. The cases cover causal, sliding window, sinks, bottom-right diagonal,
ragged batches, GQA and MHA in both dtypes, and on gfx950 the top-left, no-mask
and band cohorts.
"""

from __future__ import annotations

import kernels.common.attention_unified as au
import numpy as np
import pytest
from rocke.helpers import compile as compile_helpers
from rocke.numeric.compare import assert_within_tolerance
from rocke.tests.compiler_tools import require_hip_compiler
from rocke.tests.gpu import current_device_arch_in
from rocke.tests.lanes import skip_needing_arch

from . import _attention_paged_cases as paged_cases
from . import _boundary_tile_cases as bt
from ._attention_paged_cases import case_reference, make_inputs, run_case
from ._attention_tolerance import attention_tolerance

pytestmark = pytest.mark.gpu


@pytest.fixture(autouse=True)
def device_arch():
    return current_device_arch_in(
        ("gfx942", "gfx950"), "the tiled 2D boundary tile mask"
    )


def _launch_arm(monkeypatch, scenario, inputs, knob, arch, problem=None):
    """O of the production tiled 2D spec for ``arch`` with ``use_boundary_tile_mask``
    ``knob``, and the specs it launched (so an arm that did not build the spec
    asked for cannot pass)."""
    original = au._tiled_spec_from_problem
    built = []

    def with_knob(problem, arch, *, overrides=None):
        forced = {**(overrides or {}), "use_boundary_tile_mask": knob}
        if knob:
            forced[bt.SPLIT_FIELD[arch]] = False
        spec = original(problem, arch, overrides=forced)
        built.append(spec)
        return spec

    with monkeypatch.context() as patch:
        patch.setattr(au, "_tiled_spec_from_problem", with_knob)
        out = run_case(scenario, inputs, "2d", arch=arch, problem=problem)
    assert built, "the launch did not go through the factory spec"
    assert {s.use_boundary_tile_mask for s in built} == {knob}
    assert all(("btm" in s.kernel_name().split("_")) == knob for s in built)
    return out


def _params(arch):
    return [pytest.param(c, id=c.name) for c in bt.cases(arch)]


def _check(monkeypatch, case, arch):
    scenario = case.scenario
    inputs = make_inputs(scenario)
    off = _launch_arm(monkeypatch, scenario, inputs, False, arch)
    on = _launch_arm(monkeypatch, scenario, inputs, True, arch)
    ref = case_reference(scenario, inputs)
    tolerance = attention_tolerance(scenario.dtype)
    for label, out in (("off", off), ("on", on)):
        assert np.isfinite(out).all(), f"{label}: non-finite O"
        assert_within_tolerance(out, ref, tolerance, context=f"O knob {label}")
    if case.bitwise:
        np.testing.assert_array_equal(on, off, err_msg="the knob changed O")


@pytest.mark.parametrize("case", _params("gfx950"))
def test_gfx950_knob_on_matches_knob_off(monkeypatch, device_arch, case):
    if device_arch != "gfx950":
        skip_needing_arch(
            ("gfx950",), f"{case.name} is a gfx950 case; found {device_arch}"
        )
    if case.hipcc:
        # Production compiles this body through hipcc: so does the test.
        require_hip_compiler()
        problem = bt.scenario_problem(case.scenario)
        assert au._select_2d_compile_backend(problem, device_arch) == "hipcc"
        monkeypatch.setattr(paged_cases, "_COMPILE_BACKEND", "hipcc")
        compiled = []
        real = compile_helpers.compile_kernel_via_hip

        def via_hip(kernel, **kwargs):
            compiled.append(kernel.name)
            return real(kernel, **kwargs)

        monkeypatch.setattr(compile_helpers, "compile_kernel_via_hip", via_hip)
        _check(monkeypatch, case, device_arch)
        assert len(compiled) == 2, "an arm did not compile through hipcc"
        assert sum("btm" in name.split("_") for name in compiled) == 1
        return
    _check(monkeypatch, case, device_arch)


@pytest.mark.parametrize(
    "case", [pytest.param(c, id=c.name) for c in bt.production_cases()]
)
def test_gfx942_default_is_knob_on_and_matches_knob_off(monkeypatch, device_arch, case):
    """The factory spec as shipped, with no override, runs the knob on for every cell of
    the default-on table, and its output is the knob-off output bit for bit and within
    the reference tolerance."""
    if device_arch != "gfx942":
        skip_needing_arch(
            ("gfx942",), f"{case.name} is a gfx942 case; found {device_arch}"
        )
    scenario = case.scenario
    inputs = make_inputs(scenario)
    problem = bt.production_problem(scenario, inputs)
    original = au._tiled_spec_from_problem
    built = []

    def record(problem, arch, *, overrides=None):
        spec = original(problem, arch, overrides=overrides)
        built.append(spec)
        return spec

    with monkeypatch.context() as patch:
        patch.setattr(au, "_tiled_spec_from_problem", record)
        default = run_case(scenario, inputs, "2d", arch=device_arch, problem=problem)
    assert built, "the launch did not go through the factory spec"
    assert all(s.use_boundary_tile_mask for s in built), "the default is knob off"
    assert all("btm" in s.kernel_name().split("_") for s in built)
    off = _launch_arm(monkeypatch, scenario, inputs, False, device_arch, problem)
    tolerance = attention_tolerance(scenario.dtype)
    assert np.isfinite(default).all(), "non-finite O"
    assert_within_tolerance(
        default, case_reference(scenario, inputs), tolerance, context="O default"
    )
    np.testing.assert_array_equal(default, off, err_msg="the knob changed O")


@pytest.mark.parametrize("case", _params("gfx942"))
def test_gfx942_knob_on_matches_knob_off(monkeypatch, device_arch, case):
    if device_arch != "gfx942":
        skip_needing_arch(
            ("gfx942",), f"{case.name} is a gfx942 case; found {device_arch}"
        )
    _check(monkeypatch, case, device_arch)
