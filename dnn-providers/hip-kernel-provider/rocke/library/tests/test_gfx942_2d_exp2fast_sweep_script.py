# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The gfx942 2D ``use_exp2_fast`` sweep script builds its arms on the shipped tree.

``exp2_fast_2d_ab.py`` regenerates ``_GFX942_2D_EXP2_FAST_BODIES``. The factory now
turns the knob on by default for the adopted bodies, so the script has to build both
of its arms explicitly and read a shape's body from the knob-off spec; a script that
took the factory spec as the knob-off arm would stop at its first adopted shape. This
host-only test runs the script's shape lists and arm construction (no GPU, no
compile) so that cannot go unnoticed.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
from pathlib import Path

import kernels.common.attention_unified as au
import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "builders"
    / "gfx942"
    / "attention"
    / "prefill"
    / "exp2_fast_2d_ab.py"
)
_ARCH = "gfx942"


@pytest.fixture(scope="module")
def sweep():
    spec = importlib.util.spec_from_file_location("exp2_fast_2d_ab", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def _pin_arch(monkeypatch):
    monkeypatch.setattr(au, "_RESOLVED_ATTENTION_ARCH", _ARCH)


@pytest.fixture(scope="module")
def lists(sweep):
    # The script pins the resolved arch itself; the context restores it afterwards.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(au, "_RESOLVED_ATTENTION_ARCH", _ARCH)
        return {name: sweep.build_shapes(name)[0] for name in sweep.SHAPE_LISTS}


def test_every_shape_gets_a_knob_off_and_a_knob_on_arm(sweep, lists):
    for name, shapes in lists.items():
        assert shapes, name
        for sh in shapes:
            problem = sweep.make_problem(au, sh, sweep.NUM_CUS_EXPECTED)
            arm_a, arm_b = sweep.arm_specs(au, problem)
            assert not arm_a.use_exp2_fast and arm_b.use_exp2_fast, sh["id"]
            # The boundary-tile-mask default is a separate knob and is held equal in
            # both arms, so the arms' names differ by the e2f token alone.
            assert (
                dataclasses.replace(arm_b, use_exp2_fast=False).kernel_name()
                == arm_a.kernel_name()
            ), sh["id"]
            assert arm_b.kernel_name() != arm_a.kernel_name(), sh["id"]
            # The cohort comes from the knob-off arm, so an adopted body and its
            # unadopted group sizes land in one cohort.
            assert "e2f" not in sh["body"].split("_"), sh["id"]
            assert "e2f" not in sh["kernel"].split("_"), sh["id"]
            assert sh["kernel"] == arm_a.kernel_name(), sh["id"]
            assert au._gfx942_2d_spec_body(arm_a) == au._gfx942_2d_body(
                problem, _ARCH
            ), sh["id"]


def test_the_extra2_list_is_the_bf16_head_size_128_refinement(sweep, lists):
    shapes = lists["extra2"]
    assert len(shapes) == len(sweep._EXTRA2)
    assert {(sh["dtype"], sh["d"]) for sh in shapes} == {("bf16", 128)}
    assert {sh["bs"] for sh in shapes} == {16, 64}


def _parse(sweep, *argv):
    return sweep.build_parser().parse_args(list(argv))


def test_the_lists_reach_every_adopted_body(sweep, lists):
    """The union of the lists is what the table was decided over: every adopted body
    has a shape that the documented ``run`` (its default ``--stages``) times, so a
    regeneration re-measures all of them."""
    stages = _parse(
        sweep, "run", "--shapes", "s", "--cache", "c", "--out", "o", "--attempt", "0"
    ).stages
    reached = {
        au._gfx942_2d_body(sweep.make_problem(au, sh, sweep.NUM_CUS_EXPECTED), _ARCH)
        for shapes in lists.values()
        for sh in shapes
        if sh["stage"] in stages
    }
    assert set(au._GFX942_2D_EXP2_FAST_BODIES) <= reached


def _isa_row(scratch_on=0, **raw_on):
    def res(scratch, raw):
        return {"scratch": scratch, "raw": raw}

    return {"A": {"res": res(0, {})}, "B": {"res": res(scratch_on, raw_on)}}


@pytest.mark.parametrize(
    "grown",
    [
        {"scratch_on": 64},
        {"vgpr_spill_count": 2},
    ],
)
def test_spill_growth_disqualifies_the_fine_body_of_the_shape(sweep, tmp_path, grown):
    shapes = {
        "s1": {"body_fine": "b64|x", "body": "x"},
        "s2": {"body_fine": "b16|x", "body": "x"},
    }
    path = tmp_path / "isa.json"
    path.write_text(json.dumps({"s1": _isa_row(**grown), "s2": _isa_row()}))
    disq = sweep.spill_growth([str(path)], shapes)
    assert set(disq["body_fine"]) == {"b64|x"}
    assert set(disq["cohort"]) == {"x"}


def test_sgpr_spill_lanes_alone_do_not_disqualify_a_body(sweep, tmp_path):
    """An SGPR spilled to a VGPR lane costs no scratch and no VGPR spill; the rule
    counts memory spills only."""
    shapes = {"s1": {"body_fine": "b64|x", "body": "x"}}
    path = tmp_path / "isa.json"
    path.write_text(json.dumps({"s1": _isa_row(sgpr_spill_count=3)}))
    disq = sweep.spill_growth([str(path)], shapes)
    assert disq == {"body_fine": {}, "cohort": {}}


def test_isa_files_of_every_list_are_merged_and_all_pairs_are_selectable(
    sweep, tmp_path
):
    shapes = {
        "s1": {"body_fine": "b64|x", "body": "x"},
        "s2": {"body_fine": "b16|y", "body": "y"},
    }
    paths = []
    for name, row in (("a", _isa_row()), ("b", _isa_row(vgpr_spill_count=1))):
        p = tmp_path / f"isa_{name}.json"
        p.write_text(json.dumps({"s1" if name == "a" else "s2": row}))
        paths.append(str(p))
    assert set(sweep.spill_growth(paths, shapes)["body_fine"]) == {"b16|y"}
    args = _parse(sweep, "isa", "--out", "o", "--json-out", "j", "--all")
    assert args.all and args.ids == []
    args = _parse(sweep, "analyze", "--dir", "d", "--out", "o", "--shapes", "s1", "s2")
    assert args.isa is None
