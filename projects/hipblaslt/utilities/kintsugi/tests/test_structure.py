# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A structure plan is checked, scored per exact row and never mistaken for a launch edit."""

import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest
from tensilelite.Kintsugi.parameters import tunable_parameters

from .. import structure
from ..schema import SchemaError, edit_id, validate_candidates
from .cases import candidates, edit, structural_predictions
from .cases import structure as planned

LEGAL = 4


def by_name(plan, name, slot=0):
    solution = next(item for item in plan["solutions"] if item["solution_index"] == slot)
    return next(item for item in solution["parameters"] if item["name"] == name)


def answer(proposal):
    """A scorer that reads the tile and the prefetch depth, answers a tie for the stagger and
    reads no other field."""
    if proposal["param"] == "MIWaveTile":
        return (100.0, 80.0) if proposal["exact_index"] == 0 else (100.0, 105.0)
    if proposal["param"] == "PrefetchGlobalRead":
        return (50.0, 55.5)
    if proposal["param"] == "StaggerU":
        return (20.0, 20.0)
    return "The model reads no field that this edit changes."


class Scorer:
    def predict(self, plan):
        return structural_predictions(plan, answer)


def test_plan_is_valid_and_summarized():
    plan = planned()
    structure.validate(plan)
    assert plan["schema"] == structure.SCHEMA
    assert len(list(structure.candidates(plan))) == 6
    assert structure.summary(plan) == (
        "2 kernels, 5 structural parameters, 6 candidate values: 4 legal (1 with re-derived "
        "companions, 1 leave the kernel binary unchanged), 2 refused; 0 with a forecast"
    )
    assert structure.forecasts(plan) == {}


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda plan: plan.update(schema="kintsugi.structure/2"), "expected kintsugi.structure/1"),
        (lambda plan: plan.pop("rows"), "missing field rows"),
        (lambda plan: plan.update(compute_units=0), "invalid compute_units"),
        (lambda plan: plan["source"].update(logic_format="json"), "unknown logic layout"),
        (lambda plan: plan["source"].update(structure_id_scheme="v2"), "structural ID scheme"),
        (lambda plan: plan["source"].update(logic_sha256="x"), "invalid logic_sha256"),
        (lambda plan: plan["parameters"][0].update(group="other"), "parameter group"),
        (lambda plan: plan["parameters"].append(plan["parameters"][0]), "duplicate structural"),
        (lambda plan: plan["rows"][1].update(exact_index=5), "file order"),
        (lambda plan: plan["solutions"][0].update(rows=[0, 1]), "do not select it"),
        (lambda plan: plan["solutions"][0].update(rows=[]), "do not select it"),
        (lambda plan: plan["solutions"].pop(1), "not planned"),
        (lambda plan: plan["solutions"].append(plan["solutions"][0]), "invalid solution_index"),
        (lambda plan: by_name(plan, "StaggerU").update(name="DepthU"), "unknown structural"),
        (lambda plan: by_name(plan, "StaggerU")["candidates"][0].update(to=8), "does not match"),
        (lambda plan: by_name(plan, "StaggerU").update(stored=4), "does not match"),
        (lambda plan: by_name(plan, "StaggerU")["candidates"][0].update(legal=1), "legality"),
        (
            lambda plan: by_name(plan, "StaggerU")["candidates"][0].update(reject_reasons=["no"]),
            "has no reject reason",
        ),
        (
            lambda plan: by_name(plan, "StaggerU")["candidates"][0].update(kernel_changed=None),
            "invalid kernel_changed",
        ),
        (
            lambda plan: by_name(plan, "StaggerU")["candidates"][0].update(changes={}),
            "changes its parameter",
        ),
        (
            lambda plan: by_name(plan, "StaggerU")["candidates"][0].update(closure={"A": [1, 2]}),
            "part of the changes",
        ),
        (
            lambda plan: by_name(plan, "MIWaveTile")["candidates"][1].update(reject_reasons=[]),
            "needs a reason",
        ),
        (
            lambda plan: by_name(plan, "MIWaveTile")["candidates"][1].update(changes={"A": [1, 2]}),
            "changes nothing",
        ),
        (
            lambda plan: by_name(plan, "MIWaveTile")["candidates"][1].update(lds=dict(used=-1)),
            "missing field limit",
        ),
        (
            lambda plan: by_name(plan, "MIWaveTile")["candidates"].append(
                by_name(plan, "MIWaveTile")["candidates"][0]
            ),
            "duplicate structural candidate",
        ),
        (lambda plan: plan.update(prediction_note=3), "invalid prediction_note"),
        (lambda plan: plan["solutions"][0].update(reason=3), "invalid reason"),
        (
            lambda plan: plan["solutions"][0]["parameters"].append(
                by_name(plan, "WorkGroupMappingXCCGroup")
            ),
            "lists a parameter twice",
        ),
        (
            lambda plan: by_name(plan, "StaggerU")["candidates"][0].update(removed=[""]),
            "invalid structural removed",
        ),
        (
            lambda plan: by_name(plan, "MIWaveTile")["candidates"][1].update(
                lds=dict(used=-1, limit=65536)
            ),
            "invalid LDS usage",
        ),
    ],
)
def test_plan_that_breaks_its_contract_is_refused(change, message):
    plan = planned()
    change(plan)
    with pytest.raises(SchemaError, match=message):
        structure.validate(plan)


def test_structural_parameter_is_never_a_launch_parameter():
    runtime = next(iter(tunable_parameters()))
    plan = planned()
    plan["parameters"][0]["name"] = runtime
    with pytest.raises(SchemaError, match="runtime-tunable, not structural"):
        structure.validate(plan)
    # The other way round, a run's plan cannot carry a structural edit to the overlay.
    proposal = edit(0)
    proposal.update(param="PrefetchLocalRead")
    proposal["id"] = edit_id(proposal, candidates()["source"])
    with pytest.raises(SchemaError, match="invalid edit parameter"):
        validate_candidates(candidates(proposal))


def test_scoring_plan_asks_once_per_legal_value_and_exact_row():
    plan = planned()
    request = structure.scoring_plan(plan)
    assert request["schema"] == structure.EDITS and request["compute_units"] == 32
    assert structure.scoring_plan(plan, 64)["compute_units"] == 64
    edits = request["edits"]
    assert len(edits) == LEGAL * 2 and len({item["id"] for item in edits}) == len(edits)
    assert {(item["param"], item["exact_index"]) for item in edits} == {
        (name, row)
        for name in ("MIWaveTile", "PrefetchGlobalRead", "PrefetchLocalRead", "StaggerU")
        for row in (0, 2)
    }
    first = edits[0]
    assert first == dict(
        id=edit_id(first, plan["source"]),
        tier="compile_time",
        exact_index=0,
        solution_index=0,
        solution_id="0uExample",
        problem=dict(m=16, n=64, batch=1, k=1024),
        param="MIWaveTile",
        legal=True,
        reject_reasons=[],
        state={"MIWaveTile": [1, 2], "MacroTile0": 32, "VectorWidthA": 1, "LdsNumBytes": 12288},
        removed=[],
        **{"from": [2, 2], "to": [1, 2]},
    )
    assert request == structure.scoring_plan(deepcopy(plan))


def test_forecasts_are_per_row_and_no_change_is_not_a_forecast():
    plan = structure.score(planned(), Scorer())
    structure.validate(plan)
    assert plan["predictions"]["compute_units"] == 32
    forecasts = structure.forecasts(plan)
    assert len(forecasts) == LEGAL

    tile = forecasts[by_name(plan, "MIWaveTile")["candidates"][0]["id"]]
    assert [entry["exact_index"] for entry in tile] == [0, 2]
    assert [entry["expected_backend"] for entry in tile] == ["formocast", "formocast"]
    assert [entry["expected_delta_pct"] for entry in tile] == pytest.approx([-20, 5])
    assert tile[0]["problem"] == dict(m=16, n=64, batch=1, k=1024) and tile[0]["detail"] is None
    summary = structure.summarize(tile)
    assert summary["expected_delta_pct"] == pytest.approx(-7.5)
    assert summary["expected_range_pct"] == pytest.approx([-20, 5])
    assert (summary["rows_scored"], summary["rows"]) == (2, 2)
    assert summary["expected_backend"] == "formocast" and summary["detail"] is None

    unread = forecasts[by_name(plan, "PrefetchLocalRead")["candidates"][0]["id"]]
    assert [entry["expected_backend"] for entry in unread] == [None, None]
    assert unread[0]["detail"] == "The model reads no field that this edit changes."
    assert structure.summarize(unread) == dict(
        expected_delta_pct=None,
        expected_range_pct=None,
        expected_backend=None,
        backends=[],
        rows_scored=0,
        rows=2,
        detail="The model reads no field that this edit changes.",
    )
    flat = forecasts[by_name(plan, "StaggerU")["candidates"][0]["id"]]
    assert flat[0]["expected_backend"] is None and flat[0]["detail"] == structure.INSENSITIVE
    assert flat[0]["backends"][0]["status"] == "ok"
    assert "2 with a forecast" in structure.summary(plan)
    assert structure.summarize([])["expected_delta_pct"] is None


def test_saved_forecasts_must_belong_to_the_plan():
    plan = structure.score(planned(), Scorer())
    other = deepcopy(plan)
    other["predictions"]["compute_units"] = 64
    with pytest.raises(SchemaError, match="another plan"):
        structure.validate(other)
    other = deepcopy(plan)
    by_name(other, "StaggerU")["candidates"][0]["kernel_changed"] = True
    structure.validate(other)
    by_name(other, "StaggerU")["candidates"][0]["changes"]["StaggerU"] = [32, 8]
    with pytest.raises(SchemaError, match="another plan"):
        structure.validate(other)
    other = deepcopy(plan)
    other["predictions"]["predictions"].pop()
    with pytest.raises(SchemaError, match="incomplete prediction coverage"):
        structure.validate(other)
    del other["predictions"]["compute_units"]
    with pytest.raises(SchemaError, match="missing field compute_units"):
        structure.validate(other)


def test_planning_reports_generator_failures_as_input_errors(monkeypatch, tmp_path, capsys):
    expected = planned()

    def plan_structure(path):
        print("replay noise")
        if path.name == "broken.yaml":
            raise SystemExit("LibraryIO exit")
        return deepcopy(expected)

    module = SimpleNamespace(plan_structure=plan_structure)
    monkeypatch.setitem(sys.modules, "tensilelite.Kintsugi", module)
    assert structure.plan(tmp_path / "logic.yaml") == expected
    assert capsys.readouterr().out == ""
    with pytest.raises(ValueError, match="broken.yaml: LibraryIO exit"):
        structure.plan(tmp_path / "broken.yaml")
    module.plan_structure = lambda path: dict(expected, schema="other")
    with pytest.raises(SchemaError, match="expected kintsugi.structure/1"):
        structure.plan(tmp_path / "logic.yaml")
    monkeypatch.setitem(sys.modules, "tensilelite.Kintsugi", SimpleNamespace())
    with pytest.raises(ValueError, match="requires the TensileLite generator"):
        structure.plan(tmp_path / "logic.yaml")
