# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from dataclasses import replace

import pytest
from tensilelite.Kintsugi import parameters

from .. import schema
from ..queue import prioritize, queued_edits, validate_report
from ..schema import SchemaError, report_digest
from .cases import DIRECTIONAL, NON_DIRECTIONAL, candidates, edit, predictions


def ordered(*edits, **options):
    plan = candidates(*edits)
    return prioritize(plan, predictions(plan), **options)


def test_runtime_range_comes_from_the_parameter_table(monkeypatch):
    parameter = replace(DIRECTIONAL, name="Stride", minimum=3, maximum=7, neutral=4, alternative=5)
    monkeypatch.setattr(parameters, "tunable_parameters", lambda: {parameter.name: parameter})
    monkeypatch.setattr(schema, "tunable_parameters", parameters.tunable_parameters)
    removal = edit(1, parameter=parameter)
    addition = edit(2, parameter=parameter, before=4, after=7)
    rejected = edit(3, parameter=parameter, after=2)
    report = ordered(addition, rejected, removal)
    assert queued_edits(report) == [removal]
    rows = report["candidates"]
    assert rows[0]["excluded"] and rows[1]["excluded"]
    assert rows[2]["excluded"] is None
    report = ordered(addition, rejected, removal, include_additions=True)
    assert queued_edits(report) == [removal, addition]


def test_priority_is_independent_of_input_order():
    tied = [edit(1), edit(2)]
    large_setting = edit(3, before=4, rows=1)
    small_problem = edit(4, rows=1)
    change = edit(5, parameter=NON_DIRECTIONAL)
    rows = [*tied, large_setting, small_problem, change]
    expected = [
        small_problem["id"],
        *sorted(row["id"] for row in tied),
        large_setting["id"],
        change["id"],
    ]
    assert ordered(*rows)["queue"] == ordered(*reversed(rows))["queue"] == expected
    report = ordered(*rows, limit=2)
    assert report["queue"] == expected[:2]
    assert len(report["candidates"]) == len(rows)


def test_rejected_and_non_runtime_edits_stay_visible():
    report = ordered(
        edit(0, legal=False),
        edit(1, reject_reasons=["incompatible launch"]),
        edit(2, runtime_expressible=False),
    )
    assert not report["queue"]
    assert all(row["excluded"] and row["predictions"] for row in report["candidates"])


def test_prediction_sign_and_missing_forecasts_are_not_gates():
    plan = candidates(edit())
    result = predictions(plan)
    projection = result["predictions"][0]
    projection.update(edit_us=10, predicted_delta_pct=0)
    result["backends"]["formocast"] = dict(kind="simulation")
    result["provenance"]["requested_backends"].append("formocast")
    simulation = dict(
        projection, backend="formocast", status="unsupported", predicted_delta_pct=None
    )
    result["predictions"].append(simulation)
    report = prioritize(plan, result)
    row = report["candidates"][0]
    assert row["expected_backend"] is row["expected_delta_pct"] is None
    assert report["queue"] == [plan["edits"][0]["id"]]
    projection.update(edit_us=5, predicted_delta_pct=-50)
    simulation.update(status="ok", edit_us=12, predicted_delta_pct=20)
    result["predictions"].reverse()
    preferred = prioritize(plan, result)
    assert preferred["queue"] == report["queue"]
    assert preferred["candidates"][0]["expected_backend"] == "formocast"
    assert preferred["candidates"][0]["expected_delta_pct"] == 20


def test_replay_checks_more_than_the_report_checksum():
    report = ordered(edit(1), edit(2))
    report["report_sha256"] = report_digest(report)
    validate_report(report)
    report["queue"].reverse()
    with pytest.raises(SchemaError, match="checksum"):
        validate_report(report)
    report["report_sha256"] = report_digest(report)
    with pytest.raises(SchemaError, match="queue"):
        validate_report(report)
    report["queue"].reverse()
    report["candidates"][0]["edit"]["kernel_name"] = "substitute"
    report["report_sha256"] = report_digest(report)
    with pytest.raises(SchemaError, match="another plan"):
        validate_report(report)


def test_selection_replaces_the_default_queue():
    removal, addition, change = (
        edit(1),
        edit(2, before=1, after=2),
        edit(3, parameter=NON_DIRECTIONAL),
    )
    names = [f"2:{DIRECTIONAL.name}", f"3:{NON_DIRECTIONAL.name}"]
    report = ordered(removal, addition, change, selection=names)
    assert report["selection"] == names
    assert queued_edits(report) == [change, addition]
    assert [row["excluded"] for row in report["candidates"]] == ["not selected", None, None]
    assert ordered(removal, addition, change, selection=names, limit=1)["queue"] == [change["id"]]
    assert "selection" not in ordered(removal, addition, change)
    report["report_sha256"] = report_digest(report)
    validate_report(report)
    report["selection"] = names[:1]
    report["report_sha256"] = report_digest(report)
    with pytest.raises(SchemaError, match="inconsistent"):
        validate_report(report)
    for selection, reason in (
        ([], "sorted list"),
        (list(reversed(names)), "sorted list"),
        ([names[0], names[0]], "sorted list"),
        ([f"9:{DIRECTIONAL.name}"], "no planned edit matches"),
        ([f"4:{DIRECTIONAL.name}"], "cannot be measured: illegal"),
        ([f"5:{DIRECTIONAL.name}"], "cannot be measured: not a runtime bench edit"),
    ):
        with pytest.raises(SchemaError, match=reason):
            ordered(
                removal,
                edit(4, legal=False),
                edit(5, runtime_expressible=False),
                selection=selection,
            )
