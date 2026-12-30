# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Saved reports, structure plans and receipts become evidence without loss and mint no witness."""

import base64
import json
import re
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from tensilelite.Kintsugi.space import evidence as records
from tensilelite.Kintsugi.space.schema import (
    identity,
    pack_integers,
    row_index,
    row_key,
    untyped,
    validate,
    witness_ids,
)

from .. import bench_runner
from .. import structure as plans
from ..queue import prioritize
from ..schema import SchemaError, edit_id, encode, report_digest, sha256
from ..space import collect, imports, reader
from ..space_html import DESCRIPTION, page_payload
from ..structure import candidate_id
from . import cases
from .space_cases import FIXTURE, activated, kintsugi, requires_generator

EXAMPLE = Path(__file__).with_name("fixtures") / "viz" / "example.json"


@pytest.fixture(scope="module")
def document(tmp_path_factory):
    requires_generator()
    return activated(FIXTURE, tmp_path_factory.mktemp("evidence"))


@pytest.fixture(scope="module")
def answered():
    """The oracle's move and why records for the fixture's first kernel, asked in this run.

    A witness identifier holds a hash of the generator's sources, so a query joins only a
    document that the same sources derived."""
    requires_generator()
    from tensilelite.Kintsugi.tests.space_cases import oracle_queries

    return oracle_queries()


@pytest.fixture
def queries(answered):
    """A copy of ``answered`` for one test, so a record that a test changes stays its own."""
    return deepcopy(answered)


@pytest.fixture(scope="module")
def report():
    return json.loads(EXAMPLE.read_bytes())


def matching(document, report):
    """The fixture's witnesses as the logic file the example report was planned from.

    The example names a synthetic logic file with two kernels and two exact rows, row 0 of
    slot 0 and row 1 of slot 1, like the fixture's. Its digest, architecture and the
    problem sizes of its rows are written into the section, so every part of a fact's
    identity agrees. Nothing binds merely because a check was left out.
    """
    renamed = deepcopy(document)
    section = renamed["witnesses"][0]
    section["source"]["logic_sha256"] = report["source"]["logic_sha256"]
    context = section["context"]
    context["arch"] = report["arch"]
    # A file of that architecture has its own context, and so its own witness identifiers.
    fields = {key: value for key, value in context.items() if key not in ("id", "target")}
    context["id"] = identity("context", fields)
    sizes = {}
    for row in report["candidates"]:
        edit = row["edit"]
        problem = edit["problem"]
        sizes[edit["exact_index"]] = [problem[name] for name in imports.KEY_DIMENSIONS]
    assert sorted(sizes) == [0, 1]
    columns = zip(*(sizes[row] for row in sorted(sizes)))
    section["rows"]["sizes"] = [base64.b64encode(pack_integers(c)).decode() for c in columns]
    section["ids"] = witness_ids(section)
    validate(renamed)
    index = row_index(section)
    assert index["slot"] == [0, 1]
    assert [row_key(index, row) for row in (0, 1)] == [sizes[0], sizes[1]]
    return renamed


def resealed(report):
    """The report with its checksum recomputed, so that a changed report passes the checksum
    check and reaches the check a test is about."""
    report["report_sha256"] = report_digest(report)
    return report


@pytest.fixture
def unchecked(monkeypatch):
    """Bind a hand-changed report without its replay, which a changed plan fails.

    The binding is what such a test is about; ``test_a_changed_report_is_refused`` shows
    the real check refuses the same reports.
    """
    monkeypatch.setattr(imports, "check_report", lambda report: None)


def by_kind(document, kind):
    return [item for item in document["evidence"] if item["kind"] == kind]


def test_the_example_report_imports_without_loss(document, report):
    space = matching(document, report)
    before = records.frozen(space)
    attached = imports.import_all(space, reports=[(report, "r" * 64)])
    validate(attached)
    assert records.frozen(attached) == before  # catalog, witnesses and queries are untouched
    # Measurements from the fixture verifier are previews, never runtime.
    assert records.summary(attached)["kinds"] == {
        "alias": 4,
        "forecast": 4,
        "measurement": 3,
        "move": 3,
        "refusal": 1,
    }
    for item in by_kind(attached, "measurement"):
        assert item["payload"]["preview"] is True and "preview" in item["payload"]["detail"]
        assert item["subject"]["base"]["device"] is None
    # Every candidate and measurement comes back from the evidence alone, in order.
    facts = imports.report_facts(attached)
    assert facts == {
        "candidates": report["candidates"],
        "measurements": report["measurements"],
        "unresolved": report["unresolved"],
    }
    # A legal edit is a launch move of its stored kernel, with its changes kept whole.
    for item in by_kind(attached, "move"):
        edit = item["payload"]["change"]
        assert edit["legal"] and item["subject"]["mode"] == "launch"
        assert item["subject"]["result"] == item["subject"]["base"]
        # A launch move changes one exact row's launch, so it names that row.
        assert item["subject"]["row"] == edit["exact_index"]
        assert item["payload"]["changes"] == edit["derived_changes"]
        assert item["subject"]["pins"] == {"launch/" + edit["param"]: edit["to"]}
        assert item["payload"]["realization"] == ["launch_override"]
        recipe = item["payload"]["recipe"]
        assert recipe["realization"] == ["launch_override"]
        assert recipe["arguments"][-1] == f"--edit {edit['exact_index']}:{edit['param']}"
        assert recipe["operations"] == [
            {"op": "launch", "key": edit["param"], "value": edit["to"], "row": edit["exact_index"]}
        ]
        assert f"{edit['exact_index']}:{edit['param']}" in recipe["commands"][0]["shell"]
    # The one refused edit is a refusal with the generator's reasons, unchanged.
    (refusal,) = by_kind(attached, "refusal")
    (illegal,) = [row["edit"] for row in report["candidates"] if not row["edit"]["legal"]]
    assert refusal["payload"]["reasons"] == illegal["reject_reasons"]
    assert refusal["subject"]["row"] == illegal["exact_index"]
    # Every measurement sits on the comparison of its edit, stored launch against edited.
    moves = {item["payload"]["change"]["id"]: item for item in by_kind(attached, "move")}
    for item in by_kind(attached, "measurement"):
        saved = item["payload"]["measurement"]
        subject = item["subject"]
        edit = moves[saved["edit_id"]]["payload"]["change"]
        # Both launches are resolved, the stored value and the edited one.
        assert subject["base"]["launch"] == {"launch/" + edit["param"]: edit["from"]}
        assert subject["trial"]["launch"] == {"launch/" + edit["param"]: edit["to"]}
        assert subject["base"]["row"] == subject["trial"]["row"] == edit["exact_index"]
        problem = [edit["problem"][name] for name in imports.KEY_DIMENSIONS]
        assert subject["base"]["key"] == subject["trial"]["key"] == problem
        assert subject["base"]["witness"] == subject["trial"]["witness"]
        assert untyped(item["payload"]["base_us"]) == saved["baseline_median_us"]
        assert untyped(item["payload"]["trial_us"]) == saved["edited_median_us"]
    # Saved predictions become forecasts; only an ok one is a number.
    texts = sorted(records.forecast_text(item["payload"]) for item in by_kind(attached, "forecast"))
    expected = []
    for row in report["candidates"]:
        for prediction in row["predictions"]:
            delta = prediction["predicted_delta_pct"]
            expected.append(
                f"{delta:+.2f}%" if prediction["status"] == "ok" else prediction["detail"]
            )
    assert texts == sorted(expected)


def test_legacy_identifiers_resolve_both_ways(document, report):
    attached = imports.import_all(matching(document, report), reports=[(report, None)])
    saved = {row["edit"]["id"]: row["edit"] for row in report["candidates"]}
    found = imports.aliases(attached)
    assert {legacy for _, legacy in found} == set(saved)
    for (scheme, legacy), (subject, alias) in found.items():
        assert scheme == imports.ROW_SCHEME
        assert imports.resolve(attached, scheme, legacy) == subject
        # The subject gives the legacy identifier back, by the planner's own rule.
        assert (
            imports.legacy_id(attached, subject, scheme, row=alias["row"], before=alias["before"])
            == legacy
        )
        assert edit_id(saved[legacy], report["source"]) == legacy
    assert imports.resolve(attached, imports.ROW_SCHEME, "0" * 64) is None


def test_a_changed_report_is_refused(document, report):
    shifted = deepcopy(report)
    shifted["candidates"][0]["edit"]["exact_index"] = 1
    with pytest.raises(SchemaError, match="edit ID does not match canonical edit"):
        imports.import_report(matching(document, report), resealed(shifted))
    with pytest.raises(SchemaError, match="checksum"):
        imports.import_report(matching(document, report), dict(report, compute_units=304))


def test_a_report_of_another_logic_file_is_kept_unbound(document, report, unchecked):
    attached = imports.import_all(document, reports=[(report, None)])
    validate(attached)
    assert attached["witnesses"] is document["witnesses"]  # no witness is minted
    assert records.summary(attached)["kinds"] == {"unbound": 7}
    assert {item["payload"]["reason"] for item in imports.unbound(attached)} == {
        "no witness section holds this logic file",
        "the measured edit is not bound to a stored witness",
    }
    facts = imports.report_facts(attached)
    assert facts == {
        "candidates": report["candidates"],
        "measurements": report["measurements"],
        "unresolved": report["unresolved"],
    }
    # A row that selects another kernel binds nothing either.
    shifted = deepcopy(report)
    shifted["candidates"][0]["edit"]["exact_index"] = 1
    found = imports.import_report(matching(document, report), resealed(shifted))
    reasons = {item["payload"]["reason"] for item in found if item["kind"] == "unbound"}
    # Its measurement then has no comparison to sit on, and is kept unbound as well.
    assert reasons == {
        "exact row 1 does not select slot 0",
        "the measured edit is not bound to a stored witness",
    }
    # Nor does a slot or an exact row the file does not hold.
    for name, reason in (
        ("solution_index", "the logic file has no slot 7"),
        ("exact_index", "the logic file has no exact row 7"),
    ):
        shifted = deepcopy(report)
        shifted["candidates"][0]["edit"][name] = 7
        found = imports.import_report(matching(document, report), resealed(shifted))
        reasons = {item["payload"]["reason"] for item in found if item["kind"] == "unbound"}
        assert reasons == {reason, "the measured edit is not bound to a stored witness"}


@pytest.mark.parametrize(
    "change, reason",
    [
        (lambda section: section["context"].update(arch="gfx950"), "no witness section holds"),
        (lambda section: section["context"].update(cu_count=80), "CUs, the witnesses 80"),
        (
            lambda section: section["source"].update(companions=[{"path": "x"}]),
            "companion files",
        ),
        (
            lambda section: section["rows"].update(
                sizes=[section["rows"]["sizes"][1], *section["rows"]["sizes"][1:]]
            ),
            "is not the problem 256x512x1x4096",
        ),
        # A row index the reader could not decide selects no kernel.
        (
            lambda section: section["rows"].update(state="indeterminate", cause="IndexOrder"),
            "the row index of the logic file is indeterminate",
        ),
    ],
)
def test_every_part_of_a_facts_identity_must_agree(document, report, change, reason, unchecked):
    space = matching(document, report)
    change(space["witnesses"][0])
    shown = deepcopy(report)
    shown["compute_units"] = 304
    found = imports.import_report(space, resealed(shown))
    reasons = {item["payload"]["reason"] for item in found if item["kind"] == "unbound"}
    assert any(reason in text for text in reasons), reasons
    assert not [item for item in found if item["kind"] in ("move", "measurement")][:1] or (
        reason == "is not the problem 256x512x1x4096"
    )
    # Nothing binds. The four edits and the three measurements are kept unbound.
    assert Counter(item["kind"] for item in found) == {"unbound": 7}


@pytest.mark.parametrize(
    "change, reason",
    [
        # An unchecked kernel (state 3, indeterminate) is a declaration, never a witness.
        (
            lambda space: space["witnesses"][0].update(states=[0, 3], unchecked={"1": "NoReject"}),
            "slot 1 is indeterminate: a declaration, not a witness",
        ),
        # A parameter the catalog of this file has no launch field for.
        (
            lambda space: space["catalog"].update(
                fields=[
                    field
                    for field in space["catalog"]["fields"]
                    if field["id"] != "launch/WorkGroupMapping"
                ]
            ),
            "the catalog has no launch field WorkGroupMapping",
        ),
    ],
)
def test_a_fact_that_names_no_witness_leaves_the_others_bound(document, report, change, reason):
    """Either way two of the report's four edits still bind, each with its measurement."""
    space = matching(document, report)
    change(space)
    validate(space)
    found = imports.import_report(space, report)
    reasons = {item["payload"]["reason"] for item in found if item["kind"] == "unbound"}
    assert reasons == {reason, "the measured edit is not bound to a stored witness"}
    kinds = dict(alias=2, forecast=2, measurement=2, move=2, unbound=3)
    assert Counter(item["kind"] for item in found) == kinds


def test_reports_rebuild_one_by_one_and_keep_unresolved_rows(document, report, unchecked):
    space = matching(document, report)
    other = deepcopy(report)
    other["unresolved"] = [{"exact_index": 7, "reasons": {"0": ["no solution"]}}]
    other["measurements"] = []
    resealed(other)
    attached = imports.import_all(space, reports=[(report, "a" * 64), (other, "b" * 64)])
    unresolved = [
        item for item in imports.unbound(attached) if "unresolved" in item["payload"]["fact"]
    ]
    assert [item["payload"]["fact"]["unresolved"] for item in unresolved] == other["unresolved"]
    with pytest.raises(ValueError, match="name one by its report_sha256"):
        imports.report_facts(attached)
    first = imports.report_facts(attached, report["report_sha256"])
    assert first["candidates"] == report["candidates"]
    assert first["measurements"] == report["measurements"]
    second = imports.report_facts(attached, other["report_sha256"])
    assert second == {
        "candidates": other["candidates"],
        "measurements": [],
        "unresolved": other["unresolved"],
    }


def test_a_bench_run_that_timed_nothing_says_what_each_launch_met(document):
    """A skipped edit was refused before it was timed; an error decided nothing. A legal
    edit no override can express has no recipe, and a blind prediction stays blind."""
    refused, crashed = cases.edit(0), cases.edit(1, rows=32)
    fixed = cases.edit(
        1, rows=32, parameter=cases.NON_DIRECTIONAL, before=8, after=1, runtime_expressible=False
    )
    plan = cases.candidates(refused, crashed, fixed)
    forecast = cases.predictions(plan)
    blind = dict(status="unsupported", detail="The model reads no field that this edit changes.")
    forecast["predictions"][2].update(blind, base_us=None, edit_us=None, predicted_delta_pct=None)
    report = prioritize(plan, forecast)
    space = matching(document, resealed(report))
    # Planned and not yet measured, a report imports its edits and their forecasts alone.
    planned = imports.import_all(space, reports=[(report, None)])
    assert records.summary(planned)["kinds"] == dict(alias=3, forecast=3, move=3)
    # The records of a run that timed neither edit, as the runner writes them.
    device = {"id": "0", "name": "test device"}
    untimed = dict(schema="kintsugi.measurement/1", verifier="bench", bitwise_ok=None)
    untimed.update(noise_floor_pct=1.0, max_spread_pct=5.0, repeats=5, relaunches=0)
    untimed.update(timing_status=dict(converged=0, stable=0, noisy=0))
    untimed.update(device=device, incumbent=None, commands={})
    refusal = "HIPBLAS_STATUS_INVALID_VALUE"
    report["measurements"] = [
        dict(untimed, edit_id=refused["id"], decision="skipped", detail=refusal),
        dict(untimed, edit_id=crashed["id"], decision="error", detail="baseline exited 1"),
    ]
    environment = dict(bench_sha256="c" * 64, hipblaslt_build="build 1", gcn_arch_name="gfx1201")
    environment.update(compute_units=None, devices=[device])
    report.update(verifier="bench", noise_floor_pct=1.0, environment=environment)
    attached = imports.import_all(space, reports=[(resealed(report), None)])
    validate(attached)
    kinds = dict(alias=3, forecast=3, measurement=2, move=3, runtime=3)
    assert records.summary(attached)["kinds"] == kinds
    facts = dict(candidates=report["candidates"], measurements=report["measurements"])
    assert imports.report_facts(attached) == dict(facts, unresolved=[])
    measured = {item["payload"]["decision"]: item for item in by_kind(attached, "measurement")}
    skipped, failed = measured["skipped"]["subject"], measured["error"]["subject"]
    # A measurement of a run names the device and the build that ran it, and is no preview.
    assert (skipped["base"]["device"], skipped["base"]["build"]) == ("gfx1201:0", "build 1")
    assert measured["skipped"]["payload"]["preview"] is False
    assert measured["skipped"]["payload"]["base_us"] is None
    runs = {item["subject"]["id"]: item["payload"] for item in by_kind(attached, "runtime")}
    assert set(runs) == {skipped["trial"]["id"], failed["base"]["id"], failed["trial"]["id"]}
    # The refused edit was not accepted; nothing is said of the stored launch it never timed.
    assert runs[skipped["trial"]["id"]]["accepted"] is False
    assert runs[skipped["trial"]["id"]]["detail"] == refusal
    # The failed run kept both launches, neither as accepted nor as refused.
    assert [runs[failed[part]["id"]]["accepted"] for part in ("base", "trial")] == [None, None]
    moves = {item["payload"]["change"]["id"]: item["payload"] for item in by_kind(attached, "move")}
    assert moves[refused["id"]]["realization"] == ["launch_override"]
    assert moves[refused["id"]]["recipe"]["realization"] == ["launch_override"]
    assert moves[fixed["id"]]["realization"] == [] and moves[fixed["id"]]["recipe"] is None
    texts = Counter(
        records.forecast_text(item["payload"]) for item in by_kind(attached, "forecast")
    )
    assert texts == {"+10.00%": 2, records.BLIND: 1}


def receipt(measurement, edit, *, status="complete"):
    state = {
        "schema": "kintsugi.receipt/1",
        "edit_id": edit,
        "inputs_sha256": "1" * 64,
        "attempts": 1,
        "status": status,
        "record": dict(measurement, verifier="bench") if status == "complete" else None,
    }
    state["receipt_sha256"] = sha256(encode(state))
    return state


def test_receipts_join_the_comparison_their_edit_names(document, report, monkeypatch):
    measured = report["measurements"][0]
    edit = measured["edit_id"]
    # The receipt's record is replayed against the planned edit by the runner's own check.
    replayed = []

    def validate_record(record, planned, plan):
        assert record["edit_id"] == planned["id"] == edit
        replayed.append((record["edit_id"], planned["param"], sorted(plan)))

    monkeypatch.setattr(bench_runner, "validate_record", validate_record)
    other = deepcopy(measured)
    other["edit_id"] = "9" * 64
    attached = imports.import_all(
        matching(document, report),
        reports=[(report, None)],
        receipts=[
            (receipt(measured, edit), None),
            (receipt(other, "9" * 64), None),
            (receipt(measured, edit, status="in_progress"), None),
        ],
    )
    validate(attached)
    assert len(replayed) == 1 and replayed[0][0] == edit
    joined = [
        item
        for item in by_kind(attached, "measurement")
        if item["producer"]["name"] == "kintsugi-receipt"
    ]
    (from_receipt,) = joined
    (from_report,) = [
        item
        for item in by_kind(attached, "measurement")
        if item["payload"]["measurement"]["edit_id"] == edit and item is not from_receipt
    ]
    assert from_receipt["subject"] == from_report["subject"]
    assert from_receipt["payload"]["measurement"]["verifier"] == "bench"
    assert from_receipt["payload"]["preview"] is False
    # A timed bench run accepted both launches it ran.
    runs = {item["subject"]["id"]: item["payload"] for item in by_kind(attached, "runtime")}
    subject = from_receipt["subject"]
    assert set(runs) == {subject["base"]["id"], subject["trial"]["id"]}
    assert all(payload["accepted"] is True for payload in runs.values())
    assert untyped(runs[subject["trial"]["id"]]["median_us"]) == measured["edited_median_us"]
    reasons = sorted(item["payload"]["reason"] for item in imports.unbound(attached))
    assert reasons == [
        "no imported report names this edit",
        "the receipt holds no finished measurement",
    ]


def test_a_receipt_is_checked_whole(document, report, monkeypatch):
    measured = report["measurements"][0]
    edit = measured["edit_id"]
    space = imports.import_all(matching(document, report), reports=[(report, None)])
    # A record of another edit never attaches its timing under this envelope.
    with pytest.raises(SchemaError, match="expected a measurement for edit"):
        imports.import_receipt(space, receipt(measured, "9" * 64), reports=[report])
    broken = receipt(measured, edit)
    broken["attempts"] = 2
    with pytest.raises(ValueError, match="checksum"):
        imports.import_receipt(space, broken, reports=[report])
    # The runner's replay refuses a record its plan does not produce.

    def refuse(record, planned, plan):
        raise SchemaError("the record does not replay")

    monkeypatch.setattr(bench_runner, "validate_record", refuse)
    with pytest.raises(SchemaError, match="does not replay"):
        imports.import_receipt(space, receipt(measured, edit), reports=[report])


@pytest.fixture(scope="module")
def plan(tmp_path_factory):
    requires_generator()
    output = tmp_path_factory.mktemp("plan") / "structure.json"
    result = kintsugi("structure", "--logic", FIXTURE, "--no-forecast", "--output", output)
    assert result.returncode == 0, result.stderr.decode()
    return json.loads(output.read_bytes()), output


def test_structural_moves_keep_changes_closure_and_quantities(document, plan):
    structure, _ = plan
    attached = imports.import_all(document, structures=[(structure, None)])
    validate(attached)
    assert records.frozen(attached) == records.frozen(document)
    planned = {}
    for solution in structure["solutions"]:
        for parameter in solution["parameters"]:
            for candidate in parameter["candidates"]:
                planned[candidate["id"]] = (solution["solution_index"], parameter, candidate)
    found = imports.aliases(attached)
    assert {legacy for _, legacy in found} == set(planned)
    assert not imports.unbound(attached)
    moves = refusals = released = 0
    for (scheme, legacy), (subject, alias) in found.items():
        slot, parameter, candidate = planned[legacy]
        assert scheme == imports.SOLUTION_SCHEME and subject["slot"] == slot
        assert imports.resolve(attached, scheme, legacy) == subject
        assert imports.legacy_id(attached, subject, scheme, before=alias["before"]) == legacy
        assert (
            candidate_id(
                structure["source"]["logic_sha256"],
                slot,
                parameter["name"],
                parameter["stored"],
                candidate["to"],
            )
            == legacy
        )
        (item,) = [
            entry
            for entry in attached["evidence"]
            if entry["subject"] == subject and entry["kind"] in ("move", "refusal")
        ]
        if candidate["legal"] and candidate["pinned_reject_reasons"]:
            # The pinned request was refused; the generator chose companions again.
            released += 1
            assert item["kind"] == "move" and subject["mode"] == "released"
            assert item["payload"]["closure"] == candidate["closure"] != {}
            (fixed,) = [
                entry
                for entry in attached["evidence"]
                if entry["kind"] == "refusal"
                and entry["subject"]["slot"] == slot
                and entry["subject"]["pins"] == subject["pins"]
            ]
            assert fixed["payload"]["fixed"] is True
            assert fixed["payload"]["reasons"] == candidate["pinned_reject_reasons"]
            assert fixed["payload"].get("recipe") is None
        elif candidate["legal"]:
            moves += 1
            assert item["kind"] == "move" and subject["mode"] == "fixed"
        else:
            refusals += 1
            assert item["kind"] == "refusal"
            assert item["payload"]["reasons"] == candidate["reject_reasons"]
            assert item["payload"]["pinned_reasons"] == candidate["pinned_reject_reasons"]
            assert item["payload"].get("recipe") is None
        if item["kind"] == "move":
            assert subject["result"] is None  # the moved kernel is not a stored witness
            assert subject["row"] is None  # a compile-time move is kernel-wide
            for name in ("changes", "closure", "quantities", "removed", "kernel_changed"):
                assert item["payload"][name] == candidate[name]
            assert item["payload"]["realization"] == [
                "rebuild_kernel" if candidate["kernel_changed"] else "rebuild_library"
            ]
            recipe = item["payload"]["recipe"]
            assert recipe["arguments"][0] == f"--solution {slot}"
            # Every value the move changes is set, companions included.
            names = {*candidate["changes"], *candidate["closure"]}
            assert {line.split("=")[0][len("--set ") :] for line in recipe["arguments"][1:]} >= {
                parameter["name"]
            }
            assert len(recipe["arguments"]) - 1 == len(names - set(candidate["removed"]))
            shells = [command["shell"] for command in recipe["commands"]]
            assert "--diff" in shells[0] and shells[1].startswith("git apply --check")
            assert len(shells) == 2  # the fixture sits in no library tree, so nothing is rebuilt
    assert moves and refusals and released
    # MIWaveTile [2, 8] of slot 0 is the oracle's own released example.
    miwt = [
        item
        for item in by_kind(attached, "move")
        if item["subject"]["slot"] == 0
        and untyped(item["subject"]["pins"].get("mi/MIWaveTile")) == [2, 8]
    ]
    (miwt,) = miwt
    assert miwt["subject"]["mode"] == "released"
    assert miwt["payload"]["closure"] == {"StoreVectorWidth": [4, 2], "VectorWidthA": [4, 2]}
    # The plan of a logic file in a library tree ends every recipe in the scoped rebuild.
    shipped = deepcopy(structure)
    shipped["source"]["logic_file"] = (
        "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/"
        "aquavanjaram/gfx942/Equality/gfx942.yaml"
    )
    rebuilt = by_kind(imports.import_all(document, structures=[(shipped, None)]), "move")
    assert len(rebuilt) == moves + released
    build = "invoke build -ca gfx942 -f gfx942/Equality/*".split()
    for item in rebuilt:
        commands = item["payload"]["recipe"]["commands"]
        assert len(commands) == 3 and commands[2]["argv"] == build


def test_a_scored_plan_keeps_one_forecast_per_legal_value_and_exact_row(document, plan):
    structure, _ = plan

    def answer(proposal):
        """A scorer that reads the wave tile and no other field."""
        if proposal["param"] == "MIWaveTile":
            return (100.0, 80.0)
        return "The model reads no field that this edit changes."

    scorer = SimpleNamespace(predict=lambda asked: cases.structural_predictions(asked, answer))
    scored = plans.score(deepcopy(structure), scorer)
    expected = {
        (candidate["id"], row): "-20.00%" if parameter["name"] == "MIWaveTile" else records.BLIND
        for solution, parameter, candidate in plans.candidates(scored)
        if candidate["legal"]
        for row in solution["rows"]
    }
    assert set(expected.values()) == {"-20.00%", records.BLIND}
    # Without forecasts the same comparisons say that no scorer was asked.
    for held, texts in ((scored, expected), (structure, dict.fromkeys(expected, "not asked"))):
        attached = imports.import_all(document, structures=[(held, None)])
        forecasts = by_kind(attached, "forecast")
        assert len(forecasts) == len(expected)
        assert texts == {
            (item["payload"]["candidate"], item["payload"]["row"]): records.forecast_text(
                item["payload"]
            )
            for item in forecasts
        }
        # Each compares the stored kernel with the result of the move, which is no witness.
        assert all(item["subject"]["trial"]["witness"] is None for item in forecasts)
        assert all(item["subject"]["trial"]["move"] for item in forecasts)
    assert {item["payload"]["detail"] for item in forecasts} == {"The plan asked no scorer."}


def test_without_evidence_the_space_still_builds_and_lights(document, report, plan):
    structure, _ = plan
    attached = imports.import_all(
        matching(document, report), reports=[(report, None)], structures=[(structure, None)]
    )
    stripped = records.strip_evidence(attached)
    reader.validate(stripped)
    assert reader.light(stripped, 0, 0) == reader.light(matching(document, report), 0, 0)
    assert reader.load(json.dumps(attached).encode())["evidence"] == attached["evidence"]


def test_the_page_carries_the_oracle_requests_whole(document, queries):
    asked = dict(document, queries=queries)
    payload = page_payload(asked)
    (space,) = payload["spaces"]
    assert "moves" not in space
    assert space["requests"] == records.query_requests(asked, 0)
    # A released answer is kept beside its refused request, never in place of it.
    for entry in space["requests"]:
        if (entry["move"] or {}).get("mode") == "released":
            assert entry["state"] == "refused" and entry["released"]["state"] == "accepted"


def test_the_page_explains_a_refusal_by_its_call_site_or_by_its_words(document, queries):
    """A refusal that names its rule is explained by it. One that kept only the generator's
    words is matched against the rule inventory, and labelled as a match of the message."""
    why = queries[3]  # PrefetchGlobalRead = 3, refused for its LDS use
    assert why["request"] == {"solution/PrefetchGlobalRead": 3} and why["state"] == "refused"
    (rule,) = records.recorded_rules(why["rules"])
    section = document["witnesses"][0]
    subject = records.request(section["ids"][0], 0, why["request"])
    made = {"producer": {"name": "test"}, "source_digest": None}
    said = records.record(subject, "refusal", {"reasons": why["reasons"]}, **made)
    named = records.record(subject, "refusal", {"reasons": why["reasons"], "rules": [rule]}, **made)
    loose = records.record(
        {"kind": "unbound"}, "unbound", {"reason": "no witness", "fact": {}}, **made
    )
    attached = records.attach(document, [said, named, loose])
    (space,) = page_payload(attached)["spaces"]
    assert space["explain"] == {
        named["id"]: {"rules": [rule], "how": "call-site"},
        said["id"]: {"rules": [rule], "how": "message"},
    }
    # Every record goes to its section, and one bound to no section to the first.
    assert space["evidence"] == attached["evidence"] and loose in space["evidence"]


def test_the_page_cuts_a_field_description_at_its_limit(document):
    first, second, *rest = document["catalog"]["fields"]
    whole, long = "x" * DESCRIPTION, "y" * (DESCRIPTION + 1)
    fields = [dict(first, description=whole), dict(second, description=long), *rest]
    shown = dict(document, catalog=dict(document["catalog"], fields=fields))
    (catalog,) = page_payload(shown)["catalogs"].values()
    assert catalog["fields"][0]["description"] == whole
    assert catalog["fields"][1]["description"] == "y" * (DESCRIPTION - 1) + "…"


def test_the_command_line_attaches_evidence(tmp_path, plan):
    requires_generator()
    _, saved = plan
    output = tmp_path / "space.json"
    result = kintsugi(
        "space", "evidence", "--logic", FIXTURE, "--report", EXAMPLE, "--structure", saved,
        "--reads", "--output", output,
    )  # fmt: skip
    assert result.returncode == 0, result.stderr.decode()
    document = json.loads(output.read_bytes())
    validate(document)
    kinds = records.summary(document)["kinds"]
    assert kinds["unbound"] == 7 and kinds["reads"] == 2 and kinds["move"] and kinds["refusal"]
    assert b"evidence records" in result.stdout
    page = tmp_path / "space.html"
    result = kintsugi(
        "space", "export", "--logic", FIXTURE, "--report", EXAMPLE, "--output", page, "--json"
    )
    assert result.returncode == 0, result.stderr.decode()
    summary = json.loads(result.stdout)
    assert summary["evidence"][0]["kinds"] == {"unbound": 7} and summary["origami"] == []
    plain = kintsugi("space", "export", "--logic", FIXTURE, "--output", page, "--json")
    assert "evidence" not in json.loads(plain.stdout)
    wrong = kintsugi("space", "evidence", "--logic", FIXTURE, "--report", saved)
    assert wrong.returncode == 5 and b"expected kintsugi.report/1" in wrong.stderr
    same = kintsugi("space", "evidence", "--logic", FIXTURE, "--score-origami", "--compare", "1:1")
    assert same.returncode != 0 and b"two different kernels" in same.stderr
    # --compare and --origami say what to score, so they are refused without --score-origami.
    for option in (("--compare", "0:1"), ("--origami", str(tmp_path))):
        loose = kintsugi("space", "evidence", "--logic", FIXTURE, *option)
        assert loose.returncode != 0 and b"only with --score-origami" in loose.stderr


def test_the_command_line_attaches_phase3_queries_and_report_arrays(tmp_path, queries):
    requires_generator()
    saved = tmp_path / "queries.json"
    saved.write_text(json.dumps(queries))
    output = tmp_path / "space.json"
    result = kintsugi(
        "space", "evidence", "--logic", FIXTURE, "--query", saved, "--output", output
    )  # fmt: skip
    assert result.returncode == 0, result.stderr.decode()
    document = json.loads(output.read_bytes())
    validate(document)
    # The document holds the oracle's queries with every value unchanged, in their order,
    # and they are read back as its requests.
    assert json.dumps(document["queries"], sort_keys=True) == json.dumps(queries, sort_keys=True)
    assert len(records.query_requests(document)) == 18
    # A query of another kernel's witness, or a tampered one, is refused.
    broken = deepcopy(queries)
    broken[0]["base"]["witness"] = "0" * 32
    saved.write_text(json.dumps(broken))
    refused = kintsugi("space", "evidence", "--logic", FIXTURE, "--query", saved)
    assert refused.returncode != 0 and b"Traceback" not in refused.stderr
    assert refused.returncode == 5
    assert b"no loaded logic file holds the base witness " + b"0" * 32 in refused.stderr
    # A saved array of reports reads like the reports one by one.
    many = tmp_path / "reports.json"
    many.write_text(json.dumps([json.loads(EXAMPLE.read_bytes())]))
    result = kintsugi("space", "evidence", "--logic", FIXTURE, "--report", many, "--output", output)
    assert result.returncode == 0, result.stderr.decode()
    assert records.summary(json.loads(output.read_bytes()))["kinds"] == {"unbound": 7}


def test_each_file_joins_the_document_that_holds_its_witnesses(document, report, tmp_path, queries):
    """Of two loaded files, a query, a report and a receipt each go to the one they name, and a
    receipt that names neither is kept on the first, unbound."""
    twin = matching(document, report)
    saved = tmp_path / "queries.json"
    saved.write_text(json.dumps(queries))
    measured = report["measurements"][0]
    pending, stray = tmp_path / "pending.json", tmp_path / "stray.json"
    pending.write_bytes(encode(receipt(measured, measured["edit_id"], status="in_progress")))
    stray.write_bytes(encode(receipt(dict(measured, edit_id="9" * 64), "9" * 64)))
    wanted = collect.Requests(queries=[saved, saved], reports=[EXAMPLE], receipts=[pending, stray])
    first, second = collect.attach_all([document, twin], [], wanted)
    # The queries were asked of the fixture's own witnesses; a file named twice is read once.
    assert first["queries"] == queries and second["queries"] == []
    # The report names the twin's logic file, and so does the receipt of one of its edits.
    bound = dict(alias=4, forecast=4, measurement=3, move=3, refusal=1, unbound=1)
    assert collect.counts([first, second]) == [
        dict(records=1, kinds=dict(unbound=1), forecasts={}),
        dict(records=16, kinds=bound, forecasts=dict(ok=3, unsupported=1)),
    ]
    assert [item["payload"]["reason"] for item in imports.unbound(first)] == [
        "no imported report names this edit"
    ]
    assert [item["payload"]["reason"] for item in imports.unbound(second)] == [
        "the receipt holds no finished measurement"
    ]
    # A query of a witness neither file holds is an error, never dropped; so is one this
    # catalog cannot have asked.
    lost = dict(queries[0], base=dict(queries[0]["base"], witness="0" * 32))
    with pytest.raises(SchemaError, match="no loaded logic file holds the base witness 0{32}"):
        collect.attach_queries([document, twin], [lost])
    foreign = dict(queries[0], catalog="0" * 32)
    with pytest.raises(SchemaError, match=f"query {queries[0]['id']}: query 0: another catalog"):
        collect.attach_queries([document, twin], [foreign])


def test_requests_name_the_kinds_they_load():
    assert collect.parse_compare("0:1") == (0, 1, None)
    assert collect.parse_compare("3:2:7") == (3, 2, 7)
    for text, message in (
        ("0", "BASE:TRIAL[:ROW]"),
        ("a:b", "BASE:TRIAL[:ROW]"),
        ("0:1:2:3", "BASE:TRIAL[:ROW]"),
        ("1:1", "--compare 1:1: compare two different kernels"),
    ):
        with pytest.raises(ValueError, match=re.escape(message)):
            collect.parse_compare(text)


def test_influence_edges_cover_the_launch_couplings_of_the_runtime_graph():
    """Every coupling the runtime graph draws starts from a quantity the space reaches."""
    import inspect

    from tensilelite.Kintsugi.space.gates import KERNEL_QUANTITIES

    from ..graph import COUPLINGS, KERNEL_COUPLINGS, SPLIT, _geometry, _workspace

    assert set(KERNEL_COUPLINGS) == set(KERNEL_QUANTITIES)
    problem = {"m": 1000, "n": 3000, "k": 4096, "batch": 2}
    config = {"MacroTile0": 128, "MacroTile1": 256, "DepthU": 64}
    one = _geometry(problem, config, {}, 1, 304)
    for name, effects in KERNEL_COUPLINGS.items():
        changed = _geometry(problem, dict(config, **{name: config[name] * 2}), {}, 1, 304)
        for quantity, effect in effects.items():
            assert (changed[quantity] != one[quantity]) == (effect != "orders"), (name, quantity)
    # Every declared effect of the split is accounted for, the workspace through
    # ``_workspace``, which is where the graph computes it.
    effects = COUPLINGS[SPLIT]
    split = _geometry(problem, config, {}, 4, 304)
    measured = {
        quantity: (split[quantity], one[quantity]) for quantity in effects if quantity in one
    }
    measured["split_workspace"] = (_workspace(problem, 4, 4), _workspace(problem, 4, 1))
    assert set(measured) == set(effects)
    for quantity, (after, before) in measured.items():
        assert after != before, quantity
    assert measured["split_workspace"] == (1000 * 3000 * 2 * 4 * 4, 0)
    # Mapping orders the tiles of the grid. graph.py models no tile order, so the check is
    # that no count it computes depends on the mapping. ``_geometry`` takes no mapping
    # input, and the tile grid is the same however tiles are ordered.
    assert set(COUPLINGS["WorkGroupMapping"]) == {"tile_grid"}
    assert set(COUPLINGS["WorkGroupMapping"].values()) == {"orders"}
    assert "WorkGroupMapping" not in inspect.signature(_geometry).parameters
    mapped = _geometry(problem, dict(config, WorkGroupMapping=8), {}, 1, 304)
    assert mapped["tile_grid"] == one["tile_grid"] and mapped["tiles"] == one["tiles"]
