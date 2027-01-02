# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Evaluation records written under earlier names can be read.

The tests cover the acceptance criteria, the plan, the stored result sets and the summary.
The earlier forms are built here from today's records by the renamings ``names`` lists, read
backwards. CPU fakes only.
"""

import copy
import json

import pytest
from kintsugi.advisor.zeroshot import acceptance, evaluation
from kintsugi.advisor.zeroshot import methodology as methodology_module
from kintsugi.advisor.zeroshot import names, records

from . import zeroshot_fakes as fakes
from .test_mechanized import BAR, HELP, _attested, _planned, _rows, _sha, _write
from .test_methodology import _planned as _planned_with_the_default

EARLIER_CRITERIA = {"schema": "kintsugi.promotion-bar/1", "criteria": {"min_speedup": 1.0}}
EARLIER_DEFAULT = 4  # the version of the shipped default before the renames
EARLIER_STATUS = {"checks_passed": "complete", "checks_failed": "incomplete"}
EARLIER_SAMPLE = "residual-hole"  # the earlier sample name of the known failing sizes in a plan


@pytest.fixture(autouse=True)
def session_guard(tmp_path):
    with fakes.session(tmp_path) as active:
        yield active


def _rewrite(path, document):
    path.chmod(0o644)
    path.write_text(json.dumps(document, indent=1) + "\n")
    return _sha(path)


def _earlier_plan(plan):
    """``plan`` (a stored plan under today's names) rewritten under the earlier names."""
    found = copy.deepcopy(plan)
    found["schema"] = "kintsugi.eval-plan/3"
    found["label"] = {"acceptance": "promotion"}.get(found["label"], found["label"])
    criteria = found.pop("acceptance_criteria")
    if criteria is not None:
        document = dict(criteria["document"], schema="kintsugi.promotion-bar/1")
        criteria = {"sha256": evaluation._canonical(document), "document": document}
    found["gates"] = criteria
    found["challenge_sha256"] = found.pop("evaluation_sizes_sha256")
    for entry in found["steps"]["timing"]:
        if entry["sample"] == evaluation.challenge_module.KNOWN_FAILING:
            entry["sample"] = EARLIER_SAMPLE
    if found.get("dataset"):
        found["dataset"]["isolation"] = found["dataset"].pop("withheld_from_build")
    for library in found["conditions"].get("libraries", ()):
        for row in library["conditions"]:
            if "not_timed_because" in row:
                row["unstated"] = row.pop("not_timed_because")
            if "reason" in row:  # a sentence in its earlier wording
                row["reason"] = "earlier wording: " + row["reason"]
    record = found["methodology"]
    if record["base"]["by"] == "default" and not record["overridden"]:
        # The default of that version, sentence for sentence (its sha256 is pinned).
        document = record["document"]
        document["version"] = EARLIER_DEFAULT
        entry = document["settings"]["condition_sizes"]
        entry["note"] = (
            entry["note"]
            .replace("fresh evaluation sizes", "fresh challenge sizes")
            .replace("acceptance criterion", "promotion criterion")
        )
        record["sha256"] = methodology_module.canonical(document)
        record["base"].update(version=EARLIER_DEFAULT, sha256=record["sha256"])
    found["flags_detail"] = "earlier wording: " + str(found["flags_detail"])
    return found


def _reissue(out, document):
    """Store ``document`` as the job's plan with a receipt that names it, as a job planned
    under the earlier names holds them. Returns the plan's sha256."""
    digest = _rewrite(out / "evaluation/plan.json", document)
    receipt = out / "evaluation" / records.RECEIPT
    _rewrite(receipt, dict(json.loads(receipt.read_text()), plan_sha256=digest))
    return digest


def test_todays_default_holds_the_recipe_of_the_default_before_the_renames():
    """A plan issued under version 4 can be re-derived from today's default because the two
    differ in sentences only. A change of a value ends that, and such a plan is refused."""
    shipped = methodology_module.default()
    sha256, recipe = methodology_module.EARLIER_DEFAULTS[EARLIER_DEFAULT]
    assert shipped["version"] > EARLIER_DEFAULT
    assert methodology_module.recipe(shipped) == recipe
    assert methodology_module.canonical(shipped) != sha256
    worded = copy.deepcopy(shipped)
    worded["description"] = "other words"
    worded["settings"]["rotating_buffer"].update(source="other words", note="other words")
    assert methodology_module.recipe(worded) == recipe
    for section, name, field, value in (
        ("settings", "rotating_buffer", "value", 1024),
        ("settings", "rotating_buffer", "status", "inferred"),
        ("steps", "timing", "command", "hipblaslt-bench -m {m}"),
        ("conditions", "workspace", "parameters", {"workspace_bytes": 1}),
    ):
        changed = copy.deepcopy(shipped)
        changed[section][name][field] = value
        assert methodology_module.recipe(changed) != recipe, (section, name, field)


def test_criteria_under_their_earlier_schema_id_are_registered_under_todays(tmp_path, monkeypatch):
    server, job, out, plan = _planned(tmp_path, monkeypatch, acceptance_criteria=EARLIER_CRITERIA)
    stored = json.loads((out / "evaluation/plan.json").read_text())
    today = dict(EARLIER_CRITERIA, schema=evaluation.CRITERIA_SCHEMA)
    assert stored["acceptance_criteria"]["document"] == today
    assert stored["acceptance_criteria"]["sha256"] == evaluation._canonical(today)
    assert "gates" not in stored and stored["schema"] == evaluation.PLAN_SCHEMA
    assert evaluation.check_plan(out, evaluation._verified(out)[1])[1] == plan["plan_sha256"]


def _derived_now(today, earlier):
    """The plan ``check_plan`` returns for ``earlier``. It is the one it derives, which is
    ``today`` but for the criteria, kept as they were registered (the plan holds their sha256)."""
    return dict(today, acceptance_criteria=earlier["gates"])


@pytest.mark.generator
def test_a_plan_issued_under_earlier_names_reads_as_the_plan_derived_now(tmp_path, monkeypatch):
    server, job, out, plan = _attested(
        tmp_path, monkeypatch, acceptance_criteria=BAR, bench_help=HELP
    )
    check = evaluation._verified(out)[1]
    today, _ = evaluation.check_plan(out, check)
    assert today["label"] == "acceptance" and today["diagnostic_reasons"] == []
    earlier = _earlier_plan(json.loads((out / "evaluation/plan.json").read_text()))
    assert names.written_earlier("plan", earlier) and not names.written_earlier("plan", today)
    # The fixture is a plan under every earlier name. The known failing sizes have their
    # earlier sample name and the criteria their earlier schema id.
    samples = {entry["sample"] for entry in earlier["steps"]["timing"]}
    assert EARLIER_SAMPLE in samples and evaluation.challenge_module.KNOWN_FAILING not in samples
    assert earlier["gates"]["document"]["schema"] == EARLIER_CRITERIA["schema"]
    digest = _reissue(out, earlier)
    assert digest != plan["plan_sha256"]
    found, sha256 = evaluation.check_plan(out, check, digest)
    # The plan callers get is the one ``check_plan`` derives, under the sha256 of the stored bytes.
    assert sha256 == digest and found == _derived_now(today, earlier)
    assert found["schema"] == evaluation.PLAN_SCHEMA and "gates" not in found
    assert found["flags_detail"] == today["flags_detail"] != earlier["flags_detail"]
    # Its results are recorded and checked as those of any plan.
    recorded = evaluation.record(out, _write(out, _rows(out, digest)), plan_sha256=digest)
    assert recorded["status"] == "checks_passed", recorded["reasons"][:5]
    assert recorded["plan_sha256"] == digest and recorded["label"] == "acceptance"
    checked = acceptance.check(out, digest, result_set_sha256=recorded["result_set_sha256"])
    assert checked["passes"], checked["checks"]


def _swap_library_dirs(plan):
    dirs = plan["steps"]["library_load_proof"]["evidence"]["library_dirs"]
    first, second = dirs
    dirs[first], dirs[second] = dirs[second], dirs[first]


# Edits of a plan of the earlier schema, by the part of ``_operative`` that shows each.
EDITS = {
    "timing": lambda p: p["steps"]["timing"][0].update(
        options=p["steps"]["timing"][0]["options"] + " --flush"
    ),
    "library_load_proof": lambda p: p["steps"]["library_load_proof"].update(command="true"),
    "library_load_proof ": _swap_library_dirs,
    "uid_capture": lambda p: p.update(uid_capture="the UID the operator remembers"),
    "working_directory": lambda p: p.update(working_directory="anywhere"),
    "acceptance_criteria": lambda p: p["gates"]["document"]["criteria"].update(min_speedup=0.5),
    "covered": lambda p: p["covered"].append(["f64->f64/f64", "NN"]),
    "label": lambda p: p.update(label="diagnostic"),
    "conditions": lambda p: p["conditions"]["libraries"][0]["conditions"][0].update(
        status="excluded", cases=7
    ),
    # a key of today beside its earlier one is neither form
    "keys": lambda p: p.update(acceptance_criteria=p["gates"]),
    "methodology": lambda p: p["methodology"]["document"]["settings"]["rotating_buffer"].update(
        value=1024
    ),
    # the same edit with the digest of the edited document, whose recipe is not the derived one
    "methodology ": lambda p: (
        p["methodology"]["document"]["settings"]["rotating_buffer"].update(value=1024),
        p["methodology"].update(sha256=evaluation._canonical(p["methodology"]["document"])),
    ),
}


@pytest.mark.generator
@pytest.mark.parametrize("part", EDITS)
def test_an_earlier_plan_is_held_to_everything_but_its_sentences(tmp_path, monkeypatch, part):
    server, job, out, plan = _planned(tmp_path, monkeypatch, acceptance_criteria=BAR)
    check = evaluation._verified(out)[1]
    earlier = _earlier_plan(json.loads((out / "evaluation/plan.json").read_text()))
    _reissue(out, earlier)
    evaluation.check_plan(out, check)  # as issued, it reads
    EDITS[part](earlier)
    _reissue(out, earlier)  # receipt and all, so only the derivation shows the change
    with pytest.raises(evaluation.EvaluationError, match="changed after it was issued") as refused:
        evaluation.check_plan(out, check)
    assert f"differs in {part.strip()})" in str(refused.value)
    assert acceptance.check(out)["checks"]["plan"]["status"] == "fail"


@pytest.mark.generator
@pytest.mark.parametrize(
    "edit",
    [
        # an earlier key where today's is absent, with a sentence changed beside it
        lambda p: (
            p["conditions"]["libraries"][0]["conditions"][0].update(unstated=["edited"]),
            p.update(flags_detail="edited"),
        ),
        lambda p: p.update(label="promotion"),
        lambda p: p.update(flags_detail="edited"),
        lambda p: p.update(gates=p.pop("acceptance_criteria")),
        lambda p: p.update(challenge_sha256=p.pop("evaluation_sizes_sha256")),
        # the sample of the known failing sizes under its earlier name, which no plan of
        # today's schema holds
        lambda p: [
            entry.update(sample="residual-hole")
            for entry in p["steps"]["timing"]
            if entry["sample"] == evaluation.challenge_module.KNOWN_FAILING
        ],
    ],
)
def test_a_plan_of_todays_schema_is_compared_whole(tmp_path, monkeypatch, edit):
    """An earlier name in it does not make it an earlier plan, and no rule is applied to it."""
    server, job, out, plan = _planned(tmp_path, monkeypatch, acceptance_criteria=BAR)
    check = evaluation._verified(out)[1]
    document = json.loads((out / "evaluation/plan.json").read_text())
    edit(document)
    assert not names.written_earlier("plan", document)
    _reissue(out, document)
    with pytest.raises(evaluation.EvaluationError, match="changed after it was issued"):
        evaluation.check_plan(out, check)


@pytest.mark.generator  # the default names the bench's types from TensileLite's table
def test_a_plan_issued_under_the_default_before_the_renames_reads(tmp_path, monkeypatch):
    server, job, out, plan = _planned_with_the_default(
        tmp_path, monkeypatch, acceptance_criteria=BAR
    )
    check = evaluation._verified(out)[1]
    today, _ = evaluation.check_plan(out, check)
    shipped = dict(methodology_module.default_identity(), by="default")
    assert today["methodology"]["base"] == shipped and shipped["version"] > EARLIER_DEFAULT
    earlier = _earlier_plan(json.loads((out / "evaluation/plan.json").read_text()))
    # The earlier form holds the default of version 4 itself, to the byte.
    pinned, _ = methodology_module.EARLIER_DEFAULTS[EARLIER_DEFAULT]
    assert earlier["methodology"]["base"]["sha256"] == pinned
    assert methodology_module.canonical(earlier["methodology"]["document"]) == pinned
    digest = _reissue(out, earlier)
    found, sha256 = evaluation.check_plan(out, check)
    assert sha256 == digest and found == _derived_now(today, earlier)
    assert found["methodology"]["base"] == shipped
    # Another version, or other bytes under that version, is another default and is refused.
    for version, sha256 in ((3, pinned), (EARLIER_DEFAULT, "0" * 64)):
        other = copy.deepcopy(earlier)
        other["methodology"]["base"].update(version=version, sha256=sha256)
        _reissue(out, other)
        with pytest.raises(evaluation.EvaluationError, match="issued under default methodology"):
            evaluation.check_plan(out, check)
    # A value is changed in the document the plan states, with the digest of the edited document
    # and the pinned identity of its base. The commands still say 512, and it is refused.
    edited = copy.deepcopy(earlier)
    edited["methodology"]["document"]["settings"]["rotating_buffer"]["value"] = 1024
    edited["methodology"]["sha256"] = evaluation._canonical(edited["methodology"]["document"])
    _reissue(out, edited)
    with pytest.raises(evaluation.EvaluationError, match=r"differs in methodology\)"):
        evaluation.check_plan(out, check)
    # Version 4 itself stops reading once the shipped default holds another recipe.
    _reissue(out, earlier)
    evaluation.check_plan(out, check)
    shipped = methodology_module.default()
    shipped["settings"]["rotating_buffer"]["value"] = 1024
    monkeypatch.setattr(methodology_module, "_default_text", lambda: json.dumps(shipped))
    with pytest.raises(evaluation.EvaluationError, match="issued under default methodology"):
        evaluation.check_plan(out, check)


def _earlier_result_set(document):
    found = {("ingest" if key == "result_set" else key): value for key, value in document.items()}
    return dict(found, schema="kintsugi.eval-ingest/2")


def _as_recorded_earlier(out):
    """Turn the job's one stored result set into the directory and the record of the earlier
    names. Returns ``(directory, sha256 of the file)``."""
    today, earlier = out / "evaluation/result-sets", out / "evaluation/ingests"
    stored = json.loads((today / "0001.json").read_text())
    assert stored["schema"] == records.RESULT_SET_SCHEMA and stored["result_set"] == 1
    today.rename(earlier)
    return earlier, _rewrite(earlier / "0001.json", _earlier_result_set(stored))


@pytest.mark.generator
def test_result_sets_stored_under_their_earlier_name_read_and_grow_in_place(tmp_path, monkeypatch):
    server, job, out, plan = _attested(
        tmp_path, monkeypatch, acceptance_criteria=BAR, bench_help=HELP
    )
    receipt = plan["plan_sha256"]
    rows = _rows(out, receipt)
    first = evaluation.record(out, _write(out, rows[:-1], "first"), plan_sha256=receipt)
    assert first["status"] == "checks_failed" and first["result_set"] == 1
    earlier, digest = _as_recorded_earlier(out)
    assert records.result_set_directory(out) == earlier
    assert [item["earlier"] for item in records.result_sets(out)] == [True]
    read = evaluation.review(out)
    assert read["result_set"] == 1 and read["result_set_sha256"] == digest
    assert read["status"] == "checks_failed" and read["reasons"] == first["reasons"]
    # A later record follows it in the same directory, under today's names.
    second = evaluation.record(
        out, _write(out, rows, "second"), plan_sha256=receipt, result_set_sha256=digest
    )
    assert second["status"] == "checks_passed" and second["result_set"] == 2
    assert not (out / "evaluation/result-sets").exists()
    assert sorted(p.name for p in earlier.iterdir()) == ["0001.json", "0002.json"]
    added = json.loads((earlier / "0002.json").read_text())
    assert added["schema"] == records.RESULT_SET_SCHEMA and added["previous"] == digest
    assert [item["earlier"] for item in records.result_sets(out)] == [True, False]
    assert [item["sha256"] for item in second["result_sets"]] == [
        digest,
        _sha(earlier / "0002.json"),
    ]
    assert acceptance.check(out, receipt, result_set_sha256=second["result_set_sha256"])["passes"]
    # A record of today's schema is read as it stands, and an earlier key in it is not today's.
    mixed = dict(added, ingest=added["result_set"])
    del mixed["result_set"]
    _rewrite(earlier / "0002.json", mixed)
    with pytest.raises(evaluation.EvaluationError, match="0002.json is unreadable or out of"):
        evaluation.review(out)
    _rewrite(earlier / "0002.json", added)
    # An earlier record of another version stays refused.
    stored = json.loads((earlier / "0001.json").read_text())
    _rewrite(earlier / "0001.json", dict(stored, schema="kintsugi.eval-ingest/1"))
    with pytest.raises(evaluation.EvaluationError, match="0001.json is unreadable or out of"):
        evaluation.review(out)


@pytest.mark.generator
def test_a_job_that_holds_both_directories_of_result_sets_is_refused(tmp_path, monkeypatch):
    server, job, out, plan = _attested(
        tmp_path, monkeypatch, acceptance_criteria=BAR, bench_help=HELP
    )
    receipt = plan["plan_sha256"]
    evaluation.record(out, _write(out, _rows(out, receipt)), plan_sha256=receipt)
    (out / "evaluation/ingests").mkdir()
    with pytest.raises(evaluation.EvaluationError, match="holds both evaluation/ingests and"):
        evaluation.review(out)
    with pytest.raises(evaluation.EvaluationError, match="holds both evaluation/ingests and"):
        evaluation.record(out, _write(out, _rows(out, receipt), "again"), plan_sha256=receipt)
    found = acceptance.check(out, receipt)
    assert not found["passes"] and found["checks"]["results"]["status"] == "fail"


def _earlier_summary(summary):
    """``summary`` (today's ``results.json``) rewritten under the earlier names."""
    found = copy.deepcopy(summary)
    found["schema"] = "kintsugi.eval-results/3"
    found["label"] = {"acceptance": "promotion"}.get(found["label"], found["label"])
    found["ingests"] = [
        {
            {"result_set": "ingest", "kernel_match": "parity"}.get(key, key): value
            for key, value in item.items()
        }
        for item in found.pop("result_sets")
    ]
    for old, new in (
        ("ingest", "result_set"),
        ("ingest_sha256", "result_set_sha256"),
        ("parity", "kernel_match"),
        ("baseline_parity", "baseline_kernel_match"),
        ("bar", "speedup"),
    ):
        found[old] = found.pop(new)
    found["bar"]["residual_holes"] = found["bar"].pop("known_failing_sizes")
    for item in (found, *found["ingests"]):
        item["status"] = EARLIER_STATUS[item["status"]]
    found["methodology"]["source"] = "earlier wording"
    found["reasons"] = ["earlier wording: " + reason for reason in found["reasons"]]
    return found


# What a summary measured, edited in its earlier form.
MEASURED = [
    lambda s: s["bar"]["fresh"].update(min_speedup=99.0),
    lambda s: s.update(ingest_sha256="0" * 64),
    lambda s: s["parity"].update(agree=0),
    lambda s: s.update(status="incomplete"),
    lambda s: s.update(result_sets=s["ingests"]),  # a key of today beside its earlier one
]


@pytest.mark.generator
def test_the_summary_of_an_earlier_result_set_is_compared_without_its_sentences(
    tmp_path, monkeypatch
):
    server, job, out, plan = _attested(
        tmp_path, monkeypatch, acceptance_criteria=BAR, bench_help=HELP
    )
    receipt = plan["plan_sha256"]
    recorded = evaluation.record(out, _write(out, _rows(out, receipt)), plan_sha256=receipt)
    assert recorded["status"] == "checks_passed"
    _as_recorded_earlier(out)
    summary = out / "evaluation/results.json"
    derived = evaluation.review(out)
    earlier = _earlier_summary(derived)
    assert names.written_earlier("results", earlier) and not names.written_earlier(
        "results", derived
    )
    assert earlier != derived and evaluation.same_summary(out, earlier, derived)
    _rewrite(summary, earlier)
    assert acceptance.check(out, receipt)["passes"]
    # What it measured is still held to the derivation.
    for edit in MEASURED:
        changed = copy.deepcopy(earlier)
        edit(changed)
        assert not evaluation.same_summary(out, changed, derived)
        _rewrite(summary, changed)
        found = acceptance.check(out, receipt)
        assert not found["passes"] and found["checks"]["results"]["status"] == "fail"


@pytest.mark.generator
def test_the_summary_of_a_result_set_of_today_is_compared_whole(tmp_path, monkeypatch):
    """Earlier names in it, or the earlier schema id, do not make its sentences optional."""
    server, job, out, plan = _attested(
        tmp_path, monkeypatch, acceptance_criteria=BAR, bench_help=HELP
    )
    receipt = plan["plan_sha256"]
    evaluation.record(out, _write(out, _rows(out, receipt)), plan_sha256=receipt)
    summary = out / "evaluation/results.json"
    derived = evaluation.review(out)
    assert json.loads(summary.read_text()) == derived and acceptance.check(out, receipt)["passes"]
    assert evaluation.same_summary(out, derived, derived)
    without = {
        key: value for key, value in derived.items() if key not in ("reasons", "methodology")
    }
    for changed in (
        _earlier_summary(derived),  # the whole earlier form
        dict(without, status="complete"),  # an earlier value, the sentences removed
        dict(without, schema="kintsugi.eval-results/3"),
        dict(derived, methodology=dict(derived["methodology"], source="other words")),
        dict(derived, reasons=["other words"]),
    ):
        assert not evaluation.same_summary(out, changed, derived)
        _rewrite(summary, changed)
        found = acceptance.check(out, receipt)
        assert not found["passes"] and found["checks"]["results"]["status"] == "fail"
