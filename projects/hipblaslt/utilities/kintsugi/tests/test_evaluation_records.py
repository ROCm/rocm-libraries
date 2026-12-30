# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests of the records of a frozen job's evaluation.

They cover the freeze and the plan a session issued, the stored result sets and calls that run
at the same time. CPU fakes only.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from kintsugi.advisor.zeroshot import acceptance, challenge, evaluation, freeze, records
from kintsugi.mcp.tools import InvalidArguments

from . import zeroshot_fakes as fakes
from .test_mechanized import (
    BAR,
    HELP,
    LABEL,
    _attested,
    _break,
    _challenge,
    _frozen_job,
    _plan_call,
    _planned,
    _record,
    _replay,
    _rows,
    _sha,
    _write,
    build,
    methodology,
)

LOWER = {"schema": "kintsugi.acceptance-criteria/1", "criteria": {"min_speedup": 0.5}}


@pytest.fixture(autouse=True)
def session_guard(tmp_path):
    """Every test runs as a library-free session does, under an active guard."""
    with fakes.session(tmp_path) as active:
        yield active


def _acceptance(server, job):
    return server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})


def _rewrite(path, change):
    """Edit a stored JSON record in place, as someone with access to the job directory can."""
    document = json.loads(path.read_text())
    change(document)
    path.chmod(0o644)
    path.write_text(json.dumps(document, indent=1) + "\n")


# --- the freeze a job issued -----------------------------------------------------------------


def test_another_freeze_in_the_job_directory_is_not_served_under_the_job(tmp_path, monkeypatch):
    server, job, out = _frozen_job(tmp_path, monkeypatch, labels=(LABEL,))
    other = Path(build(server)["result"]["out_dir"])
    out.rename(out.with_name(f"{out.name}-original"))
    shutil.copytree(other, out)  # as valid a freeze as the job's own
    check = server.handlers.call("kintsugi_freeze_check", {"job_id": job["job_id"]})
    assert check["status"] == "mismatch" and "issued" in check["detail"]
    with pytest.raises(InvalidArguments, match="not the freeze its build issued"):
        _challenge(server, job)
    with pytest.raises(InvalidArguments, match="not the freeze its build issued"):
        _plan_call(server, job)
    with pytest.raises(InvalidArguments, match="not the freeze its build issued"):
        _record(server, job, str(tmp_path), "0" * 64)
    assert not (out / "evaluation").exists()
    found = _acceptance(server, job)
    assert found["checks"]["freeze"]["status"] == "fail" and not found["passes"]
    assert "issued" in found["checks"]["freeze"]["detail"]
    assert acceptance.check(out)["checks"]["freeze"]["status"] == "pass"  # no digest to hold it to


# --- the challenge set -----------------------------------------------------------------------


def test_the_same_library_files_draw_the_same_set_whatever_the_freeze(tmp_path, monkeypatch):
    """The architecture and the library list determine the seed, so identical inputs and draw
    settings reproduce the sizes, whatever the freeze."""
    server, job, out = _frozen_job(tmp_path, monkeypatch, labels=(LABEL,))
    first = challenge.draw(out, draws=8, per_stratum=1)
    shutil.rmtree(out / "evaluation")
    for name in (freeze.MARK, freeze.RECORD, freeze.LIST, freeze.JOB):
        (out / name).chmod(0o644)
    for name in (freeze.MARK, freeze.RECORD, freeze.LIST):
        (out / name).unlink()
    result = dict(job["result"], note="frozen again")
    (out / freeze.JOB).write_text(json.dumps(result))
    again = freeze.freeze(out, result, _sha(out / freeze.JOB))  # sealed as the record just written
    assert again["digest"] != job["result"]["freeze"]["digest"]
    assert again["list_digest"] == job["result"]["freeze"]["list_digest"]
    second = challenge.draw(out, draws=8, per_stratum=1)
    assert second["manifest"]["freeze_digest"] == again["digest"]
    assert second["manifest"]["seed"] == first["manifest"]["seed"]
    assert second["sizes"] == first["sizes"]
    # The job's tools serve neither set of that directory. It is not the freeze they issued.
    with pytest.raises(InvalidArguments, match="not the freeze its build issued"):
        _challenge(server, job)


# --- the plan's receipt ----------------------------------------------------------------------


def test_a_deleted_plan_is_never_replaced_and_the_first_receipt_stays(tmp_path, monkeypatch):
    server, job, out, plan = _planned(tmp_path, monkeypatch, acceptance_criteria=BAR)
    receipt = plan["plan_sha256"]
    retained = fakes.load(out / "evaluation/receipt.json")
    assert retained["plan_sha256"] == receipt
    assert retained["freeze_digest"] == job["result"]["freeze"]["digest"]
    (out / "evaluation/plan.json").unlink()
    with pytest.raises(InvalidArguments, match="never replaced"):
        _plan_call(server, job, acceptance_criteria=LOWER)
    with pytest.raises(evaluation.EvaluationError, match="never replaced"):
        evaluation.plan(out, methodology(), acceptance_criteria=LOWER)
    assert not (out / "evaluation/plan.json").exists()
    missing = {"status": "fail", "detail": "the plan issued for this freeze is missing"}
    assert acceptance.check(out)["checks"]["plan"] == missing
    # Without the retained receipt a separate process can plan again, but not for this session.
    (out / "evaluation/receipt.json").unlink()
    with pytest.raises(InvalidArguments, match="never replaced"):
        _plan_call(server, job, acceptance_criteria=LOWER)
    replaced = evaluation.plan(out, methodology(), acceptance_criteria=LOWER)["plan_sha256"]
    assert replaced != receipt and server.issued_plans[job["job_id"]] == receipt
    with pytest.raises(InvalidArguments, match="not the sha256 of the plan this session issued"):
        _record(server, job, _write(out, _rows(out, replaced)), replaced)
    found = _acceptance(server, job)
    assert found["checks"]["plan"]["status"] == "fail" and not found["passes"]
    assert "not the one issued under this plan_sha256" in found["checks"]["plan"]["detail"]


def test_a_plan_is_refused_for_a_covered_pair_without_a_frozen_library(tmp_path, monkeypatch):
    # The TT library is accepted by its worker and covered by the gate, and was never written.
    unwritten = {(LABEL, "TT"): {"logic_file": None}}
    server, job, out = _frozen_job(tmp_path, monkeypatch, labels=(LABEL,), overrides=unwritten)
    assert job["result"]["verdict"]["status"] == "checks_passed"
    assert [LABEL, "TT"] in job["result"]["coverage"]["covered"]
    _challenge(server, job)
    refusal = "covered without a frozen library: [('f8->b8/f32', 'TT')]"
    with pytest.raises(InvalidArguments, match=re.escape(refusal)):
        _plan_call(server, job)
    assert sorted(p.name for p in (out / "evaluation").iterdir()) == ["challenge"]
    assert job["job_id"] not in server.issued_plans


@pytest.mark.parametrize(
    "change, detail",
    [
        ("another freeze", "the plan does not hold: the plan belongs to another freeze"),
        ("no object", "the plan is unreadable: TypeError"),
        ("a directory", "the plan is unreadable: IsADirectoryError"),
    ],
)
def test_a_plan_rewritten_with_its_receipt_is_still_not_read(tmp_path, monkeypatch, change, detail):
    server, job, out, plan = _planned(tmp_path, monkeypatch)
    path = out / "evaluation/plan.json"
    if change == "another freeze":
        _rewrite(path, lambda document: document.update(freeze_digest="0" * 64))
    elif change == "no object":
        path.chmod(0o644)
        path.write_text("[]\n")
    else:
        path.unlink()
        path.mkdir()
    if path.is_file():  # the receipt, signed again, names these bytes
        signed = _sha(path)
        _rewrite(
            out / "evaluation/receipt.json", lambda document: document.update(plan_sha256=signed)
        )
    found = acceptance.check(out)
    assert found["checks"]["plan"] == {"status": "fail", "detail": detail}
    assert found["checks"]["results"]["status"] == "fail" and not found["passes"]


def test_the_cli_plans_once_with_what_its_options_name(tmp_path, monkeypatch, capsys):
    server, job, out = _frozen_job(tmp_path, monkeypatch, labels=(LABEL,), gate_passes=False)
    _challenge(server, job)
    reasons = job["result"]["verdict"]["reasons"]
    files = {
        "methodology.json": json.dumps(methodology()),
        "bar.json": json.dumps(BAR),
        "help.txt": HELP,
        "suite.csv": "m,n,k\n1,2,3\n",
    }
    for name, content in files.items():
        (tmp_path / name).write_text(content)
        files[name] = str(tmp_path / name)
    options = ["plan", str(out), "--methodology", files["methodology.json"]]
    options += ["--bench-help", files["help.txt"], "--acceptance-criteria", files["bar.json"]]
    options += ["--dataset", files["suite.csv"]]
    # An incomplete freeze is planned with its reasons alone. Without them nothing is published.
    assert evaluation.main(options) == 1
    assert "acknowledge must equal its verdict reasons exactly" in capsys.readouterr().err
    assert sorted(p.name for p in (out / "evaluation").iterdir()) == ["challenge"]
    options += ["--acknowledge", json.dumps(reasons)]
    assert evaluation.main(options) == 0
    stored = fakes.load(out / "evaluation/plan.json")
    assert capsys.readouterr().out.splitlines() == [
        f"diagnostic plan: {len(stored['steps']['timing'])} timing commands",
        "methodology: replacement (call)",
        *(f"diagnostic: {reason}" for reason in stored["diagnostic_reasons"]),
        f"plan_sha256 {_sha(out / 'evaluation/plan.json')}",
    ]
    assert stored["acknowledged"] == reasons and stored["acceptance_criteria"]["document"] == BAR
    assert stored["bench_help"]["text"] == HELP and stored["flags_validated"] is True
    assert stored["dataset"]["sha256"] == _sha(files["suite.csv"])
    assert stored["dataset"]["disclosure"]["rows"] == 1
    assert evaluation.main(options) == 1
    assert "it is never replaced" in capsys.readouterr().err


def _dataset_plan(tmp_path, monkeypatch):
    """A planned job that registers a dataset the session was allowed to read."""
    server, job, out = _frozen_job(tmp_path, monkeypatch, labels=(LABEL,))
    _challenge(server, job)
    outside = tmp_path.parent / f"{tmp_path.name}-outside.csv"
    outside.write_text("x\n")
    server.evaluation_roots = [tmp_path.parent]
    plan = _plan_call(server, job, dataset=str(outside), acceptance_criteria=BAR)
    assert plan["dataset"]["withheld_from_build"] == "unproven"
    return server, job, out, plan


@pytest.mark.generator
def test_a_plan_is_held_to_its_retained_receipt(tmp_path, monkeypatch):
    server, job, out, plan = _dataset_plan(tmp_path, monkeypatch)
    path = out / "evaluation/plan.json"
    original = path.read_text()
    assert acceptance.check(out)["checks"]["plan"]["status"] == "pass"
    # Results are recorded under the receipt, so a call that names none stores nothing.
    with pytest.raises(evaluation.EvaluationError, match="not the one issued under this plan"):
        evaluation.record(out, tmp_path, plan_sha256=None)
    assert not (out / "evaluation/result-sets").exists()
    # The dataset's digest is copied when the plan is re-derived, so only the receipt shows
    # that it changed.
    _rewrite(path, lambda document: document["dataset"].update(sha256="0" * 64))
    found = acceptance.check(out)["checks"]["plan"]
    assert found["status"] == "fail" and "its retained receipt names" in found["detail"]
    path.write_text(original)
    assert acceptance.check(out)["checks"]["plan"]["status"] == "pass"
    (out / "evaluation/receipt.json").unlink()
    found = acceptance.check(out, plan["plan_sha256"])["checks"]["plan"]
    assert found["status"] == "fail" and "no retained receipt" in found["detail"]
    (out / "evaluation/receipt.json").write_text('{"schema": "kintsugi.eval-receipt/1"}')
    found = acceptance.check(out, plan["plan_sha256"])["checks"]["plan"]
    assert found["status"] == "fail" and "receipt is unreadable" in found["detail"]


def test_dataset_isolation_is_recomputed_from_the_frozen_guards(tmp_path, monkeypatch):
    server, job, out, plan = _dataset_plan(tmp_path, monkeypatch)
    path = out / "evaluation/plan.json"

    def relabel(document):
        document["dataset"].update(withheld_from_build="proven", detail="refused by every guard")

    _rewrite(path, relabel)
    # With the receipt rewritten to match, the frozen guards still say what they refused.
    _rewrite(
        out / "evaluation/receipt.json", lambda document: document.update(plan_sha256=_sha(path))
    )
    found = acceptance.check(out)
    assert found["checks"]["plan"]["status"] == "fail" and not found["passes"]
    assert "dataset" in found["checks"]["plan"]["detail"]
    assert found["checks"].get("dataset", {}).get("status") != "pass"
    # A registration with nothing to judge does not keep the verdict it states.
    _rewrite(path, lambda document: document["dataset"].update(path=None))
    _rewrite(
        out / "evaluation/receipt.json", lambda document: document.update(plan_sha256=_sha(path))
    )
    found = acceptance.check(out)["checks"]["plan"]
    assert found["status"] == "fail" and "names no path" in found["detail"]


# --- result rows -----------------------------------------------------------------------------


def test_a_results_file_that_repeats_a_field_is_refused(tmp_path, monkeypatch):
    server, job, out, plan = _planned(tmp_path, monkeypatch)
    receipt = plan["plan_sha256"]
    text = json.dumps(_rows(out, receipt))
    assert '"time_us": 10.0' in text
    directory = out.parent / "results-repeated"
    directory.mkdir()
    for name, change in (
        ("repeated", '"time_us": 99999.5, "time_us": 10.0'),  # the last value would win
        ("infinite", '"time_us": Infinity'),
    ):
        (directory / "rows.json").write_text(text.replace('"time_us": 10.0', change, 1))
        with pytest.raises(InvalidArguments, match="rows.json") as refused:
            _record(server, job, str(directory), receipt)
        assert "99999" not in str(refused.value), name
        assert ("duplicate JSON field" if name == "repeated" else "non-finite") in str(
            refused.value
        )
    assert not (out / "evaluation/result-sets").exists()


@pytest.mark.generator
def test_an_out_of_range_number_is_a_malformed_row_and_blocks_no_later_ingest(
    tmp_path, monkeypatch
):
    server, job, out, plan = _attested(
        tmp_path, monkeypatch, acceptance_criteria=BAR, bench_help=HELP
    )
    receipt = plan["plan_sha256"]
    rows = _rows(out, receipt)
    rows[0]["time_us"] = 10**400
    rows[2]["solution_uid"] = 10**400
    recorded = _record(server, job, _write(out, rows, "huge"), receipt)
    assert recorded["status"] == "checks_failed"
    reasons = recorded["reasons"]
    assert "2 malformed result rows were not read" in reasons
    for row, field in ((rows[0], "time_us"), (rows[2], "solution_uid")):
        named = [r for r in reasons if r.startswith("malformed result row") and row["id"] in r]
        assert len(named) == 1 and field in named[0] and "bench-0.json" in named[0], reasons[:8]
        assert f"no result for {row['id']}" in reasons
    assert "1" + "0" * 20 not in json.dumps(recorded)  # the value is not kept or echoed
    again = _record(server, job, _write(out, _rows(out, receipt)), receipt)
    assert again["status"] == "checks_passed", again["reasons"][:5]
    assert _acceptance(server, job)["passes"]


@pytest.mark.generator
@pytest.mark.parametrize(
    "field, words", [("plan_sha256", "another plan"), ("freeze_digest", "another freeze")]
)
def test_a_stored_row_of_another_freeze_or_plan_fails_the_review(
    tmp_path, monkeypatch, field, words
):
    server, job, out, plan = _attested(
        tmp_path, monkeypatch, acceptance_criteria=BAR, bench_help=HELP
    )
    receipt = plan["plan_sha256"]
    assert (
        _record(server, job, _write(out, _rows(out, receipt)), receipt)["status"] == "checks_passed"
    )
    assert _acceptance(server, job)["passes"]
    _rewrite(
        out / "evaluation/result-sets/0001.json",
        lambda document: document["rows"][3].update({field: "0" * 64}),
    )
    with pytest.raises(evaluation.EvaluationError, match=f"0001.json: row 4: .*{words}"):
        evaluation.review(out)
    found = _acceptance(server, job)
    assert found["checks"]["results"]["status"] == "fail" and not found["passes"]
    assert words in found["checks"]["results"]["detail"]


@pytest.mark.parametrize(
    "change, words",
    [
        (lambda row: row.update(time_us="fast"), "time_us"),
        (lambda row: row.update(time_us=10**400), "time_us"),
        (lambda row: row.update(passed=True), "a field no result row holds"),
        (lambda row: row.pop("id"), "id"),
        (lambda row: row.update(options="x" * (1 << 17)), "options is too long"),
        (lambda row: row.update(loaded_sha256=[7]), "loaded_sha256 is not a list of digests"),
    ],
)
def test_every_stored_row_is_validated_again_when_it_is_read(tmp_path, monkeypatch, change, words):
    server, job, out, plan = _planned(tmp_path, monkeypatch)
    receipt = plan["plan_sha256"]
    _record(server, job, _write(out, _rows(out, receipt)), receipt)
    _rewrite(out / "evaluation/result-sets/0001.json", lambda document: change(document["rows"][0]))
    with pytest.raises(evaluation.EvaluationError, match=f"0001.json: row 1: .*{words}"):
        evaluation.review(out)
    # A later record call is refused for the same reason, because it reports what is stored.
    with pytest.raises(InvalidArguments, match="0001.json: row 1: "):
        _record(server, job, _write(out, _rows(out, receipt), "again"), receipt)


def test_a_stored_ingest_with_a_repeated_field_is_refused(tmp_path, monkeypatch):
    server, job, out, plan = _planned(tmp_path, monkeypatch)
    receipt = plan["plan_sha256"]
    _record(server, job, _write(out, _rows(out, receipt)), receipt)
    path = out / "evaluation/result-sets/0001.json"
    text = path.read_text()
    path.chmod(0o644)
    path.write_text(text.replace('"time_us": 10.0', '"time_us": 1.0,\n "time_us": 10.0', 1))
    with pytest.raises(evaluation.EvaluationError, match="0001.json is unreadable"):
        evaluation.review(out)


def _not_a_row(document):
    document["rows"][0] = "a row"


@pytest.mark.parametrize(
    "change, problem",
    [
        (
            lambda document: document.update(freeze_digest="0" * 64),
            "0001.json belongs to another freeze",
        ),
        (
            lambda document: document.update(plan_sha256="0" * 64),
            "0001.json was recorded under another plan: the plan changed after results were "
            "recorded",
        ),
        (_not_a_row, "0001.json: row 1: not an object: it is not a row that was recorded"),
        (
            lambda document: document.update(schema="kintsugi.eval-ingest/1"),
            "0001.json is unreadable or out of sequence",
        ),
    ],
)
def test_a_stored_ingest_that_is_not_what_record_stored_fails_the_review(
    tmp_path, monkeypatch, change, problem
):
    server, job, out, plan = _planned(tmp_path, monkeypatch)
    receipt = plan["plan_sha256"]
    _record(server, job, _write(out, _rows(out, receipt)), receipt)
    _rewrite(out / "evaluation/result-sets/0001.json", change)
    refusal = f"stored result set {problem}"
    with pytest.raises(evaluation.EvaluationError, match=re.escape(refusal)):
        evaluation.review(out)
    found = acceptance.check(out, receipt)
    assert found["checks"]["results"] == {"status": "fail", "detail": refusal}
    assert not found["passes"]
    # A later record call is refused for the same reason, and stores nothing.
    with pytest.raises(InvalidArguments, match=re.escape(refusal)):
        _record(server, job, _write(out, _rows(out, receipt), "again"), receipt)
    assert sorted(p.name for p in (out / "evaluation/result-sets").iterdir()) == ["0001.json"]


# --- the result set digest -----------------------------------------------------------------------


@pytest.mark.generator
def test_an_ingest_changed_after_it_was_recorded_is_not_the_one_recorded(tmp_path, monkeypatch):
    server, job, out, plan = _attested(
        tmp_path, monkeypatch, acceptance_criteria=BAR, bench_help=HELP
    )
    receipt = plan["plan_sha256"]
    short = _break(_rows(out, receipt), "no-time")
    first = _record(server, job, _write(out, short, "short"), receipt)
    stored = out / "evaluation/result-sets"
    assert first["result_set"] == 1 and first["result_set_sha256"] == _sha(stored / "0001.json")
    second = _record(server, job, _write(out, _rows(out, receipt)), receipt)
    assert second["result_set"] == 2 and second["result_set_sha256"] == _sha(stored / "0002.json")
    assert [item["sha256"] for item in second["result_sets"]] == [
        first["result_set_sha256"],
        second["result_set_sha256"],
    ]
    assert fakes.load(stored / "0002.json")["previous"] == first["result_set_sha256"]
    assert _acceptance(server, job)["passes"]
    # A well-formed edit of the latest result set, a slower baseline.
    original = (stored / "0002.json").read_text()

    def slower(document):
        for row in document["rows"]:
            if row["id"].endswith(":baseline"):
                row["time_us"] = 120.0

    _rewrite(stored / "0002.json", slower)
    edited = evaluation.review(out)
    assert (
        edited["status"] == "checks_passed"
        and edited["result_set_sha256"] != second["result_set_sha256"]
    )
    found = acceptance.check(out)  # a later session has only the stored summary left to compare
    assert found["checks"]["results"]["status"] == "fail" and not found["passes"]
    assert "results.json is not what" in found["checks"]["results"]["detail"]
    found = acceptance.check(out, receipt, result_set_sha256=second["result_set_sha256"])
    assert found["checks"]["results"]["status"] == "fail"  # a caller that kept the digest
    assert "no stored result set has this result_set_sha256" in found["checks"]["results"]["detail"]
    with pytest.raises(evaluation.EvaluationError, match="no stored result set has this"):
        evaluation.review(out, result_set_sha256=second["result_set_sha256"])
    (stored / "0002.json").write_text(original)
    assert acceptance.check(out, receipt, result_set_sha256=second["result_set_sha256"])["passes"]
    # The digest of the first, incomplete result set does not promote the one recorded after it.
    found = acceptance.check(out, receipt, result_set_sha256=first["result_set_sha256"])
    assert found["checks"]["results"]["status"] == "fail" and not found["passes"]
    assert "the latest stored result set is not the one" in found["checks"]["results"]["detail"]
    # An edit of an earlier result set shows, because every later one names the digest it followed.
    _rewrite(stored / "0001.json", lambda document: document["rows"].pop())
    with pytest.raises(evaluation.EvaluationError, match="0002.json does not follow 0001.json"):
        evaluation.review(out)
    assert not acceptance.check(out, receipt)["passes"]


@pytest.mark.generator
def test_the_cli_prints_and_takes_the_ingest_digest(tmp_path, monkeypatch, capsys):
    server, job, out, plan = _attested(
        tmp_path, monkeypatch, acceptance_criteria=BAR, bench_help=HELP
    )
    receipt = plan["plan_sha256"]
    results = _write(out, _rows(out, receipt))
    assert evaluation.main(["record", str(out), results, "--plan-sha256", receipt]) == 0
    printed = capsys.readouterr().out
    digest = _sha(out / "evaluation/result-sets/0001.json")
    assert f"result set 1 result_set_sha256 {digest}" in printed
    arguments = [str(out), "--plan-sha256", receipt, "--result-set-sha256"]
    assert acceptance.main([*arguments, digest]) == 0
    assert acceptance.main([*arguments, "0" * 64]) == 1


@pytest.mark.generator
def test_the_session_holds_a_job_to_the_ingests_it_recorded(tmp_path, monkeypatch):
    server, job, out, plan = _attested(
        tmp_path, monkeypatch, acceptance_criteria=BAR, bench_help=HELP
    )
    receipt = plan["plan_sha256"]
    recorded = _record(server, job, _write(out, _rows(out, receipt)), receipt)
    assert server.recorded_ingests[job["job_id"]] == recorded["result_set_sha256"]
    assert _acceptance(server, job)["passes"]

    def slower(document):
        for row in document["rows"]:
            if row["id"].endswith(":baseline"):
                row["time_us"] = 120.0

    # The result set and its summary are rewritten together, consistent to anyone who kept nothing.
    _rewrite(out / "evaluation/result-sets/0001.json", slower)
    summary = out / "evaluation/results.json"
    summary.write_text(json.dumps(evaluation.review(out), indent=1) + "\n")
    assert acceptance.check(out, receipt)["passes"]
    found = _acceptance(server, job)
    assert found["checks"]["results"]["status"] == "fail" and not found["passes"]
    assert "no stored result set has this result_set_sha256" in found["checks"]["results"]["detail"]
    with pytest.raises(InvalidArguments, match="no stored result set has this result_set_sha256"):
        _record(server, job, _write(out, _rows(out, receipt), "again"), receipt)
    assert sorted(p.name for p in (out / "evaluation/result-sets").iterdir()) == ["0001.json"]


# --- calls at the same time ------------------------------------------------------------------


def _held_after_storing(monkeypatch, name):
    """Hold the record call of the thread ``name`` once its result set is stored, until another
    call has finished or 2 s pass. Returns the events ``(stored, overtaken)``."""
    stored, overtaken = threading.Event(), threading.Event()
    write = records.atomic_write

    def held(path, data, *, overwrite):
        write(path, data, overwrite=overwrite)
        if threading.current_thread().name == name and Path(path).parent.name == "result-sets":
            stored.set()
            overtaken.wait(2)

    monkeypatch.setattr(records, "atomic_write", held)
    return stored, overtaken


@pytest.mark.generator
def test_a_record_call_reports_its_own_ingest(tmp_path, monkeypatch):
    server, job, out, plan = _planned(tmp_path, monkeypatch)
    receipt = plan["plan_sha256"]
    short = _write(out, _break(_rows(out, receipt), "no-time"), "short")
    full = _write(out, _rows(out, receipt), "full")
    stored, overtaken = _held_after_storing(monkeypatch, "first")
    found = {}

    def call(name, directory):
        found[name] = _record(server, job, directory, receipt)

    first = threading.Thread(target=call, args=("first", short), name="first")
    first.start()
    assert stored.wait(30)
    call("second", full)  # published only after the first call's summary
    overtaken.set()
    first.join()
    assert found["first"]["status"] == "checks_failed" and found["first"]["result_set"] == 1
    assert len(found["first"]["result_sets"]) == 1
    assert found["second"]["status"] == "checks_passed" and found["second"]["result_set"] == 2
    summary = fakes.load(out / "evaluation/results.json")
    assert summary == {k: v for k, v in found["second"].items() if k != "job_id"}


@pytest.mark.generator
def test_a_promotion_check_never_reads_a_summary_that_is_being_replaced(tmp_path, monkeypatch):
    server, job, out, plan = _attested(
        tmp_path, monkeypatch, acceptance_criteria=BAR, bench_help=HELP
    )
    receipt = plan["plan_sha256"]
    full = _write(out, _rows(out, receipt), "full")
    stored, overtaken = _held_after_storing(monkeypatch, "recording")
    recording = threading.Thread(
        target=_record, args=(server, job, full, receipt), name="recording"
    )
    recording.start()
    assert stored.wait(30)
    found = acceptance.check(out, receipt)  # the result set is stored, its summary not yet
    overtaken.set()
    recording.join()
    assert found["passes"], found["checks"]["results"]


def test_the_lock_serves_one_writer_or_many_readers_and_a_reader_creates_nothing(
    tmp_path, monkeypatch
):
    server, job, out = _frozen_job(tmp_path, monkeypatch, labels=(LABEL,))
    with records.locked(out, shared=True):
        assert not acceptance.check(out)["passes"]
    assert not (out / "evaluation").exists()  # the check of an unplanned job changes nothing
    _challenge(server, job)
    _plan_call(server, job)
    lock = out / "evaluation" / records.LOCK
    assert lock.is_file()  # the plan left the lock every later call takes
    with records.locked(out):
        with records.locked(out, shared=True), records.locked(out):
            pass  # the thread that writes may read back, and ask again
    with records.locked(out, shared=True):
        with pytest.raises(RuntimeError, match="holds the evaluation lock"):
            with records.locked(out):
                pass
    waited = []

    def reader():
        with records.locked(out, shared=True):
            waited.append("read")

    with records.locked(out):
        thread = threading.Thread(target=reader)
        thread.start()
        thread.join(0.3)
        assert thread.is_alive() and not waited  # a reader waits for the writer
    thread.join(30)
    assert waited == ["read"]


@pytest.mark.generator
def test_a_record_call_waits_for_another_process_that_holds_the_jobs_lock(tmp_path, monkeypatch):
    server, job, out, plan = _planned(tmp_path, monkeypatch)
    receipt = plan["plan_sha256"]
    results = _write(out, _rows(out, receipt))
    code = (
        "import sys, time\n"
        "from kintsugi.advisor.zeroshot import records\n"
        "with records.locked(sys.argv[1]):\n"
        "    print('held', flush=True)\n"
        "    time.sleep(1.5)\n"
    )
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    holder = subprocess.Popen(
        [sys.executable, "-c", code, str(out)], stdout=subprocess.PIPE, text=True, env=environment
    )
    try:
        assert holder.stdout.readline().strip() == "held"
        started = time.monotonic()
        recorded = _record(server, job, results, receipt)
        waited = time.monotonic() - started
    finally:
        holder.wait(60)
    assert holder.returncode == 0 and waited >= 1.0
    assert recorded["result_set"] == 1 and recorded["status"] == "checks_passed"


# --- the history of result sets ------------------------------------------------------------------


@pytest.mark.generator
def test_the_history_counts_malformed_rows_and_parity_mismatches(tmp_path, monkeypatch):
    server, job, out, plan = _planned(tmp_path, monkeypatch)
    receipt = plan["plan_sha256"]
    rows = _rows(out, receipt)
    extra = [*rows, dict(rows[0], solution_uid=1.5)]  # every planned row, and one that is not read
    _record(server, job, _write(out, extra, "extra"), receipt)
    # Every row as planned, launched on a frozen kernel the replay does not pick.
    other = [
        (
            dict(row, solution_uid=fakes.uid(LABEL, row["id"].split(":")[2], 1))
            if row["id"].endswith(":zero-shot")
            else row
        )
        for row in rows
    ]
    second = _record(server, job, _write(out, other, "other"), receipt)
    assert second["reasons"] == ["kernel match: mismatch"]
    third = _record(server, job, _write(out, rows), receipt)
    assert third["status"] == "checks_passed"
    history = [
        (item["result_set"], item["status"], item["reasons"]) for item in third["result_sets"]
    ]
    assert history == [(1, "checks_failed", 2), (2, "checks_failed", 1), (3, "checks_passed", 0)]
    assert [item["malformed"] for item in third["result_sets"]] == [1, 0, 0]
    assert [item["kernel_match"] for item in third["result_sets"]] == ["ok", "mismatch", "ok"]
    # The summary is derived. Without it the review is the same, and the acceptance check,
    # which compares the two, fails.
    (out / "evaluation/results.json").unlink()
    assert evaluation.review(out) == {k: v for k, v in third.items() if k != "job_id"}
    found = acceptance.check(out, receipt)
    assert found["checks"]["results"]["status"] == "fail"
    assert "results.json is not what" in found["checks"]["results"]["detail"]


@pytest.mark.generator
def test_replay_is_run_once_for_all_ingests(tmp_path, monkeypatch):
    server, job, out, plan = _planned(tmp_path, monkeypatch)
    receipt = plan["plan_sha256"]
    replay, calls = _replay(), []

    def counted(arch, logic_file, shapes):
        calls.append(Path(logic_file).name)
        return replay(arch, logic_file, shapes)

    monkeypatch.setattr(evaluation, "predict", counted)
    for name in ("one", "two", "three"):
        _record(server, job, _write(out, _rows(out, receipt), name), receipt)
    calls.clear()
    assert len(evaluation.review(out)["result_sets"]) == 3
    assert len(calls) == len(set(calls)) == len(fakes.LAYOUTS)


# --- what a caller's digests admit -----------------------------------------------------------


@pytest.mark.generator
def test_an_ingest_recorded_by_another_call_is_not_promoted_under_the_sessions_digest(
    tmp_path, monkeypatch
):
    server, job, out, plan = _attested(
        tmp_path, monkeypatch, acceptance_criteria=BAR, bench_help=HELP
    )
    receipt = plan["plan_sha256"]
    short = _break(_rows(out, receipt), "no-time")
    first = _record(server, job, _write(out, short, "short"), receipt)
    assert first["status"] == "checks_failed" and not _acceptance(server, job)["passes"]
    # A complete run appended outside the session, as the CLI in another process does.
    second = evaluation.record(out, _write(out, _rows(out, receipt)), plan_sha256=receipt)
    assert second["status"] == "checks_passed" and second["result_set"] == 2
    found = _acceptance(server, job)  # the session recorded result set 1
    assert found["checks"]["results"]["status"] == "fail" and not found["passes"]
    assert "result set 2 was recorded after it" in found["checks"]["results"]["detail"]
    assert not acceptance.check(out, receipt, result_set_sha256=first["result_set_sha256"])[
        "passes"
    ]
    assert acceptance.check(out, receipt, result_set_sha256=second["result_set_sha256"])["passes"]
    # The session can still append to the history that holds its result set.
    third = _record(server, job, _write(out, _rows(out, receipt), "third"), receipt)
    assert third["result_set"] == 3 and _acceptance(server, job)["passes"]


@pytest.mark.generator
def test_the_session_keeps_the_digest_of_the_call_that_recorded_last(tmp_path, monkeypatch):
    server, job, out, plan = _attested(
        tmp_path, monkeypatch, acceptance_criteria=BAR, bench_help=HELP
    )
    receipt = plan["plan_sha256"]
    full = _write(out, _rows(out, receipt), "full")
    short = _write(out, _break(_rows(out, receipt), "no-time"), "short")
    record, returned, overtaken = evaluation.record, threading.Event(), threading.Event()

    def held(*args, **kwargs):
        result = record(*args, **kwargs)
        if threading.current_thread().name == "first":
            returned.set()
            overtaken.wait(2)  # room for the other call before this one keeps its digest
        return result

    monkeypatch.setattr(evaluation, "record", held)
    found = {}

    def call(name, directory):
        found[name] = _record(server, job, directory, receipt)

    first = threading.Thread(target=call, args=("first", full), name="first")
    first.start()
    assert returned.wait(60)
    call("second", short)
    overtaken.set()
    first.join()
    assert found["first"]["result_set"] == 1 and found["second"]["result_set"] == 2
    assert server.recorded_ingests[job["job_id"]] == found["second"]["result_set_sha256"]
    # Removing the later, incomplete result set and rebuilding the summary brings nothing back.
    (out / "evaluation/result-sets/0002.json").unlink()
    summary = out / "evaluation/results.json"
    summary.write_text(json.dumps(evaluation.review(out), indent=1) + "\n")
    assert acceptance.check(out, receipt)["passes"]  # consistent to a caller that kept nothing
    rolled_back = _acceptance(server, job)
    assert rolled_back["checks"]["results"]["status"] == "fail" and not rolled_back["passes"]


def test_an_ingest_replaced_before_its_review_is_not_reported(tmp_path, monkeypatch):
    server, job, out, plan = _attested(
        tmp_path, monkeypatch, acceptance_criteria=BAR, bench_help=HELP
    )
    receipt = plan["plan_sha256"]
    write = records.atomic_write

    def restore_times(document):
        for row in document["rows"]:
            if row["id"].startswith("timing:"):
                row.setdefault("time_us", 10.0)

    def replaced(path, data, *, overwrite):
        write(path, data, overwrite=overwrite)
        if Path(path).parent.name == "result-sets":  # a writer that ignores the lock
            _rewrite(Path(path), restore_times)

    monkeypatch.setattr(records, "atomic_write", replaced)
    short = _break(_rows(out, receipt), "no-time")
    with pytest.raises(InvalidArguments, match="no stored result set has this result_set_sha256"):
        _record(server, job, _write(out, short, "short"), receipt)
    assert not (out / "evaluation/results.json").exists()
    assert job["job_id"] not in server.recorded_ingests
    assert not _acceptance(server, job)["passes"]


@pytest.mark.generator
def test_a_stored_summary_that_repeats_a_field_fails_the_promotion_check(tmp_path, monkeypatch):
    server, job, out, plan = _attested(
        tmp_path, monkeypatch, acceptance_criteria=BAR, bench_help=HELP
    )
    receipt = plan["plan_sha256"]
    recorded = _record(server, job, _write(out, _rows(out, receipt)), receipt)
    assert _acceptance(server, job)["passes"]
    summary = out / "evaluation/results.json"
    text = summary.read_text()
    assert text.startswith("{")
    summary.write_text('{\n "status": "checks_failed",' + text[1:])  # the last value would win
    found = acceptance.check(out, receipt, result_set_sha256=recorded["result_set_sha256"])
    assert found["checks"]["results"]["status"] == "fail" and not found["passes"]
    assert "duplicate JSON field" in found["checks"]["results"]["detail"]
    summary.write_text(text)
    assert acceptance.check(out, receipt, result_set_sha256=recorded["result_set_sha256"])["passes"]


@pytest.mark.parametrize("tool", ["challenge", "plan"])
def test_a_freeze_swapped_in_after_the_tools_own_check_gets_nothing_published(
    tmp_path, monkeypatch, tool
):
    server, job, out = _frozen_job(tmp_path, monkeypatch, labels=(LABEL,))
    other = Path(build(server)["result"]["out_dir"])
    if tool == "plan":
        _challenge(server, job)
    verify, calls = freeze.verify, []

    def swapped(directory):
        calls.append(directory)
        if len(calls) == 2:  # past the tool's check, at the entry of the operation
            out.rename(out.with_name(f"{out.name}-original"))
            shutil.copytree(other, out)
        return verify(directory)

    monkeypatch.setattr(freeze, "verify", swapped)
    with pytest.raises(InvalidArguments, match="not the one issued under this freeze_digest"):
        _challenge(server, job) if tool == "challenge" else _plan_call(server, job)
    assert len(calls) == 2 and not (out / "evaluation").exists()
    assert job["job_id"] not in server.issued_plans


def test_a_stored_plan_never_opens_a_dataset(tmp_path, monkeypatch):
    server, job, out, plan = _planned(tmp_path, monkeypatch, acceptance_criteria=BAR)
    sibling = tmp_path.parent / f"{tmp_path.name}-sibling.csv"
    sibling.write_text("m,n,k\n1,2,3\n")
    monkeypatch.setattr(
        evaluation, "_disclosure", lambda *_: pytest.fail("a stored plan opened a dataset")
    )
    path = out / "evaluation/plan.json"
    _rewrite(path, lambda document: document.update(dataset={"path": str(sibling), "bytes": 0}))
    found = _acceptance(server, job)["checks"]["plan"]
    assert found["status"] == "fail" and "its retained receipt names" in found["detail"]
    # With the receipt rewritten to match, the registration is still not read.
    _rewrite(
        out / "evaluation/receipt.json", lambda document: document.update(plan_sha256=_sha(path))
    )
    found = acceptance.check(out)["checks"]["plan"]
    assert found["status"] == "fail" and "holds no disclosure" in found["detail"]


@pytest.mark.generator
def test_text_that_is_not_unicode_is_a_malformed_row_and_blocks_no_later_ingest(
    tmp_path, monkeypatch
):
    server, job, out, plan = _planned(tmp_path, monkeypatch)
    receipt = plan["plan_sha256"]
    rows = _rows(out, receipt)
    directory = out.parent / "results-surrogate"
    directory.mkdir()
    uid = json.dumps(rows[0]["solution_uid"])
    (directory / "rows.json").write_text(json.dumps(rows).replace(uid, '"\\ud800"', 1))
    recorded = _record(server, job, str(directory), receipt)
    assert recorded["status"] == "checks_failed"
    named = [r for r in recorded["reasons"] if "not valid Unicode" in r]
    assert len(named) == 1 and rows[0]["id"] in named[0], recorded["reasons"][:4]
    again = _record(server, job, _write(out, rows), receipt)
    assert again["status"] == "checks_passed", again["reasons"][:4]
    # A results file whose name is not Unicode cannot be listed in a result set, so none is stored.
    named = out.parent / "results-named"
    named.mkdir()
    with open(os.path.join(os.fsencode(named), b"rows-\xff.json"), "wb") as handle:
        handle.write(json.dumps(rows).encode())
    with pytest.raises(InvalidArguments, match="the results cannot be stored: UnicodeEncodeError"):
        _record(server, job, str(named), receipt)
    stored = sorted(p.name for p in (out / "evaluation/result-sets").iterdir())
    assert stored == ["0001.json", "0002.json"]


def test_ingests_are_read_in_numeric_order():
    names = ["10000.json", "0001.json", "9999.json", "1000.json", "notes.json"]
    assert records.ordered(names) == [
        "notes.json",
        "0001.json",
        "1000.json",
        "9999.json",
        "10000.json",
    ]
