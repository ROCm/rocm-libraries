# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Generic trace ingestion through the CLI: per-call versus whole-input refusal.

Unsupported observations are counted refusals that keep good calls; a configuration
without calls is a configuration error that keeps the other configurations;
malformed or mixed-mask input refuses the whole run and replaces stale outputs.
"""
import pytest
import yaml

from tests.specialize_test_support import (
    CALL_DATA, configured, generated, input_fixture, one_solution, refusal, row, specialize,
)

pytestmark = pytest.mark.usefixtures("tensilelite_sys_path")


@pytest.mark.parametrize("missing", ["solution_Name", "kernel_name", "both"])
def test_roccroller_missing_names_refuses_only_that_call(missing, tmp_path, monkeypatch):
    good, unsupported = row(call_count=3), row(call_count=7, N=619)
    for field in (["solution_Name", "kernel_name"] if missing == "both" else [missing]):
        del unsupported[field]
    result = generated(tmp_path, configured(tmp_path, [good, unsupported]), monkeypatch)
    refusal(result, 7, "RocRoller")
    assert len(result["logic"]) == 1
    assert [c["call_count"] for c in result["manifest"]["calls"]] == [3]


# Break: upgrade an old-profile record to host mode while writing CSV/manifest.
def test_record_without_extended_profile_generates_without_pointer_narrowing(tmp_path, monkeypatch):
    record = dict(yaml.load((CALL_DATA / "mask128_without_extended_fields.yaml").read_text(), Loader=yaml.BaseLoader)[0])  # nosec B506
    # Re-bind the old observation to this fixture build's recipe explicitly.
    matched = row("f32")
    for field in ("solution_index", "solution_Name", "kernel_name"):
        record[field] = matched[field]
    result = specialize(tmp_path, [record], monkeypatch)
    assert result["code"] == 0
    assert len(result["calls"]) == 1
    logic = one_solution(result)
    assert logic["ProblemType"]["UseBeta"] is True
    assert logic["ProblemType"]["UseScaleAlphaVec"] == 1
    entry = result["manifest"]["calls"][0]
    assert "pointer_mode" not in entry["identity"]
    assert {"UseBeta", "UseScaleAlphaVec"} <= {n["fact"] for n in entry["facts_not_applied"]}


# A configuration whose logs hold no call record (empty, [] or comments only) is one
# configuration error; the healthy configuration beside it is still generated.
# Break: drop the empty configuration silently, refuse the whole run, or exit 0.
@pytest.mark.parametrize("text", ["", "[]\n", "# producer logged zero calls\n"],
                         ids=["empty", "sequence", "comments"])
def test_configuration_without_calls_is_an_error_beside_a_generated_one(text, tmp_path, monkeypatch):
    logs = configured(tmp_path, [row(call_count=3)], cfg="healthy")
    (input_fixture(tmp_path, [], cfg="thin") / "hipblaslt_101.log").write_text(text)
    result = generated(tmp_path, logs, monkeypatch)
    assert result["code"] == 1, "a configuration without calls is an error"
    assert [(c["run_configuration"], c["call_count"], c["status"]) for c in result["manifest"]["calls"]] == [
        ("healthy", 3, "generated")]
    assert [(c["run_configuration"], c["call_count"], c["status"]) for c in result["calls"]] == [
        ("healthy", "3", "generated")]
    assert len(result["logic"]) == 1
    error, = result["manifest"]["configuration_errors"]
    assert (error["run_configuration"], error["call_count"], error["code"]) == ("thin", 0, "no-calls")
    entry, = result["refusals"]
    assert entry["identity"] is None and entry["code"] == "no-calls" and entry["call_count"] == 0
    assert entry["run_configuration"] == "thin" and entry["reason"]


# Break: skip bad records for a shrunken "successful" corpus, or return early and
# leave a previous run's corpus/manifest/logic in a reused workdir. User files stay.
@pytest.mark.parametrize("defect", ["grouped", "mask64", "unparseable"])
def test_whole_input_failure_replaces_stale_outputs_in_reused_workdir(defect, tmp_path, monkeypatch, capsys):
    logs = configured(tmp_path, [row()])
    before = generated(tmp_path, logs, monkeypatch)
    assert before["code"] == 0
    assert len(before["calls"]) == len(before["manifest"]["calls"]) == len(before["logic"]) == 1
    assert before["refusals"] == []
    out = tmp_path / "out"
    owned_elsewhere = out / "user-owned.txt"
    owned_elsewhere.write_text("preserve this user artifact\n")
    trace = logs / "hipblaslt_101.log"
    if defect == "grouped":
        # Producer-shaped unsupported grouped syntax (unquoted commas).
        trace.write_text(trace.read_text() + "- { function: grouped_matmul, M: 128,256, N: 128,256, call_count: 7 }\n")
    elif defect == "mask64":
        trace.write_text(trace.read_text() + (CALL_DATA / "producer_mask64.yaml").read_text())
    else:
        trace.write_text(trace.read_text() + "- { broken\n")
    capsys.readouterr()
    after = generated(tmp_path, logs, monkeypatch)
    assert after["code"] != 0
    assert not (out / "calls.csv").exists(), "whole-input failure must remove the stale corpus"
    assert not (out / "specialize_manifest.json").exists()
    assert not (out / "logic").exists()
    assert len(after["refusals"]) == 1
    entry = after["refusals"][0]
    assert entry["file"] == str(trace)
    assert entry["reason"]
    assert "call_count" not in entry, "malformed input has no trustworthy call count"
    assert owned_elsewhere.read_text() == "preserve this user artifact\n"
    if defect == "grouped":
        text = capsys.readouterr()
        assert "grouped" in (text.out + text.err).lower()
