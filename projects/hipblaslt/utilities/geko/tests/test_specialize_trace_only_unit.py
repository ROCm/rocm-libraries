# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""--specialize from the trace and the baseline build alone.

The facts come from the mask-128 record and the stock recipe: the API route from the
record's function, the bias axis from the host rule (D source, no gradient), output
amax from the recipe's AmaxDCheck predicate. Break: accept a record whose function is
not matmul, derive a fact the trace does not show, or read a file beside the trace.
"""
import json
from pathlib import Path

import pytest

from geko.specialize import facts as facts_api
from geko.specialize.calls import load_calls
from tests.specialize_test_support import (
    build_fixture, command, input_fixture, invoke, one_solution, outputs, readme_specialize_examples, row,
    write_rows,
)
from tests.test_specialize_facts_unit import checked_stock_error, stock_problem_type

BIAS = dict(bias_vector=True, call_count=3)


def trace_only(tmp_path, monkeypatch, records):
    """Run --specialize on RECORDS and read the outputs."""
    build_fixture(tmp_path / "baseline")
    logs = input_fixture(tmp_path, records)
    return outputs(tmp_path / "out", invoke(command(tmp_path, logs.parent, tmp_path / "out"), monkeypatch))


def identity_of(tmp_path, record):
    return next(iter(load_calls(write_rows(tmp_path / "trace" / "hipblaslt_101.log", [record]))))


# --- derived facts ------------------------------------------------------------------------------

def test_record_of_another_function_is_a_route_refusal(tmp_path):
    with pytest.raises(facts_api.Refused) as caught:
        facts_api.call_facts(identity_of(tmp_path, row(function="matmul_unknown")))
    assert caught.value.code == "route"
    assert "route" in caught.value.reason and "matmul_unknown" in caught.value.reason


def test_record_without_a_function_is_a_missing_route(tmp_path):
    record = row()
    del record["function"]
    with pytest.raises(facts_api.Refused) as caught:
        facts_api.call_facts(identity_of(tmp_path, record))
    assert caught.value.code == "missing-generation-fact"
    assert "route" in caught.value.reason
    assert "function is not logged" in caught.value.reason and "UNKNOWN" not in caught.value.reason


@pytest.mark.parametrize("changes,bias", [
    (dict(bias_vector=True), "M"),
    (dict(bias_vector=False), "none"),
])
def test_d_source_bias_without_gradient_is_the_m_axis(tmp_path, changes, bias):
    assert facts_api.call_facts(identity_of(tmp_path, row(**changes)))["bias"] == bias


@pytest.mark.parametrize("remove", ["bias_source", "gradient"])
def test_bias_axis_is_unknown_when_the_record_does_not_log_its_source(tmp_path, remove):
    record = row(bias_vector=True)
    del record[remove]
    assert facts_api.call_facts(identity_of(tmp_path, record))["bias"] is facts_api.UNKNOWN


def test_output_amax_comes_from_the_recipe(tmp_path):
    # The trace has no amax fact: the stock recipe decides it, and an amax recipe is
    # refused before any narrowing.
    error = checked_stock_error(tmp_path, stock_problem_type(OutputAmaxD=True))
    assert error.code == "stock-out-of-domain" and "OutputAmaxD" in error.reason
    assert checked_stock_error(tmp_path, stock_problem_type()) is None


# --- end to end ---------------------------------------------------------------------------------

# A run.json beside a trace is not input: it neither names nor refuses the configuration,
# which is named by its directory. Break: read run.json as before.
@pytest.mark.usefixtures("tensilelite_sys_path")
@pytest.mark.parametrize("form", ["file", "configuration", "parent"])
@pytest.mark.parametrize("content", [
    json.dumps({"status": "running", "mode": "startup", "run_configuration": "renamed"}),
    "{ not JSON\n",
], ids=["incomplete", "malformed"])
def test_trace_alone_generates_and_ignores_a_stray_run_json(form, content, tmp_path, monkeypatch):
    build_fixture(tmp_path / "baseline")
    logs = input_fixture(tmp_path, [row(call_count=7)])
    (logs / "run.json").write_text(content)
    workload = {"file": logs / "hipblaslt_101.log", "configuration": logs, "parent": logs.parent}[form]
    out = tmp_path / "out"
    result = outputs(out, invoke(command(tmp_path, workload, out), monkeypatch))
    assert result["code"] == 0 and result["refusals"] == []
    assert len(result["logic"]) == 1
    assert [(c["run_configuration"], c["call_count"]) for c in result["manifest"]["calls"]] == [("fixture-on", 7)]
    assert [r["run_configuration"] for r in result["calls"]] == ["fixture-on"]
    assert {r["api_path"] for r in result["calls"]} == {"gemm"}
    assert {r["extra_outputs"] for r in result["calls"]} == {"none"}


@pytest.mark.usefixtures("tensilelite_sys_path")
def test_trace_alone_narrows_the_m_axis_bias_type(tmp_path, monkeypatch):
    result = trace_only(tmp_path, monkeypatch, [row(**BIAS)])
    assert result["code"] == 0
    assert one_solution(result)["ProblemType"]["BiasDataTypeList"] == [7]
    assert [r["bias"] for r in result["calls"]] == ["M"]


# The README's first specialize command needs only the trace, the baseline and the arch.
@pytest.mark.usefixtures("tensilelite_sys_path")
def test_readme_one_command_specializes_from_the_trace_alone(tmp_path, monkeypatch):
    build_fixture(tmp_path / "baseline")
    logs = input_fixture(tmp_path, [row()])
    args = readme_specialize_examples((Path(__file__).parents[1] / "README.md").read_text())[0]
    out = tmp_path / "out"
    for flag, value in {"--workload-log": str(logs.parent), "--hipblaslt": str(tmp_path / "baseline"),
                        "--workdir": str(out)}.items():
        args[args.index(flag) + 1] = value
    result = outputs(out, invoke(args, monkeypatch))
    assert result["code"] == 0 and result["refusals"] == [] and len(result["logic"]) == 1
