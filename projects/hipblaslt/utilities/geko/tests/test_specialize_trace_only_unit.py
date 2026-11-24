# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""--specialize from the trace and the baseline build alone.

Without --route-facts the facts come from the mask-128 record and the stock recipe: the
API route from the record kind, the bias axis from the host rule (D source, no gradient),
output amax from the recipe's AmaxDCheck predicate. Route facts, when given, may only make
a fact stricter. Break: refuse without route facts, derive a fact the trace does not show,
or let route facts widen a trace-derived fact.
"""
import json
import shlex
from pathlib import Path

import pytest

from geko.specialize import facts as facts_api
from geko.specialize.calls import load_calls
from tests.specialize_test_support import (
    build_fixture, command, input_fixture, invoke, one_solution, outputs, readme_fenced_blocks,
    readme_specialize_examples, refusal, row, write_rows,
)
from tests.test_specialize_facts_unit import checked_stock_error, stock_problem_type

BIAS = dict(bias_vector=True, call_count=3)


def trace_only(tmp_path, monkeypatch, records, run=True, out="out"):
    """Run --specialize without --route-facts on RECORDS and read the outputs."""
    if not (tmp_path / "baseline").exists():
        build_fixture(tmp_path / "baseline")
    logs, facts = input_fixture(tmp_path, records, run=run)
    args = command(tmp_path, logs.parent, facts.parent, tmp_path / out)
    index = args.index("--route-facts")
    del args[index:index + 2]
    return outputs(tmp_path / out, invoke(args, monkeypatch))


def with_route_facts(tmp_path, monkeypatch, records, out, route_changes=None):
    if not (tmp_path / "baseline").exists():
        build_fixture(tmp_path / "baseline")
    logs, facts = input_fixture(tmp_path, records, route_changes=route_changes)
    return outputs(tmp_path / out, invoke(command(tmp_path, logs.parent, facts.parent, tmp_path / out),
                                          monkeypatch))


def identity_of(tmp_path, record):
    return next(iter(load_calls(write_rows(tmp_path / "trace" / "hipblaslt_101.log", [record]))))


# --- derived facts ------------------------------------------------------------------------------

def test_ordinary_matmul_record_proves_the_api_route(tmp_path):
    route = facts_api.trace_route(identity_of(tmp_path, row()))
    assert route["call_route"] == facts_api.ORDINARY_ROUTE
    assert facts_api.proven(route, "call_route")


def test_record_of_another_function_leaves_the_api_route_unknown(tmp_path):
    ident = identity_of(tmp_path, row(function="matmul_unknown"))
    route = facts_api.trace_route(ident)
    assert not facts_api.proven(route, "call_route")
    with pytest.raises(facts_api.Refused) as caught:
        facts_api.call_facts(ident, route)
    assert caught.value.code == "missing-generation-fact"
    assert "matmul_unknown" in caught.value.reason


def test_record_without_a_function_says_it_is_not_logged(tmp_path):
    record = row()
    del record["function"]
    ident = identity_of(tmp_path, record)
    with pytest.raises(facts_api.Refused) as caught:
        facts_api.call_facts(ident, facts_api.trace_route(ident))
    assert caught.value.code == "missing-generation-fact"
    assert "function is not logged" in caught.value.reason and "UNKNOWN" not in caught.value.reason


@pytest.mark.parametrize("changes,axis", [
    (dict(bias_vector=True), "M"),
    (dict(bias_vector=False), "M"),  # the host rule holds for every D-source forward record
])
def test_d_source_bias_without_gradient_is_the_m_axis(tmp_path, changes, axis):
    route = facts_api.trace_route(identity_of(tmp_path, row(**changes)))
    assert route["bias_axis"] == axis and facts_api.proven(route, "bias_axis")
    assert facts_api.call_facts(identity_of(tmp_path, row(**changes)), route)["bias"] == (
        "M" if changes["bias_vector"] else "none")


@pytest.mark.parametrize("remove", ["bias_source", "gradient"])
def test_bias_axis_is_unknown_when_the_record_does_not_log_its_source(tmp_path, remove):
    record = row(bias_vector=True)
    del record[remove]
    ident = identity_of(tmp_path, record)
    route = facts_api.trace_route(ident)
    assert route["bias_axis"] is None and not facts_api.proven(route, "bias_axis")
    assert facts_api.call_facts(ident, route)["bias"] is facts_api.UNKNOWN


def test_output_amax_comes_from_the_recipe(tmp_path):
    ident = identity_of(tmp_path, row())
    route = facts_api.trace_route(ident)
    assert route["output_amax"] is False
    assert "AmaxDCheck" in json.dumps(route["evidence"]["output_amax"])
    facts_api.call_facts(ident, route)  # no amax refusal from the trace itself
    # ... the stock recipe decides it: an amax recipe is refused before any narrowing.
    error = checked_stock_error(tmp_path, stock_problem_type(OutputAmaxD=True))
    assert error.code == "stock-out-of-domain" and "OutputAmaxD" in error.reason
    assert checked_stock_error(tmp_path, stock_problem_type()) is None


def test_trace_only_accepts_the_logged_solution_as_the_recipe(tmp_path):
    ident = identity_of(tmp_path, row())
    route = facts_api.trace_route(ident)
    assert route["runtime_route"] == facts_api.TRACE_ROUTE
    facts_api.call_facts(ident, route)


# --- route facts only make a fact stricter ------------------------------------------------------

def test_route_facts_do_not_widen_an_unknown_bias_axis(tmp_path):
    record = row(bias_vector=True)
    del record["bias_source"]
    ident = identity_of(tmp_path, record)
    entry = {"call_route": facts_api.ORDINARY_ROUTE, "bias_axis": "M", "output_amax": False,
             "runtime_route": facts_api.HEURISTIC_ROUTE,
             "evidence": {k: ["x"] for k in ("call_route", "bias_axis", "output_amax", "runtime_route")}}
    route = facts_api.documented_route(entry, ident)
    assert not facts_api.proven(route, "bias_axis")
    assert facts_api.call_facts(ident, route)["bias"] is facts_api.UNKNOWN
    assert entry["bias_axis"] == "M", "the route-facts document itself is not modified"


@pytest.mark.parametrize("axis", ["N", "both", "sideways"])
@pytest.mark.parametrize("remove", ["bias_source", "gradient"])
def test_route_facts_rejecting_bias_axis_still_refuses_when_the_trace_axis_is_unknown(tmp_path, axis, remove):
    record = row(bias_vector=True)
    del record[remove]
    ident = identity_of(tmp_path, record)
    entry = {"call_route": facts_api.ORDINARY_ROUTE, "bias_axis": axis, "output_amax": False,
             "runtime_route": facts_api.HEURISTIC_ROUTE,
             "evidence": {k: ["x"] for k in ("call_route", "bias_axis", "output_amax", "runtime_route")}}
    with pytest.raises(facts_api.Refused) as caught:
        facts_api.call_facts(ident, facts_api.documented_route(entry, ident))
    assert caught.value.code == "bias-axis" and repr(axis) in caught.value.reason


def test_route_facts_rejecting_api_route_still_refuses_when_the_trace_route_is_unknown(tmp_path):
    ident = identity_of(tmp_path, row(function="matmul_unknown"))
    entry = {"call_route": "grouped GEMM API", "output_amax": False, "runtime_route": facts_api.HEURISTIC_ROUTE,
             "evidence": {k: ["x"] for k in ("call_route", "output_amax", "runtime_route")}}
    with pytest.raises(facts_api.Refused) as caught:
        facts_api.call_facts(ident, facts_api.documented_route(entry, ident))
    assert caught.value.code == "grouped"


def test_route_facts_do_not_widen_an_unknown_api_route(tmp_path):
    ident = identity_of(tmp_path, row(function="matmul_unknown"))
    entry = {"call_route": facts_api.ORDINARY_ROUTE, "output_amax": False,
             "runtime_route": facts_api.HEURISTIC_ROUTE,
             "evidence": {k: ["x"] for k in ("call_route", "output_amax", "runtime_route")}}
    with pytest.raises(facts_api.Refused) as caught:
        facts_api.call_facts(ident, facts_api.documented_route(entry, ident))
    assert caught.value.code == "missing-generation-fact"


def test_a_missing_route_facts_entry_stays_refused(tmp_path):
    ident = identity_of(tmp_path, row())
    assert facts_api.documented_route(None, ident) is None
    with pytest.raises(facts_api.Refused):
        facts_api.call_facts(ident, None)


def test_a_route_facts_document_cannot_claim_the_trace_only_runtime_route(tmp_path):
    ident = identity_of(tmp_path, row())
    entry = {"call_route": facts_api.ORDINARY_ROUTE, "output_amax": False,
             "runtime_route": facts_api.TRACE_ROUTE,
             "evidence": {k: ["x"] for k in ("call_route", "output_amax", "runtime_route")}}
    with pytest.raises(facts_api.Refused) as caught:
        facts_api.call_facts(ident, facts_api.documented_route(entry, ident))
    assert caught.value.code == "runtime-route-unproven"


# --- end to end ---------------------------------------------------------------------------------

@pytest.mark.usefixtures("tensilelite_sys_path")
@pytest.mark.parametrize("run", [True, False])
def test_trace_alone_generates_with_or_without_run_json(tmp_path, monkeypatch, run):
    result = trace_only(tmp_path, monkeypatch, [row(call_count=7)], run=run)
    assert result["code"] == 0 and result["refusals"] == []
    assert len(result["logic"]) == 1
    assert result["manifest"]["build"]["trace_fingerprints"] == {"fixture-on": "verified" if run else "unverified"}
    assert {r["api_path"] for r in result["calls"]} == {"gemm"}
    assert {r["extra_outputs"] for r in result["calls"]} == {"none"}


@pytest.mark.usefixtures("tensilelite_sys_path")
def test_trace_alone_narrows_the_m_axis_bias_type(tmp_path, monkeypatch):
    result = trace_only(tmp_path, monkeypatch, [row(**BIAS)])
    assert result["code"] == 0
    assert one_solution(result)["ProblemType"]["BiasDataTypeList"] == [7]
    assert [r["bias"] for r in result["calls"]] == ["M"]


@pytest.mark.usefixtures("tensilelite_sys_path")
def test_route_facts_stricter_route_still_refuses(tmp_path, monkeypatch):
    result = with_route_facts(tmp_path, monkeypatch, [row(call_count=5)], "out",
                              route_changes={"call_route": "grouped GEMM API"})
    refusal(result, 5, "grouped")


# With --route-facts given, a configuration without a matching document is refused as before;
# the trace-derived facts apply only when no --route-facts option is given at all.
@pytest.mark.usefixtures("tensilelite_sys_path")
def test_route_facts_without_a_document_for_the_configuration_refuses(tmp_path, monkeypatch):
    build_fixture(tmp_path / "baseline")
    logs, facts = input_fixture(tmp_path, [row(call_count=7)])
    doc = json.loads(facts.read_text())
    doc["run_configuration"] = "another-configuration"
    facts.write_text(json.dumps(doc))
    result = outputs(tmp_path / "out", invoke(command(tmp_path, logs.parent, facts.parent, tmp_path / "out"),
                                              monkeypatch))
    entry = refusal(result, 7, "missing generation fact: route")
    assert entry["code"] == "missing-generation-fact"
    assert not result["logic"]


# Unit-level acceptance: the same input with and without route facts gives byte-identical
# logic files and calls.csv, and the same manifest apart from its timings.
@pytest.mark.usefixtures("tensilelite_sys_path")
def test_trace_only_output_equals_output_with_route_facts(tmp_path, monkeypatch):
    records = [row(call_count=7), row(N="619", **BIAS)]
    documented = with_route_facts(tmp_path, monkeypatch, records, "with")
    traced = trace_only(tmp_path, monkeypatch, records, out="without")
    assert documented["code"] == traced["code"] == 0
    assert (tmp_path / "with" / "calls.csv").read_bytes() == (tmp_path / "without" / "calls.csv").read_bytes()
    with_logic = sorted((tmp_path / "with" / "logic").rglob("*.yaml"))
    without_logic = sorted((tmp_path / "without" / "logic").rglob("*.yaml"))
    assert [p.name for p in with_logic] == [p.name for p in without_logic] and len(with_logic) == 2
    assert [p.read_bytes() for p in with_logic] == [p.read_bytes() for p in without_logic]
    for result in (documented, traced):
        del result["manifest"]["timings_seconds"]
    assert documented["manifest"] == traced["manifest"]


# The README's first specialize command needs only the trace, the baseline and the arch.
@pytest.mark.usefixtures("tensilelite_sys_path")
def test_readme_one_command_specializes_from_the_trace_alone(tmp_path, monkeypatch):
    build_fixture(tmp_path / "baseline")
    logs, _ = input_fixture(tmp_path, [row()])
    args = readme_specialize_examples((Path(__file__).parents[1] / "README.md").read_text())[0]
    assert "--route-facts" not in args
    out = tmp_path / "out"
    for flag, value in {"--workload-log": str(logs.parent), "--hipblaslt": str(tmp_path / "baseline"),
                        "--workdir": str(out)}.items():
        args[args.index(flag) + 1] = value
    result = outputs(out, invoke(args, monkeypatch))
    assert result["code"] == 0 and result["refusals"] == [] and len(result["logic"]) == 1


# The optional route-facts commands use the setup's $W paths and create the API trace directory
# (the hipBLASLt logger does not create it).
def test_readme_route_facts_commands_use_the_setup_paths():
    blocks = [block for _, block in readme_fenced_blocks((Path(__file__).parents[1] / "README.md").read_text())
              if "route-facts" in block and "HIPBLASLT_LOG_MASK=16" in block]
    assert len(blocks) == 1
    lines = blocks[0].replace("\\\n", " ").splitlines()
    log_file = next(t for line in lines for t in line.split() if t.startswith("HIPBLASLT_LOG_FILE="))
    log_dir = log_file.split("=", 1)[1].rsplit("/", 1)[0]
    assert log_dir.startswith("$W/")
    mkdirs = [i for i, line in enumerate(lines) if line.startswith("mkdir -p") and log_dir in line.split()]
    logs = [i for i, line in enumerate(lines) if "HIPBLASLT_LOG_FILE=" in line]
    assert mkdirs and mkdirs[0] < logs[0], "the API trace directory is created before the run"
    tokens = shlex.split(next(line for line in lines if " route-facts " in line), comments=True)
    paths = [tokens[tokens.index("route-facts") + 1], tokens[tokens.index("--api-log") + 1],
             tokens[tokens.index("--out") + 1]]
    assert all(p.startswith("$W/") for p in paths), paths
    assert tokens[tokens.index("--api-log") + 1] == log_dir
