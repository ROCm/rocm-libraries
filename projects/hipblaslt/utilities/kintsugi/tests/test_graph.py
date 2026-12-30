# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The optimization graph states only what a report records or what follows from it."""

import math
import re
import shlex
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from tensilelite.Kintsugi.parameters import tunable_parameters

from .. import decision, structure
from ..cli import arguments, main
from ..graph import (
    EDGE_TYPES,
    EVIDENCE,
    GUARDS,
    NODE_TYPES,
    PROVENANCES,
    SCHEMA,
    SPLIT_WORKSPACE_LIMIT,
    TIERS,
    build_graph,
    build_graphs,
    decode_solution_name,
    read_logic,
    summary_lines,
)
from ..logic_patch import LogicText, unified_diff
from ..queue import prioritize
from ..schema import SchemaError, decode, encode, report_digest, sha256
from . import cases
from .cases import DIRECTIONAL, NON_DIRECTIONAL, candidates, edit, predictions
from .test_cache_export import measured
from .test_structure import Scorer

HIPBLASLT = Path(__file__).resolve().parents[3]
FIXTURES = Path(__file__).parent / "fixtures"
NAME = (
    "Cijk_Ailk_Bljk_HHS_BH_UserArgs_MT128x64x32_MI16x16x1_SN_LDSB1_GSU1_GSUAMB_GSUC0_K1_PGR2_"
    "PLR1_SK0_SU32_SUM1_SUS256_WG32_4_1_WGM8_WGMXCC1_WGMXCCGn1"
)
SPLIT = DIRECTIONAL.name
MAPPING = NON_DIRECTIONAL.name


def split(index, before=1, after=2, **changes):
    """A split of an ordinary kernel, with the workspace state the generator reports."""
    changes.setdefault("derived_changes", {"WorkspaceCheck": [[4, 0, before], [4, 0, after]]})
    changes.setdefault("solution_name", NAME)
    return edit(index, before=before, after=after, **changes)


def report_for(*edits, unresolved=(), **options):
    plan = candidates(*edits)
    plan["unresolved"] = list(unresolved)
    report = prioritize(plan, predictions(plan), **options)
    report["report_sha256"] = report_digest(report)
    return report


def timed(report, proposal, edited, *, baseline=100.0, spread=0.0, **changes):
    """Attach a benchmark record whose verdict the real decision code computes."""
    offsets = (-2 * spread, -spread, 0.0, spread, 2 * spread)
    record = dict(
        schema="kintsugi.measurement/1",
        edit_id=proposal["id"],
        verifier="bench",
        noise_floor_pct=1.0,
        max_spread_pct=5.0,
        timing_status=dict(converged=10, stable=0, noisy=0),
        bitwise_ok=None,
        repeats=5,
        relaunches=0,
        device=dict(id="0", name="test device"),
        incumbent=dict(solution_index=40 + proposal["solution_index"]),
        commands=dict(probe=["-m", "1"], baseline=["-m", "1"], edited=["-m", "1", "--splitk", "2"]),
        pairs_us=[dict(baseline=baseline, edited=edited * (1 + offset)) for offset in offsets],
    )
    record.update(changes)
    record.update(decision.replay(record))
    report["measurements"].append(record)
    report.update(verifier="bench", noise_floor_pct=1.0)
    report["environment"] = dict(
        bench_sha256="c" * 64,
        hipblaslt_build="test",
        gcn_arch_name="gfx1201",
        compute_units=32,
        devices=[record["device"]],
    )
    return record


def untimed(report, proposal, outcome, detail):
    record = timed(report, proposal, 100.0)
    for (
        name
    ) in "pairs_us baseline_median_us edited_median_us ln_ratio sd_log dispersion_log".split():
        del record[name]
    record.update(decision=outcome, detail=detail)
    return record


def by_id(items):
    return {item["id"]: item for item in items}


def record_of(graph, proposal):
    return next(item for item in graph["edits"] if item["id"] == proposal["id"])


def trace_of(graph, proposal):
    return {
        entry["constraint"].partition(":")[2]: entry
        for entry in record_of(graph, proposal)["legality"]["trace"]
    }


def edges(graph, kind, **match):
    return [
        edge
        for edge in graph["edges"]
        if edge["type"] == kind and all(edge.get(key) == value for key, value in match.items())
    ]


def test_graph_is_typed_closed_and_repeatable():
    removal, change = edit(0), edit(0, parameter=NON_DIRECTIONAL, before=8, after=1)
    report = report_for(removal, change, edit(1, legal=False, reject_reasons=["no LDS room"]))
    saved = deepcopy(report)
    graph = build_graph(report)
    assert report == saved
    assert encode(graph) == encode(build_graph(deepcopy(report)))
    assert graph["schema"] == SCHEMA == "kintsugi.graph/2"
    assert {
        "tiers",
        "provenances",
        "evidence_classes",
        "nodes",
        "edges",
        "parameter_domains",
        "constraints",
        "edits",
        "runnable_commands",
        "summary_index",
    } <= graph.keys()
    nodes = by_id(graph["nodes"])
    assert len(nodes) == len(graph["nodes"])
    assert {node["type"] for node in graph["nodes"]} <= set(NODE_TYPES)
    assert {edge["type"] for edge in graph["edges"]} <= set(EDGE_TYPES)
    assert [tier["name"] for tier in graph["tiers"]] == list(TIERS) == ["runtime", "compile_time"]
    assert [item["name"] for item in graph["provenances"]] == list(PROVENANCES)
    assert [item["name"] for item in graph["evidence_classes"]] == list(EVIDENCE)
    for item in [*graph["nodes"], *graph["edges"], *graph["edits"]]:
        assert item["tier"] in TIERS and item["provenance"] in PROVENANCES, item
    assert {node["tier"] for node in graph["nodes"] if node["type"] == "parameter"} == {"runtime"}
    assert graph["source"]["structure"] is None
    assert graph["command_template"]["structural"] is None
    assert all(edge["source"] in nodes and edge["target"] in nodes for edge in graph["edges"])
    keys = [(edge["type"], edge["source"], edge["target"]) for edge in graph["edges"]]
    assert len(set(keys)) == len(keys)
    counts = graph["summary_index"]["counts"]
    assert sum(counts["nodes"].values()) == len(nodes)
    assert sum(counts["edges"].values()) == len(graph["edges"])
    for kind, items in (("nodes", graph["nodes"]), ("edges", graph["edges"])):
        assert sum(counts["tiers"][kind].values()) == len(items)
        assert sum(counts["provenance"][kind].values()) == len(items)
    assert counts["tiers"]["edits"] == dict(runtime=3) and counts["evidence"]["compile_time"] == {}
    assert sum(counts["evidence"]["runtime"].values()) == 3


def test_layers_follow_problem_kernel_parameter_edit_outcome():
    removal, change = edit(3), edit(3, parameter=NON_DIRECTIONAL, before=8, after=1)
    graph = build_graph(report_for(removal, change))
    nodes = by_id(graph["nodes"])
    assert (
        nodes["problem:3"] | dict(m=16, n=64, k=1024, batch=1, arch="gfx1201") == nodes["problem:3"]
    )
    assert edges(graph, "selects", source="problem:3", target="solution:3")
    for name in tunable_parameters():
        assert edges(graph, "configures", source="solution:3", target=f"parameter:3:{name}")
    item = record_of(graph, removal)
    assert (item["problem"], item["solution"]) == ("problem:3", "solution:3")
    assert item["parameter"] == f"parameter:3:{SPLIT}" and item["selector"] == f"3:{SPLIT}"
    assert nodes[item["node"]]["edit"] == removal["id"] and nodes[item["node"]]["rows"] == [3]
    proposal = edges(graph, "proposes", source=item["parameter"], target=item["node"])
    assert proposal[0] | {"from": 2, "to": 1, "direction": "removal"} == proposal[0]
    assert edges(graph, "outcome", source=item["node"], target="outcome:queued")
    assert nodes[item["parameter"]]["launch_values"] == [dict(value=2, rows=[3])]
    assert item["override"] == dict(bench_option="--splitk", cache_column="gsu", value=1)


def test_parameter_domains_come_from_the_parameter_table():
    graph = build_graph(report_for(edit(0), edit(1, parameter=NON_DIRECTIONAL, before=8, after=1)))
    domains = {domain["name"]: domain for domain in graph["parameter_domains"]}
    assert domains.keys() == tunable_parameters().keys()
    for name, parameter in tunable_parameters().items():
        domain = domains[name]
        assert (domain["minimum"], domain["maximum"]) == (parameter.minimum, parameter.maximum)
        assert (domain["neutral"], domain["alternative"]) == (
            parameter.neutral,
            parameter.alternative,
        )
        assert domain["bench_option"] == parameter.bench_option
        assert all(parameter.accepts(value) for value in domain["values"])
        assert {parameter.neutral, parameter.alternative} <= set(domain["values"])
    assert domains[SPLIT]["incumbent_values"] == [dict(value=2, edits=1)]
    assert "constraint:override-range" in domains[MAPPING]["constraints"]


def test_planning_guards_say_why_an_edit_is_not_measured():
    illegal = edit(0, legal=False, reject_reasons=["LDS size exceeds 64 KiB", "bad tile"])
    fixed = edit(1, runtime_expressible=False)
    addition = edit(2, before=1, after=2)
    beyond = edit(3, rows=4096)
    queued = edit(4, rows=1)
    report = report_for(illegal, fixed, addition, beyond, queued, limit=1)
    graph = build_graph(report)
    statuses = {item["id"]: item["status"] for item in graph["edits"]}
    assert statuses == {
        illegal["id"]: "illegal",
        fixed["id"]: "blocked",
        addition["id"]: "not_queued",
        beyond["id"]: "not_queued",
        queued["id"]: "queued",
    }
    rejected = trace_of(graph, illegal)["generator-legality"]
    assert (
        rejected["status"] == "fail" and rejected["reason"] == "LDS size exceeds 64 KiB; bad tile"
    )
    assert "queue-policy" not in trace_of(graph, illegal)
    assert DIRECTIONAL.support_flag in trace_of(graph, fixed)["runtime-support"]["reason"]
    assert trace_of(graph, addition)["queue-policy"]["reason"] == "Addition excluded by default"
    assert trace_of(graph, beyond)["queue-limit"]["reason"] == "Beyond the first 1 queued edits"
    assert all(entry["status"] == "pass" for entry in trace_of(graph, queued).values())
    node = record_of(graph, illegal)["node"]
    stop = edges(graph, "blocked_by", source=node, target="constraint:generator-legality")
    assert stop[0]["reason"] == rejected["reason"] and stop[0]["stage"] == "plan"
    assert edges(graph, "satisfies", source=node, target="constraint:override-range")
    assert not record_of(graph, illegal)["measurable"] and not record_of(graph, illegal)["commands"]
    assert record_of(graph, illegal)["legality"]["blockers"] == ["constraint:generator-legality"]
    blockers = {item["constraint"]: item for item in graph["summary_index"]["blockers"]}
    assert blockers["constraint:generator-legality"]["edits"] == [node]
    summaries = [item["summary"] for item in graph["summary_index"]["bottlenecks"]]
    assert any("LDS size exceeds 64 KiB" in text for text in summaries)
    assert not any("Queue" in text for text in summaries)


def test_selection_is_reported_as_the_reason_other_edits_wait():
    chosen, other = edit(0, before=1, after=2), edit(1)
    report = report_for(chosen, other, selection=[f"0:{SPLIT}"])
    graph = build_graph(report)
    assert graph["source"]["selection"] == [f"0:{SPLIT}"]
    assert record_of(graph, chosen)["status"] == "queued"
    assert trace_of(graph, other)["queue-policy"]["reason"] == "Not selected"
    queue = next(command for command in graph["runnable_commands"] if command["id"] == "measure")
    assert queue["argv"][queue["argv"].index("--edit") + 1] == f"0:{SPLIT}"
    assert "--include-additions" not in queue["argv"]


def test_split_workspace_guard_matches_the_runtime_cap():
    small = split(0, rows=1024)
    large = split(1, rows=1048576)
    large["problem"].update(n=128)
    removal = split(2, before=4, after=1, rows=1048576)
    graph = build_graph(report_for(small, large, removal, include_additions=True))
    passed, failed = (
        trace_of(graph, small)["split-workspace"],
        trace_of(graph, large)["split-workspace"],
    )
    assert passed | dict(status="pass", observed=1024 * 64 * 4 * 2, predicted=True) == passed
    assert failed["status"] == "fail" and failed["observed"] == 1048576 * 128 * 4 * 2
    assert failed["limit"] == SPLIT_WORKSPACE_LIMIT and "1024 MiB" in failed["reason"]
    assert record_of(graph, large)["status"] == "blocked"
    assert trace_of(graph, removal)["split-workspace"]["observed"] == 0


def test_split_workspace_limit_is_the_cap_the_library_compiles_in():
    header = HIPBLASLT / "tensilelite/include/Tensile/ContractionTaskPredicates.hpp"
    define = re.search(r"#define MAX_GSU_WORKSPACE_SIZE (.+)", header.read_text()).group(1)
    assert math.prod(int(factor) for factor in define.split("*")) == SPLIT_WORKSPACE_LIMIT


def test_workspace_guard_needs_the_bytes_per_element():
    unknown = edit(0, before=1, after=2)
    graph = build_graph(report_for(unknown, include_additions=True))
    assert "split-workspace" not in trace_of(graph, unknown)
    assert not [item for item in graph["constraints"] if item["id"] == "derived:split_workspace"]


def test_launch_geometry_follows_the_solution_name():
    assert decode_solution_name(NAME) == {
        "MacroTile0": 128,
        "MacroTile1": 64,
        "DepthU": 32,
        "WorkGroup": [32, 4, 1],
        "NumThreads": 128,
        "GlobalSplitU": 1,
        "WorkGroupMapping": 8,
        "StreamK": 0,
        "StaggerU": 32,
        "PrefetchGlobalRead": 2,
        "PrefetchLocalRead": 1,
        "1LDSBuffer": 1,
        "GlobalSplitUAlgorithm": "MultipleBuffer",
    }
    assert decode_solution_name("GSUn1_WGM0")["GlobalSplitU"] == -1
    assert decode_solution_name("incumbent") == {}
    proposal = split(0, rows=1000)
    proposal["problem"].update(n=130, k=4096, batch=2)
    report = report_for(proposal, include_additions=True)
    report["compute_units"] = 32
    graph = build_graph(report)
    launch = by_id(graph["nodes"])["problem:0"]["launch"]
    assert launch == {
        "tiles": [8, 3],
        "tile_grid": 48,
        "split": 1,
        "workgroups": 48,
        "grid_occupancy": 1.5,
        "summation_loops": 128.0,
        "depth_loops": 128.0,
        "partial_tiles": [True, True],
    }
    changes = {item["quantity"]: item for item in record_of(graph, proposal)["derived_changes"]}
    assert (changes["derived:workgroups"]["before"], changes["derived:workgroups"]["after"]) == (
        48,
        96,
    )
    assert changes["derived:grid_occupancy"]["after"] == 3.0
    assert changes["derived:summation_loops"]["after"] == 64.0
    assert changes["derived:split_workspace"]["after"] == 1000 * 130 * 2 * 4 * 2
    assert changes["derived:state:WorkspaceCheck"]["after"] == [4, 0, 2]
    node = record_of(graph, proposal)["node"]
    moved = edges(graph, "perturbs", source=node, target="derived:workgroups")[0]
    assert (moved["before"], moved["after"]) == (48, 96)
    coupled = edges(graph, "couples_to", source=f"parameter:0:{SPLIT}")
    assert {edge["target"]: edge["relation"] for edge in coupled} == {
        "derived:workgroups": "scales",
        "derived:grid_occupancy": "scales",
        "derived:summation_loops": "divides",
        "derived:split_workspace": "scales",
        "derived:state:WorkspaceCheck": "changes",
    }
    assert graph["source"]["compute_units"] == dict(value=32, source="plan")
    formulas = {item["id"]: item for item in graph["constraints"] if item["kind"] == "derived"}
    assert formulas["derived:grid_occupancy"]["formula"] == "workgroups / compute units"
    # An automatic split that no edit of the row resolves leaves what depends on it unknown.
    remapped = edit(
        0,
        parameter=NON_DIRECTIONAL,
        before=8,
        after=1,
        rows=1000,
        solution_name=NAME.replace("_GSU1_", "_GSUn1_"),
    )
    launch = by_id(build_graph(report_for(remapped))["nodes"])["problem:0"]["launch"]
    assert launch == {
        "tiles": [8, 1],
        "tile_grid": 8,
        "split": None,
        "workgroups": None,
        "grid_occupancy": None,
        "summation_loops": None,
        "depth_loops": 32.0,
        "partial_tiles": [True, False],
    }


def test_transposed_output_swaps_the_tile_grid():
    proposal = split(0, rows=1000)
    proposal["problem"].update(n=130)
    report = report_for(proposal, include_additions=True)
    report["problem_type"]["Index01B"] = 0
    assert by_id(build_graph(report)["nodes"])["problem:0"]["launch"]["tiles"] == [2, 16]


def test_a_data_type_the_bench_cannot_name_gets_no_bench_arguments():
    report = report_for(edit(0))
    graph = build_graph(report)
    assert graph["problem_type"]["bench"]["a_type"] == "f16_r"
    assert by_id(graph["nodes"])["problem:0"]["bench_arguments"][:2] == ["-m", "16"]
    report["problem_type"]["DataType"] = "C"  # complex is planned, with no hipblaslt-bench type
    graph = build_graph(report)
    assert graph["problem_type"]["DataType"] == "C" and graph["problem_type"]["bench"] is None
    assert by_id(graph["nodes"])["problem:0"]["bench_arguments"] is None


def test_measured_guards_replay_the_decision():
    edits = [split(index, before=2, after=1, rows=2**index) for index in range(7)]
    win, loss, flat, unstable, refused, rebound, crashed = edits
    report = report_for(*edits)
    timed(report, win, 90.0)
    timed(report, loss, 120.0)
    timed(report, flat, 100.5)
    timed(report, unstable, 80.0, spread=0.05)
    untimed(report, refused, "skipped", "HIPBLAS_STATUS_INVALID_VALUE: rejected the tuning")
    untimed(report, rebound, "skipped", "planned UID 0uExample, selected UID 0uOther")
    untimed(report, crashed, "error", "baseline exited 1")
    graph = build_graph(report)
    statuses = [record_of(graph, proposal)["status"] for proposal in edits]
    assert statuses == ["win", "loss", "unresolved", "unresolved", "skipped", "skipped", "error"]

    trace = trace_of(graph, win)
    assert [
        trace[name]["status"] for name in ("launch", "timing-spread", "signal", "noise-floor")
    ] == ["pass"] * 4
    assert trace["bitwise"]["status"] == trace["export-key"]["status"] == "not_evaluated"
    assert (
        trace["noise-floor"]["observed"] == pytest.approx(10)
        and trace["noise-floor"]["unit"] == "%"
    )
    assert record_of(graph, win)["measurement"]["delta_pct"] == pytest.approx(-10)
    assert record_of(graph, win)["measurement"]["speedup"] == pytest.approx(100 / 90)
    assert all(entry["status"] != "fail" for entry in trace_of(graph, loss).values())
    assert trace_of(graph, flat)["noise-floor"]["status"] == "fail"
    assert (
        trace_of(graph, flat)["noise-floor"]["reason"] == "The median changes by 0.50%, within 1%"
    )
    spread = trace_of(graph, unstable)
    assert spread["timing-spread"]["status"] == "fail" and "signal" not in spread
    assert spread["timing-spread"]["observed"] > spread["timing-spread"]["limit"] == 5.0
    assert trace_of(graph, refused)["runtime-acceptance"]["reason"].startswith("HIPBLAS_STATUS")
    assert trace_of(graph, refused)["incumbent-binding"]["status"] == "pass"
    assert trace_of(graph, rebound)["incumbent-binding"]["status"] == "fail"
    assert "runtime-acceptance" not in trace_of(graph, rebound)
    assert list(trace_of(graph, crashed))[-1] == "launch"
    assert trace_of(graph, crashed)["launch"]["reason"] == "baseline exited 1"

    index = graph["summary_index"]
    assert [item["selector"] for item in index["wins"]] == [f"0:{SPLIT}"]
    assert [item["selector"] for item in index["regressions"]] == [f"1:{SPLIT}"]
    assert index["counts"]["edits"] == dict(error=1, loss=1, skipped=2, unresolved=2, win=1)
    nodes = by_id(graph["nodes"])
    assert nodes["problem:0"]["baseline_us"] == 100.0
    assert nodes["problem:0"]["gflops"] == pytest.approx(2 * 1 * 64 * 1024 / 100e3)
    assert nodes["solution:0"]["installed_index"] == 40
    assert graph["source"]["compute_units"] == dict(value=32, source="measured device")


def test_noisy_launches_fail_the_convergence_guard():
    proposal = edit(0)
    report = report_for(proposal)
    timed(report, proposal, 90.0, timing_status=dict(converged=7, stable=2, noisy=1))
    graph = build_graph(report)
    assert record_of(graph, proposal)["status"] == "unresolved"
    stopped = trace_of(graph, proposal)["timing-convergence"]
    assert (
        stopped["status"] == "fail"
        and stopped["reason"] == "1 of 10 timed launches did not converge"
    )


def test_a_launch_that_failed_before_its_probe_names_no_installed_kernel():
    proposal = edit(0)
    report = report_for(proposal)
    # As the runner records it, no probe answered, so there is no incumbent and no command.
    untimed(report, proposal, "error", "bench exited 1").update(incumbent=None, commands={})
    graph = build_graph(report)
    assert record_of(graph, proposal)["status"] == "error"
    assert record_of(graph, proposal)["measurement"]["installed_solution_index"] is None
    assert by_id(graph["nodes"])["solution:0"]["installed_index"] is None


def test_forecasts_are_compared_with_measurements_not_trusted():
    faster, slower = edit(0), edit(1)
    report = report_for(faster, slower)
    for row in report["candidates"]:
        assert row["expected_delta_pct"] == 10
    report["prediction_provenance"]["hardware"]["N_CU"] = 64
    timed(report, faster, 90.0)
    timed(report, slower, 112.0)
    graph = build_graph(report)
    assert record_of(graph, faster)["agreement"] == "disagree"
    assert record_of(graph, slower)["agreement"] == "agree"
    prediction = graph["summary_index"]["prediction"]
    assert (prediction["compared"], prediction["agree"]) == (2, 1)
    assert prediction["median_abs_error_pct"] == pytest.approx(11)
    assert prediction["hardware_mismatch"] and prediction["modeled_compute_units"] == 64
    assert any(
        "64 compute units" in item["summary"] for item in graph["summary_index"]["bottlenecks"]
    )
    node = record_of(graph, slower)["node"]
    outcome = edges(graph, "outcome", source=node)[0]
    assert outcome["target"] == "outcome:loss" and outcome["predicted_delta_pct"] == 10
    assert outcome["measured_delta_pct"] == pytest.approx(12) and outcome["agreement"] == "agree"


def test_regimes_group_outcomes_by_grid_occupancy():
    empty = split(0, before=2, after=1, rows=128)
    full = split(1, before=2, after=1, rows=128 * 4096)
    report = report_for(empty, full)
    timed(report, empty, 130.0)
    timed(report, full, 90.0)
    graph = build_graph(report)
    regimes = {item["bucket"]: item for item in graph["summary_index"]["regimes"]}
    assert regimes.keys() == {"< 0.25", ">= 32"}
    assert (
        regimes["< 0.25"] | dict(parameter=SPLIT, direction="removal", timed=1) == regimes["< 0.25"]
    )
    assert regimes["< 0.25"]["statuses"] == dict(loss=1) and regimes[">= 32"]["best_win_pct"] < 0
    index = graph["summary_index"]
    assert any("1 of 1 timed edits lose" in item["summary"] for item in index["bottlenecks"])
    assert any("1 of 1 timed edits win" in item["summary"] for item in index["opportunities"])
    assert any("bottleneck" in line for line in summary_lines(graph))


def test_rows_the_planner_refused_keep_their_reasons():
    proposal = edit(0)
    identity = {
        name: proposal[name]
        for name in "solution_id solution_name kernel_name active_signature code_object_sha256".split()
    }
    problem = dict(m=8, n=8, k=8, batch=1)
    unresolved = [
        dict(
            identity,
            exact_index=1,
            solution_index=1,
            problem=problem,
            reasons={MAPPING: "No positive incumbent value for WorkGroupMapping"},
        ),
        dict(
            identity,
            exact_index=2,
            solution_index=1,
            problem=problem,
            reasons={MAPPING: "No positive incumbent value for WorkGroupMapping"},
        ),
        dict(
            identity,
            exact_index=3,
            solution_index=3,
            problem=problem,
            reasons={
                SPLIT: "Override blocked by problem_type.GroupedGemm",
                "incumbent": "Missing SolutionUID",
            },
        ),
        dict(
            identity,
            exact_index=4,
            solution_index=4,
            problem=dict(m=0, n=8, k=8, batch=1),
            reasons={"problem": "Problem dimensions must be positive"},
        ),
    ]
    graph = build_graph(report_for(proposal, unresolved=unresolved))
    stop = edges(graph, "blocked_by", source="problem:4")[0]
    assert stop["target"] == "constraint:problem-dimensions" and stop["rows"] == [4]
    assert stop["reason"] == "Problem dimensions must be positive"
    stop = edges(graph, "blocked_by", source=f"parameter:1:{MAPPING}")[0]
    assert stop["target"] == "constraint:incumbent-value" and stop["rows"] == [1, 2]
    assert edges(graph, "blocked_by", source=f"parameter:3:{SPLIT}")[0]["target"] == (
        "constraint:launch-restriction"
    )
    assert edges(graph, "blocked_by", source="solution:3")[0]["reason"] == "Missing SolutionUID"
    blockers = {item["constraint"]: item for item in graph["summary_index"]["blockers"]}
    assert blockers["constraint:incumbent-value"]["blocked"] == 2
    assert blockers["constraint:incumbent-value"]["sources"] == [f"parameter:1:{MAPPING}"]
    assert by_id(graph["nodes"])["solution:1"]["rows"] == [1, 2]


def test_kernels_the_planner_found_equivalent_name_each_other():
    plan = candidates(edit(0), edit(1, solution_id="0uOther"), edit(2, solution_id="0uThird"))
    plan["equivalence"] = [
        dict(level="active_signature", members=["0uExample", "0uOther"]),
        dict(level="code_object", members=["0uThird"]),  # a group of one says nothing
    ]
    nodes = by_id(build_graph(prioritize(plan, predictions(plan)))["nodes"])
    assert nodes["solution:0"]["equivalent"] == ["0uOther"]
    assert nodes["solution:1"]["equivalent"] == ["0uExample"]
    assert nodes["solution:2"]["equivalent"] == []


def test_previews_are_never_counted_as_wins(tmp_path):
    report = report_for(edit(0))
    queue, preview = tmp_path / "queue.json", tmp_path / "preview.json"
    queue.write_bytes(encode(report))
    assert main(["benchmark", "--report", str(queue), "--dry-run", "--output", str(preview)]) == 0
    saved = decode(preview.read_bytes())
    assert saved["measurements"][0]["decision"] == "win"
    graph = build_graph(saved)
    assert [item["status"] for item in graph["edits"]] == ["preview"]
    assert graph["summary_index"]["wins"] == [] and graph["source"]["verifier"] == "fixture"
    assert "launch" not in {
        entry["constraint"].partition(":")[2] for entry in graph["edits"][0]["legality"]["trace"]
    }


def test_exported_wins_are_matched_by_their_measurement_digest():
    from ..cache_export import prepare_export

    report = measured()
    graph = build_graph(report)
    assert graph["edits"][0]["measurement"]["exported"] is False
    assert graph["edits"][0]["legality"]["trace"][-1]["status"] == "not_evaluated"
    assert prepare_export([report]) == 0
    graph = build_graph(report)
    item = graph["edits"][0]
    assert item["measurement"]["exported"] is True
    assert item["measurement"]["measurement_sha256"] == report["exported"][0]["measurement_sha256"]
    assert item["legality"]["trace"][-1] | dict(status="pass") == item["legality"]["trace"][-1]
    assert graph["summary_index"]["wins"][0]["exported"] is True
    assert item["measurement"]["commands"] == report["measurements"][0]["commands"]


def test_every_command_is_accepted_by_the_command_line():
    retargeted = edit(0, parameter=NON_DIRECTIONAL, before=8, after=4)
    addition = edit(1, before=1, after=2)
    report = report_for(retargeted, addition, edit(2), include_additions=True, limit=2)
    report["compute_units"] = 304
    timed(report, edit(2), 90.0, repeats=5, max_spread_pct=3.0)
    graph = build_graph(report, report_path="saved report.json")
    commands = by_id(graph["runnable_commands"])
    assert {"plan", "structure", "preview", "measure", "graph", "export"} <= commands.keys()
    prefix = graph["command_template"]["shell_prefix"]
    for command in commands.values():
        assert command["argv"][:3] == ["python3", "-m", "kintsugi"]
        parsed = arguments(command["argv"][3:])
        assert command["shell"] == prefix + shlex.join(command["argv"])
        assert shlex.split(command["shell"])[1:] == command["argv"]
        assert command["requires_gpu"] == (parsed.command == "run" and not parsed.dry_run)
        if parsed.command in ("run", "candidates"):
            assert str(parsed.logic) == "fixtures/logic.yaml" and parsed.compute_units == 304
    item = record_of(graph, retargeted)
    preview = arguments(commands[item["commands"]["preview"]]["argv"][3:])
    assert (
        preview.edit == [f"0:{MAPPING}"] and preview.target == [f"{MAPPING}=4"] and preview.dry_run
    )
    measure = arguments(commands[item["commands"]["measure"]]["argv"][3:])
    assert (
        measure.edit == [f"0:{MAPPING}"] and not measure.dry_run and measure.max_spread_pct == 3.0
    )
    assert measure.bench == "hipblaslt-bench" and str(measure.receipts) == "receipts"
    default = arguments(commands[record_of(graph, addition)["commands"]["measure"]]["argv"][3:])
    assert default.edit == [f"1:{SPLIT}"] and default.target == []
    queue = arguments(commands["measure"]["argv"][3:])
    assert queue.include_additions and queue.limit == 2 and queue.target == [f"{MAPPING}=4"]
    assert str(arguments(commands["export"]["argv"][3:]).report[0]) == "saved report.json"
    assert graph["summary_index"]["next_edits"][0]["command"].startswith("measure:")
    # Two targets of one parameter cannot be replanned with one --target, so the queue names
    # none, and each edit's own command still names its own.
    halved = edit(3, parameter=NON_DIRECTIONAL, before=8, after=2)
    graph = build_graph(report_for(retargeted, halved))
    commands = by_id(graph["runnable_commands"])
    assert arguments(commands["measure"]["argv"][3:]).target == []
    for proposal, target in ((retargeted, 4), (halved, 2)):
        measure = commands[record_of(graph, proposal)["commands"]["measure"]]
        assert arguments(measure["argv"][3:]).target == [f"{MAPPING}={target}"]


LOGIC_YAML = """\
ArchitectureName: gfx1201
CUCount: 32
PerfMetric: DeviceEfficiency
DefaultSolution:
  WorkGroupMapping: 8
  InternalSupportParams: {SupportUserGSU: true, SupportCustomWGM: true}
Solutions:
- {SolutionIndex: 0, SolutionUID: 0uExample, SolutionNameMin: first, MacroTile0: 16, MacroTile1: 16,
   DepthU: 32, GlobalSplitU: -1, LdsNumBytes: 4096, _WorkspaceSizePerElemC: 4}
- {SolutionIndex: 1, SolutionUID: 0uOther, SolutionNameMin: second, KernelNameMin: kernel,
   MacroTile0: 32, MacroTile1: 32, DepthU: 64, GlobalSplitU: 1, WorkGroupMapping: 1,
   InternalSupportParams: {SupportUserGSU: true}}
ExactLogic:
- [[16, 64, 1, 1024], [0, 91.5]]
- [[4096, 4096, 1, 512], [1, 70.0]]
"""


def test_logic_file_adds_stored_state_and_silent_rows(tmp_path, monkeypatch):
    from . import cases

    path = tmp_path / "logic.yaml"
    path.write_text(LOGIC_YAML)
    logic = read_logic(path)
    assert logic["sha256"] == sha256(LOGIC_YAML.encode()) and logic["compute_units"] == 32
    assert logic["exact"][1] == (dict(m=4096, n=4096, batch=1, k=512), 1, 70.0)
    monkeypatch.setattr(cases, "LOGIC", LOGIC_YAML.encode())
    proposal = edit(0, before=3, after=1)
    graph = build_graph(report_for(proposal), logic=logic)
    nodes = by_id(graph["nodes"])
    assert logic["text"] is None  # solutions on one line are readable, not patchable by line
    assert graph["source"]["logic"] == dict(
        sha256=logic["sha256"],
        compute_units=32,
        perf_metric="DeviceEfficiency",
        exact_rows=2,
        solutions=2,
        patchable=False,
    )
    assert nodes["solution:0"]["config_source"] == "logic file"
    assert nodes["solution:0"]["config"]["LdsNumBytes"] == 4096
    stored = nodes[f"parameter:0:{SPLIT}"]
    assert stored["stored"] == -1 and stored["automatic"] and stored["label"] == "GSU = auto: 3"
    assert nodes["problem:0"]["logic_efficiency"] == 91.5 and nodes["problem:0"]["planned"]
    silent = nodes["problem:1"]
    assert not silent["planned"] and silent["solution"] == "solution:1"
    assert silent["launch"]["tiles"] == [128, 128] and silent["launch"]["split"] == 1
    assert nodes["solution:1"]["solution_id"] == "0uOther"
    stop = edges(graph, "blocked_by", source=f"parameter:1:{MAPPING}")[0]
    assert stop["target"] == "constraint:runtime-support" and stop["rows"] == [1]
    assert NON_DIRECTIONAL.support_flag in stop["reason"]
    assert not edges(graph, "blocked_by", source=f"parameter:1:{SPLIT}")
    assert nodes[f"parameter:1:{MAPPING}"]["supported"] is False

    other = tmp_path / "other.yaml"
    other.write_text(LOGIC_YAML + "\n")
    with pytest.raises(SchemaError, match="does not match"):
        build_graph(report_for(proposal), logic=read_logic(other))
    with pytest.raises(ValueError, match="matches none"):
        build_graphs([report_for(proposal)], logic_files=[other])
    listed = tmp_path / "list.yaml"
    listed.write_text(
        "- {MinimumRequiredVersion: 5.0.0}\n- name\n- {Architecture: gfx1201, CUCount: 8}\n- []\n"
        "- {}\n- [{SolutionIndex: 0}]\n- [2, 3, 0, 1]\n- [[[1, 2, 3, 4], [0, 1.5]]]\n- null\n"
    )
    table = read_logic(listed)
    assert table["compute_units"] == 8 and table["exact"] == [
        (dict(m=1, n=2, batch=3, k=4), 0, 1.5)
    ]
    for text, message in (
        ("- not logic\n", "expected TensileLite library logic"),
        ("Solutions: 3\n", "expected TensileLite library logic"),
        ("a: [unclosed\n", "invalid YAML"),
        ("Solutions: [3]\n", "expected solution mappings"),
        ("Solutions: []\nExactLogic: [[16, 64, 1]]\n", "invalid ExactLogic row"),
    ):
        listed.write_text(text)
        with pytest.raises(ValueError, match=message):
            read_logic(listed)


def test_shipped_logic_agrees_with_decoded_solution_names():
    path = (
        HIPBLASLT
        / "library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/gfx1201/Equality"
        / "gfx1201_Cijk_Ailk_Bljk_HHS_BH_HAS_UserArgs.yaml"
    )
    if not path.is_file():
        pytest.skip("requires the shipped gfx1201 Equality logic")
    logic = read_logic(path)
    assert logic["arch"] == "gfx1201" and logic["exact"] and logic["perf_metric"]
    for solution in logic["solutions"]:
        decoded = decode_solution_name(solution["SolutionNameMin"])
        assert decoded, solution["SolutionNameMin"]
        for name, value in decoded.items():
            assert solution[name] == value, (name, solution["SolutionNameMin"])


def test_several_reports_keep_separate_graphs(tmp_path, capsys):
    first, second = report_for(edit(0)), report_for(edit(1), edit(2))
    graphs = build_graphs([first, second], report_paths=["a.json", "b.json"], title="Both")
    assert [len(graph["edits"]) for graph in graphs] == [1, 2]
    assert [graph["source"]["report_path"] for graph in graphs] == ["a.json", "b.json"]
    assert {graph["title"] for graph in graphs} == {"Both"}
    with pytest.raises(SchemaError, match="expected at least one Kintsugi report"):
        build_graphs([])
    paths = []
    for name, report in (("a.json", first), ("b.json", second)):
        paths.append(tmp_path / name)
        paths[-1].write_bytes(encode(report))
    output = tmp_path / "graph.json"
    options = [
        "graph",
        "--report",
        str(paths[0]),
        "--report",
        str(paths[1]),
        "--output",
        str(output),
    ]
    assert main(options) == 0
    assert "1 edits (1 queued)" in capsys.readouterr().out
    saved = decode(output.read_bytes())
    assert [graph["schema"] for graph in saved] == [SCHEMA] * 2
    assert main([*options, "--json"]) == 0
    assert capsys.readouterr().out.encode() == output.read_bytes()
    assert main(["graph", "--report", str(paths[0]), "--output", str(paths[0])]) == 2
    paths[0].write_bytes(encode(dict(first, queue=[])))
    assert main(["graph", "--report", str(paths[0])]) == 5


def test_bundled_example_builds_a_graph():
    report = decode((FIXTURES / "viz" / "example.json").read_bytes())
    graph = build_graph(report)
    statuses = graph["summary_index"]["counts"]["edits"]
    assert statuses == dict(illegal=1, preview=3)
    reasons = graph["summary_index"]["blockers"][0]["reasons"]
    assert reasons == [
        dict(reason="This example kernel does not support the requested mapping.", count=1)
    ]
    assert all(arguments(command["argv"][3:]) for command in graph["runnable_commands"])
    # Each command is one the command line knows, to replan, replay the structure, or run.
    parsed = {arguments(command["argv"][3:]).command for command in graph["runnable_commands"]}
    assert parsed == {"candidates", "structure", "run"}


def test_every_runtime_edit_names_the_evidence_it_rests_on():
    win, loss, refused, waiting, bare, illegal = (
        split(0, before=2, after=1, rows=1),
        split(1, before=2, after=1, rows=2),
        split(2, before=2, after=1, rows=4),
        split(3, before=2, after=1, rows=8),
        split(4, before=2, after=1, rows=16),
        edit(5, legal=False, reject_reasons=["no LDS room"]),
    )
    plan = candidates(win, loss, refused, waiting, bare, illegal)
    forecast = predictions(plan)
    forecast["predictions"][4].update(
        status="unsupported", detail="No model for this size.", base_us=None, edit_us=None
    )
    forecast["predictions"][4]["predicted_delta_pct"] = None
    report = prioritize(plan, forecast, limit=3)
    timed(report, win, 90.0)
    timed(report, loss, 120.0)
    untimed(report, refused, "skipped", "HIPBLAS_STATUS_INVALID_VALUE: rejected the tuning")
    graph = build_graph(report)
    nodes = by_id(graph["nodes"])
    classes = {}
    for proposal in (win, loss, refused, waiting, bare, illegal):
        item = record_of(graph, proposal)
        classes[proposal["exact_index"]] = item["evidence"]["class"]
        assert item["tier"] == nodes[item["node"]]["tier"] == "runtime"
        assert nodes[item["node"]]["evidence"] == item["evidence"]["class"]
        assert nodes[item["node"]]["provenance"] == item["provenance"]
        outcome = edges(graph, "outcome", source=item["node"])[0]
        assert outcome["provenance"] == item["provenance"] and outcome["tier"] == "runtime"
    assert classes == {
        0: "measured",
        1: "measured",
        2: "blocked",
        3: "analytical",
        4: "unmeasured",
        5: "blocked",
    }
    assert [record_of(graph, item)["provenance"] for item in (win, refused, waiting, bare)] == [
        "measured",
        "unmeasured",
        "analytical",
        "unmeasured",
    ]
    proof = record_of(graph, win)["evidence"]
    assert proof["static"] is None
    assert proof["analytical"] == dict(
        status="predicted", model="origami-analytical", kind="analytical", delta_pct=10, detail=None
    )
    assert proof["measured"]["status"] == "measured" and proof["measured"]["decision"] == "win"
    assert proof["measured"]["delta_pct"] == pytest.approx(-10)
    assert proof["measured"]["spread_pct"] == pytest.approx(0)
    assert (proof["measured"]["baseline_us"], proof["measured"]["edited_us"]) == (100.0, 90.0)
    stopped = record_of(graph, refused)["evidence"]
    assert stopped["static"] == dict(
        guard="constraint:runtime-acceptance",
        stage="measure",
        reason="HIPBLAS_STATUS_INVALID_VALUE: rejected the tuning",
    )
    assert stopped["measured"] == dict(
        status="refused", decision="skipped", detail=stopped["static"]["reason"]
    )
    assert record_of(graph, waiting)["evidence"]["measured"] == dict(
        status="not_measured", detail="Not measured on a GPU yet."
    )
    unscored = record_of(graph, bare)["evidence"]["analytical"]
    assert unscored == dict(
        status="unscored", model=None, kind=None, delta_pct=None, detail="No model for this size."
    )
    oracle = record_of(graph, illegal)["evidence"]["static"]
    assert oracle["guard"] == "constraint:generator-legality" and oracle["reason"] == "no LDS room"
    # Static guards and the model are CPU evidence; only the run's guards are measured.
    node = record_of(graph, win)["node"]
    provenance = {
        edge["target"]: edge["provenance"] for edge in edges(graph, "satisfies", source=node)
    }
    assert provenance["constraint:generator-legality"] == "static_oracle"
    assert provenance["constraint:queue-limit"] == "static_oracle"
    assert provenance["constraint:noise-floor"] == "measured"
    assert edges(graph, "blocked_by", source=record_of(graph, refused)["node"])[0][
        "provenance"
    ] == ("measured")
    for guard in graph["constraints"]:
        if guard["kind"] == "guard":
            name = guard["id"].partition(":")[2]
            assert guard["tier"] == GUARDS[name][3]
            assert guard["provenance"] == (
                "measured"
                if GUARDS[name][0] in ("measure", "decide", "export")
                else "static_oracle"
            )
    recipe = record_of(graph, waiting)["recipe"]
    assert recipe["kind"] == "runtime_override" and recipe["arguments"] == ["--edit", f"3:{SPLIT}"]
    assert recipe["override"] == dict(bench_option="--splitk", cache_column="gsu", value=1)
    assert record_of(graph, illegal)["recipe"] is None
    counts = graph["summary_index"]["counts"]["evidence"]["runtime"]
    assert counts == dict(analytical=1, blocked=2, measured=2, unmeasured=1)
    lines = summary_lines(graph)
    assert (
        "  runtime (no recompile): 6 edits: 2 measured, 2 blocked, 1 predicted, 1 unmeasured"
        in lines
    )


def test_fixture_timings_are_a_preview_not_a_measurement():
    report = decode((FIXTURES / "viz" / "example.json").read_bytes())
    graph = build_graph(report)
    previews = [item for item in graph["edits"] if item["status"] == "preview"]
    assert previews and all(item["evidence"]["class"] != "measured" for item in previews)
    assert {item["evidence"]["measured"]["status"] for item in previews} == {"preview"}
    assert all(item["provenance"] in ("analytical", "unmeasured") for item in previews)
    assert "measured" not in graph["summary_index"]["counts"]["provenance"]["edits"]


@pytest.fixture
def structural(monkeypatch, tmp_path):
    """A report, its logic file and a scored structure plan that all name the same bytes."""
    text = cases.logic_text()
    monkeypatch.setattr(cases, "LOGIC", text)
    path = tmp_path / "logic.yaml"
    path.write_bytes(text)
    plan = structure.score(cases.structure(text), Scorer())
    report = report_for(
        edit(0), edit(1, rows=32), edit(2, rows=4096, solution_index=0), include_additions=True
    )
    return SimpleNamespace(report=report, logic=read_logic(path), plan=plan, path=path, text=text)


def structural_edit(graph, name, target):
    return next(
        item
        for item in graph["edits"]
        if item["tier"] == "compile_time" and item["param"] == name and item["to"] == target
    )


def test_structure_plan_adds_the_compile_time_tier(structural):
    saved = deepcopy((structural.report, structural.plan))
    graph = build_graph(structural.report, logic=structural.logic, structure=structural.plan)
    assert (structural.report, structural.plan) == saved
    again = build_graph(structural.report, logic=structural.logic, structure=structural.plan)
    assert encode(graph) == encode(again)
    nodes = by_id(graph["nodes"])
    for item in [*graph["nodes"], *graph["edges"], *graph["edits"]]:
        assert item["tier"] in TIERS and item["provenance"] in PROVENANCES, item
    assert nodes["solution:0"]["tier"] == "compile_time" and nodes["problem:0"]["tier"] == "runtime"

    parameters = [node for node in graph["nodes"] if node["type"] == "parameter"]
    structural_nodes = [node for node in parameters if node["tier"] == "compile_time"]
    assert [node["name"] for node in structural_nodes] == [
        "MIWaveTile",
        "PrefetchGlobalRead",
        "PrefetchLocalRead",
        "StaggerU",
        "WorkGroupMappingXCCGroup",
    ]
    assert {node["name"] for node in parameters if node["tier"] == "runtime"} == set(
        tunable_parameters()
    )
    tile = nodes["parameter:0:MIWaveTile"]
    assert (
        tile
        | dict(
            label="MIWT = [2,2]",
            stored=[2, 2],
            group="geometry",
            solution="solution:0",
            candidates=dict(legal=1, blocked=1),
            rows=[0, 2],
            provenance="static_oracle",
        )
        == tile
    )
    assert nodes["parameter:0:WorkGroupMappingXCCGroup"]["candidates"] == dict(legal=0, blocked=0)
    configured = edges(graph, "configures", source="solution:0", target="parameter:0:MIWaveTile")[0]
    assert configured["tier"] == "compile_time" and configured["stored"] == [2, 2]
    assert not [
        node
        for node in parameters
        if node["solution"] == "solution:1" and node["tier"] == "compile_time"
    ]

    kernel = nodes["solution:0"]["structure"]
    assert kernel == dict(
        analyzed=True,
        reason=None,
        quantities=dict(MacroTile0=64, LdsNumBytes=20480),
        lds=dict(used=20480, limit=65536),
        companions=["VectorWidthA"],
    )
    assert nodes["solution:1"]["structure"]["analyzed"] is False
    assert "NoReject" in nodes["solution:1"]["structure"]["reason"]

    statuses = {
        (item["param"], encode(item["to"])): item["status"]
        for item in graph["edits"]
        if item["tier"] == "compile_time"
    }
    assert sorted(statuses.values()) == [
        "illegal",
        "illegal",
        "untested",
        "untested",
        "untested",
        "untested",
    ]
    assert nodes["outcome:untested"]["tier"] == "compile_time"
    assert nodes["outcome:untested"]["provenance"] == "unmeasured"
    counts = graph["summary_index"]["counts"]
    assert counts["tiers"]["edits"] == dict(compile_time=6, runtime=3)
    assert counts["evidence"]["compile_time"] == dict(analytical=2, blocked=2, unmeasured=2)
    assert "measured" not in counts["evidence"]["compile_time"]

    domains = {domain["name"]: domain for domain in graph["parameter_domains"]}
    assert [domain["tier"] for domain in graph["parameter_domains"]] == ["runtime"] * 2 + [
        "compile_time"
    ] * 5
    assert (
        domains["MIWaveTile"]
        | dict(
            label="MIWT",
            group="geometry",
            group_label="Tile and workgroup geometry",
            values=None,
            stored_values=[dict(value=[2, 2], kernels=1)],
            target_values=[[1, 2], [4, 2]],
            candidates=2,
            legal=1,
            blocked=1,
            instances=1,
            runtime_override=None,
        )
        == domains["MIWaveTile"]
    )
    assert domains["MIWaveTile"]["couples_to"] == [
        "derived:grid_occupancy",
        "derived:state:LdsNumBytes",
        "derived:state:MacroTile0",
        "derived:tile_grid",
        "derived:workgroups",
    ]
    assert domains["MIWaveTile"]["constraints"] == [
        "constraint:generator-legality",
        "constraint:lds-capacity",
    ]
    assert domains["StaggerU"]["constraints"] == ["constraint:generator-legality"]
    assert domains["WorkGroupMappingXCCGroup"]["constraints"] == []

    summary = graph["source"]["structure"]
    assert (
        summary
        | dict(
            logic_format="dict",
            kernels=2,
            parameters=5,
            edits=6,
            legal=4,
            blocked=2,
            with_closure=1,
            kernel_unchanged=1,
            forecast=2,
            patchable=True,
        )
        == summary
    )
    assert summary["prediction"] == dict(
        status="scored",
        detail=None,
        backends=dict(formocast="simulation"),
        modeled_compute_units=32,
        plan_compute_units=32,
        device_compute_units=None,
        hardware_mismatch=False,
    )
    assert graph["source"]["logic"]["patchable"] is True
    lines = summary_lines(graph)
    assert "  compile-time (rebuild kernel): 6 edits: 2 blocked, 2 predicted, 2 unmeasured" in lines
    assert any(
        line.startswith("  structural: patch --solution 0 --set MIWaveTile=[1,2]") for line in lines
    )


def test_compile_time_edit_carries_oracle_verdict_forecast_and_recipe(structural):
    graph = build_graph(structural.report, logic=structural.logic, structure=structural.plan)
    nodes = by_id(graph["nodes"])
    narrow = structural_edit(graph, "MIWaveTile", [1, 2])
    assert (
        narrow
        | dict(
            tier="compile_time",
            provenance="analytical",
            selector="0/MIWaveTile=[1,2]",
            solution="solution:0",
            parameter="parameter:0:MIWaveTile",
            rows=[0, 2],
            status="untested",
            measurable=False,
            measurement=None,
            kernel_changed=True,
            lds=dict(used=12288, limit=65536),
        )
        == narrow
    )
    assert narrow["id"] == by_name_id(structural.plan, "MIWaveTile", 0)
    assert narrow["changes"]["MacroTile0"] == [64, 32]
    assert narrow["derived_changes"] == [
        dict(quantity="derived:state:LdsNumBytes", before=20480, after=12288),
        dict(quantity="derived:state:MacroTile0", before=64, after=32),
    ]
    assert (
        nodes["derived:state:MacroTile0"]
        | dict(label="Macro tile M", unit="elements", tier="compile_time", source="generator")
        == nodes["derived:state:MacroTile0"]
    )
    legality = narrow["legality"]
    assert legality["legal"] and legality["closure"] == {"VectorWidthA": [2, 1]}
    assert legality["pinned_reject_reasons"] == [
        "MIWaveTile0(1) should be multiple of VectorWidthA(2)"
    ]
    oracle, capacity = legality["trace"]
    assert oracle["constraint"] == "constraint:generator-legality" and oracle["status"] == "pass"
    assert oracle["reason"].startswith("Legal once TensileLite derives VectorWidthA 2 -> 1 again.")
    assert capacity == dict(
        constraint="constraint:lds-capacity",
        stage="plan",
        status="pass",
        reason=None,
        observed=12288,
        limit=65536,
        unit="bytes",
    )
    proof = narrow["evidence"]
    assert proof["class"] == "analytical" and proof["static"] is None
    assert (
        proof["analytical"]
        | dict(
            status="predicted",
            model="formocast",
            kind="simulation",
            rows_scored=2,
            rows=2,
            detail=None,
        )
        == proof["analytical"]
    )
    assert proof["analytical"]["delta_pct"] == pytest.approx(-7.5)
    assert proof["analytical"]["range_pct"] == pytest.approx([-20, 5])
    assert proof["measured"] == dict(
        status="not_measured",
        detail="Not measured on a GPU: testing it needs the rebuilt library.",
    )
    assert narrow["prediction"]["rows"] == [
        dict(
            exact_index=0,
            backend="formocast",
            delta_pct=pytest.approx(-20),
            base_us=100.0,
            edit_us=80.0,
        ),
        dict(
            exact_index=2,
            backend="formocast",
            delta_pct=pytest.approx(5),
            base_us=100.0,
            edit_us=105.0,
        ),
    ]
    node = nodes[narrow["node"]]
    assert (
        node
        | dict(
            type="edit",
            label="MIWT [2,2] -> [1,2]",
            tier="compile_time",
            provenance="analytical",
            evidence="analytical",
            status="untested",
            kernel_changed=True,
            rows=[0, 2],
        )
        == node
    )
    assert node["predicted_delta_pct"] == pytest.approx(-7.5)
    assert edges(graph, "proposes", source="parameter:0:MIWaveTile", target=narrow["node"])
    moved = edges(graph, "perturbs", source=narrow["node"], target="derived:state:MacroTile0")[0]
    assert (moved["before"], moved["after"], moved["provenance"]) == (64, 32, "static_oracle")
    outcome = edges(graph, "outcome", source=narrow["node"], target="outcome:untested")[0]
    assert outcome["provenance"] == "analytical" and outcome["predicted_backend"] == "formocast"
    assert not edges(graph, "satisfies", source=narrow["node"])

    wide = structural_edit(graph, "MIWaveTile", [4, 2])
    assert (
        wide["status"] == "illegal"
        and wide["recipe"] is None
        and wide["provenance"] == "unmeasured"
    )
    assert wide["evidence"]["class"] == "blocked"
    assert wide["evidence"]["static"] == dict(
        guard="constraint:generator-legality",
        stage="plan",
        reason="Kernel Uses 81920 > 65536 bytes of LDS",
    )
    assert wide["evidence"]["analytical"]["status"] == "unscored"
    assert wide["legality"]["blockers"] == [
        "constraint:generator-legality",
        "constraint:lds-capacity",
    ]
    stops = {edge["target"]: edge for edge in edges(graph, "blocked_by", source=wide["node"])}
    limit = stops["constraint:lds-capacity"]
    assert limit["reason"] == "The kernel needs 81920 bytes of LDS; the device has 65536"
    assert limit["provenance"] == "static_oracle" and limit["tier"] == "compile_time"
    assert nodes["constraint:lds-capacity"]["tier"] == "compile_time"
    assert edges(graph, "outcome", source=wide["node"])[0]["provenance"] == "unmeasured"
    refused = structural_edit(graph, "PrefetchGlobalRead", 3)
    assert refused["lds"] is None and len(refused["legality"]["trace"]) == 1

    unread = structural_edit(graph, "PrefetchLocalRead", 2)["evidence"]
    assert unread["class"] == "unmeasured"
    assert unread["analytical"]["detail"] == "The model reads no field that this edit changes."
    flat = structural_edit(graph, "StaggerU", 16)
    assert flat["evidence"]["analytical"]["detail"] == structure.INSENSITIVE
    assert flat["kernel_changed"] is False and flat["recipe"]["rebuild"] == "library"

    blockers = {item["constraint"]: item for item in graph["summary_index"]["blockers"]}
    assert blockers["constraint:generator-legality"]["tiers"] == dict(compile_time=2)
    summaries = [item["summary"] for item in graph["summary_index"]["bottlenecks"]]
    assert (
        "Generator legality stops 2 edits or rows (2 compile-time), for example: "
        + ("Kernel Uses 81920 > 65536 bytes of LDS")
        in summaries
    )
    following = graph["summary_index"]["next_structural_edits"]
    assert [item["selector"] for item in following] == [
        "0/MIWaveTile=[1,2]",
        "0/PrefetchGlobalRead=1",
    ]
    assert following[0] | dict(rebuild="kernel", predicted_backend="formocast") == following[0]
    assert following[0]["arguments"] == ["--solution", "0", "--set", "MIWaveTile=[1,2]"]
    prediction = graph["summary_index"]["prediction"]
    assert (prediction["forecasts"], prediction["structural_forecasts"]) == (3, 2)


def test_structural_forecasts_say_when_they_model_another_device(structural):
    report = deepcopy(structural.report)
    timed(report, report["candidates"][0]["edit"], 90.0)
    matching = build_graph(report, logic=structural.logic, structure=structural.plan)
    assert (
        matching["source"]["structure"]["prediction"]
        | dict(device_compute_units=32, hardware_mismatch=False)
        == matching["source"]["structure"]["prediction"]
    )
    report["environment"]["compute_units"] = 16
    graph = build_graph(report, logic=structural.logic, structure=structural.plan)
    forecast = graph["source"]["structure"]["prediction"]
    assert (forecast["modeled_compute_units"], forecast["device_compute_units"]) == (32, 16)
    assert forecast["hardware_mismatch"] is True
    summaries = [item["summary"] for item in graph["summary_index"]["bottlenecks"]]
    assert (
        "The structural forecasts model 32 compute units; the measured device has 16" in summaries
    )
    assert not [
        item
        for item in matching["summary_index"]["bottlenecks"]
        if "structural forecasts" in item["summary"]
    ]


def by_name_id(plan, name, place):
    solution = plan["solutions"][0]
    entry = next(item for item in solution["parameters"] if item["name"] == name)
    return entry["candidates"][place]["id"]


def test_recipe_is_the_patch_the_command_writes(structural):
    graph = build_graph(structural.report, logic=structural.logic, structure=structural.plan)
    nodes = by_id(graph["nodes"])
    text = LogicText(structural.text)
    block = nodes["solution:0"]["logic_text"]
    assert block == text.context(0) and block["text"][0] == "- SolutionIndex: 0"
    assert (
        "logic_text" not in nodes["solution:1"]
        or nodes["solution:1"]["logic_text"]["line"] > block["line"]
    )
    expected = {
        ("MIWaveTile", "[1,2]"): (["--solution", "0", "--set", "MIWaveTile=[1,2]"], [], "kernel"),
        ("PrefetchGlobalRead", "1"): (
            ["--solution", "0", "--set", "PrefetchGlobalRead=1"],
            ["PrefetchGlobalRead"],
            "kernel",
        ),
        ("PrefetchLocalRead", "2"): (
            ["--solution", "0", "--set", "PrefetchLocalRead=2"],
            [],
            "kernel",
        ),
        ("StaggerU", "16"): (["--solution", "0", "--set", "StaggerU=16"], [], "library"),
    }
    legal = [item for item in graph["edits"] if item["tier"] == "compile_time" and item["recipe"]]
    assert len(legal) == len(expected)
    for item in legal:
        recipe = item["recipe"]
        arguments, unset, rebuild = expected[item["param"], item["selector"].partition("=")[2]]
        assert recipe["kind"] == "logic_patch" and recipe["arguments"] == arguments
        assert recipe["unset"] == unset and recipe["rebuild"] == rebuild
        after = {key: pair[1] for key, pair in item["changes"].items()}
        patched, operations = text.patched(0, after)
        assert recipe["patch"] == text.relative(0, operations)
        entry = dict(cases.STRUCTURAL_LOGIC["Solutions"][0])
        entry.update({key: value for key, value in after.items() if key not in unset})
        for key in unset:
            del entry[key]
        import yaml

        assert yaml.safe_load(patched)["Solutions"][0] == entry
        assert unified_diff("logic.yaml", text.lines, operations).count("@@ -") >= 1
    inherited = structural_edit(graph, "PrefetchGlobalRead", 1)["recipe"]["patch"]
    assert inherited == [
        [text.blocks[0].find("PrefetchGlobalRead")[0] - text.blocks[0].start, 1, []]
    ]
    added = structural_edit(graph, "PrefetchLocalRead", 2)["recipe"]["patch"]
    assert added[0][1] == 0 and added[0][2] == ["  PrefetchLocalRead: 2"]

    template = graph["command_template"]["structural"]
    assert template["patch"] == ["patch", "--logic", "fixtures/logic.yaml"]
    assert template["rebuild"] is None and template["bench"]["options"][-2:] == [
        "--adaptive",
        "--use_gpu_timer",
    ]
    assert nodes["problem:2"]["bench_arguments"][:6] == ["-m", "4096", "-n", "64", "-k", "1024"]
    assert nodes["problem:2"]["bench_arguments"][-1] == "--c_equal_d"
    for item in legal:
        parsed = arguments_of(template["patch"], item["recipe"]["arguments"])
        assert parsed.command == "patch" and parsed.solution == 0 and len(parsed.set) == 1
    # Without the logic text the recipe still says what to set, but not which lines.
    bare = build_graph(structural.report, structure=structural.plan)
    recipe = structural_edit(bare, "MIWaveTile", [1, 2])["recipe"]
    assert recipe["patch"] is None and recipe["arguments"] == [
        "--solution",
        "0",
        "--set",
        "MIWaveTile=[1,2]",
    ]
    assert bare["source"]["structure"]["patchable"] is False
    assert "logic_text" not in by_id(bare["nodes"])["solution:0"]


def arguments_of(prefix, rest):
    return arguments([*prefix, *rest, "--diff", "edit.patch"])


def test_rebuild_command_is_scoped_to_the_logic_directory(structural):
    from ..graph_structure import rebuild_command

    path = (
        "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/"
        "aquavanjaram/gfx942/Equality/aquavanjaram_Cijk_Alik_Bljk_HHS_BH_UserArgs.yaml"
    )
    assert rebuild_command(path, "gfx942") == dict(
        cwd="projects/hipblaslt",
        argv=["invoke", "build", "-ca", "gfx942", "-f", "gfx942/Equality/*"],
        shell="(cd projects/hipblaslt && invoke build -ca gfx942 -f 'gfx942/Equality/*')",
        bench="projects/hipblaslt/build/release/clients/hipblaslt-bench",
    )
    assert rebuild_command("fixtures/logic.yaml", "gfx942") is None
    assert rebuild_command("library/Logic/short.yaml", "gfx942") is None


def test_compile_time_edits_never_reach_a_run_or_an_overlay(structural):
    from ..cache_export import prepare_export

    graph = build_graph(structural.report, logic=structural.logic, structure=structural.plan)
    compile_time = [item for item in graph["edits"] if item["tier"] == "compile_time"]
    assert compile_time and not any(item["measurable"] for item in compile_time)
    assert all("override" not in item and "commands" not in item for item in compile_time)
    selectors = {item["selector"] for item in compile_time}
    for command in graph["runnable_commands"]:
        assert not set(command["argv"]) & selectors
        assert not [
            edit_id
            for edit_id in command["edits"]
            if edit_id in {item["id"] for item in compile_time}
        ]
    description = next(item for item in graph["tiers"] if item["name"] == "compile_time")
    assert "never" in description["description"] and "overlay" in description["description"]
    runtime = set(tunable_parameters())
    assert not {item["param"] for item in compile_time} & runtime
    # The report is what a run exports from, and the structure plan never enters it.
    assert {row["edit"]["param"] for row in structural.report["candidates"]} <= runtime
    assert prepare_export([measured()]) == 0
    listed = [item["selector"] for item in graph["summary_index"]["next_edits"]]
    assert all(":" in name and "/" not in name for name in listed)


def test_structure_plan_must_match_the_report(structural):
    other = deepcopy(structural.plan)
    other["source"]["logic_sha256"] = "0" * 64
    with pytest.raises(SchemaError, match="structure plan does not match"):
        build_graph(structural.report, structure=other)
    with pytest.raises(ValueError, match="structure plan matches none"):
        build_graphs([structural.report], structures=[other])
    other = deepcopy(structural.plan)
    other["arch"] = "gfx942"
    with pytest.raises(SchemaError, match="another arch"):
        build_graph(structural.report, structure=other)
    unscored = cases.structure(structural.text)
    unscored["prediction_note"] = "The scorer gave no forecast: not installed"
    graph = build_graphs([structural.report], logic_files=[structural.path], structures=[unscored])[
        0
    ]
    summary = graph["source"]["structure"]["prediction"]
    assert summary["status"] == "not_run" and summary["detail"] == unscored["prediction_note"]
    item = structural_edit(graph, "MIWaveTile", [1, 2])
    assert item["evidence"]["class"] == "unmeasured"
    assert item["evidence"]["analytical"]["detail"] == unscored["prediction_note"]
    assert graph["summary_index"]["next_structural_edits"] == []
    commands = by_id(
        build_graph(structural.report, logic=structural.logic, report_path="r.json")[
            "runnable_commands"
        ]
    )
    assert commands["graph"]["argv"][3:] == [
        "graph",
        "--report",
        "r.json",
        "--logic",
        "fixtures/logic.yaml",
        "--no-structure",
        "--output",
        "graph.json",
    ]
    assert arguments(commands["graph"]["argv"][3:]).no_structure
    full = by_id(
        build_graph(
            structural.report, logic=structural.logic, structure=unscored, report_path="r.json"
        )["runnable_commands"]
    )
    assert "--no-structure" not in full["graph"]["argv"] and "--logic" in full["graph"]["argv"]
    # Without the logic file, a kernel of the plan that the report never names is not drawn.
    partial = build_graph(report_for(edit(0)), structure=structural.plan)
    assert "solution:1" not in by_id(partial["nodes"])
    assert partial["source"]["structure"]["kernels"] == 1
