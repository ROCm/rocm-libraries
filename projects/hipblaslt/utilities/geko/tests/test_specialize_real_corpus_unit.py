# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Real model-trace excerpts keep every call identity, observation and weight.

Each fixture in test_data/specialize_calls/real_corpus holds the first three
mask-128 records of a bf16 vLLM run (Llama-3.1-8B, Qwen2.5-72B, Qwen3-32B, with
the AITER GEMM path on or off); expected.json holds their call identities,
observations and counts from an independent mask-128 parser.
Break: omit an identity field, lose observation weights, or merge distinct calls.
"""
import hashlib
import json
import math
import shutil
from collections import Counter
from pathlib import Path

import pytest
import yaml

from geko.specialize.calls import UNKNOWN, load_calls
from tests.specialize_test_support import invoke, outputs

DATA = Path(__file__).parent / "test_data/specialize_calls/real_corpus"
EXPECTED = json.loads((DATA / "expected.json").read_text())


def table_counts(table):
    return Counter({tuple(sorted((k, v) for k, v in identity.items() if v is not UNKNOWN)): entry.call_count
                    for identity, entry in table.items()})


@pytest.mark.parametrize("fixture", sorted(EXPECTED), ids=lambda name: name[:-5])
def test_real_excerpts_preserve_complete_call_identities_observations_and_counts(fixture):
    trace = DATA / fixture
    records = EXPECTED[fixture]
    digest = hashlib.sha256(trace.read_bytes()).hexdigest()
    expected = {tuple(sorted(record["identity"].items())): record["call_count"] for record in records}
    table = load_calls(trace)
    assert table_counts(table) == expected, "real excerpt call identity or weight changed"
    for record in records:
        key = tuple(sorted(record["identity"].items()))
        entry = next(entry for identity, entry in table.items()
                     if tuple(sorted((k, v) for k, v in identity.items() if v is not UNKNOWN)) == key)
        assert entry.observations == {tuple(record["observation"]): record["call_count"]}
        assert entry.sources == {(str(trace), digest): record["call_count"]}


def test_real_excerpts_merge_without_losing_process_weights():
    # Pass: add weights across all supplied process logs. Break: last-file wins
    # or merge observation metadata into the consumer identity.
    expected = Counter()
    for records in EXPECTED.values():
        expected.update({tuple(sorted(record["identity"].items())): record["call_count"]
                         for record in records})
    assert table_counts(load_calls([DATA / name for name in sorted(EXPECTED)])) == expected


def corpus_generation(tmp_path, monkeypatch):
    """Run the real CLI on every portable excerpt and its original stock recipes."""
    baseline = tmp_path / "baseline"
    source = baseline / "source-logic/gfx950/stock.yaml"
    source.parent.mkdir(parents=True)
    shutil.copyfile(DATA / "stock.yaml", source)
    library = baseline / "Tensile/library/gfx950"
    library.mkdir(parents=True)
    (library / "TensileLibrary_lazy_gfx950.dat").write_bytes(b"fixture-gfx950")
    mapping = {index: [str(source), local] for index, local in
               ((19356, 80), (19360, 84), (19375, 99), (19380, 104))}
    (baseline / "device-library").mkdir()
    (baseline / "device-library/MatchTable.yaml").write_text(yaml.safe_dump(mapping))
    traces = tmp_path / "traces"
    for name in sorted(EXPECTED):
        logdir = traces / name[:-5]
        logdir.mkdir(parents=True)
        shutil.copyfile(DATA / name, logdir / "hipblaslt_101.log")
    out = tmp_path / "out"
    code = invoke(["--specialize", "--workload-log", str(traces), "--hipblaslt", str(baseline), "--arch", "gfx950",
                   "--workdir", str(out), "--logic-root", str(baseline / "source-logic"), "--keep-beta"],
                  monkeypatch)
    result = outputs(out, code)
    assert code == 0 and result["refusals"] == [], result["refusals"]
    manifest = result["manifest"]
    assert manifest["stage"] == "keep-beta"
    assert len(manifest["calls"]) == 18
    assert sum(call["call_count"] for call in manifest["calls"]) == 1472
    assert all(call["keep_beta"] is True for call in manifest["calls"])
    timings = manifest["timings_seconds"]
    assert set(timings) == {"parse_specialize", "logic_merge", "tensile_create_library", "total"}
    assert all(math.isfinite(value) and value >= 0 for value in timings.values())
    return result


def facts_applied(call):
    """The call's applied facts by name; AssertSizeEqual with the integer dimensions the logic has."""
    facts = {entry["fact"]: entry["value"] for entry in call["facts_applied"]}
    return {**facts, "AssertSizeEqual": {int(k): v for k, v in facts["AssertSizeEqual"].items()}}


@pytest.mark.usefixtures("tensilelite_sys_path")
def test_keep_beta_real_excerpts_change_only_the_applied_facts(tmp_path, monkeypatch):
    # Pass: each call keeps its recipe and weight, and its logic is that stock solution with
    # exactly the listed facts. Break: narrow beta, lose a fact, or change any other key.
    result = corpus_generation(tmp_path, monkeypatch)
    calls = result["manifest"]["calls"]
    rows = [{"configuration": call["run_configuration"], **{k: call["identity"][k] for k in "MNK"},
             "call_count": call["call_count"], "in_file_index": call["recipe"]["in_file_index"],
             "applied": {entry["fact"]: entry["value"] for entry in call["facts_applied"]},
             "not_applied": [entry["fact"] for entry in call["facts_not_applied"]]} for call in calls]
    assert rows == json.loads((DATA / "generation_expected.json").read_text())

    stock = yaml.safe_load((DATA / "stock.yaml").read_text())
    for call in calls:
        facts = facts_applied(call)
        on_solution = {k: v for k, v in facts.items() if k.startswith("Assert") or k == "BespokeNarrowing"}
        on_problem = {k: v for k, v in facts.items() if k not in on_solution}
        recipe = {k: v for k, v in stock["Solutions"][call["recipe"]["in_file_index"]].items() if k != "SolutionUID"}
        logic = result["logic"][call["logic_file"]]
        (solution,) = logic["Solutions"]
        assert logic["ProblemType"] == {**stock["ProblemType"], **on_problem}
        assert solution == {**recipe, **on_solution, "SolutionUID": solution["SolutionUID"]}
        assert logic["ExactLogic"] == [[list(facts["AssertSizeEqual"].values()), [0, 0.0]]]
    assert set(result["logic"]) == {call["logic_file"] for call in calls}
    uids = [logic["Solutions"][0]["SolutionUID"] for logic in result["logic"].values()]
    assert len(set(uids)) == len(uids)
