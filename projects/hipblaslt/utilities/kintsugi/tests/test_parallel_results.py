# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A zero-shot job gives the same records and library files for any number of processes.

Real spawn-context processes run a stub synthesis (``parallel_harness``); no generator, scorer
or GPU. Between runs only times, solution UIDs and the hashes that cover them, and the audit
files' process details may differ.
"""

import copy
import json
from pathlib import Path

import pytest
from kintsugi.advisor.zeroshot import driver, freeze

from . import parallel_harness as harness
from . import zeroshot_fakes as fakes
from .derivation_cases import derive, derive_in_processes
from .test_stages import COUNTS_LAUNCHES, rounding

LABELS = ("a", harness.REFUSE_ALL, "b")  # 12 libraries; every "refused" one fails
LAYOUTS = ("NN", "NT", "TN", "TT")


def _builds(tmp_path, monkeypatch, counts, failures=None, helpers=0, labels=LABELS, tag=""):
    """``{count: (result, completions)}`` of one job per worker count."""
    harness.install(monkeypatch, labels)
    harness.steer(monkeypatch, helpers, failures)
    found = {}
    for workers in counts:
        completions = []
        directory = tmp_path / f"{tag}w{workers}h{helpers}" / "job"
        found[workers] = (harness.build(directory, workers, completions), completions)
    return found


def _rows(result):
    return {(row["type"], row["layout"]): row for row in result["libraries"]}


# --- library workers -------------------------------------------------------------------------


@pytest.mark.timing  # the first library waits at most three seconds for the last one
def test_records_are_the_same_for_any_worker_count(tmp_path, monkeypatch):
    builds = _builds(tmp_path, monkeypatch, (1, 3, 12), failures={"b NT": "raise"})
    reference = harness.comparable(builds[1][0], across_workers=True)
    for workers, (result, _) in builds.items():
        assert harness.comparable(result, across_workers=True) == reference, workers
    result = builds[12][0]
    rows = _rows(result)
    assert rows["a", "NN"]["outcome"] == "built"
    assert rows[harness.REFUSE_ALL, "NN"]["outcome"] == "failed"
    # every library by name, with the seven that succeed, the refused type and the one that raises
    failed = {(harness.REFUSE_ALL, layout) for layout in LAYOUTS} | {("b", "NT")}
    assert {key: row["outcome"] for key, row in rows.items()} == {
        (label, layout): "failed" if (label, layout) in failed else "built"
        for label in LABELS
        for layout in LAYOUTS
    }
    assert [row["outcome"] for row in rows.values()].count("built") == 7
    assert "stub: the library failed" in rows["b", "NT"]["error"]
    assert result["verdict"]["status"] == "checks_failed"
    # Completions came back in another order than submission, and the rows did not follow it.
    planned = [f"{label} {layout}" for label in LABELS for layout in LAYOUTS]
    assert builds[1][1] == planned
    assert builds[12][1].index("a NN") > builds[12][1].index("b TT")
    assert [f"{r['type']} {r['layout']}" for r in result["libraries"]] == planned


def test_stage_records_cover_the_job_and_every_library(tmp_path, monkeypatch):
    result, _ = _builds(tmp_path, monkeypatch, (2,), failures={"b NT": "raise"})[2]
    timing = result["timing"]
    assert timing["schema"] == "kintsugi.stages/1"
    names = [stage["stage"] for stage in timing["stages"]]
    assert names == ["discovery", "provenance", "synthesis", "gate", "record", "freeze", "verify"]
    synthesis = timing["stages"][2]
    assert synthesis["workers"] == 2 and synthesis["libraries"] == 12
    # a worker per library where launches can be counted, unknown elsewhere, never a guess
    assert synthesis["processes_started"] == (12 if COUNTS_LAUNCHES else None)
    assert synthesis["children_cpu_s"] > 0  # the pool's processes ended inside the stage
    covered = sum(stage["wall_s"] for stage in timing["stages"])
    assert timing["to_verdict_s"] >= covered - rounding(len(timing["stages"]))
    assert timing["freeze_check"] == timing["stages"][-1]["freeze_check"] == "verified"
    sealed = fakes.load(tmp_path / "w2h0" / "job" / "zero-shot-job.json")
    assert [s["stage"] for s in sealed["timing"]["stages"]] == names[:4]
    assert "to_verdict_s" not in sealed["timing"]
    record = fakes.load(tmp_path / "w2h0" / "job" / "a" / "record_NN.json")
    stages = {stage["stage"]: stage for stage in record["timing"]["stages"]}
    assert list(stages) == ["setup", "seeds", "search", "write"]
    assert sum(stage["derivations"] for stage in stages.values()) == record["generator_derivations"]
    failed = fakes.load(tmp_path / "w2h0" / "job" / "b" / "record_NT.json")
    assert failed["outcome"] == "failed" and failed["timing"]["total"]["wall_s"] > 0


# --- a worker process that dies --------------------------------------------------------------


@pytest.mark.parametrize("workers", [1, 12])
def test_a_worker_that_dies_after_publishing_leaves_no_library(tmp_path, monkeypatch, workers):
    result, _ = _builds(tmp_path, monkeypatch, (workers,), failures={"a TN": "die-published"})[
        workers
    ]
    root = tmp_path / f"w{workers}h0" / "job"
    # The dead worker's file is on disk, without a record or an audit ...
    withdrawn = sorted(path.name for path in (root / "withdrawn-audit").iterdir())
    assert f"a__{harness.ARCH}_Stub_a_TN.yaml" in withdrawn
    assert not (root / "a" / "record_TN.json").exists()
    assert not (root / "audit" / "a_TN.json").exists()
    # ... and neither it nor any other library stays where a published one would be.
    assert freeze._logic_files(root) == []
    assert all(row["logic_file"] is None for row in result["libraries"])
    assert "BrokenProcessPool" in _rows(result)["a", "TN"]["error"]
    assert result["verdict"] == {"status": "failed", "reasons": ["no logic file was written"]}
    assert result["timing"]["freeze_check"] == "skipped"
    assert "freeze" not in result and not (root / "FROZEN").exists()
    assert result["file_read_audit"]["all_clean"] is False


def test_a_worker_that_dies_fails_the_same_libraries_for_any_worker_count(tmp_path, monkeypatch):
    builds = _builds(tmp_path, monkeypatch, (1, 12), failures={"a TN": "die"})
    assert harness.comparable(builds[12][0], across_workers=True) == harness.comparable(
        builds[1][0], across_workers=True
    )


# --- helper processes of a library -----------------------------------------------------------


def test_derivations_are_the_same_in_any_number_of_helper_processes():
    batches = harness.stub_batches()
    flat = [item for batch in batches for item in batch]
    problem = {"label": "a", "layout": "NN"}
    record = harness.derivation_record(harness.StubOracle(harness.ARCH, problem), batches)
    # duplicates, ties on the digest and both kinds of refusal are all present
    distinct = {harness.oracle_module.genome_key(genome) for genome in flat}
    assert len(distinct) < len(flat) and record["derived"] == len(distinct)
    assert len(record["rows"]) < sum(legal for legal, _, _ in record["requests"])
    assert any(reason.startswith("codegen") for reason in record["refusals"])
    assert any(not reason.startswith("codegen") for reason in record["refusals"])
    for helpers in (1, 2, 4):
        oracle = harness.HelperStubOracle(harness.ARCH, problem).start(helpers)
        try:
            assert harness.derivation_record(oracle, batches) == record, helpers
        finally:
            oracle.stop()
    # each batch alone in a fresh process, last batch first
    spawned = derive_in_processes(
        harness.ARCH, problem, batches[::-1], 3, oracle=harness.StubOracle
    )[::-1]
    found = [[f["legal"], f["reasons"], f["digest"]] for batch in spawned for f in batch]
    assert found == record["requests"]
    assert derive(harness.ARCH, problem, flat, sessions="each", oracle=harness.StubOracle) == [
        f for batch in spawned for f in batch
    ]


@pytest.mark.parametrize(
    "failing, error", [(harness.RAISE, RuntimeError), (harness.DIE, harness.HelperDied)]
)
def test_a_failed_helper_fails_the_batch_whatever_else_it_held(failing, error):
    problem = {"label": "a", "layout": "NN"}
    batch = harness.stub_batches(batches=1)[0]
    for helpers in (1, 3):
        oracle = harness.HelperStubOracle(harness.ARCH, problem).start(helpers)
        try:
            with pytest.raises(error):
                oracle.derive_many(batch[:7] + [{"a": failing, "b": 1, "pad": 0}] + batch[7:])
        finally:
            oracle.stop()


def test_a_failed_helper_fails_its_library_the_same_for_any_helper_count(tmp_path, monkeypatch):
    labels, failures = ("a", "b"), {"a NT": "derive-raise", "b TN": "derive-die"}
    builds = {
        helpers: _builds(tmp_path, monkeypatch, (4,), failures, helpers, labels)[4][0]
        for helpers in (1, 2, 4)
    }
    reference = harness.comparable(builds[1])
    # eight libraries, so the job runs the four workers asked for, or one per CPU of the budget
    budget = builds[1]["cpu_budget"]
    assert 1 <= budget["cpus"] <= 4 and builds[1]["workers"] == min(4, budget["cpus"])
    assert reference["result"]["workers"] == builds[1]["workers"]
    assert reference["result"]["cpu_budget"] == budget
    assert reference["zero-shot-job.json"]["cpu_budget"] == reference["result"]["cpu_budget"]
    for helpers, result in builds.items():
        # result (its workers and CPU budget included, since the worker count is the same),
        # ordered records, the freeze, the audits and every remaining file
        assert harness.comparable(result) == reference, helpers
        rows = _rows(result)
        assert rows["a", "NT"]["error"] == "RuntimeError: stub: the derivation failed"
        assert rows["b", "TN"]["error"].startswith("HelperDied: ")
        failed = [key for key, row in rows.items() if row["outcome"] != "built"]
        assert failed == [("a", "NT"), ("b", "TN")]
        assert result["verdict"]["status"] == "checks_failed"
        assert result["freeze"]["libraries"] == 6
        assert result["file_read_audit"]["all_clean"] is True  # the failed ones are audited
    root = tmp_path / "w4h4" / "job"
    assert reference["audits"] == sorted(
        f"{label}_{layout}.json" for label in labels for layout in LAYOUTS
    )
    assert sorted(path.name for path in (root / "a").iterdir() if path.suffix == ".yaml") == [
        f"{harness.ARCH}_Stub_a_{layout}.yaml" for layout in ("NN", "TN", "TT")
    ]
    # A derivation that raises fails the library the same way without helpers.
    alone = _builds(tmp_path, monkeypatch, (4,), {"a NT": "derive-raise"}, 0, labels, "raise-")[4][
        0
    ]
    helped = _builds(tmp_path, monkeypatch, (4,), {"a NT": "derive-raise"}, 2, labels, "raise-")[4][
        0
    ]
    assert harness.comparable(alone) == harness.comparable(helped)


def test_helpers_do_not_change_a_job(tmp_path, monkeypatch):
    builds = [_builds(tmp_path, monkeypatch, (3,), helpers=n)[3][0] for n in (0, 1, 3)]
    assert builds[0]["verdict"]["status"] == "checks_failed"  # the all-refused type
    plain = harness.comparable(builds[0])
    # at one worker count the helpers change neither it nor the CPU budget, returned or saved
    assert plain["result"]["cpu_budget"] == builds[0]["cpu_budget"] != "<volatile>"
    assert plain["zero-shot-job.json"]["cpu_budget"] == builds[0]["cpu_budget"]
    assert plain["result"]["workers"] == builds[0]["workers"] != "<volatile>"
    assert harness.comparable(builds[1]) == plain
    assert harness.comparable(builds[2]) == plain
    # between worker counts both are masked, and nothing else is
    across = harness.comparable(builds[0], across_workers=True)
    assert across["result"]["cpu_budget"] == across["result"]["workers"] == "<volatile>"
    assert across["zero-shot-job.json"]["cpu_budget"] == "<volatile>"
    differing = {
        (name, key)
        for name in plain
        if isinstance(plain[name], dict)
        for key in plain[name]
        if plain[name][key] != across[name][key] and key != "timing"
    }
    # (of the stage records, the worker count of the job's synthesis stage is left out as well)
    facts = harness.stage_facts(builds[0]["timing"])
    assert plain["result"]["timing"] == facts
    assert facts["stages"][2].pop("workers") == builds[0]["workers"]
    assert across["result"]["timing"] == facts
    name = "a/record_NN.json"
    assert across[name]["timing"] == plain[name]["timing"]  # all of a library's stages
    assert differing == {
        ("result", "workers"),
        ("result", "cpu_budget"),
        ("zero-shot-job.json", "workers"),
        ("zero-shot-job.json", "cpu_budget"),
    }
    # the stage records are compared too, so a job whose synthesis stage held one more library
    # differs, and so does one whose serial stage had another worker count
    for stage, fact in ((2, "libraries"), (0, "workers")):
        changed = copy.deepcopy(builds[0])
        changed["timing"]["stages"][stage][fact] += 1
        assert harness.comparable(changed) != plain
        assert harness.comparable(changed, across_workers=True) != across
    assert [stage["stage"] for stage in plain[name]["timing"]["stages"]] == [
        "setup",
        "seeds",
        "search",
        "write",
    ]
    assert sum(stage["derivations"] for stage in plain[name]["timing"]["stages"]) > 0
    assert "wall_s" not in plain[name]["timing"]["stages"][0]
    # ... and a saved library record whose stage derived one more
    saved = Path(builds[0]["out_dir"]) / name
    record = json.loads(saved.read_text())
    record["timing"]["stages"][1]["derivations"] += 1
    saved.chmod(0o644)
    saved.write_text(json.dumps(record))
    for options in ({}, {"across_workers": True}):
        again = harness.comparable(builds[0], **options)
        differing = {key for key in again if again[key] != (across if options else plain)[key]}
        assert differing == {name}


# --- the comparison itself -------------------------------------------------------------------


def test_the_comparison_refuses_solution_uids_shared_by_two_libraries(tmp_path, monkeypatch):
    # The fake worker names its UIDs by the label's first letter, so "a1" and "a2" collide.
    fakes.install(monkeypatch, labels=("a1", "a2"), arch=harness.ARCH)
    result = harness.build(tmp_path / "job", 1)
    assert result["verdict"]["status"] == "checks_passed"
    with pytest.raises(AssertionError, match="solution UID 0uaNN0 is in"):
        harness.comparable(result)


STYLES = (
    "- {{SolutionUID: '{0}', a: 1}}\n",
    '- {{"a": 1, "SolutionUID": "{0}"}}\n',
    "- SolutionUID: {0}\n",
)


@pytest.mark.parametrize("line", STYLES)
def test_the_comparison_masks_a_uid_only_where_it_is_a_solution_uid(tmp_path, line):
    def written(name, uids, note="", line=line):
        path = tmp_path / name
        path.write_text(f"Note: {note}\nSolutions:\n" + "".join(map(line.format, uids)))
        return harness.masked_logic(path)

    # two files that differ in their UIDs alone agree, and nothing but the two values is
    # masked, so the quotes around them stay
    first = written("first.yaml", ["stub-aa", "stub-ab"])
    assert first == written("second.yaml", ["stub-ba", "stub-bb"])
    assert first == "Note: \nSolutions:\n" + 2 * line.format("<volatile>")
    # so the same UIDs written in another style are another text
    for other in STYLES:
        restyled = written("restyled.yaml", ["stub-aa", "stub-ab"], line=other)
        assert (restyled == first) == (other == line)
    # a UID that is also in another field, under a key that ends alike, or in a comment
    # stays there, so two such files differ
    for note in (
        "{}",
        "{{OtherSolutionUID: {}}}",
        "{{SolutionUID: {}}}",  # the key itself, outside the solutions
        "x # SolutionUID: {}",
        "x # {{SolutionUID: {}}}",
    ):
        copied = written("copied.yaml", ["stub-ca", "stub-cb"], note=note.format("stub-ca"))
        masked = 2 * line.format("<volatile>")
        assert copied == f"Note: {note.format('stub-ca')}\nSolutions:\n{masked}", note
        assert copied != written("other.yaml", ["stub-da", "stub-db"], note=note.format("stub-da"))
    # one UID on two solutions is not masked into agreement
    with pytest.raises(AssertionError, match="is the value of 2 fields"):
        written("twice.yaml", ["stub-ea", "stub-ea"])


def test_the_comparison_keeps_the_yaml_around_a_solution_uid(tmp_path):
    def masked(text):
        (tmp_path / "logic.yaml").write_text(text)
        return harness.masked_logic(tmp_path / "logic.yaml")

    # a tag stays, so a tagged and a plain UID are two texts
    assert masked("Solutions:\n- SolutionUID: !!str stub-aa\n") == (
        "Solutions:\n- SolutionUID: !!str <volatile>\n"
    )
    assert (
        masked("Solutions:\n- SolutionUID: stub-bb\n") == "Solutions:\n- SolutionUID: <volatile>\n"
    )
    # the text 7 and the number 7 are two UIDs, as the freeze reads them
    assert masked("Solutions:\n- {SolutionUID: '7'}\n- {SolutionUID: 7}\n") == (
        "Solutions:\n- {SolutionUID: '<volatile>'}\n- {SolutionUID: <volatile>}\n"
    )
    with pytest.raises(AssertionError, match="is the value of 2 fields"):
        masked("Solutions:\n- {SolutionUID: 7}\n- {SolutionUID: 7}\n")
    # a UID given by an alias is written elsewhere, so it is refused and that text is left alone
    with pytest.raises(AssertionError, match="not written as a plain value of its key"):
        masked("Note: &uid stub-cc\nSolutions:\n- {SolutionUID: *uid}\n")


def test_the_comparison_sees_a_changed_hash_that_no_uid_feeds(tmp_path, monkeypatch):
    result, _ = _builds(tmp_path, monkeypatch, (2,), labels=("a",))[2]
    reference = harness.comparable(result)
    assert harness.comparable(copy.deepcopy(result)) == reference
    for path in (("provenance", "toolchain", "sha256"), ("provenance", "scorer", "module_sha256")):
        changed = copy.deepcopy(result)
        node = changed
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = "f" * 64
        assert harness.comparable(changed) != reference, path
    # ... and a freeze whose UIDs are not the record's is refused before anything is masked.
    root = tmp_path / "w2h0" / "job"
    frozen = json.loads((root / "freeze.json").read_text())
    frozen["published"][0]["solution_uids"][0] = "another"
    (root / "freeze.json").chmod(0o644)
    (root / "freeze.json").write_text(json.dumps(frozen))
    with pytest.raises(AssertionError, match="freeze UIDs differ"):
        harness.comparable(result)
    assert driver.final_verdict(result)["status"] == "failed"  # and the freeze does not verify
