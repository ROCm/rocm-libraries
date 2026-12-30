# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Challenge evidence from the frozen job, with adaptive search and known failing sizes."""

import json
import re

import pytest
from kintsugi.advisor.zeroshot import challenge, driver, shapes

from . import zeroshot_fakes as fakes

ARCH = "gfx1201"
FRESH, KNOWN_FAILING = challenge.FRESH, challenge.KNOWN_FAILING


def _job(tmp_path, monkeypatch, record):
    fakes.install(monkeypatch, overrides={("a", "TT"): record})
    driver.build_all(ARCH, tmp_path, progress=lambda _: None)


def _small(batch, **extra):
    return dict(m=11, n=13, k=17, batch=batch, **extra)


@pytest.mark.parametrize("cap", ["max_mnk", "max_elements"])
def test_only_unseen_sizes_enter_the_challenge(tmp_path, monkeypatch, cap):
    record = fakes.shape_record(ARCH)
    # Sizes only one library used, including the feedback of a round before the last.
    record["sizes"]["splits"]["train"] = [[11, 13, 17, 8]]
    record["rounds"][0]["feedback_sizes"][0]["batch"] = 9
    last = record["rounds"][-1]
    last["worst_sizes"].append(_small(7, loss=0.2))
    last["uncovered_sizes"] = [_small(10)]
    last["unscored_sizes"] = [_small(6)]
    _job(tmp_path, monkeypatch, record)
    per_matrix = 11 * 13 * 17 if cap == "max_mnk" else 11 * 13 + 11 * 17 + 13 * 17
    parameters = {cap: 11 * per_matrix, "per_stratum": 0}
    caps = {name: {**challenge.DEFAULTS, **parameters}[name] for name in ("max_mnk", cap)}
    caps.setdefault("max_elements", challenge.DEFAULTS["max_elements"])

    def proposals(count, seed, domain, stratum):
        assert domain == shapes.capped(record["selection_check"]["domain"], **caps)
        return [_small(b, stratum=stratum) for b in (*range(1, 13), 11)]

    monkeypatch.setattr(shapes, "sobol", proposals)
    # Changing the live setting after freeze must have no effect.
    monkeypatch.setenv(shapes.MEMORY_SETTING, "1")
    result = challenge.draw(tmp_path, **parameters)
    manifest, sizes = result["manifest"], result["sizes"]
    assert manifest["parameters"]["per_stratum"] == 0
    fresh = [s for s in sizes if s["sample"] == FRESH]
    assert {shapes.key(s) for s in fresh} == {(11, 13, 17, 11)} and len(fresh) == len(fakes.LAYOUTS)
    # Batches 1 to 10, the probe at 12 and the fake's two larger holes were scored or left.
    assert manifest["reserved_sizes"] == 13
    failing = [s for s in sizes if s["sample"] == KNOWN_FAILING]
    assert {(s["layout"], s["batch"]) for s in failing} == {("TT", 6), ("TT", 7), ("TT", 10)}
    assert {s["stratum"] for s in failing} == {"known_failing"}
    # The larger failing size is outside the cap, so it is counted and not listed as a case.
    for pair, counts in manifest["pairs"].items():
        own = pair.endswith("TT")
        assert counts == {FRESH: 1, KNOWN_FAILING: 3 if own else 0}
        assert manifest["known_failing_sizes"][pair] == {
            "recorded": 4 if own else 1,
            "kept": counts[KNOWN_FAILING],
        }
        assert manifest["strata"][pair] == {
            "challenge": {"requested": 64, "drawn": 13, "duplicates": 1, "reserved": 11, "kept": 1}
        }
    assert manifest["samples"] == {FRESH: len(fresh), KNOWN_FAILING: 3}
    assert manifest["sizes"] == len(sizes)
    assert challenge.draw(tmp_path, **parameters)["manifest"] == manifest


# What the draw says of a record, either the part that is missing or the rule it breaks.
NAMED = {
    "splits": "('splits')",
    "probes": "('probes')",
    "feedback_sizes": "(feedback has 1 recorded sizes, expected 2)",
    "worst_case_sizes": "(worst_case has 0 recorded sizes, expected 1)",
    "batch": "('batch')",
    "memory": "('memory')",
    "axis order": "(unknown synthesis size order)",
    "sampled size": "(train: batch outside [1, ",
    "probe size": "(probes: not a size)",
    "hole size": "sizes (batch outside [1, ",
    "certificate domain": "(the selection check and sampling domains differ)",
}


@pytest.mark.parametrize(
    "missing",
    [
        "splits",
        "probes",
        "feedback_sizes",
        "worst_case_sizes",
        "batch",
        "memory",
        "axis order",
        "sampled size",
        "probe size",
        "hole size",
        "certificate domain",
    ],
)
def test_incomplete_records_cannot_claim_independence(tmp_path, monkeypatch, missing):
    record = fakes.shape_record(ARCH)
    if missing in ("splits", "probes"):
        del record["sizes"][missing]
    elif missing == "batch":
        del record["rounds"][-1]["worst_sizes"][0]["batch"]
    elif missing == "memory":
        del record["selection_check"]["domain"]["memory"]
    elif missing == "axis order":
        record["sizes"]["axes"].reverse()
    elif missing == "sampled size":  # a batch of zero is in no domain
        record["sizes"]["splits"]["train"][0][3] = 0
    elif missing == "probe size":
        record["sizes"]["probes"][0][3] = "12"
    elif missing == "hole size":
        record["rounds"][-1]["worst_sizes"][0]["batch"] = 0
    elif missing == "certificate domain":
        record["selection_check"]["domain"]["compute_units"] += 1
    else:
        record["rounds"][0][missing] = []
    _job(tmp_path, monkeypatch, record)
    with pytest.raises(challenge.ChallengeError, match="TT.*recorded synthesis sizes") as refused:
        challenge.draw(tmp_path)
    assert NAMED[missing] in str(refused.value)
    assert not (tmp_path / challenge.DIRECTORY).exists()


def test_holes_cannot_fill_an_empty_independent_set(tmp_path, monkeypatch):
    _job(tmp_path, monkeypatch, fakes.shape_record(ARCH))
    hole = dict(fakes.HOLE, stratum="challenge")
    monkeypatch.setattr(shapes, "sobol", lambda *a, **kw: [hole])
    with pytest.raises(challenge.ChallengeError, match="no fresh case for a NN"):
        challenge.draw(tmp_path, per_stratum=0)
    assert not (tmp_path / challenge.DIRECTORY).exists()


def test_partial_job_excludes_splits_of_an_unpublished_library(tmp_path, monkeypatch):
    sizes = fakes.shape_record(ARCH)["sizes"]
    sizes["splits"]["routing"] = [[11, 13, 17, 8]]
    del sizes["feedback"]
    failed = dict(sizes=sizes, outcome="failed", logic_file=None, rounds=[], selection_check={})
    _job(tmp_path, monkeypatch, failed)
    proposals = [_small(b, stratum="challenge") for b in (8, 9)]
    monkeypatch.setattr(shapes, "sobol", lambda *a, **kw: proposals)
    result = challenge.draw(tmp_path, per_stratum=0)
    assert {s["batch"] for s in result["sizes"] if s["sample"] == FRESH} == {9}
    assert "a TT" not in result["manifest"]["pairs"]


def _rewrite(tmp_path, manifest, sizes):
    directory = tmp_path / challenge.DIRECTORY
    (directory / "manifest.json").write_text(json.dumps(manifest))
    (directory / "sizes.json").write_text(json.dumps(sizes))


@pytest.mark.parametrize("forged", ["promoted hole", "subset", "seed", "reserved_sizes", "order"])
def test_a_consistent_forgery_is_not_the_sealed_draw(tmp_path, monkeypatch, forged):
    _job(tmp_path, monkeypatch, fakes.shape_record(ARCH))
    drawn = challenge.draw(tmp_path)
    manifest, sizes = json.loads(json.dumps([drawn["manifest"], drawn["sizes"]]))
    if forged == "promoted hole":  # a known failing size relabelled as an independent case
        hole = next(s for s in sizes if s["sample"] == KNOWN_FAILING)
        hole["sample"] = FRESH
        counts = manifest["pairs"][f"{hole['type']} {hole['layout']}"]
        counts[FRESH], counts[KNOWN_FAILING] = counts[FRESH] + 1, counts[KNOWN_FAILING] - 1
    elif forged == "subset":  # one hand-picked fresh case per pair, counts and digest to match
        kept = {}
        for size in sizes:
            if size["sample"] == FRESH:
                kept.setdefault((size["type"], size["layout"]), size)
        sizes = list(kept.values())
        manifest["pairs"] = dict.fromkeys(manifest["pairs"], {FRESH: 1, KNOWN_FAILING: 0})
        manifest["sizes"] = len(sizes)
    elif forged == "order":
        sizes.reverse()
    else:
        manifest[forged] += 1
    counts = manifest["pairs"].values()
    manifest["samples"] = {
        sample: sum(c[sample] for c in counts) for sample in (FRESH, KNOWN_FAILING)
    }
    manifest["sizes_sha256"] = challenge._digest(sizes)
    _rewrite(tmp_path, manifest, sizes)
    with pytest.raises(challenge.ChallengeError, match="not the set this freeze draws"):
        challenge.draw(tmp_path)
    _rewrite(tmp_path, drawn["manifest"], drawn["sizes"])
    again = challenge.draw(tmp_path)
    assert again["status"] == "existing"
    assert (again["manifest"], again["sizes"]) == (drawn["manifest"], drawn["sizes"])


@pytest.mark.parametrize("other", [{}, {"draws": 8}])
def test_a_concurrent_draw_never_yields_a_second_set(tmp_path, monkeypatch, other):
    _job(tmp_path, monkeypatch, fakes.shape_record(ARCH))
    publish = challenge._publish
    winner = {}

    def interleaved(out, manifest, sizes):
        # Another call publishes between this call's computation and its own publication.
        monkeypatch.setattr(challenge, "_publish", publish)
        winner.update(challenge.draw(tmp_path, **other))
        return publish(out, manifest, sizes)

    monkeypatch.setattr(challenge, "_publish", interleaved)
    if other:
        with pytest.raises(challenge.ChallengeError, match="never redrawn"):
            challenge.draw(tmp_path)
    else:
        loser = challenge.draw(tmp_path)
        assert loser["status"] == "existing"
        assert (loser["manifest"], loser["sizes"]) == (winner["manifest"], winner["sizes"])
    assert winner["status"] == "drawn"
    directory = tmp_path / challenge.DIRECTORY
    assert sorted(p.name for p in directory.parent.iterdir()) == [directory.name]
    assert json.loads((directory / "sizes.json").read_text()) == winner["sizes"]
    assert json.loads((directory / "manifest.json").read_text()) == winner["manifest"]


@pytest.mark.parametrize(
    "stored, words",
    [
        ("another freeze", "evaluation/challenge/manifest.json states another freeze, or none"),
        (
            "another protocol",
            "evaluation/challenge/manifest.json states another sampling protocol, or none",
        ),
        (
            "no manifest object",
            "evaluation/challenge/manifest.json must hold a JSON object and sizes.json a JSON array",
        ),
        (
            "no parameters",
            "the parameters in evaluation/challenge/manifest.json are missing; evaluation sizes "
            "are never redrawn",
        ),
        ("a cut manifest", "evaluation/challenge/manifest.json or sizes.json is unreadable: "),
        ("no manifest", "the evaluation sizes could not be published"),
    ],
)
def test_a_stored_set_that_is_not_this_draw_is_neither_served_nor_replaced(
    tmp_path, monkeypatch, stored, words
):
    _job(tmp_path, monkeypatch, fakes.shape_record(ARCH))
    drawn = challenge.draw(tmp_path)
    directory = tmp_path / challenge.DIRECTORY
    manifest = directory / "manifest.json"
    if stored == "another freeze":
        manifest.write_text(json.dumps(dict(drawn["manifest"], freeze_digest="0" * 64)))
    elif stored == "another protocol":
        manifest.write_text(json.dumps(dict(drawn["manifest"], schema="kintsugi.challenge/1")))
    elif stored == "no manifest object":
        manifest.write_text("[]")
    elif stored == "no parameters":
        manifest.write_text(
            json.dumps({k: v for k, v in drawn["manifest"].items() if k != "parameters"})
        )
    elif stored == "a cut manifest":
        manifest.write_text(manifest.read_text()[:-2])
    else:
        manifest.unlink()
    kept = {path.name: path.read_bytes() for path in directory.iterdir()}
    with pytest.raises(challenge.ChallengeError, match=re.escape(words)):
        challenge.draw(tmp_path)
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == kept
    assert sorted(p.name for p in directory.parent.iterdir()) == [directory.name]


def test_the_command_line_draws_once_and_then_checks_the_stored_set(tmp_path, monkeypatch, capsys):
    _job(tmp_path, monkeypatch, fakes.shape_record(ARCH))
    small = [str(tmp_path), "--draws", "8", "--per-stratum", "0"]
    assert challenge.main(small) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == fakes.load(tmp_path / challenge.DIRECTORY / "manifest.json")
    assert printed["parameters"] == dict(challenge.DEFAULTS, draws=8, per_stratum=0)
    assert challenge.main(small) == 0  # run again it checks the stored set and prints it
    assert json.loads(capsys.readouterr().out) == printed
    assert challenge.main([str(tmp_path)]) == 1  # with other parameters it is never redrawn
    refused = capsys.readouterr()
    assert refused.out == "" and refused.err == (
        "challenge: the parameters in evaluation/challenge/manifest.json are "
        f"{printed['parameters']}, not the ones given; evaluation sizes are never redrawn\n"
    )


def test_default_caps_report_every_stratum(tmp_path, monkeypatch):
    _job(tmp_path, monkeypatch, fakes.shape_record(ARCH))
    result = challenge.draw(tmp_path)
    manifest = result["manifest"]
    parameters = manifest["parameters"]
    for pair, report in manifest["strata"].items():
        assert set(report) == {"challenge", *shapes.STRATA}
        for name, entry in report.items():
            assert (
                entry["requested"] == parameters["draws" if name == "challenge" else "per_stratum"]
            )
            assert entry["drawn"] == entry["duplicates"] + entry["reserved"] + entry["kept"]
            assert entry["drawn"] or entry["infeasible"]
        # One operand alone has more than 2^30 elements once two of M, N and K are large.
        for name in ("large_m_n", "large_m_k", "large_n_k"):
            assert "max_elements" in report[name]["infeasible"][name]
        assert manifest["pairs"][pair][FRESH] == sum(e["kept"] for e in report.values())
        assert manifest["known_failing_sizes"][pair] == {"recorded": 1, "kept": 1}
    for size in result["sizes"]:
        m, n, k, batch = shapes.key(size)
        assert batch * m * n * k <= parameters["max_mnk"]
        assert batch * (m * k + k * n + m * n) <= parameters["max_elements"]
    assert any(s["k"] == 0 and s["sample"] == FRESH for s in result["sizes"])


def test_sizes_seen_before_a_failure_stay_reserved(tmp_path, monkeypatch):
    partial = {"axes": list(shapes.AXES), "observed": [[11, 13, 17, 8], [1024, 1024, 1024, 1]]}
    failed = dict(sizes=partial, outcome="failed", logic_file=None, error="boom")
    _job(tmp_path, monkeypatch, failed)
    proposals = [_small(b, stratum="challenge") for b in (8, 9)]
    monkeypatch.setattr(shapes, "sobol", lambda *a, **kw: proposals)
    result = challenge.draw(tmp_path, per_stratum=0)
    assert {s["batch"] for s in result["sizes"] if s["sample"] == FRESH} == {9}
    assert "a TT" not in result["manifest"]["pairs"]


@pytest.mark.parametrize("lost", ["sizes", "record", "another library's record"])
def test_an_unknown_history_refuses_the_draw(tmp_path, monkeypatch, lost):
    failed = dict(sizes=None, outcome="failed", logic_file=None, error="worker died")
    fakes.install(monkeypatch, overrides={("a", "TT"): failed})
    if lost != "sizes":
        run = fakes.Pool.worker

        def no_record(arch, label, layout, out_dir, *rest):
            record = run(arch, label, layout, out_dir, *rest)
            name = f"{driver.slug(label)}/record_{layout}.json"
            if layout == "TT" and lost == "record":
                # as if the worker wrote no record, since the freeze refuses a removed one
                (tmp_path / name).unlink()
                del record["written"][name]
            elif layout == "TT":  # the record it wrote says it is the NN library's
                stored = dict(fakes.load(tmp_path / name), layout="NN")
                (tmp_path / name).write_text(json.dumps(stored))
                fakes.rewrote(record, tmp_path / name)
            return record

        fakes.Pool.worker = no_record
    driver.build_all(ARCH, tmp_path, progress=lambda _: None)
    with pytest.raises(challenge.ChallengeError, match="a TT.*independent") as refused:
        challenge.draw(tmp_path)
    named = {
        "sizes": "incomplete or invalid recorded synthesis sizes",
        "record": "(no frozen a/record_TT.json)",
        "another library's record": "(the library record belongs to another type or layout)",
    }
    assert named[lost] in str(refused.value)
    assert not (tmp_path / challenge.DIRECTORY).exists()


def test_a_failed_search_records_what_its_scorer_saw(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import synth

    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "-1")  # the worker sets it, and for good

    def stop(arch, label, layout, out_dir, observed, *rest):
        observed.update({(2, 10, 19380, 1): None, (1024, 1024, 1024, 1): None})
        raise RuntimeError("after ten training columns")

    monkeypatch.setattr(synth, "_synthesize", stop)
    record = driver._worker(ARCH, "f16->f16/f32", "TT", str(tmp_path), [], {})
    assert record["outcome"] == "failed" and "ten training columns" in record["error"]
    stored = fakes.load(tmp_path / "f16_f16_f32" / "record_TT.json")
    assert stored["sizes"] == record["sizes"]
    assert [shapes.key(s) for s in challenge.synthesis_sizes(stored)] == [
        (2, 10, 19380, 1),
        (1024, 1024, 1024, 1),
    ]
