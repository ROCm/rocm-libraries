# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Opt-in tuning controls; deterministic CPU evidence, not GPU benchmarks."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import random
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from test_adaptive_search_coordinator import (
    ABCD, AS, TE_OPS, FakeAdapter, ck_search, events, json_pairs, rec, run, scripted,
    settings, strict,
)

sys.path.insert(0, str(TE_OPS / "gemm"))
import compare_search as compare  # noqa: E402
from gemm_search import read_ranked_csv  # noqa: E402


@pytest.mark.parametrize("extra, message", [
    ({"portfolio_members": ["tpe"]}, "strategy=portfolio"),
    ({"strategy": "portfolio", "portfolio_members": []}, "distinct"),
    ({"strategy": "portfolio", "portfolio_members": ["tpe", "tpe"]}, "distinct"),
    ({"strategy": "portfolio", "portfolio_members": [["tpe"]]}, "distinct"),
    ({"strategy": "portfolio", "portfolio_members": ["portfolio"]}, "distinct"),
    ({"build_aware": {}}, "requires TPE"),
    ({"strategy": "portfolio", "portfolio_members": ["hill", "de"],
      "build_aware": {}}, "requires TPE"),
    ({"strategy": "tpe", "build_aware": {"rank_fraction": 0}}, "in \\(0, 1]"),
    ({"strategy": "gp", "build_aware": {"explore_probability": 2}}, "in \\[0, 1]"),
    ({"confirm": {"mode": "adaptive"}}, "fixed or race"),
    ({"confirm": {"min_calls": 3}}, "require mode=race"),
    ({"confirm": {"mode": "race", "min_calls": 2}}, ">= 3"),
    ({"confirm": {"mode": "race", "fresh_calls": 2}}, ">= min_calls"),
    ({"confirm": {"mode": "race", "alpha": 0}}, "in \\(0, 1\\)"),
    ({"confirm": {"mode": "race", "margin": -1}}, ">= 0"),
    ({"strategy": "gp", "tpe_candidate_pool": "listed"}, "requires strategy=tpe"),
    ({"strategy": "tpe", "tpe_candidate_pool": "invalid"}, "sampled or listed"),
    ({"strategy": "tpe", "tpe_candidate_pool": True}, "expected type str"),
    ({"strategy": "gp", "tpe_n_startup": 8}, "tpe_n_startup requires strategy=tpe"),
    ({"strategy": "tpe", "tpe_n_startup": 0}, ">= 1"),
    ({"strategy": "tpe", "tpe_gamma_schedule": "sqrt"}, "requires tpe_candidate_pool=listed"),
    ({"strategy": "tpe", "tpe_candidate_pool": "listed", "tpe_gamma_schedule": "log"},
     "linear or sqrt"),
])
def test_experimental_settings_fail_explicitly(extra, message):
    with pytest.raises(AS.SettingsError, match=message):
        settings(**extra)


def test_opt_in_settings_round_trip_and_defaults_stay_disabled():
    plain = settings().to_json()
    assert "build_aware" not in plain and "portfolio_members" not in plain
    assert plain["confirm"] == {"finalists": 2, "fresh_calls": 3}
    assert plain.keys().isdisjoint(
        {"tpe_candidate_pool", "tpe_n_startup", "tpe_gamma_schedule"})
    new = settings(
        strategy="portfolio", portfolio_members=["hill", "gp", "de", "tpe"],
        build_aware={"rank_fraction": 0.25, "explore_probability": 0.4},
        confirm={"mode": "race", "fresh_calls": 7, "min_calls": 4,
                 "alpha": 0.02, "margin": 0.005},
    )
    assert AS.SearchSettings.from_json(new.to_json()) == new


class DeviceAdapter(FakeAdapter):
    def confirm(self, requests):
        return [replace(o, device=str(list(self.problems).index(o.request.problem_key)))
                for o in super().confirm(requests)]


def test_race_eliminates_clear_losers_after_minimum_and_learns_noise(tmp_path):
    lat = {("P1", "A"): 1.0, ("P1", "B"): 2.0, ("P1", "C"): 3.0}
    ad = DeviceAdapter({"P1": ABCD}, lat=lat)
    summary, _, co = run(
        tmp_path, ad, {"P1": [["A", "B"], ["C"]]},
        confirm={"mode": "race", "finalists": 3, "min_calls": 3, "fresh_calls": 9},
    )
    assert summary.winners == {"P1": "A"} and summary.counts["confirm_calls"] == 9
    meta = strict(tmp_path / "out" / "summary.json")
    assert meta["confirmation"]["P1"]["eliminated"] == ["B", "C"]
    assert meta["confirmation"]["P1"]["looks"] == 1
    assert meta["confirmation"]["P1"]["max_looks"] == 7
    assert meta["confirmation"]["P1"]["call_sigma"] == 0.003
    assert len(meta["confirmation"]["P1"]["noise_model"]["pairs"]) == 3
    assert meta["winners"]["P1"]["calls_ms"] == [1.0] * 3
    assert co.noise.call_sigma is None  # confirmation does not rewrite discovery
    assert [r.kernel_name for r in ad.confirmed[1]] == ["B", "C", "A"]


def test_race_ties_use_maximum_calls_and_report_unresolved_order(tmp_path):
    repeats = [1.0, 1.1, 0.9, 1.2, 0.8, 1.0]
    script = {("P1", k): [("ok", v) for v in repeats] for k in "AB"}
    ad = DeviceAdapter({"P1": ABCD}, confirm_script=script)
    summary, _, _ = run(tmp_path, ad, {"P1": [["A", "B"]]},
                        confirm={"mode": "race", "fresh_calls": 6})
    assert summary.counts["confirm_calls"] == 12
    meta = strict(tmp_path / "out" / "summary.json")
    winner = meta["winners"]["P1"]
    assert winner["selection"] == "budget_exhausted"
    assert winner["tied_kernels"] == ["A", "B"] and winner["calls_ms"] == repeats
    assert meta["confirmation"]["P1"]["call_sigma"] > 0.003
    assert len(meta["confirmation"]["P1"]["noise_model"]["pairs"]) == 6
    looks = events(tmp_path / "out", "race")
    assert len(looks) == 4
    assert all(e["alpha_per_look"] == 0.05 / 4 and not e["eliminated"] for e in looks)


@pytest.mark.parametrize("status, value", [
    ("numeric_fail", None), ("timeout", None), ("cancelled", None),
    ("host_memory", None), ("unattempted", None), ("ok", math.nan),
])
def test_race_never_reuses_failed_or_invalid_confirmation(tmp_path, status, value):
    ad = DeviceAdapter({"P1": ABCD},
                       confirm_script={("P1", "A"): [(status, value)]})
    summary, _, _ = run(tmp_path, ad, {"P1": [["A", "B"]]},
                        confirm={"mode": "race", "fresh_calls": 5})
    assert summary.winners == {"P1": "B"}
    assert summary.counts["confirm_calls"] == 4
    assert sum(r.kernel_name == "A" for calls in ad.confirmed for r in calls) == 1


def test_race_all_fail_has_no_discovery_fallback(tmp_path):
    ad = DeviceAdapter({"P1": ABCD},
                       confirm_script={("P1", k): [("numeric_fail", None)] for k in "AB"})
    summary, _, _ = run(tmp_path, ad, {"P1": [["A", "B"]]},
                        confirm={"mode": "race", "fresh_calls": 5})
    assert summary.winners == {} and summary.exit_code == 1
    assert "no finalist passed" in summary.unresolved["P1"]


@pytest.mark.parametrize("mode", ["fixed", "race"])
@pytest.mark.parametrize("discovered", [True, False])
def test_confirmation_preserves_failure_reasons_and_accounting(tmp_path, mode, discovered):
    ad = DeviceAdapter(
        {"P1": ABCD, "empty": []},
        script={} if discovered else {("P1", k): ["numeric_fail"] for k in "AB"},
        confirm_script={("P1", k): [("ok", 1.0), ("timeout", None)] for k in "AB"},
    )
    logs = []
    co = AS.SearchCoordinator(
        ad, settings(confirm={"mode": mode, "fresh_calls": 5}), tmp_path / "out",
        strategy_factory=scripted({"P1": [["A", "B"]]})[0],
        log=logs.append,
    )
    result = co.run()
    assert result.winners == {} and result.exit_code == 1
    expected = 4 if discovered else 0
    assert result.counts["confirm_calls"] == co.ledger.confirm_calls == expected
    assert len(events(tmp_path / "out", "confirm")) == expected
    assert result.unresolved["empty"] == "no eligible candidates"
    if discovered:
        assert "A: ok,timeout" in result.unresolved["P1"]
        assert "B: ok,timeout" in result.unresolved["P1"]
        assert any("confirming 2 finalist(s)" in line for line in logs)
    else:
        assert "no verified discovery measurement (search:" in result.unresolved["P1"]


def test_race_single_finalist_uses_minimum_calls(tmp_path):
    summary, _, co = run(
        tmp_path, DeviceAdapter({"P1": ABCD}), {"P1": [["A"]]},
        confirm={"mode": "race", "fresh_calls": 9},
    )
    assert summary.winners == {"P1": "A"}
    assert summary.counts["confirm_calls"] == co.ledger.confirm_calls == 3


def test_race_failure_after_a_statistical_look_preserves_survivor_accounting(tmp_path):
    ad = DeviceAdapter(
        {"P1": ABCD},
        confirm_script={("P1", "A"): [("ok", 1.0)] * 3 + [("timeout", None)]},
    )
    result, _, co = run(tmp_path, ad, {"P1": [["A", "B"]]},
                        confirm={"mode": "race", "fresh_calls": 9})
    meta = strict(tmp_path / "out" / "summary.json")
    assert result.winners == {"P1": "B"}
    assert result.counts["confirm_calls"] == co.ledger.confirm_calls == 8
    assert len(events(tmp_path / "out", "confirm")) == 8
    assert meta["confirmation"]["P1"]["failed"] == {"A": "timeout"}
    assert meta["confirmation"]["P1"]["looks"] == 2
    assert meta["winners"]["P1"]["calls_ms"] == [1.0] * 4


@pytest.mark.parametrize("device", ["", "other"])
def test_race_requires_consistent_known_device(tmp_path, device):
    class ChangedDevice(DeviceAdapter):
        def confirm(self, requests):
            got = super().confirm(requests)
            return [replace(o, device=device) for o in got] if len(self.confirmed) == 2 else got

    summary, _, _ = run(tmp_path, ChangedDevice({"P1": ABCD}), {"P1": [["A", "B"]]},
                        confirm={"mode": "race", "fresh_calls": 5})
    assert not summary.winners and "requires one known device" in summary.error


def test_race_keeps_original_hypothesis_count_after_a_failure(tmp_path, monkeypatch):
    sizes = []
    real = ck_search.holm

    def holm(values):
        sizes.append(len(values))
        return real(values)

    monkeypatch.setattr(ck_search, "holm", holm)
    ad = DeviceAdapter({"P1": ABCD},
                       confirm_script={("P1", "C"): [("numeric_fail", None)]})
    summary, _, _ = run(tmp_path, ad, {"P1": [["A", "B"], ["C"]]},
                        confirm={"mode": "race", "finalists": 3, "fresh_calls": 5})
    assert sizes == [6, 6, 6] and summary.counts["confirm_calls"] == 11


def test_build_preference_only_chooses_reusable_near_ties_and_reserves_exploration():
    space = ck_search.SearchSpace.from_configs([{"x": i} for i in range(10)])
    genomes = [space.encode({"x": i}) for i in range(10)]
    pref = ck_search.BuildPreference(rank_fraction=0.2, explore_probability=0)
    pref.keys = {space.key(genomes[2])}
    scores = list(range(10, 0, -1))
    assert pref.choose(space, random.Random(0), genomes, scores, 0) == genomes[0]
    pref.keys.add(space.key(genomes[1]))
    assert pref.choose(space, random.Random(0), genomes, scores, 0) == genomes[1]
    assert pref.selections == 1
    pref.explore_probability = 1
    assert pref.choose(space, random.Random(0), genomes, scores, 0) == genomes[0]
    pref.explore_probability = 0
    pref.keys = {space.key(genomes[9])}
    assert pref.choose(space, random.Random(0), genomes, [1.0] * 10, 0) == genomes[9]


@pytest.mark.parametrize("name", ["tpe", "gp", "coupled_tpe"])
def test_model_reuse_choice_happens_before_trial_ownership(name):
    space = ck_search.SearchSpace.from_configs([{"x": i} for i in range(30)])
    strategy = ck_search.make_strategy(name, space, options={"n_startup": 2})
    for t in strategy.ask(2):
        strategy.tell([ck_search.Observation(
            t, space.key(t.genome), ck_search.Status.OK, value=1 + t.genome[0])])
    picked = []

    class Preference(ck_search.BuildPreference):
        def choose(self, space, rng, genomes, scores, best):
            self.keys = {space.key(g) for g in genomes if space.key(g) != space.key(genomes[best])}
            result = super().choose(space, rng, genomes, scores, best)
            picked.append(result)
            return result

    pref = Preference(rank_fraction=1, explore_probability=0)
    assert ck_search.attach_build_preference(strategy, pref) == 1
    trials = strategy.ask(2)
    assert picked == [t.genome for t in trials] and pref.selections == 2
    assert len(strategy.pending) == 2 and len(strategy.history) == 2
    assert len({space.key(t.genome) for t in trials}) == 2
    assert not set(strategy.history) & {space.key(t.genome) for t in trials}


def test_coordinator_passes_planned_successful_not_failed_builds(tmp_path):
    path = tmp_path / "warm.json"
    path.write_text(json.dumps({p: ["A", "B"] for p in ("P1", "P2")}))
    captured = []

    def factory(name, space, seed, warm, prior):
        strategy = ck_search.make_strategy(name, space, seed, warm_records=warm,
                                            options={"n_startup": 2})
        ask = strategy.ask

        def observing(n):
            captured.append((space.name, set(strategy.build_preference.keys)))
            return ask(n)

        strategy.ask = observing
        return strategy

    ad = FakeAdapter({"P1": list("ABCDEFGH"), "P2": list("ABCDEFGH")}, fail_build={"A"})
    summary, _, co = run(tmp_path, ad, {}, factory=factory, strategy="tpe",
                        build_aware={}, pair_loader=json_pairs,
                        warm_start={"pairs_file": str(path), "top_k": 2})
    p1, p2 = co.problems
    key_a, key_b = (p2.space.key(p2.space.encode(rec(k))) for k in "AB")
    assert captured[0] == ("P1", set())
    assert captured[1] == ("P2", {key_a, key_b})
    assert all(key_a not in keys for _, keys in captured[2:])
    assert summary.counts["build_failed"] == 1 and summary.exit_code == 0
    assert not p1.strategy.pending and not p2.strategy.pending


def test_portfolio_members_and_build_context_reach_real_policies(tmp_path):
    co = AS.SearchCoordinator(
        FakeAdapter({"P1": list("ABCDEFGHIJKL")}),
        settings(strategy="portfolio", trials_per_problem=12,
                 portfolio_members=["hill", "gp", "de", "tpe"], build_aware={}),
        tmp_path / "out",
    )
    summary = co.run()
    members = co.problems[0].strategy.members
    assert [m.name for m in members] == ["hill", "gp", "de", "tpe"]
    assert members[1].build_preference is members[3].build_preference
    assert summary.exit_code == 0
    meta = strict(tmp_path / "out" / "summary.json")
    assert set(meta["problems"]["P1"]["portfolio_allocation"]) == {"hill", "gp", "de", "tpe"}
    assert set(meta["phase_s"]) == {"ask", "build_missing", "measure_pairs", "confirm"}


def history_file(path, results):
    """``results`` {problem: {kernel: ms}} as the result events of a trials.jsonl."""
    path.write_text("".join(
        json.dumps({"event": "result", "status": "ok", "problem": p, "kernel": k,
                    "latency_ms": v}) + "\n"
        for p, row in results.items() for k, v in row.items()))
    return str(path)


@pytest.fixture
def comparison(tmp_path):
    problems = {"128x128x128": list("ABCDEFGHIJKL"), "256x256x256": list("ABCDEFGHIJKL")}
    warm, diverse, ranked = (tmp_path / f for f in ("warm.json", "diverse.json", "ranked.csv"))
    warm.write_text(json.dumps({p: ["A", "B"] for p in problems}))
    diverse.write_text(json.dumps({p: ["A", "L"] for p in problems}))
    ranked.write_text("problem,rank,kernel,predicted_tflops\n" + "".join(
        f"{p},{i+1},{k},{12-i}\n" for p in problems for i, k in enumerate(problems[p])))
    baseline = settings(strategy="tpe", trials_per_problem=12,
                        warm_start={"pairs_file": str(warm), "top_k": 2})
    history = history_file(tmp_path / "history.jsonl",
                           {p: {"J": 3.0, "L": 1.0, "K": 2.0} for p in problems})
    manifest = compare.prepare(baseline.to_json(), ranked, diverse,
                               tmp_path / "comparison", [0], history)

    class Adapter(DeviceAdapter):
        def context(self):
            return {**super().context(),
                    "domain_sha256": hashlib.sha256(json.dumps(problems).encode()).hexdigest(),
                    "sources": {"ck_commit": "test-commit", "sha256": {"config": "test-hash"}},
                    "measurement": {"host_cache": None}}

    for case in json.loads(manifest.read_text())["runs"]:
        summary = AS.SearchCoordinator(
            Adapter(problems), case["config"], case["output_dir"],
            pair_loader=json_pairs, prior_loader=read_ranked_csv,
        ).run()
        assert summary.exit_code == 0, summary.error
    return manifest


def test_comparison_runs_all_independent_and_combined_arms(comparison):
    cases = json.loads(comparison.read_text())["runs"]
    assert {c["arm"] for c in cases} == set(compare.ARMS)
    by_arm = {c["arm"]: c for c in cases}
    baseline = by_arm["baseline"]["settings"]
    assert set(baseline).isdisjoint({"build_aware", "portfolio_members"})
    assert "mode" not in baseline["confirm"]
    for arm, field in (("broad_prior", "warm_start"), ("diverse_warm", "warm_start"),
                       ("confirmation_control", "confirm"), ("race", "confirm"),
                       ("build_aware", "build_aware"), ("portfolio_control", "strategy"),
                       ("listed_tpe", "tpe_candidate_pool"),
                       ("coupled_tpe", "strategy")):
        changed = {k for k in set(baseline) | set(by_arm[arm]["settings"])
                   if baseline.get(k) != by_arm[arm]["settings"].get(k)}
        assert changed == {field}
    listed = by_arm["listed_tpe"]["settings"]
    small = {"tpe_n_startup": 8, "tpe_gamma_schedule": "sqrt"}
    history = {"history_file": str(comparison.parent.parent / "history.jsonl"),
               "history_top_k": 5}
    for arm, control, tpe, warm in (
            ("listed_tpe_small_budget", "listed_tpe", small, {}),
            ("transfer_listed", "listed_tpe", {}, history),
            ("transfer_listed_small_budget", "transfer_listed", small, history)):
        assert compare.ARMS[arm][0] == control
        assert by_arm[arm]["settings"] == {
            **listed, **tpe, "warm_start": {**listed["warm_start"], **warm}}
        meta = strict(Path(by_arm[arm]["output_dir"]) / "run.json")
        assert (history["history_file"] in meta["warm_start_sha256"]) == bool(warm)
        # The other problem's fastest kernels first, then the warm pairs.
        assert all(p["history_start"] == (["L", "K", "J"] if warm else [])
                   and p["warm_start"] == ["A", "B"] for p in meta["problems"].values())
    output = io.StringIO()
    assert compare.summarize(comparison, output) == 0
    rows = list(csv.DictReader(io.StringIO(output.getvalue())))
    assert len(rows) == len(compare.ARMS)
    assert all(r["status"] == "complete" and r["paired_winners"] == "2" for r in rows)
    assert {r["stop_reason"] for r in rows} == {"searched"}
    assert all(float(r["control_relative_quality"]) == 1 for r in rows)
    assert all(r["control_arm"] == compare.ARMS[r["arm"]][0] for r in rows)
    assert all(r["history_problems"] == ("2" if r["arm"].startswith("transfer_") else "0")
               for r in rows)
    assert strict(comparison)["left_out"] == {}
    assert next(r for r in rows if r["arm"] == "race")["control_arm"] == "confirmation_control"
    assert next(r for r in rows if r["arm"] == "portfolio_tpe")["control_arm"] == "portfolio_control"
    plain = compare.prepare(
        baseline, by_arm["broad_prior"]["settings"]["warm_start"]["ranked_csv"],
        by_arm["diverse_warm"]["settings"]["warm_start"]["pairs_file"],
        comparison.parent.parent / "plain", [0])
    assert {c["arm"] for c in strict(plain)["runs"]} == {
        a for a in compare.ARMS if not a.startswith("transfer_")}
    assert strict(plain)["left_out"] == dict.fromkeys(
        ("transfer_listed", "transfer_listed_small_budget"), "no --history")
    combined = strict(Path(by_arm["combined"]["output_dir"]) / "run.json")
    assert all(p["prior_entries"] == 12 and p["warm_start"] == ["A", "L"]
               for p in combined["problems"].values())
    assert set(combined["warm_start_sha256"]) == {
        by_arm["combined"]["settings"]["warm_start"]["pairs_file"],
        by_arm["combined"]["settings"]["warm_start"]["ranked_csv"],
    }


def test_listed_tpe_is_wired_through_coordinator_and_settings(tmp_path):
    config = settings(strategy="tpe", trials_per_problem=12, tpe_candidate_pool="listed")
    assert AS.SearchSettings.from_json(config.to_json()).to_json() == config.to_json()
    co = AS.SearchCoordinator(FakeAdapter({"P1": list("ABCDEFGHIJKL")}), config, tmp_path / "run")
    summary = co.run()
    assert summary.exit_code == 0
    assert co.problems[0].strategy.name == "tpe_listed"
    assert len(co.problems[0].strategy.history) == 12
    assert strict(tmp_path / "run" / "run.json")["settings"]["tpe_candidate_pool"] == "listed"


def test_listed_tpe_cannot_be_silently_ignored_by_custom_factory(tmp_path):
    with pytest.raises(AS.SettingsError, match="tpe_candidate_pool requires the default"):
        AS.SearchCoordinator(FakeAdapter({"P1": list("ABCDEFGHIJKL")}),
                             settings(strategy="tpe", tpe_candidate_pool="listed"),
                             tmp_path / "run", strategy_factory=lambda *args: None)


@pytest.mark.parametrize("history, eligible, k, chosen, expected", [
    ({}, "ABC", 5, (), []),
    ({"S1": {"X": 1.0}}, "ABC", 5, (), []),  # nothing eligible was measured
    # One problem: its kernels best first, never an unmeasured one (D).
    ({"S1": {"C": 3.0, "A": 1.0, "B": 2.0}}, "ABCD", 5, (), ["A", "B", "C"]),
    ({"S1": {"C": 3.0, "A": 1.0, "B": 2.0}}, "ABCD", 2, (), ["A", "B"]),
    # An ineligible kernel (X) is not picked.
    ({"S1": {"X": 0.1, "A": 1.0, "B": 2.0}}, "AB", 5, (), ["A", "B"]),
    # Only a finite positive number is a measurement.
    ({"S1": {"A": 0, "B": math.inf, "C": 2.0, "D": None, "E": True}}, "ABCDE", 5, (), ["C"]),
    # No credit where unmeasured: B (near-best on S1, best on S2) comes
    # before A (best on S1, not measured on S2).
    ({"S1": {"A": 1.0, "B": 1.05, "Z": 3.0}, "S2": {"B": 1.0, "Z": 3.0}}, "ABZ", 3, (),
     ["B", "A", "Z"]),
    ({"S1": {"B": 1.0, "A": 1.0, "C": 2.0}}, "ABC", 3, (), ["A", "B", "C"]),  # tie: by name
    # X covers both problems best. With S1 covered by the warm start P, Y
    # (best on S2) comes first instead; P itself is not returned.
    ({"S1": {"P": 1.0, "X": 1.1, "Y": 5.0}, "S2": {"Y": 1.0, "X": 1.2, "P": 4.0}}, "PXY", 5,
     (), ["X", "Y", "P"]),
    ({"S1": {"P": 1.0, "X": 1.1, "Y": 5.0}, "S2": {"Y": 1.0, "X": 1.2, "P": 4.0}}, "PXY", 5,
     ("P",), ["Y", "X"]),
    # X and Y gain the same on S2: the lower mean ratio (Y) decides, not the name.
    ({"S1": {"P": 1.0, "Y": 1.5, "X": 3.0}, "S2": {"X": 1.0, "Y": 1.0, "P": 4.0}}, "PXY", 5,
     ("P",), ["Y", "X"]),
    ({"S1": {"A": 1.0, "B": 2.0, "C": 3.0}}, "ABC", 5, ("A",), ["B", "C"]),  # runner-ups
])
def test_history_start_points_are_a_measured_only_greedy_portfolio(
        history, eligible, k, chosen, expected):
    assert AS.history_start_points(history, eligible, k, chosen) == expected


def test_read_history_keeps_the_lowest_verified_discovery_latency(tmp_path):
    result = {"event": "result", "status": "ok", "problem": "P1", "kernel": "A"}
    lines = [
        {**result, "latency_ms": 2.0}, {**result, "latency_ms": 1.5},
        {**result, "latency_ms": 3.0},
        {**result, "kernel": "B", "status": "run_error", "latency_ms": 1.0},
        {**result, "kernel": "C", "latency_ms": 0},
        {**result, "kernel": "D", "event": "confirm", "latency_ms": 1.0},
        {**result, "problem": "P2", "kernel": "B", "latency_ms": 4},
        {**result, "problem": None, "latency_ms": 1.0}, {**result, "kernel": 7, "latency_ms": 1.0},
        ["not", "an", "event"],
    ]
    path = tmp_path / "history.jsonl"
    text = "\ufeff" + "\n\n".join(json.dumps(line) for line in lines) + "\n"
    path.write_text(text, encoding="utf-8")
    assert AS.read_history(path) == {"P1": {"A": 1.5}, "P2": {"B": 4}}
    # An interrupted writer's last line, or a number no float holds.
    for bad, message in [(json.dumps(lines[0])[:30], "line 20: Expecting value"),
                         (json.dumps(lines[0])[:-4] + "1" + "0" * 400 + "}", "line 20: int too")]:
        path.write_text(text + bad, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            AS.read_history(path)


def test_history_and_startup_settings_rules(tmp_path):
    picks = tmp_path / "picks.json"
    picks.write_text("{}")
    pairs, tpe = {"pairs_file": str(picks)}, {"strategy": "tpe"}
    hist = {"history_file": history_file(tmp_path / "history.jsonl", {"P1": {"A": 1.0}})}
    for extra, message in [
        ({**tpe, "tpe_n_startup": 5, "warm_start": pairs}, "tpe_n_startup=5: expected > 5 "),
        ({**tpe, "tpe_n_startup": 7, "trials_per_problem": 16,
          "warm_start": {**pairs, **hist, "top_k": 2}}, "tpe_n_startup=7: expected > 7 "),
        ({**tpe, "tpe_n_startup": 5, "trials_per_problem": 16, "warm_start": hist},
         "tpe_n_startup=5: expected > 5 "),
        ({"warm_start": hist}, "history_file: strategy 'random' ignores it"),
        # The warm starts must leave trials to the strategy.
        ({**tpe, "trials_per_problem": 5, "warm_start": hist},
         r"5 warm starts .*expected < trials_per_problem \(5\)"),
        ({**tpe, "trials_per_problem": 7, "warm_start": {**pairs, **hist, "top_k": 2}},
         r"7 warm starts .*expected < trials_per_problem \(7\)"),
        ({**tpe, "warm_start": {**pairs, "history_top_k": 3}}, "requires history_file"),
        ({**tpe, "warm_start": {**hist, "history_top_k": 0}}, ">= 1"),
        ({**tpe, "warm_start": {"history_file": "absent.jsonl"}}, "no such file"),
    ]:
        with pytest.raises(AS.SettingsError, match=message):
            settings(**extra)
    # The startup must exceed the warm pairs and the history start points.
    new = settings(**tpe, tpe_candidate_pool="listed", tpe_n_startup=8, trials_per_problem=16,
                   tpe_gamma_schedule="sqrt", warm_start={**pairs, **hist, "top_k": 2})
    assert new.warm_start.history_top_k == 5
    assert AS.SearchSettings.from_json(new.to_json()) == new
    assert settings(**tpe, tpe_n_startup=6, trials_per_problem=16,
                    warm_start=hist).tpe_n_startup == 6
    assert settings(**tpe, tpe_n_startup=3,
                    warm_start={**hist, "history_top_k": 2}).tpe_n_startup == 3
    assert "history_top_k" not in settings(**tpe, warm_start=pairs).to_json()["warm_start"]
    adapter = FakeAdapter({"P1": ABCD})
    with pytest.raises(AS.SettingsError, match="tpe_n_startup requires the default"):
        AS.SearchCoordinator(adapter, settings(**tpe, tpe_n_startup=8), tmp_path / "run",
                             strategy_factory=lambda *args: None)
    for text, message in [("{", "warm_start.history_file: "),
                          ('{"event": "trial"}\n', "no verified result event")]:
        Path(hist["history_file"]).write_text(text)
        with pytest.raises(AS.SettingsError, match=message):
            AS.SearchCoordinator(adapter, settings(**tpe, trials_per_problem=8, warm_start=hist),
                                 tmp_path / "run")


def test_history_start_points_run_first_and_are_recorded(tmp_path):
    kernels = list("ABCDEFGHIJKL")
    # An earlier run on P1 is the history: K, C and F are its fastest kernels.
    lat = {("P1", k): 10.0 + i for i, k in enumerate(kernels)}
    lat.update({("P1", "K"): 1.0, ("P1", "C"): 2.0, ("P1", "F"): 3.0})
    earlier = AS.SearchCoordinator(
        FakeAdapter({"P1": kernels}, lat=lat),
        settings(strategy="exhaustive", trials_per_problem=12), tmp_path / "earlier")
    assert earlier.run().exit_code == 0
    history, picks = tmp_path / "earlier" / "trials.jsonl", tmp_path / "picks.json"
    picks.write_text(json.dumps({p: ["A", "B"] for p in ("P1", "P2")}))
    warm = {"pairs_file": str(picks), "top_k": 2, "history_file": str(history),
            "history_top_k": 2}
    # K is not eligible for P2; P1 finds only itself in the history.
    problems = {"P2": [k for k in kernels if k != "K"], "P1": kernels}
    calls = []
    run(tmp_path, FakeAdapter(problems), {}, calls=calls, pair_loader=json_pairs,
        strategy="hill", trials_per_problem=5, warm_start=warm)
    assert [c["warm"] for c in calls] == [
        [rec("C"), rec("F"), rec("A"), rec("B")], [rec("A"), rec("B")]]
    meta = strict(tmp_path / "out" / "run.json")
    assert [meta["problems"][p]["history_start"] for p in problems] == [["C", "F"], []]
    assert [meta["problems"][p]["warm_start"] for p in problems] == [["A", "B"]] * 2
    assert meta["warm_start_sha256"][str(history)] == hashlib.sha256(
        history.read_bytes()).hexdigest()
    # The real small-budget listed TPE measures them first, as trials.
    adapter, lines = FakeAdapter(problems), []
    co = AS.SearchCoordinator(
        adapter, settings(strategy="tpe", tpe_candidate_pool="listed", tpe_n_startup=8,
                          tpe_gamma_schedule="sqrt", trials_per_problem=10,
                          batch_per_problem=4, warm_start=warm),
        tmp_path / "real", pair_loader=json_pairs, log=lines.append)
    assert co.run().exit_code == 0
    assert "  [search] history: 1 of 2 problems got start points (1 history problems)" in lines
    assert [r.kernel_name for r in adapter.measured if r.problem_key == "P2"][:4] == [
        "C", "F", "A", "B"]
    assert co.ledger.trials == {"P2": 10, "P1": 10}
    tpe = co.problems[0].strategy
    assert (tpe.name, tpe.n_startup, tpe.gamma_schedule) == ("tpe_listed", 8, "sqrt")
    assert len(tpe.history) == 10


def test_history_start_points_count_against_the_cover_trials(tmp_path):
    # Two cover picks and two history start points would fill all four
    # trials, and the strategy would never run.
    kernels = list("ABCDEFGHIJKL")
    earlier = AS.SearchCoordinator(
        FakeAdapter({"P1": kernels}), settings(strategy="exhaustive", trials_per_problem=12),
        tmp_path / "earlier")
    assert earlier.run().exit_code == 0
    adapter = FakeAdapter({"P2": kernels})
    summary, _, _ = run(tmp_path, adapter, {}, strategy="tpe", warm_start={
        "history_file": str(tmp_path / "earlier" / "trials.jsonl"), "history_top_k": 2,
        "cover": "tile_n"})
    assert summary.exit_code == 1 and not adapter.measured
    assert "P2 has 4 warm picks (2 from cover 'tile_n', 2 from history_file)" in summary.error


@pytest.mark.parametrize("unused, message", [
    (False, "warm/prior inputs changed"),
    (True, "the history gave no problem a start point"),
])
def test_comparison_rejects_a_changed_or_unused_history(comparison, unused, message):
    case = next(c for c in strict(comparison)["runs"]
                if c["arm"] == "transfer_listed_small_budget")
    path = Path(case["output_dir"]) / "run.json"
    meta = strict(path)
    if unused:  # as when the history holds only the compared problems themselves
        for problem in meta["problems"].values():
            problem["history_start"] = []
    else:
        meta["warm_start_sha256"][case["settings"]["warm_start"]["history_file"]] = "another"
    path.write_text(json.dumps(meta))
    output = io.StringIO()
    assert compare.summarize(comparison, output) == AS.EXIT_FAIL
    row = next(r for r in csv.DictReader(io.StringIO(output.getvalue()))
               if r["arm"] == "transfer_listed_small_budget")
    assert row["status"] == "invalid" and message in row["error"]


def test_comparison_reports_missing_and_failed_runs_without_quality_bias(comparison):
    cases = json.loads(comparison.read_text())["runs"]
    missing, failed = (next(c for c in cases if c["arm"] == a)
                       for a in ("broad_prior", "diverse_warm"))
    (Path(missing["output_dir"]) / "summary.json").unlink()
    path = Path(failed["output_dir"]) / "summary.json"
    data = strict(path)
    data.update(status="partial", exit_code=1)
    data["winners"].pop("128x128x128")
    path.write_text(json.dumps(data))
    output = io.StringIO()
    assert compare.summarize(comparison, output) == 1
    rows = {r["arm"]: r for r in csv.DictReader(io.StringIO(output.getvalue()))}
    assert rows["broad_prior"]["status"] == "missing"
    assert rows["diverse_warm"]["paired_winners"] == "1"
    assert rows["diverse_warm"]["control_relative_quality"] == ""


@pytest.mark.parametrize("change", [
    "settings", "domain", "prior", "input", "source", "source_commit", "source_hash",
    "unknown_commit", "host_cache", "warm_count", "timing_environment", "devices", "build",
    "verify_tol",
])
def test_comparison_marks_mismatched_experiments_invalid(comparison, change):
    case = next(c for c in json.loads(comparison.read_text())["runs"] if c["arm"] == "broad_prior")
    path = Path(case["output_dir"]) / "run.json"
    meta = strict(path)
    if change == "settings":
        meta["settings"]["seed"] += 1
    elif change == "domain":
        meta["context"]["domain_sha256"] = "different"
    elif change == "input":
        meta["warm_start_sha256"][next(iter(meta["warm_start_sha256"]))] = "changed"
    elif change == "source":
        meta["context"]["sources"] = {"ck_commit": "different"}
    elif change in ("source_commit", "source_hash"):
        sources = meta["context"]["sources"]
        if change == "source_commit":
            sources["ck_commit"] = "changed"
        else:
            sources["sha256"]["config"] = "changed"
    elif change == "unknown_commit":
        meta["context"]["sources"]["ck_commit"] = None
    elif change in ("timing_environment", "devices", "build"):
        meta["context"][change] = {"changed": True}
    elif change == "verify_tol":
        meta["context"]["measurement"]["verify_tol"] = 0.5
    elif change == "host_cache":
        meta["context"]["measurement"]["host_cache"] = {"dir": "cache"}
    elif change == "warm_count":
        meta["problems"]["128x128x128"]["warm_start"].pop()
    else:
        meta["problems"]["128x128x128"]["prior_entries"] -= 1
    path.write_text(json.dumps(meta))
    output = io.StringIO()
    assert compare.summarize(comparison, output) == AS.EXIT_FAIL
    rows = {r["arm"]: r for r in csv.DictReader(io.StringIO(output.getvalue()))}
    assert rows["broad_prior"]["status"] == "invalid"
    assert rows["broad_prior"]["error"].startswith("ValueError: ")
    assert rows["broad_prior"]["control_relative_quality"] == ""
    assert all(r["status"] == "complete" for a, r in rows.items() if a != "broad_prior")


@pytest.mark.parametrize("arm, interrupted", [
    ("broad_prior", False), ("baseline", False), ("confirmation_control", False),
    ("portfolio_control", True),
])
def test_comparison_retains_real_setup_failed_arms_and_controls(comparison, arm, interrupted):
    manifest = strict(comparison)
    case = next(c for c in manifest["runs"] if c["arm"] == arm)
    case["output_dir"] += "-failed"

    class SetupFailure(DeviceAdapter):
        def context(self):
            if interrupted:
                raise KeyboardInterrupt
            raise RuntimeError("device unavailable during setup")

    result = AS.SearchCoordinator(
        SetupFailure({"P1": ABCD}), case["config"], case["output_dir"],
        pair_loader=json_pairs, prior_loader=read_ranked_csv,
    ).run()
    expected_exit = 130 if interrupted else 1
    expected_error = "interrupted" if interrupted else "device unavailable"
    assert result.exit_code == expected_exit and expected_error in result.error
    meta = strict(Path(case["output_dir"]) / "run.json")
    assert not {"context", "problems", "warm_start_sha256"} & set(meta)
    comparison.write_text(json.dumps(manifest))
    output = io.StringIO()
    assert compare.summarize(comparison, output) == 1
    rows = {r["arm"]: r for r in csv.DictReader(io.StringIO(output.getvalue()))}
    assert len(rows) == len(compare.ARMS)
    assert rows[arm]["status"] == "setup_failed"
    assert rows[arm]["exit_code"] == str(expected_exit)
    assert expected_error in rows[arm]["error"]
    assert rows[arm]["problems"] == rows[arm]["control_relative_quality"] == ""
    for row in rows.values():
        if row["control_arm"] == arm:
            assert row["paired_winners"] == row["control_relative_quality"] == ""
    assert any(r["status"] == "complete" for r in rows.values())


def test_comparison_failed_search_still_validates_successful_setup(comparison):
    case = next(c for c in strict(comparison)["runs"] if c["arm"] == "broad_prior")
    directory = Path(case["output_dir"])
    meta = strict(directory / "run.json")
    meta["error"] = "a later search error does not excuse changed inputs"
    meta["warm_start_sha256"] = {}
    (directory / "run.json").write_text(json.dumps(meta))
    summary = strict(directory / "summary.json")
    summary.update(status="no_winner", exit_code=1, winners={}, error=meta["error"])
    (directory / "summary.json").write_text(json.dumps(summary))
    output = io.StringIO()
    assert compare.summarize(comparison, output) == AS.EXIT_FAIL
    row = next(r for r in csv.DictReader(io.StringIO(output.getvalue()))
               if r["arm"] == "broad_prior")
    assert row["status"] == "invalid" and "warm/prior inputs changed" in row["error"]


def test_comparison_invalid_runs_do_not_stop_the_summary(comparison):
    cases = {c["arm"]: c for c in strict(comparison)["runs"]}
    path = Path(cases["baseline"]["output_dir"]) / "summary.json"
    summary = strict(path)
    next(iter(summary["winners"].values()))["median_ms"] = -1.0
    path.write_text(json.dumps(summary))
    path = Path(cases["diverse_warm"]["output_dir"]) / "summary.json"
    summary = strict(path)
    del summary["budget"]
    path.write_text(json.dumps(summary))
    output = io.StringIO()
    assert compare.summarize(comparison, output) == AS.EXIT_FAIL
    rows = {r["arm"]: r for r in csv.DictReader(io.StringIO(output.getvalue()))}
    assert rows["baseline"]["status"] == "invalid"
    assert "invalid confirmed latency" in rows["baseline"]["error"]
    assert rows["diverse_warm"]["status"] == "invalid"
    assert rows["diverse_warm"]["error"] == "KeyError: 'budget'"
    for arm, (control, _) in compare.ARMS.items():
        if arm not in ("baseline", "diverse_warm"):
            assert rows[arm]["status"] == "complete"
            # An invalid control leaves its arms' paired metrics empty.
            assert (rows[arm]["paired_winners"] == "") == (control == "baseline")


def test_comparison_cli_reports_data_errors_without_usage_exit(comparison, tmp_path, capsys):
    assert compare.main(["summarize", str(comparison)]) == 0
    case = next(c for c in strict(comparison)["runs"] if c["arm"] == "broad_prior")
    (Path(case["output_dir"]) / "run.json").write_text("{")
    assert compare.main(["summarize", str(comparison)]) == AS.EXIT_FAIL
    assert ",invalid," in capsys.readouterr().out
    assert compare.main(["summarize", str(tmp_path / "absent.json")]) == AS.EXIT_FAIL
    assert "compare_search: FileNotFoundError" in capsys.readouterr().err
    with pytest.raises(SystemExit) as usage:
        compare.main(["summarize"])
    assert usage.value.code == AS.EXIT_USAGE


def test_comparison_allows_per_run_cache_directories(comparison):
    for case in strict(comparison)["runs"]:
        path = Path(case["output_dir"]) / "run.json"
        meta = strict(path)
        meta["context"]["measurement"]["host_cache"] = {
            "dir": str(path.parent / "host-cache"), "max_entry_bytes": 100,
            "max_total_bytes": 1000,
        }
        path.write_text(json.dumps(meta))
    assert compare.summarize(comparison, io.StringIO()) == 0


def test_comparison_same_winner_does_not_hide_timing_drift(comparison):
    case = next(c for c in strict(comparison)["runs"] if c["arm"] == "broad_prior")
    path = Path(case["output_dir"]) / "summary.json"
    summary = strict(path)
    for winner in summary["winners"].values():
        winner["median_ms"] *= 2
        winner["calls_ms"] = [v * 2 for v in winner["calls_ms"]]
    path.write_text(json.dumps(summary))
    output = io.StringIO()
    assert compare.summarize(comparison, output) == 0
    row = next(r for r in csv.DictReader(io.StringIO(output.getvalue()))
               if r["arm"] == "broad_prior")
    assert row["same_winners"] == row["paired_winners"] == "2"
    assert float(row["control_relative_quality"]) == pytest.approx(0.5)



def test_comparison_refuses_invalid_baseline_and_existing_output(tmp_path):
    with pytest.raises(AS.SettingsError, match="baseline must"):
        compare.prepare(settings().to_json(), "absent", "absent", tmp_path, [0])
    warm = tmp_path / "warm.json"
    warm.write_text('{"P1": ["A"]}')
    ranked = tmp_path / "ranked.csv"
    ranked.write_text("problem,rank,kernel,predicted_tflops\n1x1x1,1,A,1.5\n")
    base = settings(strategy="tpe", warm_start={"pairs_file": str(warm)}).to_json()
    with pytest.raises(AS.SettingsError, match="deadline_s"):
        compare.prepare({**base, "deadline_s": 60}, ranked, warm, tmp_path / "new", [0])
    with pytest.raises(AS.SettingsError, match="distinct"):
        compare.prepare(base, ranked, warm, tmp_path / "new", [0, 0])
    with pytest.raises(FileExistsError):
        compare.prepare(base, ranked, warm, tmp_path, [0])
    assert not (tmp_path / "configs").exists()
    history = history_file(tmp_path / "history.jsonl", {"P2": {"A": 1.0}})
    for extra in ({"tpe_n_startup": 8},
                  {"warm_start": {"pairs_file": str(warm), "history_file": history}}):
        tuned = settings(**{"strategy": "tpe", "trials_per_problem": 16,
                            "warm_start": {"pairs_file": str(warm)}, **extra})
        with pytest.raises(AS.SettingsError, match="baseline must"):
            compare.prepare(tuned.to_json(), warm, warm, tmp_path / "new", [0])
    Path(history).write_text('{"event": "trial"}\n')
    with pytest.raises(ValueError, match="no verified result event"):
        compare.prepare(base, ranked, warm, tmp_path / "new", [0], history)
    assert not (tmp_path / "new").exists()


SMALL = "its tpe_n_startup (8) must exceed its {} warm starts"


@pytest.mark.parametrize("top_k, with_history, left_out", [
    (2, True, {}),
    # The history arm adds the default history_top_k (5) to the warm pairs.
    (3, True, {"transfer_listed_small_budget": SMALL.format(8)}),
    (8, True, {"listed_tpe_small_budget": SMALL.format(8),
               "transfer_listed_small_budget": SMALL.format(13)}),
    (3, False, {"transfer_listed": "no --history",
                "transfer_listed_small_budget": "no --history; " + SMALL.format(8)}),
])
def test_comparison_leaves_out_the_arms_a_baseline_cannot_take(
        tmp_path, top_k, with_history, left_out):
    warm = tmp_path / "warm.json"
    warm.write_text("{}")
    ranked = tmp_path / "ranked.csv"
    ranked.write_text("problem,rank,kernel,predicted_tflops\n1x1x1,1,A,1.5\n")
    base = settings(strategy="tpe", trials_per_problem=16,
                    warm_start={"pairs_file": str(warm), "top_k": top_k})
    history = (history_file(tmp_path / "history.jsonl", {"P2": {"A": 1.0}})
               if with_history else None)
    manifest = strict(compare.prepare(base.to_json(), ranked, warm, tmp_path / "new", [0], history))
    assert manifest["left_out"] == left_out
    assert {c["arm"] for c in manifest["runs"]} == set(compare.ARMS) - set(left_out)


@pytest.mark.parametrize("value", ["0", "-1.5", "nan", "inf"])
def test_comparison_refuses_ranked_rows_the_prior_would_skip(tmp_path, value):
    warm, ranked = tmp_path / "warm.json", tmp_path / "ranked.csv"
    warm.write_text('{"1x1x1": ["A"]}')
    ranked.write_text("problem,rank,kernel,predicted_tflops\n"
                      f"1x1x1,1,A,2.0\n1x1x1,2,B,{value}\n")
    base = settings(strategy="tpe", warm_start={"pairs_file": str(warm)}).to_json()
    with pytest.raises(AS.SettingsError, match=r"finite positive.*'1x1x1': 1"):
        compare.prepare(base, ranked, warm, tmp_path / "new", [0])
    assert not (tmp_path / "new").exists()


def test_comparison_pairs_each_arm_with_a_same_seed_control(tmp_path):
    warm, ranked = tmp_path / "warm.json", tmp_path / "ranked.csv"
    warm.write_text('{"1x1x1": ["A"]}')
    ranked.write_text("problem,rank,kernel,predicted_tflops\n1x1x1,1,A,2.0\n")
    base = settings(strategy="tpe", warm_start={"pairs_file": str(warm)}).to_json()
    orders = []
    for name in ("one", "two"):
        runs = strict(compare.prepare(base, ranked, warm, tmp_path / name, [0, 1]))["runs"]
        assert {(c["arm"], c["seed"]) for c in runs} == {
            (a, s) for a in compare.ARMS if not a.startswith("transfer_") for s in (0, 1)}
        assert all(c["settings"]["seed"] == c["seed"] for c in runs)
        orders.append([(c["arm"], c["seed"]) for c in runs])
    assert orders[0] == orders[1]
    by_seed = [[a for a, s in orders[0] if s == seed] for seed in (0, 1)]
    assert by_seed[0] != by_seed[1]
