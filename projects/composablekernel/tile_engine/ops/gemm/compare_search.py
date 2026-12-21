#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Prepare paired-seed search ablations and summarize completed driver runs.

This tool never launches GPU jobs. Run each manifest entry with the same driver
arguments, hardware/partition, timing environment and cache policy.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from adaptive_search import (  # noqa: E402
    EXIT_FAIL, SearchSettings, SettingsError, WarmStartSettings, read_history, sha256_file,
    valid_latency,
)
from gemm_search import read_ranked_csv  # noqa: E402

# Each arm names its control and the settings patches it applies, in order.
ARMS = {
    "baseline": ("baseline", ()),
    "listed_tpe": ("baseline", ("listed_tpe",)),
    "listed_tpe_small_budget": ("listed_tpe", ("listed_tpe", "small_budget")),
    "transfer_listed": ("listed_tpe", ("listed_tpe", "history")),
    "transfer_listed_small_budget": (
        "transfer_listed", ("listed_tpe", "history", "small_budget")),
    "coupled_tpe": ("baseline", ("coupled_tpe",)),
    "broad_prior": ("baseline", ("prior",)),
    "diverse_warm": ("baseline", ("warm",)),
    "confirmation_control": ("baseline", ("long_confirm",)),
    "race": ("confirmation_control", ("long_confirm", "race")),
    "build_aware": ("baseline", ("build",)),
    "portfolio_control": ("baseline", ("portfolio",)),
    "portfolio_tpe": ("portfolio_control", ("portfolio", "tpe_member")),
    "combined": ("baseline", (
        "prior", "warm", "long_confirm", "race", "build", "portfolio", "tpe_member")),
}
# Unusable input files or run records (not invocation errors: those exit 2).
DATA_ERRORS = (OSError, ValueError, KeyError, TypeError)


def prepare(baseline, ranked_csv, diverse_pairs, output, seeds, history=None):
    """``history`` (a ``warm_start.history_file``) adds the ``transfer_*`` arms.
    The manifest's ``left_out`` names the arms this baseline cannot take."""
    baseline = SearchSettings.from_json(baseline)
    if (baseline.strategy != "tpe" or baseline.build_aware is not None
            or baseline.portfolio_members is not None or baseline.confirm.mode != "fixed"
            or baseline.warm_start is None or baseline.warm_start.pairs_file is None
            or baseline.warm_start.use_prior or baseline.tpe_candidate_pool != "sampled"
            or baseline.tpe_n_startup is not None
            or baseline.warm_start.history_file is not None):
        raise SettingsError("baseline must be fixed-confirmation TPE with warm pairs, "
                            "no prior, and no experimental controls")
    if baseline.deadline_s is not None:
        raise SettingsError("baseline must not set deadline_s: it makes the arms' "
                            "trial budgets depend on wall-clock time")
    if not seeds or len(set(seeds)) != len(seeds):
        raise SettingsError("seeds must be a nonempty distinct list")
    ranked_csv, diverse_pairs = Path(ranked_csv).resolve(), Path(diverse_pairs).resolve()
    if not ranked_csv.is_file() or not diverse_pairs.is_file():
        raise SettingsError("ranked CSV and diverse pairs must be existing files")
    # read_ranked_csv rejects a malformed file but skips rows without a finite
    # positive prediction, which would leave those kernels out of the prior.
    read_ranked_csv(ranked_csv)
    unusable = {}
    with open(ranked_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tflops = float(row["predicted_tflops"])
            if not (math.isfinite(tflops) and tflops > 0):
                unusable[row["problem"]] = unusable.get(row["problem"], 0) + 1
    if unusable:
        raise SettingsError(f"{ranked_csv}: rows without a finite positive "
                            f"predicted_tflops, per problem: {unusable}")
    history = history and Path(history).resolve()
    if history:
        read_history(history)  # an unusable history fails here, not in its arms
    patches = {
        "listed_tpe": {"tpe_candidate_pool": "listed"},
        "small_budget": {"tpe_n_startup": 8, "tpe_gamma_schedule": "sqrt"},
        "history": {"warm_start": {"history_file": str(history)}},
        "coupled_tpe": {"strategy": "coupled_tpe"},
        "prior": {"warm_start": {"ranked_csv": str(ranked_csv), "use_prior": True}},
        "warm": {"warm_start": {"pairs_file": str(diverse_pairs)}},
        "long_confirm": {"confirm": {"fresh_calls": max(9, baseline.confirm.fresh_calls)}},
        "race": {"confirm": {"mode": "race", "min_calls": 3}},
        "build": {"build_aware": {"rank_fraction": 0.1, "explore_probability": 0.2}},
        "portfolio": {"strategy": "portfolio"},
        "tpe_member": {"portfolio_members": ["hill", "gp", "de", "tpe"]},
    }
    startup = patches["small_budget"]["tpe_n_startup"]
    left_out = {}  # arm: why this baseline cannot take it
    for arm, (_, names) in ARMS.items():
        why = ["no --history"] if history is None and "history" in names else []
        # The arm's warm starts as from_json counts them; the history patch
        # keeps the default history_top_k.
        starts = baseline.warm_start.top_k + (
            WarmStartSettings.history_top_k if "history" in names else 0)
        if "small_budget" in names and startup <= starts:
            why.append(f"its tpe_n_startup ({startup}) must exceed its {starts} warm starts")
        if why:
            left_out[arm] = "; ".join(why)
    output = Path(output).resolve()
    planned = []
    for seed in seeds:
        cases = []
        for arm in ARMS:
            if arm in left_out:
                continue
            data = copy.deepcopy(baseline.to_json())
            data["seed"] = seed
            for patch in ARMS[arm][1]:
                for key, value in patches[patch].items():
                    if isinstance(value, dict):
                        data.setdefault(key, {}).update(value)
                    else:
                        data[key] = value
            validated = SearchSettings.from_json(data).to_json()
            name = f"{arm}-seed-{seed}"
            cases.append({
                "arm": arm, "seed": seed,
                "config": str(output / "configs" / f"{name}.json"),
                "output_dir": str(output / "runs" / name),
                "settings": validated,
                "warm_start_sha256": {
                    validated["warm_start"][key]: sha256_file(validated["warm_start"][key])
                    for key in ("pairs_file", "ranked_csv", "history_file")
                    if key in validated["warm_start"]
                },
            })
        random.Random(seed).shuffle(cases)
        planned.extend(cases)
    output.mkdir(parents=True, exist_ok=False)
    (output / "configs").mkdir()
    (output / "runs").mkdir()
    for case in planned:
        Path(case["config"]).write_text(json.dumps(case["settings"], indent=2) + "\n")
    manifest = output / "manifest.json"
    manifest.write_text(json.dumps(
        {"schema_version": 1, "left_out": left_out, "runs": planned}, indent=2) + "\n")
    return manifest


def _setup_failed(meta, summary):
    # Only the coordinator's explicit minimal failure record bypasses validation.
    # Incomplete/malformed successful-setup records must still fail loudly.
    return (bool(meta.get("error"))
            and not {"context", "problems", "warm_start_sha256"} & set(meta)
            and summary["status"] == "no_winner" and summary["exit_code"] != 0
            and not summary["winners"])


def _read_run(case):
    directory = Path(case["output_dir"])
    paths = [directory / name for name in ("run.json", "summary.json")]
    if not all(p.is_file() for p in paths):
        return None
    meta, summary = [json.loads(p.read_text()) for p in paths]
    if meta["settings"] != case["settings"]:
        raise ValueError(f"{directory}: settings differ from the prepared comparison")
    if _setup_failed(meta, summary):
        return meta, summary
    if meta.get("warm_start_sha256") != case["warm_start_sha256"]:
        raise ValueError(f"{directory}: warm/prior inputs changed after comparison preparation")
    if case["settings"]["warm_start"].get("use_prior") and any(
        p["strategy"] != "exhaustive" and p["prior_entries"] != p["eligible"]
        for p in meta["problems"].values()
    ):
        raise ValueError(f"{directory}: the prior does not cover every eligible candidate")
    if case["settings"]["warm_start"].get("history_file") and not any(
            p["history_start"] for p in meta["problems"].values()):
        raise ValueError(f"{directory}: the history gave no problem a start point")
    for winner in summary["winners"].values():
        if not valid_latency(winner["median_ms"]):
            raise ValueError(f"{directory}: invalid confirmed latency")
    return meta, summary


def _check_comparable(a, b, directory):
    ca, cb = a["context"], b["context"]
    fields = ("arch", "dtype", "layout", "variant", "domain_sha256", "devices",
              "timing_environment", "build", "sources")
    differences = [k for k in fields if ca.get(k) != cb.get(k)]
    if ca.get("domain_sha256") is None:
        differences.append("missing domain_sha256")
    if ca.get("sources", {}).get("ck_commit") is None:
        differences.append("unknown sources.ck_commit")
    differences.extend("measurement." + k
                       for k in ("verify", "verify_tol", "kernel_timeout", "batch_size")
                       if ca.get("measurement", {}).get(k) != cb.get("measurement", {}).get(k))
    # Enabled caches have a fresh per-run directory (and may have a free-space
    # derived byte cap). Compare the mode, not those runtime allocation details.
    if ((ca.get("measurement", {}).get("host_cache") is None)
            != (cb.get("measurement", {}).get("host_cache") is None)):
        differences.append("measurement.host_cache mode")
    if set(a["problems"]) != set(b["problems"]):
        differences.append("problems")
    else:
        differences.extend(f"warm_start count for {p}"
                           for p in a["problems"]
                           if len(a["problems"][p]["warm_start"])
                           != len(b["problems"][p]["warm_start"]))
    if differences:
        raise ValueError(f"{directory}: control differs in {', '.join(differences)}; "
                         "do not pool these runs")


def summarize(manifest, stream):
    """Write one CSV row per run; a run that fails a check is an ``invalid``
    row with the reason, and the others are still summarized. 0 when every
    run is complete and valid, else ``EXIT_FAIL``."""
    cases = json.loads(Path(manifest).read_text())["runs"]
    runs = {}  # (arm, seed) -> (meta, summary), None (missing) or the read error
    for c in cases:
        try:
            runs[(c["arm"], c["seed"])] = _read_run(c)
        except DATA_ERRORS as e:
            runs[(c["arm"], c["seed"])] = e
    fields = ("arm", "seed", "control_arm", "status", "exit_code", "error", "winners", "problems",
              "exhaustive_problems", "history_problems", "paired_winners", "same_winners",
              "control_relative_quality", "stop_reason", "builds", "measurements",
              "confirmation_calls", "wall_s", "ask_s", "build_s", "measure_s", "confirm_s",
              "ck_commit")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    complete = True
    for case in sorted(cases, key=lambda c: (c["seed"], list(ARMS).index(c["arm"]))):
        row = dict.fromkeys(fields, "")
        control = ARMS[case["arm"]][0]
        ids = {"arm": case["arm"], "seed": case["seed"], "control_arm": control}
        row.update(ids)
        current = runs[(case["arm"], case["seed"])]
        try:
            if isinstance(current, Exception):
                raise current
            if current is None:
                row["status"] = "missing"
                complete = False
                writer.writerow(row)
                continue
            meta, summary = current
            row.update(status=summary["status"], stop_reason=summary.get("stop_reason", ""),
                       exit_code=summary["exit_code"],
                       error=summary["error"], winners=len(summary["winners"]))
            if _setup_failed(meta, summary):
                row.update(status="setup_failed", error=summary["error"] or meta["error"])
                complete = False
                writer.writerow(row)
                continue
            baseline = runs.get((control, case["seed"]))
            n = len(meta["problems"])
            row.update(problems=n, builds=summary["budget"]["builds_charged"],
                       measurements=summary["counts"]["measured"],
                       confirmation_calls=summary["counts"]["confirm_calls"],
                       wall_s=summary["wall_s"],
                       exhaustive_problems=sum(p["strategy"] == "exhaustive"
                                               for p in meta["problems"].values()),
                       history_problems=sum(bool(p["history_start"])
                                            for p in meta["problems"].values()),
                       ck_commit=meta["context"].get("sources", {}).get("ck_commit", ""))
            for label, key in (("ask", "ask"), ("build", "build_missing"),
                               ("measure", "measure_pairs"), ("confirm", "confirm")):
                row[label + "_s"] = summary.get("phase_s", {}).get(key, "")
            complete &= summary["status"] == "complete" and summary["exit_code"] == 0
            # An invalid or setup-failed control leaves the paired metrics empty.
            if isinstance(baseline, tuple) and not _setup_failed(*baseline):
                base_meta, base_summary = baseline
                _check_comparable(meta, base_meta, case["output_dir"])
                paired = set(summary["winners"]) & set(base_summary["winners"])
                row["paired_winners"] = len(paired)
                row["same_winners"] = sum(summary["winners"][p]["kernel"]
                                          == base_summary["winners"][p]["kernel"]
                                          for p in paired)
                if n and len(paired) == n:
                    row["control_relative_quality"] = math.exp(sum(
                        math.log(base_summary["winners"][p]["median_ms"])
                        - math.log(summary["winners"][p]["median_ms"])
                        for p in sorted(paired)
                    ) / n)
        except DATA_ERRORS as e:
            row = {**dict.fromkeys(fields, ""), **ids, "status": "invalid",
                   "error": f"{type(e).__name__}: {e}"}
            complete = False
        writer.writerow(row)
    return 0 if complete else EXIT_FAIL


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Write the paired ablations of each seed")
    prep.add_argument("--baseline", required=True)
    prep.add_argument("--ranked-csv", required=True, help="Full eligible-domain predictor CSV")
    prep.add_argument("--diverse-pairs", required=True)
    prep.add_argument("--history", help="trials.jsonl of earlier runs on other problems "
                      "(concatenated); omitted: no transfer_* arms")
    prep.add_argument("--output", required=True, help="New comparison directory")
    prep.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    report = commands.add_parser("summarize", help="Write per-run CSV to stdout")
    report.add_argument("manifest")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            print(prepare(args.baseline, args.ranked_csv, args.diverse_pairs,
                          args.output, args.seeds, args.history))
            return 0
        return summarize(args.manifest, sys.stdout)
    except DATA_ERRORS as e:
        print(f"compare_search: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
