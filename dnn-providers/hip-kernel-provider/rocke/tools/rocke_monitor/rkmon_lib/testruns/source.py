# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Test runs as a test results source (rkmon_lib/test_results.py): each check of the newest run that tested a head
against a base ref, as outcome.outcome gives it.

- `head_of(run) -> str`: the commit a run tested: its head for review, else its base commit.
- `latest(store, head, base_ref) -> run | None`: the newest run in the index (runs.index) whose `head_of` is HEAD and
  whose base branch is BASE_REF, its record read whole; None when there is none.
- `counts(run, check) -> dict`: pass, fail, error, skip and ran summed over CHECK's counted jobs' verdicts
  (outcome.counted); {} when none has counts.
- `results(cfg, store, head, base_ref) -> {check: test_results.Result}`: each check of `latest`'s outcome: its gate,
  headline, `counts`, its failure stack (results.stack for the check) and no log links yet. With no run, the checks
  of outcome.outcome(None) (PENDING, NOT_RUN), with no counts, stack or links, so a gate never reads a missing run
  as passed. {} with the feature off (settings.enabled). The plug-in adds it as the source plugin.SOURCE_NAME.
"""

from __future__ import annotations

from .. import test_results
from . import outcome, results as results_mod, runs, settings

COUNTED = ("pass", "fail", "error", "skip", "ran")


def head_of(run: dict) -> str:
    """The commit a run tested."""
    shas = run.get("shas") or {}
    return str(shas.get("head") or shas.get("base") or "")


def latest(store, head: str, base_ref: str) -> dict | None:
    """The newest run that tested HEAD against BASE_REF."""
    for line in reversed(runs.index(store)):
        shas = line.get("shas") or {}
        if head_of(line) == head and shas.get("base_branch") == base_ref:
            return runs.load(store, line["id"])
    return None


def counts(run: dict, check: str) -> dict:
    """CHECK's counts summed over its counted jobs."""
    found = [
        (e.get("verdict") or {}).get("counts") or {}
        for e in outcome.counted(run, check)
    ]
    found = [c for c in found if c]
    if not found:
        return {}
    return {k: sum(int(c.get(k) or 0) for c in found) for k in COUNTED}


def results(cfg, store, head: str, base_ref: str) -> dict:
    """Each check of the newest run's outcome."""
    if not settings.enabled(cfg):
        return {}
    run = latest(store, head, base_ref)
    if run is None:
        return {
            check: test_results.Result(o["gate"], o["headline"], {}, [], [])
            for check, o in outcome.outcome(None)["checks"].items()
        }
    out = {}
    for check, o in outcome.outcome(run)["checks"].items():
        out[check] = test_results.Result(
            o["gate"],
            o["headline"],
            counts(run, check),
            results_mod.stack(run, check),
            [],
        )
    return out
