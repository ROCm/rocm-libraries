#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Decide what the gfx1250 hardware (HW) test job runs.

The gfx1250 HW job builds hipBLASLt and TensileLite and tests them on a real gfx1250 GPU
(gfx1250_hipblaslt_tensilelite_test.yml). This script is its gate. It writes three
outputs to GITHUB_OUTPUT, or prints them when run locally:

  run_hipblaslt    "true" to run the hipBLASLt gtest suite
  run_tensilelite  "true" to run the TensileLite tests
  run              "true" if either runs (the job is skipped otherwise)

For a pull request it reads the PR's changed files and applies the path rules in
.github/gfx1250-hw-ci-paths.toml. In CI the files come from the GitHub API (the gate job
checks out no PR code). Locally they come from git:

  python3 .github/scripts/configure_gfx1250_hw_ci.py                 # vs origin/develop
  python3 .github/scripts/configure_gfx1250_hw_ci.py --base my-base   # vs another ref

Environment (the workflow sets these from the event; all optional locally):
  EVENT            pull_request (default), schedule or workflow_dispatch
  ACTION           the pull_request action, e.g. labeled
  LABEL            the label that triggered a labeled event
  DRAFT            "true" for a draft PR
  LABELS           the PR's labels as a JSON list; unset skips the org-label check
  REPO, PR         the repository and PR number; with both set, files come from the API
  HEAD_SHA         the PR's head commit; on ready_for_review, the gate asks the GitHub API
                   whether the hardware job already passed on it
  CHANGED_FILES    the PR's changed_files count; if the API lists fewer (it stops at
                   3000 files), both suites run
  RUN_HIPBLASLT, RUN_TENSILELITE
                   workflow_dispatch inputs ("true"/"false"); ignored for other events
"""

import argparse
import fnmatch
import json
import logging
import os
import subprocess
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ci_utils import set_github_output  # noqa: E402

PATHS = Path(__file__).resolve().parents[1] / "gfx1250-hw-ci-paths.toml"
# pr-org-label.yml labels a ROCm org member's PR "organization: ROCm". Outside
# contributors don't get it, so their PR code never reaches the self-hosted runner.
# "organization: streamhpc" (the streamhpc team's label) is left out: that team doesn't
# work on hipBLASLt or TensileLite, and a manual dispatch still covers a one-off PR.
ORG_LABELS = {"organization: ROCm"}
# A draft PR is skipped unless it carries this label, so an author can get hardware
# results before marking the PR ready (and before code owners are requested). Same label
# and meaning as TheRock's multi-arch CI (configure_multi_arch_ci.py RUN_ON_DRAFT_LABEL).
DRAFT_RUN_LABEL = "ci:run-on-draft"
# The workflow this script gates, and its hardware job's name. On ready_for_review the
# gate looks up this job in the workflow's earlier pull_request runs on the same commit.
WORKFLOW_FILE = "gfx1250_hipblaslt_tensilelite_test.yml"
HARDWARE_JOB_NAME = "gfx1250-strict hipBLASLt + TensileLite"

log = logging.getLogger("configure_gfx1250_hw_ci")


class Decision:
    """What the job runs, and why (the reason is shown as a workflow notice)."""

    def __init__(self, run_hipblaslt, run_tensilelite, reason=None):
        self.run_hipblaslt = run_hipblaslt
        self.run_tensilelite = run_tensilelite
        self.reason = reason

    @property
    def run(self):
        return self.run_hipblaslt or self.run_tensilelite

    def outputs(self):
        return {
            "run": str(self.run).lower(),
            "run_hipblaslt": str(self.run_hipblaslt).lower(),
            "run_tensilelite": str(self.run_tensilelite).lower(),
        }


def matches_any(path, patterns):
    return any(fnmatch.fnmatch(path, pattern) for pattern in patterns)


def is_true(value, default=True):
    if value is None or value == "":
        return default
    return value.lower() == "true"


def decide(env, changed_files, rules, passed_job_url=None):
    """Decide the suites for this event. changed_files is None if they couldn't be listed.
    passed_job_url is the hardware job that already passed on the PR's head commit, if any.
    """
    event = env.get("EVENT") or "pull_request"
    if event == "schedule":
        return Decision(True, True, None)
    if event == "workflow_dispatch":
        hipblaslt = is_true(env.get("RUN_HIPBLASLT"))
        tensilelite = is_true(env.get("RUN_TENSILELITE"))
        reason = (
            None if hipblaslt or tensilelite else "Skipping: both suites deselected"
        )
        return Decision(hipblaslt, tensilelite, reason)

    pr = env.get("PR", "")
    label = env.get("LABEL", "")
    draft = env.get("DRAFT") == "true"
    labels = env.get("LABELS")
    label_set = set(json.loads(labels) or []) if labels is not None else None
    if env.get("ACTION") == "labeled":
        # Only two label events can start a run: the org label arriving, or the draft-run
        # label on a draft (a ready PR already ran on its push).
        if label == DRAFT_RUN_LABEL and not draft:
            return Decision(
                False,
                False,
                f"Skipping: PR #{pr} is not a draft; it runs without '{DRAFT_RUN_LABEL}'",
            )
        if label != DRAFT_RUN_LABEL and label not in ORG_LABELS:
            return Decision(
                False, False, f"Skipping: label '{label}' does not affect this workflow"
            )
    # Marking a PR ready doesn't change its code. If the hardware job already passed on
    # this head (for example, on a labelled draft's push), skip a second ~30 min run on the
    # 4-GPU host. That pass tested the PR merged with develop at the time; develop may have
    # moved since, as it may after any push that isn't followed by another. Otherwise the ready event runs it: a draft without `ci:run-on-draft` never
    # ran, and a failed, cancelled or still-running job has no pass to reuse (a running
    # job is cancelled by this one, through the job's concurrency group).
    if env.get("ACTION") == "ready_for_review" and passed_job_url:
        return Decision(
            False,
            False,
            f"Skipping: the hardware job already passed on PR #{pr}'s head commit "
            f"({passed_job_url}); re-run that job to test again",
        )
    if draft and (label_set is None or DRAFT_RUN_LABEL not in label_set):
        return Decision(
            False,
            False,
            f"Skipping: PR #{pr} is a draft (label '{DRAFT_RUN_LABEL}' runs it)",
        )
    if label_set is not None and not ORG_LABELS & label_set:
        return Decision(False, False, f"Skipping: PR #{pr} has no ROCm org label")

    if changed_files is None:
        return Decision(
            True, True, f"Running both suites: could not list PR #{pr}'s changed files"
        )
    expected = env.get("CHANGED_FILES")
    if expected and len(changed_files) < int(expected):
        return Decision(
            True,
            True,
            f"Running both suites: the files API listed {len(changed_files)} of PR #{pr}'s "
            f"{expected} changed files",
        )

    relevant = [
        path
        for path in changed_files
        if matches_any(path, rules["run"]) and not matches_any(path, rules["ignore"])
    ]
    log.info(
        "%d of %d changed files are relevant to this job",
        len(relevant),
        len(changed_files),
    )
    for path in relevant[:20]:
        log.info("  relevant: %s", path)
    if len(relevant) > 20:
        log.info("  ... and %d more", len(relevant) - 20)

    if not relevant:
        return Decision(
            False,
            False,
            "Skipping: no change outside docs to hipBLASLt, TensileLite or the TheRock pin",
        )
    tensilelite_relevant = [
        p for p in relevant if not matches_any(p, rules["hipblaslt_only"])
    ]
    if not tensilelite_relevant:
        return Decision(
            True,
            False,
            "Skipping the TensileLite tests: only hipBLASLt's library and clients changed",
        )
    log.info("TensileLite runs because of: %s", ", ".join(tensilelite_relevant[:5]))
    return Decision(True, True, None)


def list_files_from_api(repo, pr, expected=None):
    """The PR's changed files from the GitHub API, or None if the call fails or the list
    is incomplete (the API stops at 3000 files; `expected` is the PR's changed_files).
    """
    command = [
        "gh",
        "api",
        "--paginate",
        # Keep pages small to avoid HTTP 422 on large generated diffs.
        f"repos/{repo}/pulls/{pr}/files?per_page=25",
        "--jq",
        # One line per changed file: its path, then a renamed file's old path, so a
        # TensileLite file moved into library/ still runs the TensileLite tests and a
        # source file moved into docs/ still runs the job.
        '.[] | [.filename, (.previous_filename // "")] | @tsv',
    ]
    log.info("Listing PR #%s's changed files: %s", pr, " ".join(command))
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        print(
            f"::warning::could not list PR #{pr}'s changed files: {result.stderr.strip()}"
        )
        return None
    rows = [line for line in result.stdout.splitlines() if line.strip()]
    # Count changed files, not paths: a rename's second path must not hide a truncated list.
    if expected and len(rows) < int(expected):
        print(
            f"::warning::the files API listed {len(rows)} of PR #{pr}'s {expected} "
            "changed files"
        )
        return None
    return [path for row in rows for path in row.split("\t") if path]


def gh_api_lines(path, jq):
    """One line per jq result of a paginated `gh api` GET, or None if the call fails."""
    command = ["gh", "api", "--paginate", path, "--jq", jq]
    log.info("Running: %s", " ".join(command))
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"::warning::{' '.join(command)} failed: {result.stderr.strip()}")
        return None
    return [line for line in result.stdout.splitlines() if line.strip()]


def passed_hardware_job(repo, sha):
    """The URL of the hardware job if it passed in the latest pull_request run on commit
    `sha` that ran it, else None (the ready event then runs the job).

    Only pull_request runs count: a manual run on the PR branch may have deselected a
    suite. The latest run that ran the job decides, because the PR shows that run's result:
    a pass followed by a failure on the same commit must not be skipped, or the skipped
    job (which GitHub shows as passing) would hide the failure. Runs come newest first;
    each run's latest attempt is the one the PR shows. Runs whose job this gate skipped
    are passed over, and so is the current run, listed first: its hardware job doesn't
    exist until this gate finishes.
    """
    runs = gh_api_lines(
        f"repos/{repo}/actions/workflows/{WORKFLOW_FILE}/runs"
        f"?head_sha={sha}&event=pull_request&per_page=100",
        ".workflow_runs[].id",
    )
    if runs is None:
        return None
    for run in runs:
        jobs = gh_api_lines(
            f"repos/{repo}/actions/runs/{run}/jobs?filter=latest",
            f".jobs[] | select(.name == {json.dumps(HARDWARE_JOB_NAME)})"
            ' | [.status, .conclusion // "", .html_url] | @tsv',
        )
        if jobs is None:
            return None
        for status, conclusion, url in (line.split("\t") for line in jobs):
            if conclusion == "skipped":
                continue
            log.info(
                "Latest hardware job on %s: %s %s %s", sha, status, conclusion, url
            )
            return url if conclusion == "success" else None
    log.info("No pull_request run has run the hardware job on %s", sha)
    return None


def list_files_from_git(base):
    """Files changed on this branch since it left `base` (git diff base...HEAD)."""
    # --no-renames lists a rename as a delete plus an add, so both paths count (as above).
    command = ["git", "diff", "--name-only", "--no-renames", f"{base}...HEAD"]
    log.info("Listing changed files: %s", " ".join(command))
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return [line for line in result.stdout.splitlines() if line.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--base",
        default="origin/develop",
        help="local runs: compare HEAD against this ref (default: origin/develop)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)

    env = os.environ
    rules = tomllib.loads(PATHS.read_text())
    event = env.get("EVENT") or "pull_request"
    changed_files = []
    if event == "pull_request":
        if env.get("REPO") and env.get("PR"):
            changed_files = list_files_from_api(
                env["REPO"], env["PR"], env.get("CHANGED_FILES")
            )
        else:
            changed_files = list_files_from_git(args.base)
        if changed_files is not None:
            log.info("%d changed files", len(changed_files))

    passed_job_url = None
    if (
        env.get("ACTION") == "ready_for_review"
        and env.get("REPO")
        and env.get("HEAD_SHA")
    ):
        passed_job_url = passed_hardware_job(env["REPO"], env["HEAD_SHA"])

    decision = decide(env, changed_files, rules, passed_job_url)
    if decision.reason:
        print(f"::notice::{decision.reason}")
    log.info(
        "Decision: run_hipblaslt=%s run_tensilelite=%s",
        decision.run_hipblaslt,
        decision.run_tensilelite,
    )
    set_github_output(decision.outputs())
    return 0


if __name__ == "__main__":
    sys.exit(main())
