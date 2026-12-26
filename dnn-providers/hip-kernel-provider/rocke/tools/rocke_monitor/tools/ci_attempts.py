# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Jobs that failed in an earlier attempt of a workflow run at a PR head.

A re-run of failed jobs (by hand, or TheRock's auto re-run) replaces them in the check-run view and in a run's default
job list (`filter=latest`), so "CI at head" sees only the re-run, and a PR's own failures in attempt 1 can hide behind
a hand re-run that shows an infra failure (lessons L-108). GET-only.

Usage: python -I ci_attempts.py SHA OWNER/REPO. One line per earlier-attempt failure, with the job's state in the
latest attempt; a job that failed earlier and passed only in a later attempt is tagged `FLAKE` (it passed on a
re-run: record it, never read it as the PR's pass or failure). Nothing when no run at this head was re-run. Exit 1
when a GitHub read failed (its line says "not read", gh's error is on stderr), so the checks run it once more when it
failed on the network (rkmon_lib/review.py, NET_FN); else 0. The runs and the jobs are read as ci_sha.py reads them
(ci_runs.head_runs, ci_runs.run_jobs), so a checks job reads them once.
"""
import pathlib
import sys

sys.dont_write_bytecode = True  # the toolkit's folder is read-only at run time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from rkmon_lib import ci_runs, gh  # noqa: E402


def earlier_failures(run: dict, jobs: list[dict]) -> list[str]:
    """The jobs that failed or timed out before the run's latest attempt, each with its state in the latest one."""
    latest = run.get("run_attempt") or 1
    now = {
        j.get("name"): j.get("conclusion") or j.get("status") or "?"
        for j in jobs
        if (j.get("run_attempt") or 1) == latest
    }
    out = []
    for j in sorted(
        jobs, key=lambda j: (j.get("run_attempt") or 1, j.get("name") or "")
    ):
        a = j.get("run_attempt") or 1
        if a < latest and j.get("conclusion") in ("failure", "timed_out"):
            state = now.get(j.get("name"), "absent (not re-run, or not started yet)")
            out.append(
                f"FAILED in attempt {a} of {latest} ({run.get('name') or '?'}): {j.get('name')}; "
                f"attempt {latest}: {state}"
                + ("; FLAKE: passed only on a re-run" if state == "success" else "")
            )
    return out


def main(argv: list[str], runs=None, jobs=None) -> int:
    """RUNS(repo, sha) and JOBS(repo, run id): the reads (ci_runs.head_runs, ci_runs.run_jobs; tests replace them)."""
    runs, jobs = runs or ci_runs.head_runs, jobs or ci_runs.run_jobs
    if len(argv) < 3:
        print("usage: python -I ci_attempts.py SHA OWNER/REPO")
        return 2
    sha, repo = argv[1], argv[2]
    try:
        listed = runs(repo, sha)
    except gh.GhError as exc:
        sys.stderr.write(f"{exc}\n")
        print("-- earlier attempts: not read (GitHub API error)")
        return 1
    failed = False  # a GitHub read that failed: exit 1
    for run in listed:
        if (run.get("run_attempt") or 1) < 2:
            continue
        try:
            got = jobs(repo, run["id"])
        except gh.GhError as exc:
            sys.stderr.write(f"{exc}\n")
            print(
                f"-- run {run['id']} ({run.get('name')}): earlier attempts not read (GitHub API error)"
            )
            failed = True
            continue
        for line in earlier_failures(run, got):
            print(line)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
