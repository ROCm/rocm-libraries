# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""An example test runs hook: one file that answers every hook point, to copy and change. Standard library only.

    python3 example.py <point> --input <file> --out <file>

- plan: the jobs the context's `plan_options` list under `jobs` (each a plan job, as is); without them, one `check`
  job, `smoke`, that runs `{python} -c "print('ok')"` on a Linux runner.
- preflight: ok, with the Python version it runs as its fact.
- classify: every failure labelled `test` (the change failed it).
- parse: the job's `summary.json` in its output folder (`{"tests": [{"name", "status", "reason"}]}`, `status` one of
  pass, fail, error, skip) as a results file; a summary of any other shape is refused.
Its input's edition must be 1, as every point's output's is.
"""

import argparse
import json
import os
import platform
import sys

EDITION = 1
STATUSES = ("pass", "fail", "error", "skip")


def plan(doc: dict) -> dict:
    jobs = (doc.get("options") or {}).get("jobs")
    if not jobs:
        jobs = [
            {
                "name": "smoke",
                "kind": "check",
                "requirements": {"os": "linux"},
                "command": ["{python}", "-c", "print('ok')"],
                "results": "exit",
            }
        ]
    return {"format": "testruns.plan", "edition": EDITION, "jobs": jobs}


def preflight(doc: dict) -> dict:
    return {
        "format": "testruns.preflight",
        "edition": EDITION,
        "verdict": "ok",
        "facts": {"python": platform.python_version()},
    }


def classify(doc: dict) -> dict:
    labels = [{"test": f["test"], "label": "test"} for f in doc.get("failures") or []]
    return {"format": "testruns.classify", "edition": EDITION, "labels": labels}


def parse(doc: dict) -> dict:
    refused = {"format": "testruns.parse", "edition": EDITION}
    try:
        with open(os.path.join(doc["output"], "summary.json"), encoding="utf-8") as f:
            summary = json.load(f)
        tests = [
            {
                "test": str(t["name"]),
                "status": t["status"],
                **({"reason": t["reason"]} if t.get("reason") else {}),
            }
            for t in summary["tests"]
        ]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return dict(refused, refused=f"summary.json unreadable: {exc}")
    if any(t["status"] not in STATUSES for t in tests):
        return dict(refused, refused="summary.json has a status this hook doesn't know")
    return {
        "format": "testruns.results",
        "edition": EDITION,
        "complete": True,
        "tests": tests,
    }


POINTS = {"plan": plan, "preflight": preflight, "classify": classify, "parse": parse}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="example.py")
    ap.add_argument("point", choices=sorted(POINTS))
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    with open(a.input, encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("edition") != EDITION:
        print(f"refused: input edition {doc.get('edition')!r}", file=sys.stderr)
        return 1
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(POINTS[a.point](doc), f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
