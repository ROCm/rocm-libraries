#!/usr/bin/env python3
"""List, per operation, the baseline space the broad fuzz pass runs and the probe spaces next to it.

  baseline_check.py --ops BatchnormBackward,Layernorm      # the ops chosen for this round
  baseline_check.py                                        # every op that has a quick bundle directory

Run it from the fuzz checkout's dnn-providers/integration-tests (or pass --it). A baseline is a
space file named exactly <Op>.space.json: the whole legal input domain of one operation. Files named
<Op>.<Name>.space.json are probe spaces. For each op the table shows the baseline file and its axes,
the probe spaces, and the quick bundle templates the spaces can start from. An op without a
baseline prints MISSING: the RUNBOOK *Baseline* stage builds one in R/stage/baselines/. The exit
code is 0 unless --strict is given and a baseline is missing.
"""
import argparse
import json
import os
import sys


def load_spaces(spaces_dir):
    """{op: {"baseline": path | None, "probes": [names]}} from the space file names."""
    found = {}
    for name in sorted(os.listdir(spaces_dir)):
        if not name.endswith(".space.json"):
            continue
        stem = name[: -len(".space.json")]
        op, _, rest = stem.partition(".")
        entry = found.setdefault(op, {"baseline": None, "probes": []})
        if rest:
            entry["probes"].append(rest)
        else:
            entry["baseline"] = os.path.join(spaces_dir, name)
    return found


def axes_of(path):
    try:
        with open(path, encoding="utf-8") as f:
            return list(json.load(f).get("axes", {}))
    except (OSError, ValueError):
        return []


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--it", default=".", help="the dnn-providers/integration-tests directory"
    )
    ap.add_argument(
        "--ops",
        help="comma-separated operation names; default: every op with a quick bundle directory",
    )
    ap.add_argument(
        "--strict", action="store_true", help="exit 1 when a baseline is missing"
    )
    ap.add_argument(
        "--json", action="store_true", help="print JSON instead of the table"
    )
    a = ap.parse_args()

    spaces_dir = os.path.join(a.it, "gauntlet", "spaces")
    bundles_dir = os.path.join(a.it, "integration-test-bundles", "quick")
    if not os.path.isdir(spaces_dir):
        print(
            f"no {spaces_dir}: run from dnn-providers/integration-tests or pass --it",
            file=sys.stderr,
        )
        return 2
    quick = sorted(os.listdir(bundles_dir)) if os.path.isdir(bundles_dir) else []
    ops = [o.strip() for o in a.ops.split(",") if o.strip()] if a.ops else quick
    spaces = load_spaces(spaces_dir)

    rows = []
    for op in ops:
        entry = spaces.get(op, {"baseline": None, "probes": []})
        rows.append(
            {
                "op": op,
                "baseline": (
                    os.path.basename(entry["baseline"]) if entry["baseline"] else None
                ),
                "axes": axes_of(entry["baseline"]) if entry["baseline"] else [],
                "probes": entry["probes"],
                "bundle_templates": op in quick,
            }
        )

    if a.json:
        print(json.dumps(rows, indent=2))
    else:
        for r in rows:
            base = (
                f"{r['baseline']} ({len(r['axes'])} axes: {', '.join(r['axes'])})"
                if r["baseline"]
                else "MISSING"
            )
            print(f"{r['op']}")
            print(f"  baseline : {base}")
            print(f"  probes   : {', '.join(r['probes']) if r['probes'] else 'none'}")
            print(
                f"  templates: {'quick/' + r['op'] if r['bundle_templates'] else 'no quick bundle directory of this name'}"
            )
        missing = [r["op"] for r in rows if not r["baseline"]]
        print(
            f"\n{len(rows) - len(missing)} of {len(rows)} ops have a baseline; missing: {', '.join(missing) or 'none'}"
        )
    missing = [r for r in rows if not r["baseline"]]
    return 1 if (a.strict and missing) else 0


if __name__ == "__main__":
    sys.exit(main())
