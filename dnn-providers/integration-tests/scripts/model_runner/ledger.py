#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Merge hipdnn_model_runner_tests ledger deltas into an operation ledger.

A run with --report-dir writes ledger-delta.json:
  {"op": .., "engine": .., "gpu": .., "add": [keys], "remove": [keys]}
"apply" adds the "add" keys to the engine and GPU list of the ledger and removes the
"remove" keys. The ledger is models/<op>/ledger.support.json next to this script's
integration-tests tree, or the file that --ledger names. Keys stay sorted, so applying
the same delta twice gives the same file. Exit code 0 means success, 2 a usage or read
error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def ledger_path_for(op):
    name = op[0] + op[1:].replace("_", "-")
    return MODELS_DIR / name / "ledger.support.json"


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check_delta(delta, path):
    for field in ("op", "engine", "gpu"):
        if not isinstance(delta.get(field), str) or not delta[field]:
            raise ValueError(f"{path}: needs a non-empty string '{field}'")
    for field in ("add", "remove"):
        keys = delta.get(field)
        if not isinstance(keys, list) or not all(isinstance(k, str) for k in keys):
            raise ValueError(f"{path}: '{field}' must be a list of key strings")


def apply_delta(ledger, delta):
    """Apply one delta to the ledger dict in place; return (added, removed) counts."""
    engines = ledger.setdefault("engines", {})
    keys = set(engines.setdefault(delta["engine"], {}).get(delta["gpu"], []))
    before = set(keys)
    keys |= set(delta["add"])
    keys -= set(delta["remove"])
    engines[delta["engine"]][delta["gpu"]] = sorted(keys)
    return len(keys - before), len(before - keys)


def write_ledger(path, ledger):
    engines = ledger.get("engines", {})
    ordered = {
        "engines": {
            engine: {gpu: engines[engine][gpu] for gpu in sorted(engines[engine])}
            for engine in sorted(engines)
        }
    }
    Path(path).write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")


def cmd_apply(args):
    deltas = []
    for path in args.deltas:
        delta = load_json(path)
        check_delta(delta, path)
        deltas.append(delta)
    ops = {d["op"] for d in deltas}
    if not args.ledger and len(ops) != 1:
        raise ValueError(f"deltas name {len(ops)} operations; give --ledger or one op")
    path = Path(args.ledger) if args.ledger else ledger_path_for(ops.pop())
    ledger = load_json(path) if path.exists() else {"engines": {}}
    if not isinstance(ledger.get("engines"), dict):
        raise ValueError(f'{path}: needs an "engines" object')
    for source, delta in zip(args.deltas, deltas):
        added, removed = apply_delta(ledger, delta)
        print(f"{source}: {delta['engine']}/{delta['gpu']} +{added} -{removed}")
    write_ledger(path, ledger)
    print(f"wrote {path}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    apply_parser = sub.add_parser("apply", help="merge delta files into the ledger")
    apply_parser.add_argument("deltas", nargs="+", help="ledger-delta.json files")
    apply_parser.add_argument("--ledger", help="ledger file to update")
    args = parser.parse_args(argv)
    try:
        return cmd_apply(args)
    except (OSError, ValueError) as e:
        print(f"ledger: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
