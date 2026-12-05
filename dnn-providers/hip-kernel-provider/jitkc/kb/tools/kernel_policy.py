#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Test policy per kernel: resource budgets and tolerance rows, over the shared defaults.

The shared files hold only defaults:
  kb/policy/budgets.json      the resource budget every kernel x target meets (no scratch, no spills)
  kb/policy/tolerances.json   one tolerance row per (op class, output dtype, accumulation)
Everything specific to one kernel lives beside its descriptor, in <kernel>.test.json (optional):
  {"schema": "jitkc.kernel-test/v0",
   "budgets":    [{"target": "<target or glob>", "limits": {"<resource>": {"max": N} | {"min": N}}, "why": "..."}],
   "tolerances": [{"class": "...", "dtype": "...", "acc": "...", "tol": T, "n_ref": N, "why": "..."}]}
A budget entry overrides the default limits for the targets it matches (entries apply in file order). A
tolerance row replaces the default row with the same (class, dtype, acc) for this kernel only, or adds a row
the defaults do not have. The descriptor is not involved: these files never change an artifact key.

  python3 kb/tools/kernel_policy.py [ROOT...]   # validate the defaults (part of jitkc_check_kb) and every kernel test
                                                # file under the kernel-tree ROOTs
"""
import fnmatch
import glob
import json
import math
import os
import sys

B = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BUDGETS = os.path.join(B, "kb", "policy", "budgets.json")
TOLERANCES = os.path.join(B, "kb", "policy", "tolerances.json")
SCHEMA = "jitkc.kernel-test/v0"
SUFFIX = ".test.json"
# Resource keys a budget may limit: golden.py's resources (jitkc compile) plus the occupancy from isa_stats.
RESOURCES = (
    "vgpr",
    "agpr",
    "sgpr",
    "lds_bytes",
    "scratch_bytes",
    "vgpr_spill",
    "sgpr_spill",
    "sgpr_spill_lanes",
    "sgpr_spill_memory",
    "occupancy",
)

_cache = {}


def _json(path):
    if path not in _cache:
        _cache[path] = json.load(open(path)) if os.path.exists(path) else None
    return _cache[path]


def test_file(descriptor):
    """The kernel's test file: <dir>/<name>.test.json beside <dir>/<name>.jitkcd.json."""
    d = os.path.abspath(descriptor)
    if not d.endswith(".jitkcd.json"):
        raise ValueError("not a descriptor path: %s" % descriptor)
    return d[: -len(".jitkcd.json")] + SUFFIX


def kernel(descriptor):
    """The kernel's test file contents ({} when it has none)."""
    if not descriptor:
        return {}
    return _json(test_file(descriptor)) or {}


# ------------------------------------------------------------------------------------------- budgets
def budget_for(descriptor, target):
    """{resource: {max|min, why}}: the default, then each of the kernel's entries matching target, in order."""
    b = {k: dict(v) for k, v in _json(BUDGETS)["default"].items()}
    for entry in kernel(descriptor).get("budgets", []):
        if fnmatch.fnmatch(target, entry.get("target", "*")):
            for k, v in entry["limits"].items():
                b[k] = dict(v, why=entry.get("why"))
                if k == "sgpr_spill" and "sgpr_spill_lanes" not in entry["limits"]:
                    # A kernel's total SGPR-spill limit (before the split) also bounds its lane spills;
                    # memory spills keep the default unless the kernel says otherwise.
                    b["sgpr_spill_lanes"] = dict(v, why=entry.get("why"))
    return b


# ------------------------------------------------------------------------------------------- tolerances
class PolicyError(KeyError):
    pass


def _match(rows, op_class, dtype, acc):
    return [
        r
        for r in rows
        if r["class"] == op_class
        and r["dtype"] == dtype
        and (acc is None or r["acc"] == acc)
    ]


def tolerance(op_class, dtype, acc=None, n=None, descriptor=None):
    """(tol, row) for (class, output dtype, accumulation): the kernel's own row when it has one, else the default.
    acc None = the class's only accumulation. n = reduction length: rows with n_ref scale by sqrt(n / n_ref).
    """
    rows = (
        _match(kernel(descriptor).get("tolerances", []), op_class, dtype, acc)
        if descriptor
        else []
    )
    if rows:
        rows = [dict(rows[0], source=_shown(test_file(descriptor)))]
    else:
        rows = _match(_json(TOLERANCES)["rows"], op_class, dtype, acc)
    if not rows:
        known = sorted(
            {(r["class"], r["dtype"], r["acc"]) for r in _json(TOLERANCES)["rows"]}
        )
        raise PolicyError(
            "no tolerance row for class=%s dtype=%s acc=%s; add one with its derivation to kb/policy/tolerances.json "
            "(a default) or to the kernel's %s (known: %s)"
            % (op_class, dtype, acc, SUFFIX, known)
        )
    r = rows[0]
    tol = r["tol"]
    if n and r.get("n_ref") and n > r["n_ref"]:
        tol *= math.sqrt(n / r["n_ref"])
    return tol, r


# ------------------------------------------------------------------------------------------- validation
def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def check_limits(where, limits):
    errs = []
    if not isinstance(limits, dict) or not limits:
        return ["%s: limits must be a non-empty object" % where]
    for k, v in limits.items():
        if k not in RESOURCES:
            errs.append(
                "%s: unknown resource %r (known: %s)" % (where, k, ", ".join(RESOURCES))
            )
        if (
            not isinstance(v, dict)
            or not v
            or set(v) - {"max", "min"}
            or not all(_num(x) for x in v.values())
        ):
            errs.append('%s: %s must be {"max": N} and/or {"min": N}' % (where, k))
    return errs


def check_row(where, r):
    errs = []
    for k in ("class", "dtype", "acc", "why"):
        if not isinstance(r.get(k), str) or not r.get(k):
            errs.append("%s: needs a non-empty %r" % (where, k))
    if not (_num(r.get("tol")) and r["tol"] > 0):
        errs.append("%s: tol must be a positive number" % where)
    if "n_ref" in r and not (isinstance(r["n_ref"], int) and r["n_ref"] > 0):
        errs.append("%s: n_ref must be a positive integer" % where)
    extra = set(r) - {"class", "dtype", "acc", "tol", "n_ref", "why"}
    if extra:
        errs.append("%s: unknown fields %s" % (where, sorted(extra)))
    return errs


def _shown(path):
    """`path` relative to the jitkc tree, or absolute where it cannot be (Windows, another drive)."""
    try:
        return os.path.relpath(path, B)
    except ValueError:
        return os.path.abspath(path)


def check_test_file(path):
    rel = _shown(path)
    try:
        t = json.load(open(path))
    except (OSError, ValueError) as e:
        return ["%s: %s" % (rel, e)]
    errs = []
    if not os.path.exists(path[: -len(SUFFIX)] + ".jitkcd.json"):
        errs.append(
            "%s: no descriptor %s beside it"
            % (rel, os.path.basename(path[: -len(SUFFIX)]) + ".jitkcd.json")
        )
    if t.get("schema") != SCHEMA:
        errs.append("%s: schema must be %r" % (rel, SCHEMA))
    extra = set(t) - {"schema", "budgets", "tolerances"}
    if extra:
        errs.append("%s: unknown fields %s" % (rel, sorted(extra)))
    for i, e in enumerate(t.get("budgets", [])):
        w = "%s budgets[%d]" % (rel, i)
        if (
            not isinstance(e.get("target", "*"), str)
            or not isinstance(e.get("why"), str)
            or not e.get("why")
        ):
            errs.append("%s: needs a target (name or glob) and a non-empty why" % w)
        if set(e) - {"target", "limits", "why"}:
            errs.append(
                "%s: unknown fields %s"
                % (w, sorted(set(e) - {"target", "limits", "why"}))
            )
        errs += check_limits(w, e.get("limits"))
    seen = set()
    for i, r in enumerate(t.get("tolerances", [])):
        w = "%s tolerances[%d]" % (rel, i)
        errs += check_row(w, r)
        key = (r.get("class"), r.get("dtype"), r.get("acc"))
        if key in seen:
            errs.append("%s: duplicate row %s" % (w, key))
        seen.add(key)
    return errs


def test_files(roots):
    out = []
    for root in roots:
        out += glob.glob(os.path.join(root, "**", "*" + SUFFIX), recursive=True)
    return sorted(out)


def main(roots=None):
    roots = sys.argv[1:] if roots is None else roots
    errs = []
    d = _json(BUDGETS)
    if not d or not isinstance(d.get("default"), dict):
        errs.append("kb/policy/budgets.json: needs a default")
    else:
        errs += check_limits("kb/policy/budgets.json default", d["default"])
        extra = set(d) - {"schema", "doc", "default"}
        if extra:
            errs.append(
                "kb/policy/budgets.json: only defaults belong here (per-kernel budgets go in <kernel>%s); found %s"
                % (SUFFIX, sorted(extra))
            )
    files = test_files(roots)
    for f in files:
        errs += check_test_file(f)
    for e in errs:
        print("kernel_policy: " + e)
    if not errs:
        print("kernel_policy: defaults and %d kernel test files valid" % len(files))
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
