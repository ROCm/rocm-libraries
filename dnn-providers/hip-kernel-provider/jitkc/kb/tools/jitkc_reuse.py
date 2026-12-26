#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Reuse report for jitkc kernels: how much of each kernel set is built from jitkc-std.

Kernel sets: one per ROOT given, named by its directory (default: jitkc's test kernels, tests/kernels). A
kernel tree outside jitkc passes its own root. Per set it reports:
  - kernels, kernel code lines (.jitkc, no blank/comment lines), private-module code lines (non-std .lua
    under the set);
  - std modules used, std call sites, private-module call sites, raw intrinsic calls;
  - duplicated code lines: lines in a 6-line normalized window that also occurs in another kernel file;
  - std fan-in: kernels importing each std module.
`--record F` appends one JSON line (git sha, date, totals) so reuse can be tracked over time.
`--users [MODULE]` lists, per std module (or for MODULE only), the kernels that import it.

usage: jitkc_reuse.py [--json] [--record FILE] [--users [MODULE]] [ROOT...]
"""
import argparse
import collections
import datetime
import glob
import hashlib
import json
import os
import re
import subprocess
import sys

B = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IMPORT_STMT = re.compile(
    r'local\s+([A-Za-z_][\w\s,]*?)\s*=\s*((?:jitkc\.import\("[^"]+"\)\s*,?\s*)+)'
)
IMPORT_MOD = re.compile(r'jitkc\.import\("([^"]+)"\)')


def imports(text):
    """(alias, module) pairs, including `local a, b = jitkc.import("x"), jitkc.import("y")`."""
    out = []
    for names, rhs in IMPORT_STMT.findall(text):
        out += zip([n.strip() for n in names.split(",")], IMPORT_MOD.findall(rhs))
    return out


RAW = re.compile(r"llvm\.amdgcn\.|jitkc\.intrinsic\s*\(")
WINDOW = 6


def code_lines(path):
    out = []
    in_code = not path.endswith(".jitkc")  # .jitkc: header lines until `code:`
    for line in open(path, errors="replace"):
        s = line.strip()
        if not in_code:
            in_code = s == "code:"
            continue
        if not s or s.startswith("--") or s.startswith("#"):
            continue
        out.append(re.sub(r"\s+", " ", s))
    return out


def kernel_set(path, trees):
    """The name of the first root in trees that holds path."""
    real = os.path.realpath(path)
    for t in trees:
        if real.startswith(os.path.realpath(t) + os.sep):
            return os.path.basename(os.path.normpath(t))
    return "other"


def std_users(jitkc_files):
    """std module -> sorted kernel names (file stems) whose kernel file names it in a jitkc.import literal."""
    users = collections.defaultdict(set)
    for p in jitkc_files:
        for mod in IMPORT_MOD.findall(open(p).read()):
            if mod.startswith("std."):
                users[mod].add(os.path.basename(p)[: -len(".jitkc")])
    return {m: sorted(v) for m, v in sorted(users.items())}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--record")
    ap.add_argument(
        "--users",
        nargs="?",
        const="",
        metavar="MODULE",
        help="list the kernels importing each std module (or MODULE, e.g. std.wmma)",
    )
    ap.add_argument(
        "roots",
        nargs="*",
        metavar="ROOT",
        help="kernel tree roots (default: tests/kernels)",
    )
    a = ap.parse_args()

    trees = [os.path.abspath(t) for t in a.roots] or [
        os.path.join(B, "tests", "kernels")
    ]
    jitkc = sorted(
        sum(
            (
                glob.glob(os.path.join(t, "**", "*.jitkc"), recursive=True)
                for t in trees
            ),
            [],
        )
    )
    priv = sorted(
        sum(
            (glob.glob(os.path.join(t, "**", "*.lua"), recursive=True) for t in trees),
            [],
        )
    )
    std_lines = sum(
        len(code_lines(p))
        for p in glob.glob(os.path.join(B, "std", "**", "*.lua"), recursive=True)
    )
    if a.users is not None:
        users = std_users(jitkc)
        if a.users:
            users = {a.users: users.get(a.users, [])}
        if a.json:
            json.dump(users, sys.stdout, indent=1)
            print()
        else:
            for mod, ks in users.items():
                print("%s: %s" % (mod, ", ".join(ks) or "-"))
        return 0

    sets = collections.defaultdict(lambda: collections.Counter())
    fanin = collections.defaultdict(set)
    per_kernel = {}
    windows = collections.defaultdict(set)
    lines_of = {}
    for p in jitkc + priv:
        lines = code_lines(p)
        lines_of[p] = lines
        for i in range(len(lines) - WINDOW + 1):
            h = hashlib.sha1("\n".join(lines[i : i + WINDOW]).encode()).hexdigest()
            windows[h].add(p)
    for p in jitkc + priv:
        lines = lines_of[p]
        text = "\n".join(lines)
        ks = kernel_set(p, trees)
        c = sets[ks]
        is_kernel = p.endswith(".jitkc")
        c["kernels" if is_kernel else "private_modules"] += 1
        c["kernel_lines" if is_kernel else "private_lines"] += len(lines)
        aliases_std, aliases_priv = set(), set()
        for alias, mod in imports(text):
            (aliases_std if mod.startswith("std.") else aliases_priv).add(alias)
            if mod.startswith("std.") and is_kernel:
                fanin[mod].add(os.path.relpath(p, B))
        std_calls = sum(
            len(re.findall(r"\b%s[.:]\w" % re.escape(al), text)) for al in aliases_std
        )
        priv_calls = sum(
            len(re.findall(r"\b%s[.:]\w" % re.escape(al), text)) for al in aliases_priv
        )
        c["std_call_sites"] += std_calls
        c["private_call_sites"] += priv_calls
        c["raw_intrinsic_calls"] += len(RAW.findall(text))
        dup = set()
        for i in range(len(lines) - WINDOW + 1):
            h = hashlib.sha1("\n".join(lines[i : i + WINDOW]).encode()).hexdigest()
            if len(windows[h]) > 1:
                dup.update(range(i, i + WINDOW))
        c["duplicated_lines"] += len(dup)
        if is_kernel:
            c["kernels_using_std"] += 1 if aliases_std else 0
            per_kernel[os.path.relpath(p, B)] = {
                "set": ks,
                "lines": len(lines),
                "std_calls": std_calls,
                "duplicated_lines": len(dup),
            }

    totals = collections.Counter()
    for c in sets.values():
        totals.update(c)
    report = {
        "std_code_lines": std_lines,
        "std_modules_used": len(fanin),
        "sets": {k: dict(v) for k, v in sorted(sets.items())},
        "totals": dict(totals),
        "std_fanin": {
            m: len(v) for m, v in sorted(fanin.items(), key=lambda kv: -len(kv[1]))
        },
    }
    if a.record:
        try:
            sha = subprocess.run(
                ["git", "-C", B, "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
            ).stdout.strip()
        except OSError:
            sha = ""
        with open(a.record, "a", newline="\n") as f:
            f.write(
                json.dumps(
                    {
                        "date": datetime.datetime.now().isoformat(timespec="seconds"),
                        "git": sha,
                        **{
                            k: report[k]
                            for k in (
                                "std_code_lines",
                                "std_modules_used",
                                "sets",
                                "totals",
                            )
                        },
                    }
                )
                + "\n"
            )
    if a.json:
        report["per_kernel"] = per_kernel
        json.dump(report, sys.stdout, indent=1)
        print()
        return 0
    cols = [
        "kernels",
        "kernel_lines",
        "private_modules",
        "private_lines",
        "kernels_using_std",
        "std_call_sites",
        "private_call_sites",
        "raw_intrinsic_calls",
        "duplicated_lines",
    ]
    print("| set | " + " | ".join(cols) + " |")
    print("|---|" + "---|" * len(cols))
    for k, v in report["sets"].items():
        print("| %s | " % k + " | ".join(str(v.get(c, 0)) for c in cols) + " |")
    print(
        "| **total** | "
        + " | ".join(str(report["totals"].get(c, 0)) for c in cols)
        + " |"
    )
    print("\nstd: %d code lines, %d modules used by kernels" % (std_lines, len(fanin)))
    print(
        "std fan-in (kernels importing): "
        + ", ".join("%s %d" % kv for kv in report["std_fanin"].items())
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
