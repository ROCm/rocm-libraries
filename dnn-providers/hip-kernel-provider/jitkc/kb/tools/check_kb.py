#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""KB drift checks (`ninja jitkc_check_kb`, ctest `jitkc_check_kb`). CPU only; exit 1 on any failure.

1. reference.md covers every registered `jitkc` function, method and target fact (check_reference.py).
2. The tolerance table copies match kb/policy/tolerances.json (gen_tolerances.py --check); the budget and
   tolerance defaults are valid (kernel_policy.py).
3. Every backticked repository path in kb/**/*.md exists (relative to B or B/kb; templated paths with
   <...>, {...} or * are skipped; glob paths must match at least one file). A path into a kernel tree
   (kernels/, ported/) is checked only when that tree is present: the KB check passes without it.
4. No machine-local paths (`~/`, /home/) in kb/.
5. Every tool in kb/AGENTS.md's tool table exists, and every file in kb/tools/ is listed there.

A kernel tree checks its own layout, operation bindings, test files and NOTES.md with tools/check_kernel_tree.py.
"""
import glob
import os
import re
import subprocess
import sys

KB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.path.dirname(KB)
PATH = re.compile(
    r"`((?:B/)?(?:kb|tests|tools|src|kernels|ported|examples|std|include|cmake|language|playbooks|skills|gpu|policy)/"
    r"[A-Za-z0-9_./{},*<>-]*)`"
)
# Kernel trees: optional (jitkc builds and tests without them).
KERNEL_TREES = ("kernels", "ported")


def md_files():
    return sorted(glob.glob(os.path.join(KB, "**", "*.md"), recursive=True))


def check_paths():
    bad = []
    for f in md_files():
        for n, line in enumerate(open(f), 1):
            for p in PATH.findall(line):
                if any(c in p for c in "<{"):
                    continue
                q = p[2:] if p.startswith("B/") else p
                q = q.rstrip(".,;:")
                tree = q.split("/")[0]
                if tree in KERNEL_TREES and not os.path.isdir(os.path.join(B, tree)):
                    continue
                cands = [os.path.join(B, q), os.path.join(KB, q)]
                if "*" in q:
                    ok = any(glob.glob(c) for c in cands)
                else:
                    ok = any(os.path.exists(c) for c in cands)
                if not ok:
                    bad.append(
                        "%s:%d: `%s` does not exist" % (os.path.relpath(f, B), n, p)
                    )
    return bad


def check_local_paths():
    bad = []
    for f in sorted(
        set(md_files())
        | set(glob.glob(os.path.join(KB, "skills", "**", "*"), recursive=True))
    ):
        if not os.path.isfile(f):
            continue
        for n, line in enumerate(open(f, errors="replace"), 1):
            if "~/" in line or "/home/" in line:
                bad.append(
                    "%s:%d: machine-local path: %s"
                    % (os.path.relpath(f, B), n, line.strip()[:120])
                )
    return bad


def check_tool_table():
    bad = []
    agents = open(os.path.join(KB, "AGENTS.md")).read()
    listed = set(re.findall(r"`tools/([\w.]+)`", agents))
    for t in listed:
        if not (
            os.path.exists(os.path.join(KB, "tools", t))
            or os.path.exists(os.path.join(B, "tools", t))
        ):
            bad.append("kb/AGENTS.md lists tools/%s, which does not exist" % t)
    for f in sorted(os.listdir(os.path.join(KB, "tools"))):
        if f.endswith(".py") and f not in listed:
            bad.append("kb/tools/%s is not listed in kb/AGENTS.md's tool table" % f)
    return bad


def run(cmd):
    r = subprocess.run([sys.executable] + cmd, capture_output=True, text=True, cwd=B)
    return [] if r.returncode == 0 else [(r.stdout + r.stderr).strip()]


def main():
    checks = [
        (
            "reference.md vs jkl_front.cpp",
            run([os.path.join(KB, "tools", "check_reference.py")]),
        ),
        (
            "tolerance table copies",
            run([os.path.join(KB, "tools", "gen_tolerances.py"), "--check"]),
        ),
        (
            "kernel test files",
            run(
                # every tree with <kernel>.test.json files: jitkc's own test kernels and the
                # kernel trees that are present
                [
                    os.path.join(KB, "tools", "kernel_policy.py"),
                    "--require",
                    os.path.join(B, "tests"),
                ]
                + [
                    os.path.join(B, d)
                    for d in KERNEL_TREES
                    if os.path.isdir(os.path.join(B, d))
                ]
            ),
        ),
        ("repository paths in the KB", check_paths()),
        ("machine-local paths", check_local_paths()),
        ("AGENTS.md tool table", check_tool_table()),
    ]
    fails = 0
    for name, problems in checks:
        print(
            "%-34s %s" % (name, "ok" if not problems else "FAIL (%d)" % len(problems))
        )
        for p in problems:
            print("    " + p)
        fails += bool(problems)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
