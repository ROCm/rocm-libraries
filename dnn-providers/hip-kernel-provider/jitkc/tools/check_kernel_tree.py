#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Layout checks for a kernel tree (CPU only; exit 1 on any failure).

  check_kernel_tree.py ROOT [--path-base DIR]...

1. Per-kernel files sit beside their descriptor: every <name>.run.py (run file), <name>.golden.json (resource
   goldens), <name>.test.json (budgets, ISA rules and tolerances) and <name>.cases.json (jitkc-tools run cases, run_cases.py)
   has a <name>.jitkcd.json in the same directory.
2. Every kernel file (*.jitkc) is the kernel of some descriptor in the tree.
3. Every <name>.test.json is valid (kb/tools/kernel_policy.py).
4. Every NOTES.md has the sections kb/policy/notes.md requires, in order; its backticked repository paths exist
   (relative to ROOT, ROOT's parent or a --path-base; templated paths with <...>, {...} are skipped, glob paths must
   match at least one file); it has no machine-local paths.
5. Operations are stated once: a descriptor whose "op" names an operation of the library (ops/) has no
   <name>.run.py beside it (the operation, its references and its problems live in the library); an operation
   not in the library is defined by the run file beside the descriptor. The binding reads only the operation's
   roles, the kernel's knobs and target facts, and every pointer param reads one of the operation's tensors.
6. Generation-time math is exact: no math.exp/log/sin/cos/tan/asin/acos/atan, and '^' only as a power of two
   (2 ^ n), in kernel and module code. The C libraries compute these differently in the last bit, so a constant
   computed with them could differ between platforms (std/ gets the same check from check_portable.py).
"""
import argparse
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "kb", "tools"))
import kernel_policy  # noqa: E402

NOTES_SECTIONS = (
    "## Scope and members",
    "## Findings",
    "## Techniques and algorithms",
    "## Decision journal",
)
PATH = re.compile(
    r"`((?:B/)?(?:kb|tests|tools|src|kernels|ported|examples|std|include|cmake|docs|ops)/[A-Za-z0-9_./{},*<>-]*)`"
)
PER_KERNEL = (".run.py", ".golden.json", ".test.json", ".cases.json")


def walk(root):
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        yield d, sorted(files)


def check_per_kernel_files(root):
    bad = []
    for d, files in walk(root):
        for f in files:
            for suf in PER_KERNEL:
                if f.endswith(suf) and f[: -len(suf)] + ".jitkcd.json" not in files:
                    bad.append(
                        "%s: no %s.jitkcd.json beside it"
                        % (os.path.relpath(os.path.join(d, f), root), f[: -len(suf)])
                    )
    return bad


def check_kernel_files(root):
    used, kernels = set(), []
    for d, files in walk(root):
        for f in files:
            p = os.path.join(d, f)
            if f.endswith(".jitkcd.json"):
                try:
                    dj = json.load(open(p, encoding="utf-8"))
                except ValueError as e:
                    return ["%s: %s" % (os.path.relpath(p, root), e)]
                used.add(
                    os.path.normpath(
                        os.path.join(d, dj.get("kernel", dj.get("name", "") + ".jitkc"))
                    )
                )
            elif f.endswith(".jitkc"):
                kernels.append(os.path.normpath(p))
    return [
        "%s: no descriptor in the tree uses it" % os.path.relpath(k, root)
        for k in kernels
        if k not in used
    ]


def check_notes(root, bases):
    bad = []
    for f in sorted(glob.glob(os.path.join(root, "**", "NOTES.md"), recursive=True)):
        rel = os.path.relpath(f, root)
        text = open(f, encoding="utf-8").read()
        lines = text.splitlines()
        heads = [h for h in NOTES_SECTIONS if h in lines]
        if heads != list(NOTES_SECTIONS) or [text.index(h) for h in heads] != sorted(
            text.index(h) for h in heads
        ):
            bad.append(
                "%s: needs the sections %s in that order"
                % (rel, ", ".join(h[3:] for h in NOTES_SECTIONS))
            )
        for n, line in enumerate(lines, 1):
            if "~/" in line or "/home/" in line:
                bad.append(
                    "%s:%d: machine-local path: %s" % (rel, n, line.strip()[:120])
                )
            for p in PATH.findall(line):
                if any(c in p for c in "<{"):
                    continue
                q = (p[2:] if p.startswith("B/") else p).rstrip(".,;:")
                cands = [os.path.join(b, q) for b in bases]
                ok = (
                    any(glob.glob(c) for c in cands)
                    if "*" in q
                    else any(os.path.exists(c) for c in cands)
                )
                if not ok:
                    bad.append("%s:%d: `%s` does not exist" % (rel, n, p))
    return bad


C_FUNCS = {
    "ceil_div",
    "align_up",
    "min",
    "max",
    "log2",
    "pow2",
    "is_pow2",
    "true",
    "false",
}


def expr_names(text):
    """Identifiers of a descriptor expression (string literals and function names left out)."""
    text = re.sub(r'"[^"]*"', "", str(text))
    return {
        n
        for n in re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", text)
        if n not in C_FUNCS and not n.startswith("target.")
    }


def shown(path, start):
    """`path` relative to `start`, or absolute where it cannot be (Windows, another drive)."""
    try:
        return os.path.relpath(path, start)
    except ValueError:
        return os.path.abspath(path)


def check_operations(root):
    sys.path.insert(0, HERE)
    from jitkc_run import ops  # noqa: E402

    library = ops.library()
    bad = []
    for d, files in walk(root):
        for f in files:
            if not f.endswith(".jitkcd.json"):
                continue
            p = os.path.join(d, f)
            rel = os.path.relpath(p, root)
            try:
                dj = json.load(open(p, encoding="utf-8"))
            except ValueError:
                continue  # reported by check_kernel_files
            stem = f[: -len(".jitkcd.json")]
            run_file = os.path.join(d, stem + ops.SUFFIX)
            op = dj.get("op")
            if not op:
                continue
            name = op.get("name")
            if name in library:
                if os.path.exists(run_file):
                    bad.append(
                        "%s: operation %s is in the library (%s); %s%s restates it: delete it"
                        % (
                            rel,
                            name,
                            shown(library[name], os.path.dirname(root)),
                            stem,
                            ops.SUFFIX,
                        )
                    )
                try:
                    o = ops.load_library_op(name)
                except ops.OpError as e:
                    bad.append("%s: %s" % (rel, e))
                    continue
            elif not os.path.exists(run_file):
                bad.append(
                    "%s: operation %s is neither in the library nor defined by %s%s beside it"
                    % (rel, name, stem, ops.SUFFIX)
                )
                continue
            else:
                try:
                    o = ops.load_run_file(run_file, stem)
                except (
                    ops.OpError,
                    Exception,
                ) as e:  # a run file is Python: any error is a finding
                    bad.append("%s: %s%s: %s" % (rel, stem, ops.SUFFIX, e))
                    continue
            knobs = {k["name"] for k in dj.get("knobs", [])}
            roles = set(o.scalars) | set(o.tensors)
            bind = op.get("bind", {})
            for k, text in list(bind.items()) + [
                ("require", r) for r in op.get("require", [])
            ]:
                unknown = sorted(expr_names(text) - roles - knobs)
                if unknown:
                    bad.append(
                        "%s: op.%s %r reads %s, not a role of %s or a knob"
                        % (
                            rel,
                            "require" if k == "require" else "bind " + k,
                            text,
                            ", ".join(unknown),
                            name,
                        )
                    )
            for prm in dj.get("params", []):
                if not str(prm.get("type", "")).startswith("ptr<"):
                    continue
                text = str(bind.get(prm["name"], prm["name"]))
                # a role's bare name, or an expression giving role names as strings
                for role in re.findall(r'"([^"]*)"', text) if '"' in text else [text]:
                    if role not in o.tensors:
                        bad.append(
                            "%s: pointer param %s reads %r, not a tensor of %s (%s)"
                            % (rel, prm["name"], role, name, ", ".join(o.tensors))
                        )
    return bad


def jkl_code(text, is_kernel_file):
    """jkl source with comments and string literals blanked (line structure kept). In a kernel file (.jitkc)
    everything up to its "code:" line is the header, not jkl."""
    if is_kernel_file:
        m = re.search(r"^code:[ \t]*$", text, re.M)
        head = text[: m.end()] if m else text
        text = re.sub(r"[^\n]", " ", head) + (text[m.end() :] if m else "")
    out, i, n = [], 0, len(text)
    while i < n:
        long_open = re.match(r"(--)?\[(=*)\[", text[i:])
        if long_open and (long_open.group(1) or text[i] == "["):
            close = "]" + long_open.group(2) + "]"
            j = text.find(close, i + long_open.end())
            j = n if j < 0 else j + len(close)
            out.append(re.sub(r"[^\n]", " ", text[i:j]))
            i = j
        elif text.startswith("--", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif text[i] in "\"'":
            j = i + 1
            while j < n and text[j] != text[i] and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            out.append(re.sub(r"[^\n]", " ", text[i : j + 1]))
            i = j + 1
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


# Generation-time math the C libraries compute differently in the last bit (docs/building.md, "Writing code that
# also runs on Windows"): a constant computed with it can differ between platforms. Powers of two are exact.
GEN_MATH = re.compile(r"(?<![\w.])math\.(exp|log|sin|cos|tan|asin|acos|atan)\b")
EXACT_POW = re.compile(r"(?<![\w.])2(?:\.0*)?\s*\^\s*-?\s*\d+(?![\w.])")


def generation_math(text, is_kernel_file):
    """(line, what) for each use of math whose result differs between platforms' C libraries."""
    bad = []
    for no, line in enumerate(jkl_code(text, is_kernel_file).split("\n"), 1):
        for m in GEN_MATH.finditer(line):
            bad.append(
                (
                    no,
                    "math.%s: differs between C libraries in the last bit" % m.group(1),
                )
            )
        exact = [m.span() for m in EXACT_POW.finditer(line)]
        for k, c in enumerate(line):
            if c == "^" and not any(a <= k < b for a, b in exact):
                bad.append(
                    (
                        no,
                        "'^' other than an exact power of two (2 ^ n): pow differs between C libraries",
                    )
                )
    return bad


def check_generation_math(root):
    bad = []
    for d, files in walk(root):
        for f in files:
            if f.endswith((".jitkc", ".lua")):
                p = os.path.join(d, f)
                for no, what in generation_math(
                    open(p, encoding="utf-8").read(), f.endswith(".jitkc")
                ):
                    bad.append("%s:%d: %s" % (os.path.relpath(p, root), no, what))
    return bad


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("root")
    ap.add_argument(
        "--path-base",
        action="append",
        default=[],
        help="another directory NOTES.md paths may be relative to",
    )
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    if not os.path.isdir(root):
        print("check_kernel_tree: FAIL: no such directory %s" % root)
        return 1
    if not any(
        f.endswith(".jitkcd.json") for _, _, files in os.walk(root) for f in files
    ):
        print("check_kernel_tree: FAIL: no descriptor (*.jitkcd.json) under %s" % root)
        return 1
    bases = [root, os.path.dirname(root)] + [os.path.abspath(b) for b in a.path_base]
    policy = []
    if kernel_policy.main([root]) != 0:
        policy = ["kernel test files: see the kernel_policy lines above"]
    checks = [
        ("per-kernel files beside descriptors", check_per_kernel_files(root)),
        ("kernel files used by a descriptor", check_kernel_files(root)),
        ("kernel test files", policy),
        ("NOTES.md sections and paths", check_notes(root, bases)),
        ("operations stated once", check_operations(root)),
        ("generation-time math is exact", check_generation_math(root)),
    ]
    fails = 0
    for name, problems in checks:
        print(
            "%-38s %s" % (name, "ok" if not problems else "FAIL (%d)" % len(problems))
        )
        for p in problems:
            print("    " + p)
        fails += bool(problems)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
