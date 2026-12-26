#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Generates the jitkc-std module index in kb/language/modules.md from the module headers (std/**/*.lua)
and checks it.

Each module header must start with `-- std.<name>: <purpose>` and carry a `Targets:` line and a
`Do not use` line. The index row lists the layer, the purpose, the public API (every
`function M.f(...)` and `function Obj:m(...)`), the module's M.VERSION and its targets line. The index
lists no kernels, so adding or changing a kernel never makes it stale; `kb/tools/jitkc_reuse.py` reports
which kernels import each module (std fan-in). The table sits between the markers
`<!-- std-index:begin -->` and `<!-- std-index:end -->` in modules.md.

  python3 kb/tools/std_index.py           # check: exit 1 and print the drift when the table is stale
  python3 kb/tools/std_index.py --write   # regenerate the table
Also checks: no `pairs(` over tables in std (lint: use ipairs or sorted keys), std/VERSION equals
std/version.lua's VERSION_STRING, every module has M.VERSION.
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STD = os.path.join(ROOT, "std")
MD = os.path.join(ROOT, "kb/language/modules.md")
BEGIN, END = "<!-- std-index:begin -->", "<!-- std-index:end -->"

LAYER = {
    "target": "L0",
    "types": "L0",
    "version": "L0",
    "mma": "L0",
    "wmma": "L0",
    "mfma": "L0",
    "shuffle": "L0",
    "buffer": "L0",
    "convert": "L0",
    "math": "L0",
    "view": "L1",
    "index": "L1",
    "lds": "L1",
    "copy": "L1",
    "grid": "L1",
    "frag": "L2",
    "fma_tile": "L2",
    "reduce": "L2",
    "scan": "L2",
    "softmax": "L2",
    "rng": "L2",
    "quant": "L2",
    "welford": "L2",
    "mask": "L2",
    "xwg": "L2",
    "pipeline": "L3",
    "sched": "L3",
    "tiles": "L3",
    "epilogue": "L4",
}


def modules():
    out = []
    for dp, _, fs in os.walk(STD):
        for f in fs:
            if f.endswith(".lua"):
                rel = os.path.relpath(os.path.join(dp, f), STD)[:-4].replace(
                    os.sep, "."
                )
                out.append(rel)
    return sorted(out)


def header(text):
    """The module's leading `--` comment block, after the license header and its blank line."""
    src = text.splitlines()
    i = 0
    while i < len(src) and (
        "Copyright" in src[i] or "SPDX-License-Identifier" in src[i]
    ):
        i += 1
    while i < len(src) and not src[i].strip():
        i += 1
    lines = []
    for ln in src[i:]:
        if not ln.startswith("--"):
            break
        lines.append(ln[2:].strip() if ln.startswith("-- ") or ln == "--" else ln[2:])
    return lines


def row(name, text):
    h = header(text)
    errs = []
    if not h or not h[0].startswith("std.%s:" % name):
        errs.append(
            "std/%s.lua: header must start with '-- std.%s: <purpose>'"
            % (name.replace(".", "/"), name)
        )
        purpose = ""
    else:
        purpose = h[0].split(":", 1)[1].strip()
    joined = "\n".join(h)
    tm = re.search(r"Targets?:\s*(.*)", joined)
    if not tm:
        errs.append("std.%s: header has no 'Targets:' line" % name)
    if "Do not use" not in joined:
        errs.append("std.%s: header has no 'Do not use ...' line" % name)
    vm = re.search(r"^M\.VERSION\s*=\s*(\d+)", text, re.M)
    if not vm:
        errs.append("std.%s: no M.VERSION" % name)
    if any(
        re.search(r"(?<![i\w])pairs\(", ln.split("--")[0]) and "sorted below" not in ln
        for ln in text.splitlines()
    ):
        errs.append("std.%s: pairs() iteration (use ipairs or sorted keys)" % name)
    api = []
    for m in re.finditer(r"^function\s+([\w]+)([.:])([\w]+)\(([^)]*)\)", text, re.M):
        obj, sep, fn, args = m.groups()
        if fn.startswith("_"):
            continue
        api.append(
            ("%s(%s)" if obj == "M" else ":%s(%s)") % (fn, args.replace(" ", ""))
        )
    layer = "L4" if name.startswith("block.") else LAYER.get(name, "?")
    targets = tm.group(1).strip() if tm else ""
    targets = targets[:110] + ("..." if len(targets) > 110 else "")
    r = "| `std.%s` | %s | %s | %s | %s | %s |" % (
        name,
        layer,
        purpose.replace("|", "\\|"),
        "<br>".join("`%s`" % a for a in api).replace("|", "\\|"),
        vm.group(1) if vm else "-",
        targets.replace("|", "\\|"),
    )
    return r, errs


def build():
    rows, errs = [], []
    for name in modules():
        r, e = row(
            name, open(os.path.join(STD, name.replace(".", "/") + ".lua")).read()
        )
        rows.append(
            (LAYER.get(name, "L4" if name.startswith("block.") else "?"), name, r)
        )
        errs += e
    rows.sort(key=lambda x: (x[0], x[1]))
    ver = open(os.path.join(STD, "VERSION")).read().strip()
    vl = re.search(
        r'VERSION_STRING\s*=\s*"([^"]+)"', open(os.path.join(STD, "version.lua")).read()
    )
    if not vl or vl.group(1) != ver:
        errs.append(
            "std/VERSION (%s) and std/version.lua VERSION_STRING (%s) differ"
            % (ver, vl.group(1) if vl else None)
        )
    table = (
        [
            BEGIN,
            "",
            "jitkc-std %s. Generated from the module headers by `kb/tools/std_index.py --write`; do not edit by hand."
            % ver,
            "",
            "| Module | Layer | Purpose | API | M.VERSION | Targets |",
            "|---|---|---|---|---|---|",
        ]
        + [r for _, _, r in rows]
        + ["", END]
    )
    return "\n".join(table), errs


def main():
    table, errs = build()
    md = open(MD).read()
    if BEGIN not in md or END not in md:
        print("modules.md has no %s / %s markers" % (BEGIN, END))
        return 1
    pre, rest = md.split(BEGIN, 1)
    _, post = rest.split(END, 1)
    new = pre + table + post
    if "--write" in sys.argv:
        open(MD, "w", newline="\n").write(new)
        print("modules.md: std index regenerated")
    elif new != md:
        print(
            "modules.md std index is stale: run python3 kb/tools/std_index.py --write"
        )
        errs.append("stale index")
    for e in errs:
        print("std_index: " + e)
    if not errs:
        print("std_index: %d modules, index current" % table.count("| `std."))
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
