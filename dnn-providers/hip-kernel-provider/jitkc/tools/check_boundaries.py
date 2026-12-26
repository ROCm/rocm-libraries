#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Checks the boundary rules of docs/design.md section 3 (CPU only; exit 1 on any violation, none allowed).

  check_boundaries.py [B]        B: the jitkc root (default: this script's parent directory)

1. jitkc holds no kernel tree: there is no top-level kernels/ or ported/ directory. Production kernels live with the
   library that ships them; jitkc's own test kernels are under tests/.
2. The platform does not know any kernel tree: no file under src/, include/, std/, cmake/, tests/, examples/ or tools/
   refers to kernels/ or ported/ (a path, or "kernels" / "ported" as a path component).
3. Standard-library modules import only the standard library: every jitkc.import in std/ names std or std.*.
4. No descriptor has module_paths that leave the jitkc root.
5. jitkc does not depend on a host: outside documentation (docs/, *.md, *.rst) no file names the hip kernel provider's
   paths, targets, CMake functions and variables, modules or scripts (descriptor-packaging, hkp_pack, hkp_* / HKP_*,
   HIPKERNELPROVIDER_*, hip_kernel_provider*, kernel_ingestor_engine, src/engines/jitkc, "HKP"). jitkc could move out
   of the provider with no change here. Writing hipDNN's descriptor formats (`jitkc hipdnn`) is knowledge of formats,
   not of a host, and is allowed.
"""
import json
import os
import re
import sys

PLATFORM = ("src", "include", "std", "cmake", "tests", "examples", "tools")
TREES = ("kernels", "ported")
TEXT_EXT = (
    ".cpp",
    ".h",
    ".hpp",
    ".c",
    ".inc",
    ".py",
    ".lua",
    ".jitkc",
    ".json",
    ".cmake",
    ".txt",
    ".sh",
    ".md",
    ".in",
    ".map",
    "",
)
IMPORT = re.compile(r"""jitkc\.import\(\s*["']([^"']+)["']""")
# A path into a top-level kernel tree: kernels/... or ported/... at the start of a path, or after ./, B/ or a variable
# (${X}/kernels/...), but not a subdirectory of something else (tests/kernels/..., another project's library/kernels/...,
# and ../kernels/ from a sibling of tests/kernels); or "kernels" / "ported" as a quoted path component
# (os.path.join(B, "kernels"), B / "kernels").
TREE_PATH = re.compile(
    r"(?:(?<![\w./-])|(?<=[^.]\./)|(?<=[\s\"'`(]B/)|(?<=[})]/))(kernels|ported)/[\w*{<$]"
)
TREE_COMPONENT = re.compile(
    r"""(?<!["']tests["'], )(?<!tests" / )["'](kernels|ported)["']"""
)


# What names the hip kernel provider (HKP) as code would: its paths, targets, CMake names, packer modules and scripts.
HOST_REFERENCE = re.compile(
    r"descriptor-packaging|\bhkp_pack\b|\bhkp_\w+|\bHKP_\w+|\bHKP\b|HIPKERNELPROVIDER_\w*|hip_kernel_provider\w*"
    r"|kernel_ingestor_engine|src/engines/jitkc"
)
DOC_EXT = (".md", ".rst")


def files_under(root):
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in ("__pycache__", ".git"))
        for f in sorted(files):
            yield os.path.join(d, f)


def is_text(p):
    ext = os.path.splitext(p)[1]
    if ext not in TEXT_EXT:
        return False
    try:
        open(p, encoding="utf-8").read()
        return True
    except (UnicodeDecodeError, OSError):
        return False


def check_platform_text(B):
    bad = []
    plat_files = [
        p
        for d in PLATFORM
        if os.path.isdir(os.path.join(B, d))
        for p in files_under(os.path.join(B, d))
    ]
    me = os.path.abspath(__file__)
    for p in plat_files:
        if os.path.abspath(p) == me or not is_text(p):
            continue
        rel = os.path.relpath(p, B)
        for n, line in enumerate(open(p, encoding="utf-8"), 1):
            for m in TREE_PATH.finditer(line):
                bad.append(
                    "%s:%d: refers to the kernel tree %s/: %s"
                    % (rel, n, m.group(1), line.strip()[:140])
                )
            for m in TREE_COMPONENT.finditer(line):
                bad.append(
                    '%s:%d: uses "%s" as a path component: %s'
                    % (rel, n, m.group(1), line.strip()[:140])
                )
    return bad


def check_no_host_references(B):
    bad = []
    me = os.path.abspath(__file__)
    for p in files_under(B):
        rel = os.path.relpath(p, B)
        if (
            os.path.abspath(p) == me
            or rel.split(os.sep)[0] == "docs"
            or os.path.splitext(p)[1] in DOC_EXT
            or not is_text(p)
        ):
            continue
        for n, line in enumerate(open(p, encoding="utf-8"), 1):
            m = HOST_REFERENCE.search(line)
            if m:
                bad.append(
                    "%s:%d: names the hip kernel provider (%s): %s"
                    % (rel, n, m.group(0), line.strip()[:140])
                )
    return bad


def check_std_imports(B):
    bad = []
    root = os.path.join(B, "std")
    for p in files_under(root):
        if not p.endswith(".lua"):
            continue
        for n, line in enumerate(open(p, encoding="utf-8"), 1):
            for mod in IMPORT.findall(line):
                if mod != "std" and not mod.startswith("std."):
                    bad.append(
                        "%s:%d: std imports %s" % (os.path.relpath(p, B), n, mod)
                    )
    return bad


def descriptors(root):
    out = []
    for p in files_under(root):
        if p.endswith(".jitkcd.json"):
            try:
                out.append((p, json.load(open(p, encoding="utf-8"))))
            except ValueError as e:
                out.append((p, {"_error": str(e)}))
    return out


def inside(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    return path == root or path.startswith(root + os.sep)


def check_readable(B):
    """Every file the checks read can be read: a text file (TEXT_EXT) that is not UTF-8 would be skipped, and a
    descriptor that is not JSON would have its module_paths go unchecked."""
    bad = []
    for p in files_under(B):
        rel = os.path.relpath(p, B)
        if os.path.splitext(p)[1] in TEXT_EXT:
            try:
                open(p, encoding="utf-8").read()
            except UnicodeDecodeError as e:
                bad.append("%s: not UTF-8 (%s)" % (rel, e))
                continue
        if p.endswith(".jitkcd.json"):
            try:
                json.load(open(p, encoding="utf-8"))
            except ValueError as e:
                bad.append("%s: not valid JSON (%s)" % (rel, e))
    return bad


def check_no_tree(B):
    return [
        "%s/: a kernel tree inside jitkc (kernels live with the library that ships them)"
        % t
        for t in TREES
        if os.path.isdir(os.path.join(B, t))
    ]


def check_module_paths(B):
    bad = []
    for p, dj in descriptors(B):
        for mp in dj.get("module_paths", []):
            d = os.path.normpath(os.path.join(os.path.dirname(p), mp))
            if not inside(d, B):
                bad.append(
                    "%s: module_paths %s leaves the jitkc root"
                    % (os.path.relpath(p, B), mp)
                )
    return bad


def main():
    B = (
        os.path.abspath(sys.argv[1])
        if len(sys.argv) > 1
        else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    checks = [
        ("every checked file is readable", check_readable(B)),
        ("no kernel tree inside jitkc", check_no_tree(B)),
        ("platform does not refer to kernel trees", check_platform_text(B)),
        ("std imports only std", check_std_imports(B)),
        ("module_paths stay inside jitkc", check_module_paths(B)),
        ("no host references outside docs", check_no_host_references(B)),
    ]
    fails = 0
    for name, problems in checks:
        print(
            "%-44s %s" % (name, "ok" if not problems else "FAIL (%d)" % len(problems))
        )
        for p in problems:
            print("    " + p)
        fails += len(problems)
    print("check_boundaries: %d violations" % fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
