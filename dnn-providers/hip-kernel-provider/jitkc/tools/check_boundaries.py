#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Checks the boundary rules of docs/design.md section 3 (CPU only; exit 1 on any violation, none allowed).

  check_boundaries.py [B]        B: the jitkc root (default: this script's parent directory)

1. The platform does not know the kernel trees: no file under src/, include/, std/, cmake/, tests/, examples/ or
   tools/ refers to kernels/ or ported/ (a path, or "kernels" / "ported" as a path component), or names a kernel of
   those trees as a file (<name>.jitkcd.json, <name>.jitkc, <name>/<name>, or its run spec, goldens, test file, catalog).
2. Standard-library modules import only the standard library: every jitkc.import in std/ names std or std.*.
3. A kernel under kernels/<family> imports only the standard library and its own family's code: its descriptor's
   module_paths stay inside kernels/<family>, and every jitkc.import that is not std.* resolves there.
4. Code under ported/ may share modules inside ported/, but nothing outside ported/ imports from it, and
   no descriptor outside a kernel tree has module_paths into kernels/ or ported/.
The kernel trees are optional: with kernels/ and ported/ absent the checks still run (rules 1 and 2 hold alone).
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
PER_KERNEL = (
    ".jitkcd.json",
    ".jitkc",
    ".run.py",
    ".golden.json",
    ".test.json",
    ".catalog.json",
)
IMPORT = re.compile(r"""jitkc\.import\(\s*["']([^"']+)["']""")
# A path into a kernel tree: kernels/... or ported/... at the start of a path, or after ../, ./, B/ or a variable
# (${X}/kernels/...), but not a subdirectory of something else (tests/kernels/..., another project's library/kernels/...);
# or "kernels" / "ported" as a quoted path component (os.path.join(B, "kernels"), B / "kernels").
TREE_PATH = re.compile(
    r"(?:(?<![\w./-])|(?<=\.\./)|(?<=[^.]\./)|(?<=[\s\"'`(]B/)|(?<=[})]/))(kernels|ported)/[\w*{<$]"
)
TREE_COMPONENT = re.compile(
    r"""(?<!["']tests["'], )(?<!tests" / )["'](kernels|ported)["']"""
)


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


def kernel_names(B, platform_stems):
    """Descriptor and kernel-file stems of the kernel trees that no platform file shares."""
    names = set()
    for tree in TREES:
        root = os.path.join(B, tree)
        if not os.path.isdir(root):
            continue
        for p in files_under(root):
            f = os.path.basename(p)
            if f.endswith(".jitkcd.json"):
                names.add(f[: -len(".jitkcd.json")])
            elif f.endswith(".jitkc"):
                names.add(f[: -len(".jitkc")])
    return names - platform_stems


def check_platform_text(B):
    bad = []
    plat_files = [
        p
        for d in PLATFORM
        if os.path.isdir(os.path.join(B, d))
        for p in files_under(os.path.join(B, d))
    ]
    stems = set()
    for p in plat_files:
        f = os.path.basename(p)
        for suf in (".jitkcd.json", ".jitkc"):
            if f.endswith(suf):
                stems.add(f[: -len(suf)])
    names = kernel_names(B, stems)
    name_re = None
    if names:
        alt = "|".join(sorted(map(re.escape, names), key=len, reverse=True))
        name_re = re.compile(
            r"(?<![\w.-])(%s)(%s|/(?:%s)\b)"
            % (alt, "|".join(re.escape(s) for s in PER_KERNEL), alt)
        )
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
            if name_re:
                for m in name_re.finditer(line):
                    bad.append(
                        "%s:%d: names the kernel-tree kernel %s as a file: %s"
                        % (rel, n, m.group(1), line.strip()[:140])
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


def module_file(dirs, mod):
    rel = mod.replace(".", os.sep)
    for d in dirs:
        for cand in (os.path.join(d, rel + ".lua"), os.path.join(d, rel, "init.lua")):
            if os.path.isfile(cand):
                return cand
    return None


def check_kernel_imports(B):
    bad = []
    kroot = os.path.join(B, "kernels")
    if os.path.isdir(kroot):
        for fam in sorted(os.listdir(kroot)):
            froot = os.path.join(kroot, fam)
            if not os.path.isdir(froot):
                continue
            mdirs = set()
            for p, dj in descriptors(froot):
                for mp in dj.get("module_paths", []):
                    d = os.path.normpath(os.path.join(os.path.dirname(p), mp))
                    if not inside(d, froot):
                        bad.append(
                            "%s: module_paths %s leaves the %s family"
                            % (os.path.relpath(p, B), mp, fam)
                        )
                    mdirs.add(d)
            for p in files_under(froot):
                if not (p.endswith(".jitkc") or p.endswith(".lua")):
                    continue
                for n, line in enumerate(open(p, encoding="utf-8"), 1):
                    for mod in IMPORT.findall(line):
                        if mod == "std" or mod.startswith("std."):
                            continue
                        f = module_file(sorted(mdirs), mod)
                        if not f or not inside(f, froot):
                            bad.append(
                                "%s:%d: imports %s, which is neither std nor %s family code"
                                % (os.path.relpath(p, B), n, mod, fam)
                            )
    return bad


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


def check_ported_isolation(B):
    bad = []
    proot = os.path.join(B, "ported")
    for top in sorted(os.listdir(B)):
        root = os.path.join(B, top)
        if not os.path.isdir(root) or top in ("ported", "third_party", ".git"):
            continue
        for p, dj in descriptors(root):
            for mp in dj.get("module_paths", []):
                d = os.path.normpath(os.path.join(os.path.dirname(p), mp))
                if inside(d, proot):
                    bad.append(
                        "%s: module_paths %s imports from ported/"
                        % (os.path.relpath(p, B), mp)
                    )
                elif top != "kernels" and inside(d, os.path.join(B, "kernels")):
                    bad.append(
                        "%s: module_paths %s imports from kernels/"
                        % (os.path.relpath(p, B), mp)
                    )
    if os.path.isdir(proot):
        for p, dj in descriptors(proot):
            for mp in dj.get("module_paths", []):
                d = os.path.normpath(os.path.join(os.path.dirname(p), mp))
                if not inside(d, proot):
                    bad.append(
                        "%s: module_paths %s leaves ported/"
                        % (os.path.relpath(p, B), mp)
                    )
    return bad


def main():
    B = (
        os.path.abspath(sys.argv[1])
        if len(sys.argv) > 1
        else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    present = [t for t in TREES if os.path.isdir(os.path.join(B, t))]
    checks = [
        ("every checked file is readable", check_readable(B)),
        ("platform does not refer to kernel trees", check_platform_text(B)),
        ("std imports only std", check_std_imports(B)),
        ("kernels/<family> imports std + own family", check_kernel_imports(B)),
        ("nothing imports from ported/", check_ported_isolation(B)),
    ]
    fails = 0
    print("kernel trees present: %s" % (", ".join(present) or "none"))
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
