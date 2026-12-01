#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Compare two packed arch_content trees, ignoring the pack stamps.

Checks that a build with HIPKERNELPROVIDER_ENABLE_JITKC=OFF packs exactly what develop packs.

Usage:
  1. Configure and build develop and this branch with the same GPU_TARGETS, both with
     HIPKERNELPROVIDER_ENABLE_JITKC=OFF.
  2. Run:
       compare_arch_content.py <develop-build>/<...>/arch_content <branch-build>/<...>/arch_content \
           [--arch gfx942 --arch gfx950]
     Without --arch, every arch directory either tree holds is compared, and so are any
     files at the top of the trees.
  3. Exit status 0 means identical; 1 lists every difference, each prefixed with its arch
     in brackets ([.] for the top of the trees); 2 is a usage error.

Files named `.hkp-packed.stamp` are excluded: each pack writes one, and its content is
build-specific. A symbolic link is compared by its target text; a link whose target does
not exist is reported as a difference unless both trees hold the same dangling link.
"""

import argparse
import filecmp
import os
import sys
from pathlib import Path

STAMP = ".hkp-packed.stamp"


def entries_under(root: Path, recurse: bool = True) -> set:
    """Relative paths of the files and links under root (links are never followed)."""
    found = set()
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(directory)
        # A directory link is listed as an entry and not descended into.
        names = list(filenames) + [d for d in dirnames if (base / d).is_symlink()]
        for name in names:
            if name != STAMP:
                found.add((base / name).relative_to(root).as_posix())
        if not recurse:
            break
    return found


def describe_entry(path: Path):
    """('link', target) for a link, ('file', None) for a file."""
    if path.is_symlink():
        return ("link", os.readlink(path))
    return ("file", None)


def compare(left: Path, right: Path, label: str, recurse: bool = True) -> list:
    a, b = entries_under(left, recurse), entries_under(right, recurse)
    diffs = [f"[{label}] only in {left}: {f}" for f in sorted(a - b)]
    diffs += [f"[{label}] only in {right}: {f}" for f in sorted(b - a)]
    for f in sorted(a & b):
        lhs, rhs = left / f, right / f
        lkind, rkind = describe_entry(lhs), describe_entry(rhs)
        if lkind != rkind:
            diffs.append(f"[{label}] differs: {f} ({lkind[0]} vs {rkind[0]})")
            continue
        if lkind[0] == "link":
            # Same target text; a dangling target is reported, a resolving one is compared.
            if not lhs.exists() or not rhs.exists():
                if lhs.exists() != rhs.exists():
                    diffs.append(
                        f"[{label}] broken link on one side: {f} -> {lkind[1]}"
                    )
                continue
            if lhs.is_dir() or rhs.is_dir():
                continue
        try:
            if not filecmp.cmp(lhs, rhs, shallow=False):
                diffs.append(f"[{label}] differs: {f}")
        except OSError as error:
            diffs.append(f"[{label}] unreadable: {f} ({error})")
    return diffs


def arch_dirs(root: Path) -> set:
    return {p.name for p in root.iterdir() if p.is_dir() and not p.is_symlink()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("baseline", type=Path, help="develop's arch_content directory")
    parser.add_argument(
        "candidate", type=Path, help="this branch's arch_content directory"
    )
    parser.add_argument(
        "--arch",
        action="append",
        default=[],
        help="compare only this arch (repeatable)",
    )
    args = parser.parse_args()
    for root in (args.baseline, args.candidate):
        if not root.is_dir():
            parser.error(f"{root} is not a directory")
    diffs = []
    if args.arch:
        arches = args.arch
    else:
        # Files directly under the roots, then one comparison per arch directory.
        diffs += compare(args.baseline, args.candidate, ".", recurse=False)
        arches = sorted(arch_dirs(args.baseline) | arch_dirs(args.candidate))
    for arch in arches:
        left, right = args.baseline / arch, args.candidate / arch
        missing = [str(p) for p in (left, right) if not p.is_dir()]
        if missing:
            diffs += [f"[{arch}] missing arch directory: {m}" for m in missing]
            continue
        diffs += compare(left, right, arch)
    if diffs:
        print("\n".join(diffs))
        print(f"{len(diffs)} difference(s)")
        return 1
    print("arch_content trees are identical")
    return 0


if __name__ == "__main__":
    sys.exit(main())
