#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Create the FAST_ACCUM 0 logic files of gfx1250 8-bit float types from the Default files.

    <name>.yaml  ->  <name>_WHPFN.yaml   (FlipNegate)
                     <name>_WHPDS.yaml  (DoubleStep)

The new files start with the kernels of the Default file, so that a type works before
it is tuned. Replace them with tuned files of the same name. Files that exist are
kept unless --overwrite is given; files of other types and of gfx1250-strict are ignored.
Every kernel gets a new SolutionUID. --overwrite also replaces files that were tuned.

A kernel that the variant does not support is left out: wave tiles above 16 build only
if A and B are both F8. Only libraries without a size table may lose a kernel.
"""

import argparse
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tensilelite"))

from tensilelite.SolutionIdGen import (  # noqa: E402
    encode_solution_uid,
    generate_solution_id,
    rewrite_colliding_solution_uids,
)
from tensilelite.WmmaHighPrecisionVariants import placeholderSuffix  # noqa: E402

VARIANTS = ("FlipNegate", "DoubleStep")
FLOAT8 = 15
FP8_TYPES = (15, 16, 17, 18)  # F8, BF8, F8B8, B8F8
MAX_WAVE_TILE = 16

Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def isEligible(text):
    """Whether the file is a gfx1250 file whose A and B are both 8-bit float."""
    head = text[:20000]
    types = [re.search(rf"^\s*DataType{tc}: (\d+)\s*$", head, re.M) for tc in "AB"]
    sparse = re.search(r"^\s*Sparse: (\d+)\s*$", head, re.M)
    return (
        re.search(r"^(ArchitectureName: |- )gfx1250\s*$", head, re.M) is not None
        and all(t and int(t[1]) in FP8_TYPES for t in types)
        and not (sparse and int(sparse[1]))
    )


def parts(data):
    """(problem type, solutions, solution defaults, library type) of either file format."""
    if isinstance(data, list):
        return data[4], data[5], {}, None
    return data["ProblemType"], data["Solutions"], data.get("DefaultSolution") or {}, data["LibraryType"]


def unsupported(data):
    """Positions of the solutions that FlipNegate and DoubleStep cannot build."""
    problemType, solutions, defaults, libraryType = parts(data)
    if problemType["DataTypeA"] == problemType["DataTypeB"] == FLOAT8:
        return set()
    wide = {
        i for i, s in enumerate(solutions)
        if max(s.get("MIWaveTile", defaults.get("MIWaveTile")) or [0]) > MAX_WAVE_TILE
    }
    if wide and libraryType != "Prediction":
        raise ValueError(f"cannot drop solutions {sorted(wide)}: a size table may name them")
    return wide


def expected(data, variant, drop, uids):
    """The change of seedText() applied to parsed data, in place."""
    solutions = parts(data)[1]
    solutions[:] = [s for i, s in enumerate(solutions) if i not in drop]
    for index, s in enumerate(solutions):
        if drop:
            s["SolutionIndex"] = index
        s["WmmaHiPrec"] = variant
        s["SolutionUID"] = uids[index]
        for key in ("KernelNameMin", "SolutionNameMin"):
            if s.get(key):
                s[key] += f"{placeholderSuffix(variant)}"
        kernel = s.get("CustomKernel")
        if kernel and kernel.get("name"):
            if not kernel.get("generated"):
                raise ValueError(f"solution {index}: a handwritten kernel cannot take WmmaHiPrec")
            kernel["name"] += f"{placeholderSuffix(variant)}"
    return data


def seedText(text, variant, drop, uids):
    """``text`` with each solution changed to ``variant`` and given the next of ``uids``; all other
    lines stay as they are."""
    isList = text.startswith("- ")
    itemRe, pad = (re.compile(r"(?:- |  )- "), 4) if isList else (re.compile(r"- "), 2)
    out, section, position, index, inKernel, keep = [], -1, -1, -1, False, True
    inSolutions = False
    for line in text.splitlines(keepends=True):
        if isList:
            if line.startswith("- "):
                section += 1
            inSolutions = section == 5
        elif re.match(r"[A-Za-z]", line):
            inSolutions = line.startswith("Solutions:")
        if not inSolutions:
            out.append(line)
            continue
        first = itemRe.match(line)
        if first:
            position += 1
            keep = position not in drop
            index += keep
        if not keep:
            continue
        prefix, body = line[:pad], line[pad:]
        if prefix.strip(" -") == "" and body[:1] not in (" ", "-", "\n", ""):
            key = body.split(":", 1)[0]
            inKernel = key == "CustomKernel"
            stripped = line.rstrip("\r\n")
            end = line[len(stripped):]
            if key in ("KernelNameMin", "SolutionNameMin"):
                line = f"{stripped}{placeholderSuffix(variant)}{end}"
            elif key == "SolutionIndex" and drop:
                line = f"{prefix}SolutionIndex: {index}{end}"
            elif key == "SolutionUID":
                line = (f"{prefix}SolutionUID: {uids[index]}{end}"
                        f"{' ' * pad}WmmaHiPrec: {variant}{end}")
        elif inKernel and line.startswith(" " * (pad + 2) + "name: "):
            stripped = line.rstrip("\r\n")
            line = f"{stripped}{placeholderSuffix(variant)}{line[len(stripped):]}"
        out.append(line)
    return "".join(out)


def seedFile(path, overwrite=False):
    """Returns (files written, solutions dropped per file), or None for other types."""
    path = Path(path)
    if re.search(r"_WHP[A-Z]+$", path.stem):
        return None
    with open(path, newline="") as f:
        text = f.read()
    if not isEligible(text):
        return None
    targets = [(v, path.with_name(f"{path.stem}{placeholderSuffix(v)}{path.suffix}")) for v in VARIANTS]
    targets = [(v, t) for v, t in targets if overwrite or not t.exists()]
    if not targets:
        return [], 0
    try:
        data = yaml.load(text, Loader)  # nosec B506
        drop = unsupported(data)
        count = len(parts(data)[1]) - len(drop)
        for variant, target in targets:
            uids = [encode_solution_uid(generate_solution_id()) for _ in range(count)]
            new = seedText(text, variant, drop, uids)
            edited = yaml.load(new, Loader)  # nosec B506
            original = yaml.load(text, Loader)  # nosec B506
            if edited != expected(original, variant, drop, uids):
                raise ValueError("the text edit and the data edit differ")
            temporary = target.with_name(target.name + ".tmp")
            with open(temporary, "w", newline="") as f:
                f.write(new)
            os.replace(temporary, target)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from e
    return [str(t) for _, t in targets], len(drop)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path, help="Default logic files, or directories to search")
    parser.add_argument("--overwrite", action="store_true", help="replace files that exist, tuned ones included")
    parser.add_argument("--jobs", type=int, default=min(32, os.cpu_count() or 1))
    args = parser.parse_args()

    files = sorted({f for p in args.paths for f in (p.rglob("*.yaml") if p.is_dir() else [p])})
    written, eligible = [], 0
    with ProcessPoolExecutor(args.jobs) as pool:
        for path, result in zip(files, pool.map(seedFile, files, [args.overwrite] * len(files))):
            if result is None:
                continue
            eligible += 1
            written += map(Path, result[0])
            if result[1]:
                print(f"{path.name}: left out {result[1]} unsupported kernel(s) per variant")
    # The processes draw their UIDs independently. The files that existed come first, so they keep theirs.
    new = set(written)
    replaced = rewrite_colliding_solution_uids([f for f in files if f not in new] + written)
    print(f"{eligible} Default files, {len(written)} files written, {replaced} colliding SolutionUIDs replaced")


if __name__ == "__main__":
    main()
