#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Create the FAST_ACCUM 0 logic files of gfx1250 8-bit float types from the Default files.

    <name>.yaml  ->  <name>_WHPFN.yaml   (FlipNegate)
                     <name>_WHPDS.yaml  (DoubleStep)

The new files start with the kernels of the Default file, so that a type works before
it is tuned. Replace them with tuned files of the same name. Files of other types and of
gfx1250-strict are ignored. Every new file gets new SolutionUIDs.

Files that exist are kept. After a Default file was tuned again, --update replaces its
copies. It keeps the files that were tuned or edited: only a copy that is as this script
wrote it has a matching last line. A change that another tool makes to a copy, such as a
new key, therefore makes it count as tuned. --overwrite replaces tuned files too.

A kernel that the variant does not support is left out: wave tiles above 16 build only
if A and B are both F8. Only libraries without a size table may lose a kernel.
"""

import argparse
import hashlib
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

MARKER = re.compile(r"# Copied by seed_fast_accum_logic\.py from \S+ \(source (\w+), copy (\w+)\)\r?\n?\Z")

Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def digest(text):
    """Of all lines but the SolutionUIDs, which change without a new tuning."""
    lines = [line for line in text.splitlines() if "SolutionUID:" not in line]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]


def mark(text, name, source):
    """``text`` with a last line that says it is a copy of the file ``name`` with the text ``source``."""
    end = "" if text.endswith("\n") else "\n"
    return f"{text}{end}# Copied by seed_fast_accum_logic.py from {name} (source {digest(source)}, copy {digest(text)})\n"


def state(text, source):
    """"current" or "stale" for a copy of a Default file, now ``source``; "tuned" for any other text."""
    marker = MARKER.search(text)
    if not marker or marker[2] != digest(text[:marker.start()]):
        return "tuned"
    return "current" if marker[1] == digest(source) else "stale"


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


def read(path):
    with open(path, newline="") as f:
        return f.read()


def solutionUids(paths):
    """The SolutionUIDs in the files, each with the file of every solution that has it."""
    owners = {}
    for path in paths:
        for uid in re.findall(r"^\s*(?:- )*SolutionUID:\s*['\"]?(\w+)", read(path), re.M):
            owners.setdefault(uid, []).append(str(path))
    return owners


def seedFile(path, replace=("missing",)):
    """Writes the files whose state is in ``replace``. Returns (files written, solutions dropped per
    file, state of each file before), or None for other types."""
    path = Path(path)
    if re.search(r"_WHP[A-Z]+$", path.stem):
        return None
    text = read(path)
    if not isEligible(text):
        return None
    targets = [(v, path.with_name(f"{path.stem}{placeholderSuffix(v)}{path.suffix}")) for v in VARIANTS]
    states = {str(t): state(read(t), text) if t.exists() else "missing" for _, t in targets}
    targets = [(v, t) for v, t in targets if states[str(t)] in replace]
    if not targets:
        return [], 0, states
    try:
        data = yaml.load(text, Loader)  # nosec B506
        drop = unsupported(data)
        count = len(parts(data)[1]) - len(drop)
        for variant, target in targets:
            uids = [encode_solution_uid(generate_solution_id()) for _ in range(count)]
            new = mark(seedText(text, variant, drop, uids), path.name, text)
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
    return [str(t) for _, t in targets], len(drop), states


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path, help="Default logic files, or directories to search")
    existing = parser.add_mutually_exclusive_group()
    existing.add_argument("--update", action="store_true", help="replace copies whose Default file changed")
    existing.add_argument("--overwrite", action="store_true", help="replace files that exist, tuned ones included")
    parser.add_argument("--jobs", type=int, default=min(32, os.cpu_count() or 1))
    args = parser.parse_args()

    files = sorted({f for p in args.paths for f in (p.rglob("*.yaml") if p.is_dir() else [p])})
    replace = ("missing",) + ("stale",) * args.update
    if args.overwrite:
        replace = ("missing", "stale", "current", "tuned")
    written, eligible, kept = [], 0, {"stale": [], "tuned": []}
    with ProcessPoolExecutor(args.jobs) as pool:
        for path, result in zip(files, pool.map(seedFile, files, [replace] * len(files))):
            if result is None:
                continue
            eligible += 1
            written += map(Path, result[0])
            if result[1]:
                print(f"{path.name}: left out {result[1]} unsupported kernel(s) per variant")
            for target, was in result[2].items():
                if was in kept and target not in result[0]:
                    kept[was].append(target)
    for target in kept["tuned"]:
        print(f"kept, tuned or edited: {target}")
    for target in kept["stale"]:
        print(f"kept, but its Default file changed (see --update): {target}")
    # The processes draw their UIDs independently. Only the new files may change.
    owners = solutionUids(set(files) - set(written))
    for uid, paths in owners.items():
        if len(paths) > 1:
            print(f"kept, but SolutionUID {uid} is used {len(paths)} times: {', '.join(sorted(set(paths)))}")
    replaced = rewrite_colliding_solution_uids(written, reserved=owners)
    print(f"{eligible} Default files, {len(written)} files written, {replaced} colliding SolutionUIDs replaced")


if __name__ == "__main__":
    main()
