# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Build one library from all variants of the winners, dropping the variants TensileLite rejects."""

from __future__ import annotations

import copy
import re
import shutil
from pathlib import Path
from typing import Callable, Sequence

from geko.library import Library, operations
from geko.optim.retime.variants import Variant, winner_index
from geko.utils import run_captured_command

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_SOLUTION_INDEX = re.compile(r"SolutionIndex:\s*(\d+)")
_REJECT_LINE = re.compile(r"^reject:\s*(.+)$", re.MULTILINE)


class RetimeBuildError(RuntimeError):
    """The variant library could not be built."""


def parse_tcl_rejection(output: str) -> tuple[int | None, str]:
    """Extract the rejected SolutionIndex and the reason from TensileCreateLibrary output."""
    text = _ANSI.sub("", output)
    indices = _SOLUTION_INDEX.findall(text)
    reasons = _REJECT_LINE.findall(text)
    reason = reasons[-1].strip() if reasons else "unknown"
    if not indices:
        return None, reason
    return int(indices[-1]), reason


def _tail(output: str, lines: int = 20) -> str:
    return "\n".join(_ANSI.sub("", output).splitlines()[-lines:])


def _find_rejected(variants: Sequence[Variant], index: int | None) -> Variant | None:
    if index is None:
        return None
    return next(
        (v for v in variants if v.index == index and not v.baseline and v.state is not None), None
    )


def build_variant_library(
    hipblaslt_path: str | Path,
    aux_builder: Callable[[], Library],
    variants: Sequence[Variant],
    work_dir: str | Path,
) -> Path:
    """Build the variant library, dropping the variants TensileCreateLibrary rejects.

    TensileCreateLibrary aborts on the first rejected solution, so each rejection costs one retry;
    ``aux_builder`` is called again each round and reassigns the solution indices.

    Raises:
        RetimeBuildError: If the failure is not a rejection of a non-baseline variant.
    """
    work_dir = Path(work_dir)
    logic_dir, lib_dir = work_dir / "logic", work_dir / "lib"
    output = ""
    for _ in range(len(variants) + 1):
        aux = aux_builder()
        aux.dump(logic_dir, name=aux.name)
        shutil.rmtree(lib_dir, ignore_errors=True)
        returncode, output = run_captured_command(
            operations.create_command(hipblaslt_path, logic_dir, lib_dir)
        )
        (work_dir / "tcl.log").write_text(output)
        if returncode == 0:
            return lib_dir
        index, reason = parse_tcl_rejection(output)
        rejected = _find_rejected(variants, index)
        if rejected is None:
            raise RetimeBuildError(f"TensileCreateLibrary failed:\n{_tail(output)}")
        rejected.state, rejected.index = None, -1
        rejected.reason = f"rejected by TensileLite: {reason}"
    raise RetimeBuildError(f"TensileCreateLibrary kept rejecting variants:\n{_tail(output)}")


def aux_library(
    lib: Library,
    groups: dict[int, list[Variant]],
    seed_groups: dict[str, list[Variant]] | None = None,
) -> Library:
    """Library with every kept variant of every grouped winner, baseline first, then of every seed group.

    Only sizes whose winner is in ``groups`` are kept, with 4-dim ExactLogic rows like the merged
    libraries; they point at the baseline, as seed groups have none. Reassigns ``Variant.index`` to
    the position in the new solution list.
    """
    data = copy.deepcopy(lib.data)
    solutions: list[dict] = []
    baseline_index: dict[int, int] = {}
    ordered = [(winner, groups[winner]) for winner in sorted(groups)]
    ordered += [(None, variants) for _, variants in sorted((seed_groups or {}).items())]
    for winner, variants in ordered:
        kept = [v for v in variants if v.state is not None]
        for variant in sorted(kept, key=lambda v: not v.baseline):
            variant.index = len(solutions)
            solutions.append(copy.deepcopy(variant.state))
            solutions[-1]["SolutionIndex"] = variant.index
            if variant.baseline:
                baseline_index[winner] = variant.index
    data["Solutions"] = solutions
    data["ExactLogic"] = [
        [list(size[0][:4]), [baseline_index[winner_index(size)], size[1][1]]]
        for size in lib.sizes
        if winner_index(size) in groups
    ]
    return Library(data, lib.name)
