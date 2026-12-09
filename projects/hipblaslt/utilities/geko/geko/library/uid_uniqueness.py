# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Assign and retry SolutionUIDs for libraries built by one Geko run."""

from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path
from types import ModuleType
from typing import Protocol

logger = logging.getLogger("GEKO")


def _load_solution_id_gen() -> ModuleType:
    """Import the SolutionUID codec from the installed ``tensilelite`` package.

    A missing codec is an error: keeping a copied UID would produce a
    duplicate that only fails later, when the merged library is built.

    Args:
        None.

    Returns:
        The ``tensilelite.SolutionIdGen`` module.

    Raises:
        ImportError: If ``tensilelite`` is not installed.
    """
    try:
        from tensilelite import SolutionIdGen
    except ImportError as e:
        raise ImportError(
            "SolutionUID assignment needs the tensilelite package. Install it "
            f"from projects/hipblaslt/tensilelite. Error: {e}"
        ) from e
    return SolutionIdGen


def require_solution_id_gen() -> None:
    """Fail early when the SolutionUID codec cannot be imported.

    A tune calls this before its Tensile jobs, so a missing ``tensilelite``
    package is reported before hours of tuning rather than at the merge.

    Args:
        None.

    Returns:
        None.

    Raises:
        ImportError: If ``tensilelite`` is not installed.
    """
    _load_solution_id_gen()


def _load_uid_filler() -> ModuleType:
    """Import the logic-file SolutionUID filler from ``tensilelite``.

    Args:
        None.

    Returns:
        The ``tensilelite.TensileGenerateUID`` module.

    Raises:
        ImportError: If ``tensilelite`` cannot be imported.
    """
    try:
        from tensilelite import TensileGenerateUID
    except ImportError as e:
        raise ImportError(
            "Filling missing SolutionUIDs needs tensilelite. Bind the hipBLASLt "
            "checkout's with geko.utils.ensure_tensile_importable, as the geko CLI "
            f"does, or install it from projects/hipblaslt/tensilelite. Error: {e}"
        ) from e
    return TensileGenerateUID


_LOGIC_KEY = r"(?:^|[\s{{,])[\"']?{}[\"']?[ \t]*:"
_SOLUTION_INDEX_KEY = re.compile(_LOGIC_KEY.format("SolutionIndex"))
_SOLUTION_UID_KEY = re.compile(_LOGIC_KEY.format("SolutionUID"))


def _may_lack_solution_uids(text: str) -> bool:
    """Tell whether a logic file may hold a solution without a SolutionUID.

    A cheap count that needs no ``tensilelite``: a file with as many
    ``SolutionUID`` keys as ``SolutionIndex`` keys names every solution. A file
    it flags is checked exactly by TensileLite's scanner.

    Args:
        text: The logic file's text.

    Returns:
        True when the file has fewer ``SolutionUID`` keys than ``SolutionIndex`` keys.

    Raises:
        None.
    """
    return len(_SOLUTION_UID_KEY.findall(text)) < len(_SOLUTION_INDEX_KEY.findall(text))


def fill_missing_logic_uids(logic_dir: str | Path) -> dict[Path, int]:
    """Give every solution in a logic directory a SolutionUID before it is built.

    A library built from a solution without a UID draws one at build time, so
    its measurements name a solution no later step can find again. Each file
    that lacks a UID is first copied to ``<file>.bak`` (an existing backup is
    kept), then only the missing ``SolutionUID`` lines are added, unique
    across the directory. Each filled file is logged as a warning.

    ``tensilelite`` is imported only when a file may lack a UID; the geko CLI
    binds the hipBLASLt checkout's (see ``ensure_tensile_importable``).

    Args:
        logic_dir: Directory of logic YAML files, searched recursively.

    Returns:
        Number of UIDs added to each file that lacked one; empty when none did.

    Raises:
        ImportError: If a file may lack a UID and ``tensilelite`` cannot be imported.
        FileNotFoundError: If ``logic_dir`` does not exist.
        RuntimeError: If a unique SolutionUID cannot be drawn.
        OSError: If a file cannot be read, copied, or written.
    """
    logic_dir = Path(logic_dir)
    if not logic_dir.is_dir():
        raise FileNotFoundError(f"Logic directory not found: '{logic_dir}'")
    texts = {
        path: path.read_text(encoding="utf-8", errors="replace")
        for path in sorted(logic_dir.rglob("*.yaml"))
    }
    candidates = [path for path, text in texts.items() if _may_lack_solution_uids(text)]
    if not candidates:
        return {}
    filler = _load_uid_filler()
    missing = [
        path for path in candidates if filler.find_missing_uid_slots(texts[path].splitlines())
    ]
    if not missing:
        return {}
    for path in missing:
        backup = path.with_name(path.name + ".bak")
        if not backup.exists():
            shutil.copy2(path, backup)
    added = filler.fill_missing_solution_uids(missing, corpus=logic_dir)
    for path, count in added.items():
        logger.warning(
            f"'{path}': added {count} missing SolutionUIDs; the original is kept in "
            f"'{path.name}.bak'"
        )
    return added


class _SolutionLibrary(Protocol):
    """A library whose solutions are mutable dictionaries."""

    solutions: list[dict]


def assign_fresh_solution_uids(libraries: list[_SolutionLibrary]) -> int:
    """Give every solution a new UID before writing ``full_libs`` or ``final_libs``.

    The source UID is dropped, including a UID copied from an Origami solution.
    One draw is shared across the libraries so the written directory has no
    duplicate. ``TensileMergeLibrary`` still matches ``SolutionNameMin``: an
    existing Equality solution keeps its UID, and a new name keeps this one.

    Args:
        libraries: Libraries updated in place. Each solution dict loses
            ``SolutionUID`` and receives a new canonical value.

    Returns:
        Number of solutions assigned a new UID.

    Raises:
        ImportError: If ``tensilelite`` is not installed.
        RuntimeError: If a unique SolutionUID cannot be drawn.
        ValueError: If UID generation overflows the 40-bit timestamp.
    """
    solutions = [solution for library in libraries for solution in library.solutions]
    if not solutions:
        return 0
    solution_id_gen = _load_solution_id_gen()
    seen: set[str] = set()
    for solution in solutions:
        solution.pop("SolutionUID", None)
        solution_id_gen.claim_solution_uid(solution, seen)
    return len(solutions)


def fill_missing_solution_uids(libraries: list[_SolutionLibrary], source: str) -> int:
    """Give the solutions that lack a SolutionUID one, keeping the others.

    The solutions that have a UID claim theirs first, so a new UID never
    takes the value of a later solution. A missing UID is logged as a warning.

    Args:
        libraries: Libraries updated in place.
        source: What the libraries came from, for the warning.

    Returns:
        Number of solutions whose ``SolutionUID`` was added or changed.

    Raises:
        ImportError: If ``tensilelite`` is not installed.
        RuntimeError: If a unique SolutionUID cannot be drawn.
        ValueError: If UID generation overflows the 40-bit timestamp.
    """
    solutions = [solution for library in libraries for solution in library.solutions]
    stored = [solution for solution in solutions if solution.get("SolutionUID")]
    missing = [solution for solution in solutions if not solution.get("SolutionUID")]
    if not missing:
        return 0
    solution_id_gen = _load_solution_id_gen()
    seen: set[str] = set()
    changed = 0
    for solution in stored + missing:
        before = solution.get("SolutionUID")
        if solution_id_gen.claim_solution_uid(solution, seen) != before:
            changed += 1
    logger.warning(f"{source}: added SolutionUIDs to {len(missing)} solutions that had none")
    return changed


def claim_unique_solution_uids(libraries: list[_SolutionLibrary]) -> int:
    """Make SolutionUIDs unique across merged libraries, keeping unique ones.

    Solutions are visited in order. A non-zero UID not yet seen is kept, so the
    first copy of a shared UID keeps it. A missing, zero, malformed, or
    repeated UID gets a new value. One draw is shared across the libraries.

    Args:
        libraries: Libraries updated in place.

    Returns:
        Number of solutions whose ``SolutionUID`` changed.

    Raises:
        ImportError: If ``tensilelite`` is not installed.
        RuntimeError: If a unique SolutionUID cannot be drawn.
        ValueError: If UID generation overflows the 40-bit timestamp.
    """
    solutions = [solution for library in libraries for solution in library.solutions]
    if not solutions:
        return 0
    solution_id_gen = _load_solution_id_gen()
    seen: set[str] = set()
    changed = 0
    for solution in solutions:
        before = solution.get("SolutionUID")
        if solution_id_gen.claim_solution_uid(solution, seen) != before:
            changed += 1
    return changed
