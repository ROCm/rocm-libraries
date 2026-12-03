# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Rule R8 of the multi-arch RFC: `rocke.tiling` depends on `rocke.core` only.

Every import of a `rocke.*` module inside `python/rocke/tiling` must resolve into `rocke.core` or
`rocke.tiling` (and the CPU-only predictor `rocke.analysis.lds`). Third-party and standard-library
imports are not restricted. The modules in
`probes/` may also import the HIP runtime, `rocke.helpers.compile`, `rocke.helpers.spec`, and
`rocke.analysis`: a probe compiles and launches a kernel.

`KNOWN_VIOLATIONS` lists the imports that exist today. Remove entries. Never add entries. The test
fails when an import is not on the list, and when a listed import no longer exists.
"""

from __future__ import annotations

import ast
from pathlib import Path

TILING = Path(__file__).resolve().parents[2] / "python" / "rocke" / "tiling"

# `rocke.analysis.lds` is the public CPU-only LDS conflict predictor. It imports nothing outside
# itself, so tiling can use it as an oracle without a cycle.
ALLOWED = ("rocke.core", "rocke.tiling", "rocke.analysis.lds")
ALLOWED_IN_PROBES = ALLOWED + (
    "rocke.runtime",
    "rocke.helpers.compile",
    "rocke.helpers.spec",
    "rocke.analysis",
)

# (path relative to rocke/tiling, imported module). These two helpers have C++ twins
# (`cpp/helpers/mma_io.cpp`, `cpp/helpers/transforms.cpp`). They move to `rocke.core` together with
# the twins, when the C++ engine adopts the tiling layer.
KNOWN_VIOLATIONS = {
    ("emit.py", "rocke.helpers.mma_io"),
    ("fragments.py", "rocke.helpers.mma_io"),
    ("mma/driver.py", "rocke.helpers.mma_io"),
    ("tensor_transforms/emit.py", "rocke.helpers.magic_division"),
}


def _absolute(package: list[str], node: ast.AST) -> list[str]:
    """Absolute module names that one import statement refers to."""
    if isinstance(node, ast.Import):
        return [a.name for a in node.names]
    assert isinstance(node, ast.ImportFrom)
    if node.level:
        base = package[: len(package) - (node.level - 1)]
        mod = ".".join(base + ([node.module] if node.module else []))
    else:
        mod = node.module or ""
    return [mod]


def _is_allowed(module: str, allowed: tuple[str, ...]) -> bool:
    return any(module == a or module.startswith(a + ".") for a in allowed)


def _violations() -> set[tuple[str, str]]:
    found = set()
    for path in sorted(TILING.rglob("*.py")):
        rel = path.relative_to(TILING)
        package = ["rocke", "tiling"] + list(rel.parts[:-1])
        allowed = ALLOWED_IN_PROBES if rel.parts[0] == "probes" else ALLOWED
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            for module in _absolute(package, node):
                if module.split(".")[0] == "rocke" and not _is_allowed(module, allowed):
                    found.add((rel.as_posix(), module))
    return found


def test_tiling_imports_only_core():
    found = _violations()

    new = sorted(found - KNOWN_VIOLATIONS)
    assert not new, f"rocke.tiling imports outside rocke.core (rule R8): {new}"


def test_known_violations_are_still_present():
    found = _violations()

    gone = sorted(KNOWN_VIOLATIONS - found)
    assert (
        not gone
    ), f"remove these entries from KNOWN_VIOLATIONS, they no longer exist: {gone}"


def test_tiling_directory_exists_and_is_not_empty():
    assert (TILING / "__init__.py").is_file()
    assert len(list(TILING.rglob("*.py"))) > 40


def test_old_import_path_resolves_to_the_same_module_objects():
    """`rocke.helpers.tiling` is an alias for one release. Identity, not a copy."""
    import rocke.helpers.tiling as old
    import rocke.helpers.tiling.mma.plan as old_plan
    import rocke.tiling as new
    import rocke.tiling.mma.plan as new_plan

    assert old.TileMma is new.TileMma
    assert old_plan is new_plan
    assert old_plan.__spec__.name == "rocke.tiling.mma.plan"
