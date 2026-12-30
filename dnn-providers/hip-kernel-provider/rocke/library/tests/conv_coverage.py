# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The conv coverage map: which tests give which evidence for each shipped
convolution kernel, at which level, in which CTest entry and tier, on which
arches, and whether a CI job runs it.

Rows are what exists: each ``(arch, direction, algorithm, dtype)`` of the
instance catalogs ``dispatch/grouped_convolution_instances/<arch>_<dir>.json``
with its instance count, and, marked "not in a catalog", every other conv
family (the direct variants ``select_direct_kernel_builder`` builds and
:data:`~tests.conv_coverage_declarations.OTHER_FAMILIES`). Columns are the
evidence levels:

- L0 host logic (specs, validators, refusals, dispatch, IR golden);
- L1 host compile (the kernel builds, and compiles, for the row's arch);
- L2 device numeric per family; L3 device numeric per instance; L4 exhaustive.

Two sources fill a cell. The declarations
(``tests/conv_coverage_declarations.py``) say per test file what it covers;
the registration (CTest, as ``rocke.tests.ctest_listing`` lists it, with the
provider's category labels) says which entries and tiers run the file. The
records of real runs (``tests/_conv_kernel_records.py``) say what a run on a
machine actually built and launched. CI runs only the quick and standard
tiers, with a GPU only on the Linux gfx942 and Windows gfx110X runners.

From ``rocke/library``::

    python tests/conv_coverage.py report [--arch A] [--direction D] [--format md|json]
    python tests/conv_coverage.py holes
    python tests/conv_coverage.py which kernels/conv/direct_aot_jobs.py
    python tests/conv_coverage.py which direct_nongrouped
    python tests/conv_coverage.py evidence --records DIR [DIR ...]
    python tests/conv_coverage.py check [--base REF]

The registration comes from a configure-only listing of this source tree
(CMake and the monorepo's shared category parser; a few seconds), from an
installed tree (``--ctest-dir <install>/bin/hip_kernel_provider``) or from a
saved ``ctest --show-only=json-v1`` listing (``--listing``); ``--no-ctest``
leaves it out. Records come from any run with ``ROCKE_RUN_RECORDS_DIR`` set.

``check`` also reads the registration (unless ``--no-ctest``) to confirm that
every ``ctest:<entry>`` declaration names an entry that exists, and, with
``--base REF``, compares the holes and ``HOLE_FLOOR`` with the declarations at
``REF`` (``git show``): the floor may not rise, nor the holes grow. Without a
listable registration, a ``--base``, or git, that part is skipped and the
output says it was not compared.

A cell reads ``<state><tests>``: ``C`` a CI job runs the evidence for this
row's arch, ``S`` a standard entry selects it but no CI runner has the arch,
``X`` only the comprehensive tier selects it, ``U`` no entry selects it,
``?`` registration not listed; ``.`` no evidence. With records, ``+`` marks a
cell a recorded run proved on the row's arch, ``~`` one it may have proved (a
kernel whose builder makes several families), ``!`` one it contradicted.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import fnmatch
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

TESTS = Path(__file__).resolve().parent
LIBRARY = TESTS.parent
DECLARATIONS_FILE = "conv_coverage_declarations.py"
ROCKE = LIBRARY.parent
_PLATFORM_PYTHON = ROCKE / "platform" / "python"

if __name__ == "__main__":
    # ``python tests/conv_coverage.py`` puts tests/ first on sys.path, where
    # tests/dispatch would shadow the library's dispatch package (the same
    # order tests/conftest.py sets up for pytest).
    sys.path[:] = [
        str(LIBRARY),
        str(_PLATFORM_PYTHON),
        *(p for p in sys.path[1:] if Path(p or ".").resolve() != TESTS),
    ]

from tests.conv_coverage_declarations import (
    DECLARATIONS,
    FAMILY_BUILDERS,
    HELPER_ALGORITHMS,
    HOLE_FLOOR,
    HOLES,
    LEVELS,
    ORACLES,
    OTHER_FAMILIES,
    Covers,
    Hole,
)

__all__ = [
    "CATALOG_DIR",
    "Claim",
    "EntryRef",
    "Observation",
    "Row",
    "all_rows",
    "catalog_rows",
    "classify_kernel",
    "conv_test_files",
    "direct_vocabulary",
    "instances_launched",
    "main",
    "matrix",
    "ratchet_problems",
    "read_records",
    "records_dir",
]

CATALOG_DIR = LIBRARY / "dispatch" / "grouped_convolution_instances"
_DIRECT_VARIANTS = LIBRARY / "kernels" / "conv" / "direct_variants.py"
DIRECTIONS = ("fwd", "dgrad", "wgrad")
NUMERIC_LEVEL = 2
# The algorithm pattern that names every family a catalog ships.
CATALOG_FAMILIES = "catalog"
# The arch of each CI operating system's GPU runner (rocke.tests.lanes'
# PR_RUNNER_ARCHES); the build-tree entries run where there is no GPU.
CI_RUNNER_ARCH = {"linux": "gfx942", "windows": "gfx1100"}
_CI_TIERS = ("quick", "standard")
_TIER_ORDER = ("quick", "standard", "comprehensive")
_EXCLUDED_LABEL = "ex_gpu"
# A test file of the conv map: its name says so, or it imports conv code.
_CONV_NAME_TOKENS = ("conv", "convolution", "dgrad", "wgrad", "winograd")
_CONV_MODULE_PREFIXES = (
    "kernels.conv.",
    "kernels.common.conv",
    "kernels.common._conv",
    "builders.common.conv",
    "builders.common._conv",
    "dispatch.grouped_convolution",
    "dispatch.conv",
    "benchmarks.common.grouped_conv",
    "benchmarks.common.direct_kernel_sweep",
    "tests._direct_nchw_numeric",
)
# The implicit-GEMM builders and the direction each builds.
_IMPLICIT_GEMM_BUILDERS = {
    "conv_implicit_gemm": "fwd",
    "conv_implicit_gemm_dgrad": "dgrad",
    "conv_implicit_gemm_wgrad": "wgrad",
    "conv_implicit_gemm_wgrad_two_stage": "wgrad",
}


# ---------------------------------------------------------------------------
# What exists
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    """One row of the map. A catalog row has its ``arch``, ``dtype`` and
    instance count; a family no catalog ships has ``arch == dtype == ""``."""

    arch: str
    direction: str
    algorithm: str
    dtype: str
    instances: int = 0
    catalog: str = ""

    @property
    def in_catalog(self) -> bool:
        return bool(self.catalog)

    @property
    def kind(self) -> str:
        if self.in_catalog:
            return "catalog"
        return "helper" if self.algorithm in HELPER_ALGORITHMS else "family"


def _record_dtype(record: Mapping) -> str:
    dtype = record.get("dtype", "")
    return dtype[0] if isinstance(dtype, list) else dtype


def catalog_rows(directory: Path = CATALOG_DIR) -> list[Row]:
    """The rows of every instance catalog in ``directory``, read straight from
    the JSON (each record's ``algorithm`` and ``dtype``)."""
    counts: Counter[tuple[str, str, str, str, str]] = Counter()
    for path in sorted(directory.glob("*_*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        for record in doc["instances"]:
            key = (
                doc["arch"],
                doc["direction"],
                record["algorithm"],
                _record_dtype(record),
                path.stem,
            )
            counts[key] += 1
    return [
        Row(arch, direction, algorithm, dtype, count, catalog)
        for (arch, direction, algorithm, dtype, catalog), count in sorted(
            counts.items()
        )
    ]


def direct_vocabulary(
    source: Path = _DIRECT_VARIANTS,
) -> tuple[frozenset[str], dict[str, tuple[str, ...]]]:
    """The direct variants ``select_direct_kernel_builder`` builds, and each
    builder (``<module>:<function>``) to the variants it builds, read from the
    source (its ``builders`` table), so a new variant joins the map unasked."""
    tree = ast.parse(source.read_text(encoding="utf-8"))
    constants = {
        node.targets[0].id: node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    }
    [function] = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "select_direct_kernel_builder"
    ]
    modules: dict[str, str] = {}
    functions: dict[str, str] = {}
    table: ast.Dict | None = None
    for node in ast.walk(function):
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                local = alias.asname or alias.name
                if node.module == "kernels.common":
                    modules[local] = alias.name
                else:
                    stem = node.module.rsplit(".", 1)[-1]
                    functions[local] = f"{stem}:{alias.name}"
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Dict)
            and any(
                isinstance(t, ast.Name) and t.id == "builders" for t in node.targets
            )
        ):
            table = node.value
    if table is None:
        raise ValueError(
            f"direct_vocabulary failed - {source}: select_direct_kernel_builder "
            "has no `builders` table, expected one mapping each variant to its builder"
        )
    by_builder: dict[str, list[str]] = defaultdict(list)
    for key, value in zip(table.keys, table.values):
        if isinstance(key, ast.Constant):
            variant = key.value
        elif isinstance(key, ast.Name) and key.id in constants:
            variant = constants[key.id]
        else:
            raise ValueError(
                f"direct_vocabulary failed - a key at line {key.lineno} of {source} "
                "is no string or module constant"
            )
        if isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name):
            builder = f"{modules.get(value.value.id, value.value.id)}:{value.attr}"
        elif isinstance(value, ast.Name):
            builder = functions.get(value.id, value.id)
        else:
            builder = ""
        by_builder[builder].append(variant)
    variants = frozenset(v for vs in by_builder.values() for v in vs)
    return variants, {b: tuple(vs) for b, vs in by_builder.items()}


def algorithm_direction(algorithm: str) -> str:
    """The direction a family name says; ``implicit_gemm`` names none."""
    if algorithm in OTHER_FAMILIES:
        return OTHER_FAMILIES[algorithm]
    for direction in ("wgrad", "dgrad"):
        if direction in algorithm:
            return direction
    return "fwd"


def all_rows(
    catalog: Sequence[Row] | None = None, variants: Iterable[str] | None = None
) -> list[Row]:
    """The catalog rows, then one row per family no catalog ships."""
    catalog = list(catalog_rows() if catalog is None else catalog)
    variants = direct_vocabulary()[0] if variants is None else variants
    shipped = {(r.direction, r.algorithm) for r in catalog}
    others = {(algorithm_direction(a), a) for a in [*variants, *OTHER_FAMILIES]}
    return catalog + [
        Row("", direction, algorithm, "")
        for direction, algorithm in sorted(others - shipped)
    ]


def vocabulary(rows: Iterable[Row]) -> frozenset[str]:
    return frozenset(row.algorithm for row in rows)


# ---------------------------------------------------------------------------
# What is declared
# ---------------------------------------------------------------------------


def conv_test_files(tests: Path = TESTS) -> list[str]:
    """The conv test files under ``tests``, relative to it: a ``test_*.py``
    whose name has a conv token, or that imports conv code (a line-start
    ``import``/``from``, function-level ones included)."""
    found = []
    for path in sorted(tests.rglob("test_*.py")):
        tokens = path.stem.split("_")
        if any(token in _CONV_NAME_TOKENS for token in tokens) or _imports_conv(
            path.read_text(encoding="utf-8")
        ):
            found.append(path.relative_to(tests).as_posix())
    return found


def _imports_conv(source: str) -> bool:
    """Whether a line-start ``import``/``from`` names a conv module: one of
    :data:`_CONV_MODULE_PREFIXES`, or a benchmark or test helper module with a
    conv token in any part of its name (``benchmarks.common.conv_blocks.stats``,
    ``tests._direct_conv_numeric``)."""
    for line in source.splitlines():
        words = line.replace(",", " ").split()
        if len(words) < 2 or words[0] not in ("import", "from"):
            continue
        modules = [words[1]]
        if words[0] == "from" and len(words) > 3 and words[2] == "import":
            modules += [
                f"{words[1]}.{name}" for name in words[3:] if name.isidentifier()
            ]
        for module in modules:
            if (module + ".").startswith(_CONV_MODULE_PREFIXES):
                return True
            tokens = module.replace(".", "_").split("_")
            if module.startswith(("benchmarks.", "tests.")) and set(tokens) & set(
                _CONV_NAME_TOKENS
            ):
                return True
    return False


def _words(text: str) -> tuple[str, ...]:
    return tuple(text.split())


@dataclass(frozen=True)
class Claim:
    """One declaration resolved against the test files it names."""

    covers: Covers
    files: tuple[str, ...]

    def covers_row(self, row: Row) -> bool:
        c = self.covers
        if c.algorithms == "-":
            return False
        if c.directions != "*" and row.direction not in _words(c.directions):
            return False
        if not any(_family_matches(row, p) for p in _words(c.algorithms)):
            return False
        if row.dtype and c.dtypes != "*" and row.dtype not in _words(c.dtypes):
            return False
        return not row.arch or c.arches == "*" or row.arch in _words(c.arches)


def _family_matches(row: Row, pattern: str) -> bool:
    """Whether ``row``'s family matches a declared pattern; ``catalog`` is
    every family a catalog ships."""
    if pattern == CATALOG_FAMILIES:
        return row.in_catalog
    return fnmatch.fnmatchcase(row.algorithm, pattern)


def resolve_claims(declarations: Iterable[Covers], files: Sequence[str]) -> list[Claim]:
    """Each declaration with the test files its ``tests`` pattern matches (a
    ``ctest:`` declaration names an entry, not a file)."""
    claims = []
    for covers in declarations:
        if covers.tests.startswith("ctest:"):
            claims.append(Claim(covers, ()))
        else:
            matched = tuple(f for f in files if fnmatch.fnmatchcase(f, covers.tests))
            claims.append(Claim(covers, matched))
    return claims


def _numeric_claim_for(claims: Iterable[Claim], row: Row) -> bool:
    return any(c.covers.level >= NUMERIC_LEVEL and c.covers_row(row) for c in claims)


def ratchet_problems(
    rows: Sequence[Row],
    files: Sequence[str],
    declarations: Sequence[Covers],
    holes: Sequence[Hole],
    floor: int,
    registered: Collection[str] | None = None,
) -> list[str]:
    """What the committed map gets wrong, one sentence each; empty when it
    holds. Every conv test file is declared; every declaration names a file
    (a ``ctest:`` one an entry of ``registered``, when that is given: the
    ``ctest:<entry>`` keys of a registration), known families, directions, a
    level and an oracle; every catalog
    ``(arch, direction, algorithm)`` has numeric (L2 or higher) evidence
    declared on its arch or a hole; every hole is still open; and the holes
    number exactly ``floor``, which may only go down."""
    problems = []
    claims = resolve_claims(declarations, files)
    known = vocabulary(rows)
    declared = {f for c in claims for f in c.files}
    for f in files:
        if f not in declared:
            problems.append(
                f"{f} is a conv test file with no declaration: add one line for it "
                "to DECLARATIONS in tests/conv_coverage_declarations.py"
            )
    for claim in claims:
        c = claim.covers
        where = f"declaration {c.tests!r}"
        if not claim.files and not c.tests.startswith("ctest:"):
            problems.append(f"{where} matches no conv test file: remove or fix it")
        if registered is not None and c.tests.startswith("ctest:"):
            if c.tests not in registered:
                near = difflib.get_close_matches(c.tests, sorted(registered), n=1)
                hint = f" (did you mean {near[0]!r}?)" if near else ""
                problems.append(
                    f"{where} names no registered CTest entry{hint}: fix the name "
                    "or remove it"
                )
        if c.level not in LEVELS:
            problems.append(f"{where} has level {c.level}, expected one of {LEVELS}")
        if c.oracle not in ORACLES:
            problems.append(
                f"{where} has oracle {c.oracle!r}, expected one of {sorted(ORACLES)}"
            )
        if c.directions not in ("*", "-") and not set(_words(c.directions)) <= set(
            DIRECTIONS
        ):
            problems.append(
                f"{where} has directions {c.directions!r}, expected {DIRECTIONS}"
            )
        if c.algorithms != "-":
            for pattern in _words(c.algorithms):
                if pattern != CATALOG_FAMILIES and not any(
                    fnmatch.fnmatchcase(a, pattern) for a in known
                ):
                    problems.append(
                        f"{where} names {pattern!r}, which matches no conv family"
                    )
    catalog_keys = sorted(
        {(r.arch, r.direction, r.algorithm) for r in rows if r.in_catalog}
    )
    hole_keys = [(h.arch, h.direction, h.algorithm) for h in holes]
    for key, count in Counter(hole_keys).items():
        if count > 1:
            problems.append(f"hole {key} is listed {count} times")
    for key in catalog_keys:
        covered = any(
            _numeric_claim_for(claims, row)
            for row in rows
            if (row.arch, row.direction, row.algorithm) == key
        )
        if not covered and key not in hole_keys:
            problems.append(
                f"{'/'.join(key)} ships in a catalog with no numeric evidence declared "
                "on its arch and no hole: declare the test that launches it, or add a "
                "commented Hole (and raise HOLE_FLOOR in review)"
            )
        if covered and key in hole_keys:
            problems.append(
                f"hole {'/'.join(key)} is closed (a declaration covers it): remove "
                "the hole and lower HOLE_FLOOR"
            )
    for key in hole_keys:
        if key not in catalog_keys:
            problems.append(f"hole {'/'.join(key)} names no catalog row: remove it")
    if len(holes) != floor:
        direction = "lower" if len(holes) < floor else "a new hole needs review: raise"
        problems.append(
            f"{len(holes)} holes against HOLE_FLOOR = {floor}: {direction} HOLE_FLOOR "
            f"to {len(holes)}"
        )
    return problems


def declared_ratchet(source: str) -> tuple[int, int] | None:
    """``(number of holes, HOLE_FLOOR)`` read from the text of a declarations
    file; None when it has no literal ``HOLES`` tuple or ``HOLE_FLOOR`` int."""
    holes = floor = None
    for node in ast.parse(source).body:
        if not (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            continue
        name, value = node.targets[0].id, node.value
        if name == "HOLES" and isinstance(value, (ast.Tuple, ast.List)):
            holes = len(value.elts)
        if name == "HOLE_FLOOR" and isinstance(value, ast.Constant):
            floor = value.value
    return (holes, floor) if holes is not None and isinstance(floor, int) else None


def base_problems(holes: int, floor: int, base_source: str, base: str) -> list[str]:
    """What the working tree's ``holes`` and ``floor`` get wrong against the
    declarations text at ``base``: the floor and the hole count only go down.
    Empty when the base text has neither to compare."""
    before = declared_ratchet(base_source)
    if before is None:
        return []
    problems = []
    if floor > before[1]:
        problems.append(
            f"HOLE_FLOOR is {floor}, above {before[1]} at {base}: the floor only "
            "goes down; declare the test that launches the family instead"
        )
    if holes > before[0]:
        problems.append(
            f"{holes} holes, more than the {before[0]} at {base}: holes are only "
            "closed, not added; declare the test that launches the family instead"
        )
    return problems


def declarations_at(base: str) -> str | None:
    """The text of ``tests/conv_coverage_declarations.py`` at git ref ``base``;
    None when there is no git, no such ref or no such file there."""
    try:
        return subprocess.run(
            ["git", "-C", str(TESTS), "show", f"{base}:./{DECLARATIONS_FILE}"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


# ---------------------------------------------------------------------------
# Registration: which entries run each test file
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EntryRef:
    """One CTest entry that selects a test file, on one operating system."""

    name: str
    os: str
    tree: str  # "installed" or "build"
    tier: str  # the lowest tier label, "" for none
    ci: bool  # a CI job runs it (a CI tier, not excluded)
    gpu: bool  # it runs on a GPU runner with the GPU lock
    markers: str = ""  # its pytest -m expression

    def runs_level(self, level: int) -> bool:
        """Whether the entry runs tests of evidence ``level``: only an entry
        that selects the ``exhaustive`` marker runs L4, and one that requires
        it (``exhaustive``, ``gpu and exhaustive``; no ``or``) runs nothing
        below it."""
        words = self.markers.replace("(", " ").replace(")", " ").split()
        excludes = any(
            words[i : i + 2] == ["not", "exhaustive"] for i in range(len(words))
        )
        if level == 4:
            return "exhaustive" in words and not excludes
        requires = "exhaustive" in words and not excludes and "or" not in words
        return not requires

    @property
    def device_arch(self) -> str:
        """The arch of the GPU this entry's CI job runs on, or ""."""
        return CI_RUNNER_ARCH[self.os] if self.ci and self.gpu else ""


Registration = dict[str, list[EntryRef]]


def entry_refs(
    entries: Iterable[Mapping],
    labels: Mapping[str, set[str]],
    layout,
    base: str,
    os_name: str,
    tree: str,
) -> Registration:
    """The test files (relative to rocke/) each listed entry selects, read with
    ``rocke.tests.entry_selection`` as the pending-lanes audit reads them."""
    from rocke.tests.ctest_listing import GPU_LABEL, GPU_RESOURCE_LOCK
    from rocke.tests.entry_selection import (
        arguments_after_interpreter,
        pytest_selection,
        selected_test_files,
    )

    found: Registration = defaultdict(list)
    rocke = ROCKE.resolve()
    for entry in entries:
        properties = {p["name"]: p["value"] for p in entry.get("properties", [])}
        names = set(properties.get("LABELS", ())) | labels.get(entry["name"], set())
        tier = next((t for t in _TIER_ORDER if t in names), "")
        ci = bool(names & set(_CI_TIERS)) and _EXCLUDED_LABEL not in names
        gpu = tree == "installed" and (
            GPU_RESOURCE_LOCK in properties.get("RESOURCE_LOCK", ())
            or GPU_LABEL in names
        )
        # CTest lists no command for a program not built yet (the C++ host
        # tests of a configure-only listing); they select no test file.
        arguments = arguments_after_interpreter(list(entry.get("command", [])))
        markers = pytest_selection(arguments).marker_expression or ""
        ref = EntryRef(entry["name"], os_name, tree, tier, ci, gpu, markers)
        found[f"ctest:{entry['name']}"].append(ref)
        if "command" not in entry:
            continue
        files = selected_test_files(arguments, layout, base)
        if ref.runs_level(4):
            # entry_selection reads module marks only, so it drops a file
            # whose exhaustive marks sit on single tests: list it unfiltered.
            files |= selected_test_files(_without_markers(arguments), layout, base)
        for path in files:
            if rocke in path.parents:
                found[path.relative_to(rocke).as_posix()].append(ref)
    return found


def _without_markers(arguments: list[str]) -> list[str]:
    """``arguments`` without their ``-m`` expressions."""
    kept: list[str] = []
    skip = False
    for argument in arguments:
        if skip:
            skip = False
        elif argument == "-m":
            skip = True
        else:
            kept.append(argument)
    return kept


class _InstalledLayout:
    """An installed tree's command paths (``tests/<rocke-relative path>``)
    mapped back to this source tree."""

    def source_of(self, path: str) -> Path | None:
        relative = path.removeprefix("./").removeprefix("tests/")
        return ROCKE / relative if (ROCKE / relative).exists() else None

    def test_files_under(self, directory: str) -> dict[str, Path]:
        root = self.source_of(directory)
        if root is None:
            return {}
        return {
            f"{directory}/{f.relative_to(root).as_posix()}": f
            for f in root.rglob("test_*.py")
        }


def _merge(into: Registration, more: Registration) -> None:
    for path, refs in more.items():
        into.setdefault(path, []).extend(refs)


def configured_registration(scratch: Path) -> Registration:
    """Linux's and Windows' registration, configured from this source tree
    (nothing built) as ``platform/tests/tools/test_quick_tier.py`` does, and
    labelled with the provider categories."""
    from rocke.tests.ctest_listing import (
        PROVIDER_CTEST_SUBDIR,
        configure_installed_ctest,
        list_ctest_entries,
        list_installed_ctest_entries,
    )
    from rocke.tests.entry_selection import InstallLayout, SourceLayout
    from rocke.tests.provider_categories import provider_category_labels

    registration: Registration = {}
    for os_name, arguments in (("linux", ()), ("windows", ("-DWIN32=ON",))):
        where = scratch / os_name
        where.mkdir()
        build, ctest_dir = configure_installed_ctest(
            where,
            f"-DROCKE_INSTALL_PROVIDER_CTEST_SUBDIR={PROVIDER_CTEST_SUBDIR}",
            *arguments,
        )
        installed = list_installed_ctest_entries(ctest_dir, where)
        build_tree = list_ctest_entries(build)
        names = [e["name"] for e in [*installed, *build_tree]]
        labels = provider_category_labels(names, where)
        _merge(
            registration,
            entry_refs(
                installed,
                labels,
                InstallLayout.of_build_tree(build),
                f"bin/{PROVIDER_CTEST_SUBDIR}/",
                os_name,
                "installed",
            ),
        )
        _merge(
            registration,
            entry_refs(build_tree, labels, SourceLayout(), "", os_name, "build"),
        )
    return registration


def listed_registration(entries: list[dict], os_name: str) -> Registration:
    """The registration of an installed tree's listing (its labels already
    carry the provider categories)."""
    return dict(entry_refs(entries, {}, _InstalledLayout(), "", os_name, "installed"))


def load_registration(arguments: argparse.Namespace) -> Registration | None:
    """The registration the command line asks for; None when it is left out
    or cannot be listed here (the reason goes to stderr)."""
    if arguments.no_ctest:
        return None
    os_name = "windows" if sys.platform == "win32" else "linux"
    try:
        if arguments.listing:
            listing = json.loads(Path(arguments.listing).read_text(encoding="utf-8"))
            return listed_registration(listing["tests"], os_name)
        with tempfile.TemporaryDirectory() as scratch:
            if arguments.ctest_dir:
                from rocke.tests.ctest_listing import list_installed_ctest_entries

                entries = list_installed_ctest_entries(
                    Path(arguments.ctest_dir), Path(scratch)
                )
                return listed_registration(entries, os_name)
            return configured_registration(Path(scratch))
    except BaseException as error:  # pytest.skip raises a BaseException
        if isinstance(error, KeyboardInterrupt):
            raise
        print(f"conv_coverage: registration not listed ({error})", file=sys.stderr)
        return None


def _tests_path(test_file: str) -> str:
    """A ``library/tests``-relative test file's path relative to rocke/."""
    return f"library/tests/{test_file}"


# ---------------------------------------------------------------------------
# What runs observed: the kernel records
# ---------------------------------------------------------------------------


def classify_kernel(
    info: Mapping[str, str],
    builders: Mapping[str, tuple[str, ...]],
    families: frozenset[str] = frozenset(),
) -> tuple[tuple[str, str], ...]:
    """The ``(direction, algorithm)`` a recorded kernel may be: one pair when
    its record places it (its identity, the direct variant it was built as, or
    a builder that builds one family), several when its builder builds several
    families and nothing else says which, none for a kernel that is not conv.
    A recorded ``variant`` counts only when it is one of ``families``."""
    algorithm = info.get("algorithm", "")
    if not algorithm and info.get("variant") in families:
        algorithm = info["variant"]
    direction = (
        info.get("direction", "").removeprefix("direct_").removesuffix("_helper")
    )
    builder = info.get("builder", "").rsplit("/", 1)[-1]
    stem = builder.split(":", 1)[0]
    if algorithm == "implicit_gemm" or (
        not algorithm and stem in _IMPLICIT_GEMM_BUILDERS
    ):
        direction = direction or _IMPLICIT_GEMM_BUILDERS.get(stem, "")
        return ((direction, "implicit_gemm"),) if direction else ()
    if algorithm:
        return ((direction or algorithm_direction(algorithm), algorithm),)
    if stem in FAMILY_BUILDERS:
        algorithm = FAMILY_BUILDERS[stem]
        return ((algorithm_direction(algorithm), algorithm),)
    return tuple((algorithm_direction(v), v) for v in builders.get(builder, ()))


@dataclass
class Observation:
    """What the recorded runs of one platform proved."""

    os: str
    host: str
    arch: str
    commits: set[str] = field(default_factory=set)
    # test file (rocke-relative) -> outcome -> count
    outcomes: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    # test file -> {(direction, algorithm, dtype, arch)} launched by passing tests
    launched: dict[str, set] = field(default_factory=lambda: defaultdict(set))
    # test file -> {(direction, algorithm, dtype, arch)} built by passing tests
    built: dict[str, set] = field(default_factory=lambda: defaultdict(set))
    # catalog-normalized instance labels launched by passing tests -> test files
    instances: dict[str, set] = field(default_factory=lambda: defaultdict(set))
    # test file -> {(direction, algorithm)} one of which a launched kernel was,
    # when its builder builds several families and its record says no more
    maybe_launched: dict[str, set] = field(default_factory=lambda: defaultdict(set))
    unplaced_launches: int = 0
    # test file -> launches of kernels no record built (compiled in a process
    # the recorder does not run in, such as a spawned compile pool)
    unknown_launches: Counter = field(default_factory=Counter)

    @property
    def key(self) -> str:
        return f"{self.arch} {self.os} {self.host}"


def _rocke_relative(test: str) -> str:
    file = test.split("::", 1)[0]
    parts = Path(file).parts
    for index in range(len(parts) - 1, 0, -1):
        if parts[index - 1 : index + 1] == ("library", "tests"):
            return "/".join(parts[index - 1 :])
    return file


def normalized_label(label: str) -> str:
    """An instance label without its LLVM flavor: one kernel lowered for a
    different flavor is the same catalog instance."""
    head, _, flavor = label.rpartition("-")
    return head if flavor.startswith("llvm") else label


def _record_lines(path: Path) -> list[dict]:
    """The lines of one records file; a last line without its newline (its
    process ended while writing it) is left out."""
    complete = path.read_text(encoding="utf-8").split("\n")[:-1]
    return [json.loads(line) for line in complete if line.strip()]


def records_dir(directory: Path) -> Path:
    """The run records of ``directory``: itself, or the ``records`` folder of
    a ``tests/conv_check.py`` run folder."""
    from tests._conv_kernel_records import KERNEL_RECORDS_SUBDIR

    directory = Path(directory)
    nested = directory / "records"
    if (
        not (directory / KERNEL_RECORDS_SUBDIR).is_dir()
        and (nested / KERNEL_RECORDS_SUBDIR).is_dir()
    ):
        return nested
    return directory


def read_records(
    directories: Iterable[Path],
    builders: Mapping[str, tuple[str, ...]],
    families: frozenset[str],
) -> list[Observation]:
    """The observations of the runs recorded in ``directories`` (each a
    ``ROCKE_RUN_RECORDS_DIR`` or a ``conv_check.py`` run folder), one per platform (device arch, OS, host);
    ``builders`` and ``families`` place each kernel (:func:`classify_kernel`)."""
    from tests._conv_kernel_records import KERNEL_RECORDS_SUBDIR

    platforms: dict[tuple[str, str, str], Observation] = {}
    for directory in directories:
        files = sorted((records_dir(directory) / KERNEL_RECORDS_SUBDIR).glob("*.jsonl"))
        if not files:
            raise ValueError(
                f"read_records failed - {directory} has no {KERNEL_RECORDS_SUBDIR}/"
                "*.jsonl, expected the ROCKE_RUN_RECORDS_DIR of a run"
            )
        lines = []
        for index, path in enumerate(files):
            lines.extend({**line, "_file": index} for line in _record_lines(path))
        # Kernel names are not unique (one config built for two arches, two
        # instances that differ in a knob the name leaves out), so a launch
        # is placed by what its own test built, else its own process.
        built = {}
        for line in lines:
            if line["e"] == "built":
                built[line["k"]] = line
                built[(line["_file"], line["k"])] = line
                built[(line["_file"], line["t"], line["k"])] = line
        # A process writes its header first; forked children write their own.
        process = {}
        outcome: dict[str, str] = {}
        for line in lines:
            if line["e"] == "outcome":
                outcome[line["t"]] = line["r"]
        device = next((l["arch"] for l in lines if l["e"] == "launched"), "") or "none"
        for line in lines:
            if line["e"] == "process":
                process = line
                key = (device, line["os"], line["host"])
                if key not in platforms:
                    platforms[key] = Observation(line["os"], line["host"], device)
                platforms[key].commits.add(line["commit"])
                continue
            if not process or not line.get("t"):
                continue
            seen = platforms[(device, process["os"], process["host"])]
            test = _rocke_relative(line["t"])
            if line["e"] == "outcome":
                seen.outcomes[test][line["r"]] += 1
                continue
            if outcome.get(line["t"]) != "passed":
                continue
            info = line
            if line["e"] == "launched":
                info = built.get(
                    (line["_file"], line["t"], line["k"]),
                    built.get((line["_file"], line["k"]), built.get(line["k"], {})),
                )
            if line["e"] not in ("launched", "built"):
                continue
            if not info:
                seen.unknown_launches[test] += 1
                continue
            placed = classify_kernel(info, builders, families)
            if len(placed) != 1:
                if line["e"] == "launched" and placed:
                    seen.unplaced_launches += 1
                    seen.maybe_launched[test].update(placed)
                continue
            arch = line.get("arch") if line["e"] == "launched" else info.get("arch", "")
            fact = (*placed[0], info.get("dtype", ""), arch or "")
            (seen.launched if line["e"] == "launched" else seen.built)[test].add(fact)
            if line["e"] == "launched" and info.get("identity"):
                seen.instances[normalized_label(info["identity"])].add(test)
    return list(platforms.values())


def catalog_instance_labels() -> dict[Row, set[str]]:
    """Each catalog row's instance labels (flavor-normalized), from the
    dispatcher's own loader."""
    from dispatch.grouped_convolution import load_instance_list

    labels: dict[tuple, set[str]] = defaultdict(set)
    for path in sorted(CATALOG_DIR.glob("*_*.json")):
        listed = load_instance_list(path)
        for identity in listed.identities:
            key = (
                listed.arch,
                listed.direction,
                identity.algorithm,
                identity.dtype_a,
                path.stem,
            )
            labels[key].add(normalized_label(identity.label()))
    return {
        Row(arch, d, a, t, len(v), c): v for (arch, d, a, t, c), v in labels.items()
    }


def _matches(fact: tuple, row: Row) -> bool:
    direction, algorithm, dtype, arch = fact
    return (
        direction == row.direction
        and algorithm == row.algorithm
        and (not row.dtype or dtype == row.dtype)
        and (not row.arch or arch == row.arch)
    )


def contradictions(
    observation: Observation,
    claims: Sequence[Claim],
    families: Iterable[tuple[str, str]] = (),
    shipped: Iterable[tuple[str, str, str]] = (),
) -> list[str]:
    """Where a recorded run disagrees with the declarations on its arch: a
    file declaring numeric evidence there none of whose tests passed (all
    skipped, say); a family of ``families`` (``(direction, algorithm)``) a
    numeric claim names whose file passed there but did not launch it, or
    any family of the claim when ``families`` is empty; and a family a passing
    test launched that its file does not declare at L2 or higher.
    ``shipped`` holds the ``(arch, direction, algorithm)`` a catalog ships,
    which a ``catalog`` declaration covers."""
    found = []
    arch = observation.arch
    shipped = set(shipped)

    def row(direction: str, algorithm: str, dtype: str = "") -> Row:
        catalog = CATALOG_FAMILIES if (arch, direction, algorithm) in shipped else ""
        return Row(arch, direction, algorithm, dtype, catalog=catalog)

    by_file: dict[str, list[Claim]] = defaultdict(list)
    for claim in claims:
        for f in claim.files:
            by_file[_tests_path(f)].append(claim)
    for test, outcomes in sorted(observation.outcomes.items()):
        if not outcomes.get("passed"):
            here = [
                c.covers
                for c in by_file.get(test, ())
                if c.covers.level >= NUMERIC_LEVEL and arch in _words(c.covers.arches)
            ]
            if here:
                found.append(
                    f"{test}: declares L{here[0].level} {here[0].algorithms} on "
                    f"{arch}, but no test of it passed here ({dict(outcomes)})"
                )
            continue
        launched = {f for f in observation.launched.get(test, ()) if f[3] == arch}
        ran = {(d, a) for d, a, _, _ in launched} | observation.maybe_launched.get(
            test, set()
        )
        for claim in by_file.get(test, ()):
            c = claim.covers
            if c.level < NUMERIC_LEVEL or c.algorithms == "-":
                continue
            if c.arches != "*" and arch not in _words(c.arches):
                continue
            named = [(d, a) for d, a in families if claim.covers_row(row(d, a))]
            if named:
                missing = sorted(f"{d}/{a}" for d, a in named if (d, a) not in ran)
            elif not any(claim.covers_row(row(d, a)) for d, a in ran):
                missing = [c.algorithms]
            else:
                missing = []
            unknown = observation.unknown_launches.get(test, 0)
            if missing and unknown:
                found.append(
                    f"{test}: declares L{c.level} {', '.join(missing)} on {arch}, "
                    "but cannot tell whether it launched it "
                    f"({unknown} of its launches name kernels no record "
                    "built: compiled in another process)"
                )
            elif missing:
                found.append(
                    f"{test}: declares L{c.level} {', '.join(missing)} on {arch}, "
                    f"but its passing tests did not launch it ({dict(outcomes)})"
                )
        numeric = [c for c in by_file.get(test, ()) if c.covers.level >= NUMERIC_LEVEL]
        undeclared = sorted(
            {
                f"{d}/{a}"
                for d, a, t, _ in launched
                if not any(c.covers_row(row(d, a, t)) for c in numeric)
            }
        )
        if undeclared:
            found.append(
                f"{test}: launched {', '.join(undeclared)} on {arch}, which it does "
                "not declare at L2 or higher"
            )
    return found


# ---------------------------------------------------------------------------
# The matrix
# ---------------------------------------------------------------------------


@dataclass
class Cell:
    """The evidence for one row at one level."""

    tests: list[str] = field(default_factory=list)
    entries: set[str] = field(default_factory=set)
    state: str = "."  # C, S, X, U, ? or "."
    arches: set[str] = field(default_factory=set)
    observed: str = ""  # "+", "~", "!" or "" (:func:`_fold`)

    def text(self) -> str:
        if self.state == ".":
            return "." + self.observed
        return f"{self.state}{len(self.tests)}{self.observed}"


def _cell_state(
    claim: Claim, row: Row, registration: Registration | None
) -> tuple[str, set[str]]:
    """How the evidence of ``claim`` for ``row`` is run, and by which entries."""
    if registration is None:
        return "?", set()
    paths = (
        [claim.covers.tests]
        if claim.covers.tests.startswith("ctest:")
        else [_tests_path(f) for f in claim.files]
    )
    refs = [
        r
        for path in paths
        for r in registration.get(path, [])
        if r.runs_level(claim.covers.level)
    ]
    if not refs:
        return "U", set()
    names = {r.name for r in refs}
    if claim.covers.level >= NUMERIC_LEVEL:
        arches = {row.arch} if row.arch else set(_words(claim.covers.arches))
        if any(r.device_arch and r.device_arch in arches for r in refs):
            return "C", names
    elif any(r.ci for r in refs):
        return "C", names
    if any(r.tier in _CI_TIERS for r in refs):
        return "S", names
    return "X", names


_STATE_RANK = {s: i for i, s in enumerate(["C", "S", "X", "U", "?", "."])}


def matrix(
    rows: Sequence[Row],
    claims: Sequence[Claim],
    registration: Registration | None,
    observations: Sequence[Observation] = (),
) -> dict[Row, list[Cell]]:
    """Each row's cells, L0 to L4."""
    result = {}
    for row in rows:
        cells = [Cell() for _ in LEVELS]
        for claim in claims:
            if not claim.covers_row(row):
                continue
            cell = cells[claim.covers.level]
            state, entries = _cell_state(claim, row, registration)
            cell.tests.extend(claim.files or [claim.covers.tests])
            cell.entries |= entries
            cell.arches |= set(_words(claim.covers.arches))
            if _STATE_RANK[state] < _STATE_RANK[cell.state]:
                cell.state = state
        for observation in observations:
            _fold(row, cells, observation)
        result[row] = cells
    return result


def _fold(row: Row, cells: list[Cell], seen: Observation) -> None:
    """Mark what a recorded run proved for ``row``: L1 ``+`` when a passing
    test built a kernel of the row for its arch; on the run's device arch, L2
    ``+`` when a passing test launched one, ``~`` when only a kernel whose
    builder makes several families (this one among them) was launched, and
    ``!`` when a test file declaring it there passed and nothing launched it.
    L3 is the launched-instance count; L4 is not judged (records cannot tell
    an exhaustive run)."""
    if any(_matches(f, row) for fs in seen.built.values() for f in fs):
        cells[1].observed = "+"
    if row.arch and row.arch != seen.arch:
        return
    here = Row(seen.arch, row.direction, row.algorithm, row.dtype)
    cell = cells[NUMERIC_LEVEL]
    if any(_matches(f, here) for fs in seen.launched.values() for f in fs):
        cell.observed = "+"
    elif any(
        (row.direction, row.algorithm) in fs for fs in seen.maybe_launched.values()
    ):
        cell.observed = "~"
    elif (
        seen.arch in cell.arches
        and any(seen.outcomes.get(_tests_path(t), {}).get("passed") for t in cell.tests)
        and not any(seen.unknown_launches.get(_tests_path(t)) for t in cell.tests)
    ):
        cell.observed = "!"


# ---------------------------------------------------------------------------
# The commands
# ---------------------------------------------------------------------------


def _selected(rows: Iterable[Row], arguments: argparse.Namespace) -> list[Row]:
    return [
        r
        for r in rows
        if (not arguments.arch or r.arch in (arguments.arch, ""))
        and (not arguments.direction or r.direction == arguments.direction)
    ]


def _instance_counts(
    rows: Sequence[Row], observations: Sequence[Observation]
) -> dict[Row, int]:
    """Each catalog row's instances a recorded passing test launched."""
    if not observations:
        return {}
    labels = catalog_instance_labels()
    launched = {label for o in observations for label in o.instances}
    return {
        row: len(labels.get(row, set()) & launched) for row in rows if row.in_catalog
    }


# Printed under the matrix: what a cell says, and what the levels are.
LEGEND = (
    "Cells `<state><n>`, n test files: C a CI job runs it on the row's arch, S a "
    "standard entry selects it but no CI runner has the arch, X only the "
    "comprehensive tier, U no entry, ? registration not listed, . no evidence.",
    "Levels: L0 host logic, L1 host compile, L2 device numeric per family, L3 "
    "device numeric per instance, L4 exhaustive.",
)
# With records, the marks a recorded run adds to a cell.
RECORDS_LEGEND = (
    "Marks from the records: + a run proved it on the row's arch, ~ may have "
    "proved it (a builder of several families), ! contradicted it."
)


def _render_md(
    table: Mapping[Row, list[Cell]], launched: Mapping[Row, int], title: str
) -> str:
    """The matrix as a Markdown table; a family's dtypes share a line when
    their cells read alike (instances ``7+7``, launched ``1+0``)."""
    head = "| arch | dir | algorithm | dtype | inst | L0 | L1 | L2 | L3 | L4 |"
    rule = "|---|---|---|---|---:|---|---|---|---|---|"
    if launched:
        head += " launched |"
        rule += "---:|"
    lines: list[tuple[tuple, list[Row]]] = []
    for row, cells in table.items():
        key = (row.arch, row.direction, row.algorithm, [c.text() for c in cells])
        if lines and lines[-1][0] == key:
            lines[-1][1].append(row)
        else:
            lines.append((key, [row]))
    out = [title, "", head, rule]
    for (arch, direction, algorithm, texts), rows in lines:
        dtypes = "/".join(r.dtype for r in rows) or "*"
        count = (
            "+".join(str(r.instances) for r in rows)
            if rows[0].in_catalog
            else rows[0].kind
        )
        line = f"| {arch or '-'} | {direction} | {algorithm} | {dtypes} | {count} | "
        line += " | ".join(texts) + " |"
        if launched:
            counts = "+".join(str(launched.get(r, 0)) for r in rows)
            line += f" {counts if rows[0].in_catalog else ''} |"
        out.append(line)
    out += ["", *LEGEND]
    if any(cell.observed for cells in table.values() for cell in cells):
        out.append(RECORDS_LEGEND)
    return "\n".join(out)


def _render_json(table: Mapping[Row, list[Cell]], launched: Mapping[Row, int]) -> str:
    rows = []
    for row, cells in table.items():
        record = asdict(row)
        record["kind"] = row.kind
        record["levels"] = {
            f"L{level}": {
                "state": cell.state,
                "observed": cell.observed,
                "tests": sorted(set(cell.tests)),
                "entries": sorted(cell.entries),
                "arches": sorted(cell.arches),
            }
            for level, cell in zip(LEVELS, cells)
        }
        if row in launched:
            record["instances_launched"] = launched[row]
        rows.append(record)
    return json.dumps(rows, indent=1)


def _context(arguments: argparse.Namespace):
    rows = all_rows()
    files = conv_test_files()
    claims = resolve_claims(DECLARATIONS, files)
    registration = load_registration(arguments)
    return rows, files, claims, registration


def _report(arguments: argparse.Namespace, observations=(), context=None) -> int:
    rows, _, claims, registration = context or _context(arguments)
    rows = _selected(rows, arguments)
    table = matrix(rows, claims, registration, observations)
    launched = _instance_counts(rows, observations)
    if arguments.format == "json":
        print(_render_json(table, launched))
    else:
        print(_render_md(table, launched, "Conv coverage"))
    return 0


def hole_list(
    table: Mapping[Row, list[Cell]], claims: Sequence[Claim]
) -> list[tuple[int, str, Row]]:
    """The rows missing evidence, most important first: ``(rank, why, row)``.
    Rank 0: a shipped instance with no numeric evidence on its arch; 1: a
    shipped instance whose only numeric evidence no CI job runs; 2: a row
    whose only evidence is IR or host logic (it overlaps rank 0 and says what
    there is); 3: a family no catalog ships with no numeric evidence."""
    found = []
    for row, cells in table.items():
        numeric = [c for c in cells[NUMERIC_LEVEL:] if c.tests]
        if row.in_catalog and not numeric:
            found.append((0, "no numeric evidence on its arch", row))
        elif row.in_catalog and not any(c.state == "C" for c in numeric):
            found.append((1, "numeric evidence never runs in CI", row))
        if not numeric and (cells[0].tests or cells[1].tests):
            kinds = sorted(
                {
                    c.covers.oracle
                    for c in claims
                    if c.covers.level < NUMERIC_LEVEL and c.covers_row(row)
                }
            )
            found.append((2, "only host evidence: " + ", ".join(kinds), row))
        if not row.in_catalog and not numeric and row.kind == "family":
            found.append((3, "not in a catalog; no numeric evidence", row))
    return sorted(
        found, key=lambda h: (h[0], -h[2].instances, h[2].arch, h[2].algorithm)
    )


def _holes(arguments: argparse.Namespace) -> int:
    rows, _, claims, registration = _context(arguments)
    rows = _selected(rows, arguments)
    table = matrix(rows, claims, registration)
    holes = hole_list(table, claims)
    titles = {
        0: "Shipped instances with no numeric evidence on their arch",
        1: "Shipped instances whose numeric evidence never runs in CI",
        2: "Rows whose only evidence is host logic or IR",
        3: "Families not in a catalog without numeric evidence",
    }
    for rank, title in titles.items():
        listed = [h for h in holes if h[0] == rank]
        total = sum(h[2].instances for h in listed)
        print(
            f"## {title}: {len(listed)} rows"
            + (f", {total} instances" if total else "")
        )
        # A family's dtypes on one line.
        merged: dict[tuple, list[Row]] = {}
        for _, why, row in listed:
            merged.setdefault((row.arch, row.direction, row.algorithm, why), []).append(
                row
            )
        ordered = sorted(
            merged.items(), key=lambda kv: -sum(r.instances for r in kv[1])
        )
        for (arch, direction, algorithm, why), family in ordered:
            dtypes = "/".join(r.dtype for r in family) or "*"
            count = (
                "+".join(str(r.instances) for r in family)
                if family[0].in_catalog
                else family[0].kind
            )
            name = f"{arch or '-'} {direction} {algorithm} {dtypes}"
            print(f"  {name:<50} {count:>9}  {why}")
        print()
    return 0


def _closure_of(test_file: str) -> tuple[str, frozenset[Path]]:
    """``test_file``'s import closure, resolved as pytest imports it: the
    library packages first (a shim imports it as ``tests.<module>``)."""
    from rocke.tests.import_closure import script_import_closure

    module = "tests." + test_file.removesuffix(".py").replace("/", ".")
    with tempfile.TemporaryDirectory() as scratch:
        shim = Path(scratch) / "shim.py"
        shim.write_text(f"import {module}\n", encoding="utf-8")
        closure = script_import_closure(shim, [LIBRARY, _PLATFORM_PYTHON])
    return test_file, closure.files


def _entries_text(refs: Sequence[EntryRef]) -> str:
    """``name [tier: os, os]`` for each entry, CI arches marked."""
    by_entry: dict[tuple[str, str], set[str]] = defaultdict(set)
    for ref in refs:
        device = f" on {ref.device_arch}" if ref.device_arch else ""
        by_entry[(ref.name, ref.tier or "no tier")].add(ref.os + device)
    return "; ".join(
        f"{name} [{tier}: {', '.join(sorted(oses))}]"
        for (name, tier), oses in sorted(by_entry.items())
    )


def _which(arguments: argparse.Namespace) -> int:
    rows, files, claims, registration = _context(arguments)
    target = arguments.target
    path = Path(target)
    if not path.is_absolute():
        path = (Path.cwd() / path) if (Path.cwd() / path).exists() else LIBRARY / path
    if path.suffix == ".py" and path.exists():
        path = path.resolve()
        workers = min(32, os.cpu_count() or 1)
        with ProcessPoolExecutor(workers) as pool:
            reached = [
                f for f, closure in pool.map(_closure_of, files) if path in closure
            ]
        print(
            f"{len(reached)} conv test files import {path.relative_to(ROCKE).as_posix()}"
        )
        selected = [c for c in claims if set(c.files) & set(reached)]
        tests = reached
    else:
        family = [r for r in rows if r.algorithm == target]
        if not family:
            print(f"{target!r} is no conv family and no file", file=sys.stderr)
            return 2
        selected = [c for c in claims if any(c.covers_row(r) for r in family)]
        tests = sorted({f for c in selected for f in c.files})
        shipped = sorted({f"{r.arch} {r.direction}" for r in family if r.in_catalog})
        print(
            f"{len(tests)} test files declare {target} "
            f"(catalogs: {', '.join(shipped) or 'none'})"
        )
    level = {
        t: max((c.covers.level for c in selected if t in c.files), default=-1)
        for t in tests
    }
    if registration is not None:
        tiers = Counter(
            min(
                (
                    _TIER_ORDER.index(r.tier)
                    for r in registration.get(_tests_path(t), [])
                    if r.tier
                ),
                default=len(_TIER_ORDER),
            )
            for t in tests
        )
        names = [*_TIER_ORDER, "no tier"]
        print(
            "  by lowest tier: "
            + ", ".join(f"{names[i]} {n}" for i, n in sorted(tiers.items()))
        )
        print(
            "  by highest level: "
            + ", ".join(
                f"L{lv} {n}" if lv >= 0 else f"undeclared {n}"
                for lv, n in sorted(Counter(level.values()).items())
            )
        )
    for test in sorted(tests, key=lambda t: (-level[t], t)):
        print(f"  {test}")
        for claim in (c for c in selected if test in c.files):
            c = claim.covers
            print(
                f"      L{c.level} {c.directions} {c.algorithms} on {c.arches} ({c.oracle})"
            )
        if registration is None:
            print("      entries: registration not listed")
        else:
            refs = registration.get(_tests_path(test), [])
            print(f"      entries: {_entries_text(refs) or 'none'}")
    return 0


def platform_tally(
    seen: Observation, labels: Mapping[Row, set[str]]
) -> dict[str, list[int]]:
    """Per catalog: ``[instances, in a family a passing test launched on the
    run's arch, ... or may have launched (~), launched individually]``."""
    tally: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for row, instance_labels in labels.items():
        counts = tally[row.catalog]
        counts[0] += row.instances
        if row.arch == seen.arch:
            exact = any(_matches(f, row) for fs in seen.launched.values() for f in fs)
            maybe = any(
                (row.direction, row.algorithm) in fs
                for fs in seen.maybe_launched.values()
            )
            counts[1] += row.instances if exact else 0
            counts[2] += row.instances if exact or maybe else 0
        counts[3] += len(instance_labels & set(seen.instances))
    return tally


def instances_launched(directories: Iterable[Path]) -> dict[str, dict[str, list[int]]]:
    """Per device arch the recorded runs in ``directories`` launched on, per
    direction of that arch's catalogs: ``[instances launched individually by
    a passing test, instances the catalogs ship]``."""
    rows = all_rows()
    _, builders = direct_vocabulary()
    labels = catalog_instance_labels()
    launched: dict[str, set[str]] = defaultdict(set)
    for seen in read_records(directories, builders, vocabulary(rows)):
        launched[seen.arch].update(seen.instances)
    found: dict[str, dict[str, list[int]]] = {}
    for arch, seen_labels in sorted(launched.items()):
        directions = found.setdefault(arch, {})
        for row, instance_labels in labels.items():
            if row.arch == arch:
                counts = directions.setdefault(row.direction, [0, 0])
                counts[0] += len(instance_labels & seen_labels)
                counts[1] += row.instances
    return found


def _evidence(arguments: argparse.Namespace) -> int:
    context = _context(arguments)
    rows, _, claims, _ = context
    _, builders = direct_vocabulary()
    observations = read_records(
        [Path(d) for d in arguments.records], builders, vocabulary(rows)
    )
    labels = catalog_instance_labels()
    known = sorted({(r.direction, r.algorithm) for r in rows})
    shipped = {(r.arch, r.direction, r.algorithm) for r in rows if r.in_catalog}
    for seen in observations:
        commits = ", ".join(sorted(c[:12] for c in seen.commits)) or "unknown"
        print(f"## {seen.key} (commit {commits})")
        ran = sum(sum(o.values()) for o in seen.outcomes.values())
        passed = sum(o.get("passed", 0) for o in seen.outcomes.values())
        print(
            f"tests recorded: {ran}, passed: {passed}, test files: {len(seen.outcomes)}"
        )
        families = {
            (d, a)
            for fs in seen.launched.values()
            for d, a, _, arch in fs
            if arch == seen.arch
        }
        print(
            f"conv families launched by passing tests on {seen.arch}: {len(families)}"
        )
        print(
            "catalog          instances  family launched  family launched or ~"
            "  launched individually"
        )
        for catalog, counts in sorted(platform_tally(seen, labels).items()):
            total, family, maybe, single = counts
            print(f"  {catalog:<14} {total:>9} {family:>16} {maybe:>21} {single:>22}")
        if seen.unplaced_launches:
            print(
                f"launches the records place only as one of several families (~): "
                f"{seen.unplaced_launches}"
            )
        unknown = sum(seen.unknown_launches.values())
        if unknown:
            print(
                f"launches of kernels no record built (compiled in another "
                f"process), not placed: {unknown}"
            )
        found = contradictions(seen, claims, known, shipped)
        print(f"disagreements with the declarations: {len(found)}")
        for line in found:
            print(f"  {line}")
        print()
    return _report(arguments, observations, context)


def _ratchet(arguments: argparse.Namespace) -> int:
    registration = load_registration(arguments)
    registered = (
        None
        if registration is None
        else {key for key in registration if key.startswith("ctest:")}
    )
    problems = ratchet_problems(
        all_rows(), conv_test_files(), DECLARATIONS, HOLES, HOLE_FLOOR, registered
    )
    compared = False
    if arguments.base:
        base_source = declarations_at(arguments.base)
        if base_source is None:
            print(
                f"conv coverage check: holes and HOLE_FLOOR not compared with "
                f"{arguments.base}: no git, or no declarations there",
                file=sys.stderr,
            )
        else:
            compared = True
            problems += base_problems(
                len(HOLES), HOLE_FLOOR, base_source, arguments.base
            )
    for problem in problems:
        print(problem)
    if not problems:
        print(
            ratchet_summary(all_rows(), conv_test_files(), HOLES, HOLE_FLOOR)
            + _ratchet_scope(registered, compared)
        )
    return 1 if problems else 0


def _ratchet_scope(registered: Collection[str] | None, compared: bool) -> str:
    """What ``check`` did not compare, for the end of its summary line."""
    left_out = []
    if registered is None:
        left_out.append("ctest: names")
    if not compared:
        left_out.append("holes and floor with a base")
    return f"; not compared: {', '.join(left_out)}" if left_out else ""


def ratchet_summary(
    rows: Sequence[Row], files: Sequence[str], holes: Sequence[Hole], floor: int
) -> str:
    """The one line ``check`` prints when the map holds: what it checked."""
    families = {(r.arch, r.direction, r.algorithm) for r in rows if r.in_catalog}
    return (
        f"conv coverage check: OK: {len(files)} conv test files declared, "
        f"{len(DECLARATIONS)} declarations valid, {len(families)} catalog "
        f"families each with numeric evidence on its arch or a hole, "
        f"{len(holes)} holes still open (floor {floor})"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1],
    )
    # The registration and row options every command takes.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--ctest-dir", help="an installed tree's CTest directory")
    common.add_argument("--listing", help="a saved ctest --show-only=json-v1 listing")
    common.add_argument(
        "--no-ctest", action="store_true", help="leave the registration out"
    )
    common.add_argument(
        "--arch", help="only this arch's rows (and the families no catalog ships)"
    )
    common.add_argument("--direction", choices=DIRECTIONS)
    common.add_argument("--format", choices=("md", "json"), default="md")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, run, text in (
        ("report", _report, "the matrix: rows by evidence level"),
        ("holes", _holes, "rows missing evidence, most important first"),
        ("which", _which, "the tests that cover a kernel source file or a family"),
        ("evidence", _evidence, "fold recorded runs into the map, per platform"),
        ("check", _ratchet, "the ratchet's checks of the declarations"),
    ):
        sub = commands.add_parser(name, parents=[common], help=text)
        sub.set_defaults(run=run)
        if name == "which":
            sub.add_argument("target", help="a .py file under rocke/ or a family name")
        if name == "check":
            sub.add_argument(
                "--base",
                help="a git ref: the holes and HOLE_FLOOR may not exceed theirs "
                "there (e.g. origin/develop)",
            )
        if name == "evidence":
            sub.add_argument(
                "--records",
                nargs="+",
                required=True,
                help="ROCKE_RUN_RECORDS_DIR of each run",
            )
    arguments = parser.parse_args(argv)
    return arguments.run(arguments)


if __name__ == "__main__":
    sys.exit(main())
