# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Propose one launch override per parameter for each exact row's own solution."""

import hashlib
import subprocess
from collections import defaultdict
from collections.abc import Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

from ..Common.DataType import DataType
from ..Common.Utilities import state as serialize
from ..Contractions import InternalArgsSupport
from ..LibraryIO import LibraryLogic
from ..SolutionStructs.Naming import getKernelNameMin, getSolutionNameMin
from ..SolutionStructs.Solution import Solution
from . import parameters
from .automatic import AUTOMATIC_RESOLVERS, AutomaticSplit, UnresolvedSplit
from .fingerprint import Fingerprint, fingerprint_groups
from .legality import LegalityChecker, UnsupportedIncumbent
from .logic_loader import _load_with_metadata, _validate_compute_units, load_logic
from .parameters import TunableParameter
from .schema import ROW_SCHEME, edit_id


def _sha256(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def _source(path: Path) -> dict:
    """Track generator inputs, not reports and receipts created by the run itself."""
    project = Path(__file__).resolve().parents[2]
    inputs = ("tensilelite", "rocisa", "include", "src", "CMakeLists.txt", "pyproject.toml")
    try:
        root, revision = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel", "HEAD"],
            cwd=project,
            text=True,
            stderr=subprocess.PIPE,
        ).splitlines()
        status = subprocess.check_output(
            [
                "git",
                "--no-optional-locks",
                "status",
                "--porcelain",
                "--untracked-files=normal",
                "--",
                *inputs,
            ],
            cwd=project,
            stderr=subprocess.PIPE,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError("Kintsugi requires a Git checkout with a committed HEAD") from error
    if not path.is_relative_to(root):
        raise ValueError("Logic file must be inside the TensileLite Git checkout")
    return {
        "logic_file": path.relative_to(root).as_posix(),
        "logic_sha256": _sha256(path),
        "tensilelite_git": revision,
        "tensilelite_dirty": bool(status),
        "legality_scope": "generator_only",
        "edit_id_scheme": ROW_SCHEME,
    }


def _problem_state(value):
    """Keep the generator's problem fields, using type characters even in lists."""
    if isinstance(value, DataType):
        return value.toChar()
    if isinstance(value, dict):
        return {key: _problem_state(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_problem_state(item) for item in value]
    return serialize(value)


def _names(solution: Solution) -> tuple[str, str]:
    """Preserve labels, filling gaps as MasterSolutionLibrary.applyNaming does."""
    name = solution.get("SolutionNameMin")
    symbol = solution.get("KernelNameMin")
    if not name or not symbol:
        kernel = deepcopy(solution).getKernels()[0]
        name = name or getSolutionNameMin(kernel, solution.splitGSU)
        symbol = symbol or getKernelNameMin(kernel, solution.splitGSU)
    return name, symbol


def _planning_parameters() -> tuple[TunableParameter, ...]:
    """Check every configured resolver before visiting the first solution."""
    tunables = tuple(parameters.tunable_parameters().values())
    for parameter in tunables:
        resolver = parameter.automatic_resolver
        if resolver is not None and resolver not in AUTOMATIC_RESOLVERS:
            raise ValueError(f"{parameter.name}: unknown automatic_resolver {resolver!r}")
    return tunables


def _check_targets(targets: Mapping[str, int] | None) -> dict[str, int]:
    if targets is None:
        return {}
    if not isinstance(targets, Mapping):
        raise ValueError("targets must map parameter names to integer overrides")
    for name, value in targets.items():
        parameter = parameters.tunable_parameter(name)
        if not parameter.accepts(value):
            raise ValueError(
                f"{name} override must be an integer in {parameter.minimum}..{parameter.maximum}"
            )
    return dict(targets)


def _candidate(
    checker: LegalityChecker,
    parameter: TunableParameter,
    before: int,
    targets: Mapping[str, int],
    supported: bool,
) -> dict | None:
    default = parameter.alternative if before == parameter.neutral else parameter.neutral
    after = targets.get(parameter.name, default)
    if before == after:
        return None

    verdict = checker.evaluate(parameter.name, after)
    return {
        "param": parameter.name,
        "from": before,
        "to": after,
        "direction": parameter.direction(before, after),
        "runtime_expressible": supported,
        "legal": verdict.legal,
        "reject_reasons": verdict.reject_reasons,
        "derived_changes": verdict.derived_changes,
    }


def _inspect(
    logic: LibraryLogic, logic_sha256: str, code_objects: Mapping[int, str | Path] | None = None
) -> Iterator[tuple[Fingerprint, LegalityChecker | None]]:
    object_hashes = {}
    for index, solution in enumerate(logic.solutions):
        uid = str(solution.get("SolutionUID") or f"{logic_sha256}:{index}")
        object_hash = None
        if code_objects and index in code_objects:
            binary = Path(code_objects[index])
            if binary not in object_hashes:
                object_hashes[binary] = _sha256(binary)
            object_hash = object_hashes[binary]
        try:
            checker = LegalityChecker(solution)
        except UnsupportedIncumbent as error:
            yield Fingerprint(uid, None, object_hash, str(error)), None
        else:
            yield Fingerprint(uid, checker.active_signature, object_hash), checker


def solution_fingerprints(
    logic_file: str | Path, *, code_objects: Mapping[int, str | Path] | None = None
) -> Iterator[Fingerprint]:
    """Visit each solution once. Optional code object paths are keyed by file-local slot."""
    path = Path(logic_file)
    for fingerprint, _ in _inspect(load_logic(path), _sha256(path), code_objects):
        yield fingerprint


def _identity(solution: Solution, slot: int, fingerprint: Fingerprint) -> dict:
    name, symbol = _names(solution)
    return {
        "solution_id": fingerprint.solution_id,
        "solution_index": slot,
        "solution_name": name,
        "kernel_name": symbol,
        "active_signature": fingerprint.active_signature,
        "code_object_sha256": fingerprint.code_object_sha256,
        "code_object_reason": fingerprint.code_object_reason,
    }


@dataclass
class _ExactRow:
    """Accumulate proposals by solution slot while preserving the file's row order."""

    slot: int
    sizes: tuple[int, int, int, int]
    edits: list[dict] = field(default_factory=list)
    reasons: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if min(self.sizes) <= 0:
            self.reasons["problem"] = "Problem dimensions must be positive"


def _blocking_flag(solution: Solution, parameter: TunableParameter) -> str | None:
    """Check launch restrictions against the same argument state the library serializes."""
    for group, flags in parameter.blocked_by.items():
        if group == "problem_type":
            state = solution["ProblemType"].getAttributes()
        else:
            state = vars(InternalArgsSupport.FromOriginalState(solution))
        for flag in flags:
            if flag not in state:
                raise ValueError(f"{parameter.name}: unknown {group} flag {flag}")
            if state[flag]:
                return f"{group}.{flag}"
    return None


def _incumbent_value(
    solution: Solution,
    parameter: TunableParameter,
    compute_units: int | None,
    library_type: str,
) -> int | AutomaticSplit:
    """Return the stored scalar or the data needed to resolve it per problem."""
    name = parameter.name
    stored = solution.get(name)
    if type(stored) is not int:
        raise ValueError(f"The incumbent has no integer {name} value")
    if stored == parameter.automatic:
        resolver = parameter.automatic_resolver
        if resolver is None or library_type not in ("Equality", "GridBased", "MeshBased"):
            raise ValueError(f"Cannot resolve automatic {name} for this problem")
        return AUTOMATIC_RESOLVERS[resolver].bind(solution, compute_units)
    if stored <= 0:
        raise ValueError(f"No positive incumbent value for {name}")
    return stored


def _plan_parameter(
    checker: LegalityChecker,
    parameter: TunableParameter,
    rows: list[_ExactRow],
    targets: Mapping[str, int],
    compute_units: int | None,
    library_type: str,
) -> None:
    """Replay once per distinct incumbent value, even for large exact tables."""
    solution = checker.base
    blocker = _blocking_flag(solution, parameter)
    if blocker:
        for row in rows:
            row.reasons[parameter.name] = f"Override blocked by {blocker}"
        return

    supported = solution["InternalSupportParams"].get(parameter.support_flag) is True
    if not supported and not parameter.directional:
        return

    try:
        incumbent = _incumbent_value(solution, parameter, compute_units, library_type)
    except ValueError as error:
        for row in rows:
            row.reasons[parameter.name] = str(error)
        return

    candidates = {}
    for row in rows:
        if "problem" in row.reasons:
            continue
        try:
            before = incumbent if isinstance(incumbent, int) else incumbent.resolve(*row.sizes)
        except UnresolvedSplit as error:
            row.reasons[parameter.name] = str(error)
            continue
        if before not in candidates:
            candidate = _candidate(checker, parameter, before, targets, supported)
            if candidate is not None and not isinstance(incumbent, int):
                incumbent.record_changes(candidate["derived_changes"], parameter.automatic, before)
            candidates[before] = candidate
        if candidates[before] is not None:
            row.edits.append(deepcopy(candidates[before]))


def plan_candidates(
    logic_file: str | Path,
    *,
    compute_units: int | None = None,
    targets: Mapping[str, int] | None = None,
) -> dict:
    """Plan independent edits in exact-row order. A file's CUCount takes precedence."""
    _validate_compute_units(compute_units, "--compute-units")
    tunables = _planning_parameters()
    targets = _check_targets(targets)
    path = Path(logic_file).resolve()
    source = _source(path)
    logic, library_type, file_units = _load_with_metadata(path)
    source["library_type"] = library_type
    if file_units is not None:
        compute_units = file_units

    rows = []
    by_slot = defaultdict(list)
    for sizes, selection in logic.exactLogic or []:
        row = _ExactRow(selection[0], tuple(sizes[:4]))
        rows.append(row)
        by_slot[row.slot].append(row)

    fingerprints = []
    identities = {}
    records = _inspect(logic, source["logic_sha256"])
    for slot, (fingerprint, checker) in enumerate(records):
        fingerprints.append(fingerprint)
        if slot not in by_slot:
            continue
        solution = logic.solutions[slot]
        identities[slot] = _identity(solution, slot, fingerprint)
        if checker is None or not solution.get("SolutionUID"):
            for row in by_slot[slot]:
                row.reasons["incumbent"] = fingerprint.unsupported_reason or "Missing SolutionUID"
            continue
        for parameter in tunables:
            _plan_parameter(checker, parameter, by_slot[slot], targets, compute_units, library_type)

    edits = []
    unresolved = []
    for ordinal, row in enumerate(rows):
        problem = dict(zip(("m", "n", "batch", "k"), row.sizes, strict=True))
        entry = dict(identities[row.slot], exact_index=ordinal, problem=problem)
        if row.reasons:
            unresolved.append(dict(entry, reasons=row.reasons))
        for request in row.edits:
            edit = {**entry, **request}
            edit["id"] = edit_id(source["logic_sha256"], edit)
            edits.append(edit)

    return {
        "schema": "kintsugi.candidates/1",
        "arch": logic.architecture,
        "compute_units": compute_units,
        "problem_type": _problem_state(logic.problemType.getAttributes()),
        "source": source,
        "edits": edits,
        "unresolved": unresolved,
        "equivalence": fingerprint_groups(fingerprints),
    }
