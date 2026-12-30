# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Activate a tuning config as the region it asks for and the witnesses of chosen permutations.

The ``benchmark-config`` profile reads a config the way a TensileLite benchmark run does.
It uses ``BenchmarkProcess`` for one problem and one size group, then
``_build_and_validate_solution`` for each chosen fork permutation. Nothing is built,
benchmarked or launched on a device.

Without a chosen permutation the config is a region. It holds, per field, the values the
config requests and how many permutations request each, with the entries of every
``Groups`` list kept joint. A region is a set, not a path, so it has no witness and draws
no line. Each chosen permutation is one slot, derived as the benchmark step derives it;
only an accepted slot is a witness. A permutation with a positive ``LoopModelAutoSelect``
is indeterminate. The benchmark step replaces it with the candidates its search keeps, and
this module runs no search.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import itertools
import json
import sys
import threading
from copy import deepcopy
from pathlib import Path
from subprocess import SubprocessError

import yaml
from yaml import YAMLError

from ...BenchmarkStructs import BenchmarkProcess
from ...Common.Architectures import SUPPORTED_GFX, gfxToIsa, supportedSteppings
from ...Common.GlobalParameters import (
    assignGlobalParameters,
    defaultInternalSupportParams,
    defaultSolution,
    globalParameters,
)
from ...Common.Types import makeDebugConfig
from ...Common.TypeValidationErrors import ConfigTypeError
from ...LibraryIO import StrictTypeLoader
from ...SolutionStructs.Problem import _defaultProblemType
from ..generator import LOCK, build_solution, generator_state, rejections
from ..legality import bypass_reason
from ..logic_loader import toolchain
from .activate import FILE_DEFAULT, GENERATOR_DEFAULT, STORED, _plain, _sort_key, _Table
from .catalog import CONTAINERS, FieldIndex, build_catalog, capability_facts, generator_fingerprint
from .schema import (
    CONFIG,
    RAISED,
    REQUEST_STATES,
    SCHEMA,
    SpaceError,
    content_hash,
    encode_column,
    identity,
    region_counts,
    region_requests,
    typed,
    value_key,
    witness_ids,
)

PROFILE = CONFIG
# A permutation is derived alone. Outside its step, nothing merges it with a duplicate.
SCOPE = "isolated"
INVALID = "TensileLite marked the solution invalid"
MI_REFUSED = "validateMIParameters refused the matrix instruction"
UNAVAILABLE = "The capability probe is unavailable, so nothing was derived: "
SEARCHED = (
    "A benchmark step replaces a LoopModelAutoSelect permutation with the candidates its "
    "search keeps, so this permutation is not derived as written"
)
# The extensions a benchmark run reads a config with (``LibraryIO.read``).
SUFFIXES = (".yaml", ".json")


# Reading the config -------------------------------------------------------------------


def _parse(path: Path, payload: bytes) -> object:
    """The config a benchmark run reads, parsed from the very bytes that are fingerprinted."""
    try:
        text = payload.decode("utf-8")
        if path.suffix == ".json":
            return json.loads(text)
        return yaml.load(text, StrictTypeLoader)  # nosec B506: the loader TensileLite reads with
    except (YAMLError, UnicodeDecodeError, ValueError) as error:
        raise ValueError(f"Invalid tuning config {path}: {error}") from error


def _merged(section: dict, key: str) -> dict:
    """A list of one-key mappings as one mapping, the way ``BenchmarkProcess`` reads it."""
    return dict(itertools.chain(*[item.items() for item in section.get(key) or []]))


def _mappings(value: object, where: str) -> list:
    """A parameter list as ``BenchmarkProcess`` reads it, which is null or a list of mappings."""
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError(f"{where} must be a list of one-key mappings")
    return value


def _check_size_group(size_group: dict, where: str) -> None:
    """Refuse a size group whose parameter lists the benchmark step cannot read."""
    _mappings(size_group.get("BenchmarkCommonParameters"), f"{where}.BenchmarkCommonParameters")
    for item in _mappings(size_group.get("ForkParameters"), f"{where}.ForkParameters"):
        if "Groups" not in item:
            continue
        groups = item["Groups"]
        if not isinstance(groups, list) or not all(
            isinstance(group, list) and group and all(isinstance(entry, dict) for entry in group)
            for group in groups
        ):
            raise ValueError(f"{where}.ForkParameters.Groups must be lists of mappings")


def _problem(config: object, problem: int, group: int) -> tuple[dict, dict]:
    """The problem type and the size group a benchmark run would read for these indexes."""
    if not isinstance(config, dict) or not isinstance(config.get("BenchmarkProblems"), list):
        raise ValueError("Expected a tuning config with a BenchmarkProblems list")
    problems = config["BenchmarkProblems"]
    if type(problem) is not int or not 0 <= problem < len(problems):
        raise ValueError(f"The config has {len(problems)} BenchmarkProblems; no problem {problem}")
    entry = problems[problem]
    if not isinstance(entry, list) or not entry or not isinstance(entry[0], dict):
        raise ValueError(f"BenchmarkProblems[{problem}] has no problem type")
    groups = entry[1:] or [{}]
    if type(group) is not int or not 0 <= group < len(groups):
        raise ValueError(f"BenchmarkProblems[{problem}] has {len(groups)} size groups; no {group}")
    if not isinstance(groups[group], dict):
        raise ValueError(f"BenchmarkProblems[{problem}][{1 + group}] is not a mapping")
    _check_size_group(groups[group], f"BenchmarkProblems[{problem}][{1 + group}]")
    return entry[0], groups[group]


# The generator's process state ---------------------------------------------------------
#
# One activation runs at a time, under ``LOCK``, inside a ``generator_state`` session that
# puts the generator's globals back. An activation also keeps its printing to itself.


class _ThreadOutput(io.TextIOBase):
    """``sys.stdout`` that discards what the activating thread prints and passes the rest."""

    def __init__(self, real, owner: int):
        self.real, self.owner = real, owner

    def write(self, text):
        if threading.get_ident() == self.owner:
            return len(text)
        return self.real.write(text)

    def flush(self):
        if threading.get_ident() != self.owner:
            self.real.flush()


@contextlib.contextmanager
def _quiet():
    """Silence the generator's printing in this thread only; other threads still print."""
    real = sys.stdout
    sys.stdout = _ThreadOutput(real, threading.get_ident())
    try:
        yield
    finally:
        if isinstance(sys.stdout, _ThreadOutput) and sys.stdout.real is real:
            sys.stdout = real


@contextlib.contextmanager
def _isolated():
    """One activation at a time, with the generator's state and printing kept to it."""
    with LOCK, generator_state(), _quiet():
        yield


# utilities/kintsugi imports these two names from this module.
_generator_state, _rejections = generator_state, rejections


# Permutations -------------------------------------------------------------------------


def permutations_at(forks: dict, groups: list, ordinals) -> dict:
    """Fork permutation ``ordinal`` of a step, and the group entries it takes, per ordinal.

    Each is the permutation ``constructLazyForkPermutations`` yields at that position,
    computed in one pass over the group combinations without listing the permutations.
    """
    try:
        return region_requests(list(forks.items()), groups, ordinals)
    except SpaceError as error:
        raise ValueError(str(error)) from error


def _ordered(values: dict, domain: list | None) -> list:
    """Region values in the order a column keeps them, by domain place and then by ``_sort_key``."""
    if domain is None:
        return sorted(values, key=lambda key: _sort_key(values[key][0]))
    place = {value_key(value): index for index, value in enumerate(domain)}
    return sorted(values, key=lambda key: (place.get(key, len(place)), _sort_key(values[key][0])))


def _region(step, enabled: bool, constants: dict, stored: set, table: _Table, fields: dict) -> dict:
    """The values an unexpanded size group requests, counted over its permutations.

    A field holds the values its permutations request, with how many request each, and
    how many request no value for it. Together they add up to the permutations. Each
    group lists its entries, the values each sets together and how many permutations
    take it. The fork axes, groups and constants the counts come from are kept, so a
    reader can count them again. A size group whose fork parameters are empty yields no
    fork permutation, as the benchmark step yields none.
    """
    axes = [
        (table.name(key), [typed(_plain(value)) for value in values])
        for key, values in step.forkParams.items()
    ]
    groups = [
        [{table.name(key): typed(_plain(value)) for key, value in entry.items()} for entry in group]
        for group in step.paramGroups
    ]
    held = {
        table.name(key, container): (
            typed(_plain(value)),
            "stored" if container or key in stored else "file-default",
        )
        for (key, container), value in constants.items()
    }
    if not enabled:
        axes, held = [], {}
    try:
        counted = region_counts(axes, groups, held) if enabled else None
    except SpaceError as error:
        raise ValueError(str(error)) from error
    region = {}
    for name in sorted(counted["fields"] if counted else ()):
        entry = counted["fields"][name]
        domain = fields.get(name, {}).get("domain", {})
        order = _ordered(
            entry["counts"], domain.get("values") if domain.get("kind") == "enum" else None
        )
        region[name] = {
            "origin": entry["origin"],
            "values": [entry["counts"][key][0] for key in order],
            "counts": [entry["counts"][key][1] for key in order],
            "absent": entry["absent"],
        }
    taken = counted["taken"] if counted else [[0] * len(group) for group in groups]
    return {
        "forks": enabled,
        "permutations": counted["permutations"] if counted else 0,
        "fields": region,
        "free": counted["free"] if counted else [],
        "axes": [{"field": name, "values": values} for name, values in axes],
        "constants": {
            name: {"value": value, "origin": origin} for name, (value, origin) in held.items()
        },
        "groups": [
            {
                "entries": [
                    {"values": values, "permutations": taken[place][index]}
                    for index, values in enumerate(group)
                ]
            }
            for place, group in enumerate(groups)
        ],
        "custom_kernels": len(step.customKernels or []),
    }


# One witness --------------------------------------------------------------------------


def _derive(request: dict, assembler, debug, capabilities) -> tuple[str, object, str | None]:
    """Derive one request as the benchmark step does; return its state, solution and cause.

    ``_build_and_validate_solution`` returns None for a refusal and for an error alike.
    Its ``outcome`` tells them apart before that is lost. A check that refused is a
    refusal, and an exception the step would have swallowed is indeterminate. A
    ``ConfigTypeError``, which the step lets through, is the generator's own refusal of
    a requested value's type and names it.
    """
    outcome: dict = {}
    with rejections() as reasons:
        try:
            solution = build_solution(request, assembler, debug, capabilities, outcome)
        except ConfigTypeError as error:
            return "refused", None, f"TensileLite refuses the type of a requested value: {error}"
    if "error" in outcome:
        return "indeterminate", None, RAISED + outcome["error"]
    if solution is not None:
        return "accepted", solution, None
    messages = "; ".join(dict.fromkeys(reasons))
    if outcome.get("check") == "Valid":
        return "refused", outcome["solution"], messages or INVALID
    if outcome.get("check") == "validateMIParameters":
        return "refused", None, messages or MI_REFUSED
    return "indeterminate", None, "TensileLite returned no solution and named no check"


def _context(arch: str, isa, facts: dict, problem: dict, debug, settings: dict) -> dict:
    context = {
        "profile": PROFILE,
        "arch": arch,
        "isa": typed(isa),
        "cu_count": None,
        "capabilities": content_hash(facts),
        "problem_type": content_hash(typed(problem)),
        "flags": {
            "splitGSU": bool(debug.splitGSU),
            "lazyLibraryLoading": False,
            "CodeObjectVersion": typed(globalParameters["CodeObjectVersion"]),
            "GlobalParameters": content_hash(typed(_plain(settings))),
        },
        "generator": generator_fingerprint(),
    }
    return {"id": identity("context", context), **context, "target": facts}


def _source(path: Path, payload: bytes, problem: int, group: int, name: str) -> dict:
    config_sha256 = hashlib.sha256(payload).hexdigest()
    return {
        "config_file": path.name,
        "config_sha256": config_sha256,
        "bytes": len(payload),
        "problem": problem,
        "group": group,
        "problem_type": name,
        "sha256": content_hash(
            {"config_sha256": config_sha256, "problem": problem, "group": group}
        ),
        "aliases": [],
    }


# A config has no exact rows, so the row index of its section is empty.
EMPTY_ROWS = {
    "count": 0,
    "index_order": None,
    "state": "accepted",
    "encoding": "zigzag-delta-varint-base64",
    "sizes": [],
    "width": 0,
    "slot": "",
}


def _probe(arch: str) -> tuple[object, dict, str | None]:
    """The assembler and capability map of a target, or why the probe gave none.

    An architecture TensileLite does not know is the caller's error. A missing ROCm
    installation, or a compiler that is missing, fails or lacks the target, leaves the
    target unprobed. The config is still read, and nothing is derived from it.
    """
    if arch not in SUPPORTED_GFX and arch not in supportedSteppings():
        raise ValueError(f"TensileLite does not support ArchitectureName {arch!r}")
    try:
        assembler, capabilities = toolchain(arch)
    except ValueError as error:
        return None, {}, str(error)
    return assembler, capabilities, None


def activate_config(
    config_file: str | Path,
    *,
    arch: str,
    problem: int = 0,
    group: int = 0,
    permutations: list[int] | tuple[int, ...] = (),
) -> dict:
    """A ``kintsugi.space/1`` document of one size group of a tuning config.

    The section holds the region of the unexpanded size group and one slot per
    requested permutation, in the order given; only accepted slots are witnesses.
    ``arch`` names the target, as ``--gpu-targets`` does for a benchmark run, and no
    device is asked. Without a working capability probe every chosen permutation is
    indeterminate, never refused.
    """
    path = Path(config_file).resolve()
    if path.suffix not in SUFFIXES:
        raise ValueError("Expected a .yaml or .json tuning config, as a benchmark run reads")
    if not isinstance(arch, str) or not arch:
        raise ValueError("A tuning config is read for one architecture")
    permutations = list(permutations)
    if any(type(ordinal) is not int for ordinal in permutations):
        raise ValueError("A permutation is chosen by its integer ordinal")
    if len(set(permutations)) != len(permutations):
        raise ValueError("A permutation is chosen once")
    try:
        payload = path.read_bytes()
    except OSError as error:
        raise ValueError(f"Unable to read the tuning config {path}: {error}") from error
    config = _parse(path, payload)
    problem_config, size_group = _problem(config, problem, group)
    settings = config.get("GlobalParameters") or {}
    if not isinstance(settings, dict):
        raise ValueError("GlobalParameters must be a mapping")
    with _isolated():
        return _activate(
            path, payload, arch, problem, group, permutations, problem_config, size_group, settings
        )


def _activate(
    path, payload, arch, problem, group, permutations, problem_config, size_group, settings
):
    """Build the document of ``activate_config``; the caller holds the generator's state."""
    from ...Components.LoopModel.Auto import expand

    rejected = f"TensileLite rejected the config {path}"
    assembler, capabilities, unavailable = _probe(arch)
    isa = gfxToIsa(arch)
    facts = capability_facts(capabilities[isa]) if capabilities else {}
    # The catalog is built before the config's parameters narrow the generator's tables,
    # so it is the catalog a logic file of the same target has.
    catalog = build_catalog(arch) if unavailable else build_catalog(arch, capabilities=facts)
    try:
        assignGlobalParameters(settings, capabilities)
        debug = makeDebugConfig(settings)
        process = BenchmarkProcess(
            problem_config,
            size_group,
            debug.printIndexAssignmentInfo,
            keyPathPrefix=f"BenchmarkProblems[{problem}][{1 + group}]",
            srcFile=str(path),
            gfxName=arch,
        )
    except (SystemExit, ConfigTypeError) as error:
        raise ValueError(f"{rejected}: {error}") from error
    except (KeyError, IndexError, TypeError, AttributeError, AssertionError) as error:
        raise ValueError(f"Invalid tuning config {path}: {error}") from error
    except SubprocessError as error:
        raise ValueError(f"{rejected}: {error}") from error
    except Exception as error:
        # ``checkParametersAreValid`` names an invalid parameter or value with a plain
        # Exception; anything more specific is not an input error and is not caught.
        if type(error) is not Exception:
            raise
        raise ValueError(f"{rejected}: {error}") from error
    step = process[0]
    index = FieldIndex(catalog)
    configured = {
        *_merged(size_group, "BenchmarkCommonParameters"),
        *_merged(size_group, "ForkParameters"),
    }
    configured.discard("Groups")
    named = set(configured)
    for entries in step.paramGroups:
        for entry in entries:
            named.update(entry)
    kept = {
        None: set(named),
        "ProblemType": set(problem_config),
        "InternalSupportParams": set(),
    }
    table = _Table(index, len(permutations), kept)
    fields = {field["id"]: field for field in catalog["fields"]}
    # A benchmark run derives fork permutations only when the size group names fork
    # parameters (``forkParametersEnabled``); its custom kernels are counted apart.
    enabled = bool(size_group.get("ForkParameters"))
    constants = {
        (key, None): value for key, value in step.constantParams.items() if key not in CONTAINERS
    }
    constants[("ISA", None)] = isa
    constants.update({(key, "ProblemType"): value for key, value in problem_config.items()})
    region = _region(step, enabled, constants, configured, table, fields)
    context = _context(arch, isa, facts, _plain(process.problemType.state), debug, settings)

    for ordinal in permutations:
        if not 0 <= ordinal < region["permutations"]:
            raise ValueError(
                f"The size group has {region['permutations']} permutations; no {ordinal}"
            )
    chosen_at = (
        permutations_at(step.forkParams, step.paramGroups, permutations) if permutations else {}
    )
    states, unchecked, raised, refused, chosen = [], {}, {}, {}, []
    for slot, ordinal in enumerate(permutations):
        entries, fork = chosen_at[ordinal]
        chosen.append({"permutation": ordinal, "groups": entries})
        request = {"ProblemType": deepcopy(process.problemType.state), "ISA": isa}
        request.update(step.constantParams)
        request.update(fork)
        # The request as the config asks it, before the derivation writes into it.
        asked = deepcopy(request)
        if unavailable:
            state, solution, cause = "indeterminate", None, UNAVAILABLE + unavailable
        elif expand.count(request):
            state, solution, cause = "indeterminate", None, SEARCHED
        else:
            state, solution, cause = _derive(request, assembler, debug, capabilities)
        held = solution.getAttributes() if solution is not None else None
        if reason := bypass_reason(asked) or (held is not None and bypass_reason(held)):
            state, cause = "indeterminate", reason
            unchecked[str(slot)] = reason
        elif state == "indeterminate":
            raised[str(slot)] = cause
        elif state == "refused":
            refused[str(slot)] = cause
        states.append(state)
        if held is not None:
            table.bind(slot, held)

        # This permutation's config names the common and fork parameters and the values
        # of the group entries it took. The rest the step supplies.
        stored = configured.union(
            *(step.paramGroups[place][entry] for place, entry in enumerate(entries))
        )
        config_layer = {key: value for key, value in asked.items() if key in stored}
        step_layer = {key: value for key, value in asked.items() if key not in stored}
        layers = (
            (STORED, config_layer),
            (FILE_DEFAULT, step_layer),
            (GENERATOR_DEFAULT, defaultSolution),
        )
        for key in {*asked, *defaultSolution, *(held or {})}:
            if key not in CONTAINERS:
                table.request(key, None, slot, layers, (held or {}).get(key))
        derived = held["ProblemType"].getAttributes() if held is not None else {}
        layers = ((STORED, problem_config), (GENERATOR_DEFAULT, _defaultProblemType))
        for key in {*problem_config, *_defaultProblemType}:
            table.request(key, "ProblemType", slot, layers, derived.get(key))
        support = asked.get("InternalSupportParams")
        origin = STORED if "InternalSupportParams" in stored else FILE_DEFAULT
        layers = (
            (origin, support if isinstance(support, dict) else {}),
            (GENERATOR_DEFAULT, defaultInternalSupportParams),
        )
        for key in {*layers[0][1], *defaultInternalSupportParams}:
            table.request(key, "InternalSupportParams", slot, layers)

    named_fields = [
        *region["fields"],
        *region["constants"],
        *(axis["field"] for axis in region["axes"]),
    ]
    for group_record in region["groups"]:
        for entry in group_record["entries"]:
            named_fields += list(entry["values"])
    extra, unknown, columns = table.finish(catalog, named_fields)

    section = {
        "profile": PROFILE,
        "scope": SCOPE,
        "context": context,
        "source": _source(path, payload, problem, group, str(process.problemType)),
        "attestation": {"derives": {"profile": PROFILE, "scope": SCOPE}, "type_mismatches": 0},
        "slots": len(permutations),
        "states": encode_column([REQUEST_STATES.index(state) for state in states]),
        "unchecked": unchecked,
        "indeterminate": raised,
        "refused": refused,
        "mismatched": {},
        "fields": extra,
        "unclassified": unknown,
        "columns": columns,
        "rows": dict(EMPTY_ROWS),
        "region": region,
        "permutations": chosen,
    }
    section["ids"] = witness_ids(section)
    return {
        "schema": SCHEMA,
        "catalog": catalog,
        "witnesses": [section],
        "queries": [],
        "evidence": [],
    }
