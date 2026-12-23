# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Logic-file solutions that name a solution of another logic file by its SolutionUID.

A stub is an entry of a logic file's ``Solutions`` list with only a
``SolutionIndex`` and an ``ExternalUID``. The file's ExactLogic rows use the
stub's ``SolutionIndex`` like any other, and the library runs the solution
whose stored ``SolutionUID`` is the ``ExternalUID``, so a kernel tuned for one
library can be selected by another without being built twice.

TensileCreateLibrary resolves stubs after it has loaded every logic file and
settled the SolutionUIDs, and fails when one is left unresolved. A stub is not
a solution: it has no kernel, no UID of its own and no place in the UID map or
in MatchTable.yaml. Each stub gets a library index after every real solution,
and the library file that holds it maps that index to its target's index under
``externals``.
"""

from __future__ import annotations

import re
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

import yaml

from .Common import state
from .CustomYamlLoader import load_yaml_stream
from .SolutionIdGen import decode_solution_uid, encode_solution_uid

EXTERNAL_UID_KEY = "ExternalUID"
STUB_KEYS = frozenset({"SolutionIndex", EXTERNAL_UID_KEY})
# Appended to the shard names of a logic file the build loads only for the
# solutions stubs name.
EXTERNAL_TARGETS_SHARD_SUFFIX = "_ExternalTargets"
# A backslash inside a double-quoted YAML scalar. Only such an escape, as in
# "0u\x31", spells a key or a UID without its literal text, so a file the
# text filters skip must have one to hold what they look for.
_DOUBLE_QUOTED_ESCAPE = re.compile(r'"[^"\n]*\\')


class ExternalSolutionRef:
    """One stub of a logic file, and the solution it resolves to.

    ``index`` is the stub's library index and ``target`` the solution it names.
    Both are None until :func:`resolveExternalSolutionRefs` has run.
    ``problemType`` is the logic file's, set when the file's library is built.
    """

    def __init__(self, uid: int, libraryLogicIndex: int, srcName: str, hardwarePredicate: Any) -> None:
        """Record a stub as its logic file declares it.

        Args:
            uid: The ExternalUID, the SolutionUID of the solution to run.
            libraryLogicIndex: The stub's SolutionIndex in its logic file.
            srcName: The logic file.
            hardwarePredicate: The hardware predicate of the logic file's
                solutions, from its architecture, CUCount and DeviceNames.

        Returns:
            None.

        Raises:
            None.
        """
        self.uid = uid
        self.libraryLogicIndex = libraryLogicIndex
        self.srcName = srcName
        self.hardwarePredicate = hardwarePredicate
        self.problemType = None
        self.index: Optional[int] = None
        self.target = None

    def describe(self) -> str:
        """Name the stub for an error message.

        Args:
            None.

        Returns:
            The logic file, the stub's SolutionIndex and its ExternalUID.

        Raises:
            None.
        """
        return (f"{self.srcName}: SolutionIndex {self.libraryLogicIndex} "
                f"(ExternalUID {encode_solution_uid(self.uid)})")


def isExternalStub(solutionState: Any) -> bool:
    """Tell whether a ``Solutions`` entry of a logic file is a stub.

    Args:
        solutionState: One entry of a logic file's ``Solutions`` list.

    Returns:
        True when the entry has an ``ExternalUID``.

    Raises:
        None.
    """
    return isinstance(solutionState, dict) and EXTERNAL_UID_KEY in solutionState


def splitExternalStubs(solutionStates: Iterable[Any], srcFile: str) -> Tuple[List[Any], List[Tuple[int, int]]]:
    """Separate a logic file's stubs from its solutions.

    Args:
        solutionStates: The logic file's ``Solutions`` list.
        srcFile: The logic file, for error messages.

    Returns:
        The solutions, in their order, and ``(SolutionIndex, ExternalUID)``
        for each stub.

    Raises:
        ValueError: If an entry has both a SolutionUID and an ExternalUID, if a
            stub has a key other than SolutionIndex and ExternalUID, lacks a
            SolutionIndex or has a malformed or zero ExternalUID, or, when the
            file has stubs, if an entry has no SolutionIndex or two entries
            share one.
    """
    solutions: List[Any] = []
    stubs: List[Tuple[int, int]] = []
    for position, solutionState in enumerate(solutionStates):
        if not isExternalStub(solutionState):
            solutions.append(solutionState)
            continue
        where = f"{srcFile}: Solutions entry {position}"
        if "SolutionUID" in solutionState:
            raise ValueError(f"{where} has both a SolutionUID and an ExternalUID; "
                             "a solution has one or the other")
        extra = sorted(set(solutionState) - STUB_KEYS)
        if extra:
            raise ValueError(f"{where} has an ExternalUID, so it may hold only SolutionIndex "
                             f"and ExternalUID, but it also has {', '.join(extra)}")
        index = solutionState.get("SolutionIndex")
        if type(index) is not int or index < 0:
            raise ValueError(f"{where} has an ExternalUID but no valid SolutionIndex")
        try:
            uid = decode_solution_uid(solutionState[EXTERNAL_UID_KEY])
        except (TypeError, ValueError) as error:
            raise ValueError(f"{where}: bad ExternalUID: {error}") from error
        if uid == 0:
            raise ValueError(f"{where}: ExternalUID 0u0 names no solution")
        stubs.append((index, uid))
    if stubs:
        # The rows of a file with stubs name entries by SolutionIndex. An entry
        # without one would get an index assigned after the stubs are split
        # off, which can be a stub's, so every entry must declare its own.
        seen = set()
        for position, solutionState in enumerate(solutionStates):
            index = solutionState.get("SolutionIndex") if isinstance(solutionState, dict) else None
            if type(index) is not int or index < 0:
                raise ValueError(f"{srcFile}: Solutions entry {position} has no valid SolutionIndex, "
                                 "which every entry of a file with ExternalUID stubs needs")
            if index in seen:
                raise ValueError(f"{srcFile}: SolutionIndex {index} is used twice, "
                                 "which a file with ExternalUID stubs cannot resolve")
            seen.add(index)
    return solutions, stubs


def _solutionStates(logicData: Any) -> List[Any]:
    """The ``Solutions`` list of a loaded logic file.

    Args:
        logicData: A loaded logic file, dict or list format, or its
            ``Solutions`` list.

    Returns:
        Its ``Solutions`` entries; empty when it has none.

    Raises:
        None.
    """
    if isinstance(logicData, dict):
        return logicData.get("Solutions") or []
    if isinstance(logicData, list) and logicData and all(isinstance(s, dict) for s in logicData):
        return logicData
    if isinstance(logicData, list) and len(logicData) > 5 and isinstance(logicData[5], list):
        return logicData[5]
    return []


def _architectureName(logicData: Any) -> Optional[str]:
    """The ``ArchitectureName`` of a loaded logic file.

    Args:
        logicData: A loaded logic file, dict or list format.

    Returns:
        Its architecture, or None when it names none.

    Raises:
        None.
    """
    if isinstance(logicData, dict):
        return logicData.get("ArchitectureName")
    if isinstance(logicData, list) and len(logicData) > 2:
        arch = logicData[2]
        return arch.get("Architecture") if isinstance(arch, dict) else arch
    return None


def _decodedUid(text: Any) -> Optional[int]:
    """Decode a UID field, or give None when it is malformed.

    Args:
        text: The field's value.

    Returns:
        The UID, or None.

    Raises:
        None.
    """
    try:
        return decode_solution_uid(text)
    except (TypeError, ValueError):
        return None


def findExternalTargetFiles(keptFiles: Iterable[str],
                            droppedFiles: Iterable[str]) -> Dict[str, FrozenSet[int]]:
    """Find the dropped logic files that hold a solution a kept stub names.

    A build for some variants of an architecture drops the other variants'
    logic files before it resolves stubs, and a kept stub can name a solution
    of a dropped file. That file is still loaded, but for these solutions only
    (see ``MasterSolutionLibrary.retainOnlySolutionsWithUids``), so the build
    still dispatches only the variants it was asked for.

    Only files whose text names ``ExternalUID``, or one of the wanted UIDs, or
    that have an escape in a double-quoted scalar, are parsed: the escape is
    the only way to spell a key or UID without its literal text. A stub whose
    target no dropped file has is left for stub resolution to report, as a
    malformed stub is left for the parse.

    Args:
        keptFiles: The logic files the build keeps.
        droppedFiles: The logic files it does not.

    Returns:
        Each dropped file that stores the SolutionUID of a kept stub of its
        architecture, with those UIDs.

    Raises:
        OSError: If a file cannot be read.
        yaml.YAMLError: If a file that may hold a stub or a target is not YAML.
    """
    wanted: Dict[str, Set[int]] = {}
    for path in keptFiles:
        with open(path, "r") as f:
            text = f.read()
        if EXTERNAL_UID_KEY not in text and not _DOUBLE_QUOTED_ESCAPE.search(text):
            continue
        data = load_yaml_stream(path, yaml.CSafeLoader)
        for entry in _solutionStates(data):
            uid = _decodedUid(entry.get(EXTERNAL_UID_KEY)) if isExternalStub(entry) else None
            if uid:
                wanted.setdefault(_architectureName(data), set()).add(uid)
    if not wanted:
        return {}

    payloads = sorted({encode_solution_uid(uid)[2:] for uids in wanted.values() for uid in uids})
    mention = re.compile(r"0[uU](?:" + "|".join(map(re.escape, payloads)) + r")(?![0-9A-Za-z])")
    rv: Dict[str, FrozenSet[int]] = {}
    for path in droppedFiles:
        with open(path, "r") as f:
            text = f.read()
        if not mention.search(text) and not _DOUBLE_QUOTED_ESCAPE.search(text):
            continue
        data = load_yaml_stream(path, yaml.CSafeLoader)
        uids = wanted.get(_architectureName(data), set())
        held = {_decodedUid(entry.get("SolutionUID")) for entry in _solutionStates(data)
                if isinstance(entry, dict) and not isExternalStub(entry)}
        if uids & held:
            rv[path] = frozenset(uids & held)
    return rv


def rejectExternalStubs(logicData: Any, srcFile: str, tool: str) -> None:
    """Fail when a logic file handed to a tool that rewrites solutions has stubs.

    Merging, updating, retuning and extracting work on full solution entries
    and renumber them, which would drop a stub or detach it from its
    ExactLogic rows.

    Args:
        logicData: A loaded logic file, dict or list format, or its
            ``Solutions`` list.
        srcFile: The logic file, for the error message.
        tool: The tool's name, for the error message.

    Returns:
        None.

    Raises:
        ValueError: If any ``Solutions`` entry has an ExternalUID.
    """
    stubs = [s.get("SolutionIndex") for s in _solutionStates(logicData) if isExternalStub(s)]
    if stubs:
        raise ValueError(f"{srcFile}: {tool} does not support ExternalUID stubs, and this file "
                         f"has them at SolutionIndex {', '.join(map(str, stubs))}")


def _chipIdScope(predicate: Any) -> FrozenSet[int]:
    """Read the PCI chip IDs a hardware predicate accepts.

    Args:
        predicate: A ``Hardware.HardwarePredicate`` tree.

    Returns:
        The chip IDs it accepts, empty for any.

    Raises:
        None.
    """
    chipIds = set()
    pending = [predicate]
    while pending:
        node = pending.pop()
        if isinstance(node, (list, tuple)):
            pending.extend(node)
            continue
        tag = getattr(node, "tag", None)
        if tag == "PciChipId":
            chipIds.add(node.value)
        elif tag in ("AMDGPU", "And", "Or"):
            pending.append(node.value)
    return frozenset(chipIds)


def _chipIdsServing(chipId: int) -> FrozenSet[int]:
    """The chip IDs whose libraries a device with ``chipId`` may run.

    Args:
        chipId: PCI chip ID of the device.

    Returns:
        ``chipId`` and every chip ID it falls back to, directly or not.

    Raises:
        None.
    """
    from .Hardware import _CHIP_ID_FALLBACK_GRAPH

    served = set()
    pending = [chipId]
    while pending:
        current = pending.pop()
        if current not in served:
            served.add(current)
            pending.extend(_CHIP_ID_FALLBACK_GRAPH.get(current, ()))
    return frozenset(served)


def _problemTypeState(problemType: Any) -> Dict[str, Any]:
    """The state of a ProblemType that a stub and its target must share.

    Every attribute is compared, not only ``StateKeys``: attributes such as
    ``int4EncodingA``, ``scaleZeroPointA`` and ``scaleBlockSizesA`` are not
    written to the library but still become problem predicates.

    Args:
        problemType: A ``Contractions.ProblemType``, or its state.

    Returns:
        Its state without ``mxScaleFormat``, which each solution sets and a
        logic file's own ProblemType does not have.

    Raises:
        None.
    """
    if isinstance(problemType, dict):
        rv = dict(problemType)
    else:
        keys = set(type(problemType).StateKeys) | set(vars(problemType))
        rv = {key: _comparableState(getattr(problemType, key, None)) for key in keys}
    rv.pop("mxScaleFormat", None)
    return rv


def _comparableState(value: Any) -> Any:
    """The state of a ProblemType attribute, in a form that compares by value.

    Args:
        value: The attribute.

    Returns:
        ``state(value)``, with a set's states sorted so two equal sets compare
        equal whatever their iteration order.

    Raises:
        None.
    """
    if isinstance(value, (set, frozenset)):
        return sorted((state(v) for v in value), key=repr)
    return state(value)


def checkExternalTarget(ref: ExternalSolutionRef, target: Any) -> None:
    """Check that a stub may run the solution its ExternalUID names.

    The target needs a SolutionUID stored in its logic file, because a UID
    drawn for one build is not the one the next build draws. Its logic file
    must have the stub file's ProblemType, and every chip ID the stub's file
    names must be the target's or one it falls back to (a 75a3 library may name
    a 75a0 solution, not the reverse). CUCount is not compared: the stub's own
    file decides the CU counts it serves, as a file's CUCount decides for its
    solutions.

    Args:
        ref: The stub.
        target: The solution its ExternalUID names.

    Returns:
        None.

    Raises:
        ValueError: If the target does not qualify.
    """
    targetName = f"{target.srcName} SolutionIndex {target.libraryLogicIndex}"
    if not getattr(target, "solutionUidStored", True):
        raise ValueError(f"{ref.describe()} names {targetName}, whose SolutionUID is drawn "
                         "for this build; the target must store its SolutionUID")
    if ref.problemType is not None:
        theirs = getattr(target, "libraryProblemType", target.problemType)
        mine, theirs = _problemTypeState(ref.problemType), _problemTypeState(theirs)
        differ = sorted(k for k in set(mine) | set(theirs) if mine.get(k) != theirs.get(k))
        if differ:
            raise ValueError(f"{ref.describe()} names {targetName}, which is for another "
                             f"ProblemType ({', '.join(differ)} differ)")
    refChips = _chipIdScope(ref.hardwarePredicate)
    targetChips = _chipIdScope(target.hardwarePredicate)
    if targetChips:
        unserved = sorted(c for c in refChips if not (_chipIdsServing(c) & targetChips))
        if not refChips or unserved:
            names = ", ".join(f"{c:x}" for c in unserved) if unserved else "any chip ID"
            raise ValueError(f"{ref.describe()} names {targetName}, which is for chip IDs "
                             f"{', '.join(f'{c:x}' for c in sorted(targetChips))}; {names} "
                             "neither matches nor falls back to them")


def resolveExternalSolutionRefs(masterLibraries: Dict[str, Any], uidMappingPerArch: Dict[str, Dict[int, int]],
                                requireTargetInStubFile: bool = False) -> int:
    """Resolve every stub and give each one a library index.

    Runs after :func:`buildSolutionUidMappings`, so the UIDs are settled. A
    stub resolves through its architecture's UID map, to a solution of any
    logic file of that architecture. Stub indices start after the largest
    solution index of any architecture, so they never name a real solution.
    Each master's ``externalTargets`` is set to the target indices of its
    architecture's stubs, which the runtime reads before any shard loads.

    Args:
        masterLibraries: Assembled master library of each architecture.
        uidMappingPerArch: Map from UID to library index of each architecture.
        requireTargetInStubFile: Whether a stub's target must be in the
            stub's own library file or in the master. A lazy YAML library
            cannot read the index-to-file mapping, so it loads a file only
            when a query reaches it by name, and a stub cannot load its
            target's file.

    Returns:
        The number of stubs resolved.

    Raises:
        ValueError: If a stub's ExternalUID names no solution of its
            architecture, or names one it may not run, or one in another
            file when ``requireTargetInStubFile``. Every unresolved stub is
            listed.
    """
    nextIndex = 0
    refs: Dict[int, ExternalSolutionRef] = {}
    unresolved: List[str] = []
    for archName, masterLibrary in masterLibraries.items():
        libraries = (masterLibrary, *masterLibrary.lazyLibraries.values())
        byIndex = {s.index: s for library in libraries for s in library.solutions.values()}
        holder = {s.index: library for library in libraries for s in library.solutions.values()}
        if byIndex:
            nextIndex = max(nextIndex, max(byIndex) + 1)
        uidMapping = uidMappingPerArch.get(archName, {})
        targets: Set[int] = set()
        for library in libraries:
            for ref in getattr(library, "externals", ()):
                index = uidMapping.get(ref.uid)
                if index is None:
                    unresolved.append(f"{ref.describe()}: no {archName} solution has this SolutionUID")
                    continue
                try:
                    checkExternalTarget(ref, byIndex[index])
                except ValueError as error:
                    unresolved.append(str(error))
                    continue
                if requireTargetInStubFile and holder[index] not in (library, masterLibrary):
                    unresolved.append(
                        f"{ref.describe()} names a solution of {byIndex[index].srcName}; a lazy YAML "
                        "library cannot load another file for a stub, so build it as MessagePack "
                        "or without lazy loading")
                    continue
                ref.target = byIndex[index]
                refs[id(ref)] = ref
                targets.add(index)
        masterLibrary.externalTargets = sorted(targets)
    if unresolved:
        raise ValueError("Unresolved ExternalUID:\n  " + "\n  ".join(unresolved))
    for ref in sorted(refs.values(), key=lambda r: (r.srcName, r.libraryLogicIndex)):
        ref.index = nextIndex
        nextIndex += 1
    return len(refs)


def externalsState(refs: Iterable[ExternalSolutionRef]) -> List[int]:
    """The ``externals`` field a library file writes for its stubs.

    Args:
        refs: The library's stubs, all resolved.

    Returns:
        Stub index, target index, stub index, ... in stub index order.

    Raises:
        ValueError: If a stub has not been resolved.
    """
    pairs = []
    for ref in refs:
        if ref.index is None or ref.target is None:
            raise ValueError(f"{ref.describe()} was written before it was resolved")
        pairs.append((ref.index, ref.target.index))
    return [value for pair in sorted(pairs) for value in pair]
