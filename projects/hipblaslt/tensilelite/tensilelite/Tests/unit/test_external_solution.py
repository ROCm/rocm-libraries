# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""ExternalUID stubs: a logic file naming another file's solution by its SolutionUID."""

from __future__ import annotations

import copy
import os
import types
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

pytestmark = pytest.mark.unit

from tensilelite import LibraryIO
from tensilelite.Common import IsaVersion, state
from tensilelite.Common.Capabilities import makeIsaInfoMap
from tensilelite.Common.GlobalParameters import assignGlobalParameters, globalParameters
from tensilelite.ExternalSolution import (
    EXTERNAL_TARGETS_SHARD_SUFFIX,
    ExternalSolutionRef,
    _chipIdScope,
    checkExternalTarget,
    externalsState,
    findExternalTargetFiles,
    isExternalStub,
    rejectExternalStubs,
    resolveExternalSolutionRefs,
    splitExternalStubs,
)
from tensilelite.Hardware import HardwarePredicate
from tensilelite.SolutionIdGen import decode_solution_uid
from tensilelite.SolutionLibrary import PredicateLibrary
from tensilelite.Toolchain.Assembly import makeAssemblyToolchain
from tensilelite.Toolchain.Validators import ToolchainDefaults, validateToolchain
from tensilelite.create_library import run as createLibrary

POOL_FILE = os.path.join(os.path.dirname(__file__), "test_data", "solution_pool_gfx950.yaml")
GFX950 = (9, 5, 0)
TARGET_UID = "0u4q"


def _predicate(cuCount: Optional[int] = None, deviceNames: Optional[List[str]] = None) -> HardwarePredicate:
    """A gfx950 hardware predicate.

    Args:
        cuCount: CUCount the logic file names, or None.
        deviceNames: DeviceNames the logic file names, or None.

    Returns:
        The predicate TensileCreateLibrary builds for that logic file.

    Raises:
        None.
    """
    return HardwarePredicate.FromHardware(GFX950, cuCount, deviceNames)


def _ref(cuCount: Optional[int] = None, deviceNames: Optional[List[str]] = None) -> ExternalSolutionRef:
    """A stub of a gfx950 logic file.

    Args:
        cuCount: The stub file's CUCount.
        deviceNames: The stub file's DeviceNames.

    Returns:
        An unresolved stub naming TARGET_UID.

    Raises:
        None.
    """
    return ExternalSolutionRef(decode_solution_uid(TARGET_UID), 3, "stub.yaml", _predicate(cuCount, deviceNames))


def _target(cuCount: Optional[int] = None, deviceNames: Optional[List[str]] = None, stored: bool = True,
            problemType: Optional[Dict[str, Any]] = None) -> types.SimpleNamespace:
    """A solution record a stub may name.

    Args:
        cuCount: The target file's CUCount.
        deviceNames: The target file's DeviceNames.
        stored: Whether the target's logic file stores its SolutionUID.
        problemType: The target's problem type state.

    Returns:
        A stand-in with the attributes a library record has.

    Raises:
        None.
    """
    return types.SimpleNamespace(
        srcName="target.yaml", libraryLogicIndex=0, index=7, solutionUidStored=stored,
        problemType=problemType or {"transA": True}, hardwarePredicate=_predicate(cuCount, deviceNames))


# --- splitExternalStubs ------------------------------------------------------------------


def test_a_file_without_stubs_is_returned_as_is() -> None:
    """A file without stubs keeps every entry, duplicates included.

    Returns:
        None.

    Raises:
        AssertionError: If the behavior differs.
    """
    states = [{"SolutionIndex": 0}, {"SolutionIndex": 0}]
    solutions, stubs = splitExternalStubs(states, "f.yaml")
    assert solutions == states
    assert stubs == []


def test_a_stub_is_split_out_with_its_index_and_uid() -> None:
    """A stub leaves the solutions and reports its index and decoded UID.

    Returns:
        None.

    Raises:
        AssertionError: If the behavior differs.
    """
    states = [{"SolutionIndex": 0, "SolutionUID": "0u1"}, {"SolutionIndex": 1, "ExternalUID": "0U4q"}]
    solutions, stubs = splitExternalStubs(states, "f.yaml")
    assert solutions == states[:1]
    assert stubs == [(1, decode_solution_uid("0u4q"))]
    assert isExternalStub(states[1]) and not isExternalStub(states[0]) and not isExternalStub(None)


@pytest.mark.parametrize(
    "entry, message",
    [
        ({"SolutionIndex": 1, "ExternalUID": "0u4q", "SolutionUID": "0u5"}, "both a SolutionUID and an ExternalUID"),
        ({"SolutionIndex": 1, "ExternalUID": "0u4q", "MacroTile0": 64}, "it also has MacroTile0"),
        ({"ExternalUID": "0u4q"}, "no valid SolutionIndex"),
        ({"SolutionIndex": -1, "ExternalUID": "0u4q"}, "no valid SolutionIndex"),
        ({"SolutionIndex": 1, "ExternalUID": "4q"}, "bad ExternalUID"),
        ({"SolutionIndex": 1, "ExternalUID": 5}, "bad ExternalUID"),
        ({"SolutionIndex": 1, "ExternalUID": "0u0"}, "names no solution"),
    ],
)
def test_a_malformed_stub_is_rejected(entry: Dict[str, Any], message: str) -> None:
    """Each malformed stub fails with a message naming the problem.

    Args:
        entry: The malformed stub.
        message: Text the error must contain.

    Returns:
        None.

    Raises:
        AssertionError: If the behavior differs.
    """
    with pytest.raises(ValueError, match=message):
        splitExternalStubs([{"SolutionIndex": 0}, entry], "f.yaml")


def test_a_file_with_stubs_cannot_reuse_a_solution_index() -> None:
    """A file with stubs looks rows up by SolutionIndex, so an index may not repeat.

    Returns:
        None.

    Raises:
        AssertionError: If the behavior differs.
    """
    states = [{"SolutionIndex": 1}, {"SolutionIndex": 1, "ExternalUID": "0u4q"}]
    with pytest.raises(ValueError, match="SolutionIndex 1 is used twice"):
        splitExternalStubs(states, "f.yaml")


@pytest.mark.parametrize("missing", [{}, {"SolutionIndex": None}, {"SolutionIndex": -1}])
def test_a_file_with_stubs_needs_every_solution_index(missing: Dict[str, Any]) -> None:
    """An entry without its own SolutionIndex cannot share a file with stubs.

    Index repair would give it the next free index, which can be a stub's, and
    the rows would then run the stub's target in its place.

    Args:
        missing: The entry's SolutionIndex, absent or invalid.

    Returns:
        None.

    Raises:
        AssertionError: If the behavior differs.
    """
    states = [{"SolutionIndex": 1}, missing, {"SolutionIndex": 2, "ExternalUID": "0u4q"}]
    with pytest.raises(ValueError, match="entry 1 has no valid SolutionIndex"):
        splitExternalStubs(states, "f.yaml")
    solutions, _ = splitExternalStubs(states[1:2], "f.yaml")
    assert solutions == [missing], "a file without stubs keeps its index repair"


# --- checkExternalTarget -----------------------------------------------------------------


def test_chip_id_scope_reads_the_chip_ids() -> None:
    """The chip IDs come out of a file's hardware predicate, past its CUCount.

    Returns:
        None.

    Raises:
        AssertionError: If the behavior differs.
    """
    assert _chipIdScope(_predicate()) == frozenset()
    assert _chipIdScope(_predicate(256, ["Device 75a3"])) == frozenset({0x75A3})
    assert _chipIdScope(_predicate(None, ["Device 75a0", "Device 75a2"])) == frozenset({0x75A0, 0x75A2})


def test_a_75a3_stub_may_name_a_75a0_solution() -> None:
    """A 75a3 file may run a 75a0 solution, which 75a3 falls back to.

    Returns:
        None.

    Raises:
        AssertionError: If the behavior differs.
    """
    checkExternalTarget(_ref(deviceNames=["Device 75a3"]), _target(deviceNames=["Device 75a0"]))


def test_a_stub_may_name_a_solution_for_its_own_chip_or_any_chip() -> None:
    """A target for the stub's own chip, or for any chip, is accepted.

    Returns:
        None.

    Raises:
        AssertionError: If the behavior differs.
    """
    checkExternalTarget(_ref(deviceNames=["Device 75a3"]), _target(deviceNames=["Device 75a3"]))
    checkExternalTarget(_ref(deviceNames=["Device 75a3"]), _target())
    checkExternalTarget(_ref(), _target())


def test_a_75a0_stub_may_not_name_a_75a3_solution() -> None:
    """Fallback runs one way only: 75a0 may not run a 75a3 solution.

    Returns:
        None.

    Raises:
        AssertionError: If the behavior differs.
    """
    with pytest.raises(ValueError, match="75a0 neither matches nor falls back"):
        checkExternalTarget(_ref(deviceNames=["Device 75a0"]), _target(deviceNames=["Device 75a3"]))


def test_a_stub_for_any_chip_may_not_name_a_chip_specific_solution() -> None:
    """A stub for any chip may not run a solution limited to one chip.

    Returns:
        None.

    Raises:
        AssertionError: If the behavior differs.
    """
    with pytest.raises(ValueError, match="any chip ID neither matches"):
        checkExternalTarget(_ref(), _target(deviceNames=["Device 75a0"]))


@pytest.mark.parametrize("stubCu, targetCu", [(256, 256), (256, None), (None, 256), (128, 256), (None, None)])
def test_cu_count_does_not_limit_the_target(stubCu: Optional[int], targetCu: Optional[int]) -> None:
    """A stub may name a target whatever the CUCount of either file.

    Args:
        stubCu: The stub file's CUCount.
        targetCu: The target file's CUCount.

    Returns:
        None.

    Raises:
        AssertionError: If the behavior differs.
    """
    checkExternalTarget(_ref(stubCu, ["Device 75a3"]), _target(targetCu, ["Device 75a0"]))


def test_a_target_whose_uid_is_drawn_for_the_build_is_rejected() -> None:
    """Only a UID stored in a logic file can be named, never one drawn for the build.

    Returns:
        None.

    Raises:
        AssertionError: If the behavior differs.
    """
    with pytest.raises(ValueError, match="drawn for this build"):
        checkExternalTarget(_ref(), _target(stored=False))


def test_a_target_of_another_problem_type_is_rejected() -> None:
    """The target's file must have the stub's file ProblemType.

    Returns:
        None.

    Raises:
        AssertionError: If the behavior differs.
    """
    ref = _ref()
    ref.problemType = {"transA": False, "mxScaleFormat": 1}
    with pytest.raises(ValueError, match="another ProblemType"):
        checkExternalTarget(ref, _target(problemType={"transA": True}))
    ref.problemType = {"transA": True, "mxScaleFormat": 1}
    checkExternalTarget(ref, _target(problemType={"transA": True, "mxScaleFormat": 2}))


# --- resolveExternalSolutionRefs on stand-ins --------------------------------------------


def _master(solutions: List[Any], externals: List[ExternalSolutionRef], lazy: Optional[Dict[str, Any]] = None) -> Any:
    """A master library holding only what the resolver reads.

    Args:
        solutions: Real solutions of the master.
        externals: Stubs of the master.
        lazy: Lazy libraries by name.

    Returns:
        The stand-in master.

    Raises:
        None.
    """
    return types.SimpleNamespace(solutions={s.index: s for s in solutions}, externals=externals,
                                 lazyLibraries=lazy or {})


def test_stubs_get_indices_after_every_architectures_solutions() -> None:
    """Stub indices start after the largest real index of every architecture.

    Returns:
        None.

    Raises:
        AssertionError: If the behavior differs.
    """
    target = _target()
    first, second = _ref(), _ref()
    second.libraryLogicIndex = 1
    shard = _master([], [first, second])
    masters = {"gfx942": _master([types.SimpleNamespace(index=20)], []),
               "gfx950": _master([target], [], {"shard": shard})}
    count = resolveExternalSolutionRefs(masters, {"gfx950": {decode_solution_uid(TARGET_UID): 7}})
    assert count == 2
    assert (second.index, first.index) == (21, 22)
    assert first.target is target and second.target is target
    assert externalsState(shard.externals) == [21, 7, 22, 7]
    assert masters["gfx950"].externalTargets == [7]
    assert masters["gfx942"].externalTargets == []


def test_a_stub_shared_by_two_libraries_gets_one_index() -> None:
    """A stub reached from two libraries is resolved once and gets one index.

    Returns:
        None.

    Raises:
        AssertionError: If the behavior differs.
    """
    target, ref = _target(), _ref()
    masters = {"gfx950": _master([target], [ref], {"shard": _master([], [ref])})}
    assert resolveExternalSolutionRefs(masters, {"gfx950": {decode_solution_uid(TARGET_UID): 7}}) == 1
    assert ref.index == 8


def test_a_lazy_yaml_stub_may_not_name_another_files_solution() -> None:
    """With requireTargetInStubFile, a target in another shard is rejected.

    Returns:
        None.

    Raises:
        AssertionError: If the behavior differs.
    """
    ref = _ref()
    masters = {"gfx950": _master([], [], {"stub": _master([], [ref]), "target": _master([_target()], [])})}
    uids = {"gfx950": {decode_solution_uid(TARGET_UID): 7}}
    with pytest.raises(ValueError, match="stub.yaml: SolutionIndex 3 .* names a solution of target.yaml; "
                                         "a lazy YAML library cannot load another file"):
        resolveExternalSolutionRefs(masters, uids, requireTargetInStubFile=True)
    assert ref.index is None
    assert resolveExternalSolutionRefs(masters, uids) == 1


def test_a_lazy_yaml_stub_may_name_its_own_files_or_the_masters_solution() -> None:
    """With requireTargetInStubFile, a target in the stub's shard or the master resolves.

    Returns:
        None.

    Raises:
        AssertionError: If the behavior differs.
    """
    ownFile, master = _ref(), _ref()
    master.uid = decode_solution_uid("0u4r")
    inMaster = _target()
    inMaster.index = 8
    masters = {"gfx950": _master([inMaster], [], {"stub": _master([_target()], [ownFile, master])})}
    uids = {"gfx950": {decode_solution_uid(TARGET_UID): 7, decode_solution_uid("0u4r"): 8}}
    assert resolveExternalSolutionRefs(masters, uids, requireTargetInStubFile=True) == 2
    assert ownFile.target.index == 7 and master.target is inMaster


def test_every_unresolved_stub_is_listed() -> None:
    """The error lists every unresolved stub, not just the first.

    Returns:
        None.

    Raises:
        AssertionError: If the behavior differs.
    """
    first, second = _ref(), _ref()
    second.srcName = "other.yaml"
    masters = {"gfx950": _master([_target()], [first, second])}
    with pytest.raises(ValueError) as error:
        resolveExternalSolutionRefs(masters, {"gfx942": {decode_solution_uid(TARGET_UID): 7}})
    assert "stub.yaml: SolutionIndex 3 (ExternalUID 0u4q): no gfx950 solution" in str(error.value)
    assert "other.yaml" in str(error.value)


def test_a_stub_its_target_disqualifies_is_listed_with_the_unresolved() -> None:
    """A target the stub may not run is listed with the unresolved stubs, not alone.

    Returns:
        None.

    Raises:
        AssertionError: If either stub is missing from the error.
    """
    disqualified, unknown = _ref(), _ref()
    unknown.uid = decode_solution_uid("0u4r")
    unknown.srcName = "other.yaml"
    masters = {"gfx950": _master([_target(stored=False)], [disqualified, unknown])}
    with pytest.raises(ValueError) as error:
        resolveExternalSolutionRefs(masters, {"gfx950": {decode_solution_uid(TARGET_UID): 7}})
    assert "stub.yaml: SolutionIndex 3 (ExternalUID 0u4q) names target.yaml" in str(error.value)
    assert "drawn for this build" in str(error.value)
    assert "other.yaml: SolutionIndex 3 (ExternalUID 0u4r): no gfx950 solution" in str(error.value)


def test_a_stub_is_not_written_before_it_is_resolved() -> None:
    """Writing an unresolved stub fails rather than writing a bad index.

    Returns:
        None.

    Raises:
        AssertionError: If the behavior differs.
    """
    with pytest.raises(ValueError, match="written before it was resolved"):
        externalsState([_ref()])


# --- LibraryIO checks --------------------------------------------------------------------


def test_stubs_need_a_matching_library_of_a_real_architecture() -> None:
    """Stubs are allowed only in Matching libraries of a non-fallback architecture.

    Returns:
        None.

    Raises:
        AssertionError: If the behavior differs.
    """
    data = {"ArchitectureName": "gfx950", "CUCount": None, "LibraryType": "Matching"}
    assert LibraryIO._externalRefs(data, [], "f.yaml") == []
    refs = LibraryIO._externalRefs(dict(data, DeviceNames=["Device 75a3"]), [(2, 5)], "f.yaml")
    assert (refs[0].uid, refs[0].libraryLogicIndex, refs[0].srcName) == (5, 2, "f.yaml")
    assert _chipIdScope(refs[0].hardwarePredicate) == frozenset({0x75A3})
    with pytest.raises(ValueError, match="matching-table library"):
        LibraryIO._externalRefs(dict(data, LibraryType="FreeSize"), [(2, 5)], "f.yaml")
    with pytest.raises(ValueError, match="fallback library"):
        LibraryIO._externalRefs(dict(data, ArchitectureName="fallback"), [(2, 5)], "f.yaml")


# --- Two logic files through TensileCreateLibrary's loader --------------------------------


@pytest.fixture(scope="module")
def pool_env() -> types.SimpleNamespace:
    """GPU-free assembler and ISA map for the gfx950 pool logic file.

    Returns:
        The fixture's namespace.

    Raises:
        RuntimeError: If the toolchain cannot be found.
    """
    cxxCompiler, _cCompiler, offloadBundler = validateToolchain(
        ToolchainDefaults.CXX_COMPILER, ToolchainDefaults.C_COMPILER, ToolchainDefaults.OFFLOAD_BUNDLER)
    isaInfoMap = makeIsaInfoMap([IsaVersion(*GFX950)], cxxCompiler)
    assignGlobalParameters({}, isaInfoMap)
    assembler = makeAssemblyToolchain(cxxCompiler, offloadBundler, "default").assembler
    return types.SimpleNamespace(assembler=assembler, isaInfoMap=isaInfoMap)


@pytest.fixture(autouse=True)
def _sequential_cpu_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Parse in this process, so the test does not depend on worker start-up.

    Args:
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        None.
    """
    monkeypatch.setitem(globalParameters, "CpuThreads", 1)


def _write_logic(path: Path, deviceNames: List[str], solutions: List[Any], size: List[int],
                 problemType: Optional[Dict[str, Any]] = None) -> str:
    """Write a variant of the gfx950 pool logic file.

    Args:
        path: Where to write it.
        deviceNames: Its DeviceNames.
        solutions: Its Solutions list.
        size: The one ExactLogic row's size, which selects SolutionIndex 0.
        problemType: Keys to set in its ProblemType.

    Returns:
        The path, as a string.

    Raises:
        None.
    """
    logic = LibraryIO.read(POOL_FILE, customizedLoader=True)
    logic[3] = deviceNames
    logic[4].update(problemType or {})
    logic[5] = solutions
    logic[7] = [[size, [0, 1.0]]]
    LibraryIO.writeYAML(str(path), logic, explicit_start=False, explicit_end=False)
    return str(path)


def _pool_solution(uid: str) -> Dict[str, Any]:
    """The pool logic file's solution, with a stored SolutionUID.

    Args:
        uid: The SolutionUID to store.

    Returns:
        A copy of the solution state.

    Raises:
        None.
    """
    solution = copy.deepcopy(LibraryIO.read(POOL_FILE, customizedLoader=True)[5][0])
    solution["SolutionUID"] = uid
    return solution


def _load(files: List[str], pool_env: types.SimpleNamespace) -> tuple:
    """Load logic files as TensileCreateLibrary does, up to the stub resolution.

    Args:
        files: Logic files.
        pool_env: Toolchain fixture.

    Returns:
        The master libraries and each architecture's UID map.

    Raises:
        ValueError: As resolveExternalSolutionRefs does.
    """
    args = {"Architecture": "gfx950", "LazyLibraryLoading": True, "CodeObjectVersion": "default"}
    _, masters, _ = createLibrary.generateLogicDataAndSolutions(files, args, pool_env.assembler,
                                                                  pool_env.isaInfoMap)
    uidMaps = createLibrary.buildSolutionUidMappings(masters)
    return masters, uidMaps


def _table_indices(node: Any) -> List[int]:
    """The solution indices the matching-table rows of a written library tree name.

    Args:
        node: The written state of a library, or of a part of one.

    Returns:
        The ``index`` of every row of every ``Matching`` table, in tree order.

    Raises:
        None.
    """
    if isinstance(node, dict):
        if node.get("type") == "Matching":
            return [row["index"] for row in node["table"]]
        return [i for value in node.values() for i in _table_indices(value)]
    if isinstance(node, (list, tuple)):
        return [i for value in node for i in _table_indices(value)]
    return []


def test_a_75a3_file_runs_a_75a0_solution_through_a_stub(pool_env: types.SimpleNamespace,
                                                         tmp_path: Path) -> None:
    """Two logic files: the 75a3 stub runs the 75a0 file's solution, built once.

    Args:
        pool_env: Assembler and ISA map for gfx950.
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the behavior differs.
    """
    target = _write_logic(tmp_path / "a_75a0.yaml", ["Device 75a0"], [_pool_solution(TARGET_UID)],
                          [768, 3072, 1, 3840, 768, 768, 3840, 3840])
    stub = _write_logic(tmp_path / "b_75a3.yaml", ["Device 75a3"],
                        [{"SolutionIndex": 0, "ExternalUID": TARGET_UID}],
                        [512, 512, 1, 512, 512, 512, 512, 512])
    masters, uidMaps = _load([target, stub], pool_env)
    assert createLibrary.resolveExternalSolutionRefs(masters, uidMaps) == 1

    master = masters["gfx950"]
    shards = {name: lib for name, lib in master.lazyLibraries.items()}
    targetShard = next(lib for name, lib in shards.items() if "ID75a0" in name)
    stubShard = next(lib for name, lib in shards.items() if "ID75a3" in name)
    (solution,) = targetShard.solutions.values()
    assert uidMaps["gfx950"] == {decode_solution_uid(TARGET_UID): solution.index}
    assert stubShard.solutions == {}
    (ref,) = stubShard.externals
    assert ref.target is solution and ref.index == solution.index + 1

    written = state(stubShard)
    assert written["solutions"] == []
    assert written["externals"] == [ref.index, solution.index]
    assert _table_indices(written["library"]) == [ref.index]
    assert "externals" not in state(targetShard)
    assert createLibrary.buildMatchTable(masters) == {TARGET_UID: [target, 0]}

    LibraryIO.write(str(tmp_path / "stub"), written, "msgpack-indexed")
    import msgpack

    packed = msgpack.unpackb(zlib.decompress((tmp_path / "stub.dat.zlib").read_bytes()), raw=False,
                             strict_map_key=False)
    assert packed["externals"] == [ref.index, solution.index]
    assert packed["solutions_index"] == []


def test_a_filtered_out_file_is_kept_for_the_solutions_kept_stubs_name(tmp_path: Path) -> None:
    """A dropped file is kept when it stores a kept stub's ExternalUID for its architecture.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If another file is kept, or the provider is not.
    """
    def write(name: str, arch: str, solutions: List[Dict[str, Any]]) -> str:
        """Write a dict-format logic file.

        Args:
            name: Its file name.
            arch: Its ArchitectureName.
            solutions: Its Solutions list.

        Returns:
            Its path.

        Raises:
            OSError: If it cannot be written.
        """
        path = str(tmp_path / name)
        LibraryIO.writeYAML(path, {"ArchitectureName": arch, "LibraryType": "Matching",
                                   "Solutions": solutions})
        return path

    stub = write("stub.yaml", "gfx942", [{"SolutionIndex": 0, "ExternalUID": TARGET_UID}])
    plain = write("plain.yaml", "gfx942", [{"SolutionIndex": 0, "SolutionUID": "0u5"}])
    provider = write("provider.yaml", "gfx942",
                     [{"SolutionIndex": 0, "SolutionUID": "0u5"},
                      {"SolutionIndex": 1, "SolutionUID": TARGET_UID}])
    otherArch = write("other_arch.yaml", "gfx950", [{"SolutionIndex": 0, "SolutionUID": TARGET_UID}])
    longerUid = write("longer.yaml", "gfx942", [{"SolutionIndex": 0, "SolutionUID": TARGET_UID + "x"}])
    dropped = [plain, provider, otherArch, longerUid]

    assert findExternalTargetFiles([stub], dropped) == {
        provider: frozenset({decode_solution_uid(TARGET_UID)})}
    assert findExternalTargetFiles([plain], dropped) == {}

    # A YAML escape spells the UID, or the key, without its literal text.
    escapedUid = "".join(f"\\x{ord(c):02x}" for c in TARGET_UID)
    escaped = tmp_path / "escaped.yaml"
    escaped.write_text("ArchitectureName: gfx942\nLibraryType: Matching\nSolutions:\n"
                       f'- {{SolutionIndex: 0, SolutionUID: "{escapedUid}"}}\n')
    escapedStub = tmp_path / "escaped_stub.yaml"
    escapedStub.write_text("ArchitectureName: gfx942\nLibraryType: Matching\nSolutions:\n"
                           f'- {{SolutionIndex: 0, "External\\x55ID": {TARGET_UID}}}\n')
    assert findExternalTargetFiles([str(escapedStub)], [plain, str(escaped)]) == {
        str(escaped): frozenset({decode_solution_uid(TARGET_UID)})}


def test_a_file_kept_for_stub_targets_keeps_them_without_its_rows(
        pool_env: types.SimpleNamespace, tmp_path: Path) -> None:
    """The kept file contributes the stub's target and no dispatch.

    Args:
        pool_env: Assembler and ISA map for gfx950.
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the file's rows or other solutions are kept, or the
            stub does not resolve.
    """
    other = _pool_solution("0u5")
    target = dict(_pool_solution(TARGET_UID), SolutionIndex=1)
    provider = _write_logic(tmp_path / "a_75a0.yaml", ["Device 75a0"], [other, target],
                            [768, 3072, 1, 3840, 768, 768, 3840, 3840])
    stub = _write_logic(tmp_path / "b_75a3.yaml", ["Device 75a3"],
                        [{"SolutionIndex": 0, "ExternalUID": TARGET_UID}],
                        [512, 512, 1, 512, 512, 512, 512, 512])
    args = {"Architecture": "gfx950", "LazyLibraryLoading": True, "CodeObjectVersion": "default"}
    _, masters, mapping = createLibrary.generateLogicDataAndSolutions(
        [stub, provider], args, pool_env.assembler, pool_env.isaInfoMap,
        {provider: frozenset({decode_solution_uid(TARGET_UID)})})
    uidMaps = createLibrary.buildSolutionUidMappings(masters)
    assert createLibrary.resolveExternalSolutionRefs(masters, uidMaps) == 1

    master = masters["gfx950"]
    (targetName,) = [name for name in master.lazyLibraries if "ID75a0" in name]
    assert targetName.endswith(EXTERNAL_TARGETS_SHARD_SUFFIX + "_gfx950")
    targetShard = master.lazyLibraries[targetName]
    (solution,) = targetShard.solutions.values()
    assert solution.solutionUid == decode_solution_uid(TARGET_UID)
    assert state(targetShard)["library"] == {"type": "Problem", "rows": []}
    # The Mapping written for the architecture is how the runtime finds the
    # target's shard from the target's index.
    emitted = createLibrary.archLibraryMapping(mapping, "gfx950")
    assert emitted[max(i for i in emitted if i <= solution.index)] == targetName
    assert "ID75a0" not in str(state(master))

    (ref,) = next(lib for name, lib in master.lazyLibraries.items() if "ID75a3" in name).externals
    assert ref.target is solution


def test_two_empty_trees_merge_into_an_empty_tree() -> None:
    """Two files kept only for stub targets both have an empty tree.

    Returns:
        None.

    Raises:
        AssertionError: If the merge fails or adds a row.
    """
    tree = PredicateLibrary(tag="Hardware")
    tree.merge(PredicateLibrary(tag="Hardware"))
    assert tree.rows == []


def test_a_stub_naming_a_uid_no_file_has_fails_the_build(pool_env: types.SimpleNamespace,
                                                          tmp_path: Path) -> None:
    """A stub whose UID no file stores fails the build.

    Args:
        pool_env: Assembler and ISA map for gfx950.
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the behavior differs.
    """
    target = _write_logic(tmp_path / "a_75a0.yaml", ["Device 75a0"], [_pool_solution("0u5")],
                          [768, 3072, 1, 3840, 768, 768, 3840, 3840])
    stub = _write_logic(tmp_path / "b_75a3.yaml", ["Device 75a3"],
                        [{"SolutionIndex": 0, "ExternalUID": TARGET_UID}],
                        [512, 512, 1, 512, 512, 512, 512, 512])
    masters, uidMaps = _load([target, stub], pool_env)
    with pytest.raises(ValueError, match="b_75a3.yaml: SolutionIndex 0 \\(ExternalUID 0u4q\\)"):
        createLibrary.resolveExternalSolutionRefs(masters, uidMaps)


def test_a_75a0_file_cannot_run_a_75a3_solution(pool_env: types.SimpleNamespace, tmp_path: Path) -> None:
    """The fallback rule is applied to real logic files.

    Args:
        pool_env: Assembler and ISA map for gfx950.
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the behavior differs.
    """
    target = _write_logic(tmp_path / "a_75a3.yaml", ["Device 75a3"], [_pool_solution(TARGET_UID)],
                          [768, 3072, 1, 3840, 768, 768, 3840, 3840])
    stub = _write_logic(tmp_path / "b_75a0.yaml", ["Device 75a0"],
                        [{"SolutionIndex": 0, "ExternalUID": TARGET_UID}],
                        [512, 512, 1, 512, 512, 512, 512, 512])
    masters, uidMaps = _load([target, stub], pool_env)
    with pytest.raises(ValueError, match="neither matches nor falls back"):
        createLibrary.resolveExternalSolutionRefs(masters, uidMaps)


@pytest.mark.parametrize("problemType", [
    {"Int4EncodingA": "UnsignedBias8"},
    {"ScaleZeroPointA": True},
], ids=["int4-encoding", "scale-zero-point"])
def test_a_stub_of_a_file_whose_problem_predicates_differ_fails(
        pool_env: types.SimpleNamespace, tmp_path: Path, problemType: Dict[str, Any]) -> None:
    """A ProblemType key that is not written to the library still has to match.

    Args:
        pool_env: Assembler and ISA map for gfx950.
        tmp_path: Pytest temporary-directory fixture.
        problemType: The stub file's ProblemType keys that the target's lacks.

    Returns:
        None.

    Raises:
        AssertionError: If the stub resolves.
    """
    target = _write_logic(tmp_path / "a_75a0.yaml", ["Device 75a0"], [_pool_solution(TARGET_UID)],
                          [768, 3072, 1, 3840, 768, 768, 3840, 3840])
    stub = _write_logic(tmp_path / "b_75a3.yaml", ["Device 75a3"],
                        [{"SolutionIndex": 0, "ExternalUID": TARGET_UID}],
                        [512, 512, 1, 512, 512, 512, 512, 512], problemType)
    masters, uidMaps = _load([target, stub], pool_env)
    with pytest.raises(ValueError, match="which is for another ProblemType"):
        createLibrary.resolveExternalSolutionRefs(masters, uidMaps)


def test_an_entry_with_both_uids_fails_the_parse(pool_env: types.SimpleNamespace, tmp_path: Path) -> None:
    """An entry with both a SolutionUID and an ExternalUID fails the parse.

    Args:
        pool_env: Assembler and ISA map for gfx950.
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the behavior differs.
    """
    solution = _pool_solution(TARGET_UID)
    solution["ExternalUID"] = "0u5"
    bad = _write_logic(tmp_path / "bad.yaml", ["Device 75a0"], [solution], [768, 3072, 1, 3840, 768, 768, 3840, 3840])
    with pytest.raises(ValueError, match="both a SolutionUID and an ExternalUID"):
        _load([bad], pool_env)


_STUB = {"SolutionIndex": 1, "ExternalUID": TARGET_UID}


@pytest.mark.parametrize("logic", [
    {"Solutions": [{"SolutionIndex": 0}, _STUB]},
    [{"SolutionIndex": 0}, _STUB],
    ["v", "sched", "gfx950", [], {}, [{"SolutionIndex": 0}, _STUB]],
], ids=["dict", "solutions", "list"])
def test_a_tool_that_rewrites_solutions_rejects_stubs(logic: Any) -> None:
    """Every logic layout is searched for stubs.

    Args:
        logic: A logic file, or its Solutions list, holding one stub.

    Returns:
        None.

    Raises:
        AssertionError: If the stub is not reported.
    """
    with pytest.raises(ValueError, match="f.yaml: Tool does not support ExternalUID stubs.*SolutionIndex 1"):
        rejectExternalStubs(logic, "f.yaml", "Tool")


@pytest.mark.parametrize("logic", [
    {"Solutions": [{"SolutionIndex": 0}]},
    {"Solutions": None},
    ["v", "sched", "gfx950", [], {}, [{"SolutionIndex": 0}]],
    ["v", "sched"],
    None,
], ids=["dict", "dict-empty", "list", "short-list", "none"])
def test_a_logic_file_without_stubs_passes(logic: Any) -> None:
    """A file without stubs, or with no Solutions, is left to the tool.

    Args:
        logic: A loaded logic file without stubs.

    Returns:
        None.

    Raises:
        AssertionError: If a stub is reported.
    """
    rejectExternalStubs(logic, "f.yaml", "Tool")


def _stub_logic(tmp_path: Path) -> str:
    """Write a dict-format logic file whose second solution is a stub.

    Args:
        tmp_path: Directory to write into.

    Returns:
        The file's path.

    Raises:
        OSError: If the file cannot be written.
    """
    path = tmp_path / "stub.yaml"
    LibraryIO.writeYAML(str(path), {"ArchitectureName": "gfx950", "LibraryType": "Matching",
                                    "Solutions": [{"SolutionIndex": 0}, _STUB]})
    return str(path)


def test_merge_update_and_retune_reject_a_file_with_stubs(tmp_path: Path) -> None:
    """TensileMergeLibrary, TensileUpdateLibrary and TensileRetuneLibrary refuse stubs.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If a tool reads past a stub.
    """
    from tensilelite import merge_library, retune_library, update_library

    path = _stub_logic(tmp_path)
    with pytest.raises(ValueError, match="TensileMergeLibrary does not support"):
        merge_library.loadData(path)
    with pytest.raises(ValueError, match="TensileUpdateLibrary does not support"):
        update_library.UpdateLogic(path, str(tmp_path), str(tmp_path / "out"))
    with pytest.raises(ValueError, match="TensileRetuneLibrary does not support"):
        retune_library.parseCurrentLibrary(path, None)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("companion", [False, True], ids=["claim-uids", "with-csv"])
def test_merge_rejects_a_stub_file_it_would_only_copy(tmp_path: Path, companion: bool) -> None:
    """An incremental file with no base file is copied, and still checked for stubs.

    Copying it while claiming SolutionUIDs would give the stub a SolutionUID
    next to its ExternalUID, which the next build rejects.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        companion: Whether the file has a .csv.xz companion, which is copied
            unchanged.

    Returns:
        None.

    Raises:
        AssertionError: If the stub file is copied.
    """
    from tensilelite import merge_library

    base = tmp_path / "base"
    incremental = tmp_path / "inc"
    out = tmp_path / "out"
    base.mkdir()
    incremental.mkdir()
    LibraryIO.writeYAML(str(incremental / "stub.yaml"),
                        {"ArchitectureName": "gfx950", "LibraryType": "Matching",
                         "Solutions": [{"SolutionIndex": 0}, _STUB]})
    if companion:
        (incremental / "stub.yaml.csv.xz").write_bytes(b"")
    with pytest.raises(ValueError, match="stub.yaml: TensileMergeLibrary does not support"):
        merge_library.avoidRegressions(str(base), str(incremental), str(out), False)
    assert not (out / "stub.yaml").exists()


def test_lib_logic_to_yaml_refuses_to_extract_a_stub() -> None:
    """A stub has no kernel parameters to turn into a config.

    Returns:
        None.

    Raises:
        AssertionError: If the stub is extracted or a real solution is not.
    """
    from tensilelite.lib_logic_to_yaml import LibraryLogicReader

    logic = LibraryIO.read(POOL_FILE, customizedLoader=True)
    logic[5] = [logic[5][0], {"SolutionIndex": 1, "ExternalUID": TARGET_UID}]
    assert LibraryLogicReader.read(copy.deepcopy(logic), 0).solution["SolutionIndex"] == 0
    with pytest.raises(RuntimeError, match="Solution index 1 is an ExternalUID stub for 0u4q"):
        LibraryLogicReader.read(copy.deepcopy(logic), 1)

    # Stub 1 first: the lookup is by declared SolutionIndex, not position.
    logic[5] = [logic[5][1], logic[5][0]]
    assert LibraryLogicReader.read(copy.deepcopy(logic), 0).solution["SolutionIndex"] == 0
    with pytest.raises(RuntimeError, match="Solution index 1 is an ExternalUID stub for 0u4q"):
        LibraryLogicReader.read(copy.deepcopy(logic), 1)
    with pytest.raises(RuntimeError, match="Could not find the matching data for the solution index:2"):
        LibraryLogicReader.read(logic, 2)


@pytest.mark.parametrize("dictFormat", [True, False], ids=["dict", "list"])
def test_tensile_logic_validates_real_solutions_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     dictFormat: bool) -> None:
    """TensileLogic counts and validates the real solutions, never a stub.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        monkeypatch: Pytest monkeypatch fixture.
        dictFormat: Whether the logic file is dict format.

    Returns:
        None.

    Raises:
        AssertionError: If a stub reaches a validator or the count.
    """
    seen = _run_tensile_logic(tmp_path, monkeypatch, _lane_logic(dictFormat, [dict(_STUB)]), (1, 1))
    assert [s["SolutionNameMin"] for s in seen] == ["real"]


def _lane_logic(dictFormat: bool, stubs: List[Dict[str, Any]], libraryType: str = "Equality") -> Any:
    """A logic file with one real solution and the given stubs, for TensileLogic.

    Args:
        dictFormat: Whether it is dict format.
        stubs: The Solutions entries after the real one.
        libraryType: Its LibraryType.

    Returns:
        The logic file's data.

    Raises:
        None.
    """
    solutions = [{"SolutionIndex": 0, "SolutionNameMin": "real"}, *stubs]
    if dictFormat:
        return {"MinimumRequiredVersion": "5.0.0", "ScheduleName": "sched",
                "ArchitectureName": "gfx950", "CUCount": None, "DeviceNames": [],
                "ProblemType": {}, "Solutions": solutions, "IndexOrder": [0, 1, 2, 3],
                "ExactLogic": [], "RangeLogic": None, "LibraryType": libraryType}
    return [{"MinimumRequiredVersion": "5.0.0"}, "sched", "gfx950", [], {}, solutions,
            [0, 1, 2, 3], [], None, None, "DeviceEfficiency", libraryType]


def _run_tensile_logic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, logic: Any,
                       counts: tuple) -> List[Any]:
    """Run TensileLogic's checks on one logic file, with every validator passing.

    Args:
        tmp_path: Directory to write the file into.
        monkeypatch: Pytest monkeypatch fixture.
        logic: The logic file's data.
        counts: The expected (keep, total).

    Returns:
        The solutions that reached the kernel validators.

    Raises:
        AssertionError: If the counts differ.
    """
    from tensilelite.logic import run as logicRun

    path = tmp_path / "logic.yaml"
    LibraryIO.writeYAML(str(path), logic)
    seen: List[Any] = []
    monkeypatch.setattr(logicRun, "_validateChipId", lambda *args, **kwargs: True)
    monkeypatch.setattr(logicRun, "handleCustomKernel", lambda s, isaInfoMap: (s, False))
    monkeypatch.setattr(logicRun, "_validateMatrixInstruction", lambda s, *args: seen.append(s) or True)
    monkeypatch.setattr(logicRun, "_validateWorkGroup", lambda *args: True)
    monkeypatch.setattr(logicRun, "_validateWorkGroupMappingXCC", lambda *args, **kwargs: True)

    result = logicRun._runChecks(tmp_path, {}, logicRun.Check(OnlyCustomKernels=False, All=True),
                                 frozenset(), [path])
    assert result[:2] == counts
    return seen


@pytest.mark.parametrize("dictFormat", [True, False], ids=["dict", "list"])
@pytest.mark.parametrize("stubs, libraryType, message", [
    ([{"SolutionIndex": -1, "ExternalUID": TARGET_UID}], "Equality", "no valid SolutionIndex"),
    ([{"SolutionIndex": 1, "ExternalUID": "0u0"}], "Equality", "names no solution"),
    ([{"SolutionIndex": 1, "ExternalUID": TARGET_UID, "MacroTile0": 16}], "Equality", "also has MacroTile0"),
    ([dict(_STUB)], "FreeSize", "need a matching-table library"),
], ids=["negative-index", "zero-uid", "extra-key", "free-size"])
def test_tensile_logic_rejects_the_stubs_the_build_rejects(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
        dictFormat: bool, stubs: List[Dict[str, Any]], libraryType: str, message: str) -> None:
    """A file the build rejects for its stubs fails the lane as one rejected entry.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        monkeypatch: Pytest monkeypatch fixture.
        capsys: Pytest output-capture fixture.
        dictFormat: Whether the logic file is dict format.
        stubs: The file's stubs.
        libraryType: Its LibraryType.
        message: Part of the build's error.

    Returns:
        None.

    Raises:
        AssertionError: If the lane passes the file.
    """
    from tensilelite import LibraryIO as libraryIO

    logic = _lane_logic(dictFormat, stubs, libraryType)
    with pytest.raises(ValueError, match=message):
        libraryIO.checkExternalStubs(copy.deepcopy(logic), "logic.yaml")
    assert _run_tensile_logic(tmp_path, monkeypatch, logic, (0, 1)) == []
    assert message in capsys.readouterr().err


def test_tensile_logic_reads_a_stub_written_as_an_inline_mapping(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An inline YAML mapping is a stub like any other.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the inline stub with no valid index passes.
    """
    from tensilelite.logic import run as logicRun

    path = tmp_path / "logic.yaml"
    path.write_text("ArchitectureName: gfx950\nCUCount: null\nDeviceNames: []\nLibraryType: Equality\n"
                    "IndexOrder: [0, 1, 2, 3]\nExactLogic: []\nProblemType: {}\nSolutions:\n"
                    "- {SolutionIndex: 0, SolutionNameMin: real}\n"
                    "- {SolutionIndex: -1, ExternalUID: 0u4q}\n")
    monkeypatch.setattr(logicRun, "_validateChipId", lambda *args, **kwargs: True)
    result = logicRun._runChecks(tmp_path, {}, logicRun.Check(OnlyCustomKernels=False, All=True),
                                 frozenset(), [path])
    assert result[:2] == (0, 1)
