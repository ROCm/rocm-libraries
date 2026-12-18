# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CompactSolution: the parent-side stand-in for a parsed Solution."""

import copy
import pickle
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tensilelite import LibraryIO
from tensilelite.Common.Capabilities import makeIsaInfoMap
from tensilelite.Common.GlobalParameters import assignGlobalParameters
from tensilelite.KernelHelperNaming import kernelObjectNameCallables
from tensilelite.SolutionLibrary import MasterSolutionLibrary, ProblemMapLibrary
from tensilelite.SolutionStructs import CompactSolution as CS
from tensilelite.SolutionStructs import Naming
from tensilelite.SolutionStructs.CompactSolution import (
    CompactSolution,
    compactLibrarySolutions,
    hydrateSolution,
)
from tensilelite.SolutionStructs.Naming import getKernelFileBase, getKeyNoInternalArgs
from tensilelite.SolutionStructs.Solution import Solution
from tensilelite.create_library import run

_LOGIC_YAML = (
    Path(__file__).parent
    / "characterization"
    / "TensileCreateLibraryRun"
    / "data"
    / "logic_gfx942_HSS_BH_tiny.yaml"
)


@pytest.fixture(scope="module")
def parsed():
    """(LibraryLogic with real Solutions, assembler, isaInfoMap) for one small logic file."""
    import shutil

    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.Toolchain.Component import Assembler

    if not _LOGIC_YAML.is_file():
        pytest.skip(f"missing fixture {_LOGIC_YAML}")
    clang = shutil.which("clang++") or "/opt/rocm/lib/llvm/bin/clang++"
    isaInfoMap = makeIsaInfoMap([gfxToIsa("gfx942")], clang)
    assignGlobalParameters({}, isaInfoMap)
    assembler = Assembler(Path(clang), "4")
    logic = LibraryIO.parseLibraryLogicFile(
        str(_LOGIC_YAML), assembler, False, True, False, isaInfoMap, True
    )
    if not logic.library.lazyLibraries and not logic.library.solutions:
        pytest.skip("fixture produced no solutions")
    return logic, assembler, isaInfoMap


def _solutions(library: MasterSolutionLibrary):
    out = list(library.solutions.values())
    for lazy in library.lazyLibraries.values():
        out.extend(_solutions(lazy))
    return out


def _realAndCompact(parsed):
    logic, assembler, isaInfoMap = parsed
    real = _solutions(logic.library)[0].originalSolution
    assert isinstance(real, Solution)
    compact = CompactSolution.fromSolution(
        copy.deepcopy(real), False, kernelObjectNameCallables()
    )
    return real, compact


def test_summary_serves_parent_keys_without_hydrating(parsed):
    real, compact = _realAndCompact(parsed)
    before = CS.fallbackReads
    for key in CS.SUMMARY_KEYS:
        if key in real._state:
            assert compact[key] == real._state[key]
            assert key in compact
        else:
            with pytest.raises(KeyError):
                compact[key]
            assert key not in compact
            assert compact.get(key, "dflt") == "dflt"
    assert CS.fallbackReads == before


def test_names_and_keys_match_the_naming_helpers(parsed):
    real, compact = _realAndCompact(parsed)
    kernel = real.getKernels()[0]
    assert str(compact) == str(real)
    assert compact.baseName == getKernelFileBase(False, kernel)
    assert run._fileBase(False, compact) == run._fileBase(False, real)
    assert compact.dedupeKey() == getKeyNoInternalArgs(kernel, False)
    assert run._dedupeKey(compact, False) == run._dedupeKey(real, False)
    # codeObjectFile is assigned by the parent after compaction and is part of the key.
    compact["codeObjectFile"] = "lib_z"
    real._state["codeObjectFile"] = "lib_z"
    assert run._dedupeKey(compact, False) == getKeyNoInternalArgs(kernel, False)
    assert run._dedupeKey(compact, False).endswith(
        "lib_z" + str(real._state.get("DeviceNames", ""))
    )
    assert compact.helperNames == [(t, c(real)) for t, c in kernelObjectNameCallables()]


@pytest.mark.parametrize("splitGSU", [False, True])
@pytest.mark.parametrize("gsu", [1, 2])
def test_cached_names_require_the_compaction_mode(parsed, splitGSU, gsu):
    real, _ = _realAndCompact(parsed)
    real = copy.deepcopy(real)
    real["GlobalSplitU"] = gsu
    compact = CompactSolution.fromSolution(real, splitGSU)
    for record in (compact, pickle.loads(pickle.dumps(compact))):
        assert CompactSolution.fromSolution(record, splitGSU) is record
        for naming in (run._compileKey, run._symbolName, run._dedupeKey):
            assert naming(record, splitGSU) == naming(real, splitGSU)
            with pytest.raises(ValueError, match="splitGSU"):
                naming(record, not splitGSU)
        assert run._fileBase(splitGSU, record) == run._fileBase(splitGSU, real)
        with pytest.raises(ValueError, match="splitGSU"):
            run._fileBase(not splitGSU, record)
        with pytest.raises(ValueError, match="splitGSU"):
            CompactSolution.fromSolution(record, not splitGSU)
        # An unrecognized key suffix uses the full naming helper with the same mode.
        record._baseDedupeKey = None
        assert record.dedupeKey() == getKeyNoInternalArgs(real, splitGSU)


def test_hash_and_eq_follow_solution_semantics(parsed):
    real, compact = _realAndCompact(parsed)
    other = CompactSolution.fromSolution(copy.deepcopy(real))
    assert hash(compact) == hash(real) == hash(other)
    assert compact == other
    assert len(dict.fromkeys([compact, other])) == 1
    assert (real == compact) == (compact == real)
    assert len(dict.fromkeys([real, compact])) == len(dict.fromkeys([compact, real]))
    other["codeObjectFile"] = "somewhere"
    assert hash(other) != hash(
        compact
    )  # same as Solution: codeObjectFile is part of the hash


def test_hydrate_restores_the_solution_with_overlay(parsed):
    real, compact = _realAndCompact(parsed)
    compact["codeObjectFile"] = "lib_x"
    compact["BaseName"] = "base_x"
    kernels = compact.getKernels()
    assert kernels == [compact]
    sol = compact.hydrate()
    assert isinstance(sol, Solution) and sol is not real
    assert sol._state["codeObjectFile"] == "lib_x"
    assert sol._state["BaseName"] == "base_x"
    assert sol._state["Kernel"] is True
    assert sol.srcName == real.srcName
    assert sol.assembler is compact.assembler
    assert sol.isaInfoMap is compact.isaInfoMap
    stripped = {
        k: v
        for k, v in sol._state.items()
        if k not in ("codeObjectFile", "BaseName", "Kernel")
    }
    realState = {
        k: v
        for k, v in real._state.items()
        if k not in ("codeObjectFile", "BaseName", "Kernel")
    }
    assert set(stripped) == set(realState)
    for k in realState:
        if k != "ProblemType":
            assert stripped[k] == realState[k], k
    assert hydrateSolution(real) is real


def test_unknown_key_falls_back_and_promotes(parsed):
    real, compact = _realAndCompact(parsed)
    key = next(
        k for k in real._state if k not in CS.SUMMARY_KEYS and k != "ProblemType"
    )
    before = CS.fallbackReads
    for _ in range(CS.PROMOTE_AFTER):
        assert compact[key] == real._state[key]
    assert CS.fallbackReads == before + CS.PROMOTE_AFTER
    assert compact._hydrated is not None
    assert compact[key] == real._state[key]
    assert CS.fallbackReads == before + CS.PROMOTE_AFTER
    compact["codeObjectFile"] = "later"
    assert compact._hydrated._state["codeObjectFile"] == "later"

    # Mapping queries must keep using the promoted object too.
    hydrated = compact.hydrate()
    assert len(compact) == len(hydrated)
    assert set(compact) == set(hydrated)
    assert compact.keys() == hydrated.keys()
    assert compact.hydrate() is hydrated
    assert CS.fallbackReads == before + CS.PROMOTE_AFTER


def test_pickle_round_trip_keeps_summary_absence_and_overlay(parsed):
    real, compact = _realAndCompact(parsed)
    compact["codeObjectFile"] = "lib_y"
    clone = pickle.loads(pickle.dumps(compact, pickle.HIGHEST_PROTOCOL))
    assert clone == compact and hash(clone) == hash(compact)
    assert clone.solutionNameMin == compact.solutionNameMin
    assert clone.__getstate__()[-2:] == (clone.assembler, clone.isaInfoMap)
    assert clone["codeObjectFile"] == "lib_y"
    for key in CS.SUMMARY_KEYS:
        assert (key in clone) == (key in compact)
    assert clone.hydrate()._state["codeObjectFile"] == "lib_y"


def test_compact_is_much_smaller_than_the_pickled_solution(parsed):
    real, compact = _realAndCompact(parsed)
    # The blob holds everything but the process-wide assembler/isaInfoMap,
    # which travel once per pickle rather than once per solution.
    stateSize = len(pickle.dumps(real._state, pickle.HIGHEST_PROTOCOL))
    assert len(compact._blob) < stateSize / 2, (len(compact._blob), stateSize)


def test_compact_library_solutions_replaces_every_original(parsed):
    logic, assembler, isaInfoMap = parsed
    library = copy.deepcopy(logic.library)
    compactLibrarySolutions(library, False, kernelObjectNameCallables())
    sols = _solutions(library)
    assert sols and all(isinstance(s.originalSolution, CompactSolution) for s in sols)
    # The cached runtime names match the real solutions' names.
    library.applyNaming(False)
    for lazy in library.lazyLibraries.values():
        lazy.applyNaming(False)
    ref = copy.deepcopy(logic.library)
    ref.applyNaming(False)
    for lazy in ref.lazyLibraries.values():
        lazy.applyNaming(False)
    assert [(s.name, s.kernelName) for s in _solutions(library)] == [
        (s.name, s.kernelName) for s in _solutions(ref)
    ]


def _applyNamingToOriginal(original, splitGSU):
    record = SimpleNamespace(originalSolution=original)
    library = MasterSolutionLibrary({0: record}, None)
    library.applyNaming(splitGSU)
    return record.name, record.kernelName


@pytest.mark.parametrize("splitGSU", [False, True])
@pytest.mark.parametrize("gsu", [1, 2])
def test_apply_naming_reuses_compacted_names(parsed, splitGSU, gsu):
    real = copy.deepcopy(_solutions(parsed[0].library)[0].originalSolution)
    real["GlobalSplitU"] = gsu
    compact = CompactSolution.fromSolution(copy.deepcopy(real), splitGSU)
    expected = _applyNamingToOriginal(real, splitGSU)
    before = CS.fallbackReads

    with (
        patch.object(CompactSolution, "hydrate", side_effect=AssertionError) as hydrate,
        patch.object(CompactSolution, "_build", side_effect=AssertionError) as build,
    ):
        assert _applyNamingToOriginal(compact, splitGSU) == expected
        real["codeObjectFile"] = compact["codeObjectFile"] = "lib_z"
        assert compact.getKernels() == [compact]
        # Kernel grouping writes BaseName to each compile-group representative.
        (group,) = run.groupKernelRecords([compact], splitGSU)
        assert compact["BaseName"] == group.baseName
        assert _applyNamingToOriginal(compact, splitGSU) == _applyNamingToOriginal(
            real, splitGSU
        )
    hydrate.assert_not_called()
    build.assert_not_called()
    assert CS.fallbackReads == before


@pytest.mark.parametrize("generated", [False, True])
@pytest.mark.parametrize("replace_generated", [False, True])
def test_apply_naming_uses_custom_kernel_overlay_without_hydrating(
    parsed, generated, replace_generated
):
    real = copy.deepcopy(_solutions(parsed[0].library)[0].originalSolution)
    real["GlobalSplitU"] = 2
    if replace_generated:
        real["CustomKernel"] = {"name": "original_assembly_name", "generated": True}
    compact = CompactSolution.fromSolution(copy.deepcopy(real), splitGSU=True)
    dispatchName, _ = _applyNamingToOriginal(real, True)
    real["CustomKernel"] = compact["CustomKernel"] = {
        "name": "custom_assembly_name",
        "generated": generated,
    }
    before = CS.fallbackReads

    with (
        patch.object(CompactSolution, "hydrate", side_effect=AssertionError) as hydrate,
        patch.object(CompactSolution, "_build", side_effect=AssertionError) as build,
    ):
        names = _applyNamingToOriginal(compact, True)
        assert names == _applyNamingToOriginal(real, True)
        assert names == (
            dispatchName if generated else "custom_assembly_name",
            "custom_assembly_name",
        )
    hydrate.assert_not_called()
    build.assert_not_called()
    assert CS.fallbackReads == before


@pytest.mark.parametrize("roundTrip", [False, True])
def test_apply_naming_uses_original_custom_name_state_after_overlay_edit(parsed, roundTrip):
    real = copy.deepcopy(_solutions(parsed[0].library)[0].originalSolution)
    real["CustomKernel"] = {"name": "original_handwritten"}
    compact = CompactSolution.fromSolution(real)

    customKernel = compact["CustomKernel"]
    customKernel["generated"] = True
    overlay = dict(customKernel, name="new_assembly")
    real["CustomKernel"] = compact["CustomKernel"] = overlay
    if roundTrip:
        compact = pickle.loads(pickle.dumps(compact, pickle.HIGHEST_PROTOCOL))

    expected = _applyNamingToOriginal(real, False)
    assert expected[0] != compact.solutionNameMin
    with patch.object(
        CompactSolution, "hydrate", autospec=True, side_effect=CompactSolution.hydrate
    ) as hydrate:
        assert _applyNamingToOriginal(compact, False) == expected
    hydrate.assert_called_once_with(compact)


@pytest.mark.parametrize(
    "initial, overlay, splitGSU",
    [
        ({}, {"GlobalSplitU": 4}, False),
        ({}, {}, True),
        ({}, {"CustomKernelName": "new_legacy_name"}, False),
        ({"CustomKernel": {"name": "old_assembly_name"}}, {"CustomKernel": None}, False),
        ({}, {"CustomKernel": {"name": "", "generated": True}}, False),
        ({}, {"CustomKernel": {"generated": True}}, False),
        (
            {"CustomKernel": {"name": "old_assembly_name"}},
            {"CustomKernel": {"name": "new_assembly_name", "generated": True}},
            False,
        ),
        (
            {"CustomKernelName": "legacy_name"},
            {"CustomKernel": {"name": "new_assembly_name", "generated": True}},
            False,
        ),
    ],
    ids=[
        "changed-gsu",
        "different-split-mode",
        "changed-legacy-name",
        "cleared-custom-kernel",
        "empty-custom-name",
        "missing-custom-name",
        "replaced-handwritten-kernel",
        "original-legacy-name",
    ],
)
def test_apply_naming_hydrates_when_cached_names_are_inapplicable(
    parsed, initial, overlay, splitGSU
):
    real = copy.deepcopy(_solutions(parsed[0].library)[0].originalSolution)
    real["GlobalSplitU"] = 2
    for key, value in initial.items():
        real[key] = value
    compact = CompactSolution.fromSolution(copy.deepcopy(real))
    for key, value in overlay.items():
        real[key] = compact[key] = value

    with patch.object(
        CompactSolution, "hydrate", autospec=True, side_effect=CompactSolution.hydrate
    ) as hydrate:
        assert _applyNamingToOriginal(compact, splitGSU) == _applyNamingToOriginal(
            real, splitGSU
        )
    hydrate.assert_called_once_with(compact)


def test_apply_naming_uses_promoted_solution_state(parsed):
    _, compact = _realAndCompact(parsed)
    for _ in range(CS.PROMOTE_AFTER):
        len(compact)
    hydrated = compact.hydrate()
    hydrated["GlobalSplitU"] = 4
    expected = _applyNamingToOriginal(hydrated, False)
    assert compact.solutionNameMin != expected[0]
    assert _applyNamingToOriginal(compact, False) == expected


def test_compaction_reuses_kernel_name_for_file_base(parsed):
    real = copy.deepcopy(_solutions(parsed[0].library)[0].originalSolution)
    with (
        patch.object(CS, "getKernelNameMin", wraps=CS.getKernelNameMin) as compactName,
        patch.object(Naming, "getKernelNameMin", wraps=Naming.getKernelNameMin) as fileName,
    ):
        compact = CompactSolution.fromSolution(real)
    compactName.assert_called_once()
    fileName.assert_not_called()
    assert compact.baseName == getKernelFileBase(False, real)


@pytest.mark.parametrize("fallback", [False, True], ids=["compaction", "fallback"])
def test_naming_cache_handles_reused_problem_type_identity(parsed, monkeypatch, fallback):
    original = _solutions(parsed[0].library)[0].originalSolution
    first = copy.deepcopy(original)
    second = copy.deepcopy(original)
    second["ProblemType"]["ComplexConjugateA"] = not first["ProblemType"][
        "ComplexConjugateA"
    ]
    if fallback:
        secondCompact = CompactSolution.fromSolution(copy.deepcopy(second))
        first["GlobalSplitU"] = 4
        secondCompact["GlobalSplitU"] = second["GlobalSplitU"] = 4
    expected = _applyNamingToOriginal(second, False)

    # Model Python reusing an identity after the first problem type is freed.
    monkeypatch.setattr(Naming, "id", lambda _: 1, raising=False)
    monkeypatch.setattr(CS, "id", lambda _: 1, raising=False)
    cache = {}
    firstType = weakref.ref(first["ProblemType"])
    firstKernel = first.getKernels()[0]
    before = (
        Naming.getSolutionNameMin(firstKernel, False, _ptStrCache=cache),
        Naming.getKernelNameMin(firstKernel, False, _ptStrCache=cache),
    )
    del firstKernel
    del first
    assert firstType() is None
    assert before != expected
    if not fallback:
        secondCompact = CompactSolution.fromSolution(second, _ptStrCache=cache)
    assert secondCompact.resolveMinNames(False, _ptStrCache=cache) == expected


def test_fallback_naming_uses_mutated_problem_type_with_shared_cache(parsed):
    real = copy.deepcopy(_solutions(parsed[0].library)[0].originalSolution)
    cache = {}
    compact = CompactSolution.fromSolution(real)
    Naming.getSolutionNameMin(real, False, _ptStrCache=cache)
    problemType = real["ProblemType"]
    problemType["ComplexConjugateA"] = not problemType["ComplexConjugateA"]
    compact["ProblemType"] = problemType

    assert compact.resolveMinNames(False, _ptStrCache=cache) == _applyNamingToOriginal(
        real, False
    )
    assert not cache


def test_compaction_refreshes_names_for_mutated_problem_type(parsed):
    real = copy.deepcopy(_solutions(parsed[0].library)[0].originalSolution)
    cache = {}
    before = CompactSolution.fromSolution(real, _ptStrCache=cache).resolveMinNames(False)
    problemType = real["ProblemType"]
    problemType["ComplexConjugateA"] = not problemType["ComplexConjugateA"]

    expected = _applyNamingToOriginal(real, False)
    assert before != expected
    compact = CompactSolution.fromSolution(real, _ptStrCache=cache)
    assert compact.resolveMinNames(False) == expected
    assert compact.baseName == getKernelFileBase(False, real)


def test_old_compact_pickle_state_resolves_names_by_hydrating(parsed):
    real, compact = _realAndCompact(parsed)
    state = compact.__getstate__()
    restored = CompactSolution.__new__(CompactSolution)
    restored.__setstate__((*state[:-4], *state[-2:]))

    assert restored.solutionNameMin is None
    with patch.object(
        CompactSolution, "hydrate", autospec=True, side_effect=CompactSolution.hydrate
    ) as hydrate:
        assert _applyNamingToOriginal(restored, False) == _applyNamingToOriginal(real, False)
    hydrate.assert_called_once_with(restored)


@pytest.mark.parametrize(
    "libraryFormat, extension",
    [
        ("msgpack", ".dat.zlib"),
        ("msgpack-indexed", ".dat.zlib"),
        ("yaml", ".yaml"),
        ("json", ".json"),
    ],
)
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_prepare_library_for_write_strips_payload_and_preserves_bytes(
    parsed, tmp_path, libraryFormat, extension, lazy
):
    logic, assembler, isaInfoMap = parsed
    if lazy:
        library = copy.deepcopy(next(iter(logic.library.lazyLibraries.values())))
    else:
        library = LibraryIO.parseLibraryLogicFile(
            str(_LOGIC_YAML), assembler, False, True, False, isaInfoMap, False
        ).library
    library.applyNaming(False)
    names = [(s.name, s.kernelName) for s in library.solutions.values()]
    LibraryIO.write(str(tmp_path / "reference"), library.state(), libraryFormat)

    compactLibrarySolutions(library, False, kernelObjectNameCallables())
    for record in library.solutions.values():
        record.name = record.kernelName = None
    before = len(pickle.dumps(library, pickle.HIGHEST_PROTOCOL))

    run._prepareLibraryForWrite(library, False)
    assert all(not hasattr(s, "originalSolution") for s in library.solutions.values())
    assert [(s.name, s.kernelName) for s in library.solutions.values()] == names

    payload = pickle.dumps(library, pickle.HIGHEST_PROTOCOL)
    assert len(payload) < before / 2
    writerLibrary = pickle.loads(payload)
    for splitGSU in (False, True):
        writerLibrary.applyNaming(splitGSU)
        assert [(s.name, s.kernelName) for s in writerLibrary.solutions.values()] == names
    LibraryIO.write(str(tmp_path / "prepared"), writerLibrary.state(), libraryFormat)
    assert (tmp_path / f"prepared{extension}").read_bytes() == (
        tmp_path / f"reference{extension}"
    ).read_bytes()


def test_prepare_library_for_write_accepts_mock_without_generator_state():
    record = SimpleNamespace(name="solution", kernelName="kernel")
    library = SimpleNamespace(solutions={0: record}, applyNaming=lambda _: None)
    run._prepareLibraryForWrite(library, False)
    assert vars(record) == {"name": "solution", "kernelName": "kernel"}


def test_apply_naming_checks_records_added_after_writer_preparation(parsed):
    real = copy.deepcopy(_solutions(parsed[0].library)[0].originalSolution)
    prepared = SimpleNamespace(index=0, originalSolution=CompactSolution.fromSolution(real))
    library = MasterSolutionLibrary({0: prepared}, ProblemMapLibrary(mapping={}))
    run._prepareLibraryForWrite(library, False)
    new = SimpleNamespace(index=0, originalSolution=CompactSolution.fromSolution(real))
    added = MasterSolutionLibrary({0: new}, ProblemMapLibrary(mapping={}))

    library.merge(added)
    library.applyNaming(False)
    assert (new.name, new.kernelName) == (prepared.name, prepared.kernelName)

    prepared.kernelName = None
    with pytest.raises(RuntimeError, match="originalSolution"):
        library.applyNaming(False)


@pytest.mark.parametrize("original", [{}, {"originalSolution": None}])
@pytest.mark.parametrize(
    "names", [{}, {"name": "solution"}, {"kernelName": "kernel"}, {"name": "s", "kernelName": None}]
)
def test_apply_naming_rejects_unnamed_records_without_original_solution(names, original):
    record = SimpleNamespace(**original, **names)
    with pytest.raises(RuntimeError, match="originalSolution"):
        MasterSolutionLibrary.ApplySolutionNaming([record], False)
