# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A UseSubtileImpl kernel whose MX scales the subtile path cannot read is refused with a reason.

The subtile path reads the scales of a tensor through an MX scale geometry
(``selectMXScaleGeometry`` in ``Components/Subtile/Kernel.py``). One geometry is for fp4 and
6-bit data and one is for 8-bit float data, and both are laid out for the scaled matrix
instruction, 16x16x128. ``Solution`` refuses scales that have no geometry. Without the refusal
three kinds of request get past the derivation's rules.

* Half or bf16 data with MX scales derives as valid, and the kernel writer fails with
  ``selectMXScaleGeometry: unsupported dtype``.
* The same data with an automatic local read width on a 16x16x8 or 16x16x16 instruction
  raises ``TypeError`` from a ``calcLdsPad`` call.
* fp8 or bf8 data with MX scales on the plain 16x16x32 instruction raises
  ``ZeroDivisionError`` in ``validateSubtileGRKPartition``.

Most cases derive one fork permutation of a benchmark config for gfx950 as a benchmark step
derives it. The others construct a solution from a saved state, run a solution pool or load
a logic file. Every test stops at solution construction. Nothing is assembled or run.
"""

import ast
import importlib
import inspect
import sys
import textwrap
from copy import deepcopy
from pathlib import Path

import pytest

import config_harness
from toolchain_test_helpers import shared_isa_info_map_or_skip, toolchain_for

pytestmark = pytest.mark.unit

_ARCH = "gfx950"

_PROBLEM_TYPE = {
    "OperationType": "GEMM",
    "DestDataType": "s",
    "ComputeDataType": "s",
    "HighPrecisionAccumulate": True,
    "TransposeA": True,
    "TransposeB": False,
    "UseBeta": True,
    "Batched": True,
}
_MX = {"MXBlockA": 32, "MXBlockB": 32}

# With the matrix instructions of ``_mi`` this kernel has a 128x32 macro tile.
_KERNEL = {
    "DepthU": 128,
    "PrefetchGlobalRead": 1,
    "PrefetchLocalRead": 1,
    "ScheduleIterAlg": 3,
    "TransposeLDS": 1,
    "1LDSBuffer": 0,
    "StaggerU": 0,
    "GlobalSplitU": 1,
    "UseSubtileImpl": True,
}

_NO_GEOMETRY = "reject: UseSubtileImpl=1 has no MX scale geometry for data type %s (MXBlockA=32)"
_OTHER_K = (
    "reject: UseSubtileImpl=1 applies MX scales of data type %s (MXBlockA=32) with MatrixInstK "
    "128 only, got %u"
)

# This gfx950 logic file has an MX fp4 problem type and one stored UseSubtileImpl kernel.
_LOGIC = (
    Path(__file__).resolve().parent
    / "logic_yaml"
    / "mx_scale_format"
    / "gfx950_Cijk_Alik_Bljk_F4BS_MXA32_MXB32_BH_BiasSB_GG_HAS_SAB_SAV_UserArgs.yaml"
)


def _mi(k):
    """Return a 16x16 matrix instruction of the given K with a [2, 2] wave tile on four waves."""
    return [16, 16, k, 1, 1, 2, 2, 4, 1]


def _derive(dataType, kernel, capsys, scales=True, **problem):
    """Derive one kernel for gfx950 as a benchmark step does.

    Return what the step returned (None when it did not accept the kernel), the config it
    handed to the ``Solution`` constructor, the Solutions the constructor returned, and the
    lines the step printed for a rejection ("reject:") or for an exception it swallowed
    ("Error processing permutation").
    """
    import tensilelite.BenchmarkProblems as benchmarkProblems
    from tensilelite.BenchmarkStructs import BenchmarkProcess, constructForkPermutations
    from tensilelite.Common.Types import makeDebugConfig

    shared_isa_info_map_or_skip(_ARCH)
    assembler, isaInfoMap = toolchain_for(_ARCH)
    problemType = {**_PROBLEM_TYPE, "DataType": dataType, **(_MX if scales else {}), **problem}
    sizeGroup = {
        "InitialSolutionParameters": None,
        "BenchmarkCommonParameters": [{"KernelLanguage": ["Assembly"]}],
        "ForkParameters": [{key: [value]} for key, value in dict(_KERNEL, **kernel).items()],
        "BenchmarkJoinParameters": None,
        "BenchmarkFinalParameters": [{"ProblemSizes": [{"Exact": [128, 128, 1, 256]}]}],
    }
    handed, built = [], []
    construct = benchmarkProblems.Solution

    def record(config, *args, **kwargs):
        handed.append(deepcopy(config))
        built.append(construct(config, *args, **kwargs))
        return built[-1]

    capsys.readouterr()
    with pytest.MonkeyPatch.context() as patch, config_harness._isolated_globals_with_isa(
        isaInfoMap
    ):
        patch.setattr(benchmarkProblems, "Solution", record)
        process = BenchmarkProcess(problemType, sizeGroup, False)
        step = process[0]
        (permutation,) = constructForkPermutations(step.forkParams, step.paramGroups)
        solution = {
            "ProblemType": deepcopy(process.problemType.state),
            "ISA": next(iter(isaInfoMap)),
        }
        solution.update(step.constantParams)
        solution.update(permutation)
        derived = benchmarkProblems._build_and_validate_solution(
            solution,
            assembler,
            makeDebugConfig({"PrintSolutionRejectionReason": True}),
            isaInfoMap,
        )
    printed = _printed(capsys)
    assert len(handed) == 1, printed
    return derived, handed[0], built, printed


def _printed(capsys):
    """Return the rejections and the swallowed exceptions printed since the last read."""
    lines = (line.strip() for line in capsys.readouterr().out.splitlines())
    return [line for line in lines if line.startswith(("reject:", "Error "))]


def _refused(dataType, kernel, capsys, **problem):
    """Assert that the step refused the kernel without an exception.

    Return the reasons it printed, the config it handed to the constructor and the refused
    Solution.
    """
    derived, config, built, printed = _derive(dataType, kernel, capsys, **problem)
    rejections = [line for line in printed if line.startswith("reject:")]
    # The step prints an "Error processing permutation" line for an exception it swallows.
    assert printed == rejections, printed
    assert derived is None
    assert len(built) == 1 and built[0]["Valid"] is False
    return rejections, config, built[0]


def _assert_refused(dataType, kernel, capsys, **problem):
    """Assert that the step refused the kernel without an exception.

    Return the reasons it printed.
    """
    return _refused(dataType, kernel, capsys, **problem)[0]


def _assert_accepted(dataType, kernel, capsys, **problem):
    """Assert that the step accepted the kernel without a rejection or an exception.

    Return its Solution.
    """
    derived, _, built, printed = _derive(dataType, kernel, capsys, **problem)
    assert printed == []
    assert len(built) == 1 and built[0] is derived
    assert derived["Valid"] is True
    return derived


def _pool(problemType, entries, capsys):
    """Run a solution pool of ``entries`` for gfx950 with rejection printing on.

    Return what the pool's worker constructed for each entry (None when the construction
    raised), the solutions the pool kept, and the lines printed for a rejection or for an
    exception the worker swallowed ("Error creating solution from pool: ...").
    """
    import tensilelite.BenchmarkProblems as benchmarkProblems
    from tensilelite.Common.Types import makeDebugConfig

    assembler, isaInfoMap = toolchain_for(_ARCH)
    constructed = []
    create = benchmarkProblems._create_solution_from_state

    def record(*args, **kwargs):
        constructed.append(create(*args, **kwargs))
        return constructed[-1]

    pool = [("pool.yaml", {"ProblemType": deepcopy(problemType), "Solutions": deepcopy(entries)})]
    capsys.readouterr()
    with pytest.MonkeyPatch.context() as patch, config_harness._isolated_globals_with_isa(
        isaInfoMap
    ):
        patch.setattr(benchmarkProblems, "_create_solution_from_state", record)
        stages = benchmarkProblems._poolSolutionStages(
            pool, assembler, makeDebugConfig({"PrintSolutionRejectionReason": True}), isaInfoMap
        )
        solutions = benchmarkProblems.runBuildStages([stages], 1)[0].result()
    return constructed, solutions, _printed(capsys)


@pytest.mark.parametrize("noReject", [False, True], ids=["reject", "noreject"])
@pytest.mark.parametrize(
    "dataType, k, width",
    [
        ("H", 16, -1),
        ("H", 16, 8),
        ("H", 32, -1),
        ("H", 32, 8),
        ("B", 32, 8),
        ("B", 16, -1),
        ("B", 8, -1),
    ],
)
def test_scales_on_data_without_a_scale_geometry_are_refused(dataType, k, width, noReject, capsys):
    """Half and bf16 data have no geometry, whether the local read width is stated or automatic.

    NoReject silences the reason, but the solution is invalid.
    """
    kernel = {"MatrixInstruction": _mi(k), "LocalReadVectorWidth": width, "NoReject": noReject}
    expected = [] if noReject else [_NO_GEOMETRY % dataType]
    assert _assert_refused(dataType, kernel, capsys) == expected


@pytest.mark.parametrize("noReject", [False, True], ids=["reject", "noreject"])
@pytest.mark.parametrize("dataType", ["F8", "B8"])
@pytest.mark.parametrize("depthU", [128, 256])
def test_scales_on_the_plain_16x16x32_instruction_are_refused(dataType, depthU, noReject, capsys):
    """8-bit float data has a geometry for 16x16x128 and none for the plain 16x16x32."""
    kernel = {
        "MatrixInstruction": _mi(32),
        "DepthU": depthU,
        "LocalReadVectorWidth": -1,
        "NoReject": noReject,
    }
    expected = [] if noReject else [_OTHER_K % (dataType, 32)]
    assert _assert_refused(dataType, kernel, capsys) == expected


def test_noreject_does_not_make_the_request_valid(capsys):
    """NoReject silences the reason, but the solution is invalid."""
    kernel = {"MatrixInstruction": _mi(16), "LocalReadVectorWidth": 8, "NoReject": True}
    assert _assert_refused("H", kernel, capsys) == []


# The geometry does not implement the scales of these requests, and another rule refuses each
# of them first, with a return. Each entry is the data type, the kernel, the problem type and
# the start of the earlier rule's reason.
_EARLIER_REFUSALS = {
    # The constructor refuses this one before the derivation.
    "generated-128x4-scale-format": (
        "H",
        {"MXScaleFormat": "HostPreSwizzle128x4"},
        {},
        "MXScaleFormat=HostPreSwizzle128x4 is only implemented by handwritten custom kernels",
    ),
    # assignDerivedParameters refuses this one at its start.
    "one-sided-scales": (
        "H",
        {},
        {"MXBlockB": 0},
        "MX scales on one tensor only (MXBlockA=32, MXBlockB=0) are implemented only for gfx1250",
    ),
    # assignProblemIndependentDerivedParameters refuses these two where it chooses the A and B
    # geometry.
    "column-major-half": (
        "H",
        {},
        {"TransposeA": False},
        "UseSubtileImpl=1 TLU=1 is not implemented for dtype H",
    ),
    "column-major-fp8": (
        "F8",
        {"MatrixInstruction": _mi(32), "DepthU": 256},
        {"TransposeA": False},
        "No TLU=1 subtile geometry for dtype F8",
    ),
    # assignDerivedParameters refuses the others before it derives the scale tensors.
    "wavefront-32": ("H", {"WavefrontSize": 32}, {}, "WavefrontSize=32 not supported for ISA"),
    "odd-wave-tile": (
        "H",
        {"MatrixInstruction": [16, 16, 16, 1, 1, 1, 2, 4, 1]},
        {},
        "UseSubtileImpl=1 with MX datatype requires even MIWaveTile",
    ),
    "interleaved-alpha": (
        "H",
        {"InterleaveAlpha": 1},
        {},
        "Matrix instruction doesn't support InterleaveAlpha",
    ),
    "flat-load": (
        "H",
        {"BufferLoad": False},
        {},
        "BufferLoad=0 does not support sub-dword data types",
    ),
    "flat-load-prefetch-2": (
        "H",
        {"BufferLoad": False, "PrefetchGlobalRead": 2},
        {},
        "BufferLoad=0 does not support PrefetchGlobalRead>=2",
    ),
}


@pytest.mark.parametrize("noReject", [False, True], ids=["reject", "noreject"])
@pytest.mark.parametrize("earlier", sorted(_EARLIER_REFUSALS))
def test_an_earlier_refusal_with_a_return_does_not_leave_the_request_valid(
    earlier, noReject, capsys
):
    """The earlier rule rejects once, with its own reason.

    With NoReject it prints nothing and returns, but the solution is invalid.
    """
    dataType, kernel, problem, reason = _EARLIER_REFUSALS[earlier]
    kernel = dict({"MatrixInstruction": _mi(16), "LocalReadVectorWidth": 8}, **kernel)
    rejections = _assert_refused(dataType, dict(kernel, NoReject=noReject), capsys, **problem)
    if noReject:
        assert rejections == []
    else:
        assert len(rejections) == 1 and rejections[0].startswith("reject: " + reason)


class _Ended(Exception):
    """A tracer raises this to end a derivation function at one of its lines."""


def _refusals_with_a_return(function, before=None):
    """Return the line of each ``return`` of ``function`` that directly follows a ``reject(...)``.

    Nested functions are left out. Only the lines above the first call of the function named
    ``before`` count.
    """
    lines, first = inspect.getsourcelines(function)
    (definition,) = ast.parse(textwrap.dedent("".join(lines))).body
    nested = {
        id(node)
        for inner in ast.walk(definition)
        if isinstance(inner, (ast.FunctionDef, ast.Lambda)) and inner is not definition
        for node in ast.walk(inner)
    }
    own = [node for node in ast.walk(definition) if id(node) not in nested]
    stop = None
    if before is not None:
        stop = min(
            first + node.lineno - 1
            for node in own
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == before
        )
    found = set()
    for node in own:
        for field in ("body", "orelse", "finalbody"):
            block = getattr(node, field, None)
            if not isinstance(block, list):
                continue
            for previous, statement in zip(block, block[1:]):
                if (
                    isinstance(statement, ast.Return)
                    and isinstance(previous, ast.Expr)
                    and isinstance(previous.value, ast.Call)
                    and getattr(previous.value.func, "id", None) == "reject"
                ):
                    line = first + statement.lineno - 1
                    if stop is None or line < stop:
                        found.add(line)
    return sorted(found)


def _ended_at(function, line, result=None):
    """Wrap ``function`` to end with ``result`` when it reaches ``line`` or a later line.

    The wrapper's ``stops`` lists the line at which each ended call stopped.
    """
    code = function.__code__
    stops = []

    def lines(frame, event, arg):
        if event == "line" and frame.f_lineno >= line:
            stops.append(frame.f_lineno)
            raise _Ended()
        return lines

    def calls(frame, event, arg):
        return lines if frame.f_code is code else None

    def ended(*args, **kwargs):
        previous = sys.gettrace()
        sys.settrace(calls)
        try:
            return function(*args, **kwargs)
        except _Ended:
            return result
        finally:
            sys.settrace(previous)

    ended.stops = stops
    return ended


@pytest.mark.parametrize("noReject", [False, True], ids=["reject", "noreject"])
@pytest.mark.parametrize("scales", ["half", "fp8-16x16x32"])
def test_no_return_of_the_derivation_leaves_the_request_valid(scales, noReject, capsys):
    """A derivation that ends at one of its refusals with a return leaves the solution invalid.

    With NoReject a refusal is silent and its ``return`` ends the function, so a silenced
    refusal is a derivation that ended there. The sites are read from the syntax tree of the
    three derivation functions. They are every ``return`` that directly follows a
    ``reject(...)`` in deriveLoopModelParameters and in
    assignProblemIndependentDerivedParameters, and those of assignDerivedParameters above
    its call of _refuseSubtileMXScalesWithoutGeometry.

    The two requests take few of those branches, so each derivation is interrupted at the first
    line it runs at or after the site. The cases of ``_EARLIER_REFUSALS`` reach some of the
    sites with a request of their own. An interrupted derivation never reaches that call, so
    the check at the constructor's exit refuses the solution.
    """
    generator = importlib.import_module("tensilelite.SolutionStructs.Solution")
    Solution = generator.Solution

    dataType, kernel = {
        "half": ("H", {"MatrixInstruction": _mi(16), "LocalReadVectorWidth": 8}),
        "fp8-16x16x32": ("F8", {"MatrixInstruction": _mi(32), "DepthU": 256}),
    }[scales]
    _, config, _ = _refused(dataType, dict(kernel, NoReject=noReject), capsys)

    # deriveLoopModelParameters returns True for a refusal. The two methods return nothing.
    functions = [
        (generator, "deriveLoopModelParameters", True, None),
        (Solution, "assignProblemIndependentDerivedParameters", None, None),
        (Solution, "assignDerivedParameters", None, "_refuseSubtileMXScalesWithoutGeometry"),
    ]
    refuse = generator._refuseSubtileMXScalesWithoutGeometry
    callers = []

    def called(*args, **kwargs):
        callers.append(sys._getframe(1).f_code.co_name)
        return refuse(*args, **kwargs)

    assembler, isaInfoMap = toolchain_for(_ARCH)
    counts, raised, notEnded, notByTheConstructor, leftValid = [], [], [], [], []
    with config_harness._isolated_globals_with_isa(isaInfoMap):
        for owner, name, result, before in functions:
            function = getattr(owner, name)
            sites = _refusals_with_a_return(function, before=before)
            counts.append(len(sites))
            for line in sites:
                ended = _ended_at(function, line, result)
                del callers[:]
                with pytest.MonkeyPatch.context() as patch:
                    patch.setattr(generator, "_refuseSubtileMXScalesWithoutGeometry", called)
                    patch.setattr(owner, name, ended if owner is generator else staticmethod(ended))
                    try:
                        solution = Solution(
                            deepcopy(config), False, False, False, assembler, isaInfoMap
                        )
                    except Exception as error:
                        raised.append((name, line, repr(error)))
                        continue
                if not ended.stops:
                    notEnded.append((name, line))
                if callers != ["__init__"]:
                    notByTheConstructor.append((name, line, list(callers)))
                if solution["Valid"] is not False:
                    leftValid.append((name, line))
    assert counts[0] >= 1 and counts[1] >= 10 and counts[2] >= 90, counts
    assert raised == []
    assert notEnded == []
    assert notByTheConstructor == []
    assert leftValid == []


@pytest.mark.parametrize("returns", ["before-the-derivation", "after-the-derivation"])
@pytest.mark.parametrize("instruction", ["MIBlock", "MatrixInstruction"])
def test_a_state_without_matrix_inst_k_is_refused(instruction, returns, capsys):
    """A state that is not derived yet has a matrix instruction and no MatrixInstK."""
    from tensilelite.SolutionStructs.Solution import Solution

    # NoReject silences a refusal that returns before the derivation writes MatrixInstK.
    kernel = {"MatrixInstruction": _mi(16), "LocalReadVectorWidth": 8, "NoReject": True}
    if returns == "before-the-derivation":
        kernel["MXScaleFormat"] = "HostPreSwizzle128x4"
        _, config, _ = _refused("H", kernel, capsys)
    else:
        _, config, _ = _refused("H", kernel, capsys, MXBlockB=0)
    assert config["MIBlock"][2] == 16 and config["MatrixInstruction"][2] == 16
    del config["MatrixInstK"]
    if instruction == "MatrixInstruction":
        del config["MIBlock"]

    assembler, isaInfoMap = toolchain_for(_ARCH)
    with config_harness._isolated_globals_with_isa(isaInfoMap):
        solution = Solution(config, False, False, False, assembler, isaInfoMap)
    assert solution["Valid"] is False


def test_the_instruction_k_is_read_from_the_state():
    """MatrixInstK comes first, then the K of MIBlock, then the K of MatrixInstruction."""
    from tensilelite.Common.DataType import DataType
    from tensilelite.SolutionStructs.Solution import subtileMXScaleGeometryReason

    problemType = {
        "DataTypeA": DataType("F8"),
        "DataTypeB": DataType("F8"),
        "MXBlockA": 32,
        "MXBlockB": 32,
    }
    other = "UseSubtileImpl=1 applies MX scales of data type F8 (MXBlockA=32) with MatrixInstK 128 "
    for k, reason in ((128, None), (32, other + "only, got 32")):
        states = (
            {"MatrixInstK": k, "MIBlock": [16, 16, 64, 1, 1, 1]},
            {"MatrixInstK": None, "MIBlock": [16, 16, k, 1, 1, 1]},
            {"MIBlock": [16, 16, k, 1, 1, 1], "MatrixInstruction": [16, 16, 64, 1]},
            {"MatrixInstruction": [16, 16, k, 1]},
        )
        for state in states:
            assert subtileMXScaleGeometryReason(dict(state, ProblemType=problemType)) == reason


def test_the_scales_of_each_tensor_are_checked():
    """The first tensor whose scales the geometry does not implement gives the reason."""
    from tensilelite.Common.DataType import DataType
    from tensilelite.SolutionStructs.Solution import subtileMXScaleGeometryReason

    def reason(typeA, typeB, k=128, blockA=32, blockB=32):
        problemType = {
            "DataTypeA": DataType(typeA),
            "DataTypeB": DataType(typeB),
            "MXBlockA": blockA,
            "MXBlockB": blockB,
        }
        return subtileMXScaleGeometryReason({"ProblemType": problemType, "MatrixInstK": k})

    # 6-bit data shares the fp4 geometry.
    assert reason("F6", "B6") is None

    assert reason("F8", "F4") is None
    assert reason("F8", "H") == (
        "UseSubtileImpl=1 has no MX scale geometry for data type H (MXBlockB=32)"
    )
    assert reason("H", "F8") == (
        "UseSubtileImpl=1 has no MX scale geometry for data type H (MXBlockA=32)"
    )
    assert reason("F4", "F8", k=32) == (
        "UseSubtileImpl=1 applies MX scales of data type F4 (MXBlockA=32) with MatrixInstK 128 "
        "only, got 32"
    )
    # A tensor without an MX block has no scales to read.
    assert reason("H", "F8", blockA=0) is None
    assert reason("H", "B", k=16, blockA=0, blockB=0) is None


def test_the_refusal_survives_a_second_construction(capsys):
    """Library creation builds its own Solution from the state of the first one."""
    from tensilelite.SolutionStructs.Solution import Solution

    kernel = {"MatrixInstruction": _mi(32), "DepthU": 256, "LocalReadVectorWidth": -1}
    _, _, refused = _refused("F8", kernel, capsys)
    assembler, isaInfoMap = toolchain_for(_ARCH)
    with config_harness._isolated_globals_with_isa(isaInfoMap):
        again = Solution(
            deepcopy(refused._state),
            False,
            True,
            False,
            assembler,
            isaInfoMap,
            raiseProblemTypeOnTypeMismatch=False,
        )
    assert again["Valid"] is False
    assert _printed(capsys) == [_OTHER_K % ("F8", 32)]


@pytest.mark.parametrize("dataType, width", [("F8", 16), ("F8", -1), ("F4", 32), ("F4", -1)])
def test_scales_the_geometry_implements_derive(dataType, width, capsys):
    """fp8 and fp4 data with scales derive on the scaled instruction, 16x16x128."""
    kernel = {"MatrixInstruction": _mi(128), "DepthU": 256, "LocalReadVectorWidth": width}
    derived = _assert_accepted(dataType, kernel, capsys)
    assert derived["MatrixInstK"] == 128


@pytest.mark.parametrize("dataType, k", [("H", 16), ("H", 32), ("B", 32), ("F8", 32), ("F8", 128)])
def test_a_kernel_without_scales_does_not_select_a_scale_geometry(dataType, k, capsys, monkeypatch):
    """The rule is about the scales. The same instructions without an MX block derive."""
    subtile = importlib.import_module("tensilelite.Components.Subtile.Kernel")
    selected = []
    select = subtile.selectMXScaleGeometry

    def record(kernel, tc):
        selected.append(tc)
        return select(kernel, tc)

    monkeypatch.setattr(subtile, "selectMXScaleGeometry", record)
    kernel = {"MatrixInstruction": _mi(k), "LocalReadVectorWidth": -1}
    _assert_accepted(dataType, kernel, capsys, scales=False)
    assert selected == []


def test_a_solution_pool_drops_the_refused_kernel_and_keeps_the_valid_one(capsys):
    """A refused entry does not stop the pool from returning its valid solutions."""
    # A step hands the constructor a config, which is a pool entry that is not derived.
    refused, valid = (
        _derive(
            "F8", {"MatrixInstruction": _mi(k), "DepthU": 256, "LocalReadVectorWidth": 16}, capsys
        )[1]
        for k in (32, 128)
    )
    assert (refused["MatrixInstK"], valid["MatrixInstK"]) == (32, 128)

    problemType = dict(_PROBLEM_TYPE, DataType="F8", **_MX)
    constructed, solutions, printed = _pool(problemType, [refused, valid], capsys)
    # A refused entry is an invalid Solution. None would mean its construction raised.
    assert [entry is not None and entry["Valid"] for entry in constructed] == [False, True]
    assert constructed[0] is not None
    assert printed == [_OTHER_K % ("F8", 32)]
    assert len(solutions) == 1 and solutions[0] is constructed[1]
    assert solutions[0]["MatrixInstK"] == 128


def test_a_solution_pool_drops_an_already_derived_kernel(capsys):
    """A derived pool entry skips the derivation, so the constructor repeats the check after it."""
    # A half kernel without scales derives completely. The pool's problem type has the scales.
    kernel = {"MatrixInstruction": _mi(16), "LocalReadVectorWidth": 8}
    derived = _derive("H", kernel, capsys, scales=False)[0]
    assert derived is not None and derived["Valid"] is True
    saved = dict(derived.getAttributes())
    del saved["ProblemType"]
    assert saved["AssignedProblemIndependentDerivedParameters"] is True
    assert saved["AssignedDerivedParameters"] is True

    problemType = dict(_PROBLEM_TYPE, DataType="H", **_MX)
    constructed, solutions, printed = _pool(problemType, [saved], capsys)
    # A refused entry is an invalid Solution. None would mean its construction raised.
    assert len(constructed) == 1 and constructed[0] is not None
    assert constructed[0]["Valid"] is False
    assert printed == [_NO_GEOMETRY % "H"]
    assert solutions == []


@pytest.mark.parametrize(
    "omitted", [(), ("PackedC0IndicesX",)], ids=["as-stored", "without-a-derived-field"]
)
def test_a_logic_file_with_a_refused_kernel_loads_with_an_invalid_solution(
    omitted, monkeypatch, capsys
):
    """A tool that loads the logic file without printing gets an invalid solution.

    The stored fp4 kernel is rewritten with a 16x16x32 matrix instruction. Library creation
    reads derived fields of a refused solution as it does of a valid one, and builds its own
    Solution from the state of the first one.
    """
    from tensilelite import LibraryIO

    shared_isa_info_map_or_skip(_ARCH)
    assembler, isaInfoMap = toolchain_for(_ARCH)
    document = LibraryIO.read(str(_LOGIC), customizedLoader=True)
    (state,) = document[5]
    assert state["UseSubtileImpl"] is True and state["MatrixInstruction"] == [16, 16, 128, 1]
    state["MatrixInstruction"] = [16, 16, 32, 1]
    state["MatrixInstK"] = 32
    state["MIBlock"] = [16, 16, 32, 1] + list(state["MIBlock"][4:])
    for key in omitted:
        del state[key]

    reasons = []
    generator = importlib.import_module("tensilelite.SolutionStructs.Solution")
    reject = generator.reject

    def record(state, printReason=True, *words):
        reasons.append(" ".join(str(word) for word in words))
        return reject(state, printReason, *words)

    monkeypatch.setattr(generator, "reject", record)
    capsys.readouterr()
    with config_harness._isolated_globals_with_isa(isaInfoMap):
        logic = LibraryIO.parseLibraryLogicData(
            document, str(_LOGIC), assembler, False, False, False, isaInfoMap, False
        )
    assert _printed(capsys) == []
    assert len(logic.solutions) == 1
    assert logic.solutions[0]["Valid"] is False
    assert logic.solutions[0]["MatrixInstK"] == 32
    records = list(logic.library.solutions.values())
    assert [record.originalSolution["Valid"] for record in records] == [False]
    assert reasons[0] == (_OTHER_K % ("F4", 32))[len("reject: ") :]
