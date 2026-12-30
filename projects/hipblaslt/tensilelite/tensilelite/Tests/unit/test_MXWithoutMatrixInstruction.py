# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""MX scales on a kernel without a matrix instruction are refused with a reason.

MX scales are operands of the matrix instruction. A kernel without one
(``MatrixInstruction: []``) multiplies and accumulates with the MAC components, which take
no scale, so it cannot apply the scales of ``MXBlockA`` or ``MXBlockB``. ``Solution``
refuses the request with a reason. Without the refusal the constructor raises
``KeyError: 'MIWaveTileA'`` or ``'MIWaveTileB'`` where it copies matrix-instruction keys
for the scale tensors, or ``KeyError: 'MatrixInstK'`` in the subtile derivation. A benchmark
step reports either one as "Error processing permutation" and drops the kernel.

Most cases derive one fork permutation of a benchmark config as a benchmark step derives
it. The others construct a solution pool entry or load a logic file. Nothing is assembled or
run.
"""

import importlib
import os
from copy import deepcopy

import pytest

import config_harness
from toolchain_test_helpers import shared_isa_info_map_or_skip, toolchain_for

pytestmark = pytest.mark.unit

_PROBLEM_TYPE = {
    "OperationType": "GEMM",
    "DataType": "F8",
    "DestDataType": "s",
    "ComputeDataType": "s",
    "HighPrecisionAccumulate": True,
    "TransposeA": False,
    "TransposeB": False,
    "UseBeta": True,
    "Batched": True,
}

_MX = {
    "a": {"MXBlockA": 32, "DataTypeMXSA": "E8"},
    "b": {"MXBlockB": 32, "DataTypeMXSB": "E8"},
    "both": {"MXBlockA": 32, "DataTypeMXSA": "E8", "MXBlockB": 32, "DataTypeMXSB": "E8"},
}

# ScheduleIterAlg 1 keeps the rule for schedules 2 and 3 from refusing this kernel first.
_VECTOR_KERNEL = {
    "MatrixInstruction": [],
    "ThreadTile": [2, 2],
    "WorkGroup": [16, 16, 1],
    "DepthU": 8,
    "GlobalReadVectorWidthA": 1,
    "GlobalReadVectorWidthB": 1,
    "VectorWidthA": 1,
    "VectorWidthB": 1,
    "ScheduleIterAlg": 1,
    "PrefetchGlobalRead": 1,
    "GlobalSplitU": -1,
}

# This gfx1250 kernel has a matrix instruction that takes MX scales.
_MATRIX_KERNEL = {
    "MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 2, 2],
    "DepthU": 128,
    "PrefetchGlobalRead": 2,
    "1LDSBuffer": 0,
    "GlobalSplitU": -1,
    "MXScaleFormat": "InMemorySwizzle",
    "TDMInst": 3,
    "LDSTrInst": True,
    "ExpandPointerSwap": False,
}

# This gfx1250 logic file has an MX problem type (scales on A and B) and one stored kernel.
_LOGIC = os.path.join(
    os.path.dirname(__file__), "characterization", "_codegen", "data", "gfx1250", "F4_MX.yaml"
)
# The stored kernel has these keys for its matrix instruction.
_MATRIX_INSTRUCTION_KEYS = (
    "MIBlock",
    "MIInputPerThread",
    "MIInputPerThreadA",
    "MIInputPerThreadB",
    "MIInputPerThreadMXSA",
    "MIInputPerThreadMXSB",
    "MIInputPerThreadMetadata",
    "MIOutputVectorWidth",
    "MIRegPerOut",
    "MIWaveGroup",
    "MIWaveTile",
    "MIWaveTileA",
    "MIWaveTileB",
    "MIWaveTileMXSA",
    "MIWaveTileMXSB",
    "MIWaveTileMetadata",
    "MatrixInstB",
    "MatrixInstBM",
    "MatrixInstBN",
    "MatrixInstK",
    "MatrixInstM",
    "MatrixInstN",
)

_REASON = (
    "MX scales (MXBlockA=%d, MXBlockB=%d) are implemented only for kernels with a matrix "
    "instruction. The scales are operands of that instruction, which this kernel does not "
    "have. Set a MatrixInstruction"
)


def _reason(problemType):
    """Return the line the generator prints for ``problemType``."""
    return "reject: " + _REASON % (problemType.get("MXBlockA", 0), problemType.get("MXBlockB", 0))


def _derive(arch, problemType, kernel, capsys):
    """Derive one kernel of one problem type for ``arch`` as a benchmark step does.

    Return what the step returned (None when it did not accept the kernel), the config it
    handed to the ``Solution`` constructor, the Solutions the constructor returned, and the
    lines the step printed for a rejection ("reject:") or for an exception it swallowed
    ("Error processing permutation: ...").
    """
    import tensilelite.BenchmarkProblems as benchmarkProblems
    from tensilelite.BenchmarkStructs import BenchmarkProcess, constructForkPermutations
    from tensilelite.Common.Types import makeDebugConfig

    shared_isa_info_map_or_skip(arch)
    assembler, isaInfoMap = toolchain_for(arch)
    sizeGroup = {
        "InitialSolutionParameters": None,
        "BenchmarkCommonParameters": [{"KernelLanguage": ["Assembly"]}],
        "ForkParameters": [{key: [value]} for key, value in kernel.items()],
        "BenchmarkJoinParameters": None,
        "BenchmarkFinalParameters": [{"ProblemSizes": [{"Exact": [128, 128, 1, 128]}]}],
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
        process = BenchmarkProcess(deepcopy(problemType), sizeGroup, False)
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


def _assert_refused(arch, problemType, kernel, capsys):
    """Assert that the step refused the kernel without an exception.

    Return the reasons it printed.
    """
    derived, _, built, printed = _derive(arch, problemType, kernel, capsys)
    rejections = [line for line in printed if line.startswith("reject:")]
    # The step prints an "Error processing permutation" line for an exception it swallows.
    assert printed == rejections, printed
    assert derived is None
    assert len(built) == 1 and built[0]["Valid"] is False
    return rejections


def _assert_accepted(arch, problemType, kernel, capsys):
    """Assert that the step accepted the kernel without a rejection or an exception.

    Return its Solution.
    """
    derived, _, built, printed = _derive(arch, problemType, kernel, capsys)
    assert printed == []
    assert len(built) == 1 and built[0] is derived
    assert derived["Valid"] is True
    return derived


def _pool(arch, problemType, entries, capsys):
    """Run a solution pool of ``entries`` for ``arch`` with rejection printing on.

    Return what the pool's worker constructed for each entry (None when the construction
    raised), the solutions the pool kept, and the lines printed for a rejection or for an
    exception the worker swallowed ("Error creating solution from pool: ...").
    """
    import tensilelite.BenchmarkProblems as benchmarkProblems
    from tensilelite.Common.Types import makeDebugConfig

    assembler, isaInfoMap = toolchain_for(arch)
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


@pytest.mark.parametrize(
    "arch, mx",
    [
        ("gfx1250", "a"),
        ("gfx1250", "b"),
        ("gfx1250", "both"),
        ("gfx942", "both"),
        ("gfx1201", "both"),
    ],
)
def test_mx_scales_on_a_vector_kernel_are_refused_with_a_reason(arch, mx, capsys):
    """The scales are on A, on B or on both.

    On gfx942 and gfx1201 an earlier rule refuses scales on one tensor only.
    """
    problemType = dict(_PROBLEM_TYPE, **_MX[mx])
    rejections = _assert_refused(arch, problemType, _VECTOR_KERNEL, capsys)
    assert rejections == [_reason(problemType)]


def test_a_mixed_8bit_float_request_is_refused_with_a_reason(capsys):
    """The request is F8N by B8N with the scale on B, where the missing key is ``MIWaveTileB``."""
    problemType = dict(_PROBLEM_TYPE, DataType="F8N", DataTypeB="B8N", **_MX["b"])
    rejections = _assert_refused("gfx1250", problemType, _VECTOR_KERNEL, capsys)
    assert rejections == [_reason(problemType)]


@pytest.mark.parametrize("arch", ["gfx950", "gfx1250"])
def test_a_subtile_request_is_refused_before_the_subtile_derivation(arch, capsys):
    """UseSubtileImpl stays on for gfx950 and gfx1250, and its derivation reads ``MatrixInstK``."""
    problemType = dict(_PROBLEM_TYPE, **_MX["both"])
    kernel = dict(_VECTOR_KERNEL, UseSubtileImpl=True)
    rejections = _assert_refused(arch, problemType, kernel, capsys)
    assert rejections == [_reason(problemType)]


def test_noreject_does_not_make_the_request_valid(capsys):
    """NoReject silences the reason, but the solution is invalid."""
    problemType = dict(_PROBLEM_TYPE, **_MX["b"])
    kernel = dict(_VECTOR_KERNEL, NoReject=True)
    assert _assert_refused("gfx1250", problemType, kernel, capsys) == []


# A rule ahead of this one refuses each of these requests. Each entry is the architecture, the
# scales, the kernel parameters it adds and the start of that rule's reason. The gfx950 rule
# goes on after its rejection. The others return.
_EARLIER_RULES = {
    "scales-on-a-only": (
        "gfx942",
        "a",
        {},
        "MX scales on one tensor only (MXBlockA=32, MXBlockB=0) are implemented only for gfx1250",
    ),
    "scales-on-b-only": (
        "gfx942",
        "b",
        {},
        "MX scales on one tensor only (MXBlockA=0, MXBlockB=32) are implemented only for gfx1250",
    ),
    "scales-on-a-only-with-subtile": (
        "gfx1250",
        "a",
        {"UseSubtileImpl": True},
        "MX scales on one tensor only (MXBlockA=32, MXBlockB=0) are not implemented with "
        "UseSubtileImpl",
    ),
    "gfx950-without-subtile": ("gfx950", "both", {}, "gfx950 MX requires UseSubtileImpl"),
    "schedule-3": (
        "gfx1250",
        "both",
        {"ScheduleIterAlg": 3},
        "SIA2 and SIA3 only support MatrixInstruction",
    ),
    "generated-128x4-scale-format": (
        "gfx1250",
        "both",
        {"MXScaleFormat": "HostPreSwizzle128x4"},
        "MXScaleFormat=HostPreSwizzle128x4 is only implemented by handwritten custom kernels",
    ),
}


@pytest.mark.parametrize("earlier", sorted(_EARLIER_RULES))
def test_a_rule_that_refuses_the_request_earlier_keeps_its_reason(earlier, capsys):
    """The earlier rule rejects once, with its own reason."""
    arch, mx, kernel, reason = _EARLIER_RULES[earlier]
    problemType = dict(_PROBLEM_TYPE, **_MX[mx])
    rejections = _assert_refused(arch, problemType, dict(_VECTOR_KERNEL, **kernel), capsys)
    assert len(rejections) == 1 and rejections[0].startswith("reject: " + reason)


@pytest.mark.parametrize("earlier", sorted(_EARLIER_RULES))
def test_noreject_past_an_earlier_rule_does_not_make_the_request_valid(earlier, capsys):
    """NoReject silences the earlier rule as well, but the solution is invalid."""
    arch, mx, kernel, _ = _EARLIER_RULES[earlier]
    problemType = dict(_PROBLEM_TYPE, **_MX[mx])
    kernel = dict(_VECTOR_KERNEL, NoReject=True, **kernel)
    assert _assert_refused(arch, problemType, kernel, capsys) == []


def test_a_solution_pool_drops_the_refused_kernel_and_keeps_the_valid_one(capsys):
    """A refused entry does not stop the pool from returning its valid solutions."""
    problemType = dict(_PROBLEM_TYPE, TransposeA=True, **_MX["both"])
    # The config a step hands to the constructor is a pool entry that is not derived.
    vector, matrix = (
        _derive("gfx1250", problemType, kernel, capsys)[1]
        for kernel in (_VECTOR_KERNEL, _MATRIX_KERNEL)
    )
    assert vector["EnableMatrixInstruction"] is False and matrix["EnableMatrixInstruction"] is True

    constructed, solutions, printed = _pool("gfx1250", problemType, [vector, matrix], capsys)
    # A refused entry is an invalid Solution. None would mean its construction raised.
    assert [entry is not None and entry["Valid"] for entry in constructed] == [False, True]
    assert constructed[0] is not None
    assert printed == [_reason(problemType)]
    assert len(solutions) == 1 and solutions[0] is constructed[1]


def test_a_solution_pool_drops_an_entry_that_another_rule_refuses(capsys):
    """The pool keeps valid solutions only, whichever rule refused the others."""
    problemType = dict(_PROBLEM_TYPE, DataType="s")
    refused, valid = (
        _derive("gfx1250", problemType, kernel, capsys)[1]
        for kernel in (dict(_VECTOR_KERNEL, ScheduleIterAlg=3), _VECTOR_KERNEL)
    )

    constructed, solutions, printed = _pool("gfx1250", problemType, [refused, valid], capsys)
    assert [entry is not None and entry["Valid"] for entry in constructed] == [False, True]
    assert constructed[0] is not None
    assert printed == ["reject: SIA2 and SIA3 only support MatrixInstruction"]
    assert len(solutions) == 1 and solutions[0] is constructed[1]


def test_a_solution_pool_drops_an_already_derived_kernel(capsys):
    """A derived pool entry skips the derivation, so the constructor repeats the check after it."""
    # The fp32 vector kernel derives completely. The pool's problem type has the scales.
    derived = _assert_accepted("gfx1250", dict(_PROBLEM_TYPE, DataType="s"), _VECTOR_KERNEL, capsys)
    saved = dict(derived.getAttributes())
    del saved["ProblemType"]
    assert saved["AssignedProblemIndependentDerivedParameters"] is True
    assert saved["AssignedDerivedParameters"] is True

    problemType = dict(_PROBLEM_TYPE, DataType="s", **_MX["both"])
    constructed, solutions, printed = _pool("gfx1250", problemType, [saved], capsys)
    # A refused entry is an invalid Solution. None would mean its construction raised.
    assert len(constructed) == 1 and constructed[0] is not None
    assert constructed[0]["Valid"] is False
    assert printed == [_reason(problemType)]
    assert solutions == []


def _vector_kernel_logic(schedule):
    """Return the logic file's document with its stored kernel rewritten as a vector kernel."""
    from tensilelite import LibraryIO

    document = LibraryIO.read(_LOGIC, customizedLoader=True)
    (state,) = document[5]
    state.update(EnableMatrixInstruction=False, MatrixInstruction=[], ScheduleIterAlg=schedule)
    for key in ("MacroTile0", *_MATRIX_INSTRUCTION_KEYS):
        del state[key]
    return document


@pytest.mark.parametrize(
    "schedule, reason",
    [(1, _REASON % (32, 32)), (3, "SIA2 and SIA3 only support MatrixInstruction")],
    ids=["this-rule", "an-earlier-rule"],
)
def test_a_logic_file_with_a_refused_kernel_loads_with_an_invalid_solution(
    schedule, reason, monkeypatch, capsys
):
    """A tool that loads the rewritten logic file without printing gets an invalid solution.

    With ScheduleIterAlg 3 the schedule rule refuses the vector kernel before this one.
    """
    from tensilelite import LibraryIO

    shared_isa_info_map_or_skip("gfx1250")
    assembler, isaInfoMap = toolchain_for("gfx1250")
    document = _vector_kernel_logic(schedule)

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
            document, _LOGIC, assembler, False, False, False, isaInfoMap, False
        )
    assert _printed(capsys) == []
    assert len(logic.solutions) == 1
    assert logic.solutions[0]["Valid"] is False
    # The library record builds a second Solution from the state of the first.
    records = list(logic.library.solutions.values())
    assert [record.originalSolution["Valid"] for record in records] == [False]
    assert reasons[0] == reason
    assert (_REASON % (32, 32) in reasons) is (schedule == 1)


def test_library_creation_stops_at_the_logic_file_with_the_reason(capsys):
    """Library creation prints rejections, and a rejected logic solution stops it."""
    from tensilelite import LibraryIO

    shared_isa_info_map_or_skip("gfx1250")
    assembler, isaInfoMap = toolchain_for("gfx1250")
    document = _vector_kernel_logic(1)
    capsys.readouterr()
    with config_harness._isolated_globals_with_isa(isaInfoMap):
        with pytest.raises(Exception, match="Any rejection of a LibraryLogic is not expected"):
            LibraryIO.parseLibraryLogicData(
                document, _LOGIC, assembler, False, True, False, isaInfoMap, False
            )
    assert _printed(capsys) == ["reject: " + _REASON % (32, 32)]


@pytest.mark.parametrize(
    "mx, transposeA", [("a", True), ("b", False), ("both", True)], ids=["a", "b", "both"]
)
def test_mx_scales_on_a_matrix_instruction_derive(mx, transposeA, capsys):
    """The same scales on a kernel with a matrix instruction derive, with their keys."""
    problemType = dict(_PROBLEM_TYPE, TransposeA=transposeA, **_MX[mx])
    derived = _assert_accepted("gfx1250", problemType, _MATRIX_KERNEL, capsys)
    scaled = [tc for tc in "AB" if problemType.get("MXBlock" + tc)]
    for tc in "AB":
        if tc in scaled:
            assert derived["MIWaveTileMXS" + tc] == derived["MIWaveTile" + tc] == 2
        else:
            assert "MIWaveTileMXS" + tc not in derived
    assert derived["LocalReadVectorWidthMXS"] == derived["MIInputPerThreadMXS" + scaled[0]]


@pytest.mark.parametrize("arch", ["gfx942", "gfx950", "gfx1201", "gfx1250"])
def test_a_vector_kernel_without_mx_scales_derives(arch, capsys):
    """The rule is about the scales. The same vector kernel of an fp32 problem type is accepted."""
    problemType = dict(_PROBLEM_TYPE, DataType="s")
    derived = _assert_accepted(arch, problemType, _VECTOR_KERNEL, capsys)
    assert derived["EnableMatrixInstruction"] is False
