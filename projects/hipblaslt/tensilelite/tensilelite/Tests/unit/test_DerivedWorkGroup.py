# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The benchmark step rejects a kernel whose derived WorkGroup is not in the registry.

Config validation checks the requested ``WorkGroup`` against the registry
``validParameters["WorkGroup"]``, which lists work groups of 32 to 1024 threads. A 9-item
``MatrixInstruction`` then replaces the first two entries and keeps the third, LocalSplitU.
At 64 threads per wave a 2x4 wave group turns the requested ``[16, 16, 4]`` into
``[32, 16, 4]``, 2048 threads, which the work-group validator of ``TensileLogic --check-all``
rejects.

The step checks the ``WorkGroup`` after ``Solution`` returns, and only if the solution is
valid. The tests that call ``_derive`` take each kernel from a fork permutation of a benchmark
config. No kernel is assembled or run, so the tests need no GPU.
"""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

import config_harness
from toolchain_test_helpers import shared_isa_info_map_or_skip, toolchain_for

pytestmark = pytest.mark.unit

_PROBLEM_TYPE = {
    "OperationType": "GEMM",
    "DataType": "H",
    "DestDataType": "H",
    "ComputeDataType": "s",
    "HighPrecisionAccumulate": True,
    "TransposeA": False,
    "TransposeB": False,
    "UseBeta": True,
    "Batched": True,
}

# (wave group, LocalSplitU) layouts of more than 1024 threads at 64 per wave, each with the
# architectures on which no other rule rejects it. gfx942 has enough LDS for the first two
# only.
_TOO_MANY = {
    ((2, 4), 4): ("gfx942", "gfx950"),
    ((4, 2), 4): ("gfx942", "gfx950"),
    ((8, 2), 2): ("gfx950",),
    ((4, 4), 2): ("gfx950",),
    ((4, 4), 4): ("gfx950",),
}
# Layouts of 1024 threads or fewer at 64 per wave. The first three have exactly 1024.
_FITS = [((2, 4), 2), ((4, 2), 2), ((2, 2), 4), ((2, 4), 1), ((1, 1), 4)]


def _cases(layouts, archs=None):
    """One case per layout and architecture, named like ``gfx950-2x4-lsu4``."""
    return [
        pytest.param(
            arch, waveGroup, localSplitU, id="%s-%dx%d-lsu%d" % (arch, *waveGroup, localSplitU)
        )
        for waveGroup, localSplitU in layouts
        for arch in (archs or layouts[waveGroup, localSplitU])
    ]


def _kernel(waveGroup, localSplitU):
    return {
        # shape [M, N, K, B], block M, wave tile [M, N], wave group [M, N]
        "MatrixInstruction": [16, 16, 16, 1, 1, 1, 1, *waveGroup],
        # A 9-item MatrixInstruction keeps only the third entry of the requested WorkGroup.
        "WorkGroup": [16, 16, localSplitU],
        "DepthU": 128,
        "PrefetchGlobalRead": 2,
        "1LDSBuffer": 0,
        "GlobalSplitU": -1,
    }


def _workGroup(waveGroup, localSplitU, wavefront):
    """The WorkGroup ``matrixInstructionToMIParameters`` derives for ``_kernel``."""
    waves = waveGroup[0] * waveGroup[1]
    first = 16 * waveGroup[0]
    return [first, waves * wavefront // first, localSplitU]


def _sizeGroup(forks):
    """A benchmark size group with the fork parameters ``forks`` (name to list of values)."""
    return {
        "InitialSolutionParameters": None,
        "BenchmarkCommonParameters": [{"KernelLanguage": ["Assembly"]}],
        "ForkParameters": [{key: values} for key, values in forks.items()],
        "BenchmarkJoinParameters": None,
        "BenchmarkFinalParameters": [{"ProblemSizes": [{"Exact": [128, 128, 1, 128]}]}],
    }


def _derive(arch, kernel, capsys):
    """Derive one kernel for ``arch`` as a benchmark step does.

    Returns the result of the builder, ``_build_and_validate_solution`` (the Solution, or None
    for a rejected kernel), the Solution it constructed, and the "reject:" lines it printed.
    """
    import tensilelite.BenchmarkProblems as benchmarkProblems
    from tensilelite.BenchmarkStructs import BenchmarkProcess, constructForkPermutations
    from tensilelite.Common.Types import makeDebugConfig
    from tensilelite.SolutionStructs.Solution import Solution

    shared_isa_info_map_or_skip(arch)
    assembler, isaInfoMap = toolchain_for(arch)
    sizeGroup = _sizeGroup({key: [value] for key, value in kernel.items()})
    built = []

    def build(*args, **kwargs):
        built.append(Solution(*args, **kwargs))
        return built[-1]

    capsys.readouterr()
    with config_harness._isolated_globals_with_isa(isaInfoMap):
        with pytest.MonkeyPatch.context() as patch:
            # The builder returns None for a rejected kernel, so keep the Solution it built.
            patch.setattr(benchmarkProblems, "Solution", build)
            process = BenchmarkProcess(deepcopy(_PROBLEM_TYPE), sizeGroup, False)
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
    lines = capsys.readouterr().out.splitlines()
    # The builder reports an exception in the derivation with this line and returns None.
    assert [line for line in lines if line.startswith("Error processing permutation")] == []
    assert len(built) == 1, lines
    return derived, built[0], [line.strip() for line in lines if line.startswith("reject:")]


def _logicCheckAccepts(workGroup):
    """True if the work-group validator of ``TensileLogic --check-all`` accepts ``workGroup``
    in a solution that is otherwise valid."""
    from tensilelite.logic.valid_work_group import _validateWorkGroup

    return _validateWorkGroup(
        {"WorkGroup": workGroup, "Valid": True, "SolutionIndex": 0}, Path(".")
    )


def _assert_rejected(arch, wavefront, waveGroup, localSplitU, capsys):
    workGroup = _workGroup(waveGroup, localSplitU, wavefront)
    threads = workGroup[0] * workGroup[1] * workGroup[2]
    derived, built, rejections = _derive(arch, _kernel(waveGroup, localSplitU), capsys)
    assert derived is None
    assert built["Valid"] is False
    assert built["WorkGroup"] == workGroup
    assert rejections == [
        "reject: WorkGroup %s (%d threads) is not a valid WorkGroup" % (workGroup, threads)
    ]
    assert _logicCheckAccepts(workGroup) is False


def _assert_accepted(arch, wavefront, waveGroup, localSplitU, capsys):
    workGroup = _workGroup(waveGroup, localSplitU, wavefront)
    derived, built, rejections = _derive(arch, _kernel(waveGroup, localSplitU), capsys)
    assert derived is built and rejections == []
    assert derived["Valid"] is True
    assert derived["WorkGroup"] == workGroup
    assert derived["LocalSplitU"] == localSplitU
    assert derived["NumThreads"] == workGroup[0] * workGroup[1] * workGroup[2] <= 1024
    assert _logicCheckAccepts(derived["WorkGroup"]) is True


@pytest.mark.parametrize("arch, waveGroup, localSplitU", _cases(_TOO_MANY))
def test_a_layout_of_more_than_1024_threads_is_rejected(arch, waveGroup, localSplitU, capsys):
    """The requested WorkGroup is in the registry. The one computed from the wave group is
    not."""
    from tensilelite.Common.ValidParameters import validParameters

    assert _kernel(waveGroup, localSplitU)["WorkGroup"] in validParameters["WorkGroup"]
    _assert_rejected(arch, 64, waveGroup, localSplitU, capsys)


@pytest.mark.parametrize("arch, waveGroup, localSplitU", _cases(_FITS, ("gfx942", "gfx950")))
def test_a_layout_of_1024_threads_or_fewer_is_accepted(arch, waveGroup, localSplitU, capsys):
    _assert_accepted(arch, 64, waveGroup, localSplitU, capsys)


def test_a_2x4_wave_group_with_lsu_4_is_accepted_at_32_threads_per_wave(capsys):
    """A 2x4 wave group with LocalSplitU 4 is 2048 threads at 64 per wave and 1024 at 32 per
    wave, the wavefront size on gfx1201."""
    _assert_accepted("gfx1201", 32, (2, 4), 4, capsys)


# Keys assigned at different stages of the derivation.
_DERIVED = (
    "MacroTile0",
    "MacroTile1",
    "LdsNumBytes",
    "NumElementsPerThread",
    "_GlobalAccumulation",
)


def test_a_rejected_kernel_is_derived_in_full_and_no_reject_keeps_it(capsys):
    """The same request with ``NoReject`` is kept, and is the reference for a complete
    derivation."""
    kernel = _kernel((2, 4), 4)
    derived, rejected, _ = _derive("gfx950", kernel, capsys)
    assert derived is None
    kept, built, rejections = _derive("gfx950", dict(kernel, NoReject=True), capsys)
    assert kept is built and rejections == []
    assert kept["Valid"] is True and kept["NoReject"] is True
    assert kept["WorkGroup"] == [32, 16, 4] and kept["NumThreads"] == 2048
    assert rejected["Valid"] is False and rejected["NoReject"] is False
    assert rejected["AssignedDerivedParameters"] is True
    assert sorted(rejected.keys()) == sorted(kept.keys())
    assert [rejected[key] for key in _DERIVED] == [kept[key] for key in _DERIVED]
    assert (rejected["MacroTile0"], rejected["MacroTile1"]) == (32, 64)


def test_the_rule_adds_no_reason_to_a_kernel_another_rule_rejects(capsys):
    """Another rule rejects ``ActivationAlt``. The WorkGroup rule runs only on a valid
    solution, so that reason stays the only one."""
    kernel = dict(_kernel((2, 4), 4), ActivationAlt=True)
    derived, built, rejections = _derive("gfx950", kernel, capsys)
    assert derived is None and built["Valid"] is False
    assert built["WorkGroup"] == [32, 16, 4]
    assert rejections == ["reject: Currently does not accept ActivationAlt."]


def test_a_step_with_reasons_off_accepts_only_the_1024_thread_fork(capsys):
    """A step derives its forks with ``PrintSolutionRejectionReason`` off, the default. Of
    LocalSplitU 4 and 2 on a 2x4 wave group it accepts the 1024-thread kernel only."""
    import tensilelite.BenchmarkProblems as benchmarkProblems
    from tensilelite.BenchmarkBuild import runBuildStages
    from tensilelite.BenchmarkStructs import BenchmarkProcess, constructForkPermutations
    from tensilelite.Common.Types import makeDebugConfig

    arch = "gfx950"
    shared_isa_info_map_or_skip(arch)
    assembler, isaInfoMap = toolchain_for(arch)
    forks = {key: [value] for key, value in _kernel((2, 4), 4).items()}
    # ``_candidateSolutionStages`` keeps the first of two solutions with the same name, so the
    # 2048-thread fork is first.
    forks["WorkGroup"] = [[16, 16, 4], [16, 16, 2]]
    build = benchmarkProblems._build_and_validate_solution
    built = []

    def record(solution, *args, **kwargs):
        derived = build(solution, *args, **kwargs)
        built.append((solution["WorkGroup"], derived is not None))
        return derived

    capsys.readouterr()
    with config_harness._isolated_globals_with_isa(isaInfoMap):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(benchmarkProblems, "_build_and_validate_solution", record)
            process = BenchmarkProcess(deepcopy(_PROBLEM_TYPE), _sizeGroup(forks), False)
            step = process[0]
            permutations = list(constructForkPermutations(step.forkParams, step.paramGroups))
            stages = benchmarkProblems._candidateSolutionStages(
                process.problemType,
                step.constantParams,
                permutations,
                assembler,
                makeDebugConfig({}),
                isaInfoMap,
            )
            solutions = runBuildStages([stages], 1)[0].result()
    lines = capsys.readouterr().out.splitlines()
    assert sorted(built) == [([32, 16, 2], True), ([32, 16, 4], False)]
    assert [solution["WorkGroup"] for solution in solutions] == [[32, 16, 2]]
    diagnostics = ("reject:", "rejecting solution", "Error processing permutation")
    assert [line for line in lines if line.startswith(diagnostics)] == []


class _State:
    """Stands in for a Solution that holds only the given keys."""

    def __init__(self, **state):
        self._state = state

    def __getitem__(self, key):
        return self._state[key]

    def getAttributes(self):
        return self._state


def test_the_rule_does_not_read_the_solution_for_a_listed_work_group():
    """For a listed WorkGroup the rule never reads the solution, so ``object()`` is enough."""
    from tensilelite.SolutionStructs.Validators.WorkGroup import rejectUnlistedWorkGroup

    for workGroup in ([16, 16, 1], [32, 16, 2], [32, 1, 1], [1, 1, 96]):
        assert rejectUnlistedWorkGroup(workGroup, object()) is False
    assert rejectUnlistedWorkGroup([32, 16, 2], object(), False) is False


@pytest.mark.parametrize(
    "workGroup, threads",
    [
        pytest.param([48, 1, 1], 48, id="48-threads"),
        pytest.param([32, 1, 3], 96, id="third-entry-3"),
        pytest.param([128, 0, 4], 0, id="second-entry-0"),
    ],
)
def test_the_rule_rejects_unlisted_work_groups_within_1024_threads(workGroup, threads, capsys):
    """The registry leaves out some work groups of 1024 threads or fewer. Its thread counts
    are multiples of 32 from 32 up, and it lists only some third entries."""
    from tensilelite.SolutionStructs.Validators.WorkGroup import rejectUnlistedWorkGroup

    solution = _State(Valid=True)
    capsys.readouterr()
    assert rejectUnlistedWorkGroup(workGroup, solution) is True
    assert solution["Valid"] is False
    assert capsys.readouterr().out.strip() == (
        "reject: WorkGroup %s (%d threads) is not a valid WorkGroup" % (workGroup, threads)
    )


def test_the_rule_rejects_without_printing_when_reasons_are_off(capsys):
    from tensilelite.SolutionStructs.Validators.WorkGroup import rejectUnlistedWorkGroup

    solution = _State(Valid=True)
    capsys.readouterr()
    assert rejectUnlistedWorkGroup([32, 16, 4], solution, False) is True
    assert solution["Valid"] is False
    assert capsys.readouterr().out == ""


_NINE_ITEMS = [16, 16, 16, 1, 1, 1, 1, 2, 4]
_CONVERTED = {"MatrixInstruction": [16, 16, 16, 1], "WorkGroup": [32, 16, 4]}


def _build(monkeypatch, state, matrixInstruction, workGroup, converted=None, silent=False):
    """Run the benchmark step's builder with stand-ins for the MatrixInstruction helpers and
    for Solution, with rejection reasons on.

    ``converted`` is what the conversion of a 9-item MatrixInstruction returns, and ``state``
    is what the Solution constructor returns.
    """
    import tensilelite.BenchmarkProblems as benchmarkProblems

    monkeypatch.setattr(benchmarkProblems, "validateMIParameters", lambda *args: True)
    monkeypatch.setattr(
        benchmarkProblems, "matrixInstructionToMIParameters", lambda *args: converted
    )
    monkeypatch.setattr(benchmarkProblems, "Solution", lambda *args: state)
    request = {
        "ProblemType": {},
        "ISA": "isa",
        "MatrixInstruction": matrixInstruction,
        "WavefrontSize": 64,
        "WorkGroup": workGroup,
    }
    debugConfig = SimpleNamespace(
        splitGSU=False, printSolutionRejectionReason=True, printIndexAssignmentInfo=False
    )
    return benchmarkProblems._build_and_validate_solution(
        request, None, debugConfig, {}, silent=silent
    )


def test_the_step_keeps_a_no_reject_solution_that_has_no_thread_count(monkeypatch, capsys):
    """An early return of the derivation can leave ``Valid`` set before ``NumThreads`` is
    assigned. With ``NoReject`` the builder returns that solution."""
    kept = _State(Valid=True, NoReject=True, WorkGroup=[32, 16, 4])
    capsys.readouterr()
    assert _build(monkeypatch, kept, _NINE_ITEMS, [16, 16, 4], _CONVERTED) is kept
    assert kept.getAttributes() == {"Valid": True, "NoReject": True, "WorkGroup": [32, 16, 4]}
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("silent", [False, True], ids=["summary", "silent"])
def test_the_step_rejects_a_solution_with_no_thread_count_without_no_reject(
    silent, monkeypatch, capsys
):
    """``silent`` drops the builder's summary line and keeps the rule's reason."""
    rejected = _State(Valid=True, NoReject=False, WorkGroup=[32, 16, 4])
    capsys.readouterr()
    assert _build(monkeypatch, rejected, _NINE_ITEMS, [16, 16, 4], _CONVERTED, silent) is None
    assert rejected["Valid"] is False
    lines = capsys.readouterr().out.splitlines()
    assert [line for line in lines if line.startswith("reject:")] == [
        "reject: WorkGroup [32, 16, 4] (2048 threads) is not a valid WorkGroup"
    ]
    assert not (silent and [line for line in lines if line.startswith("rejecting solution")])


def test_the_step_checks_the_requested_work_group_without_a_matrix_instruction(
    monkeypatch, capsys
):
    """The rule runs on every valid solution the builder constructs. Without a 9-item
    MatrixInstruction it sees the requested WorkGroup."""
    rejected = _State(Valid=True, WorkGroup=[48, 1, 1])
    capsys.readouterr()
    assert _build(monkeypatch, rejected, [], [48, 1, 1]) is None
    assert rejected["Valid"] is False
    lines = capsys.readouterr().out.splitlines()
    assert [line for line in lines if line.startswith("reject:")] == [
        "reject: WorkGroup [48, 1, 1] (48 threads) is not a valid WorkGroup"
    ]
