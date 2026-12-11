# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Independent benchmark steps share one map per CPU phase.

The tests cover the barrier between phases, YAML-order publication and result
collection, flushing on output conflicts, and cache hits bypassing codegen.
Ductile consumes benchmark results before deriving its next candidates.
"""

import importlib
import os
import sys
import threading
import time
import types
import weakref
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import tensilelite.BenchmarkProblems as BP
import tensilelite.BenchmarkBuild as Build
from tensilelite.Common import DebugConfig, IsaVersion
import tensilelite.Common.TimingInstrumentation as Timing
import tensilelite.create_library.run as Run

Parallel = importlib.import_module("tensilelite.Common.Parallel")

pytestmark = pytest.mark.unit

PROBLEM_TYPE_NAME = "Cijk_Ailk_Bljk_HHS_BH"


# ---------------------------------------------------------------------------
# TensileCreateLibrary.Run: one pool for the kernels of several builds
# ---------------------------------------------------------------------------
def _kernelBuild(name, kernels):
    return Run.BenchmarkKernelBuild(
        asmToolchain=None,
        solutions=[],
        kernelWriterAssembly=f"writer-{name}",
        splitGSU=False,
        archNames={},
        errorTolerant=True,
        generateSourcesAndExit=False,
        compress=False,
        removeTemporaries=True,
        destRoot=None,
        assemblyTmpPath=None,
        asmGroups=[],
        asmKernels=kernels,
        rocisaData=f"data-{name}",
        outOptions=f"options-{name}",
        poolSize=7,
        finish=lambda: None,
    )


def _ready(value):
    yield from ()
    return value


class _TrackedStr(str):
    """Weak-referenceable string used to prove codegen buffers are freed before malloc_trim."""


def _exitIfNegative(value):
    if value < 0:
        os._exit(99)
    time.sleep(0.05)
    return value * 10


def _waitFileThenExit(sentinelPath):
    deadline = time.monotonic() + 10.0
    while not Path(sentinelPath).exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    os._exit(99)


def _barrierPid(spec):
    """Rendezvous until `expected` distinct worker PIDs have arrived in `barrierDir`."""
    barrierDir, expected = spec
    pid = os.getpid()
    marker = Path(barrierDir) / f"{pid}.pid"
    marker.write_text(str(pid))
    deadline = time.monotonic() + 30.0
    while len(list(Path(barrierDir).glob("*.pid"))) < expected and time.monotonic() < deadline:
        time.sleep(0.01)
    return pid


def _emitWorkerTiming(value):
    with Timing.timing_context("python_benchpost_naming"):
        return value + 1


class _PicklableLinker:
    def __call__(self, objects, rawPath, threads=None):
        Path(rawPath).parent.mkdir(parents=True, exist_ok=True)
        Path(rawPath).write_text(f"threads={threads};objs={','.join(objects)}")


class _PicklableBundler:
    def compress(self, rawPath, coPath, target):
        Path(coPath).write_text(f"{target}:{Path(rawPath).read_text()}")


class _PicklableStep:
    def __init__(self):
        self.problemSizes = None
        self.biasTypeArgs = None
        self.activationArgs = None
        self.gateTypeArgs = None


def _stubFinishFiles(markerPath, objects):
    Path(markerPath).write_text(f"pid={os.getpid()};objects={','.join(str(o) for o in objects)}")
    return [str(o) for o in objects], "TensileLibrary.dat"


def _workerPid(_item):
    return os.getpid()


def _workerPidSlow(_item):
    time.sleep(0.05)
    return os.getpid()


def _recordLinkThreads(job, threads):
    return (job, threads)


def test_groups_share_each_phase_and_wait_for_all_other_groups(monkeypatch):
    phase = Build.Phase
    completed = []
    lock = threading.Lock()
    # Each group offers only one task per phase. At every barrier the pair can
    # rendezvous only if this map actually includes both groups.
    together = threading.Barrier(2, timeout=10)
    def group(name):
        for current in (phase.DERIVE, phase.GENERATE, phase.ASSEMBLE, phase.LINK, phase.WRITE):
            def work(item, current=current):
                with lock:
                    if current > phase.DERIVE:
                        assert {(current - 1, owner) for owner in ("a", "b")} <= set(completed)
                together.wait()
                with lock:
                    completed.append((current, name))
                return item
            assert (yield Build.BuildStage(current, work, [name])) == [name]
        return name

    with ThreadPoolExecutor(2) as pool:
        getPool = MagicMock(return_value=pool)
        monkeypatch.setattr(Build, "get_memmapping_executor", getPool)
        outcomes = Build.runBuildStages([group("a"), group("b")], 2)
    assert [outcome.result() for outcome in outcomes] == ["a", "b"]
    assert [p for p, _ in completed] == sorted(p for p, _ in completed)
    assert getPool.call_count == 1
    assert getPool.call_args.kwargs["n_jobs"] == 2


def test_skipped_and_empty_phases_do_not_move_later_work_forward():
    # With one worker the first group would link immediately under a per-group scheduler.
    events = []
    def later():
        return (yield Build.BuildStage(Build.Phase.LINK, events.append, ["link"]))
    def earlier():
        assert (yield Build.BuildStage(Build.Phase.GENERATE, int, [])) == []
        return (yield Build.BuildStage(Build.Phase.ASSEMBLE, events.append, ["assemble"]))
    for outcome in Build.runBuildStages([later(), earlier()], 1):
        outcome.result()
    assert events == ["assemble", "link"]


def test_fast_group_cannot_advance_while_other_groups_have_work_in_the_phase():
    events = []
    def group(names):
        yield Build.BuildStage(Build.Phase.ASSEMBLE, events.append, names)
        yield Build.BuildStage(Build.Phase.LINK, events.append, ["link"])
    for outcome in Build.runBuildStages([group(["a"]), group(["b0", "b1", "b2"])], 1):
        outcome.result()
    assert sorted(events[:4]) == ["a", "b0", "b1", "b2"]
    assert events[4:] == ["link", "link"]


def test_workflow_cannot_reopen_a_completed_phase():
    def invalid():
        yield Build.BuildStage(Build.Phase.LINK, int, [])
        yield Build.BuildStage(Build.Phase.GENERATE, int, [])
    with pytest.raises(ValueError, match="in order"):
        Build.runBuildStages([invalid()], 1)[0].result()


def test_singleton_can_expand_to_the_available_budget(monkeypatch):
    def expands():
        count, = yield Build.BuildStage(Build.Phase.DERIVE, int, [8])
        return (yield Build.BuildStage(Build.Phase.GENERATE, abs, list(range(-count, 0))))

    with ThreadPoolExecutor(4) as pool:
        getPool = MagicMock(return_value=pool)
        monkeypatch.setattr(Build, "get_memmapping_executor", getPool)
        assert Build.runBuildStages([expands()], 4)[0].result() == list(range(8, 0, -1))
    assert getPool.call_count == 1
    assert getPool.call_args.kwargs["n_jobs"] == 4


@pytest.mark.parametrize(
    "width, stageOptions, expectedBatchSize",
    [(2, {}, 4), (4, {}, 2), (2, {"batchLimit": 1}, 1)],
)
def test_derive_batches_automatically_unless_capped(monkeypatch, width, stageOptions, expectedBatchSize):
    items = list(range(32))

    def workflow():
        return (yield Build.BuildStage(Build.Phase.DERIVE, int, items, **stageOptions))

    with ThreadPoolExecutor(width) as pool:
        submit = MagicMock(wraps=pool.submit)
        monkeypatch.setattr(pool, "submit", submit)
        monkeypatch.setattr(Build, "get_memmapping_executor", lambda **_: pool)
        monkeypatch.setattr(Build, "_liveExecutorWidth", lambda: 0)
        assert Build.runBuildStages([workflow()], width)[0].result() == items

    assert [len(call.args[2]) for call in submit.call_args_list] == [expectedBatchSize] * (
        len(items) // expectedBatchSize
    )


def test_worker_failure_stops_only_its_own_step(monkeypatch):
    def valid():
        return (yield Build.BuildStage(Build.Phase.DERIVE, int, ["4"]))

    def broken():
        yield Build.BuildStage(Build.Phase.DERIVE, int, ["bad", "3"])
        pytest.fail("a failed stage advanced to publication")

    def afterBroken():
        yield Build.BuildStage(Build.Phase.DERIVE, int, ["5"])
        pytest.fail("a step after a failed step should not advance")

    with ThreadPoolExecutor(2) as pool:
        monkeypatch.setattr(Build, "get_memmapping_executor", lambda *a, **kw: pool)
        good, bad, later = Build.runBuildStages([valid(), broken(), afterBroken()], 2)
    assert good.result() == [4]
    with pytest.raises(ValueError, match="bad"):
        bad.result()
    assert later.cancelled()


def test_build_worker_returns_metadata_and_drops_assembly_text(tmp_path, monkeypatch):
    """Source workers keep the .s file on disk and pass compact metadata to assembly."""
    events = []
    liveRefs = []
    build = _kernelBuild("step", ["a", "b"])
    build.assemblyTmpPath = build.destRoot = tmp_path
    build.removeTemporaries = False
    build.asmToolchain = MagicMock()

    def generate(writer, data, options, splitGSU, kernel):
        events.append(f"generate {kernel}")
        src = _TrackedStr(kernel)
        liveRefs.append(weakref.ref(src))
        return Run.KernelCodeGenResult(0, src, "", kernel, None, IsaVersion(9, 4, 2),
                                       64, 1, 1, 1)

    def assemble(arch, wave, source, obj):
        events.append(f"assemble {Path(source).read_text()}")
        Path(obj).touch()

    def trim():
        # Removing `del result` in _writeBenchmarkSource would keep the source buffer alive here.
        assert all(ref() is None for ref in liveRefs)
        events.append("trim")

    build.asmToolchain.assembler.side_effect = assemble
    monkeypatch.setattr(Run, "processKernelSource", generate)
    monkeypatch.setattr(Run, "getKernelCompileKey", lambda kernel, splitGSU: kernel)
    monkeypatch.setattr(Run, "releaseFreedMemory", trim)

    stages = Run.benchmarkKernelStages(build)
    stage = next(stages)
    assert stage.phase == Build.Phase.GENERATE
    outputs = [stage.function(k) for k in stage.items]
    assert all(result.src is None and result.header is None for result in outputs)
    assert events == ["generate a", "trim", "generate b", "trim"]
    assembly = stages.send(outputs)
    assert assembly.phase == Build.Phase.ASSEMBLE
    assert [assembly.function(k) for k in assembly.items] == [True, True]
    assert events[4:] == ["assemble a", "trim", "assemble b", "trim"]
    # With no surviving asmGroups, benchmarkKernelStages returns [] without yielding Phase.LINK.
    with pytest.raises(StopIteration) as stop:
        stages.send([True, True])
    assert stop.value.value == []


def test_failed_object_and_its_aliases_are_local_to_their_step(tmp_path, monkeypatch):
    isa = IsaVersion(9, 4, 2)
    monkeypatch.setattr(Run, "getKernelCompileKey", lambda k, split: k["BaseName"])

    def generate(writer, data, options, split, kernel):
        name = kernel["BaseName"]
        error = int(writer == "writer-a" and name == "rejected")
        return Run.KernelCodeGenResult(error, f"{writer}/{name}", "", name, None, isa, 64, 1, 1, 1)

    def assemble(arch, wave, src, obj):
        assert all((tmp_path / group / f"{name}.s").is_file()
                   for group, names in (("a", ["ok", "failed"]), ("b", ["ok", "failed", "rejected"]))
                   for name in names)
        source = Path(src).read_text()
        if source == "writer-a/failed":
            raise RuntimeError("assembler rejected kernel")
        Path(obj).write_text(source)

    def link(inputs, output, threads):
        assert all((tmp_path / group / f"{name}.o").is_file()
                   for group, names in (("a", ["ok"]), ("b", ["ok", "failed", "rejected"]))
                   for name in names)
        Path(output).write_text("\n".join(Path(obj).read_text() for obj in inputs))

    monkeypatch.setattr(Run, "processKernelSource", generate)
    builds = []
    for name in ("a", "b"):
        kernels = [{"ISA": isa, "BaseName": base} for base in ("ok", "failed", "rejected")]
        build = _kernelBuild(name, kernels)
        build.removeTemporaries = False
        build.assemblyTmpPath = tmp_path / name
        build.assemblyTmpPath.mkdir()
        build.destRoot = build.assemblyTmpPath / "library"
        build.asmToolchain = MagicMock()
        build.asmToolchain.assembler.side_effect = assemble
        build.asmToolchain.linker.side_effect = link
        for kernel in kernels:
            alias = dict(kernel, codeObjectFile="alias")
            build.asmGroups.append(Run.KernelCompileGroup(
                kernel["BaseName"], kernel, (kernel, alias), kernel["BaseName"]))
            for placement in (kernel, alias):
                build.solutions.append(types.SimpleNamespace(
                    getKernels=lambda k=placement: [k], _state={}))
        builds.append(build)

    # A compiler error must not count a leftover object as this run's output.
    (builds[0].assemblyTmpPath / "failed.o").write_text("stale")
    with ThreadPoolExecutor(3) as pool:
        monkeypatch.setattr(Build, "get_memmapping_executor", lambda *a, **kw: pool)
        a, b = Build.runBuildStages([Run.benchmarkKernelStages(build) for build in builds], 3)

    for result, names in ((a, ["writer-a/ok"]), (b, ["writer-b/failed", "writer-b/ok", "writer-b/rejected"])):
        outputs = result.result()
        assert {path.name for path in outputs} == {"TensileLibrary_gfx942.co", "alias.co"}
        assert all(path.read_text().splitlines() == names for path in outputs)
    assert [len(build.solutions) for build in builds] == [2, 6]


def test_queued_helper_compiles_are_cancelled_on_error():
    running = threading.Event()
    release = threading.Event()
    ran = []

    def compileHelpers(name):
        running.set()
        release.wait(timeout=10)
        ran.append(name)

    with pytest.raises(RuntimeError, match="codegen failed"):
        with Run.helperCompileExecutor() as executor:
            futures = [executor.submit(compileHelpers, n) for n in ("step1", "step2", "step3")]
            assert running.wait(timeout=10)
            release.set()
            raise RuntimeError("codegen failed")
    # The running compile finished before the error left the block; the queued ones never ran.
    assert ran == ["step1"]
    assert futures[0].done() and futures[1].cancelled() and futures[2].cancelled()


# ---------------------------------------------------------------------------
# BenchmarkProblems.main with stubbed problem size groups
# ---------------------------------------------------------------------------
def _runMain(
    tmp_path,
    monkeypatch,
    config,
    backend=None,
    returncodes=None,
    exitOnFails=False,
    forceRedo=True,
    events=None,
    failPreparing=None,
    failWithPrintExit=False,
    failGenerating=False,
):
    """Run main with a stubbed _benchmarkProblemType. A group prepares one step into stepBatch
    (when main passes one) whose finish function records an event, writes the group's results
    and returns its client return code (returncodes, by group index); without stepBatch, the
    group runs at once. Preparing group failPreparing raises, so does generating the kernels
    with failGenerating. Returns the events in order (also recorded into events)."""
    events = [] if events is None else events
    returncodes = returncodes or {}
    groups = []

    def fakeBenchmarkProblemType(**kwargs):
        group = len(groups)
        groups.append(group)
        resultsFileBase = str(tmp_path / f"group{group}" / "benchmark")
        (tmp_path / f"group{group}").mkdir()

        def finish():
            events.append(f"finish {group}")
            for suffix in (".csv", ".yaml"):
                with open(resultsFileBase + suffix, "w") as f:
                    f.write(f"group {group}\n")
            return resultsFileBase + ".csv", returncodes.get(group, 0)

        events.append(f"prepare {group}")
        if group == failPreparing:
            if failWithPrintExit:
                BP.printExit("preparing failed")
            raise RuntimeError("preparing failed")
        stepBatch = kwargs["stepBatch"]
        if stepBatch is None:
            _, returncode = finish()
            return resultsFileBase, 1 if returncode else 0
        def workflow():
            events.append(f"generate {group}")
            if failGenerating:
                raise RuntimeError("codegen failed")
            return (yield from _ready(finish))

        stepBatch.addStep(str(tmp_path / f"group{group}" / "cache"), workflow())
        return resultsFileBase, 0

    realCopy = BP.shutil.copy

    def copy(src, dst):
        if dst.endswith(".yaml"):
            events.append(f"collect {open(src).read().split()[1]}")
        return realCopy(src, dst)

    monkeypatch.setattr(BP, "_benchmarkProblemType", fakeBenchmarkProblemType)
    monkeypatch.setattr(BP.shutil, "copy", copy)
    monkeypatch.setattr(
        BP, "ProblemType", lambda config, printInfo: config.get("Name", PROBLEM_TYPE_NAME)
    )
    monkeypatch.setitem(BP.globalParameters, "CSVExportWinner", False)
    monkeypatch.setitem(BP.globalParameters, "ForceRedoBenchmarkProblems", forceRedo)
    monkeypatch.setitem(BP.globalParameters, "ExitOnFails", exitOnFails)
    monkeypatch.setitem(BP.globalParameters, "ConfigPath", str(tmp_path / "config.yaml"))

    BP.main(
        backend=backend,
        config=config,
        useCache=False,
        asmToolchain=None,
        srcToolchain=None,
        cCompiler="",
        outputPath=tmp_path / "out",
        buildTmpPath=tmp_path / "build_tmp",
        debugConfig=DebugConfig(),
        deviceId=0,
        gfxName="gfx950",
        isaInfoMap={},
        probSolMap={},
    )
    return events


def test_main_generates_the_kernels_of_all_groups_in_one_pool(tmp_path, monkeypatch):
    events = _runMain(tmp_path, monkeypatch, [[{}, {}, {}], [{"Name": "Other"}, {}]])

    assert events == [
        "prepare 0",
        "prepare 1",
        "prepare 2",
        "generate 0", "generate 1", "generate 2",
        "finish 0",
        "collect 0",
        "finish 1",
        "collect 1",
        "finish 2",
        "collect 2",
    ]


def test_main_repeated_group_shares_the_pool(tmp_path, monkeypatch):
    # The third group has the problem type of the first one again (as another BenchmarkProblem):
    # its 2_BenchmarkData files are written after group 0's, as when the groups ran one after
    # the other.
    events = _runMain(tmp_path, monkeypatch, [[{}, {}, {}], [{}, {}]])

    assert events == [
        "prepare 0",
        "prepare 1",
        "prepare 2",
        "generate 0", "generate 1", "generate 2",
        "finish 0",
        "collect 0",
        "finish 1",
        "collect 1",
        "finish 2",
        "collect 2",
    ]


def test_main_repeated_problem_type_is_not_skipped_without_force_redo(tmp_path, monkeypatch):
    # The names of the 2_BenchmarkData files carry the BenchmarkProblem's index, so a repeated
    # problem type does not find the results of an earlier group and is not skipped: it joins
    # the pool like any other group.
    events = _runMain(tmp_path, monkeypatch, [[{}, {}, {}], [{}, {}]], forceRedo=False)

    assert events == [
        "prepare 0",
        "prepare 1",
        "prepare 2",
        "generate 0", "generate 1", "generate 2",
        "finish 0",
        "collect 0",
        "finish 1",
        "collect 1",
        "finish 2",
        "collect 2",
    ]


def test_main_counts_the_failures_of_deferred_steps(tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        _runMain(tmp_path, monkeypatch, [[{}, {}, {}]], returncodes={0: 3}, exitOnFails=True)

    out = capsys.readouterr().out
    assert out.count("clientExit=1 (ERROR)") == 2


def test_main_runs_ductile_groups_one_after_the_other(tmp_path, monkeypatch):
    events = _runMain(
        tmp_path, monkeypatch, [[{}, {}, {}]], backend={"Name": "Ductile", "Config": {}}
    )

    assert events == ["prepare 0", "finish 0", "collect 0", "prepare 1", "finish 1", "collect 1"]


def test_main_finishes_the_prepared_groups_when_preparing_fails(tmp_path, monkeypatch):
    """As when each group was built before the next was prepared: the groups before the
    failing one are built, run and collected, then the error goes on."""
    events = []
    with pytest.raises(RuntimeError, match="preparing failed"):
        _runMain(tmp_path, monkeypatch, [[{}, {}, {}, {}]], events=events, failPreparing=2)

    assert events == [
        "prepare 0", "prepare 1", "prepare 2",
        "generate 0", "generate 1",
        "finish 0", "collect 0", "finish 1", "collect 1",
    ]  # fmt: skip


def test_main_stops_when_generating_the_kernels_fails(tmp_path, monkeypatch):
    """When step 0 fails while generating kernels, later steps are not primed and none finish."""
    events = []
    with pytest.raises(RuntimeError, match="codegen failed"):
        _runMain(tmp_path, monkeypatch, [[{}, {}, {}]], events=events, failGenerating=True)

    assert events == ["prepare 0", "prepare 1", "generate 0"]


def test_batch_finished_within_a_group_carries_its_failures():
    """A step that has to wait for the earlier steps finishes them, also those of its own
    group: their failures are reported with the group."""
    collected = []
    stepBatch = BP._StepBatch("executor")
    stepBatch.addStep("dir0", _ready(lambda: ("results0", 0)))
    stepBatch.endGroup("group0.csv", 0, collected.append)
    stepBatch.addStep("dir1", _ready(lambda: ("results1", 5)))
    assert stepBatch.buildsInto("dir1") and stepBatch.collectsInto("group0.csv")
    stepBatch.finish()
    assert collected == [0]
    assert not stepBatch.buildsInto("dir1") and not stepBatch.collectsInto("group0.csv")
    stepBatch.addStep("dir1", _ready(lambda: ("results1", 0)))
    stepBatch.endGroup("group1.csv", 1, collected.append)
    stepBatch.finish()
    assert collected == [0, 2]


# ---------------------------------------------------------------------------
# _benchmarkProblemType with a stepBatch
# ---------------------------------------------------------------------------
class _Step:
    problemSizes = types.SimpleNamespace(totalProblemSizes=1)
    factorDimArgs = types.SimpleNamespace(totalProblemSizes=1)
    biasTypeArgs = types.SimpleNamespace(totalProblemSizes=1)
    activationArgs = types.SimpleNamespace(totalProblemSizes=1)
    icacheFlushArgs = []
    forkParams = {}
    paramGroups = []
    constantParams = {}
    customKernels = []
    internalSupportParams = {}
    customKernelWildcard = False

    def isFinal(self):
        return True

    def __str__(self):
        return "00_Final"


class _FakeBenchmarkProcess:
    def __init__(self, *_args, **_kwargs):
        self.problemType = {"TileAwareSelection": False}

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return _Step()


@pytest.fixture
def stubbedStep(monkeypatch, tmp_path):
    """_benchmarkProblemType with TensileBackend's solution generation and the file writers
    stubbed; records the calls."""
    calls = []
    monkeypatch.setattr(BP, "BenchmarkProcess", _FakeBenchmarkProcess)
    monkeypatch.setattr(BP, "_computeCacheKey", lambda *_a: "abc123")
    monkeypatch.setattr(BP, "_poolSize", lambda: 1)
    monkeypatch.setattr(BP, "_candidateSolutionStages", lambda *_a: _ready([{}]))
    monkeypatch.setattr(BP, "benchmarkKernelStages", lambda *_a: _ready(["k.co"]))
    monkeypatch.setattr(BP, "_generateCustomKernelSolutions", lambda *_a: [])
    monkeypatch.setattr(BP, "getSolutionNameMin", lambda *_a: "s")
    monkeypatch.setattr(BP, "getKernelNameMin", lambda *_a: "k")
    monkeypatch.setattr(BP, "startTime", 0.0)

    def prepareBenchmarkFiles(*args, helperExecutor, **kwargs):
        calls.append(("prepareBenchmarkFiles", helperExecutor))
        return BP.BenchmarkFilesBuild(
            types.SimpleNamespace(finish=lambda: None, rocisaData=None), lambda objects: calls.append("finish files") or (["k.co"], "lib.dat")
        )

    monkeypatch.setattr(BP, "prepareBenchmarkFiles", prepareBenchmarkFiles)
    monkeypatch.setattr(
        BP, "writeBenchmarkFiles", MagicMock(side_effect=AssertionError("deferred"))
    )
    monkeypatch.setattr(BP, "writeClientConfigIni", lambda *_a, **_kw: calls.append("client ini"))
    monkeypatch.setattr(BP, "tensileLibraryFile", lambda *_a: str(tmp_path / "lib.dat"))
    monkeypatch.setattr(BP.LibraryIO, "writeYAML", lambda *_a: calls.append("cache.yaml"))
    def writeSolutions(filename, *args, cache=False, **kwargs):
        calls.append("solutions")
        if not cache:
            Path(filename).touch()
    monkeypatch.setattr(BP.LibraryIO, "writeSolutions", writeSolutions)
    monkeypatch.setitem(BP.globalParameters, "ConfigPath", ["/tmp/cfg.yaml"])
    monkeypatch.setitem(BP.globalParameters, "LibraryFormat", "msgpack")
    monkeypatch.calls = calls
    return monkeypatch


def _benchmarkProblemType(tmp_path, stepBatch, useCache=False, problemSizeGroupIdx=0):
    return BP._benchmarkProblemType(
        backendConfig={"Name": "tensile"},
        problemTypeConfig={"OperationType": "GEMM", "DataType": "s"},
        problemSizeGroupConfig={"ForkParameters": True},
        problemSizeGroupIdx=problemSizeGroupIdx,
        outerBenchmarkIdx=0,
        configPath="/tmp/cfg.yaml",
        useCache=useCache,
        asmToolchain=types.SimpleNamespace(assembler=object()),
        srcToolchain=types.SimpleNamespace(compiler=types.SimpleNamespace(default_args=[])),
        cCompiler="cc",
        buildTmpPath=tmp_path / "build_tmp",
        benchmarkProblemsPath=tmp_path / "bench",
        debugConfig=DebugConfig(),
        deviceId=0,
        gfxName="gfx950",
        isaInfoMap={IsaVersion(9, 5, 0): {}},
        probSolMap={},
        buildOnly=True,
        stepBatch=stepBatch,
    )


def test_step_is_only_prepared_into_the_batch(tmp_path, stubbedStep):
    stepBatch = BP._StepBatch("executor")

    resultsFileBase, fails = _benchmarkProblemType(tmp_path, stepBatch)

    assert resultsFileBase.endswith("00_Final") and fails == 0
    assert stubbedStep.calls == []
    stepBatch.finish()
    assert stubbedStep.calls == [("prepareBenchmarkFiles", "executor"), "finish files", "solutions", "cache.yaml"]


def test_step_without_solutions_exits_after_the_earlier_steps(tmp_path, stubbedStep, capsys):
    """Without a batch, the steps before one with 0 valid solutions were built, run and
    collected before the exit; with a batch they are finished before it too, and the FATAL
    line is still the last output."""
    collected = []
    results = iter(([{}], []))
    stubbedStep.setattr(BP, "_candidateSolutionStages", lambda *_a: _ready(next(results)))

    def collect(errors):
        print("collected group 0")
        collected.append(errors)

    with pytest.raises(SystemExit):
        with BP._stepBatchFor(True) as stepBatch:
            _benchmarkProblemType(tmp_path, stepBatch, problemSizeGroupIdx=0)
            stepBatch.endGroup("group0.csv", 0, collect)
            _benchmarkProblemType(tmp_path, stepBatch, problemSizeGroupIdx=1)

    assert stubbedStep.calls[0] == ("prepareBenchmarkFiles", stepBatch.helperExecutor)
    assert stubbedStep.calls[1:] == ["finish files", "solutions", "cache.yaml"]
    assert collected == [0]
    lines = capsys.readouterr().out.splitlines()
    fatal = [i for i, line in enumerate(lines) if line.startswith("Tensile::FATAL:")]
    # The reason, after the earlier step's output; nothing to finish once it is printed.
    assert fatal and lines.index("collected group 0") < fatal[0]
    assert lines[fatal[0]].startswith("Tensile::FATAL: Your parameters resulted in 0 valid")
    assert "stopped by the error above" not in "\n".join(lines)


def test_main_ends_with_a_fatal_line_when_preparing_exits(tmp_path, monkeypatch, capsys):
    """A printExit while preparing a step prints its reason before the earlier steps are
    finished: a closing FATAL line after them points back to it."""
    events = []
    with pytest.raises(SystemExit):
        _runMain(
            tmp_path,
            monkeypatch,
            [[{}, {}, {}]],
            events=events,
            failPreparing=1,
            failWithPrintExit=True,
        )

    assert events == ["prepare 0", "prepare 1", "generate 0", "finish 0", "collect 0"]
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert "Tensile::FATAL: preparing failed" in lines
    assert lines[-1].startswith("Tensile::FATAL: stopped by the error above")


def test_step_building_into_a_pending_directory_waits(tmp_path, stubbedStep):
    """The cache key leaves out the problem sizes: two groups of the same name that differ only
    in them build into the same directory, which the second one resets."""
    stepBatch = BP._StepBatch("executor")

    _benchmarkProblemType(tmp_path, stepBatch)
    _benchmarkProblemType(tmp_path, stepBatch)

    # The first step was generated and finished before the second one was prepared.
    assert stubbedStep.calls == [
        ("prepareBenchmarkFiles", "executor"),
        "finish files",
        "solutions",
        "cache.yaml",
    ]
    stepBatch.finish()
    assert stubbedStep.calls.count("cache.yaml") == 2


def test_cache_hit_has_no_kernels_to_generate(tmp_path, stubbedStep):
    stubbedStep.setattr(
        BP,
        "_loadCacheIfMatches",
        lambda *_a: {"CodeObjectFiles": ["k.co"], "LibraryFile": "lib.dat"},
    )
    stubbedStep.setattr(BP.os.path, "isfile", lambda _p: True)
    stubbedStep.setattr(BP, "ProblemType", lambda *_a: None)
    stubbedStep.setattr(
        BP, "ContractionsProblemType", types.SimpleNamespace(FromOriginalState=lambda *_a: None)
    )
    stubbedStep.setattr(
        BP,
        "benchmarkKernelStages",
        MagicMock(side_effect=AssertionError("no codegen for a cache hit")),
    )
    stepBatch = BP._StepBatch("executor")

    _benchmarkProblemType(tmp_path, stepBatch, useCache=True)
    stepBatch.finish()

    assert stubbedStep.calls == ["client ini", "solutions"]


# ---------------------------------------------------------------------------
# Live loky pool compatibility, width preservation, link threads, failure
# handling, PythonProfile re-entrancy, and timing hierarchy tests
# ---------------------------------------------------------------------------
def test_run_build_stages_and_parallel_map2_share_loky_cleanly(monkeypatch):
    """runBuildStages uses MemmappingExecutor so handing off to/from ParallelMap2 never hits
    a missing _temp_folder_manager (worker env differs so loky recycles on handoff, while
    consecutive runBuildStages calls reuse warm workers)."""
    monkeypatch.setitem(BP.globalParameters, "CpuThreads", 2)
    monkeypatch.setitem(BP.globalParameters, "ShowProgressBar", False)

    def stageWorkflow(items):
        return (yield Build.BuildStage(Build.Phase.GENERATE, _workerPid, items))

    Parallel.shutdownWorkerPool()
    try:
        # 1) runBuildStages -> ParallelMap2
        pids1 = set(Build.runBuildStages([stageWorkflow([0, 1, 2, 3])], 2)[0].result())
        assert pids1 and os.getpid() not in pids1
        pm1 = set(Parallel.ParallelMap2(_workerPid, [0, 1, 2, 3], multiArg=False, procs=2))
        assert pm1 and os.getpid() not in pm1

        # 2) ParallelMap2 -> runBuildStages -> ParallelMap2
        pids2 = set(Build.runBuildStages([stageWorkflow([0, 1, 2, 3])], 2)[0].result())
        assert pids2 and os.getpid() not in pids2
        pm2 = set(Parallel.ParallelMap2(_workerPid, [0, 1, 2, 3], multiArg=False, procs=2))
        assert pm2 and os.getpid() not in pm2

        # 3) runBuildStages -> shutdownWorkerPool() -> runBuildStages
        Parallel.shutdownWorkerPool()
        pids3 = set(Build.runBuildStages([stageWorkflow([0, 1, 2, 3])], 2)[0].result())
        assert pids3 and os.getpid() not in pids3
        assert not (pids3 & pids2)
    finally:
        Parallel.shutdownWorkerPool()


def test_warm_loky_workers_survive_narrow_phase_in_next_run_build_stages(tmp_path):
    """A second runBuildStages call starting with a narrower DERIVE phase must not
    shrink a warm 4-worker pool before a wide GENERATE phase runs."""
    b1 = tmp_path / "b1"
    b2 = tmp_path / "b2"
    b1.mkdir()
    b2.mkdir()

    def wideFirst():
        return (yield Build.BuildStage(Build.Phase.GENERATE, _barrierPid, [(str(b1), 4)] * 4))

    def narrowThenWide():
        derivePids = yield Build.BuildStage(Build.Phase.DERIVE, _workerPid, [0, 1])
        assert Build._liveExecutorWidth() == 4
        genPids = yield Build.BuildStage(Build.Phase.GENERATE, _barrierPid, [(str(b2), 4)] * 4)
        return derivePids, genPids

    def singletonOnly():
        return (yield Build.BuildStage(Build.Phase.DERIVE, _workerPid, [0]))

    Parallel.shutdownWorkerPool()
    try:
        firstPids = set(Build.runBuildStages([wideFirst()], 4)[0].result())
        assert len(firstPids) == 4 and os.getpid() not in firstPids

        # Singletons still run inline and do not touch the pool.
        assert Build.runBuildStages([singletonOnly()], 4)[0].result() == [os.getpid()]

        derivePids, genPids = Build.runBuildStages([narrowThenWide()], 4)[0].result()
        assert set(derivePids) <= firstPids
        assert set(genPids) == firstPids
    finally:
        Parallel.shutdownWorkerPool()


@pytest.mark.parametrize(
    "jobCount, budget, expectedThreads, expectPool",
    [
        (1, 12, 12, False),
        (2, 12, 6, True),
        (9, 12, 1, True),
        (20, 12, 1, True),
    ],
)
def test_link_phase_scales_threads_by_batch_job_count(
    monkeypatch, jobCount, budget, expectedThreads, expectPool
):
    def workflow(jobs):
        return (yield Build.BuildStage(Build.Phase.LINK, _recordLinkThreads, jobs, passThreads=True))

    # Split jobs across two groups when possible so batching across groups is exercised.
    if jobCount == 1:
        workflows = [workflow(["j0"])]
    else:
        half = jobCount // 2
        workflows = [
            workflow([f"j{i}" for i in range(half)]),
            workflow([f"j{i}" for i in range(half, jobCount)]),
        ]

    with ThreadPoolExecutor(min(budget, max(1, jobCount))) as pool:
        getPool = MagicMock(return_value=pool)
        monkeypatch.setattr(Build, "get_memmapping_executor", getPool)
        monkeypatch.setattr(Build, "_liveExecutorWidth", lambda: 0)
        outcomes = Build.runBuildStages(workflows, budget)

    assert (getPool.call_count > 0) is expectPool
    recorded = [entry for outcome in outcomes for entry in outcome.result()]
    assert len(recorded) == jobCount
    assert all(threads == expectedThreads for _, threads in recorded)


def test_zero_surviving_solutions_after_kernel_stages_exits_after_earlier_groups(
    tmp_path, stubbedStep, capsys
):
    """Group 0 succeeds; Group 1 loses all solutions during kernel stages. Group 0 must
    publish and collect, Group 1 skips Phase.WRITE and joins its helper, and Tensile::FATAL
    appears after Group 0's output."""
    collected = []
    helperFinished = []
    wroteGroups = []
    groupIndex = iter([0, 1])

    def prepareBenchmarkFiles(*args, helperExecutor, **kwargs):
        idx = next(groupIndex)
        solutions = args[1]
        return BP.BenchmarkFilesBuild(
            types.SimpleNamespace(
                idx=idx,
                solutions=solutions,
                finish=lambda idx=idx: helperFinished.append(idx),
                rocisaData=None,
            ),
            lambda objects, idx=idx: wroteGroups.append(idx) or (["k.co"], "lib.dat"),
        )

    def kernelStages(kernels):
        if kernels.idx == 1:
            kernels.solutions.clear()
        return (yield from _ready(["k.co"]))

    stubbedStep.setattr(BP, "prepareBenchmarkFiles", prepareBenchmarkFiles)
    stubbedStep.setattr(BP, "benchmarkKernelStages", kernelStages)

    def collect(errors):
        print("collected group 0")
        collected.append(errors)

    with pytest.raises(SystemExit):
        with BP._stepBatchFor(True) as stepBatch:
            _benchmarkProblemType(tmp_path, stepBatch, problemSizeGroupIdx=0)
            stepBatch.endGroup("group0.csv", 0, collect)
            _benchmarkProblemType(tmp_path, stepBatch, problemSizeGroupIdx=1)

    assert collected == [0]
    assert wroteGroups == [0]
    assert helperFinished == [0, 1]
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert lines.index("collected group 0") < len(lines) - 1
    assert lines[-1].startswith("Tensile::FATAL: write solutions and kernels results 0 valid")
    assert "stopped by the error above" not in "\n".join(lines)


@pytest.mark.parametrize("failPhase", [Build.Phase.DERIVE, Build.Phase.GENERATE])
def test_earlier_step_failure_skips_later_phases_for_subsequent_steps(failPhase):
    """If Group 0 fails in DERIVE or GENERATE, Group 1 must not execute later phases."""
    ranGroup1Phases = []

    def failingGroup0():
        def fail(_item):
            raise RuntimeError("group 0 failed")

        if failPhase == Build.Phase.DERIVE:
            yield Build.BuildStage(Build.Phase.DERIVE, fail, [0])
        else:
            yield Build.BuildStage(Build.Phase.DERIVE, lambda x: x, [0])
            yield Build.BuildStage(Build.Phase.GENERATE, fail, [0])

    def group1():
        for phase in (Build.Phase.DERIVE, Build.Phase.GENERATE, Build.Phase.ASSEMBLE,
                      Build.Phase.LINK, Build.Phase.WRITE):
            yield Build.BuildStage(phase, lambda x, p=phase: ranGroup1Phases.append(p) or x, [1])
        return "done"

    out0, out1 = Build.runBuildStages([failingGroup0(), group1()], 1)
    with pytest.raises(RuntimeError, match="group 0 failed"):
        out0.result()
    assert out1.cancelled()
    for skipped in (Build.Phase.ASSEMBLE, Build.Phase.LINK, Build.Phase.WRITE):
        assert skipped not in ranGroup1Phases
    if failPhase == Build.Phase.DERIVE:
        assert Build.Phase.GENERATE not in ranGroup1Phases


def test_later_group_exit_during_generate_still_ends_with_fatal_line(
    tmp_path, stubbedStep, capsys
):
    """Group 0 succeeds; Group 1 calls printExit during Phase.GENERATE. Group 0 publishes
    and collects, and the final output line still starts with Tensile::FATAL:."""
    collected = []
    groupIndex = iter([0, 1])

    def prepareBenchmarkFiles(*args, helperExecutor, **kwargs):
        idx = next(groupIndex)
        return BP.BenchmarkFilesBuild(
            types.SimpleNamespace(idx=idx, finish=lambda: None, rocisaData=None),
            lambda objects: (["k.co"], "lib.dat"),
        )

    def kernelStages(kernels):
        yield Build.BuildStage(Build.Phase.GENERATE, lambda x: x, [kernels.idx])
        if kernels.idx == 1:
            BP.printExit("codegen error in group 1")
        return ["k.co"]

    stubbedStep.setattr(BP, "prepareBenchmarkFiles", prepareBenchmarkFiles)
    stubbedStep.setattr(BP, "benchmarkKernelStages", kernelStages)

    def collect(errors):
        print("collected group 0")
        collected.append(errors)

    with pytest.raises(SystemExit):
        with BP._stepBatchFor(True) as stepBatch:
            _benchmarkProblemType(tmp_path, stepBatch, problemSizeGroupIdx=0)
            stepBatch.endGroup("group0.csv", 0, collect)
            _benchmarkProblemType(tmp_path, stepBatch, problemSizeGroupIdx=1)

    assert collected == [0]
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert any("Tensile::FATAL: codegen error in group 1" in line for line in lines)
    assert lines[-1].startswith("Tensile::FATAL: stopped by the error above")


def test_python_profile_nested_run_build_stages_starts_and_stops_yappi_once(tmp_path, monkeypatch):
    """Nested runBuildStages calls under PythonProfile=True must not prematurely stop yappi."""
    events = []
    running = [False]

    class FakeStats:
        def save(self, path, type="callgrind"):
            events.append(("save", path, type))

        def print_all(self, out=None):
            events.append("print_all")

    fakeYappi = types.SimpleNamespace(
        is_running=lambda: running[0],
        start=lambda: (events.append("start"), running.__setitem__(0, True)),
        stop=lambda: (events.append("stop"), running.__setitem__(0, False)),
        get_func_stats=lambda: FakeStats(),
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "yappi", fakeYappi)
    monkeypatch.setitem(BP.globalParameters, "PythonProfile", True)

    def inner():
        return (yield Build.BuildStage(Build.Phase.GENERATE, lambda x: x + 1, [10]))

    def outer():
        res = yield Build.BuildStage(
            Build.Phase.DERIVE,
            lambda _: Build.runBuildStages([inner()], 2)[0].result(),
            [0],
        )
        assert running[0] is True
        return res

    assert Build.runBuildStages([outer()], 2)[0].result() == [[11]]
    assert events == ["start", "stop", ("save", "yappi_results.profile", "callgrind"), "print_all"]


def test_synchronous_step_batch_none_does_not_nest_run_build_stages_or_tag_timings(
    tmp_path, stubbedStep
):
    """Feedback backends (stepBatch=None) build synchronously via writeBenchmarkFiles without
    nesting runBuildStages or tagging timers as benchmark_step.*."""
    depth = 0
    maxDepth = 0
    calls = []
    realRunBuildStages = Build.runBuildStages

    def trackedRunBuildStages(*args, **kwargs):
        nonlocal depth, maxDepth
        depth += 1
        maxDepth = max(maxDepth, depth)
        calls.append(len(args[0]))
        try:
            return realRunBuildStages(*args, **kwargs)
        finally:
            depth -= 1

    def fakeWriteBenchmarkFiles(*args, **kwargs):
        # Real writeBenchmarkFiles invokes runBuildStages once for kernel stages.
        Build.runBuildStages([_ready(["k.co"])], 1)[0].result()
        with Timing.timing_context("python_kernel_codegen"):
            pass
        return ["k.co"], "lib.dat"

    stubbedStep.setattr(Build, "runBuildStages", trackedRunBuildStages)
    stubbedStep.setattr(BP, "runBuildStages", trackedRunBuildStages)
    stubbedStep.setattr(BP, "writeBenchmarkFiles", fakeWriteBenchmarkFiles)
    stubbedStep.setitem(BP.globalParameters, "TimingInstrumentation", True)
    Timing._timing_buffer.clear()

    try:
        _benchmarkProblemType(tmp_path, stepBatch=None)
        recorded = [name for name, _ in Timing._timing_buffer]
    finally:
        Timing._timing_buffer.clear()

    # One call from TensileBackend.run() and one from writeBenchmarkFiles(); never nested.
    assert calls == [1, 1]
    assert maxDepth == 1
    assert all(not name.startswith("benchmark_step.") for name in recorded)
    assert "python_kernel_compilation" in recorded
    assert "python_solution_indexing" in recorded
    assert "python_write_solutions" in recorded
    # Indexing and writing solutions happen after python_kernel_compilation closes (as siblings).
    assert recorded.index("python_kernel_compilation") < recorded.index("python_solution_indexing")
    assert recorded.index("python_solution_indexing") < recorded.index("python_write_solutions")


def test_batched_phase_timings_record_once_per_phase_without_inflation(tmp_path, stubbedStep):
    """Multi-group batched builds record one wall-clock timer per phase (not N-times) and
    tag worker-side Phase.WRITE timers as benchmark_step.*."""
    stubbedStep.setattr(BP, "_poolSize", lambda: 2)
    stubbedStep.setitem(BP.globalParameters, "TimingInstrumentation", True)

    def fakePrepare(*args, helperExecutor, **kwargs):
        def finishFiles(_objects):
            with Timing.timing_context("python_kernel_bench_postprocess"):
                with Timing.timing_context("python_benchpost_naming"):
                    pass
            return ["k.co"], "lib.dat"

        return BP.BenchmarkFilesBuild(
            types.SimpleNamespace(finish=lambda: None, rocisaData=None),
            finishFiles,
        )

    def fakeKernelStages(_kernels):
        yield Build.BuildStage(Build.Phase.GENERATE, lambda x: x, [0])
        yield Build.BuildStage(Build.Phase.ASSEMBLE, lambda x: x, [0])
        yield Build.BuildStage(Build.Phase.LINK, lambda x, t: x, [0], passThreads=True)
        return ["k.co"]

    stubbedStep.setattr(BP, "prepareBenchmarkFiles", fakePrepare)
    stubbedStep.setattr(BP, "benchmarkKernelStages", fakeKernelStages)

    Timing._timing_buffer.clear()
    try:
        with ThreadPoolExecutor(2) as pool:
            stubbedStep.setattr(Build, "get_memmapping_executor", lambda *a, **kw: pool)
            stubbedStep.setattr(Build, "_liveExecutorWidth", lambda: 0)
            with BP._stepBatchFor(True) as stepBatch:
                _benchmarkProblemType(tmp_path, stepBatch, problemSizeGroupIdx=0)
                _benchmarkProblemType(tmp_path, stepBatch, problemSizeGroupIdx=1)
        recorded = [name for name, _ in Timing._timing_buffer]
    finally:
        Timing._timing_buffer.clear()

    # One non-overlapping timer per phase across the 2 groups, not 2x.
    assert recorded.count("python_kernel_codegen") == 1
    assert recorded.count("python_kernel_write_assemble") == 1
    assert recorded.count("python_kernel_build_co") == 1
    assert recorded.count("python_kernel_bench_postprocess") == 1
    assert recorded.count("python_solgen_fork_permutations") == 2
    # Worker-side Phase.WRITE timers are tagged as benchmark_step.* overlapping totals.
    assert recorded.count("benchmark_step.python_kernel_bench_postprocess") == 2
    assert recorded.count("benchmark_step.python_benchpost_naming") == 2
    assert recorded.count("benchmark_step.python_solution_indexing") == 2
    assert recorded.count("benchmark_step.python_write_solutions") == 2
    assert "python_solution_indexing" not in recorded
    assert "python_write_solutions" not in recorded


def test_single_group_inline_write_keeps_unprefixed_main_tree_timings(tmp_path, stubbedStep):
    """Single-group batched build runs Phase.WRITE inline without benchmark_step.* prefix."""
    stubbedStep.setitem(BP.globalParameters, "TimingInstrumentation", True)

    def fakePrepare(*args, helperExecutor, **kwargs):
        def finishFiles(_objects):
            with Timing.timing_context("python_kernel_bench_postprocess"):
                with Timing.timing_context("python_benchpost_naming"):
                    pass
            return ["k.co"], "lib.dat"

        return BP.BenchmarkFilesBuild(
            types.SimpleNamespace(finish=lambda: None, rocisaData=None),
            finishFiles,
        )

    stubbedStep.setattr(BP, "prepareBenchmarkFiles", fakePrepare)
    Timing._timing_buffer.clear()
    try:
        with BP._stepBatchFor(True) as stepBatch:
            _benchmarkProblemType(tmp_path, stepBatch, problemSizeGroupIdx=0)
        recorded = [name for name, _ in Timing._timing_buffer]
    finally:
        Timing._timing_buffer.clear()

    assert all(not name.startswith("benchmark_step.") for name in recorded)
    assert recorded.count("python_kernel_bench_postprocess") == 1
    assert recorded.count("python_benchpost_naming") == 1
    assert recorded.count("python_solution_indexing") == 1
    assert recorded.count("python_write_solutions") == 1


def test_tensile_backend_console_output_parity(monkeypatch, capsys):
    """TensileBackend prints pool counts and Actual Solutions: N / M denominator."""
    from tensilelite.backends.tensile_backend import TensileBackend

    backend = TensileBackend()
    step = _Step()
    step.forkParams = {"a": [1, 2, 3]}
    step.customKernels = ["ck1"]
    config = {
        "forkParametersEnabled": True,
        "problemType": "PT",
        "assembler": None,
        "debugConfig": DebugConfig(),
        "isaInfoMap": {},
        "benchmarkStep": step,
        "solutionPoolIndex": {},
    }

    monkeypatch.setattr(
        "tensilelite.backends.tensile_backend.constructForkPermutations",
        lambda *_a: [{}, {}, {}],
    )
    monkeypatch.setattr(
        BP,
        "_candidateSolutionStages",
        lambda *_a: _ready([{"CustomKernelName": ""}, {"CustomKernelName": "ck1"}]),
    )
    stages, isCached = backend.planSolutions(config, cacheValid=False)
    assert not isCached
    Build.runBuildStages([stages], 1)[0].result()
    out = capsys.readouterr().out
    assert "# Actual Solutions: 2 / 4 after SolutionStructs" in out

    # Solution pool path prints both the pool summary and N / N denominator.
    config["solutionPoolIndex"] = {"PT": [("p1.yaml", {}), ("p2.yaml", {})]}
    monkeypatch.setattr(BP, "_poolSolutionStages", lambda *_a: _ready([{}, {}, {}]))
    stages, isCached = backend.planSolutions(config, cacheValid=False)
    assert not isCached
    Build.runBuildStages([stages], 1)[0].result()
    out = capsys.readouterr().out
    assert "# Total 3 solutions from 2 pool file(s)" in out
    assert "# Actual Solutions: 3 / 3 after SolutionStructs" in out


def test_broken_loky_executor_is_replaced_across_phases():
    """A worker crash in a later group breaks the loky pool; the next phase replaces it so
    earlier healthy groups still finish cleanly."""
    from joblib.externals.loky.process_executor import TerminatedWorkerError

    def healthyGroup():
        # Enters at GENERATE so crashingGroup deterministically breaks the 2-worker pool in DERIVE.
        return (yield Build.BuildStage(Build.Phase.GENERATE, _exitIfNegative, [3, 4]))

    def crashingGroup():
        yield Build.BuildStage(Build.Phase.DERIVE, _exitIfNegative, [1, -1])
        return "unreachable"

    Parallel.shutdownWorkerPool()
    try:
        out0, out1 = Build.runBuildStages([healthyGroup(), crashingGroup()], 2)
        assert out0.result() == [30, 40]
        with pytest.raises(TerminatedWorkerError):
            out1.result()
    finally:
        Parallel.shutdownWorkerPool()


def test_mid_phase_submit_failure_records_group_error_and_preserves_earlier_group(monkeypatch):
    """Deterministically exercise BenchmarkBuild._runPhase's try/except around executor.submit:
    a submit() failure records the error on that group, preserves earlier groups, and cuts off
    later groups without escaping runBuildStages."""
    from concurrent.futures import Future

    submitted = []

    class _FailingSubmitExecutor:
        def submit(self, fn, *args):
            submitted.append(args[1])
            if len(submitted) == 1:
                fut = Future()
                fut.set_result(fn(*args))
                return fut
            raise RuntimeError("executor broken on submit")

    def g0():
        return (yield Build.BuildStage(Build.Phase.GENERATE, lambda x: x * 10, [1]))

    def g1():
        return (yield Build.BuildStage(Build.Phase.GENERATE, lambda x: x * 10, [2]))

    def g2():
        return (yield Build.BuildStage(Build.Phase.GENERATE, lambda x: x * 10, [3]))

    monkeypatch.setattr(Build, "get_memmapping_executor", lambda *a, **kw: _FailingSubmitExecutor())
    monkeypatch.setattr(Build, "_liveExecutorWidth", lambda: 0)

    out0, out1, out2 = Build.runBuildStages([g0(), g1(), g2()], 2)
    assert out0.result() == [10]
    with pytest.raises(RuntimeError, match="executor broken on submit"):
        out1.result()
    assert out2.cancelled()
    assert submitted == [[1], [2]]


def test_broken_loky_executor_mid_phase_preserves_earlier_group(tmp_path, monkeypatch):
    """Race-free real-loky mid-phase crash: g0's Future completes in the parent before g1
    terminates its worker, and later groups are cleanly cut off or fail without escaping."""
    from joblib.externals.loky.process_executor import TerminatedWorkerError

    g0Received = tmp_path / "g0.received"
    realGetExecutor = Build.get_memmapping_executor

    class _NotifyingExecutorProxy:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def submit(self, fn, *args, **kwargs):
            fut = self._inner.submit(fn, *args, **kwargs)
            if args and args[0] is _workerPid:
                fut.add_done_callback(lambda _f: g0Received.write_text("received"))
            return fut

    monkeypatch.setattr(
        Build, "get_memmapping_executor", lambda *a, **kw: _NotifyingExecutorProxy(realGetExecutor(*a, **kw))
    )

    def g0():
        return (yield Build.BuildStage(Build.Phase.GENERATE, _workerPid, [0]))

    def g1():
        return (yield Build.BuildStage(Build.Phase.GENERATE, _waitFileThenExit, [str(g0Received)]))

    def g2():
        return (yield Build.BuildStage(Build.Phase.GENERATE, _exitIfNegative, list(range(1, 15))))

    Parallel.shutdownWorkerPool()
    try:
        out0, out1, out2 = Build.runBuildStages([g0(), g1(), g2()], 2)
        assert len(out0.result()) == 1 and out0.result()[0] != os.getpid()
        with pytest.raises(TerminatedWorkerError):
            out1.result()
        assert out2.cancelled() or isinstance(out2.exception(), TerminatedWorkerError)
    finally:
        Parallel.shutdownWorkerPool()


def test_in_place_executor_shrink_between_phases_rewidens_for_outer_budget(tmp_path):
    """If the global MemmappingExecutor is shrunk in place between phases (e.g. a narrower
    nested runBuildStages), the outer call must re-widen back to its budget on the next phase."""
    b1 = tmp_path / "b1"
    bInner = tmp_path / "bInner"
    b2 = tmp_path / "b2"
    for directory in (b1, bInner, b2):
        directory.mkdir()

    def innerNarrow():
        return (yield Build.BuildStage(Build.Phase.DERIVE, _barrierPid, [(str(bInner), 2)] * 2))

    def outerWide():
        first = yield Build.BuildStage(Build.Phase.DERIVE, _barrierPid, [(str(b1), 4)] * 4)
        assert Build._liveExecutorWidth() == 4
        inner = Build.runBuildStages([innerNarrow()], 2)[0].result()
        assert Build._liveExecutorWidth() == 2
        second = yield Build.BuildStage(Build.Phase.GENERATE, _barrierPid, [(str(b2), 4)] * 4)
        assert Build._liveExecutorWidth() == 4
        return first, inner, second

    Parallel.shutdownWorkerPool()
    try:
        first, inner, second = Build.runBuildStages([outerWide()], 4)[0].result()
        assert len(set(first)) == 4
        assert len(set(inner)) == 2
        assert len(set(second)) == 4
    finally:
        Parallel.shutdownWorkerPool()


@pytest.mark.parametrize("failStage", ["generate", "assemble"])
def test_real_benchmark_kernel_stages_short_circuits_after_zero_survivors(
    tmp_path, monkeypatch, failStage
):
    """When Group 0 loses all solutions in GENERATE or ASSEMBLE via real benchmarkKernelStages,
    it returns [] immediately so Group 1 does not run unnecessary ASSEMBLE or LINK phases."""
    isa = IsaVersion(9, 4, 2)
    events = []
    monkeypatch.setattr(Run, "getKernelCompileKey", lambda k, split: k["BaseName"])

    def generate(writer, data, options, split, kernel):
        events.append(f"generate {writer}")
        err = 1 if (failStage == "generate" and writer == "writer-g0") else 0
        return Run.KernelCodeGenResult(err, f"{writer}", "", kernel["BaseName"], None, isa, 64, 1, 1, 1)

    def assemble(arch, wave, src, obj):
        owner = Path(src).parent.name
        events.append(f"assemble {owner}")
        if failStage == "assemble" and owner == "g0":
            raise RuntimeError("asm failed")
        Path(obj).write_text(owner)

    def link(inputs, output, threads):
        owner = Path(inputs[0]).parent.name
        events.append(f"link {owner}")
        Path(output).write_text(owner)

    monkeypatch.setattr(Run, "processKernelSource", generate)

    def makeWorkflow(name):
        kernel = {"ISA": isa, "BaseName": "k0"}
        build = _kernelBuild(name, [kernel])
        build.removeTemporaries = False
        build.assemblyTmpPath = tmp_path / name
        build.assemblyTmpPath.mkdir()
        build.destRoot = build.assemblyTmpPath / "library"
        build.asmToolchain = MagicMock()
        build.asmToolchain.assembler.side_effect = assemble
        build.asmToolchain.linker.side_effect = link
        build.asmGroups.append(Run.KernelCompileGroup("k0", kernel, (kernel,), "k0"))
        build.solutions.append(types.SimpleNamespace(getKernels=lambda k=kernel: [k], _state={}))

        def workflow():
            objects = yield from Run.benchmarkKernelStages(build)
            if not build.solutions:
                return Build.DeferredExit(lambda: None)
            return objects

        return workflow()

    out0, out1 = Build.runBuildStages([makeWorkflow("g0"), makeWorkflow("g1")], 1)
    assert isinstance(out0.result(), Build.DeferredExit)
    assert out1.cancelled()
    if failStage == "generate":
        assert events == ["generate writer-g0", "generate writer-g1"]
    else:
        assert events == ["generate writer-g0", "generate writer-g1", "assemble g0", "assemble g1"]


@pytest.mark.parametrize("budget", [1, 2])
def test_run_phase_cuts_off_later_groups_after_earlier_group_fails(monkeypatch, budget):
    """Once Group 0 fails a parcel in _runPhase, remaining parcels of Group 1 are skipped."""
    ranGroup1 = []

    def failGroup0(item):
        raise RuntimeError("group 0 parcel failed")

    def runGroup1(item):
        ranGroup1.append(item)
        return item

    def g0():
        yield Build.BuildStage(Build.Phase.GENERATE, failGroup0, [0])

    def g1():
        yield Build.BuildStage(Build.Phase.GENERATE, runGroup1, list(range(10)))

    if budget == 1:
        out0, out1 = Build.runBuildStages([g0(), g1()], 1)
        assert ranGroup1 == []
    else:
        with ThreadPoolExecutor(2) as pool:
            monkeypatch.setattr(Build, "get_memmapping_executor", lambda *a, **kw: pool)
            monkeypatch.setattr(Build, "_liveExecutorWidth", lambda: 0)
            out0, out1 = Build.runBuildStages([g0(), g1()], 2)
        # At most the initial lookahead window (2*width - 1 = 3) could be queued before g0 failed.
        assert len(ranGroup1) < 10
    with pytest.raises(RuntimeError, match="group 0 parcel failed"):
        out0.result()
    assert out1.cancelled()


def test_between_phase_shutdown_recreates_loky_executor():
    """Shutting down the reusable pool between phases must not fail the next phase."""
    def workflow():
        first = yield Build.BuildStage(Build.Phase.DERIVE, _workerPid, [0, 1])
        Parallel.shutdownWorkerPool()
        second = yield Build.BuildStage(Build.Phase.GENERATE, _workerPid, [0, 1])
        return first, second

    Parallel.shutdownWorkerPool()
    try:
        first, second = Build.runBuildStages([workflow()], 2)[0].result()
        assert len(first) == 2 and len(second) == 2
        assert os.getpid() not in first and os.getpid() not in second
        assert not (set(first) & set(second))
    finally:
        Parallel.shutdownWorkerPool()


def test_advance_failure_stops_subsequent_groups_and_keeps_closing_fatal(capsys):
    """If group 0 exits in post-phase advance(), group 1 must not advance or print after FATAL."""
    from tensilelite.Common.Utilities import printExit

    group1Advanced = []

    def g0():
        yield Build.BuildStage(Build.Phase.DERIVE, lambda x: x, [0])
        printExit("group 0 fatal after DERIVE")

    def g1():
        yield Build.BuildStage(Build.Phase.DERIVE, lambda x: x, [1])
        group1Advanced.append(True)
        print("group 1 should never print after group 0 FATAL")
        return lambda: ("g1.csv", 0)

    with pytest.raises(SystemExit):
        with BP._stepBatchFor(True) as stepBatch:
            stepBatch.addStep("dir0", g0())
            stepBatch.addStep("dir1", g1())

    assert group1Advanced == []
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert lines[-1] == "Tensile::FATAL: group 0 fatal after DERIVE"


def test_init_failure_stops_priming_subsequent_workflows():
    """If workflow 0 fails during initial priming, workflow 1 must not be primed."""
    primed = []

    def g0():
        raise RuntimeError("boom in init")
        yield  # pragma: no cover

    def g1():
        primed.append(True)
        yield Build.BuildStage(Build.Phase.DERIVE, lambda x: x, [1])

    out0, out1 = Build.runBuildStages([g0(), g1()], 1)
    with pytest.raises(RuntimeError, match="boom in init"):
        out0.result()
    assert primed == []
    assert out1.cancelled()


def test_group0_zero_solutions_after_derive_stops_later_groups(tmp_path, stubbedStep, capsys):
    """Group 0 returning 0 solutions after DERIVE must prevent Group 1 from preparing or building."""
    results = iter(([], [{}]))
    stubbedStep.setattr(BP, "_candidateSolutionStages", lambda *_a: _ready(next(results)))

    with pytest.raises(SystemExit):
        with BP._stepBatchFor(True) as stepBatch:
            _benchmarkProblemType(tmp_path, stepBatch, problemSizeGroupIdx=0)
            _benchmarkProblemType(tmp_path, stepBatch, problemSizeGroupIdx=1)

    assert stubbedStep.calls == []
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert any(line.startswith("Tensile::FATAL:") for line in lines)
    assert "0 valid solutions" in lines[-1] or any("0 valid solutions" in line for line in lines[-3:])


def test_group0_zero_solutions_after_kernel_stages_skips_later_write(tmp_path, stubbedStep, capsys):
    """Group 0 losing all solutions in kernel stages must stop Group 1 from running Phase.WRITE."""
    wroteGroups = []
    helperFinished = []
    groupIndex = iter([0, 1])

    def prepareBenchmarkFiles(*args, helperExecutor, **kwargs):
        idx = next(groupIndex)
        solutions = args[1]
        return BP.BenchmarkFilesBuild(
            types.SimpleNamespace(
                idx=idx,
                solutions=solutions,
                finish=lambda idx=idx: helperFinished.append(idx),
                rocisaData=None,
            ),
            lambda objects, idx=idx: wroteGroups.append(idx) or (["k.co"], "lib.dat"),
        )

    def kernelStages(kernels):
        if kernels.idx == 0:
            kernels.solutions.clear()
        return (yield from _ready(["k.co"]))

    stubbedStep.setattr(BP, "prepareBenchmarkFiles", prepareBenchmarkFiles)
    stubbedStep.setattr(BP, "benchmarkKernelStages", kernelStages)

    with pytest.raises(SystemExit):
        with BP._stepBatchFor(True) as stepBatch:
            _benchmarkProblemType(tmp_path, stepBatch, problemSizeGroupIdx=0)
            _benchmarkProblemType(tmp_path, stepBatch, problemSizeGroupIdx=1)

    assert wroteGroups == []
    assert helperFinished == [0]
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert lines[-1].startswith("Tensile::FATAL: write solutions and kernels results 0 valid")


def test_link_phase_schedules_largest_code_object_first_across_groups():
    """Phase.LINK sorts jobs by object count across all groups while keeping per-group outputs."""
    from tensilelite.Toolchain.Assembly import AssemblyLink

    started = []

    def runLink(job, threads):
        started.append((job.output.name, len(job.objects), threads))
        return job.output.name

    small = AssemblyLink(["a.o"], Path("s.raw"), Path("small.co"), "gfx942")
    large = AssemblyLink(["1.o", "2.o", "3.o", "4.o", "5.o"], Path("l.raw"), Path("large.co"), "gfx942")
    medium = AssemblyLink(["x.o", "y.o", "z.o"], Path("m.raw"), Path("medium.co"), "gfx942")

    def g0():
        return (yield Build.BuildStage(Build.Phase.LINK, runLink, [small], passThreads=True,
                                       priorityKey=Run._linkObjectCount))

    def g1():
        return (yield Build.BuildStage(Build.Phase.LINK, runLink, [medium, large], passThreads=True,
                                       priorityKey=Run._linkObjectCount))

    out0, out1 = Build.runBuildStages([g0(), g1()], 1)
    assert [name for name, _, _ in started] == ["large.co", "medium.co", "small.co"]
    assert out0.result() == ["small.co"]
    assert out1.result() == ["medium.co", "large.co"]


def test_write_splits_only_the_largest_group_and_finalizes_before_the_barrier(monkeypatch):
    finalized = threading.Event()

    def writePeer(item):
        assert finalized.wait(10)
        return item

    def finalize(results):
        assert results == [3, 1, 2]
        finalized.set()
        return tuple(results)

    def workflow(size, write, finish):
        yield Build.BuildStage(Build.Phase.DERIVE, abs, [1, 2])
        split = Build.BuildStage(Build.Phase.WRITE, abs, [3, 1, 2], batchLimit=1, finish=finish)
        return (yield Build.BuildStage(Build.Phase.WRITE, write, [size], splitWrite=(size, split)))

    def unexpected(_):
        pytest.fail("unexpected WRITE path")

    with ThreadPoolExecutor(max_workers=2) as executor:
        monkeypatch.setattr(Build, "get_memmapping_executor", lambda **kwargs: executor)
        small, large = Build.runBuildStages(
            [workflow(2048, writePeer, unexpected), workflow(4096, unexpected, finalize)], 2,
        )
    assert small.result() == [2048]
    assert large.result() == [(3, 1, 2)]


def test_single_write_group_does_not_start_a_pool_for_splitting(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("a single WRITE group started a pool")

    def workflow():
        split = Build.BuildStage(Build.Phase.WRITE, unexpected, [1, 2], finish=unexpected)
        return (yield Build.BuildStage(Build.Phase.WRITE, abs, [-1], splitWrite=(4096, split)))

    monkeypatch.setattr(Build, "get_memmapping_executor", unexpected)
    result, = Build.runBuildStages([workflow()], 2)
    assert result.result() == [1]


def test_real_loky_serializes_derive_link_and_write_workers(tmp_path):
    """Verify real loky worker serialization for DERIVE closures (_candidateSolutionStages and
    _poolSolutionStages), LINK (_linkBenchmarkCodeObject), and WRITE (_writeBuiltSolutions)."""
    from joblib.externals.loky.backend.reduction import dumps, loads
    from tensilelite.Toolchain.Assembly import AssemblyLink

    linker = _PicklableLinker()
    bundler = _PicklableBundler()
    stepObj = _PicklableStep()

    # Verify the actual production DERIVE closures from BenchmarkProblems serialize with loky.
    candGen = BP._candidateSolutionStages(
        {"DataType": "S"}, {}, [{"a": 1}], None, DebugConfig(), {}, customNames=("ck0",)
    )
    candStage = next(candGen)
    candGen.close()
    assert callable(loads(dumps(candStage.function)))

    poolGen = BP._poolSolutionStages(
        [("pool.yaml", {"ProblemType": {"OperationType": "GEMM", "DataType": "S"}, "Solutions": [{"a": 1}]})],
        None,
        DebugConfig(),
        {},
    )
    poolStage = next(poolGen)
    poolGen.close()
    assert callable(loads(dumps(poolStage.function)))

    # Verify real _BenchmarkFilesContext + _finishBenchmarkFiles closure serializes with loky.
    realCtx = BP._BenchmarkFilesContext(
        stepBaseDir=tmp_path,
        solutions=[],
        problemSizes=None,
        biasTypeArgs=None,
        factorDimArgs=None,
        activationArgs=None,
        icacheFlushArgs=[],
        stepName="00_Final",
        solutionSummationSizes=[],
        asmToolchain=None,
        sourcePath=tmp_path,
        debugConfig=DebugConfig(),
        gateTypeArgs=None,
        deviceId=0,
        gfxName="gfx942",
        isaInfoMap={},
        probSolMap={},
        writeResultsFile=False,
        problemType={"OperationType": "GEMM"},
        cmdLineArchs=["gfx942"],
    )
    finishFilesFn = partial(BP._finishBenchmarkFiles, realCtx)
    assert callable(loads(dumps(finishFilesFn)))

    def workflow(name):
        # 1) Closure-based DERIVE (mirrors _candidateSolutionStages custom-kernel closure)
        prefix = f"grp-{name}"

        def deriveClosure(item):
            return f"{prefix}:{item}:{os.getpid()}"

        derived = yield Build.BuildStage(Build.Phase.DERIVE, deriveClosure, ["fork", "custom"])

        # 2) LINK with _linkBenchmarkCodeObject + passThreads + priorityKey
        raw = tmp_path / f"{name}.raw"
        co = tmp_path / f"{name}.co"
        job = AssemblyLink([f"{name}.o"], raw, co, "gfx942")
        linkFn = partial(Run._linkBenchmarkCodeObject, linker, bundler, True)
        yield Build.BuildStage(Build.Phase.LINK, linkFn, [job], passThreads=True,
                               priorityKey=Run._linkObjectCount)

        # 3) WRITE with _writeBuiltSolutions (exercises writeFiles + real LibraryIO.writeSolutions)
        marker = tmp_path / f"{name}.marker"
        staged = str(tmp_path / f"{name}-pending.yaml")
        writeFn = partial(
            BP._writeBuiltSolutions,
            partial(_stubFinishFiles, str(marker)),
            [],
            staged,
            stepObj,
            False,
            None,
        )
        files, = yield Build.BuildStage(Build.Phase.WRITE, writeFn, [[co]])
        return derived, co, marker, staged, files

    Parallel.shutdownWorkerPool()
    try:
        outA, outB = Build.runBuildStages([workflow("a"), workflow("b")], 2)
        for name, out in (("a", outA), ("b", outB)):
            derived, co, marker, staged, files = out.result()
            assert len(derived) == 2 and all(entry.startswith(f"grp-{name}:") for entry in derived)
            assert all(int(entry.rsplit(":", 1)[1]) != os.getpid() for entry in derived)
            assert co.read_text() == f"gfx942:threads=1;objs={name}.o"
            markerText = marker.read_text()
            assert f"pid={os.getpid()}" not in markerText
            assert Path(staged).is_file()
            assert files == ([str(co)], "TensileLibrary.dat")
    finally:
        Parallel.shutdownWorkerPool()


def test_real_loky_worker_flushes_benchmark_step_timings(monkeypatch, capfd):
    """Worker processes flush TimingInstrumentation records tagged with benchmark_step.*."""
    monkeypatch.setitem(BP.globalParameters, "TimingInstrumentation", True)

    def workflow(items):
        return (yield Build.BuildStage(Build.Phase.WRITE, _emitWorkerTiming, items))

    Parallel.shutdownWorkerPool()
    try:
        capfd.readouterr()
        out0, out1 = Build.runBuildStages([workflow([1]), workflow([2])], 2)
        assert out0.result() == [2]
        assert out1.result() == [3]
    finally:
        Parallel.shutdownWorkerPool()
    captured = capfd.readouterr()
    combined = captured.out + captured.err
    assert "benchmark_step.python_benchpost_naming" in combined


def test_priority_key_submit_failures_do_not_leave_earlier_group_unexecuted(monkeypatch):
    """With priorityKey ordering higher-index groups first, >= 2*width consecutive submit()
    failures must still drain work so lower-index groups never silently succeed with [None]."""
    from concurrent.futures import Future

    class _HigherIndexFailsSubmitExecutor:
        def submit(self, fn, *args):
            item = args[1][0]
            if item > 0:
                raise RuntimeError(f"submit failed for {item}")
            fut = Future()
            fut.set_result(fn(*args))
            return fut

    monkeypatch.setattr(
        Build, "get_memmapping_executor", lambda *a, **kw: _HigherIndexFailsSubmitExecutor()
    )
    monkeypatch.setattr(Build, "_liveExecutorWidth", lambda: 0)

    # 7 groups with budget=2 (2*width=4): g6..g1 fail submit (6 > 4 consecutive failures),
    # yet g0 (lowest priority) must still be pulled and executed rather than returning [None].
    def makeGroup(idx):
        return (yield Build.BuildStage(
            Build.Phase.LINK, lambda x: x + 100, [idx], priorityKey=lambda x: x
        ))

    outcomes = Build.runBuildStages([makeGroup(i) for i in range(7)], 2)
    assert outcomes[0].result() == [100]
    with pytest.raises(RuntimeError, match="submit failed for 1"):
        outcomes[1].result()


def test_priority_key_broken_loky_pool_does_not_silently_succeed_earlier_group():
    """Real-loky regression for priorityKey + broken pool: after higher-priority groups crash
    the pool and >= 2*width submit() calls fail, g0 must fail rather than succeed with [None]."""
    from joblib.externals.loky.process_executor import TerminatedWorkerError

    priorities = {5: 100, 6: 99, 7: 98, 8: 97, 4: 54, 3: 53, 2: 52, 1: 51, 0: 10}
    observedG0 = []

    def makeGroup(idx):
        val = -1 if idx == 5 else idx + 1
        res = yield Build.BuildStage(
            Build.Phase.LINK, _exitIfNegative, [val], priorityKey=lambda _x, p=priorities[idx]: p
        )
        if idx == 0:
            observedG0.append(res)
        return res

    Parallel.shutdownWorkerPool()
    try:
        outcomes = Build.runBuildStages([makeGroup(i) for i in range(9)], 2)
        assert observedG0 == []
        with pytest.raises(TerminatedWorkerError):
            outcomes[0].result()
    finally:
        Parallel.shutdownWorkerPool()


def test_run_phase_cancels_queued_futures_for_failing_and_later_groups(monkeypatch):
    """Pin _runPhase's pending cancellation loop: queued futures of BOTH the failing group
    itself and later groups must have cancel() called immediately once an earlier parcel fails."""
    from concurrent.futures import Future

    cancelled = []

    class _TrackCancelFuture(Future):
        def __init__(self, label):
            super().__init__()
            self.label = label

        def cancel(self):
            cancelled.append(self.label)
            return super().cancel()

    class _QueuedExecutor:
        def submit(self, fn, *args):
            item = args[1][0]
            fut = _TrackCancelFuture(item)
            if item == "g0_fail":
                fut.set_exception(RuntimeError("g0 boom"))
            return fut

    def g0():
        yield Build.BuildStage(Build.Phase.GENERATE, lambda x: x, ["g0_fail", "g0_queued"])

    def g1():
        yield Build.BuildStage(Build.Phase.GENERATE, lambda x: x, ["g1_queued"])

    monkeypatch.setattr(Build, "get_memmapping_executor", lambda *a, **kw: _QueuedExecutor())
    monkeypatch.setattr(Build, "_liveExecutorWidth", lambda: 0)

    out0, out1 = Build.runBuildStages([g0(), g1()], 2)
    with pytest.raises(RuntimeError, match="g0 boom"):
        out0.result()
    assert out1.cancelled()
    assert set(cancelled) == {"g0_queued", "g1_queued"}
