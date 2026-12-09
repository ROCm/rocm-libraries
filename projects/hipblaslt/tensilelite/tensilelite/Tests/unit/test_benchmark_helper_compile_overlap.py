# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Benchmark helper compiles overlap the assembly kernel phases.

The helper compiler reserves one slot of the CPU budget. Extra C++ chunks use
additional processes while they compile. A helper error fails its step and the
executor waits for a running compile if the kernel build fails first.
"""

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import tensilelite.create_library.run as Run

pytestmark = pytest.mark.unit


def _write(tmp_path, generateSourcesAndExit=False, srcToolchain=None, kernelHelperObjs=()):
    """One step's kernel build, as BenchmarkProblems.writeBenchmarkFiles runs it. Returns the
    build."""
    with Run.helperCompileExecutor() as helperExecutor:
        build = Run.prepareSolutionsAndKernels(
            str(tmp_path),  # outputPath
            MagicMock(),  # asmToolchain
            srcToolchain or MagicMock(),
            [],  # solutions
            [],  # kernels
            list(kernelHelperObjs),
            MagicMock(),  # kernelWriterAssembly
            False,  # splitGSU
            ["gfx950"],  # cmdlineArchs
            helperExecutor,
            generateSourcesAndExit=generateSourcesAndExit,
        )
        from tensilelite.BenchmarkBuild import runBuildStages
        runBuildStages([Run.benchmarkKernelStages(build)], build.poolSize)[0].result()
        build.finish()
    return build


@pytest.fixture
def builders(monkeypatch):
    """Stub the toolchain work; record each pool request and the order of events."""
    events = []
    original = Run.benchmarkKernelStages

    def record(build):
        events.append(("objects", build.poolSize))
        return (yield from original(build))

    monkeypatch.setattr(Run, "benchmarkKernelStages", record)
    monkeypatch.setattr(Run, "rocisa", MagicMock())
    monkeypatch.setattr(Run, "CPUThreadCount", lambda: 8)
    monkeypatch.setattr(
        Run, "buildSourceCodeObjectFiles", lambda *a, **kw: events.append("helper compile")
    )
    monkeypatch.events = events
    return monkeypatch


def test_helper_compile_runs_while_assembly_kernels_are_generated(tmp_path, builders):
    compileStarted = threading.Event()
    codegenDone = threading.Event()
    seen = {}

    def compileHelpers(*a, **kw):
        seen["kernelsCppWritten"] = (tmp_path / "Kernels.cpp").is_file()
        compileStarted.set()
        # True only if codegen ran while this compile was still running.
        seen["codegenRanDuringCompile"] = codegenDone.wait(timeout=10)

    stages = Run.benchmarkKernelStages
    def generate(build):
        seen["compileStartedDuringCodegen"] = compileStarted.wait(timeout=10)
        codegenDone.set()
        return (yield from stages(build))

    builders.setattr(Run, "buildSourceCodeObjectFiles", compileHelpers)
    builders.setattr(Run, "benchmarkKernelStages", generate)
    _write(tmp_path)

    assert seen == {
        "kernelsCppWritten": True,
        "compileStartedDuringCodegen": True,
        "codegenRanDuringCompile": True,
    }


def test_helper_compile_takes_one_slot_of_the_pool_budget(tmp_path, builders):
    _write(tmp_path)
    # Codegen and assembly (the invalid-kernel check runs in the parent).
    assert ("objects", 7) in builders.events


@pytest.mark.parametrize(
    "budget, generateSourcesAndExit, expected",
    [
        # One slot for the helper compile, however many chunk processes it runs.
        (64, False, 63),
        (24, False, 23),
        (24, True, 24),
        (12, False, 11),
        (8, False, 7),
        (2, False, 1),
        (8, True, 8),
        (1, False, 1),
        (0, False, 0),
    ],
)
def test_benchmark_pool_size(monkeypatch, budget, generateSourcesAndExit, expected):
    monkeypatch.setattr(Run, "CPUThreadCount", lambda: budget)
    assert Run.benchmarkPoolSize(generateSourcesAndExit) == expected


@pytest.mark.parametrize(
    "budget, expected",
    [(256, 4), (64, 4), (24, 4), (23, 3), (18, 3), (12, 2), (11, 1), (6, 1), (2, 1), (1, 1)],
)
def test_helper_compile_jobs(monkeypatch, budget, expected):
    """One chunk process per _BUDGET_PER_HELPER_CHUNK of the budget, 1 to MAX_HELPER_CHUNKS."""
    monkeypatch.setattr(Run, "CPUThreadCount", lambda: budget)
    assert Run.helperCompileJobs() == expected


class _Helper:
    sharedHeader = False

    def __init__(self, name):
        self.name = name

    def getKernelName(self):
        return self.name

    def getSourceFileString(self):
        return (0, f"\n// {self.name}\n")

    def getHeaderFileString(self):
        return ""


HELPERS = [_Helper(f"Cijk_Kernel{i}") for i in range(12)]


def _chunkingToolchain():
    compiler = SimpleNamespace(launcher=[], default_args=[])
    return SimpleNamespace(compiler=compiler, bundler=None)


def test_helper_compile_gets_one_chunk_per_compile_job(tmp_path, builders):
    builders.setattr(Run, "CPUThreadCount", lambda: 24)
    seen = []
    builders.setattr(
        Run,
        "buildSourceCodeObjectFiles",
        lambda *a, **kw: seen.append({Path(p).name: Path(p).is_file() for p in a[7]}),
    )
    _write(tmp_path, srcToolchain=_chunkingToolchain(), kernelHelperObjs=HELPERS)

    assert seen == [{f"Kernels_chunk{i}.cpp": True for i in range(4)}]
    # 4 chunk processes, 1 slot: the other 3 oversubscribe the budget while the compile runs.
    assert ("objects", 23) in builders.events


@pytest.mark.parametrize(
    "budget, srcToolchain, generateSourcesAndExit",
    [
        (1, _chunkingToolchain(), False),  # no overlap: the compile runs alone, in one piece
        (24, MagicMock(), False),  # a compile that cannot be chunked (here: a launcher)
        (24, _chunkingToolchain(), True),  # no compile
    ],
)
def test_no_chunks(tmp_path, builders, budget, srcToolchain, generateSourcesAndExit):
    builders.setattr(Run, "CPUThreadCount", lambda: budget)
    seen = []
    builders.setattr(Run, "buildSourceCodeObjectFiles", lambda *a, **kw: seen.append(a[7]))
    _write(tmp_path, generateSourcesAndExit, srcToolchain, HELPERS)
    assert seen == ([] if generateSourcesAndExit else [[]])
    assert not list(tmp_path.rglob("Kernels_chunk*"))


def test_budget_of_one_compiles_before_codegen(tmp_path, builders):
    builders.setattr(Run, "CPUThreadCount", lambda: 1)
    _write(tmp_path)
    assert builders.events == ["helper compile", ("objects", 1)]


def test_generate_sources_and_exit_does_not_compile(tmp_path, builders):
    _write(tmp_path, generateSourcesAndExit=True)
    assert "helper compile" not in builders.events
    assert ("objects", 8) in builders.events
    assert (tmp_path / "Kernels.cpp").is_file()


def test_helper_compile_failure_is_raised(tmp_path, builders):
    def compileHelpers(*a, **kw):
        raise RuntimeError("Kernels.cpp failed to compile")

    builders.setattr(Run, "buildSourceCodeObjectFiles", compileHelpers)
    with pytest.raises(RuntimeError, match="Kernels.cpp failed to compile"):
        _write(tmp_path)


def test_codegen_failure_waits_for_the_helper_compile(tmp_path, builders):
    compileStarted = threading.Event()
    compileFinished = threading.Event()

    def compileHelpers(*a, **kw):
        compileStarted.set()
        time.sleep(0.2)
        compileFinished.set()

    def generate(build):
        assert compileStarted.wait(timeout=10)
        raise RuntimeError("codegen failed")

    builders.setattr(Run, "buildSourceCodeObjectFiles", compileHelpers)
    builders.setattr(Run, "benchmarkKernelStages", generate)
    with pytest.raises(RuntimeError, match="codegen failed"):
        _write(tmp_path)
    # No compile is left running in the background once the error reaches the caller.
    assert compileFinished.is_set()
