# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Benchmark helper compiles overlap the assembly kernel phases.

The helper compiler reserves one slot of the CPU budget. A helper error fails
its step and the executor waits for a running compile if the kernel build
fails first.
"""

import threading
import time
from unittest.mock import MagicMock

import pytest

import tensilelite.create_library.run as Run

pytestmark = pytest.mark.unit


def _write(tmp_path, generateSourcesAndExit=False):
    """One step's kernel build, as BenchmarkProblems.writeBenchmarkFiles runs it. Returns the
    build."""
    with Run.helperCompileExecutor() as helperExecutor:
        build = Run.prepareSolutionsAndKernels(
            str(tmp_path),  # outputPath
            MagicMock(),  # asmToolchain
            MagicMock(),  # srcToolchain
            [],  # solutions
            [],  # kernels
            [],  # kernelHelperObjs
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
    [(8, False, 7), (2, False, 1), (8, True, 8), (1, False, 1), (0, False, 0)],
)
def test_benchmark_pool_size(monkeypatch, budget, generateSourcesAndExit, expected):
    monkeypatch.setattr(Run, "CPUThreadCount", lambda: budget)
    assert Run.benchmarkPoolSize(generateSourcesAndExit) == expected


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
