################################################################################
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
################################################################################

"""Characterization tests for ``tensilelite.Common.Parallel``: thread-count logic,
global-parameter overwrite, the pcall wrappers, ``apply_print_exception``, and
the single-threaded / n_jobs=1 (in-process) paths of ``ParallelMap`` /
``ParallelMap2``. The real fork/spawn process-pool paths are not unit-driven
(flaky/slow) — see the suite's target.md — apart from one small tripwire test
(``test_parallel_maps_use_worker_processes_with_two_threads``). The unit
conftest pins ``CpuThreads`` to 1, so nothing else in the unit lane sends work
to a worker process."""

import contextlib
import importlib
import json
import os
import signal
import subprocess
import sys
import textwrap

import pytest

from tensilelite.Common.GlobalParameters import globalParameters

# `import tensilelite.Common.Parallel as P` resolves to the joblib `Parallel` class
# (re-exported into the Common package namespace, shadowing the submodule). Load
# the real module via import_module.
P = importlib.import_module("tensilelite.Common.Parallel")

pytestmark = pytest.mark.unit


@contextlib.contextmanager
def _gp(**over):
    saved = dict(globalParameters)
    globalParameters.update(over)
    try:
        yield
    finally:
        globalParameters.clear()
        globalParameters.update(saved)


def _double(x):
    return x * 2


def _add(a, b):
    return a + b


# Runs ParallelMap and ParallelMap2 with CpuThreads=2 and prints, for each task, the
# process that ran it and the CpuThreads that process saw. `where_am_i` imports the
# global parameters when it runs, so a worker reports its own copy rather than one
# pickled along with the function.
_WORKER_PROCESS_PROBE = textwrap.dedent(
    """
    import importlib, json, os, sys

    from tensilelite.Common.GlobalParameters import globalParameters

    P = importlib.import_module("tensilelite.Common.Parallel")

    def where_am_i(_):
        from tensilelite.Common.GlobalParameters import globalParameters

        return os.getpid(), globalParameters["CpuThreads"]

    globalParameters.update(CpuThreads=2, ShowProgressBar=False)
    print("running ParallelMap", file=sys.stderr, flush=True)
    results = P.ParallelMap(where_am_i, [0, 1])
    print("running ParallelMap2", file=sys.stderr, flush=True)
    results += list(P.ParallelMap2(where_am_i, [0, 1], multiArg=False))
    print(json.dumps({"parent": os.getpid(), "results": results}))
    """
)
_WORKER_PROCESS_PROBE_TIMEOUT = 300


# ---------------------------------------------------------------------------

def test_joblib_supports_generator_returns_bool():
    assert isinstance(P.joblibParallelSupportsGenerator(), bool)


def test_cpu_thread_count_disabled():
    assert P.CPUThreadCount(enable=False) == 1


def test_cpu_thread_count_all_cores():
    with _gp(CpuThreads=-1):
        assert P.CPUThreadCount(enable=True) >= 1


def test_cpu_thread_count_capped():
    with _gp(CpuThreads=1):
        assert P.CPUThreadCount(enable=True) == 1


def test_parallel_maps_use_worker_processes_with_two_threads():
    # Tripwire: the unit conftest runs every other ParallelMap call in-process,
    # so an unpicklable payload or a worker that misses parent state would no
    # longer fail anywhere in the unit lane. With CpuThreads=2 both helpers
    # must hand the work to other processes, with the parent's global
    # parameters visible there.
    #
    # The probe runs in a fresh interpreter with a deadline. ParallelMap forks its
    # workers and waits for them without a timeout; forked from a pytest-xdist
    # worker, which already runs other threads, a child can hang and the wait
    # never ends. The probe's process group is killed if the deadline passes.
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    probe = subprocess.Popen(
        [sys.executable, "-c", _WORKER_PROCESS_PROBE],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        out, err = probe.communicate(timeout=_WORKER_PROCESS_PROBE_TIMEOUT)
    except subprocess.TimeoutExpired:
        os.killpg(probe.pid, signal.SIGKILL)
        out, err = probe.communicate()
        pytest.fail(
            f"the worker-process probe did not finish in {_WORKER_PROCESS_PROBE_TIMEOUT} s "
            f"(its last line on stderr names the helper it was running):\n{err}"
        )
    assert probe.returncode == 0, err
    report = json.loads(out.strip().splitlines()[-1])
    assert len(report["results"]) == 4
    for pid, cpu_threads in report["results"]:
        assert pid != report["parent"]
        assert cpu_threads == 2


def test_overwrite_global_parameters():
    from tensilelite.Common import GlobalParameters as GPmod
    saved = dict(GPmod.globalParameters)
    try:
        P.OverwriteGlobalParameters({"OnlyKey": 1})
        assert dict(GPmod.globalParameters) == {"OnlyKey": 1}
    finally:
        GPmod.globalParameters.clear()
        GPmod.globalParameters.update(saved)


def test_pcall_multi_and_single_arg():
    from tensilelite.Common import GlobalParameters as GPmod
    saved = dict(GPmod.globalParameters)
    try:
        assert P.pcallWithGlobalParamsMultiArg(_add, (2, 3), dict(saved)) == 5
        assert P.pcallWithGlobalParamsSingleArg(_double, 4, dict(saved)) == 8
    finally:
        GPmod.globalParameters.clear()
        GPmod.globalParameters.update(saved)


def test_apply_print_exception_paths():
    # args>0 form: item is the func, args[0] are its args.
    assert P.apply_print_exception(_add, (2, 3)) == 5
    # no-args form: item is (func, value).
    assert P.apply_print_exception((_double, 5)) == 10


def test_apply_print_exception_reraises(capsys):
    def boom(_):
        raise ValueError("x")
    with pytest.raises(ValueError):
        P.apply_print_exception((boom, 1))


def test_parallel_map_single_threaded_progressbar():
    with _gp(CpuThreads=1, ShowProgressBar=True):
        rv = P.ParallelMap(_double, [1, 2, 3], enable=False)
    assert list(rv) == [2, 4, 6]


def test_parallel_map_dummy_pool_no_progressbar():
    # ShowProgressBar False + threadCount 1 -> dummy (thread) pool .map, wrapped
    # with apply_print_exception; in-process, no fork.
    with _gp(CpuThreads=1, ShowProgressBar=False):
        rv = P.ParallelMap(_double, [1, 2, 3], enable=False)
    assert list(rv) == [2, 4, 6]


def test_parallel_map2_single_threaded_progressbar_multiarg():
    with _gp(CpuThreads=1, ShowProgressBar=True):
        rv = P.ParallelMap2(_add, [(1, 2), (3, 4)], multiArg=True)
    assert list(rv) == [3, 7]


def test_parallel_map2_single_threaded_progressbar_singlearg():
    with _gp(CpuThreads=1, ShowProgressBar=True):
        rv = P.ParallelMap2(_double, [1, 2, 3], multiArg=False)
    assert list(rv) == [2, 4, 6]


def test_parallel_map2_joblib_njobs1_in_process():
    # ShowProgressBar False + threadCount 1 -> joblib Parallel(n_jobs=1), which
    # runs sequentially in-process (no fork).
    with _gp(CpuThreads=1, ShowProgressBar=False):
        rv = P.ParallelMap2(_add, [(1, 2), (10, 20)], multiArg=True)
    assert list(rv) == [3, 30]


def test_parallel_map2_n_jobs1_keeps_global_parameters():
    with _gp(CpuThreads=1, ShowProgressBar=False):
        expected = dict(globalParameters)
        P.ParallelMap2(_add, [(1, 2)], multiArg=True)
        assert dict(globalParameters) == expected


@pytest.fixture
def njobs(monkeypatch):
    calls = []

    class _RecordingParallel:
        def __init__(self, n_jobs, **_):
            calls.append(n_jobs)

        def __call__(self, tasks):
            return list(tasks)

    monkeypatch.setattr(P, "Parallel", _RecordingParallel)
    monkeypatch.setattr(P, "CPUThreadCount", lambda enable=True: 8)
    return calls


def test_parallel_map2_caps_workers_at_task_count(njobs):
    with _gp(ShowProgressBar=False):
        P.ParallelMap2(_add, zip([1, 3], [2, 4]))
    assert njobs == [2]


def test_parallel_map2_spawn_worker_keeps_a_subprocess_for_one_task(njobs):
    with _gp(ShowProgressBar=True):
        P.ParallelMap2(_double, [1], multiArg=False, spawn_worker=True)
    assert njobs == [2]
