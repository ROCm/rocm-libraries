# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""One all-group map per CPU build phase, with a barrier between maps."""

import os
import sys
from contextlib import ExitStack
from concurrent.futures import FIRST_COMPLETED, Future, wait
from dataclasses import dataclass
from enum import IntEnum, auto
from multiprocessing import current_process
from typing import Callable, Optional

from joblib.executor import get_memmapping_executor

from .Common.GlobalParameters import globalParameters
from .Common.Parallel import OverwriteGlobalParameters
from .Common.TimingInstrumentation import benchmarkStepTimings, flush_timing_buffer, timing_context
from .Common.Utilities import print1


class Phase(IntEnum):
    """Global order of CPU work. Each phase finishes across all groups before the next starts."""

    INDEX = auto()
    DERIVE = auto()
    GENERATE = auto()
    ASSEMBLE = auto()
    LINK = auto()
    WRITE = auto()


@dataclass
class BuildStage:
    """One group's inputs to a phase, mapped through function(item).

    batchLimit caps how many adjacent items run in one worker invocation. The
    workflow receives the full list of results in input order at the phase barrier.
    When passThreads is set, each invocation receives (item, threads) where threads
    divides the phase's CPU budget across its concurrent items. When priorityKey
    is set, items are ordered highest-key-first across all groups in the phase as
    single-item parcels (ignoring batchLimit).
    """

    phase: Phase
    function: Callable
    items: list
    batchLimit: int = 1
    passThreads: bool = False
    timingCategory: Optional[str] = None
    priorityKey: Optional[Callable] = None


class DeferredExit:
    """Step return value that exits on publication and stops scheduling later steps."""

    def __init__(self, action: Callable[[], None]):
        self._action = action

    def __call__(self):
        return self._action()


class EarlyBenchmarkExit(SystemExit):
    """An exit whose diagnostic may be followed by output from other benchmark work."""


# Widest pool requested in this process, so a narrower phase or a later
# runBuildStages call reuses warm workers instead of shrinking the pool.
_poolWidth = 0


def _poolFor(demand, budget, env):
    """Return (width, executor) for a phase that can use demand workers.

    joblib's reusable executor replaces a broken or shut-down pool and resizes a
    live one to the requested width. Thread-pool caps in env stay fixed so a
    width change does not force new workers.
    """
    global _poolWidth
    _poolWidth = min(budget, max(_poolWidth, demand))
    return _poolWidth, get_memmapping_executor(n_jobs=_poolWidth, timeout=300, env=env)


def _runBatch(function, items, parameters, threads=None, inWorker=False):
    """Apply one worker's share of a stage with the run's global parameters."""
    OverwriteGlobalParameters(parameters)
    try:
        with ExitStack() as stack:
            if inWorker:
                stack.enter_context(benchmarkStepTimings())
            if threads is not None:
                return [function(item, threads) for item in items]
            return [function(item) for item in items]
    except SystemExit as error:
        if inWorker:
            raise EarlyBenchmarkExit(error.code) from error
        raise
    finally:
        if parameters is not globalParameters and parameters.get("TimingInstrumentation"):
            flush_timing_buffer()
        if inWorker:
            # A reusable worker may outlive the coordinator's closing diagnostic.
            sys.stdout.flush()
            sys.stderr.flush()


class _Step:
    """Track a suspended workflow and its eventual return value or error."""

    def __init__(self, workflow, *, prime: bool = True):
        self.workflow = workflow
        self.outcome = Future()
        self.stage = None
        self.stopsFollowing = False
        if prime:
            self.advance(None)

    def advance(self, results):
        """Send back the completed stage's results and record the next stage or outcome."""
        previous, self.stage = self.stage, None
        try:
            stage = self.workflow.send(results)
            if not isinstance(stage.phase, Phase) or (previous and stage.phase <= previous.phase):
                raise ValueError(f"Build phases must be yielded once, in order: {stage.phase!r}")
            self.stage = stage
        except StopIteration as end:
            self.outcome.set_result(end.value)
            if isinstance(end.value, DeferredExit):
                self.stopsFollowing = True
        except (Exception, SystemExit) as error:
            self.outcome.set_exception(error)
            self.stopsFollowing = True

    def fail(self, error):
        """Record a phase-execution failure and prevent subsequent steps from advancing."""
        if not self.outcome.done():
            self.outcome.set_exception(error)
        self.stopsFollowing = True


def _runPhase(groups, executor, width, threads):
    """Drain one map. No workflow is resumed while work from this phase is in flight."""
    results = {g: [None] * len(g.stage.items) for g in groups}
    groupIndex = {g: idx for idx, g in enumerate(groups)}
    cutoff = len(groups)

    def recordFailure(group, error):
        nonlocal cutoff
        group.fail(error)
        cutoff = min(cutoff, groupIndex[group])

    def skipped(group):
        return group.outcome.done() or groupIndex[group] > cutoff

    def parcels():
        if any(g.stage.priorityKey is not None for g in groups):
            entries = []
            for group in groups:
                stage = group.stage
                stageThreads = threads if stage.passThreads else None
                keyFn = stage.priorityKey
                for index, item in enumerate(stage.items):
                    entries.append((
                        keyFn(item) if keyFn is not None else 0,
                        group,
                        index,
                        (stage.function, [item], globalParameters, stageThreads),
                    ))
            entries.sort(key=lambda entry: entry[0], reverse=True)
            for _, group, index, args in entries:
                if not skipped(group):
                    yield group, index, args
            return
        for group in groups:
            if skipped(group):
                break
            stage = group.stage
            stageThreads = threads if stage.passThreads else None
            size = max(1, min(stage.batchLimit, (len(stage.items) + 4 * width - 1) // (4 * width)))
            for start in range(0, len(stage.items), size):
                if skipped(group):
                    break
                yield group, start, (stage.function, stage.items[start:start + size], globalParameters, stageThreads)

    work = parcels()
    if executor is None:
        for group, start, args in work:
            if skipped(group):
                continue
            try:
                values = _runBatch(*args)
                results[group][start:start + len(values)] = values
            except (Exception, SystemExit) as error:
                recordFailure(group, error)
    else:
        pending = {}
        try:
            while True:
                while len(pending) < 2 * width:
                    parcel = next(work, None)
                    if parcel is None:
                        break
                    group, start, args = parcel
                    if skipped(group):
                        continue
                    try:
                        pending[executor.submit(_runBatch, *args, True)] = group, start
                    except (Exception, SystemExit) as error:
                        recordFailure(group, error)
                if not pending:
                    break
                for finished in wait(pending, return_when=FIRST_COMPLETED).done:
                    group, start = pending.pop(finished)
                    if not skipped(group):
                        try:
                            values = finished.result()
                            results[group][start:start + len(values)] = values
                        except (Exception, SystemExit) as error:
                            recordFailure(group, error)
                for fut, (g, _) in list(pending.items()):
                    if skipped(g) and fut.cancel():
                        pending.pop(fut, None)
        finally:
            # The caller may remove a group's scratch directory when we return.
            for future in pending:
                future.cancel()
            if pending:
                wait(pending)
    return results


_COMPILATION_PHASE_TIMERS = {
    Phase.GENERATE: "python_kernel_codegen",
    Phase.ASSEMBLE: "python_kernel_write_assemble",
    Phase.LINK: "python_kernel_build_co",
}


def _derivePhaseTimers(groups):
    """Return nested timing category names for a Phase.DERIVE batch."""
    categories = {g.stage.timingCategory for g in groups if g.stage.timingCategory}
    if categories == {"python_solution_pool_construction"}:
        return ("python_solution_pool_construction",)
    if len(categories) == 1:
        category = next(iter(categories))
        if category != "python_solution_generation":
            return ("python_solution_generation", category)
    return ("python_solution_generation",)


def _runStages(workflows, budget, *, timeCompilation=False):
    """Collect every group's inputs for a phase and resume the workflows after its map completes."""
    steps = []
    aborted = False
    for workflow in workflows:
        step = _Step(workflow, prime=not aborted)
        steps.append(step)
        if step.stopsFollowing:
            aborted = True
    # A multiprocessing.Pool worker cannot start child processes. Its inline
    # link jobs can still use the caller's thread budget.
    maxWorkers = 1 if current_process().daemon else budget
    # joblib's MemmappingExecutor lets ParallelMap2 replace this pool safely. Its
    # worker settings differ, so the two do not share warm workers.
    env = {key: os.environ.get(key, "1") for key in
           ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    try:
        for phase in Phase:
            # Stop advancing steps after the first failed or exiting step in input
            # order: the caller publishes in order and stops at that step.
            active = []
            for step in steps:
                if step.stopsFollowing:
                    break
                active.append(step)
            groups = [s for s in active if s.stage and s.stage.phase == phase and not s.outcome.done()]
            if not groups:
                continue
            count = sum(len(s.stage.items) for s in groups)
            demand = min(count, maxWorkers)
            width, phaseExecutor = _poolFor(demand, budget, env) if demand > 1 else (1, None)
            threads = max(1, budget // max(1, demand))
            print1(f"# Benchmark {phase.name.lower()}: {count} inputs across {len(groups)} groups")
            with ExitStack() as phaseStack:
                if timeCompilation and (phase in _COMPILATION_PHASE_TIMERS or (phase == Phase.WRITE and phaseExecutor is not None)):
                    phaseStack.enter_context(timing_context("python_kernel_compilation"))
                with ExitStack() as mapStack:
                    if phase == Phase.DERIVE:
                        for category in _derivePhaseTimers(groups):
                            mapStack.enter_context(timing_context(category))
                    elif phase in _COMPILATION_PHASE_TIMERS:
                        mapStack.enter_context(timing_context(_COMPILATION_PHASE_TIMERS[phase]))
                    elif phase == Phase.WRITE and phaseExecutor is not None:
                        mapStack.enter_context(timing_context("python_kernel_bench_postprocess"))
                    results = _runPhase(groups, phaseExecutor, width, threads)
                for group in groups:
                    if not group.outcome.done():
                        group.advance(results.pop(group))
                    if group.stopsFollowing:
                        break
    finally:
        for step in steps:
            step.workflow.close()
            if not step.outcome.done():
                step.outcome.cancel()
    return [step.outcome for step in steps]


def runBuildStages(workflows, budget, *, timeCompilation=False):
    """Run one shared map per phase for a batch of independent benchmark groups.

    Pass one generator per group. It may skip phases and must yield each phase
    it needs at most once in Phase order. It receives the results for its own
    inputs only after the whole phase finishes. Its return value is available
    through the corresponding Future in the returned list. The futures follow
    input order so the caller can report group errors and publish in that order.

    budget bounds the reusable process pool. A phase with one item runs inline.
    Wider phases can grow the pool at a barrier and narrower phases reuse it.
    PythonProfile runs all work inline and writes yappi reports.
    """
    if globalParameters["PythonProfile"]:
        import yappi
        if not yappi.is_running():
            yappi.start()
            try:
                return _runStages(workflows, 1, timeCompilation=timeCompilation)
            finally:
                yappi.stop()
                yappi.get_func_stats().save("yappi_results.profile", type="callgrind")
                with open("yappi_results.txt", "w") as out:
                    yappi.get_func_stats().print_all(out=out)
        return _runStages(workflows, 1, timeCompilation=timeCompilation)
    return _runStages(workflows, max(1, budget), timeCompilation=timeCompilation)
