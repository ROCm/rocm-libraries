# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""What the budget-wiring tests run in spawned processes, a stub library that derives on the
helper pool its worker gives it, and what a worker of a budget's gate reads.

A spawned process imports this module by name. Tests steer the stub through ``STUB`` (JSON),
which the processes inherit:

- ``meet`` is ``[directory, count]``. Every library and every helper notes itself in the
  directory, and a library goes on only once ``count`` processes are noted (or ``PATIENCE``
  has passed), when they are all alive together. A helper starts for work, so a library
  maps calls that note the process computing them until its helpers have (``muster``).
- ``die`` is the ``"label layout"`` of the library one of whose helpers ends while it derives.
- ``orphan`` is ``["label layout", directory]``. That library's worker ends itself while its
  helpers derive candidates that never finish; each such helper notes itself in the directory
  first.
- ``exit`` is ``["label layout", "first" or "last"]``. That library derives a batch whose first
  or last candidate makes the generator exit (``SystemExit``), in whichever process derives it.
- ``dies`` is a directory, for ``dies_once``.

The stub stands in for ``synth._synthesize``, behind the real ``synth.synthesize``, so a library
that fails leaves the partial record a real one leaves, with its stages and what they counted.
``leave_a_tool`` stands in for a library's worker that dies with a tool of its own running.
"""

import json
import os
import subprocess
import sys
import time

from kintsugi.advisor.zeroshot import budget as budget_module
from kintsugi.advisor.zeroshot import synth

from . import parallel_harness as harness
from . import score_cases

STUB = "BUDGET_WIRING_STUB"
PATIENCE = 60.0  # seconds a process waits for the others before it goes on without them
ISA_DATA = "the stub's ISA data"
# Values of ``a``. A helper never finishes LINGER, and END ends the library's worker.
LINGER, END = 95, 96
EXIT = 94  # a value of ``a`` that makes the generator exit, in any process
FAIL = 96  # a tile whose ranking raises, in a helper as in its library's process


def steering():
    return json.loads(os.environ.get(STUB) or "{}")


def note(directory):
    """Note this process in ``directory``."""
    with open(os.path.join(directory, str(os.getpid())), "w"):
        pass


def noting(directory):
    """A helper function that notes the process computing it in ``directory`` (if any) and
    returns its pid."""

    def function(_argument):
        if directory:
            note(directory)
        return os.getpid()

    return function


def muster(helpers, directory=None):
    """One round of calls for the helpers ``helpers`` may run at this point, which start for
    work. Returns the pids of those that computed one, each noted in ``directory``."""
    if not helpers.grow():
        return set()
    helpers.install("muster", noting, directory)
    mine = noting(None)
    return set(helpers.map("muster", range(2 * helpers.grow() + 1), local=mine)) - {os.getpid()}


def mustered(helpers):
    """Whether every helper ``helpers`` may run (one at least) has computed a call within
    ``PATIENCE``. They are then up, and are given the first calls of the next batch."""
    return wait(lambda: helpers.grow() > 0 and len(muster(helpers)) >= helpers.grow())


def wait(condition):
    """Whether ``condition()`` turned true within ``PATIENCE``."""
    deadline = time.monotonic() + PATIENCE
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.02)
    return True


class Oracle(harness.StubOracle):
    """The stub generator of ``parallel_harness`` with what a helper pool hands its helpers
    (``Oracle.use_helpers``), a toolchain and ISA data, here two names. A helper builds its
    own from them, and notes itself when the test has the processes meet."""

    def _setup(self):
        super()._setup()
        self.assembler, self.capabilities = self._toolchain or ("the stub's assembler", {})
        self._isa_data = ISA_DATA
        meet = steering().get("meet")
        if meet and self._toolchain is not None:  # built in a helper, from its library's
            note(meet[0])

    @staticmethod
    def _load_isa(data):
        if data != ISA_DATA:
            raise RuntimeError("the helper was not given its library's ISA data")

    def _derive(self, genome):
        orphan = steering().get("orphan")
        if orphan and genome["a"] == LINGER and self._toolchain is not None:
            note(orphan[1])  # a helper, computing from here on
            time.sleep(2 * PATIENCE)
        if orphan and genome["a"] == END and self._toolchain is None:
            if wait(lambda: os.listdir(orphan[1])):  # its helpers are computing
                os._exit(71)
            raise RuntimeError("stub: no helper started computing")
        if genome["a"] == EXIT:
            self.derived += 1
            raise SystemExit("stub: the generator exited")
        return super()._derive(genome)


def _synthesize(
    arch,
    label,
    layout,
    out_dir,
    observed,
    progress,
    targets,
    seed,
    generations,
    offspring,
    taken_uids,
    always_on,
    profile,
    mx,
    helpers,
    stages,
):
    """In place of ``synth._synthesize``, ``harness._synthesize`` deriving on ``helpers``, the
    pool of the library's worker, with the stub generator behind ``Oracle.derive_many``."""
    stages.lap("setup")
    oracle = Oracle(arch, {"label": label, "layout": layout})
    if helpers is not None:
        oracle.use_helpers(helpers)
    found = steering()
    if found.get("meet"):
        directory, count = found["meet"]
        note(directory)

        def met():
            if helpers is not None:
                muster(helpers, directory)  # starts the helpers this library has been lent
            return len(os.listdir(directory)) >= count

        if not wait(met):
            raise RuntimeError("stub: the processes of the job did not meet")
    if (found.get("orphan") or [None])[0] == f"{label} {layout}":
        if not mustered(helpers):
            raise RuntimeError("stub: the library was lent no helper")
        # The helpers take the first of a batch and the worker its last, where it ends itself.
        lingering = [{"a": LINGER, "b": b, "pad": 0} for b in range(1, 2 * helpers.grow() + 1)]
        oracle.derive_many(lingering + [{"a": END, "b": 1, "pad": 0}])
    if found.get("die") == f"{label} {layout}":
        if not mustered(helpers):
            raise RuntimeError("stub: the library was lent no helper")
        # The first of a batch goes to a helper and ends that process.
        poison = {"a": harness.DIE, "b": 1, "pad": 0}
        oracle.derive_many([poison] + [{"a": 1, "b": b, "pad": 0} for b in range(1, 9)])
    if (found.get("exit") or [None])[0] == f"{label} {layout}":
        if helpers is not None and not wait(lambda: helpers.grow() > 0):
            raise RuntimeError("stub: the library was lent no helper")
        stages.counting(lambda: {"derivations": oracle.derived})
        stages.lap("seeds")
        batch = [{"a": 1, "b": b, "pad": 0} for b in range(1, 9)]
        leave = [{"a": EXIT, "b": 1, "pad": 0}]
        oracle.derive_many(leave + batch if found["exit"][1] == "first" else batch + leave)
    return harness._synthesize(
        oracle, arch, label, layout, out_dir, targets, seed, generations, offspring, stages
    )


def worker(arch, label, layout, out_dir, deny, options):
    """``driver._worker`` with the stub above for what ``synth.synthesize`` runs, in the
    process that runs it, so the real failure handling stays around it."""
    synth._synthesize = _synthesize
    return harness.REAL_WORKER(arch, label, layout, out_dir, deny, options)


class FailingScorer(score_cases.StubScorer):
    """A scorer that cannot rank a kernel of tile ``FAIL``, in whichever process ranks it.
    The kernels before it are ranked, and counted, first."""

    def matrix(self, solutions, shapes, require_known=False):
        tiles = [solution["Tile"] for solution in solutions]
        if FAIL in tiles:
            super().matrix(solutions[: tiles.index(FAIL)], shapes, require_known)
            raise RuntimeError("stub: the ranking failed")
        return super().matrix(solutions, shapes, require_known)

    def picks(self, solutions, shapes, admitted, members=None):
        self.calls += len(shapes)
        if members is not None and solutions[list(members)[-1]]["Tile"] == FAIL:
            raise RuntimeError("stub: the ranking failed")
        return super().picks(solutions, shapes, admitted, members)


TOOL = """import os, sys, time
deadline = time.monotonic() + float(sys.argv[2])
while not os.path.exists(sys.argv[1]) and time.monotonic() < deadline:
    time.sleep(0.02)
"""


def leave_a_tool(arch, label, layout, out_dir, deny, options):
    """In place of ``driver._worker``. The library "dies" starts a tool that runs until the
    file ``end`` is in ``out_dir`` (``PATIENCE`` at most), notes it in ``out_dir``/tools and
    ends its process without a word. Any other library returns its label."""
    if label != "dies":
        return label
    tool = subprocess.Popen(  # joins this worker's process group
        [sys.executable, "-c", TOOL, os.path.join(out_dir, "end"), str(PATIENCE)]
    )
    with open(os.path.join(out_dir, "tools", str(tool.pid)), "w"):
        pass
    os._exit(71)


def dies_once(arch, label, layout, out_dir, deny, options):
    """In place of ``driver._worker``, steered by ``dies``. The first library to start dies
    as ``leave_a_tool``'s does, with a tool of its own that runs until the file ``end`` is in
    that directory and is noted in its ``tools``. The others are the stub's libraries."""
    directory = steering()["dies"]
    try:
        os.mkdir(os.path.join(directory, "first"))
    except FileExistsError:
        return worker(arch, label, layout, out_dir, deny, options)
    return leave_a_tool(arch, "dies", layout, directory, deny, options)


class Cells:
    """In place of ``budget.cells()``. The first worker's report of its group cannot be
    written."""

    def write(self, cell, value):
        if cell == 0:
            raise OSError("no space left on device")

    def read(self, cell):
        return 0


def unreported(out_dir, results, how):
    """A pool of two libraries on a machine of two slots, run in a process of its own, which
    the test ends if it does not end by itself. ``how`` is "no file" (no worker has a file to
    report its group in; the pool holds one slot, and the second library is submitted once
    the first has failed) or "first worker" (the first worker's report cannot be written;
    the two run side by side). What the pool gave is written to ``results`` (JSON), which
    holds per library its outcome, or whether its error is a RuntimeError, the error's type
    and its text."""
    from kintsugi.advisor.zeroshot import driver

    budget_module._available = lambda: 2
    budget_module._memory_mb = lambda environ: 1 << 20
    budget_module._files = lambda: None
    for name in (budget_module.LIMIT_VARIABLE, budget_module.WORKER_MEMORY_VARIABLE):
        os.environ.pop(name, None)
    os.environ.pop("SLURM_JOB_ID", None)
    budget_module.cells = Cells if how == "first worker" else (lambda: None)
    driver._worker = worker
    shared, found = budget_module.Budget(), {}
    # A call too large for the executor's pipe to hold, so a worker reads it before it fails.
    deny = [os.path.join(out_dir, f"earlier-{index:05d}") for index in range(4000)]

    def gave(future):
        error = future.exception(PATIENCE)
        if error is None:
            return future.result()["outcome"]
        return [isinstance(error, RuntimeError), type(error).__name__, str(error)]

    with driver.library_pool(shared, 1 if how == "no file" else None) as submit:
        if how == "no file":  # the second is submitted once the first is seen to have failed
            for label in "ab":
                found[label] = gave(submit(harness.ARCH, label, "NN", out_dir, deny, {}))
        else:
            futures = [submit(harness.ARCH, label, "NN", out_dir, deny, {}) for label in "ab"]
            found.update(zip("ab", map(gave, futures)))
        found["quarantined"] = shared.quarantined
    with shared.slots() as free:
        found["free"] = free
    found["written"] = sorted(os.listdir(out_dir))
    with open(results, "w") as file:
        json.dump(found, file)


def divide(dividend):
    """A helper function that raises for one argument, in a helper as in its owner."""
    return lambda divisor: dividend // divisor


def lent_at_least(wanted):
    """In a worker of a budget's gate, what the budget lends its call, read once that is
    ``wanted`` or ``PATIENCE`` has passed."""
    wait(lambda: budget_module.lent() >= wanted)
    return budget_module.lent()
