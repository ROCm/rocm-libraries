# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""One CPU budget for everything a zero-shot process runs at once.

A slot is one CPU. A library's worker holds a slot from before it is spawned until after it
has exited; a build starts a library only when a slot is free, so several builds in one
server share the CPUs and the memory instead of each sizing a pool of its own. The budget
changes when work runs, never what it computes, so a library's record does not depend on the
number of slots.

A running call can be lent helper processes (``Gate.submit``'s ``most``, switched on with
``Gate.lend``), and a helper is two things. Its process holds memory from its start to the
end of its call. The budget lends as many as memory has room for, ``PROCESSES_PER_CPU`` for
each spare slot at most, counts each until its call ends, and the call's worker reads how
many it may run (``lent``). It holds a CPU only while it computes. The slots no call holds
itself are spare, the budget publishes how many there are, and a helper takes one itself
before it computes and gives it back when it has nothing to compute (``Spare``). So the
helpers of a library that has work compute on the CPUs another library's helpers leave idle.
A gate's limit below the budget's CPUs bounds its calls' slots and helper processes together,
and so the CPUs they use. A limit at the budget's CPUs or above bounds what the budget's own
slots already do, and leaves the helper processes to memory, so a build told to use every CPU
of its budget is lent as many as a build told nothing.

The processes that compute do not outnumber the slots, with these exceptions. A call that
starts while helpers compute on the spare slots takes slots from them. The number published
drops before the call starts, and a helper on a slot that has stopped being spare gives it up
after the call it is computing. A helper process starts (its interpreter and the imports of
its entry module) and writes its audit at its end without a slot. A build check, and an exact
helper count wider than the budget, are not held to the slots.

A call's slots are free when nothing it started still runs. That is when its executor has
closed and, if the executor can tell (``left``), what its worker left behind is gone. Until
then they stay charged to the budget (``Budget.quarantined``), though the call's outcome is
published. If nothing confirms it within ``QUARANTINE_S`` they are lost. They are never given
out again, and a request they leave no room for fails instead of waiting.

Under its lock the budget runs no code of a caller's. What a caller submits (a call's function
and arguments) is not let go of, called, compared, hashed or converted there, because a
finalizer, ``__bool__`` or ``__eq__`` of the caller's could ask the budget and wait for the lock
for ever. Counts, limits and flags are checked to be plain ``int`` and ``bool`` values where a
call enters. A request taken out of a line is let go of after the lock is released, and the
thread that starts requests lets go of each as it has started it.

The rule goes no further. The budget opens its files, detects the machine and starts its
threads while it holds its lock, and an audit hook of the process runs there (the library-free
guard's does, and the budget's files have no name for it to deny). An error raised while a call
is started keeps the call's function and arguments, through its traceback, until the call is
settled. Nothing is promised about the moment an object is destroyed.

The callers are Kintsugi's own modules, the driver's library pool and through it the builds of
the CLI and of the server. They pass module-level functions, picklable arguments and plain
``int`` and ``bool`` counts, limits and flags. An object whose finalizer, conversion or
comparison method calls into the budget, waits for another call of the budget or raises is
outside that contract, as is an audit, profile or trace hook that does. A build given one can
stop making progress.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import logging
import os
import struct
import sys
import tempfile
import threading
import time
from concurrent.futures import CancelledError, Future, InvalidStateError, wait

try:
    import fcntl
    import resource
except ImportError:  # not POSIX, so no build-check turns and no descriptor limit
    fcntl = resource = None

# Operator settings, read at detection. They give the most CPUs to use and the memory of one
# worker.
LIMIT_VARIABLE = "KINTSUGI_CPU_BUDGET"
WORKER_MEMORY_VARIABLE = "KINTSUGI_WORKER_MEMORY_MB"
# Memory one library's worker process is budgeted, in MB.
WORKER_MEMORY_MB = 512
# CPUs one TensileLite build check occupies, as it starts a thread per supported ISA.
BUILD_CHECK_CPUS = 24
# Descriptors the parent holds per live worker process (its executor's pipes), and those it
# keeps for everything else.
WORKER_FILES = 8
RESERVED_FILES = 128
# Threads a worker gives each math library and the solver, because a slot is one CPU.
THREADS = 1
# Worker processes the budget lets run for each CPU slot at most, where memory has room. That
# bounds the helper processes it lends for each spare slot, and with them all its processes for
# each CPU. A helper computes for part of its library's time only; one that waits keeps its
# memory.
PROCESSES_PER_CPU = 2
# How often a wait for a slot looks at its cancellation flag, in seconds.
WAIT_POLL_S = 0.5
# How often the slots a call left quarantined are looked at again, and after how long they
# count as lost, which is longer than any tool a worker waits for (a build check ends within
# 900 s).
QUARANTINE_POLL_S = 0.5
QUARANTINE_S = 1000.0
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

_WORKER = {"build_checks": None, "lent": None}


def _positive(value, name):
    """``value`` as a positive integer, None if unset; ValueError names ``name`` otherwise."""
    if value is None or value == "":
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = 0
    if number < 1 or isinstance(value, (bool, float)):
        raise ValueError(f"{name} must be a positive integer, not {value!r}")
    return number


def cap(limit):
    """``limit`` as the most slots something may hold, which is None for no cap (None or 0),
    else a positive integer. ValueError for anything else, a number in text included."""
    if limit is None or (type(limit) is int and limit == 0):
        return None
    if type(limit) is not int or limit < 0:
        raise ValueError(f"the worker limit must be a positive integer, not {limit!r}")
    return limit


def _available():
    """CPUs this process may use, from TensileLite's count (affinity mask, cgroup quota, pod
    request) or, without the generator, the affinity mask."""
    try:
        from tensilelite.Common.Parallel import availableCPUCount
    except ImportError:
        if hasattr(os, "sched_getaffinity"):
            return max(1, len(os.sched_getaffinity(0)))
        return os.cpu_count() or 1
    return availableCPUCount()


def _slurm(environ, *names):
    """The first of Slurm's variables ``names`` that holds a positive integer, inside a job."""
    if not environ.get("SLURM_JOB_ID"):
        return None
    for name in names:
        value = environ.get(name, "")
        if value.isdigit() and int(value) > 0:
            return int(value)
    return None


def _cgroup_memory_mb():
    """The memory limit of this process's cgroup in MB, as TensileLite reads it; None without
    a limit or without the generator."""
    try:
        # TensileLite's reader has no public name, and giving it one would change the
        # generator's sources, which the recorded evidence of the space tests is bound to.
        from tensilelite.Common.Parallel import _cgroupMemoryLimit
    except ImportError:
        return None
    limit = _cgroupMemoryLimit()
    return None if limit is None else limit // 2**20


def _memory_mb(environ):
    """Memory this process may use, in MB, the smallest of the machine's, its cgroup's limit
    and what Slurm allocated."""
    found = []
    try:
        found.append(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 2**20)
    except (AttributeError, OSError, ValueError):
        pass
    found.append(_cgroup_memory_mb())
    per_node = _slurm(environ, "SLURM_MEM_PER_NODE")
    per_cpu = _slurm(environ, "SLURM_MEM_PER_CPU")
    cpus = _slurm(environ, "SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE")
    found.append(per_node or (per_cpu * cpus if per_cpu and cpus else None))
    found = [value for value in found if value is not None]
    return min(found) if found else None


def _files():
    """Worker processes the parent can hold open descriptors for, None without a limit."""
    if resource is None:
        return None
    soft = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    if soft == resource.RLIM_INFINITY:
        return None
    return max(1, (soft - RESERVED_FILES) // WORKER_FILES)


def raise_file_limit():
    """Raise this process's soft limit on open descriptors to what a worker on every CPU
    needs (``_files``), its hard limit at most. Under the usual soft limit of 1024 the
    descriptors cap the budget at 112 slots. For an entry point to call once at start, before
    the budget is detected; its workers and tools inherit the limit."""
    if resource is None:
        return
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    wanted = RESERVED_FILES + WORKER_FILES * _available()
    if hard != resource.RLIM_INFINITY:
        wanted = min(wanted, hard)
    if soft == resource.RLIM_INFINITY or soft >= wanted:
        return
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))
    except (OSError, ValueError):  # not allowed here, so the descriptors keep capping the budget
        pass


def settings(limit=None, *, environ=None):
    """The operator's settings, checked, as ``(CPU limit, MB of memory per worker)``.

    The limit is the smaller of ``limit`` and ``LIMIT_VARIABLE``, None if neither is set; the
    memory is ``WORKER_MEMORY_VARIABLE``, else ``WORKER_MEMORY_MB``. ValueError names a
    setting that is not a positive integer.
    """
    environ = os.environ if environ is None else environ
    # The caller's limit is a number (``cap``); the environment's is text.
    stated = [
        value
        for value in (cap(limit), _positive(environ.get(LIMIT_VARIABLE), LIMIT_VARIABLE))
        if value
    ]
    worker_mb = _positive(environ.get(WORKER_MEMORY_VARIABLE), WORKER_MEMORY_VARIABLE)
    return (min(stated) if stated else None), worker_mb or WORKER_MEMORY_MB


def detect(limit=None, *, environ=None):
    """The CPU budget of this process and what bounds it.

    ``cpus`` is the smallest of the CPUs the process may use, the CPUs Slurm allocated to its
    task (else to the job on this node), the operator's limit, the workers that fit in memory
    (see ``settings`` for both) and the workers the descriptor limit allows. ``bound_by``
    names the first of those that sets it.
    """
    environ = os.environ if environ is None else environ
    operator, worker_mb = settings(limit, environ=environ)
    memory = _memory_mb(environ)
    limits = {
        "available": _available(),
        "slurm": _slurm(environ, "SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"),
        "operator": operator,
        "memory": None if memory is None else max(1, memory // worker_mb),
        "files": _files(),
    }
    bound_by = min((name for name in limits if limits[name] is not None), key=limits.get)
    return {
        "cpus": max(1, limits[bound_by]),
        "bound_by": bound_by,
        "limits": limits,
        "worker_memory_mb": worker_mb,
        "threads_per_worker": THREADS,
    }


def cpus(limit=None):
    """The number of CPU slots ``detect`` finds."""
    return detect(limit)["cpus"]


def processes(found):
    """The worker processes memory has room for on the budget ``found`` (``detect``), one for
    each CPU slot at least and ``PROCESSES_PER_CPU`` at most. One for each slot where no memory
    limit is known."""
    slots, memory = found["cpus"], found["limits"]["memory"]
    if memory is None:
        return slots
    return max(slots, min(memory, PROCESSES_PER_CPU * slots))


def shares(cpus, count):
    """Slots for each of ``count`` tasks, the task's own process included.

    With at least as many tasks as slots every task gets one. Otherwise the slots are split
    evenly and the first tasks get the remainder, so pass the tasks longest first.
    """
    if count < 1 or count >= cpus:
        return [1] * max(0, count)
    base, extra = divmod(cpus, count)
    return [base + (index < extra) for index in range(count)]


def longest_first(tasks, cost):
    """``tasks`` by descending ``cost(task)``; equal costs keep their order."""
    return sorted(tasks, key=cost, reverse=True)


def let_go(process):
    """Give up the handle of a child process that has ended and been waited for. From Python
    3.12 on it is closed, and its descriptors go at once. Before that, closing a handle can
    fail another thread that is starting a process (the clean-up of finished children that
    every start runs was made safe against it after 3.11.0). There the caller only drops
    its reference, and the collector closes the handle."""
    if sys.version_info >= (3, 12):
        with contextlib.suppress(ValueError):  # still running, whatever was tried
            process.close()


def _stat(pid):
    """The state letter, process group and thread count of process ``pid`` from ``/proc``.
    None for a process that is gone."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as file:
            # The command name stands in parentheses and may hold spaces and parentheses.
            fields = file.read().rpartition(b")")[2].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return fields[0], int(fields[2]), int(fields[17])


def _exited(found):
    """Whether ``found`` (``_stat``) is of a process that has exited and waits to be reaped.
    One whose first thread alone has exited has the same letter and still runs."""
    return found[0] in (b"Z", b"X") and found[2] <= 1


def _own_proc():
    """Whether ``/proc`` shows the processes of this process's own PID namespace."""
    try:
        return os.readlink("/proc/self") == str(os.getpid())
    except OSError:
        return False


def ended(pid):
    """Whether process ``pid`` has ended. One that has exited and waits for a parent that
    never reaps it has, as an orphan does under an init that does not wait. It runs nothing
    and holds nothing, though a signal still reaches its number. Where ``/proc`` does not
    tell, only a number the kernel does not know has ended."""
    with contextlib.suppress(OSError, ValueError, IndexError):
        found = _stat(pid) if _own_proc() else None
        if found is not None:
            return _exited(found)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except OSError:
        pass
    return False


def group_ended(group):
    """Whether process group ``group`` has processes and each of them has exited and only
    waits to be reaped, so that nothing of the group runs. False where ``/proc`` does not
    show that, which confirms nothing."""
    if not _own_proc():
        return False
    members, read = False, set()
    try:
        # A process of the group started while the others are read is in the next listing. A
        # listing whose unread processes are none of the group ends the search. One that joins
        # the group from another group after it is read is not seen.
        for _ in range(8):
            names = [name for name in os.listdir("/proc") if name.isdigit() and name not in read]
            more = False
            for name in sorted(names, key=int, reverse=True):  # a running one is likely recent
                found = _stat(name)
                if found is not None and found[1] == group:
                    if not _exited(found):
                        return False
                    more = True
            if not more:
                return members
            members = True
            read.update(names)
    except (OSError, ValueError, IndexError):
        pass  # a process that cannot be read may be one of the group, and run
    return False


def limit_threads():
    """Give the math libraries of this process, and of every process it starts, ``THREADS``
    threads each. Call it before they are imported. The server and the driver CLI do at
    start, a worker in its initializer."""
    for name in THREAD_VARIABLES:
        os.environ[name] = str(THREADS)


class _BuildChecks:
    """The build-check slots of a budget, kept as byte ranges of one unnamed file.

    A worker locks a byte for the length of its check. The kernel makes the others wait and
    frees the byte when its holder exits, however it exits. The file has no name, so no guard
    rule can deny it; a worker inherits the descriptor when it is spawned.
    """

    def __init__(self, slots, inherited=None):
        self.slots = slots
        if inherited is not None:
            self._file = os.fdopen(inherited.detach(), "r+b", buffering=0)
        elif hasattr(os, "memfd_create"):
            self._file = os.fdopen(os.memfd_create("kintsugi-build-checks"), "r+b", buffering=0)
        else:
            self._file = tempfile.TemporaryFile(buffering=0)

    def __reduce__(self):
        from multiprocessing import reduction

        return _BuildChecks, (self.slots, reduction.DupFd(self._file.fileno()))

    @contextlib.contextmanager
    def slot(self):
        """Hold a slot, the first free one, or wait for one."""
        descriptor, held = self._file.fileno(), None
        for index in range(self.slots):
            try:
                fcntl.lockf(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, index)
            except OSError:
                continue
            held = index
            break
        if held is None:
            held = os.getpid() % self.slots
            fcntl.lockf(descriptor, fcntl.LOCK_EX, 1, held)
        try:
            yield
        finally:
            fcntl.lockf(descriptor, fcntl.LOCK_UN, 1, held)


class _Lent:
    """The helper processes a budget lends its running calls, one integer per call, in an
    unnamed file their worker processes inherit (no guard rule can deny it). The budget's
    process writes a cell, the call's worker reads it.

    The same file holds the budget's spare CPU slots. Their number is in the cell ``SPARE``,
    which the budget writes, and there is a byte for each from ``SLOTS`` on, which a helper
    process locks while it computes (``Spare``). The kernel frees the byte when its holder
    exits, however it exits."""

    CELL = struct.calcsize("i")
    SPARE = 1 << 20  # a cell no call has, as there are fewer calls than CPUs
    SLOTS = 1 << 30  # a byte offset past every cell

    def __init__(self, inherited=None):
        if inherited is not None:
            self._file = os.fdopen(inherited.detach(), "r+b", buffering=0)
        elif hasattr(os, "memfd_create"):
            self._file = os.fdopen(os.memfd_create("kintsugi-lent-slots"), "r+b", buffering=0)
        else:
            self._file = tempfile.TemporaryFile(buffering=0)

    def __reduce__(self):
        from multiprocessing import reduction

        return _Lent, (reduction.DupFd(self._file.fileno()),)

    def write(self, cell, slots):
        """Set ``cell``; OSError if it was not written whole."""
        data = struct.pack("i", slots)
        if os.pwrite(self._file.fileno(), data, cell * self.CELL) != len(data):
            raise OSError("the cell of a call's lent slots was not written whole")

    def read(self, cell):
        data = os.pread(self._file.fileno(), self.CELL, cell * self.CELL)
        return struct.unpack("i", data)[0] if len(data) == self.CELL else 0  # never written

    def lock(self, slot):
        """Lock the byte of spare slot ``slot`` for this process without waiting; whether it
        did. A process that holds the byte already is told that it did."""
        try:
            fcntl.lockf(self._file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB, 1, self.SLOTS + slot)
        except OSError:
            return False
        return True

    def unlock(self, slot):
        fcntl.lockf(self._file.fileno(), fcntl.LOCK_UN, 1, self.SLOTS + slot)


def cells():
    """Integers in an unnamed file for worker processes to write and their parent to read
    (``write(cell, value)`` and ``read(cell)``, which gives 0 for one never written); None if
    it cannot be made here."""
    if fcntl is None:
        return None
    try:
        return _Lent()
    except (OSError, ValueError):
        return None


def start_worker(build_checks=None, lent=None):
    """Initializer of a budget's worker process (``Budget.pool_options``)."""
    limit_threads()
    _WORKER["build_checks"] = build_checks
    _WORKER["lent"] = lent


def lent():
    """The helper processes the budget lends this worker's call, which it may run beside
    its own, each computing on a spare slot it takes itself (``spare_slots``). 0 in a process
    no budget started, for a call that takes none (``Gate.submit``) and once the budget is
    gone."""
    read = _WORKER["lent"]
    try:
        return max(0, read()) if read is not None else 0
    except (OSError, ValueError):
        return 0


class Spare:
    """One helper process's hold on the budget's spare CPU slots. It takes a slot before it
    computes and gives it back when it has nothing to compute (``helpers.HelperPool``).

    A slot is a byte of the budget's unnamed file below the number the budget publishes. The
    helper locks it itself, without waiting. The lock is its own process's, so the slot stays
    taken while the helper computes, whatever becomes of its library's worker, and is free
    once the helper has ended. A process holds one slot at most and locks through this one
    descriptor, which it neither duplicates nor closes, because closing any descriptor of the
    file would free its lock.
    """

    def __init__(self, cells):
        self._cells, self._held = cells, None

    def __reduce__(self):
        return Spare, (self._cells,)  # the helper inherits the descriptor, not a slot

    def take(self):
        """Hold a spare slot and return whether this process does. One it holds is kept while it
        is below the published number and given back otherwise. Then the lowest free slot
        below the number is taken, and given back if the number has dropped to it since."""
        cells = self._cells
        try:
            below = cells.read(cells.SPARE)
            if self._held is not None:
                if self._held < below:
                    return True
                self.give()
                if self._held is not None:  # it could not be given back and is not spare
                    return False
            for slot in range(below):
                if cells.lock(slot):
                    self._held = slot
                    if slot < cells.read(cells.SPARE):
                        return True
                    break  # the slots below it are taken
        except (OSError, ValueError):
            pass
        self.give()
        return False

    def give(self):
        """Give back the slot this process holds, if it holds one. A slot that cannot be
        given back stays this process's."""
        if self._held is not None:
            try:
                self._cells.unlock(self._held)
            except (OSError, ValueError):
                return
            self._held = None


def spare_slots():
    """What each helper process of this worker's call takes the budget's spare CPU slots
    with (``Spare``), for ``helpers.HelperPool`` to hand a helper as it starts. None in a
    process no budget started, for a call that is lent nothing and for a worker told some
    other way what it is lent. No budget counts the CPUs of its helpers then."""
    # ``_WORKER["lent"]`` is the reader of the call's cell, which a gate hands the executor of a
    # call it may lend to.
    cells = getattr(getattr(_WORKER["lent"], "func", None), "__self__", None)
    return Spare(cells) if isinstance(cells, _Lent) else None


@contextlib.contextmanager
def build_check_slot():
    """Hold one of the budget's build-check slots around a TensileLite build check, waiting
    for it as long as it takes. In a process no budget started the check runs at once."""
    slots = _WORKER["build_checks"]
    if slots is None:
        yield
        return
    with slots.slot():
        yield


class _Claim:
    """What one build or one ``Budget.slots`` block holds and waits for."""

    def __init__(self, limit=None):
        self.limit = limit
        self.held = 0
        self.served = 0  # the budget's grant count when this claim last got slots
        self.waiting = collections.deque()  # (slots, start, future, grant)
        self.spare = 0  # free slots a ``slots`` block takes with its first
        self.lending = False  # whether its running calls may be lent processes (``Gate.lend``)
        self.error = None  # why the request of a ``slots`` block failed, if it did


class _Grant:
    """The slots of one call of a gate, from the moment it holds them until it frees them."""

    def __init__(self, claim, slots, most):
        self.claim, self.slots, self.most = claim, slots, most
        self.lent = 0  # helper processes lent beside ``slots``
        self.cell = None  # where its worker reads ``lent``, while it may be lent any
        self.held = False
        self.taken = False  # the starter has taken its request out of the line, so the call is made
        self.tell = None  # tells the call's own thread how it ended, as (executor, future, error)


class Budget:
    """The CPU slots of one process, shared by everything it runs at once.

    ``limit`` is the operator's (``settings``, which raises ValueError here for a bad one);
    the CPUs and the memory are detected at the first use. A free slot goes to the waiting
    build that holds the fewest; among equals, to the one served least recently.
    """

    def __init__(self, limit=None):
        settings(limit)
        self._limit = limit
        self._lock = threading.Lock()
        self._record = None
        self._build_checks = None
        self._used = 0
        self._grants = 0
        self._claims = []  # claims with a waiting request
        self._changed = threading.Condition(self._lock)
        self._starter = None  # the thread that starts requests, while any waits
        self._lent = None  # what the running calls are lent, for their workers to read
        self._cells = []  # free cells of ``_lent``
        self._borrowers = []  # grants that may be lent processes, in the order they started
        self._processes = None  # worker processes memory has room for (``processes``)
        self._helpers = 0  # helper processes lent to running calls, which hold memory and no slot
        self._told = 0  # the spare slots published in ``_lent``; None once a write failed
        self._quarantined = 0  # slots of ended calls not known to have left nothing running
        self._lost = 0  # those of them that nothing confirmed in time, never given out again

    @property
    def record(self):
        """``detect``'s result and ``build_checks``, the build checks that may run at once."""
        with self._lock:
            if self._record is None:
                found = detect(self._limit)
                found["build_checks"] = max(1, found["cpus"] // BUILD_CHECK_CPUS)
                self._processes = processes(found)
                self._record = found
            return {**self._record, "limits": dict(self._record["limits"])}

    @property
    def cpus(self):
        return self.record["cpus"]

    @property
    def quarantined(self):
        """Slots still charged for calls that have ended, because what they started may still
        run, or nothing confirmed that it ended (``_quarantine``; the lost ones are among them)."""
        with self._lock:
            return self._quarantined

    def workers(self, count, limit=None):
        """The most of ``count`` one-slot tasks that run at once, ``limit`` at most."""
        return max(1, min(count, self.cpus, limit or count))

    def pool_options(self, lent=None):
        """``ProcessPoolExecutor`` arguments for every pool of this budget's workers. Each
        worker limits its threads and takes the budget's build-check slots. ``lent`` is what a
        gate hands the executor of a call it may lend helper processes, for the worker's
        ``lent`` and ``spare_slots``."""
        allowed = self.record["build_checks"]
        with self._lock:
            if self._build_checks is None and fcntl is not None:
                self._build_checks = _BuildChecks(allowed)
            extra = () if lent is None else (lent,)
            return {"initializer": start_worker, "initargs": (self._build_checks, *extra)}

    def gate(self, pool, limit=None):
        """Calls behind this budget (``Gate``); ``limit`` is the most slots they may hold
        (``cap``, with None or 0 for no limit of its own). Below the budget's CPUs it bounds the
        helper processes they are lent as well (``_lend``)."""
        return Gate(self, pool, limit)

    @contextlib.contextmanager
    def slots(self, wanted=None, cancelled=None):
        """Hold slots for code that takes a plain worker count; yields how many.

        Waits for one slot, then takes the free ones up to ``wanted`` (every slot by default)
        unless another build is waiting. ``cancelled`` is a callable read twice a second while
        waiting; once true, ``jobs.Cancelled`` is raised and nothing is held.
        """
        from ..jobs import Cancelled

        claim, granted = _Claim(), threading.Event()
        # Taken with the first slot, before any is lent.
        claim.spare = (cap(wanted) or self.cpus) - 1
        try:
            if cancelled is not None and cancelled():
                raise Cancelled("the job was cancelled")
            self._request(claim, 1, granted.set)
            while not granted.wait(None if cancelled is None else WAIT_POLL_S):
                if cancelled():
                    raise Cancelled("the job was cancelled")
            if cancelled is not None and cancelled():  # cancelled as the slot came free
                raise Cancelled("the job was cancelled")
            if claim.error is not None:  # the request can never start
                raise claim.error
            yield claim.held
        finally:
            try:
                self._withdraw(claim)
            finally:
                self._release(claim, claim.held)

    def _fit(self, claim, slots):
        """``slots`` cut to what the budget, and the claim's limit, can ever grant."""
        return max(1, min(slots, self.cpus, claim.limit or slots))

    def _request(self, claim, slots, start, future=None, grant=None):
        """Call ``start()`` once ``slots`` slots are held for ``claim``; ``grant`` is the
        record of a gate's call, whose own thread frees them. RuntimeError, and no request,
        if the starter thread cannot start or the lost slots (``_lose``) leave no room."""
        slots = self._fit(claim, slots)
        request = (slots, start, future, grant)
        with self._lock:  # made whole or not at all, so no thread sees a request that is refused
            if slots > self._record["cpus"] - self._lost:
                raise self._unconfirmed()
            try:
                claim.waiting.append(request)
                if claim not in self._claims:
                    self._claims.append(claim)
                if self._starter is None:
                    self._starter = self._thread(self._start_requests, "kintsugi-budget")
                self._changed.notify_all()
            except BaseException:  # an interrupt as well; the lock is held and nothing has it yet
                with contextlib.suppress(ValueError):
                    claim.waiting.remove(request)
                if not claim.waiting and claim in self._claims:
                    self._claims.remove(claim)
                raise

    def _unrequest(self, grant):
        """After the submission of a gate's call raised, whatever raised, decide under the
        lock whether the call is made. Its request is taken out of the line if it is there.
        Then it is not made, and neither is one that never entered the line (True). If the
        starter has taken it already (``grant.taken``), the call is made and follows its
        course like any other (False)."""
        claim = grant.claim
        with self._lock:
            requests = [found for found in claim.waiting if found[3] is grant]
            if requests:
                claim.waiting.remove(requests[0])
                if not claim.waiting and claim in self._claims:
                    self._claims.remove(claim)
            made = grant.taken
        del requests  # let go of outside the lock
        return not made

    def _release(self, claim, slots):
        with self._lock:
            claim.held -= slots
            self._used -= slots
        self._look()

    def _look(self):
        """After slots or requests changed, lend what is spare, then have the starter and
        whoever waits look again. A failure to lend costs the lending alone. Slots still
        come back and outcomes are still published."""
        with self._lock:
            with contextlib.suppress(Exception):
                self._lend()
        self._grant()

    def _drop(self, grant, quarantined=False):
        """Under the lock, take the slots of ``grant`` and the helper processes it was lent
        off its claim, once. The processes stop being counted; the slots are free, or
        with ``quarantined`` stay charged to the budget. Returns how many slots and, of a
        quarantined grant, its cell. The worker may still read it, so no other call gets it
        meanwhile."""
        if not grant.held:
            return 0, None
        grant.held = False
        slots, lent, grant.lent = grant.slots, grant.lent, 0
        grant.claim.held -= slots + lent  # the accounting first, because nothing below can undo it
        # Its helper processes end with its worker (``helpers._end_with_owner``), and one
        # that still computes holds its own spare slot until it has ended.
        self._helpers -= lent
        if quarantined:
            self._quarantined += slots
        else:
            self._used -= slots
        cell, grant.cell = grant.cell, None
        if cell is not None:
            with contextlib.suppress(ValueError):
                self._borrowers.remove(grant)
            try:
                self._lent.write(cell, 0)
            except (OSError, ValueError):
                return slots, None  # a cell that cannot be cleared is given to no other call
            if not quarantined:
                self._cells.append(cell)
                cell = None
        return slots, cell

    def _free(self, grant):
        """Free every slot ``grant`` holds; once, whoever asks, and not if they are
        quarantined."""
        with self._lock:
            self._drop(grant)
        self._look()

    def _quarantine(self, grant):
        """Keep the slots of ``grant`` charged though its call has ended, because something it
        started may still run on them. They leave its claim, so its gate does not wait for
        them. Returns what ``_watched`` has freed, or given up for lost."""
        with self._lock:
            kept = self._drop(grant, quarantined=True)
        self._grant()
        return kept

    def _watched(self, kept, gone):
        """Have the quarantined slots ``kept`` watched on a thread of their own (``_watch``),
        so that nothing the call's outcome sets off, such as a callback that waits for
        these very slots, can keep them from being freed or lost. Without ``gone``, or with
        no thread to be had, nothing will confirm them free, so they are lost at once."""
        if gone is not None:
            with contextlib.suppress(Exception):
                self._thread(self._watch, "kintsugi-budget-quarantine", kept, gone)
                return
        self._lose(kept[0])

    def _watch(self, kept, gone):
        """Free the quarantined slots ``kept`` once ``gone()``, asked every
        ``QUARANTINE_POLL_S``, says that nothing of the call still runs. If it raises,
        whatever it raises, or after ``QUARANTINE_S``, nothing has confirmed it and the slots
        are lost, once."""
        deadline, confirmed = time.monotonic() + QUARANTINE_S, False
        while not confirmed and time.monotonic() < deadline:
            try:
                confirmed = bool(gone())
            except BaseException:  # it cannot be asked, which counts as never saying yes
                break
            if not confirmed:
                time.sleep(QUARANTINE_POLL_S)
        if not confirmed:
            self._lose(kept[0])
            return
        slots, cell = kept
        with self._lock:
            self._quarantined -= slots
            self._used -= slots
            if cell is not None:
                self._cells.append(cell)
        self._look()

    def _lose(self, slots):
        """Count ``slots`` quarantined slots as never coming back, and fail the waiting
        requests they leave no room for, which would wait for ever."""
        with self._lock:
            self._lost += slots
            room, stranded = self._record["cpus"] - self._lost, []
            for claim in list(self._claims):
                for request in [found for found in claim.waiting if found[0] > room]:
                    claim.waiting.remove(request)
                    stranded.append((claim, *request))
                if not claim.waiting:
                    self._claims.remove(claim)
            error = self._unconfirmed()
        self._fail(stranded, error)
        self._grant()

    def _unconfirmed(self):
        return RuntimeError(
            f"{self._lost} CPU slots stay held for calls whose end could not be confirmed"
        )

    def _fail(self, requests, error):
        """Fail ``requests``, ``(claim, slots, start, future, grant)`` that were not started.
        A gate's fails on its call's own thread, a ``slots`` block's in the thread that waits."""
        for claim, _, start, _, grant in requests:
            if grant is not None:
                grant.tell(None, None, error)
            else:
                claim.error = error
                with contextlib.suppress(Exception):
                    start()

    def _undo(self, claim, start, grant, error):
        """After ``start()`` raised, a gate's call fails on its own thread, which gives its
        slots back, and a ``slots`` block gives back all it was given and is told why."""
        if grant is not None:
            grant.tell(None, None, error)
            return
        self._release(claim, claim.held)
        claim.error = error
        with contextlib.suppress(Exception):
            start()

    def _withdraw(self, claim, dropped=None):
        """Drop the requests of ``claim`` that have not started. ``(future, grant)`` of those
        of a gate are put in ``dropped``, the caller's list, before the line is detached, so
        whatever interrupts this thread after that, the caller has them. The requests are
        let go of here, outside the lock and before the caller cancels anything, because a
        request holds what its caller submitted, and a finalizer of that may ask the budget."""
        with self._lock:
            if dropped is not None:
                dropped.extend((found[2], found[3]) for found in claim.waiting)
            requests = list(claim.waiting)  # kept past the lock, so none is let go of under it
            claim.waiting.clear()
            if claim in self._claims:
                self._claims.remove(claim)
        try:
            self._look()  # first, so what waited behind them may start before they are let go of
        finally:
            del requests

    def _lending(self, claim, on):
        on = bool(on)  # the caller's value, read before the lock is taken
        with self._lock:
            claim.lending = on
            self._lend()

    def _lend(self):
        """Under the lock, publish the spare slots, then lend each helper process memory has
        room for to the running call that holds the fewest (the earliest started of equals),
        up to its ``most`` and its gate's limit.

        Only calls of a gate that lends and has nothing waiting are lent any, and none is
        lent while a request could start, because queued work comes first. At most
        ``PROCESSES_PER_CPU`` are lent for each spare slot, and a call no more than there
        are spare slots for them to compute on. A process is counted before the call's
        worker is told of it, and until its call ends. A request that arrives later takes a
        spare slot at once if memory has room for its worker, else waits for a call to end.
        """
        self._tell()
        if not self._borrowers or self._ready():
            return
        cpus = self._record["cpus"]
        spare = max(0, cpus - self._used)
        while (
            self._helpers < PROCESSES_PER_CPU * spare
            and self._used + self._helpers < self._processes
        ):
            open_ = [
                grant
                for grant in self._borrowers
                if grant.claim.lending
                and not grant.claim.waiting
                and grant.lent < min(grant.most, spare)
                # A limit below the budget's CPUs caps a gate's processes, and so its CPUs;
                # a limit that is not leaves both to the budget.
                and (
                    grant.claim.limit is None
                    or grant.claim.limit >= cpus
                    or grant.claim.held < grant.claim.limit
                )
            ]
            if not open_:
                return
            grant = min(open_, key=lambda found: found.slots + found.lent)
            before = grant.lent, grant.claim.held, self._helpers
            after = grant.lent + 1, grant.claim.held + 1, self._helpers + 1  # nothing changed yet
            try:
                grant.lent, grant.claim.held, self._helpers = after
            except BaseException:  # all three or none
                grant.lent, grant.claim.held, self._helpers = before
                raise
            try:
                self._lent.write(grant.cell, grant.lent)
            except (OSError, ValueError):
                # The worker may or may not see the process. It stays counted for the call
                # until it ends, and the call is lent no more.
                grant.most = grant.lent

    def _tell(self):
        """Under the lock, publish how many CPU slots are spare, which is the budget's less
        those its calls hold themselves, the quarantined ones among them. Helper processes
        take the slots below that number (``Spare``). A number that cannot be raised stays,
        and fewer slots are spare than could be. OSError if it cannot be lowered, because
        helpers would go on taking slots that have stopped being spare. After a write that
        failed the number is written again at the next change, and until then counts as one to
        be lowered."""
        if self._lent is None:  # no call could be lent anything yet, so no helper reads it
            return
        spare = max(0, self._record["cpus"] - self._used)
        if spare == self._told:
            return
        try:
            self._lent.write(_Lent.SPARE, spare)
        except (OSError, ValueError):
            lowered = self._told is None or spare < self._told
            self._told = None  # what the cell holds is not known
            if lowered:
                raise
            return
        self._told = spare

    def _idle(self, claim):
        """Wait until ``claim`` holds no slot."""
        with self._lock:
            self._changed.wait_for(lambda: claim.held == 0)

    def _ready(self):
        """Under the lock, the waiting claims whose own limit allows their next request."""
        return [
            claim
            for claim in self._claims
            if claim.limit is None or claim.held + claim.waiting[0][0] <= claim.limit
        ]

    def _next(self):
        """Under the lock, take the slots of the next request and return it, ``(claim, slots,
        start, future, grant)``.

        While the first request in line does not fit, nothing behind it starts. If anything
        raises, the request is back in the line and nothing is charged for it.
        """
        ready = self._ready()
        if not ready:
            return None
        claim = min(ready, key=lambda found: (found.held, found.served))
        request = claim.waiting[0]
        slots, start, future, grant = request
        if self._used + slots > self._record["cpus"]:
            return None
        if self._used + self._helpers + slots > self._processes:
            return None  # memory, where the helper processes lent leave its workers no room yet
        taken = claim, slots, start, future, grant
        before = claim.held, claim.served, self._used, self._grants
        celled = grant is not None and grant.cell is not None
        try:
            if grant is not None and grant.most and fcntl is not None:
                self._borrow(grant)  # before anything is charged
            claim.waiting.popleft()
            if not claim.waiting:
                self._claims.remove(claim)
            self._grants += 1
            claim.served = self._grants
            claim.held += slots
            self._used += slots
            if claim.spare and not self._ready():
                room = self._processes - self._used - self._helpers
                spare = max(0, min(claim.spare, self._record["cpus"] - self._used, room))
                claim.held += spare
                self._used += spare
            self._tell()  # before it starts, because the slots it takes stop being spare
            if grant is not None:
                if grant.cell is not None:
                    self._borrowers.append(grant)
                grant.held = grant.taken = True
        except BaseException:
            claim.held, claim.served, self._used, self._grants = before
            if grant is not None:
                grant.held = grant.taken = False
                with contextlib.suppress(ValueError):
                    self._borrowers.remove(grant)
                if grant.cell is not None and not celled:  # its cell goes back too
                    self._cells.append(grant.cell)
                    grant.cell = None
            if request not in claim.waiting:
                claim.waiting.appendleft(request)
            if claim not in self._claims:
                self._claims.append(claim)
            raise
        return taken

    def _borrow(self, grant):
        """Under the lock, give ``grant`` a cell, set to 0, that its worker reads what it is
        lent from. Without one (no descriptor left, a write that fails) it is lent nothing."""
        if grant.cell is not None:  # from an admission that was taken back
            return
        try:
            if self._lent is None:
                self._lent = _Lent()
                self._cells = list(range(self._record["cpus"]))[::-1]  # a live call holds a slot
            if self._cells:
                self._lent.write(self._cells[-1], 0)
                grant.cell = self._cells.pop()
        except (OSError, ValueError):
            grant.cell = None

    def _grant(self):
        """Have the starter thread, and whoever waits for a claim, look again. It never
        raises, because giving slots back must not fail for want of a thread."""
        with self._lock:
            if self._claims and self._starter is None:
                with contextlib.suppress(Exception):  # the next request tries again
                    self._starter = self._thread(self._start_requests, "kintsugi-budget")
            self._changed.notify_all()

    @staticmethod
    def _thread(target, name, *arguments):
        thread = threading.Thread(target=target, name=name, args=arguments, daemon=True)
        thread.start()
        return thread

    def _start_requests(self):
        """Start each request when it fits, until none waits.

        Requests start on this thread only. A pool runs a future's callbacks under its own
        lock when a worker dies, so a callback that submitted to a pool could wait forever.
        Nothing a caller sees is published here. A request that fails is failed by its own
        thread. If the line of requests itself cannot be read, every waiting request fails
        with that error, and the next one made gets a starter of its own.
        """
        try:
            while True:
                failed = None
                with self._lock:
                    try:
                        request = self._next()
                        while request is None:
                            with contextlib.suppress(Exception):
                                self._lend()  # nothing can start, so the free slots are spare
                            if not self._claims:
                                self._starter = None
                                self._changed.notify_all()
                                return
                            self._changed.wait()
                            request = self._next()
                    except BaseException as error:  # nothing is charged for what waits
                        failed = [
                            (claim, *found) for claim in self._claims for found in claim.waiting
                        ], error
                        for claim in self._claims:
                            claim.waiting.clear()
                        self._claims.clear()
                        self._starter = None
                        self._changed.notify_all()
                if failed is not None:
                    self._fail(*failed)
                    del failed  # the requests are let go of here, outside the lock
                    return
                claim, slots, start, future, grant = request
                try:
                    start()
                except BaseException as error:  # this request fails; the others still start
                    self._undo(claim, start, grant, error)
                # Let go of it, outside the lock, before the wait for the next. By the time
                # one fits this call may have ended, and nothing else holds what it was
                # submitted with.
                del request, claim, slots, start, future, grant
        finally:
            with self._lock:  # however this thread ends, the next request gets a starter
                if self._starter is threading.current_thread():
                    self._starter = None
                self._changed.notify_all()


def _refuse(future, error):
    """Fail ``future``, started or not, with ``error`` unless it has an outcome. One its
    caller cancelled while it waited is told to whoever waits for it instead."""
    if future.done() and not future.cancelled():
        return
    with contextlib.suppress(InvalidStateError, RuntimeError):
        if future.running() or future.set_running_or_notify_cancel():
            future.set_exception(error)


def _publish(future, done):
    """Give ``future`` the outcome of ``done``."""
    try:
        error = done.exception()
    except CancelledError as cancelled:
        error = cancelled
    with contextlib.suppress(InvalidStateError):
        if error is None:
            future.set_result(done.result())
        else:
            future.set_exception(error)


class Gate:
    """Calls that start when the budget has slots for them.

    ``pool`` is an executor, or a function that makes one. With a function every call gets
    an executor, and so a worker process, of its own, closed before the call's slots are
    free. Live workers never outnumber the slots, each returns its memory when its call
    ends, and one that dies fails its own call only.

    ``submit`` takes the place of an executor's. It returns a future at once, starts the call
    when its slots are free and frees them when the call has ended. Leaving the block cancels
    the calls that have not started and, if the gate makes the executors, waits for the
    running ones.

    Every call has a thread of its own from the moment it is submitted (no call is made
    without it). It waits for the call's end, closes its executor, settles its slots, then
    publishes the outcome. So the end of a call needs no thread when it is due, nothing a
    caller sees is published on the thread that starts requests or on an executor's, and a
    callback that waits holds up its own call alone. Slots a call leaves quarantined are
    watched on another thread, started before the outcome is published; if none can start
    they are lost.

    The calls that have not started are withdrawn (``withdraw``, leaving the block) by the
    thread that withdraws them, one after the other. The callbacks of a withdrawn call run
    on that thread; they must not block on what that thread holds or on another call of the
    gate.

    A call submitted with ``most`` may be lent helper processes while it runs, once ``lend``
    has said so; they are counted until its executor has closed.

    An executor the gate makes may have a method ``left()``, called once it has closed or
    failed to. It returns None if nothing the call started still runs, else a function that
    says, each time it is asked, whether nothing does. The call's slots stay charged to the
    budget until it says so (``Budget.quarantined``); its outcome is published and the gate
    does not wait for them. A call whose executor fails to close fails, with its own error if
    it had one, else with that of the close. Unless the executor's ``left`` then confirms that
    its worker has ended, nothing does, and the call's slots are not given out again.
    """

    def __init__(self, budget, pool, limit=None):
        self._budget = budget
        self._pool = pool
        self._own = callable(pool)
        self._claim = _Claim(cap(limit))  # checked here, as a gate may be made without ``gate``

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.withdraw()
        if self._own:
            self._budget._idle(self._claim)
        return False

    def withdraw(self):
        """Cancel the calls that have not started, on this thread and in their order.
        Whatever interrupts this thread once they are recorded, an interrupt included, each
        call that left the line is still cancelled, whoever waits for it told and its own
        thread ended; what interrupted is raised after that."""
        dropped, first = [], None
        try:
            self._budget._withdraw(self._claim, dropped)
        finally:
            for future, grant in dropped:
                made = True
                try:
                    # Out of the line already, or taken out here if an interrupt left it
                    # there. If the starter has it meanwhile, it is made.
                    made = not self._budget._unrequest(grant)
                    if not made:
                        try:
                            future.cancel()
                        finally:  # though a callback of the caller's raised
                            if future.cancel():
                                future.set_running_or_notify_cancel()  # tells who waits
                except BaseException as error:  # the other calls first
                    if first is None:
                        first = error
                finally:
                    if not made:
                        grant.tell(None, None, None)  # its own thread has nothing to end
            if first is not None:
                raise first

    def lend(self, on=True):
        """Let the budget lend the running calls of this gate helper processes (``submit``'s
        ``most``), or with ``on`` false stop it lending them more. Turn it on when everything
        is submitted. A helper process is not taken back before its call ends, so a call
        submitted later takes a slot those helpers computed on, and waits for a call to end
        where memory or the gate's limit has no room for its worker."""
        self._budget._lending(self._claim, on)

    def submit(self, function, *args, slots=1, most=0):
        """Run ``function(*args)`` while holding ``slots`` slots.

        ``most`` is the most helper processes the budget may lend the call while it runs
        (``lend``). The gate must make the executors. That of such a call is made by
        ``pool(lent)``, and its worker, started with ``Budget.pool_options(lent)``, reads what
        the call is lent with ``lent()``. ``lent`` is None for a call that cannot be told
        what it is lent, and it is lent nothing.
        """
        budget, claim, future = self._budget, self._claim, Future()
        if type(slots) is not int or slots < 1:
            raise ValueError("slots must be a positive integer")
        if type(most) is not int or most < 0:
            raise ValueError("most must be a non-negative integer")
        if most and not self._own:
            raise ValueError("only a gate that makes an executor for each call lends it slots")
        slots = budget._fit(claim, slots)
        grant = _Grant(claim, slots, most)

        ended, how = threading.Event(), []

        def tell(pool, inner, error):
            """How the call ended, for its own thread; the first to say so counts. ``inner``
            is the executor's future, None for a call that was not submitted to it. ``error``
            is why it did not start."""
            if not ended.is_set():
                how.append((pool, inner, error))
                ended.set()

        def complete():
            """The call's own thread. It waits for its end, closes its executor (behind a shared
            one, waits out a call nothing watches), settles its slots and has what the call
            left behind watched, then publishes, because whoever waits for the future may ask
            the budget for the slots at once."""
            ended.wait()
            pool, inner, error = how[0]
            how.clear()  # the executor's future keeps the callback that holds this list
            closing = gone = kept = None
            try:
                if not self._own:
                    if error is not None and inner is not None and not inner.cancel():
                        wait([inner])  # submitted all the same, and it has ended after this
                elif pool is not None:
                    try:
                        pool.__exit__(None, None, None)  # the worker has exited after this
                    except BaseException as failure:
                        closing = failure
                        if not hasattr(pool, "left"):  # nothing else confirms its end
                            raise
                    left = getattr(pool, "left", None)
                    gone = left() if left is not None else None
            except BaseException as failure:  # nothing confirms that it has ended
                closing, gone = (failure if closing is None else closing), None
                kept = budget._quarantine(grant)
            else:
                if gone is not None:
                    kept = budget._quarantine(grant)
            budget._free(grant)  # unless they are quarantined, or were never held
            if kept is not None and kept[0]:
                # Before anything is published, because a callback may wait for these very slots.
                budget._watched(kept, gone)
            try:
                if error is None and inner is not None and closing is not None:
                    # The call's own error is the one read; the close that failed comes second.
                    error = _error(inner)
                    error = closing if error is None else _chained(error, closing)
            finally:  # the slots are settled, and nothing above keeps the outcome back
                if error is not None:
                    _refuse(future, error)
                elif inner is not None:
                    _publish(future, inner)

        def start():
            pool = inner = None
            try:
                if not future.set_running_or_notify_cancel():
                    tell(None, None, None)  # cancelled while it waited, so its slots come back
                    return
                if not self._own:
                    pool = self._pool
                elif not grant.most:
                    pool = self._pool().__enter__()
                else:  # None without a cell, and the call is lent nothing
                    lent = None
                    if grant.cell is not None:
                        lent = functools.partial(budget._lent.read, grant.cell)
                    pool = self._pool(lent).__enter__()
                inner = pool.submit(function, *args)
                inner.add_done_callback(lambda done: tell(pool, done, None))
            except BaseException as error:  # a broken or closed pool, which the caller reads
                tell(pool, inner, error)

        grant.tell = tell
        try:
            # The call's thread comes first, because a call that cannot have one is not made.
            budget._thread(complete, "kintsugi-budget-call")
            budget._request(claim, slots, start, future, grant)
        except BaseException:
            # Refused, or interrupted at any point. One of two holds, decided under the lock.
            # Either the call is not made and its thread is told that nothing started, or the
            # starter has it, it is made and ends like any other call, and nothing is told here.
            if budget._unrequest(grant):
                tell(None, None, None)
            raise
        return future


def _chained(error, closing):
    """``error``, a call's own, with ``closing``, its executor's failure to close, as its
    context where it has none and takes one. An exception that takes no attribute keeps its
    own. The close failure is logged instead, and the outcome does not depend on it."""
    try:
        if error.__context__ is None:
            error.__context__ = closing
    except Exception:
        logging.getLogger(__name__).error(
            "the executor of a call that failed with %r did not close: %r", error, closing
        )
    return error


def _error(done):
    """The exception of the finished future ``done``, None if it has a result."""
    try:
        return done.exception()
    except CancelledError as cancelled:
        return cancelled
