# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A pool of probe processes that is stopped while a probe's result is on its way.

The executor's thread reads each result from a pipe whose writing end the parent holds as well
as the probe processes. A process that is killed in the middle of a message leaves that thread
reading for the rest of it for as long as any process holds that end, and the pool's stop waits
for the thread. Real probe processes, no generator. CPU only."""

import contextlib
import os
import signal
import threading
import types
from multiprocessing import connection

import pytest
from kintsugi.advisor.jobs import Cancelled
from kintsugi.advisor.zeroshot import discovery

from .test_discovery import PATIENCE, gone, until

LARGE = 1 << 24  # bytes of a probe's value, many times what the result pipe holds

pytestmark = pytest.mark.skipif(
    not hasattr(os, "killpg") or not hasattr(os, "waitid"),
    reason="needs POSIX pipes, signals and process groups",
)


@pytest.fixture
def pool(monkeypatch):
    """``discovery`` with a pool that reads its results late (``Slow``) and reports often.
    Yields what a test sets and sees of it. When the test has ended, whatever of the pool
    still waits is let go, at any point it has reached, so a failing test ends."""
    seen = types.SimpleNamespace(
        arriving=threading.Event(),  # a result is in the pipe as far as fits; its sender writes
        over=threading.Event(),  # the test has ended
        made=[],  # (pool, its processes)
        asked=0,  # the probes submitted; each of these tests' probes starts a process
        processes=[],  # the pool's processes when the result arrived
        senders=lambda processes: processes,  # of them, those the result comes from
        thread=None,  # the enumeration
        error=None,  # what ended it
    )

    def let_go():
        seen.over.set()
        for probes, processes in seen.made:
            for process in list(processes.values()):
                process.kill()
            with contextlib.suppress(AttributeError, OSError):
                probes.pool._result_queue._writer.close()

    class Slow(discovery.Probes):
        """A pool whose executor reads a result only once the process that sends it is gone.
        Until then the pipe holds what fits of the message and the process writes the rest."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            reader, processes = self.pool._result_queue._reader, self.pool._processes
            seen.made.append((self, processes))
            recv = reader.recv

            def late():
                # The executor lists a process only once its start has returned, so wait for all.
                until(lambda: seen.over.is_set() or len(processes) == seen.asked)
                seen.processes[:] = processes.values()
                sentinels = [process.sentinel for process in seen.senders(seen.processes)]
                seen.arriving.set()
                while not seen.over.is_set() and not connection.wait(sentinels, 0.05):
                    pass
                if seen.over.is_set():
                    let_go()
                return recv()

            reader.recv = late

        def submit(self, function, *args):
            seen.asked += 1
            return super().submit(function, *args)

    def run(enumeration):
        def body():
            try:
                enumeration()
            except BaseException as error:  # noqa: BLE001 - the test inspects it
                seen.error = error

        seen.thread = threading.Thread(target=body, daemon=True)
        seen.thread.start()
        seen.thread.join(PATIENCE)

    seen.run = run
    monkeypatch.setattr(discovery, "Probes", Slow)
    monkeypatch.setattr(discovery, "WAIT_NOTICE_S", 0.05)
    yield seen
    let_go()
    if seen.thread is not None:
        seen.thread.join(PATIENCE)
        assert not seen.thread.is_alive(), "the pool could not be let go"


@pytest.mark.parametrize("killer", ("the stop", "another"))
def test_a_pool_stopped_while_a_result_is_on_its_way_comes_back(pool, killer):
    """A cancelled job stops the pool while a probe process is still writing its result, or
    after something else has killed the process in the middle of it, as the kernel does to
    one that runs out of memory."""

    def killed(processes):  # and collected before the job is cancelled, so the stop finds it dead
        for process in processes:
            process.kill()
            process.join(PATIENCE)
            assert process.exitcode is not None
        return processes

    def cancelled(done, total):
        if pool.arriving.is_set() or pool.over.is_set():
            raise Cancelled("the job was cancelled")

    if killer == "another":
        pool.senders = killed
    # The probe is ``bytes``, so its value is that many bytes.
    pool.run(lambda: discovery.each(1, bytes, [(LARGE,)], tick=cancelled))
    assert not pool.thread.is_alive(), "the stopped pool did not come back"
    assert isinstance(pool.error, Cancelled), pool.error
    assert len(pool.processes) == 1 and gone({process.pid for process in pool.processes})


def test_a_stopped_pool_ends_a_process_that_the_kill_of_its_group_does_not_reach(pool, monkeypatch):
    """Two probe processes. One is writing its result. The kill of its group does not reach
    the other, as it does not reach a process that has not made its group yet, and a request
    to end does not end it, because it is stopped, as one that ignores the request goes on.
    While it lives it holds the pipe's writing end, and the executor reads on."""
    unreached, killpg = set(), os.killpg

    def stopped(process):
        options = os.WSTOPPED | os.WNOHANG | os.WNOWAIT  # looks, and takes nothing
        return os.waitid(os.P_PID, process.pid, options) is not None

    def senders(processes):
        until(lambda: pool.over.is_set() or any(map(stopped, processes)))
        unreached.update(process.pid for process in processes if stopped(process))
        return [process for process in processes if process.pid not in unreached]

    def no_group(pid, signum):
        if pid in unreached:
            raise ProcessLookupError(pid)
        return killpg(pid, signum)

    def enumeration():
        with discovery.Probes(2) as probes:
            probes.submit(signal.raise_signal, signal.SIGSTOP)  # this probe stops its process
            probes.submit(bytes, LARGE)
            until(lambda: pool.arriving.is_set() or pool.over.is_set())
            raise Cancelled("the job was cancelled")

    monkeypatch.setattr(os, "killpg", no_group)
    pool.senders = senders
    pool.run(enumeration)
    assert not pool.thread.is_alive(), "the stopped pool did not come back"
    assert isinstance(pool.error, Cancelled), pool.error
    assert len(unreached) == 1 and len(pool.processes) == 2
    assert gone({process.pid for process in pool.processes})
