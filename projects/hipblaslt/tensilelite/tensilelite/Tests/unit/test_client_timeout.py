# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""ClientTimeout bounds a single-GPU client run (ROCM-33651).

runClient holds the per-GPU client lock while the client runs, so a client that
never exits used to stall every pytest worker on that GPU until the CI job's own
limit (13 h in one Math CI run). With ClientTimeout set, the client is killed,
its run counts as failed, and the lock is released.
"""

import os
import signal
import sys
import textwrap
import time
from unittest.mock import MagicMock

import filelock
import pytest

import tensilelite.ClientWriter as cw

pytestmark = pytest.mark.unit

# Long enough that a client which is not killed makes the test fail on elapsed
# time, short enough that it does not hang the suite when the timeout is broken.
_HANG_SECONDS = 30


def _running(pid):
    """Whether pid is a live process; a zombie, or a process being reaped, counts as dead.

    A killed client passes through Z (zombie) and then X (being reaped) before its
    /proc entry disappears, and reading /proc/<pid>/stat while it is being reaped can
    raise ProcessLookupError. Treating only Z as dead made a successfully killed client
    look alive again right after the wait loop saw it as a zombie.
    """
    try:
        with open(f"/proc/{pid}/stat") as stat:
            state = stat.read().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return False
    return state not in ("Z", "X", "x")


def _setParameters(monkeypatch, timeout, lockPath=None):
    for key, value in {"CpuOnly": False, "ParallelGpuExecution": 1, "PinClocks": False,
                       "TimingInstrumentation": False, "MXScaleFormat": "",
                       "ClientExecutionLockPath": lockPath, "ClientTimeout": timeout}.items():
        monkeypatch.setitem(cw.globalParameters, key, value)


@pytest.mark.skipif(not os.path.isdir("/proc"), reason="reads process state from /proc")
def test_hung_client_is_killed_and_its_run_fails(tmp_path, monkeypatch):
    """The client is a grandchild (runClient -> run.sh -> client), so killing run.sh alone is not enough."""
    pidFile = tmp_path / "client.pid"
    client = tmp_path / "hung_client.py"
    client.write_text(textwrap.dedent(f"""
        import os, time
        open({str(pidFile)!r}, "w").write(str(os.getpid()))
        time.sleep({_HANG_SECONDS})
        """))
    monkeypatch.setattr(cw, "getClientExecutablePath", lambda: f"{sys.executable} {client}")
    lockPath = str(tmp_path / "client.lock")
    _setParameters(monkeypatch, timeout=2, lockPath=lockPath)
    ini = tmp_path / "ClientParameters.ini"
    ini.write_text(f"results-file={tmp_path / 'results.csv'}\n")

    start = time.monotonic()
    rc = cw.runClient(None, True, False, "c++", "cc", tmp_path, configPaths=[str(ini)])
    elapsed = time.monotonic() - start

    assert rc != 0
    assert elapsed < _HANG_SECONDS / 2
    pid = int(pidFile.read_text())
    deadline = time.monotonic() + 5
    while _running(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _running(pid), "the client outlived its timeout and still holds the GPU"
    # Another pytest worker on the same GPU can take the client lock.
    lock = filelock.FileLock(lockPath)
    lock.acquire(timeout=0)
    lock.release()


def _mockRunClient(tmp_path, monkeypatch, communicate):
    proc = MagicMock(pid=12345, returncode=0)
    proc.communicate.side_effect = communicate
    popen = MagicMock(return_value=proc)
    monkeypatch.setattr(cw.subprocess, "Popen", popen)
    monkeypatch.setattr(cw, "writeRunScript", lambda *args: str(tmp_path / "run.sh"))
    return lambda: cw.runClient(None, True, False, "c++", "cc", tmp_path, configPaths=["A.ini"]), popen, proc


def test_no_timeout_by_default_keeps_the_client_in_our_session(tmp_path, monkeypatch):
    """ClientTimeout=0 leaves the launch as it was: no deadline, and a terminal Ctrl-C still reaches the client."""
    _setParameters(monkeypatch, timeout=0)
    run, popen, proc = _mockRunClient(tmp_path, monkeypatch, lambda timeout=None: (None, None))

    assert run() == 0
    assert popen.call_args.kwargs["start_new_session"] is False
    proc.communicate.assert_called_once_with(timeout=None)


def test_timeout_fails_even_if_run_sh_exits_zero_before_the_kill(tmp_path, monkeypatch):
    _setParameters(monkeypatch, timeout=60)

    def timesOut(timeout=None):
        raise cw.subprocess.TimeoutExpired("run.sh", timeout)

    run, _, proc = _mockRunClient(tmp_path, monkeypatch, timesOut)
    monkeypatch.setattr(cw.os, "killpg", lambda pgid, sig: None)

    assert run() != 0
    assert proc.returncode == 0


def test_windows_kill_takes_the_whole_process_tree(monkeypatch):
    """Windows has no process groups here, so the kill must name the tree, not only run.bat."""
    commands = []
    monkeypatch.setattr(cw.subprocess, "run", lambda args, **kwargs: commands.append(args))
    monkeypatch.setattr(cw.os, "name", "nt")
    proc = MagicMock(pid=4321)

    cw._killClientProcessGroup(proc)

    assert commands == [["taskkill", "/F", "/T", "/PID", "4321"]]
    proc.kill.assert_not_called()
    proc.wait.assert_called_once()


def test_interrupt_under_timeout_kills_the_client_group(tmp_path, monkeypatch):
    """In its own session the client misses a terminal Ctrl-C, so runClient kills the group before re-raising."""
    _setParameters(monkeypatch, timeout=60)

    def interrupted(timeout=None):
        raise KeyboardInterrupt

    run, popen, proc = _mockRunClient(tmp_path, monkeypatch, interrupted)
    killed = []
    monkeypatch.setattr(cw.os, "killpg", lambda pgid, sig: killed.append((pgid, sig)))

    with pytest.raises(KeyboardInterrupt):
        run()
    assert popen.call_args.kwargs["start_new_session"] is True
    assert killed == [(proc.pid, signal.SIGKILL)]
    proc.wait.assert_called_once()
