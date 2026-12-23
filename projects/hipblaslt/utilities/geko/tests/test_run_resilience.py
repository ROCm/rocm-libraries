# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests for the run-resilience mechanisms: stall detection, graceful stop, shape
retirement, and the consecutive-failure abort."""

import inspect
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import joblib
import pytest

from geko.concurrency.runner import Runner, Worker
from geko.concurrency.utils import (
    DEFAULT_STALL_TIMEOUT,
    STALL_TIMEOUT_ENV,
    DeviceActivityTracker,
    MonitoredResult,
    bind_stop_event,
    current_stop_event,
    resolve_stall_timeout,
    run_monitored,
    stale_devices,
    wait_process_or_stop,
)
from geko.optim import run as optim_run
from geko.optim.utils import (
    list_optimization_configs,
    record_shape_failure,
    shape_failure_count,
)


def _sleeper(seconds: float) -> subprocess.Popen:
    """A child that lives for `seconds` and never writes to any log."""
    return subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({seconds})"])


class TestStallDetection:
    def test_returns_false_when_process_exits_normally(self):
        proc = _sleeper(0.5)
        stalled = wait_process_or_stop(
            proc, threading.Event(), "cfg", poll_interval=0.05, stall_timeout=0
        )
        assert stalled is False
        assert proc.poll() == 0

    def test_kills_worker_whose_log_stops_advancing(self, tmp_path):
        log = tmp_path / "worker-tensilelite.log"
        log.write_text("start\n")
        proc = _sleeper(60)
        t0 = time.monotonic()
        stalled = wait_process_or_stop(
            proc, threading.Event(), "cfg",
            poll_interval=0.05, terminate_timeout=5,
            progress_path=log, stall_timeout=0.4,
        )
        assert stalled is True, "a worker with a frozen log should be reported stalled"
        assert proc.poll() is not None, "the stalled worker must be torn down"
        assert time.monotonic() - t0 < 20

    def test_advancing_log_is_not_killed(self, tmp_path):
        """A slow-but-alive worker must survive: the check is progress, not total time."""
        log = tmp_path / "worker-tensilelite.log"
        log.write_text("start\n")
        proc = _sleeper(2.0)
        stop = threading.Event()

        def touch():
            while not stop.is_set() and proc.poll() is None:
                log.write_text(f"progress {time.time()}\n")
                time.sleep(0.02)

        t = threading.Thread(target=touch, daemon=True); t.start()
        try:
            stalled = wait_process_or_stop(
                proc, threading.Event(), "cfg",
                poll_interval=0.02, progress_path=log, stall_timeout=1.0,
            )
        finally:
            stop.set(); t.join(timeout=2)
        assert stalled is False, "a worker still writing to its log must not be killed"
        assert proc.poll() == 0

    def test_stall_timeout_zero_disables_the_check(self, tmp_path):
        log = tmp_path / "worker-tensilelite.log"
        log.write_text("start\n")
        proc = _sleeper(0.6)
        stalled = wait_process_or_stop(
            proc, threading.Event(), "cfg",
            poll_interval=0.05, progress_path=log, stall_timeout=0,
        )
        assert stalled is False
        assert proc.poll() == 0

    def test_stop_event_terminates_and_is_not_reported_as_stall(self):
        proc = _sleeper(60)
        stop = threading.Event(); stop.set()
        stalled = wait_process_or_stop(
            proc, stop, "cfg", poll_interval=0.05, terminate_timeout=5
        )
        assert stalled is False, "an explicit stop is not a stall"
        assert proc.poll() is not None

    def test_frozen_log_not_killed_while_device_sibling_is_active(self, tmp_path):
        """A worker queued behind a sibling holding the GPU lock must survive:
        its own log is frozen, but another worker on the same device is still
        making progress, so this is contention, not a stall."""
        log = tmp_path / "worker-tensilelite.log"
        log.write_text("start\n")
        proc = _sleeper(1.5)
        tracker = DeviceActivityTracker()
        stop = threading.Event()

        def sibling_activity():
            while not stop.is_set() and proc.poll() is None:
                tracker.touch("dev0")
                time.sleep(0.05)

        t = threading.Thread(target=sibling_activity, daemon=True); t.start()
        try:
            stalled = wait_process_or_stop(
                proc, threading.Event(), "cfg",
                poll_interval=0.05, progress_path=log, stall_timeout=0.5,
                device_activity=tracker, device="dev0",
            )
        finally:
            stop.set(); t.join(timeout=2)
        assert stalled is False, "sibling activity on the same device must suppress the kill"
        assert proc.poll() == 0
        assert not stale_devices.is_stale("dev0"), "a device that is still making progress is healthy"

    def test_frozen_log_killed_when_device_also_idle(self, tmp_path):
        """If nothing on the device has progressed either, this is a real stall."""
        log = tmp_path / "worker-tensilelite.log"
        log.write_text("start\n")
        proc = _sleeper(60)
        tracker = DeviceActivityTracker()
        stalled = wait_process_or_stop(
            proc, threading.Event(), "cfg",
            poll_interval=0.05, terminate_timeout=5,
            progress_path=log, stall_timeout=0.4,
            device_activity=tracker, device="dev0",
        )
        assert stalled is True, "no sibling activity means the stall is genuine"
        assert proc.poll() is not None
        assert not stale_devices.is_stale("dev0"), "one stall is not proof of a wedged GPU"


def _script(body: str) -> list[str]:
    """Command line for a Python child running `body`, with unbuffered output."""
    return [sys.executable, "-u", "-c", body]


def _is_gone(pid: int) -> bool:
    """True once `pid` has exited (a not-yet-reaped zombie counts as gone)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return True


class TestRunMonitored:
    """run_monitored is the one launcher every hipblaslt-bench call goes through."""

    def test_completed_process_reports_ok_and_log_holds_its_output(self, tmp_path):
        log = tmp_path / "job.out"
        result = run_monitored(_script("print('done')"), log, stall_timeout=30, stop_event=threading.Event())
        assert result == MonitoredResult(returncode=0, stalled=False, stopped=False)
        assert result.ok
        assert log.read_text() == "done\n"

    def test_failing_process_is_not_ok_and_not_a_stall(self, tmp_path):
        result = run_monitored(
            _script("import sys; print('boom'); sys.exit(3)"),
            tmp_path / "job.out", stall_timeout=30, stop_event=threading.Event(),
        )
        assert (result.returncode, result.stalled, result.stopped) == (3, False, False)
        assert not result.ok

    def test_silent_process_is_killed_at_the_stall_timeout(self, tmp_path):
        """Also covers a process that never writes anything, such as a hang at startup."""
        t0 = time.monotonic()
        result = run_monitored(
            _script("import time; time.sleep(120)"),
            tmp_path / "job.out", stall_timeout=0.5, stop_event=threading.Event(),
            poll_interval=0.05, terminate_timeout=5,
        )
        assert result.stalled is True and result.stopped is False
        assert not result.ok
        assert time.monotonic() - t0 < 30

    def test_process_that_goes_quiet_after_some_output_is_killed(self, tmp_path):
        log = tmp_path / "job.out"
        result = run_monitored(
            _script("import time; print('row 1'); time.sleep(120)"),
            log, stall_timeout=0.5, stop_event=threading.Event(),
            poll_interval=0.05, terminate_timeout=5,
        )
        assert result.stalled is True
        assert log.read_text() == "row 1\n", "output written before the hang must be kept"

    def test_slow_process_that_keeps_writing_outlives_the_stall_timeout(self, tmp_path):
        """Total runtime is 4x the stall timeout: only silence counts, not duration."""
        body = "import time\nfor i in range(20):\n    print(i)\n    time.sleep(0.1)\n"
        result = run_monitored(
            _script(body), tmp_path / "job.out", stall_timeout=0.5,
            stop_event=threading.Event(), poll_interval=0.02,
        )
        assert result.ok, "a process that keeps writing to its log must not be killed"

    def test_zero_stall_timeout_disables_the_check(self, tmp_path):
        result = run_monitored(
            _script("import time; time.sleep(1.0)"), tmp_path / "job.out",
            stall_timeout=0, stop_event=threading.Event(), poll_interval=0.05,
        )
        assert result.ok

    @pytest.mark.skipif(os.name == "nt", reason="process-group teardown is POSIX-specific here")
    def test_stall_kills_the_whole_process_tree(self, tmp_path):
        """A hung benchmark that spawned helpers must not leave them holding the GPU."""
        pid_file = tmp_path / "grandchild.pid"
        body = (
            "import subprocess, sys, time\n"
            "p = subprocess.Popen([sys.executable, '-c', "
            "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(120)'])\n"
            f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
            "time.sleep(120)\n"
        )
        result = run_monitored(
            _script(body), tmp_path / "job.out", stall_timeout=2.0,
            stop_event=threading.Event(), poll_interval=0.05, terminate_timeout=5,
        )
        assert result.stalled is True
        grandchild = int(pid_file.read_text())
        deadline = time.monotonic() + 10
        while not _is_gone(grandchild) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert _is_gone(grandchild), "the hung process's child must be killed with it"

    def test_stop_request_terminates_the_process_and_is_not_a_stall(self, tmp_path):
        stop = threading.Event()
        threading.Timer(0.3, stop.set).start()
        t0 = time.monotonic()
        result = run_monitored(
            _script("import time; time.sleep(120)"), tmp_path / "job.out",
            stall_timeout=60, stop_event=stop, poll_interval=0.05, terminate_timeout=5,
        )
        assert result.stopped is True and result.stalled is False
        assert not result.ok
        assert time.monotonic() - t0 < 30

    def test_nothing_is_started_once_a_stop_was_requested(self, tmp_path):
        stop = threading.Event(); stop.set()
        marker = tmp_path / "started"
        result = run_monitored(
            _script(f"open({str(marker)!r}, 'w').close()"), tmp_path / "job.out",
            stall_timeout=60, stop_event=stop,
        )
        assert result == MonitoredResult(returncode=None, stalled=False, stopped=True)
        assert not marker.exists()

    def test_picks_up_the_stop_event_of_the_current_worker(self, tmp_path):
        """Code called from a worker gets the runner's stop request without passing it along."""
        stop = threading.Event()
        threading.Timer(0.3, stop.set).start()
        with bind_stop_event(stop):
            assert current_stop_event() is stop
            result = run_monitored(
                _script("import time; time.sleep(120)"), tmp_path / "job.out",
                stall_timeout=60, poll_interval=0.05, terminate_timeout=5,
            )
        assert current_stop_event() is None
        assert result.stopped is True

    @pytest.mark.skipif(os.name == "nt", reason="sends SIGINT to the test process")
    def test_sigint_outside_a_worker_stops_the_process_and_exits_130(self, tmp_path):
        """Single-device runs have no Runner, so run_monitored handles the signal itself."""
        assert threading.current_thread() is threading.main_thread()
        handler_before = signal.getsignal(signal.SIGINT)
        pid_file = tmp_path / "child.pid"
        body = (
            "import os, time\n"
            f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
            "time.sleep(120)\n"
        )

        def interrupt_once_child_is_up():
            deadline = time.monotonic() + 30
            while not pid_file.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            time.sleep(0.2)
            os.kill(os.getpid(), signal.SIGINT)

        threading.Thread(target=interrupt_once_child_is_up, daemon=True).start()
        with pytest.raises(SystemExit) as exc:
            run_monitored(
                _script(body), tmp_path / "job.out",
                stall_timeout=60, poll_interval=0.05, terminate_timeout=5,
            )
        assert exc.value.code == 130
        assert signal.getsignal(signal.SIGINT) is handler_before, "signal handlers must be restored"
        assert _is_gone(int(pid_file.read_text())), "the subprocess must not outlive the interrupt"


_REPO_ROOT = Path(__file__).resolve().parents[1]

# A stand-in for a geko workflow: it starts one long-running subprocess, either
# directly (single-device benchmark) or through a Runner (everything else).
_WORKFLOW = """
import signal, sys
from pathlib import Path
import joblib
from geko.concurrency.runner import Runner, Worker
from geko.concurrency.utils import run_monitored

mode, hup, workdir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
# "ignore" is how a process started with nohup sees SIGHUP.
signal.signal(signal.SIGHUP, signal.SIG_IGN if hup == "ignore" else signal.SIG_DFL)

child = [sys.executable, "-c",
         "import os, sys, time; open(sys.argv[1], 'w').write(str(os.getpid())); time.sleep(120)",
         str(workdir / "child.pid")]

def launch():
    return run_monitored(child, workdir / "job.out", stall_timeout=0, poll_interval=0.05, terminate_timeout=5).ok

class _Job(Worker):
    def setup(self): pass
    def run(self): return launch()
    def teardown(self): pass

if mode == "runner":
    with joblib.parallel_config(backend="sequential"):
        runner = Runner(["job"], _Job, devices=[0])
    runner(workdir, silent=True)
else:
    launch()
"""


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="platform has no SIGHUP")
@pytest.mark.parametrize("mode", ["direct", "runner"])
class TestHangup:
    """Losing the terminal must not leave subprocesses behind on the GPUs."""

    @staticmethod
    def _start(tmp_path, mode, hup):
        env = {**os.environ, "PYTHONPATH": str(_REPO_ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
        workflow = subprocess.Popen(
            [sys.executable, "-c", _WORKFLOW, mode, hup, str(tmp_path)],
            env=env, stdout=open(tmp_path / "workflow.log", "w"), stderr=subprocess.STDOUT,
        )
        pid_file = tmp_path / "child.pid"
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and workflow.poll() is None:
            if pid_file.exists() and pid_file.read_text():
                return workflow, int(pid_file.read_text())
            time.sleep(0.05)
        workflow.kill()
        pytest.fail(f"workflow did not start its subprocess: {(tmp_path / 'workflow.log').read_text()}")

    @staticmethod
    def _cleanup(workflow, child_pid):
        if workflow.poll() is None:
            workflow.kill()
            workflow.wait(timeout=10)
        try:
            os.kill(child_pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    @staticmethod
    def _wait_gone(pid, timeout=10):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if _is_gone(pid):
                return True
            time.sleep(0.05)
        return False

    def test_hangup_stops_the_subprocess_and_exits_130(self, tmp_path, mode):
        workflow, child_pid = self._start(tmp_path, mode, "default")
        try:
            workflow.send_signal(signal.SIGHUP)
            assert workflow.wait(timeout=30) == 130, "a hangup must end the workflow like Ctrl-C does"
            assert self._wait_gone(child_pid), "the subprocess must not outlive the hangup"
        finally:
            self._cleanup(workflow, child_pid)

    def test_ignored_hangup_leaves_the_workflow_running(self, tmp_path, mode):
        """Started with nohup: the hangup is ignored and the work carries on."""
        workflow, child_pid = self._start(tmp_path, mode, "ignore")
        try:
            workflow.send_signal(signal.SIGHUP)
            time.sleep(1.0)
            assert workflow.poll() is None, "a workflow started with nohup must survive the hangup"
            assert not _is_gone(child_pid), "its subprocess must keep running"

            workflow.send_signal(signal.SIGTERM)
            assert workflow.wait(timeout=30) == 130, "it must still stop when asked to"
            assert self._wait_gone(child_pid)
        finally:
            self._cleanup(workflow, child_pid)


class TestResolveStallTimeout:
    def test_defaults_to_the_same_fifteen_minutes_as_tuning(self, monkeypatch):
        monkeypatch.delenv(STALL_TIMEOUT_ENV, raising=False)
        assert resolve_stall_timeout() == DEFAULT_STALL_TIMEOUT == 900.0
        tuning_default = inspect.signature(optim_run).parameters["stall_timeout"].default
        assert tuning_default == DEFAULT_STALL_TIMEOUT

    def test_environment_overrides_the_default(self, monkeypatch):
        monkeypatch.setenv(STALL_TIMEOUT_ENV, "120")
        assert resolve_stall_timeout() == 120.0
        monkeypatch.setenv(STALL_TIMEOUT_ENV, "0")
        assert resolve_stall_timeout() == 0.0, "0 disables stall detection"
        monkeypatch.setenv(STALL_TIMEOUT_ENV, "  ")
        assert resolve_stall_timeout() == DEFAULT_STALL_TIMEOUT

    def test_explicit_value_wins_over_the_environment(self, monkeypatch):
        monkeypatch.setenv(STALL_TIMEOUT_ENV, "120")
        assert resolve_stall_timeout(12) == 12.0

    @pytest.mark.parametrize("bad", ["soon", "-5", "nan"])
    def test_invalid_environment_value_is_an_error(self, monkeypatch, bad):
        monkeypatch.setenv(STALL_TIMEOUT_ENV, bad)
        with pytest.raises(ValueError, match=STALL_TIMEOUT_ENV):
            resolve_stall_timeout()

    def test_negative_explicit_value_is_an_error(self):
        with pytest.raises(ValueError, match="stall_timeout must be >= 0"):
            resolve_stall_timeout(-1)


class _MonitoredWorker(Worker):
    """Runs one subprocess per item; item "hang" never writes to its log."""

    workdir = None

    def setup(self):
        pass

    def run(self):
        body = "import time; time.sleep(120)" if self.item == "hang" else "print('ok')"
        return run_monitored(
            _script(body), type(self).workdir / f"{self.item}.out",
            stall_timeout=0.5, poll_interval=0.05, terminate_timeout=5,
        ).ok

    def teardown(self):
        pass


class _NestedRunnerWorker(Worker):
    """Starts a Runner from inside a worker, as pruning does for a single cluster."""

    workdir = None
    seen = {}

    def setup(self):
        pass

    def run(self):
        type(self).seen["outer"] = current_stop_event()
        inner = Runner(["inner"], _RecordStopEventWorker, devices=[0])
        return inner(type(self).workdir / "inner", silent=True) == ["inner"]

    def teardown(self):
        pass


class _RecordStopEventWorker(Worker):
    def setup(self):
        pass

    def run(self):
        _NestedRunnerWorker.seen["inner"] = current_stop_event()
        return True

    def teardown(self):
        pass


class TestRunnerHangHandling:
    def test_hung_worker_is_killed_and_the_remaining_jobs_still_run(self, tmp_path):
        _MonitoredWorker.workdir = tmp_path
        items = ["hang", "a", "b", "c"]
        with joblib.parallel_config(backend="sequential"):
            runner = Runner(items, _MonitoredWorker, devices=[0, 1])
        t0 = time.monotonic()
        completed = runner(tmp_path, silent=True)
        assert sorted(completed) == ["a", "b", "c"], "one hung job must not take the others down"
        assert (tmp_path / "failed_jobs.log").read_text() == "hang"
        assert time.monotonic() - t0 < 60

    def test_worker_thread_exposes_its_stop_event(self, tmp_path):
        seen = {}

        class _Probe(Worker):
            def setup(self):
                pass

            def run(self):
                seen["event"] = current_stop_event()
                return seen["event"] is self.stop_event

            def teardown(self):
                pass

        with joblib.parallel_config(backend="sequential"):
            runner = Runner([1], _Probe, devices=[0])
        assert runner(tmp_path, silent=True) == [1]
        assert isinstance(seen["event"], threading.Event)
        assert current_stop_event() is None, "the binding must not leak out of the worker thread"

    def test_nested_runner_shares_the_outer_stop_event(self, tmp_path):
        """A Runner inside a worker cannot install signal handlers, so a stop must reach it
        through the outer runner's event."""
        _NestedRunnerWorker.workdir = tmp_path
        _NestedRunnerWorker.seen = {}
        with joblib.parallel_config(backend="sequential"):
            runner = Runner(["outer"], _NestedRunnerWorker, devices=[0])
            assert runner(tmp_path, silent=True) == ["outer"]
        seen = _NestedRunnerWorker.seen
        assert seen["outer"] is not None
        assert seen["inner"] is seen["outer"]

    def test_worker_reports_failure_when_a_nested_runner_is_stopped(self):
        """A stopped nested Runner raises SystemExit; the worker must still report back."""

        class _Exits(Worker):
            def setup(self):
                pass

            def run(self):
                raise SystemExit(130)

            def teardown(self):
                pass

        q = queue.Queue()
        _Exits("item", 0, 0, threading.Event(), q)()
        assert q.get(timeout=1) == (False, "item")


class _MarkOwnDeviceWorker(Worker):
    """Item "poison*" marks its own device stale, as a hang does; the rest record their device.

    The other items wait for the poison ones to run first, so every job that is
    scheduled after them is scheduled with the stale devices already recorded.
    """

    n_poison = 1
    ran_on = {}

    def setup(self):
        pass

    def run(self):
        if str(self.item).startswith("poison"):
            stale_devices.mark(self.device, "test hang")
            return False
        deadline = time.monotonic() + 10
        while len(stale_devices.reasons()) < type(self).n_poison and time.monotonic() < deadline:
            time.sleep(0.01)
        type(self).ran_on[self.item] = self.device
        return True

    def teardown(self):
        pass


class _HangOnDeviceWorker(Worker):
    """Like _MonitoredWorker, but tells run_monitored which device it is on."""

    workdir = None

    def setup(self):
        pass

    def run(self):
        body = "import time; time.sleep(120)" if self.item.startswith("hang") else "print('ok')"
        return run_monitored(
            _script(body), type(self).workdir / f"{self.item}.out",
            stall_timeout=0.5, poll_interval=0.05, terminate_timeout=5, device=self.device,
        ).ok

    def teardown(self):
        pass


class TestStaleDevices:
    def test_registry_records_a_device_once_and_filters_it_out(self):
        assert stale_devices.healthy([0, 1, 2]) == [0, 1, 2]
        assert stale_devices.mark(1, "first") is True
        assert stale_devices.mark(1, "second") is False
        assert stale_devices.is_stale(1) and not stale_devices.is_stale(0)
        assert stale_devices.healthy([2, 1, 0]) == [2, 0], "order of the healthy devices is kept"
        assert stale_devices.reasons() == {1: "first"}
        stale_devices.clear()
        assert stale_devices.healthy([0, 1]) == [0, 1]

    def test_a_stall_leaves_the_device_available(self, tmp_path):
        result = run_monitored(
            _script("import time; time.sleep(120)"), tmp_path / "job.out",
            stall_timeout=0.5, stop_event=threading.Event(),
            poll_interval=0.05, terminate_timeout=5, device=3,
        )
        assert result.stalled is True
        assert stale_devices.available(3)
        stale_devices.strike(3, time.monotonic(), frozenset(["other"]), "other job")
        assert stale_devices.is_stale(3)

    def test_only_new_independent_work_can_confirm_or_clear_a_stall(self):
        start = time.monotonic()
        with stale_devices.cleaning(0):
            assert not stale_devices.available(0)
            stale_devices.strike(0, start, frozenset(["a", "b"]), "chunk")
        stale_devices.strike(0, start, frozenset(["sibling"]), "same GPU lock")
        assert stale_devices.available(0)
        stale_devices.strike(0, time.monotonic(), frozenset(["a"]), "retry")
        assert stale_devices.available(0)
        stale_devices.success(0, start)  # A sibling already in flight.
        stale_devices.strike(0, time.monotonic(), frozenset(["b"]), "different GEMM")
        assert stale_devices.is_stale(0)

    def test_real_success_clears_first_strike(self, tmp_path):
        stale_devices.strike(0, time.monotonic(), frozenset(["a"]), "first")
        assert run_monitored(_script("print('ok')"), tmp_path / "done.out", device=0).ok
        stale_devices.strike(0, time.monotonic(), frozenset(["b"]), "later")
        assert stale_devices.available(0)

    def test_a_stall_without_a_device_marks_nothing(self, tmp_path):
        result = run_monitored(
            _script("import time; time.sleep(120)"), tmp_path / "job.out",
            stall_timeout=0.5, stop_event=threading.Event(),
            poll_interval=0.05, terminate_timeout=5,
        )
        assert result.stalled is True
        assert stale_devices.reasons() == {}

    def test_a_failing_process_does_not_mark_the_device(self, tmp_path):
        result = run_monitored(
            _script("import sys; sys.exit(3)"), tmp_path / "job.out",
            stall_timeout=30, stop_event=threading.Event(), poll_interval=0.05, device=3,
        )
        assert result.returncode == 3 and not result.stalled
        assert not stale_devices.is_stale(3)

    def test_a_stop_request_does_not_mark_the_device(self, tmp_path):
        stop = threading.Event()
        threading.Timer(0.3, stop.set).start()
        result = run_monitored(
            _script("import time; time.sleep(120)"), tmp_path / "job.out",
            stall_timeout=30, stop_event=stop, poll_interval=0.05, terminate_timeout=5, device=3,
        )
        assert result.stopped is True and result.stalled is False
        assert not stale_devices.is_stale(3)


class TestRunnerStaleDevices:
    @staticmethod
    def _runner(items, devices, n_poison=1):
        _MarkOwnDeviceWorker.n_poison = n_poison
        _MarkOwnDeviceWorker.ran_on = {}
        with joblib.parallel_config(backend="sequential"):
            return Runner(items, _MarkOwnDeviceWorker, devices=devices)

    def test_jobs_move_to_the_healthy_device_after_one_goes_stale(self, tmp_path):
        runner = self._runner(["poison", "a", "b", "c", "d"], devices=[0, 1])
        completed = runner(tmp_path, silent=True)
        assert sorted(completed) == ["a", "b", "c", "d"]
        assert _MarkOwnDeviceWorker.ran_on == {"a": 1, "b": 1, "c": 1, "d": 1}, (
            "device 0 went stale on the first job and must not get another one"
        )
        assert (tmp_path / "failed_jobs.log").read_text() == "poison"
        assert runner.not_run == []
        assert not (tmp_path / "incomplete_jobs.log").exists()

    def test_jobs_left_when_every_device_is_stale_are_reported_not_run(self, tmp_path):
        runner = self._runner(["poison0", "poison1", "x", "y"], devices=[0, 1], n_poison=2)
        t0 = time.monotonic()
        completed = runner(tmp_path, silent=True)
        assert time.monotonic() - t0 < 10, "the runner must return, not wait for a device that never frees up"
        assert completed == []
        assert runner.not_run == ["x", "y"]
        assert (tmp_path / "incomplete_jobs.log").read_text() == "x\ny"
        assert (tmp_path / "failed_jobs.log").read_text().split() == ["poison0", "poison1"]
        assert _MarkOwnDeviceWorker.ran_on == {}, "a job that was not run must not have been started"

    def test_a_device_that_is_already_stale_is_not_scheduled(self, tmp_path):
        stale_devices.mark(0, "hung earlier")
        runner = self._runner(["a", "b", "c"], devices=[0, 1], n_poison=0)
        assert runner.devices == [1]
        assert sorted(runner(tmp_path, silent=True)) == ["a", "b", "c"]
        assert set(_MarkOwnDeviceWorker.ran_on.values()) == {1}

    def test_stale_devices_are_dropped_before_trimming_to_the_job_count(self):
        stale_devices.mark(0, "hung earlier")
        runner = self._runner(["only"], devices=[0, 1], n_poison=0)
        assert runner.devices == [1], "the one job must go to the healthy device, not the first listed"

    def test_nothing_runs_when_every_device_was_already_stale(self, tmp_path):
        stale_devices.mark(0, "hung earlier")
        runner = self._runner(["a", "b"], devices=[0], n_poison=0)
        assert runner(tmp_path, silent=True) == []
        assert runner.not_run == ["a", "b"]
        assert (tmp_path / "incomplete_jobs.log").read_text() == "a\nb"

    def test_no_devices_at_all_is_still_a_usage_error(self, tmp_path):
        runner = self._runner(["a"], devices=[], n_poison=0)
        with pytest.raises(ValueError, match="Need at least one device"):
            runner(tmp_path, silent=True)

    def test_incomplete_log_is_removed_by_a_later_complete_run(self, tmp_path):
        stale_devices.mark(0, "hung earlier")
        self._runner(["a"], devices=[0], n_poison=0)(tmp_path, silent=True)
        assert (tmp_path / "incomplete_jobs.log").is_file()
        stale_devices.clear()
        assert self._runner(["a"], devices=[0], n_poison=0)(tmp_path, silent=True) == ["a"]
        assert not (tmp_path / "incomplete_jobs.log").exists()

    def test_two_real_hangs_take_the_device_out_of_the_run(self, tmp_path):
        _HangOnDeviceWorker.workdir = tmp_path
        with joblib.parallel_config(backend="sequential"):
            runner = Runner(["hang1", "hang2", "a"], _HangOnDeviceWorker, devices=[0])
        t0 = time.monotonic()
        completed = runner(tmp_path, silent=True)
        assert time.monotonic() - t0 < 60
        assert completed == []
        assert stale_devices.is_stale(0)
        assert runner.not_run == ["a"]
        assert (tmp_path / "failed_jobs.log").read_text().splitlines() == ["hang1", "hang2"]
        assert not (tmp_path / "a.out").exists(), "the queued job must not be started on the stale device"

    def test_one_real_hang_does_not_retire_a_device(self, tmp_path):
        _HangOnDeviceWorker.workdir = tmp_path
        items = ["hang", "a", "b", "c"]
        with joblib.parallel_config(backend="sequential"):
            runner = Runner(items, _HangOnDeviceWorker, devices=[0, 1])
        completed = runner(tmp_path, silent=True)
        assert sorted(completed) == ["a", "b", "c"]
        assert stale_devices.reasons() == {}
        assert runner.not_run == []


class TestShapeFailureTracking:
    def test_count_starts_at_zero_and_survives_reload(self, tmp_path):
        assert shape_failure_count(tmp_path) == 0
        assert record_shape_failure(tmp_path) == 1
        assert record_shape_failure(tmp_path) == 2
        assert shape_failure_count(tmp_path) == 2

    def test_corrupt_failcount_reads_as_zero(self, tmp_path):
        (tmp_path / ".failcount").write_text("not-a-number")
        assert shape_failure_count(tmp_path) == 0

    def test_missing_build_dir_reads_as_zero(self, tmp_path):
        assert shape_failure_count(tmp_path / "does-not-exist") == 0


class TestShapeRetirement:
    @staticmethod
    def _tuning_dir(tmp_path, n=3):
        """n tuning configs. Each needs a MatrixInstruction or it is skipped for
        generating no kernels, which is a separate filter from retirement."""
        for i in range(n):
            (tmp_path / f"cfg_{i}.yaml").write_text(
                "BenchmarkProblems:\n- - {}\n  - MatrixInstruction: [16, 16, 32, 1]\n"
            )
        return tmp_path

    def test_disabled_by_default_retries_every_shape(self, tmp_path):
        d = self._tuning_dir(tmp_path)
        record_shape_failure(d / "build_cfg_1")
        record_shape_failure(d / "build_cfg_1")
        assert len(list_optimization_configs(d)) == 3, (
            "retirement must be opt-in: the default should retry every shape"
        )

    def test_retires_only_shapes_at_or_over_the_threshold(self, tmp_path):
        d = self._tuning_dir(tmp_path)
        record_shape_failure(d / "build_cfg_1")
        kept = list_optimization_configs(d, max_shape_failures=1)
        assert len(kept) == 2
        assert not any(k.endswith("cfg_1.yaml") for k in kept)

    def test_threshold_above_the_count_keeps_the_shape(self, tmp_path):
        d = self._tuning_dir(tmp_path)
        record_shape_failure(d / "build_cfg_1")
        assert len(list_optimization_configs(d, max_shape_failures=2)) == 3


class _FailingWorker(Worker):
    started = 0

    def setup(self):
        type(self).started += 1

    def run(self):
        return False

    def teardown(self):
        pass


class _PriorFailureWorker(Worker):
    """Every job fails, but each had already failed before this run started."""

    started = 0

    def setup(self):
        type(self).started += 1
        self.had_prior_failure = True

    def run(self):
        return False

    def teardown(self):
        pass


class _MixedFailureWorker(Worker):
    """Items 0-5 are stale failures from a previous run; 6+ are fresh failures."""

    started = 0

    def setup(self):
        type(self).started += 1
        self.had_prior_failure = self.item < 6

    def run(self):
        return False

    def teardown(self):
        pass


class TestConsecutiveFailureAbort:
    @staticmethod
    def _runner(**kwargs):
        _FailingWorker.started = 0
        with joblib.parallel_config(backend="sequential"):
            return Runner(list(range(12)), _FailingWorker, devices=[0], **kwargs)

    @pytest.mark.parametrize("parent_cancelled", [True, False])
    def test_nested_abort_only_propagates_downward(self, tmp_path, parent_cancelled):
        parent = threading.Event()
        if parent_cancelled:
            parent.set()
        with bind_stop_event(parent), pytest.raises(SystemExit):
            self._runner(abort_after_consecutive_failures=1)(tmp_path, silent=True)
        assert parent.is_set() == parent_cancelled
        assert _FailingWorker.started == (0 if parent_cancelled else 1)

    def test_off_by_default_so_every_job_runs(self, tmp_path):
        # Benchmarking and search build their own Runner and must not stop early.
        assert self._runner()(tmp_path, silent=True) == []
        assert _FailingWorker.started == 12

    def test_stops_scheduling_at_the_threshold(self, tmp_path):
        runner = self._runner(abort_after_consecutive_failures=3)
        with pytest.raises(SystemExit):
            runner(tmp_path, silent=True)
        assert _FailingWorker.started == 3

    def test_prior_failures_do_not_trip_the_abort(self, tmp_path):
        """A resumed run retrying already-known-bad shapes must not abort just
        because several of them fail consecutively right after resuming."""
        _PriorFailureWorker.started = 0
        with joblib.parallel_config(backend="sequential"):
            runner = Runner(
                list(range(12)), _PriorFailureWorker, devices=[0],
                abort_after_consecutive_failures=3,
            )
        assert runner(tmp_path, silent=True) == []
        assert _PriorFailureWorker.started == 12, "stale failures must not trip the abort"

    def test_new_failures_after_stale_ones_still_trip_the_abort(self, tmp_path):
        """Stale failures are ignored, but genuinely new consecutive failures
        must still abort the run."""
        _MixedFailureWorker.started = 0
        with joblib.parallel_config(backend="sequential"):
            runner = Runner(
                list(range(12)), _MixedFailureWorker, devices=[0],
                abort_after_consecutive_failures=3,
            )
        with pytest.raises(SystemExit):
            runner(tmp_path, silent=True)
        assert _MixedFailureWorker.started == 9, (
            "6 stale failures should be ignored, then 3 fresh ones trip the abort"
        )
