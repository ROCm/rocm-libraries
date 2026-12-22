# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

"""Concurrency utilities for the GEKO framework."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Mapping, Sequence, TypeVar, Callable, Hashable
from threading import current_thread, main_thread, local, Event, Lock

import joblib
import signal
import os
import time
import subprocess
import logging

logger = logging.getLogger("GEKO")

T = TypeVar("T")
R = TypeVar("R")

__all__ = [
    "parallel_for",
    "wait_process_or_stop",
    "run_monitored",
    "MonitoredResult",
    "resolve_stall_timeout",
    "current_stop_event",
    "bind_stop_event",
    "install_stop_handlers",
    "restore_stop_handlers",
    "DeviceActivityTracker",
    "StaleDevices",
    "stale_devices",
    "DEFAULT_STALL_TIMEOUT",
    "STALL_TIMEOUT_ENV",
]

# Seconds a monitored subprocess may leave its output log unchanged before it
# is treated as hung and killed. Used by every hipblaslt-bench launch; the same
# value as the tuning default (optim.run). It has to cover the time
# hipblaslt-bench needs to load a large library before its first output.
DEFAULT_STALL_TIMEOUT = 900.0

# Environment variable that overrides DEFAULT_STALL_TIMEOUT. 0 disables the check.
STALL_TIMEOUT_ENV = "GEKO_STALL_TIMEOUT"

_worker_context = local()


def current_stop_event() -> Event | None:
    """Return the stop event of the Worker running in this thread, if any.

    Lets code that a worker calls into (for example bench.run) honour the
    runner's stop request without every caller passing the event along.
    """
    return getattr(_worker_context, "stop_event", None)


@contextmanager
def bind_stop_event(stop_event: Event | None) -> Iterator[None]:
    """Make stop_event the current thread's stop event for the duration of the block."""
    previous = current_stop_event()
    _worker_context.stop_event = stop_event
    try:
        yield
    finally:
        _worker_context.stop_event = previous


def resolve_stall_timeout(stall_timeout: float | None = None) -> float:
    """Return the stall timeout in seconds to use for a monitored subprocess.

    Args:
        stall_timeout: Explicit value. None falls back to the
            GEKO_STALL_TIMEOUT environment variable, then to
            DEFAULT_STALL_TIMEOUT. 0 disables stall detection.

    Raises:
        ValueError: If the value is negative or the environment variable is
            not a number.
    """
    source = "stall_timeout"
    if stall_timeout is None:
        raw = os.environ.get(STALL_TIMEOUT_ENV, "").strip()
        if not raw:
            return DEFAULT_STALL_TIMEOUT
        source = STALL_TIMEOUT_ENV
        try:
            stall_timeout = float(raw)
        except ValueError:
            raise ValueError(f"{source} must be a number of seconds, got '{raw}'") from None

    stall_timeout = float(stall_timeout)
    if not stall_timeout >= 0:
        raise ValueError(f"{source} must be >= 0 seconds, got {stall_timeout}")
    return stall_timeout


class StaleDevices:
    """Process-wide GPU health. Two independent stalls retire a device.

    Only jobs started after the first stall was handled can confirm or
    clear it. Siblings waiting for the same GPU lock are not independent.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._reasons: dict[Hashable, str] = {}
        self._strikes: dict[Hashable, frozenset[Hashable]] = {}
        self._last_stall: dict[Hashable, float] = {}
        self._cleaning: dict[Hashable, int] = {}

    def available(self, device: Hashable) -> bool:
        """Temporarily pause scheduling while a stalled process is torn down."""
        with self._lock:
            return device not in self._reasons and device not in self._cleaning

    @contextmanager
    def cleaning(self, device: Hashable) -> Iterator[None]:
        with self._lock:
            self._cleaning[device] = self._cleaning.get(device, 0) + 1
        try:
            yield
        finally:
            with self._lock:
                self._cleaning[device] -= 1
                if not self._cleaning[device]:
                    del self._cleaning[device]

    def success(self, device: Hashable, started: float) -> None:
        with self._lock:
            if started > self._last_stall.get(device, -1):
                self._strikes.pop(device, None)

    def strike(self, device: Hashable, started: float, workloads: frozenset[Hashable], reason: str) -> None:
        """A failed chunk and a retry of one of its GEMMs may be the same hang."""
        with self._lock:
            if device in self._reasons or started <= self._last_stall.get(device, -1):
                return
            self._last_stall[device] = time.monotonic()
            previous = self._strikes.get(device)
            if previous is None or not previous.isdisjoint(workloads):
                # A single-GEMM retry narrows the suspect set of a failed chunk.
                self._strikes[device] = workloads if previous is None else previous & workloads
                logger.warning("Device %s has one stall strike: %s", device, reason)
                return
            self._reasons[device] = f"two consecutive independent stalls: {reason}"
        logger.warning("Device %s marked stale after two independent stalls: %s", device, reason)

    def mark(self, device: Hashable, reason: str) -> bool:
        """Record device as stale. Returns True if it was not already recorded."""
        with self._lock:
            if device in self._reasons:
                return False
            self._reasons[device] = reason
        logger.warning(
            f"Device {device} marked stale: {reason}. "
            "No more jobs will be assigned to it in this run"
        )
        return True

    def is_stale(self, device: Hashable) -> bool:
        """Return whether device was recorded as stale."""
        with self._lock:
            return device in self._reasons

    def healthy(self, devices: Sequence[T]) -> List[T]:
        """Return the devices that are not stale, in their original order."""
        with self._lock:
            return [d for d in devices if d not in self._reasons]

    def reasons(self) -> dict[Hashable, str]:
        """Return a copy of the stale devices and why each one was recorded."""
        with self._lock:
            return dict(self._reasons)

    def clear(self) -> None:
        """Forget every stale device."""
        with self._lock:
            self._reasons.clear()
            self._strikes.clear()
            self._last_stall.clear()


# Shared by every Runner and bench.run in the process.
stale_devices = StaleDevices()


class DeviceActivityTracker:
    """Shared record of the last time any worker observed progress on a device.

    Multiple workers can share one device (n_slots > 1), but tensilelite only
    serializes the actual GPU-bound benchmark step across them via a per-device
    file lock; kernel compilation still overlaps. A worker blocked waiting to
    acquire that lock produces no log activity of its own, which looks
    identical to a genuine stall from wait_process_or_stop's point of view.

    Passing one instance (shared across all workers for a run) into
    wait_process_or_stop lets a worker check whether a sibling on the same
    device has made progress recently before concluding it is actually stuck.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._last_activity: dict[Hashable, float] = {}

    def touch(self, device: Hashable) -> None:
        """Record that a worker on `device` just made forward progress."""
        with self._lock:
            self._last_activity[device] = time.monotonic()

    def idle_for(self, device: Hashable) -> float:
        """Seconds since any worker on `device` last made progress.

        Returns infinity if no worker on this device has reported progress
        yet, so callers that treat a small idle time as "not actually
        stalled" fall back to normal per-worker stall detection.
        """
        with self._lock:
            last = self._last_activity.get(device)
        if last is None:
            return float("inf")
        return time.monotonic() - last


def parallel_for(fn: Callable[[T], R], seq: Sequence[T], n_jobs: int = 64) -> List[R]:
    """Execute a function in parallel over a sequence.

    Args:
        fn: Function to apply to each element.
        seq: Sequence of elements to process.
        n_jobs: Number of parallel jobs.

    Returns:
        List of results from applying fn to each element in seq
    """
    if not seq:
        return []

    # Avoid oversubscription and Windows spawn overhead for tiny batches.
    max_workers = max(1, min(len(seq), n_jobs, os.cpu_count() or 1))
    return joblib.Parallel(n_jobs=max_workers)(joblib.delayed(fn)(el) for el in seq)


def _wait_for_exit(proc: subprocess.Popen, timeout: float) -> bool:
    try:
        proc.wait(timeout=timeout)
        return True
    except subprocess.TimeoutExpired:
        return False


def _terminate_process_tree_windows(proc: subprocess.Popen, terminate_timeout: float) -> bool:
    # On Windows, taskkill /T reliably tears down the full child tree.
    try:
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=terminate_timeout,
        )
    except subprocess.TimeoutExpired:
        logger.warning("taskkill timed out for PID %s", proc.pid)
    if _wait_for_exit(proc, terminate_timeout):
        return True
    proc.kill()
    return _wait_for_exit(proc, terminate_timeout)


def _group_exited(pgid: int, deadline: float) -> bool:
    """A Tensile client can remain stuck even after its Python parent exits."""
    while True:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(remaining, 0.1))


def _terminate_process_tree_posix(proc: subprocess.Popen, proc_name: str, terminate_timeout: float) -> bool:
    # On POSIX, kill the process group if the child is its group leader.
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return _wait_for_exit(proc, terminate_timeout)

    if pgid == proc.pid:
        try:
            os.killpg(pgid, signal.SIGTERM)
            if not _wait_for_exit(proc, terminate_timeout):
                logger.warning("Config=%s did not exit after SIGTERM; sending SIGKILL", proc_name)
            # wait() only observes the leader. A child may ignore SIGTERM.
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            return _wait_for_exit(proc, terminate_timeout)
        # Even SIGKILL cannot wake an uninterruptible kernel wait.
        deadline = time.monotonic() + terminate_timeout
        return _wait_for_exit(proc, terminate_timeout) and _group_exited(pgid, deadline)

    # Fallback when child was not started in a dedicated process group.
    proc.terminate()
    if _wait_for_exit(proc, terminate_timeout):
        return True
    proc.kill()
    return _wait_for_exit(proc, terminate_timeout)


def _terminate_process_tree(proc: subprocess.Popen, proc_name: str, terminate_timeout: float) -> bool:
    """Attempt tree cleanup without waiting indefinitely on a wedged driver."""
    if os.name == "nt":
        exited = _terminate_process_tree_windows(proc, terminate_timeout)
    else:
        exited = _terminate_process_tree_posix(proc, proc_name, terminate_timeout)
    if not exited:
        logger.error("Config=%s process tree (PID %s) survived forced termination", proc_name, proc.pid)
    return exited


def wait_process_or_stop(
    proc: subprocess.Popen,
    stop_event,
    proc_name: str,
    poll_interval: float = 1.0,
    terminate_timeout: float = 30.0,
    progress_path=None,
    stall_timeout: float = 0.0,
    device_activity: DeviceActivityTracker | None = None,
    device: Hashable | None = None,
    workload_ids: frozenset[Hashable] | None = None,
) -> bool:
    """Wait for process completion, a stop request, or a progress stall.

    Args:
        proc: Child process to monitor.
        stop_event: Event-like object with wait(timeout) and is_set() methods.
        proc_name: Process name to wait for or stop.
        poll_interval: Seconds between stop checks while process is running.
        terminate_timeout: Seconds to wait after terminate() before kill().
        progress_path: File whose mtime indicates forward progress (the worker's
            tensilelite log). Required for stall detection; ignored when None.
        stall_timeout: Seconds without progress before the worker is considered
            stalled and torn down. 0 disables the check.
        device_activity: Optional tracker shared across all workers assigned to
            the same device. When provided with `device`, a worker that looks
            stalled is only killed if the device as a whole has also been idle
            for stall_timeout, which avoids killing a worker that is merely
            queued behind a sibling holding the device's GPU execution lock.
        device: Device identifier for sibling activity and stall tracking.
        workload_ids: Stable identities across chunking and retry. Defaults
            to the config name for a single tuning job.

    Returns:
        True if the worker stalled, even if forced termination timed out.

    Detection is mtime-based rather than a wall-clock budget per shape: shapes
    legitimately differ by an order of magnitude in runtime, but a healthy worker
    writes to its log once per solution, so "no write for N seconds" separates a
    dead worker from a slow one far better than any total-time cap.

    Caveat: with Tensile's "print only winners" flag, the log is only written on
    a new best, not per solution, so a long stretch without a better solution can
    look identical to a stall. If stalls get reported on otherwise-healthy runs,
    check whether that flag is enabled before assuming the detector is broken.
    """
    started = last_progress = time.monotonic()
    last_mtime = None

    while proc.poll() is None:
        if stop_event.wait(timeout=poll_interval):
            logger.warning(
                f"Stop requested while running config={proc_name}; terminating subprocess"
            )
            _terminate_process_tree(proc, proc_name, terminate_timeout)
            return False

        if not stall_timeout or progress_path is None:
            continue

        try:
            mtime = os.path.getmtime(progress_path)
        except OSError:
            # Progress file missing or unreadable. Keep waiting: the stall
            # clock starts from when this call began, so a worker that never
            # produces the file is still caught.
            mtime = last_mtime

        if mtime != last_mtime:
            last_mtime, last_progress = mtime, time.monotonic()
            if device_activity is not None and device is not None:
                device_activity.touch(device)
            continue

        stalled_for = time.monotonic() - last_progress
        if stalled_for < stall_timeout:
            continue

        if device_activity is not None and device is not None:
            device_idle_for = device_activity.idle_for(device)
            if device_idle_for < stall_timeout:
                logger.debug(
                    f"Config={proc_name} made no progress for {stalled_for:.0f}s, but "
                    f"device={device} saw activity {device_idle_for:.0f}s ago; treating "
                    "as GPU-lock contention from a sibling worker, not a stall"
                )
                continue

        if proc.poll() is not None:
            break  # It finished during the final polling interval.
        logger.warning(
            f"Config={proc_name} made no progress for {stalled_for:.0f}s "
            f"(stall_timeout={stall_timeout:.0f}s); terminating to free the GPU slot"
        )
        if device is None:
            _terminate_process_tree(proc, proc_name, terminate_timeout)
        else:
            with stale_devices.cleaning(device):
                if not _terminate_process_tree(proc, proc_name, terminate_timeout):
                    stale_devices.mark(device, f"{proc_name} survived forced termination")
                elif not stop_event.is_set():
                    stale_devices.strike(
                        device, started, workload_ids or frozenset([proc_name]),
                        f"config={proc_name} made no progress for {stall_timeout:.0f}s",
                    )
        return True

    if device is not None and proc.returncode == 0 and not stop_event.is_set():
        stale_devices.success(device, started)
    return False


@dataclass(frozen=True)
class MonitoredResult:
    """Outcome of a subprocess launched with run_monitored.

    Attributes:
        returncode: Exit code of the subprocess, or None if it was never started
            because a stop had already been requested.
        stalled: True if the subprocess was killed because its log stopped changing.
        stopped: True if a stop was requested before the subprocess finished.
    """

    returncode: int | None
    stalled: bool
    stopped: bool

    @property
    def ok(self) -> bool:
        """True if the subprocess ran to completion and exited with code 0."""
        return self.returncode == 0 and not self.stalled and not self.stopped


def run_monitored(
    cmd: Sequence[str | os.PathLike],
    log_file: str | Path,
    env: Mapping[str, str] | None = None,
    stall_timeout: float | None = None,
    stop_event: Event | None = None,
    name: str | None = None,
    poll_interval: float = 0.2,
    terminate_timeout: float = 30.0,
    device: Hashable | None = None,
    workload_ids: frozenset[Hashable] | None = None,
) -> MonitoredResult:
    """Run a subprocess that writes to log_file, with hang detection and graceful stop.

    stdout and stderr go to log_file. The subprocess is killed, together with
    any children, when log_file has not changed for stall_timeout seconds or
    when a stop is requested. Time spent before the first write counts, so a
    subprocess that never produces output is caught too.

    The stop request comes from stop_event, or from the Worker running in this
    thread when stop_event is None. Outside a worker, SIGINT, SIGTERM and SIGHUP are
    handled for the duration of the call (main thread only) and end the
    workflow with SystemExit(130) once the subprocess is down, matching Runner.

    Args:
        cmd: Command to run.
        log_file: File that receives stdout and stderr; its modification time
            is the progress signal.
        env: Environment for the subprocess. Defaults to the current environment.
        stall_timeout: Seconds without a log change before the subprocess is
            killed. None resolves through resolve_stall_timeout; 0 disables.
        stop_event: Event that requests a stop. Defaults to the current
            worker's stop event.
        name: Label used in log messages. Defaults to the log file name.
        poll_interval: Seconds between checks while the subprocess runs.
        terminate_timeout: Seconds to wait after SIGTERM before SIGKILL.
        device: Device the subprocess runs on, for stall tracking.
        workload_ids: Identities of workloads in this invocation, stable on retry.

    Returns:
        MonitoredResult with the exit code and whether the subprocess stalled
        or was stopped.

    Raises:
        SystemExit: With code 130 when a stop arrives outside a worker.
        ValueError: If stall_timeout is invalid.
    """
    log_file = Path(log_file)
    name = name or log_file.name
    stall_timeout = resolve_stall_timeout(stall_timeout)

    if stop_event is None:
        stop_event = current_stop_event()
    owns_stop_event = stop_event is None
    prev_handlers: tuple[object | None, object | None, object | None] = (None, None, None)
    if owns_stop_event:
        stop_event = Event()
        prev_handlers = install_stop_handlers(stop_event)
    elif stop_event.is_set():
        logger.debug(f"Stop already requested; not starting config={name}")
        return MonitoredResult(returncode=None, stalled=False, stopped=True)

    proc = None
    try:
        with open(log_file, "w") as f:
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                # Own session so the whole process tree can be killed at once.
                start_new_session=(os.name != "nt"),
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
            )
            stalled = wait_process_or_stop(
                proc,
                stop_event,
                name,
                poll_interval=poll_interval,
                terminate_timeout=terminate_timeout,
                progress_path=log_file,
                stall_timeout=stall_timeout,
                device=device,
                workload_ids=workload_ids,
            )
    except BaseException:
        # The subprocess is in its own session, so it would outlive this one.
        if proc is not None and proc.poll() is None:
            _terminate_process_tree(proc, name, terminate_timeout)
        raise
    finally:
        if owns_stop_event:
            restore_stop_handlers(prev_handlers)

    stopped = stop_event.is_set()
    if stopped and owns_stop_event:
        logger.warning(f"Interrupted while running config={name}; terminating workflow")
        raise SystemExit(130)  # Exit code = 128 + 2 (SIGINT)

    return MonitoredResult(returncode=proc.returncode, stalled=stalled, stopped=stopped)


def install_stop_handlers(stop_event) -> tuple[object | None, object | None, object | None]:
    """Install SIGINT/SIGTERM/SIGHUP handlers that set stop_event and log the stop request.

    SIGHUP arrives when the terminal goes away, for example a dropped SSH
    session. Subprocesses run in their own session and never see it, so
    without a handler the workflow would die and leave them on the GPUs. A
    SIGHUP that is already ignored (the workflow was started with nohup) is
    left ignored, so such a run still survives the hangup.

    Signal handlers can only be installed from the main thread. When a Runner
    is nested inside worker threads, this function becomes a no-op and returns
    ``(None, None, None)`` so callers can safely restore conditionally.

    Returns:
        Tuple containing previous SIGINT, SIGTERM and SIGHUP handlers for
        restoration. An entry is None when that signal was not touched.
    """
    if current_thread() is not main_thread():
        logger.debug("Skipping stop handler installation outside the main thread")
        return None, None, None

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
    prev_sighup = signal.getsignal(signal.SIGHUP) if hasattr(signal, "SIGHUP") else None
    if prev_sighup == signal.SIG_IGN:
        prev_sighup = None

    def _request_stop(signum, _frame) -> None:
        stop_event.set()
        logger.warning(f"Received signal {signum}, stopping new work and finalizing active workers")

    signal.signal(signal.SIGINT, _request_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _request_stop)
    if prev_sighup is not None:
        signal.signal(signal.SIGHUP, _request_stop)

    return prev_sigint, prev_sigterm, prev_sighup


def restore_stop_handlers(prev_handlers: tuple[object | None, object | None, object | None]) -> None:
    """Restore SIGINT/SIGTERM/SIGHUP handlers from install_stop_handlers return value."""
    prev_sigint, prev_sigterm, prev_sighup = prev_handlers
    if prev_sigint is None and prev_sigterm is None and prev_sighup is None:
        return

    signal.signal(signal.SIGINT, prev_sigint)
    if hasattr(signal, "SIGTERM") and prev_sigterm is not None:
        signal.signal(signal.SIGTERM, prev_sigterm)
    if prev_sighup is not None:
        signal.signal(signal.SIGHUP, prev_sighup)
