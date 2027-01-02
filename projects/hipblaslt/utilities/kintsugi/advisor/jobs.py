# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Run long requests in the background, so an agent can wait, poll and report progress."""

import collections
import secrets
import sys
import threading
import time
import traceback
from pathlib import Path

from ..schema import atomic_write, encode

MAX_RUNNING = 4  # jobs running at once in one server
MAX_FINISHED = 64  # finished jobs kept for polling; older ones are forgotten
MAX_MESSAGES = 200  # progress messages kept per job


class Cancelled(RuntimeError):
    """The server is shutting down and stopped the job."""


class Job:
    def __init__(self, identifier, kind, directory):
        self.id = identifier
        self.kind = kind
        self.directory = directory
        self.state = "running"
        self.started = time.time()
        self.finished = None
        self.messages = collections.deque(maxlen=MAX_MESSAGES)
        self.count = 0
        self.result = None
        self.error = None
        self.persisted = None
        self.done = threading.Event()
        self.cancelled = threading.Event()
        self.stages = None  # a zero-shot build's recorder (stages.Stages), set by its function
        self.lock = threading.Lock()
        self.listeners = []

    def progress(self, message):
        if self.cancelled.is_set():
            raise Cancelled("the server stopped this job")
        with self.lock:
            self.count += 1
            self.messages.append(
                {"t": round(time.time() - self.started, 2), "message": str(message)}
            )
            listeners, count = list(self.listeners), self.count
        for listener in listeners:
            try:
                listener(str(message), count)
            except Exception:  # a client that went away must not stop the work
                self.detach(listener)

    def detach(self, listener):
        with self.lock:
            if listener in self.listeners:
                self.listeners.remove(listener)

    def describe(self, *, result=True):
        with self.lock:
            summary = {
                "job_id": self.id,
                "kind": self.kind,
                "state": self.state,
                "elapsed_s": round((self.finished or time.time()) - self.started, 2),
                "directory": str(self.directory),
                "progress": list(self.messages)[-8:],
            }
            if self.error is not None:
                summary["error"] = self.error
            if self.persisted is not None:
                summary["persisted"] = self.persisted
            if result and self.result is not None:
                summary["result"] = self.result
        return summary


class Jobs:
    """Background jobs of one server. Each writes its result under a directory of its own."""

    def __init__(self, work_dir):
        self.work_dir = Path(work_dir)
        self.jobs = {}
        self.lock = threading.Lock()

    def start(self, kind, function, *, wait=0.0, listener=None):
        """Start ``function(job)`` and wait up to ``wait`` seconds for it to finish.

        The job's directory is created here, exclusively, before the job is visible.
        """
        with self.lock:
            running = sum(1 for job in self.jobs.values() if job.state == "running")
            if running >= MAX_RUNNING:
                raise RuntimeError(
                    f"{running} jobs are already running; poll them with kintsugi_job and retry"
                )
            self._forget()
            self.work_dir.mkdir(parents=True, exist_ok=True)
            while True:
                identifier = f"{kind}-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(4)}"
                directory = self.work_dir / identifier
                try:
                    directory.mkdir(mode=0o700)
                    break
                except FileExistsError:
                    continue
            job = Job(identifier, kind, directory)
            if listener is not None:
                job.listeners.append(listener)
            self.jobs[identifier] = job
        threading.Thread(
            target=self._run, args=(job, function), name=identifier, daemon=True
        ).start()
        job.done.wait(max(0.0, float(wait)))
        return job

    def _forget(self):
        """Forget the oldest finished jobs beyond ``MAX_FINISHED`` (their job.json remains)."""
        finished = sorted(
            (job for job in self.jobs.values() if job.state != "running"),
            key=lambda job: job.finished or 0,
        )
        for job in finished[: max(0, len(finished) - MAX_FINISHED + 1)]:
            del self.jobs[job.id]

    def _run(self, job, function):
        state, result, error = "succeeded", None, None
        try:
            result = function(job)
            if _zero_shot(result):
                state, error = _zero_shot_state(result, job.stages)
            elif isinstance(result, dict) and result.get("outcome") == "failed":
                state = "failed"
                check = result.get("loader_check") or {}
                error = {
                    "reason": check.get("reason") or "failed",
                    "message": check.get("detail")
                    or result.get("detail")
                    or "the job produced no usable file",
                }
        except Exception as caught:  # reported to the agent, not raised in a thread
            state, error = "failed", _error(caught)
            if not isinstance(caught, (ValueError, RuntimeError, OSError)):
                print(f"kintsugi job {job.id} failed:", file=sys.stderr)
                traceback.print_exc(file=sys.stderr)
        finished = time.time()
        document = {
            "job_id": job.id,
            "kind": job.kind,
            "state": state,
            "elapsed_s": round(finished - job.started, 2),
            "error": error,
            "result": result,
        }
        try:
            atomic_write(job.directory / "job.json", encode(document), overwrite=True)
            persisted = {"file": str(job.directory / "job.json")}
        except (OSError, TypeError, ValueError) as caught:
            persisted = {"file": None, "error": f"{type(caught).__name__}: {caught}"}
        with job.lock:
            job.result, job.error, job.persisted = result, error, persisted
            job.finished = finished
            job.listeners.clear()
            job.state = state  # published last, so a poller never sees a half-finished job
        job.done.set()

    def get(self, identifier):
        with self.lock:
            job = self.jobs.get(identifier)
            known = ", ".join(self.jobs) or "none"
        if job is None:
            raise ValueError(f"unknown job {identifier!r}; known: {known}")
        return job

    def cancel_all(self, wait=10.0):
        """Stop every running job (server shutdown) and wait up to ``wait`` seconds."""
        from . import gpu

        with self.lock:
            running = [job for job in self.jobs.values() if job.state == "running"]
        for job in running:
            job.cancelled.set()
            with job.lock:
                job.listeners.clear()
        gpu.stop_all()
        deadline = time.monotonic() + wait
        for job in running:
            job.done.wait(max(0.0, deadline - time.monotonic()))
        return [job.id for job in running if not job.done.is_set()]


def _zero_shot(result):
    return isinstance(result, dict) and result.get("source") == "zero-shot" and "schema" in result


def _zero_shot_state(result, stages=None):
    """A zero-shot job's state from its verdict, recomputed here from the rows, the audits and
    the freeze on disk.

    It is ``succeeded`` only if every check passed and the freeze verifies under the issued
    digest, and ``checks_failed`` if libraries were written and a check did not pass. With the
    job's ``stages``, this check is timed too and ends the job's ``timing``."""
    from .zeroshot import driver

    verdict = driver.publish(result, stages, "reverify")
    state = driver.VERDICT_STATES[verdict["status"]]
    if state == "succeeded":
        return state, None
    message = "; ".join(verdict["reasons"])
    if state == "failed" and result.get("detail"):
        message = result["detail"]  # what each library died of
    return state, {"reason": verdict["status"], "message": message[:4000]}


def _error(error):
    from .engine import Failed, NeedsInput

    if isinstance(error, NeedsInput):
        found = {"type": "needs_input", "reason": "needs_input", "questions": error.questions}
        if getattr(error, "nearest", None):
            found["nearest_logic"] = error.nearest
        return found
    if isinstance(error, Failed):
        return {"type": "failed", "reason": error.reason, "message": str(error)}
    if isinstance(error, Cancelled):
        return {"type": "cancelled", "reason": "cancelled", "message": str(error)}
    if isinstance(error, FileExistsError):
        return {"type": "refused", "reason": "file_exists", "message": str(error)}
    if isinstance(error, (ValueError, RuntimeError, OSError)):
        return {"type": type(error).__name__, "reason": "error", "message": str(error)}
    # An unexpected error gets a short message here and its traceback in the server's diagnostics.
    return {
        "type": "internal",
        "reason": "internal_error",
        "message": f"{type(error).__name__} in the advisor; see the server's standard error",
    }
