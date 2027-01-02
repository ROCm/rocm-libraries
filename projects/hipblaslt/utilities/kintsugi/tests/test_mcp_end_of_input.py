# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A job registered after the server's ``stopping`` is set never invokes its function."""

import io
import json
import threading

from . import zeroshot_fakes as fakes

WAIT = 30.0  # the most a tool call here waits for its job, which ends at once


def test_a_job_claimed_after_the_end_of_input_starts_nothing(tmp_path, monkeypatch):
    fakes.install(monkeypatch)
    with fakes.session(tmp_path):
        server = fakes.server(tmp_path)
        ran = []
        # While the server reads its input a job runs.
        first = server.handlers._job(
            "probe", {"wait_seconds": WAIT}, lambda job: ran.append(1), None
        )
        assert ran == [1] and first.get("error") is None
        server.serve(io.BytesIO(b""), io.BytesIO())  # the end of input stops the server
        # A tool call that was at work claims its job after that. The server has cancelled the
        # jobs it had. This one is not among them, and it ends before its function runs.
        late = server.handlers._job(
            "probe", {"wait_seconds": WAIT}, lambda job: ran.append(2), None
        )
        assert ran == [1]
        assert late["state"] != first["state"]
        assert "the end of its input" in json.dumps(late["error"])


def test_a_job_registered_right_after_the_server_cancelled_its_jobs_starts_nothing(
    tmp_path, monkeypatch
):
    fakes.install(monkeypatch)
    with fakes.session(tmp_path):
        server = fakes.server(tmp_path)
        start, cancel_all = server.jobs.start, server.jobs.cancel_all
        waiting, registering, described = threading.Event(), threading.Event(), threading.Event()
        ran, late = [], []

        def held(*arguments, **options):
            """A tool call that reaches the registration of its job, and is held there."""
            waiting.set()
            assert registering.wait(WAIT)
            return start(*arguments, **options)

        def cancelled(*arguments, **options):
            """The server's cancellation of its jobs; the held call registers right after
            the list of jobs was taken, before the server goes on to its last drain."""
            still_running = cancel_all(*arguments, **options)
            registering.set()
            assert described.wait(WAIT)
            return still_running

        def call():
            late.append(
                server.handlers._job(
                    "probe", {"wait_seconds": WAIT}, lambda job: ran.append(job.id), None
                )
            )
            described.set()

        monkeypatch.setattr(server.jobs, "start", held)
        monkeypatch.setattr(server.jobs, "cancel_all", cancelled)
        caller = threading.Thread(target=call)
        caller.start()
        assert waiting.wait(WAIT)
        server.serve(io.BytesIO(b""), io.BytesIO())  # the end of input
        caller.join(WAIT)
        assert not caller.is_alive() and ran == []
        assert late[0]["state"] == "failed" and late[0]["error"]["reason"] == "cancelled"
