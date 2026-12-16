# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Handle lifetime, and the device check that keeps hipblasLtCreate from ending the process."""

import os
import subprocess
import sys
import textwrap

import pytest

import hipblaslt

c = hipblaslt._core


def _child(code: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, HIP_VISIBLE_DEVICES="-1")
    env.pop("HIPBLASLT_PY_LIBRARY", None)
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_handle_without_a_device_raises():
    # In a subprocess with the device hidden, so this runs on GPU lanes too.
    r = _child(
        """
        import warnings; warnings.simplefilter("ignore")
        import hipblaslt
        try:
            hipblaslt._core.Handle()
        except hipblaslt.HipblasLtError as e:
            print("raised:", e)
        """
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert "raised:" in r.stdout and "no HIP device is visible" in r.stdout


# ROCM-32008 (fixed by #17650): hipblasLtCreate used to call exit(EXIT_FAILURE) when there was
# no device, so a caller couldn't recover. It returns an error status now.
def test_create_without_a_device_returns_an_error():
    r = _child(
        """
        import warnings; warnings.simplefilter("ignore")
        import hipblaslt
        print("status:", hipblaslt._core._unchecked_create_status())
        """
    )
    assert (
        r.returncode == 0 and "status:" in r.stdout
    ), f"exit {r.returncode}, stdout {r.stdout!r}: hipblasLtCreate ended the process"
    assert "status: 0" not in r.stdout


@pytest.mark.gpu
def test_first_handle_runs_the_version_check():
    # In a fresh process: import leaves the check alone, and the first Handle() runs it once.
    code = """
        import warnings; warnings.simplefilter("ignore")
        import hipblaslt
        before = hipblaslt._loader._version_checked
        hipblaslt._core.Handle().close()
        print("checked:", before, hipblaslt._loader._version_checked)
        """
    r = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert "checked: False True" in r.stdout, r.stdout


_LIVE_AFTER_FIRST_HANDLE = """
    import sys, warnings
    import hipblaslt
    from hipblaslt import _core, _loader

    raises = sys.argv[1] == "raises"
    if raises:
        # A build mismatch, with its warning turned into an error.
        version, revision = _loader._built_version
        _loader._built_version = (version, revision + "-other")
        warnings.simplefilter("error", hipblaslt.HipblasLtLoadWarning)
    try:
        h = _core.Handle()
        assert not raises, "the version check didn't raise"
        print("open:", _core._live_handles())
        h.close()
    except hipblaslt.HipblasLtLoadWarning:
        assert raises
    print("after:", _core._live_handles())
    _core.Handle().close()  # the check ran once; a retry works
    print("retried:", _core._live_handles())
    """


def _live_after_first_handle(mode: str) -> list[str]:
    # The override skips the version check, so the failing path would never raise.
    env = dict(os.environ)
    env.pop("HIPBLASLT_PY_LIBRARY", None)
    r = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_LIVE_AFTER_FIRST_HANDLE), mode],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout.split()


@pytest.mark.gpu
def test_a_first_handle_whose_version_check_raises_is_released():
    # A constructor that throws never runs its destructor, so without the cleanup the handle
    # leaks. The normal path shows the count sees an open handle.
    assert _live_after_first_handle("normal") == [
        "open:", "1", "after:", "0", "retried:", "0"
    ]  # fmt: skip
    assert _live_after_first_handle("raises") == ["after:", "0", "retried:", "0"]


@pytest.mark.gpu
def test_handle_closes_once_and_raises_after():
    h = c.Handle()
    assert not h.closed and h.ptr
    h.close()
    h.close()
    assert h.closed
    with pytest.raises(hipblaslt.HipblasLtError, match="closed"):
        h.ptr


@pytest.mark.gpu
def test_handle_as_a_context_manager():
    with c.Handle() as h:
        assert h.ptr
    assert h.closed


@pytest.mark.gpu
def test_a_failed_destroy_is_reported_and_the_handle_released():
    # hipblasLtDestroy refuses during a global-mode stream capture. close() says so, and the
    # handle is gone either way, since the call consumes it.
    import ctypes

    hip = ctypes.CDLL(hipblaslt.library.hip_runtime)
    h = c.Handle()
    before = c._live_handles()
    stream, graph = ctypes.c_void_p(), ctypes.c_void_p()
    try:
        assert hip.hipStreamCreateWithFlags(ctypes.byref(stream), 1) == 0
        assert hip.hipStreamBeginCapture(stream, 0) == 0  # global
        with pytest.raises(hipblaslt.HipblasLtError, match="hipblasLtDestroy"):
            h.close()
    finally:
        if stream.value:
            hip.hipStreamEndCapture(stream, ctypes.byref(graph))
            if graph.value:
                hip.hipGraphDestroy(graph)
            hip.hipStreamDestroy(stream)
        hip.hipGetLastError()
    assert h.closed
    assert c._live_handles() == before - 1
    h.close()  # nothing left to release


@pytest.mark.gpu
def test_a_closed_handle_cant_be_entered():
    h = c.Handle()
    h.close()
    ran = False
    with pytest.raises(hipblaslt.HipblasLtError, match="closed"):
        with h:
            ran = True
    assert not ran


@pytest.mark.gpu
def test_dropping_a_handle_releases_it():
    import gc

    before = c._live_handles()
    h = c.Handle()
    assert c._live_handles() == before + 1
    del h
    gc.collect()
    assert c._live_handles() == before
    with c.Handle() as again:
        assert again.ptr
