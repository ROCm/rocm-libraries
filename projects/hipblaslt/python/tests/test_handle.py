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


# ROCM-32008: hipblasLtCreate calls exit(EXIT_FAILURE) when there's no device
# (library/src/amd_detail/hipblaslt.cpp, through CHECK_HIP_ERROR), so a caller can't recover.
# This asserts the fixed behavior, an error status, and is quarantined until the fix lands.
# Time-box: revisit by the next ROCm release. Delete this marker in the PR that fixes
# ROCM-32008.
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="ROCM-32008: hipblasLtCreate exits the process instead of returning an error",
)
def test_rocm_32008_create_without_a_device_returns_an_error():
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


_HELD_AFTER_FIRST_HANDLE = """
    import ctypes, sys, warnings
    import hipblaslt
    from hipblaslt import _core, _loader

    hip = ctypes.CDLL(hipblaslt.library.hip_runtime)

    def free():
        f, t = ctypes.c_size_t(), ctypes.c_size_t()
        assert hip.hipMemGetInfo(ctypes.byref(f), ctypes.byref(t)) == 0
        return f.value

    hip.hipFree(None)
    raises = sys.argv[1] == "raises"
    if raises:
        # A build mismatch, with its warning turned into an error.
        version, revision = _loader._built_version
        _loader._built_version = (version, revision + "-other")
        warnings.simplefilter("error", hipblaslt.HipblasLtLoadWarning)
    before = free()
    try:
        _core.Handle().close()
        assert not raises, "the version check didn't raise"
    except hipblaslt.HipblasLtLoadWarning:
        assert raises
    held = before - free()
    _core.Handle().close()  # the check ran once; a retry works
    print("held:", held)
    """


def _held_after_first_handle(mode: str) -> int:
    r = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_HELD_AFTER_FIRST_HANDLE), mode],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    return int(r.stdout.split("held:")[1])


@pytest.mark.gpu
def test_a_first_handle_whose_version_check_raises_is_released():
    # A constructor that throws never runs its destructor, so without the cleanup the handle and
    # its device memory leak. A normal first create and close leaves the library's one-time state
    # held; the failing path must leave no more than that.
    normal = _held_after_first_handle("normal")
    failing = _held_after_first_handle("raises")
    assert failing <= normal + (
        1 << 20
    ), f"held {failing} bytes, against {normal} normally"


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
def test_dropping_a_handle_is_safe():
    h = c.Handle()
    del h
    import gc

    gc.collect()
    with c.Handle() as again:
        assert again.ptr
