# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Pytest fixtures for the adversarial SDPA conformance suite."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest
import torch

_SDPA_ROOT = Path(__file__).resolve().parent.parent
_AOTRITON_DIR = _SDPA_ROOT / "aotriton"
if (
    importlib.util.find_spec("adversarial") is None
    or importlib.util.find_spec("hipdnn_sdpa") is None
):
    if str(_SDPA_ROOT) not in sys.path:
        sys.path.append(str(_SDPA_ROOT))
if importlib.util.find_spec("conformance_contract") is None:
    if str(_AOTRITON_DIR) not in sys.path:
        sys.path.append(str(_AOTRITON_DIR))

from adversarial._subprocess import (
    GPU_FAULT_MARKERS,
    _child_env,
    is_fault,
)  # noqa: E402


def is_fake_mode(config) -> bool:
    """Return True when running under ``--fake always-decline``."""
    if config is None:
        return False
    try:
        return config.getoption("fake", default=None) == "always-decline"
    except ValueError:
        return False


@pytest.fixture(scope="session")
def fake_mode(request) -> bool:
    """Whether ``--fake always-decline`` is active."""
    return is_fake_mode(request.config)


@pytest.fixture(scope="session")
def sdpa_device(request) -> torch.device:
    """Return ``cpu`` under ``--fake always-decline``, else ``cuda``."""
    if is_fake_mode(request.config):
        return torch.device("cpu")
    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP device not available")
    try:
        dev_idx = int(request.getfixturevalue("gpu_id"))
    except pytest.FixtureLookupError:
        dev_idx = torch.cuda.current_device()
    torch.cuda.set_device(dev_idx)
    return torch.device("cuda", dev_idx)


@pytest.fixture(scope="session")
def vmm_guard_canary(request, sdpa_device) -> None:
    """Verify once per worker that HIP VMM guard pages deterministically fault on OOB reads.

    Bypassed under ``--fake always-decline`` without touching ``libamdhip64.so``.
    """
    if is_fake_mode(request.config) or sdpa_device.type != "cuda":
        return

    env = _child_env()
    dev_idx = (
        sdpa_device.index
        if sdpa_device.index is not None
        else torch.cuda.current_device()
    )
    cmd = [
        sys.executable,
        "-c",
        (
            f"import torch; torch.cuda.set_device({dev_idx}); "
            "from adversarial import guard_page; guard_page.trigger_oob_read_canary()"
        ),
    ]
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            cwd=str(_SDPA_ROOT),
        )
    except subprocess.TimeoutExpired as exc:

        def _tail(val: bytes | str | None) -> str:
            if not val:
                return ""
            if isinstance(val, bytes):
                return val.decode("utf-8", errors="replace")[-1000:]
            return val[-1000:]

        stdout_tail = _tail(exc.stdout)
        stderr_tail = _tail(exc.stderr)
        raise RuntimeError(
            "vmm_guard_canary timed out after 120s without faulting; "
            "HIP VMM guard pages cannot be trusted"
            f"\nstdout tail:\n{stdout_tail}\nstderr tail:\n{stderr_tail}"
        ) from exc

    stderr = proc.stderr or ""
    if not is_fault(proc.returncode, stderr):
        raise RuntimeError(
            f"vmm_guard_canary failed to fault on OOB GPU read "
            f"(rc={proc.returncode}, expected fault rc or any of {GPU_FAULT_MARKERS!r}):\n"
            f"{stderr[-1000:]}"
        )
