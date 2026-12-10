# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Explicit structural and compiler gates excluded from normal discovery."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path

_preflight_loaded = False


def mark_preflight_loaded() -> None:
    global _preflight_loaded
    _preflight_loaded = True


def preflight_loaded() -> bool:
    return _preflight_loaded


def require_explicit_gate_entrypoint(environ: Mapping[str, str] | None = None) -> None:
    """Reject direct gate imports that bypass runner and CTest policy."""
    environment = os.environ if environ is None else environ
    enabled = environment.get("ROCKE_EXPLICIT_GATE_RUN", "").strip() == "1"
    preflight = environment.get("ROCKE_EXPLICIT_GATE_PREFLIGHT", "").strip() == "1"
    if not enabled or not preflight or not preflight_loaded():
        raise RuntimeError(
            "explicit gates must run through library/tests/run_all.py or their CTest "
            "with gate conftest enabled"
        )


def find_hsaco_tool(tool: str, *, env_var: str | None = None) -> str | None:
    """Locate an LLVM HSACO tool (env, PATH, ROCm install, pip ROCm SDK)."""
    candidates: list[str | None] = [
        os.environ.get(env_var) if env_var else None,
        shutil.which(tool),
    ]
    for root in (os.environ.get("ROCM_PATH"), os.environ.get("ROCM_HOME"), "/opt/rocm"):
        if root:
            candidates.extend(
                (
                    str(Path(root) / "llvm" / "bin" / tool),
                    str(Path(root) / "lib" / "llvm" / "bin" / tool),
                )
            )
    spec = importlib.util.find_spec("_rocm_sdk_core")
    if spec is not None and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            for exe in (f"{tool}.exe", tool):
                candidates.append(str(Path(loc) / "lib" / "llvm" / "bin" / exe))
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    return None


def validate_tool(path: str) -> str | None:
    """Why ``path`` cannot execute ``--version``, else ``None``."""
    try:
        subprocess.run(
            [path, "--version"],
            check=True,
            capture_output=True,
            timeout=60,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        return f"{type(exc).__name__}: {exc}"
    return None
