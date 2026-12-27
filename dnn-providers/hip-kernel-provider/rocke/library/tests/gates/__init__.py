# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Explicit structural and compiler gates excluded from normal discovery."""

from __future__ import annotations

import os
from collections.abc import Mapping

from tests._attention_bwd_resources import find_objdump, validate_objdump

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
