# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Architecture and variant selection for installed per-operation reference CTests."""

from __future__ import annotations

import importlib
import os

import pytest
from rocke.tests.lanes import arch_skip_reason
from rocke.tests.run_records import note_deselection


def architecture_available(
    architecture: str,
    detected: str | None,
    targets: str = "",
) -> bool:
    """Select a processor's cohort within TheRock's requested artifact targets.

    TheRock owns family expansion. AMDGPU_FAMILIES describes build/artifact
    grouping, not reference enrollment, so do not infer coverage from its name.
    Without exact targets, select by the actual processor alone.
    """
    # TheRock supplies comma-separated artifact targets independently of its
    # broader family name. Exact targets distinguish lanes within one family.
    # Accept a CMake-style semicolon list too, so a local export cannot turn
    # matching hardware into a single unknown target and skip the suite.
    exact_targets = {
        target.strip().split(":", 1)[0].lower()
        for target in targets.replace(";", ",").split(",")
        if target.strip()
    }
    if exact_targets and architecture not in exact_targets:
        return False
    if not detected or (exact_targets and detected not in exact_targets):
        raise RuntimeError(
            f"required {architecture} GPU unavailable; detected {detected!r}"
        )
    # A supported processor may have no published reference for this operation.
    # Another processor's suite must skip before accessing its packaged bundle.
    return detected == architecture


def start_reference_session(config) -> None:
    architecture = config.getoption("--rocke-reference-arch")
    operation = config.getoption("--rocke-reference-operation")
    variant = config.getoption("--rocke-reference-variant")
    bundle = config.getoption("--rocke-reference-bundle")
    lock = config.getoption("--rocke-reference-lock")
    if (bundle or lock) and not (architecture and operation):
        raise pytest.UsageError(
            "reference bundle/lock overrides require explicit operation and architecture"
        )
    if variant and not (architecture and operation):
        raise pytest.UsageError(
            "reference variant selection requires explicit operation and architecture"
        )
    if lock and not bundle:
        raise pytest.UsageError("reference lock override requires a reference bundle")
    if not architecture and not operation:
        return
    if not architecture or not operation:
        raise pytest.UsageError(
            "reference operation and architecture must be specified together"
        )
    registry = importlib.import_module(f"{operation}_reference.architectures")
    try:
        registry.get_architecture(architecture)
    except ValueError as error:
        raise pytest.UsageError(str(error)) from error
    if variant or bundle:
        # A selected variant must be enrolled. An override replaces one
        # variant's bundle, so without a selection the architecture must have
        # only one variant.
        try:
            registry.resolve_variant(architecture, variant)
        except ValueError as error:
            raise pytest.UsageError(f"--rocke-reference-variant: {error}") from error
    from .targets import get_device_processor

    # Match the processor against artifact targets. get_device_arch() returns
    # a catalog name (e.g. gfx12-generic for gfx1200), losing that identity.
    detected = get_device_processor()
    targets = os.environ.get("AMDGPU_TARGETS", "")

    try:
        available = architecture_available(architecture, detected, targets)
    except RuntimeError as error:
        raise pytest.UsageError(str(error)) from error
    if not available:
        pytest.exit(
            f"reference suite requires {architecture}; different GPU lane "
            f"(detected {detected}, AMDGPU_TARGETS={targets!r})",
            returncode=77,
        )


def select_reference_items(config, items) -> None:
    architecture = config.getoption("--rocke-reference-arch")
    if not architecture:
        return
    variant = config.getoption("--rocke-reference-variant")
    selected, deselected = [], []
    for item in items:
        callspec = getattr(item, "callspec", None)
        params = callspec.params if callspec else {}
        case_arch = params.get("architecture")
        if case_arch not in (None, architecture):
            note_deselection(
                item,
                arch_skip_reason(
                    (case_arch,),
                    f"deselected: a {case_arch} reference case; this entry checks "
                    f"{architecture}",
                ),
            )
            deselected.append(item)
        # Only a reference slot, parametrized by both, names its variant.
        elif variant and case_arch and params.get("variant") not in (None, variant):
            note_deselection(
                item,
                f"deselected: a {params['variant']} reference variant; this entry "
                f"checks {variant}",
            )
            deselected.append(item)
        else:
            selected.append(item)
    items[:] = selected
    config.hook.pytest_deselected(items=deselected)


def gpu_skipped_exit_status(stats, exitstatus):
    """``exitstatus``, or 77 (CTest's SKIP_RETURN_CODE) when the session passed
    but no ``gpu``-marked test ran: at least one was skipped and none reached a
    pass, failure, error or xfail/xpass outcome. ``stats`` is the terminal
    reporter's outcome -> reports map."""

    def gpu(reports):
        return any("gpu" in getattr(r, "keywords", {}) for r in reports)

    ran = ("passed", "failed", "error", "xfailed", "xpassed")
    if (
        exitstatus == 0
        and gpu(stats.get("skipped", ()))
        and not any(gpu(stats.get(k, ())) for k in ran)
    ):
        return 77
    return exitstatus
