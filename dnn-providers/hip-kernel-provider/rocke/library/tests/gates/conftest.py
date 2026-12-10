# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Preflight for explicit resource-bound library gates."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import NoReturn

import pytest
from rocke.core.llvm_profile import measured_flavor_for_llvm
from rocke.runtime.comgr import loaded_compiler_info

from tests._attention_bwd_counted_cases import MFMA_ARCHS, selected_isa_arch
from tests._explicit_gate_policy import (
    configured_selection_is_partial,
    selection_is_partial,
)
from tests.gates import find_hsaco_tool, mark_preflight_loaded, validate_tool

_COMPILER_GATE = "attention_bwd_counted_compiler_gate.py"
_SCALAR_REDUCE_COMPILER_GATE = "attention_tiled_3d_scalar_reduce_compiler_gate.py"
_GATE_FILES = (
    _COMPILER_GATE,
    "attention_bwd_counted_structural_gate.py",
    _SCALAR_REDUCE_COMPILER_GATE,
)
_SENTINEL_ENV = "ROCKE_EXPLICIT_GATE_SENTINEL"


def _stop(message: str) -> NoReturn:
    """End the gate session as a failure (exit 1) at preflight: a misused
    selection or a broken toolchain fails every run of the gate, installed or
    from the source runner."""
    pytest.exit(message, returncode=1)


def _unanswered_query(
    active_flavor: str | None, targets: frozenset[str] | None
) -> str | None:
    """Which toolchain query failed, or ``None``: a broken toolchain, not
    merely another one, fails the gate."""
    if active_flavor is None:
        return "could not query the active comgr compiler flavor"
    if targets is None:
        return "could not query comgr ISA targets"
    return None


def _comgr_targets() -> frozenset[str] | None:
    """The processors the loaded COMGR has an ISA for (None: it cannot be asked)."""
    from rocke.runtime.comgr import ComgrError
    from rocke.tests.comgr import comgr_targets

    try:
        return comgr_targets()
    except ComgrError:
        return None


# What the preflight does about a broken toolchain: fail the gate.
_STOP = "stop"


def _preflight_outcome(
    active_flavor: str | None,
    comgr: str | None,
    targets: frozenset[str] | None,
    arches: tuple[str, ...],
) -> tuple[str, str] | None:
    """``(_STOP, why)`` for a broken toolchain (a query that fails, or a
    loaded compiler without a gate arch), else ``None``: the gate judges the
    loaded compiler, whichever it is."""
    if failed := _unanswered_query(active_flavor, targets):
        return _STOP, failed
    missing = [arch for arch in arches if arch not in targets]
    if missing:
        return _STOP, f"comgr {comgr} does not support {', '.join(missing)}"
    return None


def pytest_configure(config) -> None:
    """Mark that the gate's non-bypassable conftest loaded for this invocation."""
    arguments = tuple(map(str, config.invocation_params.args))
    if any(gate in argument for gate in _GATE_FILES for argument in arguments):
        mark_preflight_loaded()
        os.environ["ROCKE_EXPLICIT_GATE_PREFLIGHT"] = "1"


def _gate_invoked(session) -> bool:
    arguments = tuple(map(str, session.config.invocation_params.args))
    return any(
        gate in argument for gate in _GATE_FILES for argument in arguments
    ) or any(Path(item.path).name in _GATE_FILES for item in session.items)


def _is_direct_gate_path(argument: str) -> bool:
    """Whether an argument selects exactly one complete explicit gate file."""
    if "::" in argument:
        return False
    return argument.replace("\\", "/").rsplit("/", 1)[-1] in _GATE_FILES


def _selection_requested(config) -> bool:
    arguments = list(map(str, config.invocation_params.args))
    option = config.option
    configured = any(
        bool(getattr(option, name, False))
        for name in (
            "keyword",
            "markexpr",
            "collectonly",
            "lf",
            "failedfirst",
            "newfirst",
            "ignore",
            "ignore_glob",
            "setupplan",
            "setuponly",
            "stepwise",
            "stepwise_skip",
            "deselect",
        )
    )
    selection_arguments = [
        argument for argument in arguments if not _is_direct_gate_path(argument)
    ]
    selected_paths = [
        str(argument)
        for argument in config.args
        if not _is_direct_gate_path(str(argument))
    ]
    return (
        configured
        or bool(selected_paths)
        or selection_is_partial(selection_arguments)
        or configured_selection_is_partial(
            override_ini=getattr(option, "override_ini", ()) or (),
            plugins=getattr(option, "plugins", ()) or (),
            inifilename=getattr(option, "inifilename", None),
            environment_plugins=os.environ.get("PYTEST_PLUGINS"),
        )
    )


def pytest_deselected(items) -> None:
    """Record any plugin-driven item removal for complete-gate enforcement."""
    if items:
        config = items[0].config
        config._rocke_gate_deselected = getattr(
            config, "_rocke_gate_deselected", 0
        ) + len(items)


def pytest_sessionfinish(session, exitstatus) -> None:
    """End a session whose cases all skipped for a recorded reason
    (``_rocke_gate_skipped_for``) with exit 77, and attest that pytest created
    a real gate session for the parent runner."""
    skipped_for = getattr(session.config, "_rocke_gate_skipped_for", None)
    if skipped_for is not None and exitstatus == pytest.ExitCode.OK:
        session.exitstatus = exitstatus = 77
    output = os.environ.get(_SENTINEL_ENV, "").strip()
    if output and _gate_invoked(session):
        Path(output).write_text(
            json.dumps(
                {
                    "collected": session.testscollected,
                    "exitstatus": int(exitstatus),
                    "skipped_for": skipped_for,
                }
            ),
            encoding="utf-8",
        )


def pytest_collection_finish(session) -> None:
    """Enforce complete-gate selection and validate compiler prerequisites once."""
    if not _gate_invoked(session):
        return
    partial = os.environ.get("ROCKE_EXPLICIT_GATE_PARTIAL", "").strip() == "1"
    if (
        os.environ.get("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "").strip() != "1"
        and not partial
    ):
        _stop("complete explicit gates require disabled plugin autoload")
    if os.environ.get("ROCKE_TEST_SHARD", "").strip() and not partial:
        _stop("explicit gate sharding needs explicit partial mode")
    if _selection_requested(session.config) and not partial:
        _stop("explicit gate selection filters need explicit partial mode")
    if getattr(session.config, "_rocke_gate_deselected", 0) and not partial:
        _stop("explicit gate item deselection needs explicit partial mode")
    collected_names = {Path(item.path).name for item in session.items}
    if _SCALAR_REDUCE_COMPILER_GATE in collected_names:
        _preflight_scalar_reduce_compiler_gate(session)
    if _COMPILER_GATE not in collected_names:
        return
    from tests._attention_bwd_resources import (
        _probe_isa_inspect,
        find_objdump,
        loaded_compiler,
        validate_objdump,
    )

    selected_arch = selected_isa_arch()
    if selected_arch and not partial:
        _stop(
            f"counted ISA gate arch filter {selected_arch!r} needs explicit partial mode"
        )
    if selected_arch and selected_arch not in MFMA_ARCHS:
        _stop(f"counted ISA gate does not support arch {selected_arch!r}")
    arches = (selected_arch,) if selected_arch else MFMA_ARCHS

    try:
        info = loaded_compiler_info()
        active_flavor = (
            measured_flavor_for_llvm(info.llvm_version[0])
            if info is not None and info.llvm_version is not None
            else None
        )
        comgr = loaded_compiler()
        targets = _comgr_targets()
    except Exception as exc:  # noqa: BLE001 - one gate-level diagnostic
        _stop(f"counted ISA gate toolchain preflight failed: {exc}")
    outcome = _preflight_outcome(active_flavor, comgr, targets, arches)
    if outcome is not None:
        _stop(f"counted ISA gate {outcome[1]}")
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(
            "counted-compiler-toolchain: "
            f"flavor={active_flavor} comgr={comgr} arches={','.join(arches)}"
        )
    objdump = find_objdump()
    if objdump is None:
        _stop("counted ISA gate needs llvm-objdump")
    if gap := validate_objdump(objdump):
        _stop(f"counted ISA gate llvm-objdump is unusable: {gap}")
    try:
        _probe_isa_inspect()
    except Exception as exc:  # noqa: BLE001 - one gate-level diagnostic
        _stop(f"counted ISA gate cannot load disassembly support: {exc}")


def _preflight_scalar_reduce_compiler_gate(session) -> None:
    """Validate comgr (gfx950) and HSACO disassembly tools once for the gate."""
    from tests._attention_bwd_resources import loaded_compiler

    arches = ("gfx950",)
    try:
        info = loaded_compiler_info()
        active_flavor = (
            measured_flavor_for_llvm(info.llvm_version[0])
            if info is not None and info.llvm_version is not None
            else None
        )
        comgr = loaded_compiler()
        targets = _comgr_targets()
    except Exception as exc:  # noqa: BLE001 - one gate-level diagnostic
        _stop(f"scalar-reduce compiler gate toolchain preflight failed: {exc}")
    outcome = _preflight_outcome(active_flavor, comgr, targets, arches)
    if outcome is not None:
        _stop(f"scalar-reduce compiler gate {outcome[1]}")
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(
            "scalar-reduce-compiler-toolchain: "
            f"flavor={active_flavor} comgr={comgr} arches={','.join(arches)}"
        )
    for tool, env_var in (
        ("llvm-objdump", "LLVM_OBJDUMP"),
        ("llvm-readelf", "LLVM_READELF"),
    ):
        path = find_hsaco_tool(tool, env_var=env_var)
        if path is None:
            _stop(f"scalar-reduce compiler gate needs {tool}")
        if gap := validate_tool(path):
            _stop(f"scalar-reduce compiler gate {tool} is unusable: {gap}")
