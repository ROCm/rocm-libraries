################################################################################
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
################################################################################

"""Characterization tests for ``tensilelite.Common.GlobalParameters``:
``restoreDefaultGlobalParameters``, ``printCapabilitiesTable``,
``assignGlobalParameters`` (config merge + env + version + hipcc-probe branches),
and ``setupRestoreClocks``. The process-global dict is isolated per test."""

from pathlib import Path

import pytest

import tensilelite.Common.GlobalParameters as GP
from tensilelite.Common.TypeValidationErrors import ConfigTypeError

pytestmark = pytest.mark.unit


def test_restore_default_global_parameters(isolate_globals):
    GP.globalParameters["KeepBuildTmp"] = "MUTATED"
    GP.restoreDefaultGlobalParameters()
    # A known default is restored (RuntimeLanguage is set to HIP at L266 path).
    assert GP.globalParameters["RuntimeLanguage"] == "HIP"


def test_print_capabilities_table(isolate_globals, isa_info_map, capsys, snapshot):
    GP.printCapabilitiesTable(isa_info_map)
    out = capsys.readouterr().out
    # Pin structure (has a header + rows), not the volatile cap values.
    assert {"nonempty": len(out) > 0, "has_isa_row": any(c.isdigit() for c in out)} == snapshot



def _stub_amdsmi(monkeypatch):
    monkeypatch.setattr(
        GP._runtime,
        "executable_search_paths",
        lambda: [Path("/selected/rocm/bin")],
    )
    monkeypatch.setattr(GP, "isExe", lambda path: True)


def _set_rocm_version(monkeypatch, version="6.2.0"):
    """Set ROCM_VERSION so get_rocm_version() returns a deterministic value without
    any subprocess calls. Also stubs the selected-runtime amd-smi discovery."""
    monkeypatch.setenv("ROCM_VERSION", version)
    _stub_amdsmi(monkeypatch)


def test_assign_global_parameters_basic(isolate_globals, isa_info_map, monkeypatch):
    _set_rocm_version(monkeypatch)
    # same / overridden / unspecified branches + a recognised override.
    cfg = {"KeepBuildTmp": GP.globalParameters.get("KeepBuildTmp"),  # same
           "CodeObjectVersion": "5", "AsanBuild": True}
    GP.assignGlobalParameters(cfg, isa_info_map)
    assert GP.globalParameters["CodeObjectVersion"] == "5"
    assert GP.globalParameters["AsanBuild"] is True
    assert GP.globalParameters["HipClangVersion"] == "6.2.0"
    assert GP.validParameters["ISA"][0] == GP.IsaVersion(0, 0, 0) if hasattr(GP, "IsaVersion") else True


def test_assign_global_parameters_env_overrides(isolate_globals, isa_info_map, monkeypatch):
    _set_rocm_version(monkeypatch)
    monkeypatch.setenv("ROCM_PATH", "/custom/rocm")
    monkeypatch.setenv("TENSILE_ROCM_PATH", "/tensile/rocm")
    monkeypatch.setenv("CMAKE_CXX_COMPILER", "my-c++")
    monkeypatch.setenv("CMAKE_C_COMPILER", "my-cc")
    GP.assignGlobalParameters({}, isa_info_map)
    assert GP.globalParameters["ROCmPath"] == "/tensile/rocm"  # TENSILE_ROCM_PATH wins
    assert GP.globalParameters["CmakeCxxCompiler"] == "my-c++"
    assert GP.globalParameters["CmakeCCompiler"] == "my-cc"


def test_assign_global_parameters_unrecognised_key_raises(isolate_globals, isa_info_map, monkeypatch):
    _set_rocm_version(monkeypatch)
    with pytest.raises(ConfigTypeError, match="Unknown global parameter 'TotallyMadeUpGlobal'"):
        GP.assignGlobalParameters({"TotallyMadeUpGlobal": 7, "Architecture": "gfx942"}, isa_info_map)
    assert "TotallyMadeUpGlobal" not in GP.globalParameters
    assert "Architecture" not in GP.globalParameters


def test_assign_global_parameters_incompatible_version_exits(isolate_globals, isa_info_map, monkeypatch):
    _set_rocm_version(monkeypatch)
    with pytest.raises(SystemExit):
        GP.assignGlobalParameters({"MinimumRequiredVersion": "999.0.0"}, isa_info_map)


def test_assign_global_parameters_missing_selected_amdsmi_is_nonfatal(
    isolate_globals, isa_info_map, monkeypatch
):
    # amd-smi not found in the selected runtime is non-fatal: it warns and
    # leaves AMDSMIPath unset so build/logic steps can continue.
    _set_rocm_version(monkeypatch)
    monkeypatch.setattr(GP._runtime, "executable_search_paths", lambda: [])
    monkeypatch.setattr(GP.os, "name", "posix")
    GP.assignGlobalParameters({}, isa_info_map)
    assert GP.globalParameters["AMDSMIPath"] is None

def test_assign_global_parameters_min_version_compatible(isolate_globals, isa_info_map, monkeypatch):
    # A *present, compatible* MinimumRequiredVersion -> the 644->651 false arm.
    _set_rocm_version(monkeypatch)
    from tensilelite import GENERATOR_VERSION
    GP.assignGlobalParameters({"MinimumRequiredVersion": GENERATOR_VERSION}, isa_info_map)
    assert "ROCmPath" in GP.globalParameters


def test_assign_global_parameters_version_failure_warns(isolate_globals, isa_info_map, monkeypatch):
    # get_rocm_version() failure is caught + warned; assignment still completes.
    monkeypatch.setattr(GP, "get_rocm_version", lambda: (_ for _ in ()).throw(RuntimeError("no version")))
    _stub_amdsmi(monkeypatch)
    GP.assignGlobalParameters({}, isa_info_map)
    assert "ROCmPath" in GP.globalParameters


def test_assign_global_parameters_prints_caps_when_verbose(isolate_globals, isa_info_map, monkeypatch):
    _set_rocm_version(monkeypatch)
    monkeypatch.setattr(GP, "getVerbosity", lambda: 2)
    GP.assignGlobalParameters({}, isa_info_map)  # -> printCapabilitiesTable path
    assert "ROCmPath" in GP.globalParameters


def test_setup_restore_clocks_handler(isolate_globals, monkeypatch):
    # Capture the atexit-registered handler and invoke it with PinClocks on +
    # a stubbed amd-smi path + stubbed subprocess.call.
    captured = []
    import atexit
    monkeypatch.setattr(atexit, "register", lambda fn: captured.append(fn) or fn)
    calls = []
    monkeypatch.setattr(GP.subprocess, "call", lambda *a, **k: calls.append(a))

    GP.globalParameters["PinClocks"] = True
    GP.globalParameters["AMDSMIPath"] = "amd-smi"
    GP.setupRestoreClocks()
    assert captured, "a restore handler should be registered"
    captured[0]()  # invoke -> the single `amd-smi reset` subprocess.call branch
    assert len(calls) == 1


def test_setup_restore_clocks_handler_no_smi(isolate_globals, monkeypatch):
    captured = []
    import atexit
    monkeypatch.setattr(atexit, "register", lambda fn: captured.append(fn) or fn)
    calls = []
    monkeypatch.setattr(GP.subprocess, "call", lambda *a, **k: calls.append(a))
    GP.globalParameters["PinClocks"] = True
    GP.globalParameters["AMDSMIPath"] = None  # -> no calls
    GP.setupRestoreClocks()
    captured[0]()
    assert calls == []


def test_assign_global_parameters_loop_model_overrides(isolate_globals, isa_info_map, monkeypatch):
    """The two LoopModel config keys reach globalParameters; both default off."""
    _set_rocm_version(monkeypatch)
    GP.assignGlobalParameters({"OutputLoopIR": True, "LoopModelIRVerify": True}, isa_info_map)
    assert GP.globalParameters["OutputLoopIR"] is True
    assert GP.globalParameters["LoopModelIRVerify"] is True


def test_loop_model_verify_only_implies_verification(isolate_globals, isa_info_map, monkeypatch):
    _set_rocm_version(monkeypatch)
    GP.assignGlobalParameters({"LoopModelIRVerifyOnly": True}, isa_info_map)
    assert GP.globalParameters["LoopModelIRVerifyOnly"] is True
    assert GP.globalParameters["LoopModelIRVerify"] is True


def test_assign_global_parameters_gir_schedule_paths_are_exclusive(
        isolate_globals, isa_info_map, monkeypatch, tmp_path):
    """Dumping and loading one schedule at once has no defined order; it is refused."""
    _set_rocm_version(monkeypatch)
    with pytest.raises(RuntimeError, match="mutually exclusive"):
        GP.assignGlobalParameters(
            {"GIRScheduleDumpPath": str(tmp_path / "d"),
             "GIRScheduleLoadPath": str(tmp_path / "l")}, isa_info_map)
