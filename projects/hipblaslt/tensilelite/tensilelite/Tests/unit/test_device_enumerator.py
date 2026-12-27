# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import argparse
from types import SimpleNamespace

import pytest

from tensilelite.Common import Architectures
from tensilelite.Common.Types import IsaVersion
from tensilelite.Toolchain import Validators
from tensilelite import run


pytestmark = pytest.mark.unit


@pytest.mark.parametrize("option", ["--device-enumerator", "--rocm-agent-enumerator"])
def test_device_enumerator_cli_aliases_share_one_value(option):
    parser = argparse.ArgumentParser()
    run.addCommonArguments(parser)

    args = parser.parse_args([option, "/selected/offload-arch"])

    assert args.device_enumerator == "/selected/offload-arch"


def test_device_enumerator_cli_defaults_to_fallback_selection():
    parser = argparse.ArgumentParser()
    run.addCommonArguments(parser)

    assert parser.parse_args([]).device_enumerator is None


def test_device_enumerator_cli_value_is_forwarded(monkeypatch):
    calls = []
    monkeypatch.setattr(
        run,
        "deviceEnumeratorCandidates",
        lambda explicit: calls.append(explicit) or ("/selected/enumerator",),
    )

    assert run._device_enumerator_candidates(
        None, "/requested/enumerator"
    ) == ("/selected/enumerator",)
    assert calls == ["/requested/enumerator"]


def test_explicit_gpu_targets_do_not_resolve_an_enumerator(monkeypatch):
    monkeypatch.setattr(
        run,
        "deviceEnumeratorCandidates",
        lambda explicit: (_ for _ in ()).throw(AssertionError("enumerator was resolved")),
    )

    assert (
        run._device_enumerator_candidates("gfx942", "/requested/enumerator") is None
    )


def test_device_enumerator_candidates_prefer_offload_arch(monkeypatch):
    calls = []

    def validate(name):
        calls.append(name)
        return f"/selected/{name}"

    monkeypatch.setattr(Validators, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(Validators.ToolchainDefaults, "inFFMEnv", False)
    monkeypatch.setattr(Validators, "validateToolchain", validate)
    monkeypatch.setattr(Validators, "isRhel8", lambda: False)

    assert Validators.deviceEnumeratorCandidates() == (
        "/selected/offload-arch",
        "/selected/amdgpu-arch",
    )
    assert calls == ["offload-arch", "amdgpu-arch"]


def test_device_enumerator_candidates_keep_amdgpu_arch_as_fallback(monkeypatch):
    calls = []

    def validate(name):
        calls.append(name)
        if name == "offload-arch":
            raise FileNotFoundError(name)
        return f"/selected/{name}"

    monkeypatch.setattr(Validators, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(Validators.ToolchainDefaults, "inFFMEnv", False)
    monkeypatch.setattr(Validators, "validateToolchain", validate)
    monkeypatch.setattr(Validators, "isRhel8", lambda: False)

    assert Validators.deviceEnumeratorCandidates() == ("/selected/amdgpu-arch",)
    assert calls == ["offload-arch", "amdgpu-arch"]


def test_detect_current_isa_tries_amdgpu_arch_after_offload_arch(monkeypatch):
    calls = []

    def ask(tool):
        calls.append(tool)
        # offload-arch answers nothing; amdgpu-arch names the device.
        return [] if tool == "/selected/offload-arch" else ["gfx942"]

    monkeypatch.setattr(Architectures, "_fromEnumerator", ask)
    monkeypatch.setattr(Architectures, "restore_steppings", lambda archs: archs)

    assert Architectures.detectGlobalCurrentISA(
        0,
        ("/selected/offload-arch", "/selected/amdgpu-arch"),
    ) == IsaVersion(9, 4, 2)
    assert calls == ["/selected/offload-arch", "/selected/amdgpu-arch"]
