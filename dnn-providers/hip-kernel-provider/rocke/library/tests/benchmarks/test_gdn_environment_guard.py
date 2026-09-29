# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

_SOURCE = (
    Path(__file__).resolve().parents[2]
    / "benchmarks/gfx950/gdn/environment_guard.py"
)
_SPEC = importlib.util.spec_from_file_location("gdn_environment_guard", _SOURCE)
assert _SPEC is not None and _SPEC.loader is not None
guard = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(guard)


def test_environment_manifest_is_required(monkeypatch):
    monkeypatch.delenv("GDN_ENVIRONMENT_JSON", raising=False)
    monkeypatch.setenv("AICK2294_APPROVED_IMPLEMENTATION_REVISION", "a" * 40)

    with pytest.raises(RuntimeError, match="GDN_ENVIRONMENT_JSON is required"):
        guard.validate_environment()


def test_approved_revision_must_be_lowercase_full_sha(monkeypatch, tmp_path):
    monkeypatch.setenv("GDN_ENVIRONMENT_JSON", str(tmp_path / "environment.json"))
    monkeypatch.setenv("AICK2294_APPROVED_IMPLEMENTATION_REVISION", "A" * 40)

    with pytest.raises(RuntimeError, match="40 lowercase hexadecimal"):
        guard.validate_environment()


def test_validator_result_and_failure_are_propagated(monkeypatch, tmp_path):
    manifest_path = tmp_path / "environment.json"
    revision = "b" * 40
    monkeypatch.setenv("GDN_ENVIRONMENT_JSON", str(manifest_path))
    monkeypatch.setenv("AICK2294_APPROVED_IMPLEMENTATION_REVISION", revision)
    expected = {"source_revision": revision, "manifest_sha256": "c" * 64}

    class Loader:
        @staticmethod
        def exec_module(module):
            module.validate = lambda path, approved: expected

    monkeypatch.setattr(
        guard.importlib.util,
        "spec_from_file_location",
        lambda *_: SimpleNamespace(loader=Loader()),
    )
    monkeypatch.setattr(
        guard.importlib.util,
        "module_from_spec",
        lambda _: SimpleNamespace(),
    )

    assert guard.validate_environment() == expected

    class FailingLoader:
        @staticmethod
        def exec_module(module):
            def fail(*_):
                raise ValueError("validator rejected manifest")

            module.validate = fail

    monkeypatch.setattr(
        guard.importlib.util,
        "spec_from_file_location",
        lambda *_: SimpleNamespace(loader=FailingLoader()),
    )
    with pytest.raises(ValueError, match="validator rejected manifest"):
        guard.validate_environment()
