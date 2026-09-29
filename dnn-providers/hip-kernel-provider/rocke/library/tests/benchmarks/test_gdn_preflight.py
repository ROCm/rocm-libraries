# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import importlib.util
from pathlib import Path

import pytest

_SOURCE = Path(__file__).resolve().parents[2] / "benchmarks/gfx950/gdn/preflight_gdn_environment.py"
_SPEC = importlib.util.spec_from_file_location("gdn_preflight", _SOURCE)
assert _SPEC and _SPEC.loader
module = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(module)


def test_requires_full_revision():
    with pytest.raises(ValueError, match="40-hex"):
        module._validate_revision("abc123")


def test_hardware_requires_exactly_one_gpu_and_known_uuid(monkeypatch):
    class Cuda:
        @staticmethod
        def device_count(): return 2
    class Torch:
        cuda = Cuda()
    with pytest.raises(RuntimeError, match="exactly one visible GPU"):
        module._hardware_facts(Torch())

    class Props:
        name = "AMD Instinct MI355X"
        uuid = None
    Cuda.device_count = staticmethod(lambda: 1)
    Cuda.get_device_properties = staticmethod(lambda _: Props())
    with pytest.raises(RuntimeError, match="GPU UUID"):
        module._hardware_facts(Torch())

def test_bootstrap_installs_into_explicit_target(monkeypatch, tmp_path):
    wheel_dir = tmp_path / "wheels"
    wheel_dir.mkdir()
    (wheel_dir / "pytest-1-py3-none-any.whl").write_bytes(b"wheel")
    target = tmp_path / "pydeps"
    calls = []

    def fake_run(command, **_):
        calls.append(command)
        target.mkdir(exist_ok=True)
        (target / "pytest").mkdir()
        class Result:
            stdout = "installed"
            stderr = ""
        return Result()

    monkeypatch.setattr(module, "_run", fake_run)
    versions = iter((None, "1.0"))
    monkeypatch.setattr(module, "_pytest_version_from_target", lambda path: next(versions))
    result = module._bootstrap_pytest(wheel_dir, target)
    assert "--no-index" in calls[0]
    assert calls[0][calls[0].index("--target") + 1] == str(target)
    assert result["target"] == str(target.resolve())
    assert result["version"] == "1.0"


def test_bootstrap_rejects_missing_wheel_and_wrong_target(tmp_path):
    wheel_dir = tmp_path / "empty"
    wheel_dir.mkdir()
    with pytest.raises(RuntimeError, match="no wheels"):
        module._bootstrap_pytest(wheel_dir, tmp_path / "target")
    wheel_dir.joinpath("pytest-1-py3-none-any.whl").write_bytes(b"wheel")
    wrong = tmp_path / "file"
    wrong.write_text("not a directory")
    with pytest.raises(RuntimeError, match="target"):
        module._bootstrap_pytest(wheel_dir, wrong)

def test_existing_target_requires_recorded_content_hash(monkeypatch, tmp_path):
    wheel_dir = tmp_path / "wheels"
    wheel_dir.mkdir()
    (wheel_dir / "pytest.whl").write_bytes(b"wheel")
    target = tmp_path / "target"
    target.mkdir()
    (target / "pytest.py").write_text("clean")
    monkeypatch.setattr(module, "_pytest_version_from_target", lambda _: "1.0")
    result = module._bootstrap_pytest(wheel_dir, target)
    assert result["content_sha256"] == module._tree_sha(target)
    (target / "pytest.py").write_text("tampered")
    assert module._tree_sha(target) != result["content_sha256"]


def test_tampered_manifest_does_not_probe_manifest_target(monkeypatch, tmp_path):
    manifest = tmp_path / "environment.json"
    manifest.write_text('{"pytest_target":"/attacker/path","manifest_sha256":"bad"}')
    called = []
    monkeypatch.setattr(module, "_pytest_version_from_target", lambda path: called.append(path))
    with pytest.raises(ValueError, match="SHA-256"):
        module.validate(manifest, "a" * 40)
    assert called == []
