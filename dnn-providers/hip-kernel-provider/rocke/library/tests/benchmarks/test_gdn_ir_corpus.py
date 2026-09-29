# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import importlib.util
import json
from pathlib import Path

import pytest

_SOURCE = Path(__file__).resolve().parents[1] / "test_gdn_decode_golden.py"
_SPEC = importlib.util.spec_from_file_location("gdn_ir_tool", _SOURCE)
assert _SPEC and _SPEC.loader
module = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(module)


@pytest.fixture(autouse=True)
def valid_environment(monkeypatch):
    monkeypatch.setattr(
        module,
        "validate_environment",
        lambda: {"manifest_sha256": "c" * 64},
    )


def test_ir_output_must_be_empty(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "old.ll").write_text("old")
    with pytest.raises(RuntimeError, match="not empty"):
        module._write_ir_artifacts(out, tmp_path / "manifest.json", source_revision="a" * 40)


def test_ir_baseline_and_output_must_differ(tmp_path):
    out = tmp_path / "same"
    out.mkdir()
    with pytest.raises(RuntimeError, match="must differ"):
        module._write_ir_artifacts(out, tmp_path / "manifest.json", compare_dir=out, compare_manifest=tmp_path / "base.json")


def test_ir_compare_rejects_case_set_mismatch(monkeypatch, tmp_path):
    baseline_dir = tmp_path / "base"
    baseline_dir.mkdir()
    baseline_manifest = tmp_path / "base.json"
    baseline_manifest.write_text(json.dumps({"cases": {"extra": {"file": "extra.ll"}}}))
    monkeypatch.setattr(module, "_cases", lambda: {})
    with pytest.raises(RuntimeError, match="case-set mismatch"):
        module._write_ir_artifacts(tmp_path / "post", tmp_path / "post.json", compare_dir=baseline_dir, compare_manifest=baseline_manifest, source_revision="b" * 40)


def test_ir_writer_refuses_before_lowering_or_artifact_write(monkeypatch, tmp_path):
    lowered = False

    def fail_if_called():
        nonlocal lowered
        lowered = True
        return {}

    def reject_environment():
        raise RuntimeError("GDN_ENVIRONMENT_JSON is required")

    monkeypatch.setattr(module, "_cases", fail_if_called)
    monkeypatch.setattr(module, "validate_environment", reject_environment)
    output = tmp_path / "ir"
    manifest = tmp_path / "manifest.json"

    with pytest.raises(RuntimeError, match="GDN_ENVIRONMENT_JSON is required"):
        module._write_ir_artifacts(output, manifest, source_revision="a" * 40)

    assert not lowered
    assert not output.exists()
    assert not manifest.exists()


def test_golden_writer_refuses_before_lowering_or_artifact_write(
    monkeypatch, tmp_path
):
    lowered = False

    def fail_if_called():
        nonlocal lowered
        lowered = True

    def reject_environment():
        raise RuntimeError("GDN_ENVIRONMENT_JSON is required")

    monkeypatch.setattr(module, "_build_doc", fail_if_called)
    monkeypatch.setattr(module, "validate_environment", reject_environment)
    monkeypatch.setattr(module, "_GOLDEN", tmp_path / "golden.json")

    with pytest.raises(RuntimeError, match="GDN_ENVIRONMENT_JSON is required"):
        module._main(["--write"])

    assert not lowered
    assert not module._GOLDEN.exists()
