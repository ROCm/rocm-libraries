# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import importlib.util
import json
from pathlib import Path

import pytest

_SOURCE = Path(__file__).resolve().parents[2] / "benchmarks/gfx950/gdn/preflight_gdn_environment.py"
_SPEC = importlib.util.spec_from_file_location("gdn_preflight_image", _SOURCE)
assert _SPEC and _SPEC.loader
module = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(module)


def test_visible_image_is_hashed_directly(tmp_path):
    image = tmp_path / "image.sqsh"
    image.write_bytes(b"image")
    got = module._resolve_image_provenance(image, None)
    assert got["image_sha256"] == module._sha(image)
    assert got["provenance_file_sha256"] is None


def test_absent_image_without_provenance_fails(tmp_path):
    with pytest.raises(ValueError, match="not visible"):
        module._resolve_image_provenance(tmp_path / "missing.sqsh", None)


def test_malformed_or_mismatched_provenance_fails(tmp_path):
    expected = Path("/cluster/images/expected.sqsh")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"image_path": "/other/image.sqsh", "sha256": "bad"}))
    with pytest.raises(ValueError):
        module._resolve_image_provenance(expected, bad)

def test_complete_provenance_with_wrong_path_and_filename_reaches_mismatch(tmp_path):
    expected = Path("/cluster/images/expected.sqsh")
    provenance = tmp_path / "mismatch.json"
    provenance.write_text(json.dumps({
        "image_path": "/cluster/images/wrong.sqsh",
        "image_filename": "wrong.sqsh",
        "sha256": "b" * 64,
        "host_command": "sha256sum /cluster/images/wrong.sqsh",
        "timestamp": "2026-09-29T00:00:00Z",
    }))
    with pytest.raises(ValueError, match="path/filename mismatch"):
        module._resolve_image_provenance(expected, provenance)


def test_valid_host_provenance_is_accepted(tmp_path):
    expected = Path("/cluster/images/expected.sqsh")
    provenance = tmp_path / "image.json"
    provenance.write_text(json.dumps({"image_path": str(expected), "image_filename": expected.name, "sha256": "a" * 64, "host_command": "sha256sum /cluster/images/expected.sqsh", "timestamp": "2026-09-29T00:00:00Z"}))
    got = module._resolve_image_provenance(expected, provenance)
    assert got["image_sha256"] == "a" * 64
    assert got["provenance_file_sha256"] == module._sha(provenance)
