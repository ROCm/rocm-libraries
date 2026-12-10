# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The committed golden test-vector header of the wgrad engine is what
tools/make_conv_wgrad_aot_test_vectors.py writes from the committed instance lists
and the rocKE tree beside them, and it holds exactly the instances the shipped KDPs
carry, so the C++ geometry tests cannot drift from the Python adapter or the
catalog (no compile, no GPU)."""

import json
import os
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="the rocKE builders need numpy")

_TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(_TOOLS))

import launch_surface  # noqa: E402
import make_conv_wgrad_aot_test_vectors as tool  # noqa: E402

_REPO = launch_surface.find_repo_root(_TOOLS)
_ROCKE = _REPO / "dnn-providers" / "hip-kernel-provider" / "rocke"
_CONFIGS = Path(__file__).resolve().parent.parent / "configs"
_PROVIDER = _REPO / "dnn-providers/hip-kernel-provider/src"
_HEADER = (
    _PROVIDER
    / "tests/engines/kernel_ingestor_engine/packs/Gfx950ConvWgradAotTestVectors.hpp"
)
_BUNDLE = (
    _PROVIDER / "engines/kernel_ingestor_engine/descriptors/rocKE/gfx950_conv_wgrad_aot"
)
_JOBS = min(16, os.cpu_count() or 1)


def test_the_vectors_hold_exactly_the_shipped_instances():
    header = _HEADER.read_text(encoding="utf-8")
    in_vectors = re.findall(r"instance_id=([0-9a-f]{40})", header)
    assert len(in_vectors) == len(set(in_vectors))
    shipped = {
        kernel["kernel_source"]["spec"]["instance_id"]
        for path in _BUNDLE.glob("*.kdp.json")
        for kernel in json.loads(path.read_text())["kernelDescriptors"]
    }
    assert set(in_vectors) == shipped


def test_the_committed_vectors_are_what_the_tool_writes(tmp_path, monkeypatch):
    instances = [
        _CONFIGS / f"gfx950_conv_wgrad_aot_{dtype}.instances.json"
        for dtype in ("fp16", "bf16")
    ]
    missing = sorted(str(p) for p in instances if not p.exists())
    if missing:
        pytest.skip(
            "DVC-tracked instance list(s) not pulled, run `dvc pull` in "
            f"{_CONFIGS}: {missing}"
        )
    # Identities embed the LLVM flavor: lower as the lists were committed.
    flavor = json.loads(instances[0].read_text())[0]["llvm_flavor"]
    monkeypatch.setenv("ROCKE_LLVM_FLAVOR", flavor)
    before = list(sys.path)
    try:
        out = tmp_path / _HEADER.name
        argv = ["--rocke-root", str(_ROCKE), "--output", str(out)]
        argv += ["--jobs", str(_JOBS), "--instances"] + [str(p) for p in instances]
        assert tool.main(argv) == 0
    finally:
        sys.path[:] = before
    assert out.read_text(encoding="utf-8") == _HEADER.read_text(encoding="utf-8"), (
        f"{_HEADER.name} is stale: regenerate it with "
        "tools/make_conv_wgrad_aot_test_vectors.py"
    )
