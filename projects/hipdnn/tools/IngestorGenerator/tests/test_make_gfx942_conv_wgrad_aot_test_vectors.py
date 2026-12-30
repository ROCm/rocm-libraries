# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The committed golden test-vector header of hipkernel:Gfx942ConvWgradAot is what
tools/make_gfx942_conv_wgrad_aot_test_vectors.py writes from the committed instance lists and the
rocKE tree beside them, so the C++ geometry tests cannot drift from the Python adapter (no
compile, no GPU). The wgrad twin of test_make_conv_dgrad_aot_test_vectors.py."""

import json
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="the rocKE builders need numpy")

_TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(_TOOLS))

import launch_surface  # noqa: E402
import make_gfx942_conv_wgrad_aot_test_vectors as tool  # noqa: E402

_REPO = launch_surface.find_repo_root(_TOOLS)
_ROCKE = _REPO / "dnn-providers" / "hip-kernel-provider" / "rocke"
_CONFIGS = Path(__file__).resolve().parent.parent / "configs"
_HEADER = (
    _REPO / "dnn-providers/hip-kernel-provider/src/tests/engines/kernel_ingestor_engine"
    "/packs/Gfx942ConvWgradTestVectors.hpp"
)
_JOBS = min(16, os.cpu_count() or 1)


def test_the_committed_vectors_are_what_the_tool_writes(tmp_path, monkeypatch):
    instances = [
        _CONFIGS / f"gfx942_conv_wgrad_aot_{dtype}.instances.json"
        for dtype in ("fp16", "bf16")
    ]
    missing = sorted(str(p) for p in instances if not p.exists())
    if missing:
        pytest.skip(
            "DVC-tracked instance list(s) not pulled, run `dvc pull` in "
            f"{_CONFIGS}: {missing}"
        )
    # Identities embed the LLVM flavor: lower as the lists were committed.
    flavor = json.loads(instances[0].read_text(encoding="utf-8"))[0].get("llvm_flavor")
    if flavor:
        monkeypatch.setenv("ROCKE_LLVM_FLAVOR", flavor)
    before = list(sys.path)
    try:
        out = tmp_path / _HEADER.name
        argv = ["--rocke-root", str(_ROCKE), "--output", str(out)]
        argv += ["--jobs", str(_JOBS), "--instances"] + [str(p) for p in instances]
        assert tool.main(argv) == 0
    finally:
        sys.path[:] = before
    # Text, both UTF-8: the header's (c) sign is not ASCII, and a checkout's line endings
    # do not matter.
    assert out.read_text(encoding="utf-8") == _HEADER.read_text(encoding="utf-8"), (
        f"{_HEADER.name} is stale: regenerate it with "
        "tools/make_gfx942_conv_wgrad_aot_test_vectors.py"
    )


def test_the_synthetic_set_reaches_the_dw_dtype_and_i32_bounds():
    """F3's rows: an fp16 activation with an fp32 dW, and the i32 tensor and two-stage
    scratch bounds, beside the catalog-driven ones."""
    keys = {
        (p.N, p.C, p.K, p.Hi, p.Wi, p.dtype, p.dw_fp32)
        for p in tool.synthetic_problems([])
    }
    assert (2, 64, 64, 28, 28, "fp16", True) in keys
    assert (64, 256, 64, 256, 256, "fp16", False) in keys
    assert (63, 256, 64, 256, 256, "fp16", False) in keys
    assert (2, 4096, 4096, 8, 8, "bf16", False) in keys
