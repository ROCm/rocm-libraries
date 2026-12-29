# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The committed golden test-vector header of each wgrad AOT engine
(Gfx950ConvWgradAotTestVectors.hpp, Gfx1250ConvWgradAotTestVectors.hpp) is what
tools/make_conv_wgrad_aot_test_vectors.py --arch <arch> writes from rocKE's catalog
(through the enumerate tool) and the rocKE tree beside it, and it holds exactly the
instances the shipped KDPs carry, so the C++ geometry tests cannot drift from the
Python adapter or the catalog (no compile, no GPU)."""

import json
import os
import re
import sys
from pathlib import Path

# The rocKE builders need numpy, a prerequisite of every lane that runs these
# tests: imported outright, so a lane without it fails rather than skips.
import numpy  # noqa: F401
import pytest

_TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(_TOOLS))

import launch_surface  # noqa: E402
import make_conv_wgrad_aot_config as _cfg  # noqa: E402
import make_conv_wgrad_aot_test_vectors as tool  # noqa: E402

_REPO = launch_surface.find_repo_root(_TOOLS)
_ROCKE = _REPO / "dnn-providers" / "hip-kernel-provider" / "rocke"
_PROVIDER = _REPO / "dnn-providers/hip-kernel-provider/src"
_PACKS = _PROVIDER / "tests/engines/kernel_ingestor_engine/packs"
_DESCRIPTORS = _PROVIDER / "engines/kernel_ingestor_engine/descriptors/rocKE"
_JOBS = min(16, os.cpu_count() or 1)
_ARCHES = ("gfx950", "gfx1250")

# Per engine: its vectors header, where its bundle keeps the KDPs (its DVC output
# artifacts/, descriptors/README.md), and where rocKE's catalog states the LLVM flavor its identities embed.
_ENGINES = {
    "gfx950": {
        "header": _PACKS / "Gfx950ConvWgradAotTestVectors.hpp",
        "kdps": _DESCRIPTORS / "gfx950_conv_wgrad_aot" / "artifacts",
        "flavor": lambda catalog: catalog["instances"][0]["llvm_flavor"],
    },
    "gfx1250": {
        "header": _PACKS / "Gfx1250ConvWgradAotTestVectors.hpp",
        "kdps": _DESCRIPTORS / "gfx1250_conv_wgrad_aot" / "artifacts",
        "flavor": lambda catalog: catalog["defaults"]["llvm_flavor"],
    },
}


@pytest.mark.parametrize("arch", _ARCHES)
def test_the_vectors_hold_exactly_the_shipped_instances(arch):
    engine = _ENGINES[arch]
    header = engine["header"].read_text(encoding="utf-8")
    in_vectors = re.findall(r"instance_id=([0-9a-f]{40})", header)
    assert len(in_vectors) == len(set(in_vectors))
    kdps = sorted(engine["kdps"].glob("*.kdp.json"))
    if not kdps:
        pytest.skip(f"shipped KDPs not in this checkout (dvc pull): {engine['kdps']}")
    shipped = {
        kernel["kernel_source"]["spec"]["instance_id"]
        for path in kdps
        # The ws-store twins and extra / label-carried packs are not catalog packs
        # (make_conv_wgrad_aot_config.is_supplementary_pack); the vectors cover the
        # catalog.
        if not _cfg.is_supplementary_pack(path.name)
        for kernel in json.loads(path.read_text())["kernelDescriptors"]
        # The bundle's own HIP helpers (the NCHW transposes) are no rocKE instances.
        if kernel["kernel_source"]["kind"] != "hip"
    }
    assert set(in_vectors) == shipped


@pytest.mark.parametrize("arch", _ARCHES)
def test_the_committed_vectors_are_what_the_tool_writes(arch, tmp_path, monkeypatch):
    """From the instance lists the enumerate tool writes from rocKE's catalog
    (not the DVC copies, which may lag)."""
    import enumerate_conv_wgrad_aot_instances as enumerate_tool

    engine = _ENGINES[arch]
    header = engine["header"]
    # Identities embed the LLVM flavor: lower as rocKE's catalog names it.
    catalog = json.loads(
        (
            _ROCKE / f"library/dispatch/grouped_convolution_instances/{arch}_wgrad.json"
        ).read_text()
    )
    monkeypatch.setenv("ROCKE_LLVM_FLAVOR", engine["flavor"](catalog))
    before = list(sys.path)
    try:
        lists = tmp_path / "lists"
        argv = ["--arch", arch, "--output-dir", str(lists), "--jobs", str(_JOBS)]
        assert enumerate_tool.main(argv) == 0
        instances = [
            lists / enumerate_tool.instance_list(arch).format(dtype=dtype)
            for dtype in ("fp16", "bf16")
        ]
        out = tmp_path / header.name
        argv = ["--arch", arch, "--rocke-root", str(_ROCKE), "--output", str(out)]
        argv += ["--jobs", str(_JOBS), "--instances"] + [str(p) for p in instances]
        assert tool.main(argv) == 0
    finally:
        sys.path[:] = before
    assert out.read_text(encoding="utf-8") == header.read_text(encoding="utf-8"), (
        f"{header.name} is stale: regenerate it with "
        f"tools/make_conv_wgrad_aot_test_vectors.py --arch {arch}"
    )


@pytest.mark.parametrize("arch", _ARCHES)
def test_every_shipped_kernel_has_a_golden_plan(arch):
    """Each non-helper instance of the vectors serves at least one golden
    problem of its dtype, so the C++ plan of every shipped kernel is compared
    with the adapter's (the generator adds a targeted problem where the seeded
    set misses one)."""
    header = _ENGINES[arch]["header"].read_text(encoding="utf-8")
    served = re.findall(r'\}, "(fp16|bf16)", "([01]+)"', header)
    catalog = re.findall(r'\{"(fp16|bf16)", "([^"]*)"\}', header)
    for dtype in ("fp16", "bf16"):
        rows = [r for d, r in served if d == dtype]
        entries = [f for d, f in catalog if d == dtype]
        assert rows and all(len(r) == len(entries) for r in rows)
        unserved = [
            entries[i]
            for i in range(len(entries))
            if "kernel_family=2" not in entries[i]
            and not any(r[i] == "1" for r in rows)
        ]
        assert not unserved, unserved
