# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The request assumptions of the size model as data, and a stated request evaluated as stated."""

import json
import math
import re
from pathlib import Path

import pytest
from kintsugi.advisor import models
from kintsugi.advisor.zeroshot import conditions
from kintsugi.mcp.server import Server

from . import zeroshot_fakes as fakes
from .test_mechanized import build


def test_the_assumptions_name_predicates_and_constants_of_the_runtime():
    record = models.request_assumptions()
    assert record["schema"] == models.ASSUMPTIONS_SCHEMA and json.dumps(record)
    names = [item["name"] for item in record["assumptions"]]
    assert names == ["storage", "beta", "c_equals_d", "alpha", "workspace_bytes"]
    known = set(conditions.runtime_predicates())
    task = conditions._text("task_predicates")
    for item in record["assumptions"]:
        for predicate in item["predicates"]:
            assert predicate in known or f"struct {predicate} " in task, predicate
    define = re.search(r"#define MAX_GSU_WORKSPACE_SIZE ([\d *]+)", task).group(1)
    assert models.MAX_GSU_WORKSPACE == math.prod(int(v) for v in define.split("*"))
    reads = {
        "storage": "storage",
        "beta": "beta",
        "c_equals_d": "c_equals_d",
        "alpha": "alpha",
    }
    for item in record["assumptions"]:
        if item["name"] in reads:  # every predicate it names reads that request property
            assert set(item["predicates"]) <= set(conditions.predicate_reads(reads[item["name"]]))


def test_outside_assumptions_names_what_a_request_steps_out_of():
    size = {"m": 10, "n": 20, "k": 30, "batch": 1}
    assert models.outside_assumptions(size) == []
    assert models.outside_assumptions(dict(size, lda=10, ldb=30)) == []  # stated, still packed
    assert models.outside_assumptions(dict(size, lda=16)) == ["storage"]
    assert models.outside_assumptions(dict(size, lda=30), {"TransposeA": True}) == []
    assert models.outside_assumptions(dict(size, stride_c=999)) == ["storage"]
    assert models.outside_assumptions(dict(size, stride_a=0)) == ["storage"]  # zero is stated
    assert models.outside_assumptions(dict(size, stride_a=None, lda=None)) == []  # not stated
    assert models.outside_assumptions(dict(size, stride_a=10 * 30)) == []  # the packed stride
    assert models.outside_assumptions(dict(size, beta=0.5, c_equals_d=False)) == [
        "beta",
        "c_equals_d",
    ]
    assert models.outside_assumptions(dict(size, beta=0.5, c_equals_d=True)) == ["beta"]
    assert models.outside_assumptions(dict(size, c_equals_d=False)) == []  # C is not read
    assert models.outside_assumptions(dict(size, alpha_source="device")) == ["alpha"]
    assert models.outside_assumptions(dict(size, workspace_bytes=1 << 20)) == ["workspace_bytes"]
    assert models.outside_assumptions(dict(size, beta=0, alpha=2.0)) == []


def _admits(solution, **request):
    problem = {"m": 4096, "n": 4096, "k": 64, "batch": 1, **request}
    header = {"TransposeA": False, "TransposeB": False}
    types = models.Types.of({"DataType": 4, "DestDataType": 4, "ComputeDataType": 4})
    return models.not_applicable(solution, problem, types, header)


def test_the_size_model_evaluates_a_request_as_stated():
    types = models.Types.of({"DataType": 4, "DestDataType": 4, "ComputeDataType": 4})
    problem = {"m": 64, "n": 64, "k": 64, "batch": 1}
    packed = models.arithmetic_intensity(problem, types)
    width = models.TYPE_BYTES.get(types.d, 2)
    # as in ContractionProblemGemm, beta*C joins the flops and C is read as well as written
    flops, size = 2 * 64**3 + 2 * 64**2, (2 * 64 * 64 + 2 * 64 * 64) * width
    assert models.arithmetic_intensity(dict(problem, beta=0.5), types) == flops / size < packed
    band = {"AssertAIGreaterThanEqual": packed - 0.01}
    assert _admits(band, m=64, n=64) is None
    assert _admits(band, m=64, n=64, beta=0.5) == f"AssertAIGreaterThanEqual {packed - 0.01}"
    loads = {"BufferLoad": True, "MacroTile0": 64, "MacroTile1": 64, "DepthU": 64}
    assert _admits(loads) is None and _admits(loads, lda=4096 + 3) is None
    assert _admits(loads, lda=1 << 30) == "BufferLoadOffsetLimitCheck A"
    assert _admits(loads, beta=1.0, ldc=1 << 30) == "BufferLoadOffsetLimitCheck_Beta"
    assert _admits(loads, ldc=1 << 30) is None  # with beta zero C is not read
    stores = {"BufferStore": True, "MacroTile1": 64}
    assert _admits(stores, ldd=1 << 30) == "BufferStoreOffsetLimitCheck"
    pinned = {"AssertStrideAEqual": {1: 4096}, "AssertStrideBMultiple": {1: 4}}
    assert _admits(pinned) is None and _admits(pinned, beta=1.0) is None
    assert _admits(pinned, lda=4099) == "AssertStrideAEqual 1=4096"
    assert _admits(pinned, ldb=66) == "AssertStrideBMultiple 1%4"
    assert _admits({"AssertAlphaValue": 1}, alpha=2.0) == "AlphaValue 1"
    assert _admits({"AssertAlphaValue": 1}, alpha=1) is None
    header = {"TransposeA": False, "TransposeB": False, "UseBeta": False}
    assert models.not_applicable({}, dict(problem, beta=1.0), types, header) == "BetaZero"


def test_stated_strides_are_kept_as_stated_and_read_by_every_stride_assertion():
    problem = {"m": 64, "n": 64, "k": 64, "batch": 2}
    assert models.request_strides(problem, {})["a"] == (1, 64, 4096)
    assert models.request_strides(dict(problem, stride_a=0), {})["a"] == (1, 64, 0)
    assert models.request_strides(dict(problem, stride_a=None, lda=None), {})["a"] == (1, 64, 4096)
    assert models.request_strides(dict(problem, lda=70), {})["a"] == (1, 70, 70 * 64)
    assert models.request_strides(problem, {"TransposeA": True})["a"] == (1, 64, 64 * 64)
    # an assertion on the batch stride reads the stated one, zero included
    batch_stride = {"AssertStrideAEqual": {2: 4096}}
    assert _admits(batch_stride, m=64, n=64, batch=2, alpha_source="host") is None
    assert _admits(batch_stride, m=64, n=64, batch=2, stride_a=0) == "AssertStrideAEqual 2=4096"
    # any stated property makes the request a stated one, so its packed strides are read
    pinned = {"AssertStrideAEqual": {1: 100}}
    assert _admits(pinned) is None  # sizes only, so the assumed request
    assert _admits(pinned, alpha_source="host", lda=4096) == "AssertStrideAEqual 1=100"
    for name, (operand, kind) in models.STRIDE_ASSERTIONS.items():
        refused = _admits({name: {1: 7}}, **{f"ld{operand}": 4096})
        assert refused == f"{name} 1{'=' if kind == 'equal' else '%'}7", name


def test_the_split_workspace_is_counted_as_the_runtime_counts_it(monkeypatch):
    kernel = {"GlobalSplitU": 2, "_WorkspaceSizePerElemC": 4, "MacroTile0": 128, "MacroTile1": 128}
    problem = {"m": 130, "n": 128, "k": 4096, "batch": 3}
    # in whole tiles, ceil(130/128) * ceil(128/128) * split * batch * tile bytes
    assert models.required_workspace(kernel, problem, {}) == 2 * 1 * 2 * 3 * 128 * 128 * 4
    assert models.required_workspace(dict(kernel, GlobalSplitU=1), problem, {}) == 0
    assert models.required_workspace(kernel, problem, {}, stream_k=True) == 0
    with pytest.raises(models.ReplayUnavailable, match="custom kernel"):
        models.required_workspace(dict(kernel, CustomKernel={"name": "x"}), problem, {})
    generated = dict(kernel, CustomKernel={"name": "Cijk_Ailk_Bljk", "generated": True})
    assert models.required_workspace(generated, problem, {}) == 2 * 1 * 2 * 3 * 128 * 128 * 4
    with pytest.raises(models.ReplayUnavailable, match="no macro tile"):
        models.required_workspace({"GlobalSplitU": 2, "_WorkspaceSizePerElemC": 4}, problem, {})
    # an automatic split is resolved, not taken as admitted
    automatic = dict(kernel, GlobalSplitU=-1)
    seen = []

    def resolved(solution, problem_type, compute_units, m, n, batch, k):
        seen.append((compute_units, m, n, batch, k))
        return 64

    monkeypatch.setattr(models, "automatic_split", resolved)
    small = {"m": 128, "n": 128, "k": 4096, "batch": 1, "compute_units": 64}
    assert models.required_workspace(automatic, small, {}) == 4 << 20
    assert seen == [(64, 128, 128, 1, 4096)]
    assert _admits(automatic, m=128, n=128, k=4096, workspace_bytes=1 << 20).startswith(
        "WorkspaceCheck: the split workspace 4194304 exceeds the request's 1048576"
    )
    assert _admits(automatic, m=128, n=128, k=4096, workspace_bytes=4 << 20) is None
    assert _admits(automatic, m=128, n=128, k=4096) is None  # no workspace stated, so admitted
    monkeypatch.setattr(models, "automatic_split", lambda *_: 1)
    assert models.required_workspace(automatic, small, {}) == 0


# The resolver binds the kernel with TensileLite's size mapping before it looks at the CU count.
@pytest.mark.generator
def test_an_automatic_split_that_cannot_be_resolved_gives_no_verdict():
    kernel = {"GlobalSplitU": -1, "_WorkspaceSizePerElemC": 4, "MacroTile0": 128, "MacroTile1": 128}
    with pytest.raises(models.ReplayUnavailable, match="automatic split unresolved"):
        _admits(kernel, workspace_bytes=1 << 20)  # no CU count, no launch mapping


def test_origami_grid_selection_resolves_an_automatic_split(monkeypatch):
    from tensilelite.Kintsugi import automatic
    from tensilelite.Kintsugi.automatic import AutomaticSplit

    package = automatic._origami()
    if package is None:
        pytest.skip("requires the origami Python package (rocm-origami)")
    # What the resolver converts the CU count HIP reports with.
    if not all(
        hasattr(package.hardware_t, name) for name in ("get_simds_per_cu", "OCCUPANCY_SIMDS")
    ):
        pytest.skip("requires the origami Python package (rocm-origami) with simds_per_cu")

    # a 128 x 128 half-precision kernel of depth 16 on a 64-CU gfx942
    launch = AutomaticSplit(
        tile_rows=128,
        tile_columns=128,
        depth_u=16,
        compute_units=64,
        architecture="gfx942",
        a_dtype="Half",
        mi_dtype="Half",
    )
    bound = []
    monkeypatch.setattr(
        AutomaticSplit,
        "bind",
        classmethod(lambda cls, solution, units: bound.append(units) or launch),
    )
    kernel = {"GlobalSplitU": -1, "_WorkspaceSizePerElemC": 4, "MacroTile0": 128, "MacroTile1": 128}
    problem = {"m": 128, "n": 128, "k": 4096, "batch": 1, "compute_units": 64}
    # one tile has 256 DepthU steps, and Origami keeps eight steps per split
    assert models.automatic_split(kernel, {}, 64, 128, 128, 1, 4096) == 32
    assert models.required_workspace(kernel, problem, {}) == 2 << 20  # 32 tiles of 64 KiB
    assert bound == [64, 64]
    # The runtime gives each of the 64 CUs a split of four steps (it keeps three) and requires
    # 4 MiB, so it refuses a 3 MiB workspace that the replay admits.
    assert _admits(kernel, m=128, n=128, k=4096, compute_units=64, workspace_bytes=3 << 20) is None
    assert _admits(kernel, m=128, n=128, k=4096, compute_units=64, workspace_bytes=1 << 20)
    assert not _admits(kernel, m=128, n=128, k=4096, compute_units=64, workspace_bytes=4 << 20)


def test_the_job_records_the_assumptions(tmp_path, monkeypatch):
    fakes.install(monkeypatch)
    job = build(Server(tmp_path, library_free=True))
    assert job["result"]["request_assumptions"] == models.request_assumptions()
    frozen = fakes.load(Path(job["result"]["out_dir"]) / "zero-shot-job.json")
    assert frozen["request_assumptions"]["assumptions"][1]["assumed"] == 0  # beta
