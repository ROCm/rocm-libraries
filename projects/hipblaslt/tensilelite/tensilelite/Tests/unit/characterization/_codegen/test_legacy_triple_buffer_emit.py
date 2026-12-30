# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Kernels written without the loop model that ask for TDMPlusLdsBuf's third LDS buffer all emit:
GIR owns the ones it can order, and the others fall back to two buffers. Each config here has a
kernel that once failed to emit, or stopped the build, because GIR owned it without being able to
order it. CPU-only."""

import os

import pytest
import yaml

from config_harness import emit_kernels_from_config
from tensilelite.Common.GlobalParameters import defaultGlobalParameters
from tensilelite.Components.GirFrame import Families, Mode

pytestmark = pytest.mark.unit

_COMMON = "tensilelite/Tests/common"
_BF16 = "gemm/gfx12/bf16_gfx1250"
_DEFAULTS = {"StinkyTofuGirFrameMode": defaultGlobalParameters["StinkyTofuGirFrameMode"]}
#: The shape a tdm3 kernel needs, chosen where a config sweeps the parameter.
_SHAPE = {"PrefetchGlobalRead": 2, "PrefetchAcrossPersistent": 0, "ScheduleIterAlg": 4}


def _forced(name, problem, tmp_path, only, force):
    """The config `name` with TDMPlusLdsBuf and the parameters of `force` set in `problem`, written
    under `tmp_path`. `only` gives the one value to keep of a parameter the config sweeps."""
    force = {"TDMPlusLdsBuf": 1, **(force or {})}
    with open(os.path.join(_COMMON, name + ".yaml"), encoding="utf-8") as source:
        config = yaml.safe_load(source)
    for group in config["BenchmarkProblems"][problem][1:]:
        for section in ("BenchmarkCommonParameters", "ForkParameters"):
            for entry in group.get(section) or []:
                for key in force:
                    entry.pop(key, None)
                entry.update({key: [value] for key, value in {**_SHAPE, **(only or {})}.items()
                              if value in (entry.get(key) or [])})
            if group.get(section):
                group[section] = [entry for entry in group[section] if entry]
        group["ForkParameters"] = (group.get("ForkParameters") or []) \
            + [{key: [value]} for key, value in force.items()]
    path = tmp_path / (os.path.basename(name) + ".yaml")
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return str(path)


def _emit(name, problem, tmp_path, limit, only=None, force=None):
    """`(kernel, error)` of each kernel of `problem` written without the loop model."""
    results = emit_kernels_from_config(_forced(name, problem, tmp_path, only, force),
                                       limit=limit, arch="gfx1250", canonical=False,
                                       problem_index=problem,
                                       global_overrides=_DEFAULTS, with_kernels=True)
    return [(kernel, err) for _base, _src, err, kernel in results
            if not kernel.get("UseLoopModel")]


@pytest.mark.parametrize("name, problem", [
    # One ds_load reads a tensor fill and another wave's ds_store.
    (_BF16, 0),
    # A 192-bit LDS load is split in two.
    ("streamk/gfx1250/core/sk_mxf8b6gemm_tdm", 0),
])
def test_a_tdm3_kernel_gir_owns_emits(tmp_path, name, problem):
    emitted = _emit(name, problem, tmp_path, limit=1)
    assert [err for _kernel, err in emitted if err] == []
    owned = [kernel for kernel, _err in emitted if Families.classify(kernel) == Families.TDM3]
    assert owned
    assert all(Mode.girFrameMode(kernel) == Mode.OWN for kernel in owned)


def test_an_owned_tdm3_kernel_that_reads_two_sub_iterations_ahead_emits(tmp_path):
    """The read address moves to the next buffer once a trip, and so must the token: with a second
    move the second sub-iteration would name a buffer it does not read, which K6 refuses."""
    emitted = _emit("gemm/gfx12/tdm_3lds_buffers_gfx1250", 0, tmp_path, limit=1,
                    force={"MatrixInstruction": [16, 16, 32, 1, 1, 2, 2, 2, 2], "DepthU": 256,
                           "PrefetchLocalRead": 2})
    [(kernel, err)] = emitted
    assert err == 0 and Mode.girFrameMode(kernel) == Mode.OWN
    assert (kernel["PrefetchLocalRead"], kernel["NumLdsBlk"]) == (2, 3)


def test_an_owned_tdm3_kernel_with_store_remap_emits(tmp_path):
    """storeRemap writes the result into LDS with ds_stores, batch after batch. The WAR fences of
    two batches have no tensor fill between them, only those stores."""
    only = {"MatrixInstruction": [16, 16, 32, 1, 1, 4, 4, 2, 2],
            "Groups": [{"SourceSwap": False}, {"StoreRemapVectorWidth": -1},
                       {"VectorWidthA": 1}, {"VectorWidthB": 1}]}
    emitted = _emit(_BF16, 2, tmp_path, limit=8, only=only)
    assert [err for _kernel, err in emitted if err] == []
    assert any(kernel["StoreRemapVectorWidth"] and kernel["NumLdsBlk"] == 3
               and Mode.girFrameMode(kernel) == Mode.OWN for kernel, _err in emitted)


@pytest.mark.parametrize("name, problem, feature", [
    ("comm/gfx1250/a2a_gemm", 0, lambda k: k["ProblemType"]["FusedA2A"] != "Disabled"),
    ("gemm/gfx12/rap_gfx1250", 0, lambda k: k["ReuseAcrossPersistent"]),
    ("gemm/gfx12/tdm_store_gfx1250", 8, lambda k: k["TDMStoreInst"]),
])
def test_a_kernel_gir_cannot_order_emits_with_two_buffers(tmp_path, name, problem, feature):
    emitted = _emit(name, problem, tmp_path, limit=8)
    assert [err for _kernel, err in emitted if err] == []
    featured = [kernel for kernel, _err in emitted if feature(kernel)]
    assert featured
    assert {kernel["NumLdsBlk"] for kernel in featured} == {2}


def test_the_writer_refuses_three_buffers_no_contract_orders(tmp_path, monkeypatch):
    """Solution keeps the third buffer for a kernel GIR would own. Here the mode is forced off before
    the writer settles it again, and the kernel would come out ordered by its tokens."""
    from tensilelite.Common.GlobalParameters import globalParameters
    from tensilelite.create_library import run
    generate = run.generateKernelObjectsFromSolutions

    def thenForceOff(solutions):
        kernels = generate(solutions)
        globalParameters["StinkyTofuGirFrameMode"] = "off"
        return kernels

    monkeypatch.setattr(run, "generateKernelObjectsFromSolutions", thenForceOff)
    errors = [err for kernel, err in _emit(_BF16, 0, tmp_path, limit=1)
              if kernel["NumLdsBlk"] == 3]
    assert errors and all(errors)
