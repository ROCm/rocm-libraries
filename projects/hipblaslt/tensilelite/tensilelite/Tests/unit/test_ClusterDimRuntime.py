# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit tests for runtime ClusterDim: ClusterDim=[-1, -1] authoring, shape sets, derivation,
validation, and the per-shape GL2 prefetch geometry the generator sizes its slot budget from.
No GPU required.

The shape sets are also written out in include/Tensile/ClusterDimRuntime.hpp
(tests/ClusterDimRuntime_test.cpp pins them there); keep the three in sync.
"""

import os
import sys
from types import SimpleNamespace

import pytest

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TENSILE_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
sys.path.insert(0, TENSILE_ROOT)

from tensilelite.Common import (CLUSTER_DIM_RUNTIME_SETS, CLUSTER_DIM_RUNTIME_CANONICAL_MODE,
                                RUNTIME_CLUSTER_DIM, clusterEnabled, clusterRuntime,
                                clusterRuntimeRepresentative, clusterRuntimeShapes,
                                isRuntimeClusterDim)
from tensilelite.Components.GL2Prefetch import GL2PrefetchLoad
from tensilelite.SolutionStructs.Solution import _validateClusterDimRuntime, deriveClusterDimRuntime

THIN = {(1, 2), (1, 4), (1, 8), (2, 1), (4, 1), (8, 1)}


def test_shape_sets():
    assert set(CLUSTER_DIM_RUNTIME_SETS[1]) == THIN
    assert set(CLUSTER_DIM_RUNTIME_SETS[2]) == THIN | {(2, 2), (2, 4), (4, 2), (4, 4)}
    assert set(CLUSTER_DIM_RUNTIME_SETS[3]) == {(1, 2), (2, 1)}
    assert CLUSTER_DIM_RUNTIME_CANONICAL_MODE == 2
    for shapes in CLUSTER_DIM_RUNTIME_SETS.values():
        for cs, ck in shapes:
            assert (cs, ck) != (1, 1)
            assert cs * ck <= 16
            assert cs & (cs - 1) == 0 and ck & (ck - 1) == 0


def test_representative_is_largest_ck_then_cs():
    assert clusterRuntimeRepresentative(1) == [1, 8]
    assert clusterRuntimeRepresentative(2) == [1, 8]
    assert clusterRuntimeRepresentative(3) == [1, 2]


def test_clusterEnabled_treats_sentinel_as_cluster():
    # Product of [-1, -1] is 1; without the sentinel check it would look like [1, 1].
    assert not clusterEnabled([1, 1])
    assert clusterEnabled([2, 2])
    assert clusterEnabled(RUNTIME_CLUSTER_DIM)
    assert isRuntimeClusterDim(RUNTIME_CLUSTER_DIM)
    assert not isRuntimeClusterDim([1, 1])


def test_clusterRuntime_accessors():
    assert not clusterRuntime({})
    assert not clusterRuntime({"ClusterDimRuntime": 0})
    assert clusterRuntime({"ClusterDimRuntime": 2})
    # Pre-derivation: the sentinel alone marks runtime CD.
    assert clusterRuntime({"ClusterDim": RUNTIME_CLUSTER_DIM})
    assert clusterRuntimeShapes({}) == ()
    assert clusterRuntimeShapes({"ClusterDimRuntime": 3}) == ((1, 2), (2, 1))


def test_derive_from_sentinel_selects_canonical_mode():
    out = deriveClusterDimRuntime({"ClusterDim": RUNTIME_CLUSTER_DIM})
    assert out["ClusterDimRuntime"] == CLUSTER_DIM_RUNTIME_CANONICAL_MODE
    assert out["ClusterDim"] == clusterRuntimeRepresentative(CLUSTER_DIM_RUNTIME_CANONICAL_MODE)
    # Input is not mutated.
    cfg = {"ClusterDim": list(RUNTIME_CLUSTER_DIM)}
    deriveClusterDimRuntime(cfg)
    assert cfg["ClusterDim"] == RUNTIME_CLUSTER_DIM


def test_derive_sets_the_representative():
    assert deriveClusterDimRuntime({"ClusterDimRuntime": 2})["ClusterDim"] == [1, 8]
    # The config may default ClusterDim or name the representative (a logic file does).
    assert deriveClusterDimRuntime({"ClusterDimRuntime": 3, "ClusterDim": [1, 1]})["ClusterDim"] == [1, 2]
    assert deriveClusterDimRuntime({"ClusterDimRuntime": 3, "ClusterDim": [1, 2]})["ClusterDim"] == [1, 2]
    # Any other shape contradicts the set: kept, so validation rejects it.
    assert deriveClusterDimRuntime({"ClusterDimRuntime": 3, "ClusterDim": [2, 2]})["ClusterDim"] == [2, 2]
    # Compile-time ClusterDim is untouched, and the input is not mutated.
    cfg = {"ClusterDimRuntime": 0, "ClusterDim": [4, 2]}
    assert deriveClusterDimRuntime(cfg) is cfg
    cfg = {"ClusterDimRuntime": 1}
    deriveClusterDimRuntime(cfg)
    assert "ClusterDim" not in cfg


def _state(**kw):
    state = {"ClusterDimRuntime": 2, "ClusterDim": [1, 8], "TileProcessingStrategy": "StreamK",
             "WorkAssignment": "StaticGrid", "ProblemType": {}}
    state.update(kw)
    return state


def test_validate_accepts_persistent_static_grid():
    assert _validateClusterDimRuntime(_state(), False)
    # Compile-time ClusterDim is not this validator's business.
    assert _validateClusterDimRuntime({"ClusterDimRuntime": 0, "ClusterDim": [4, 2]}, False)


@pytest.mark.parametrize("override", [
    dict(ClusterDim=[2, 2]),                         # not the representative
    dict(WorkAssignment="DynamicWorkQueue"),         # not StaticGrid
    dict(TileProcessingStrategy="None"),             # not persistent
    dict(ClusterAIDMapping=1),
    dict(ProblemType={"FusedA2A": "A2AGemm"}),
    dict(ProblemType={"Sparse": 1}),
])
def test_validate_rejects(override):
    assert not _validateClusterDimRuntime(_state(**override), False)


class _Writer:
    states = SimpleNamespace(regCaps={"GlobalPrefetchSize": 256})


def _kernel(mode, mt0=256, mt1=256, du=64):
    return {"ClusterDimRuntime": mode, "ClusterDim": clusterRuntimeRepresentative(mode),
            "NumThreads": 128, "MacroTileA": mt0, "MacroTileB": mt1,
            "_DepthUA": du, "_DepthUB": du}


def _tp(tc):
    return {"tensorChar": tc, "idx": 0 if tc == "A" else 1, "tlu": False, "bpeGR": 1.0}


@pytest.mark.parametrize("mode", [1, 2, 3])
@pytest.mark.parametrize("mt", [(256, 256), (64, 256), (256, 32), (128, 192)])
def test_init_budget_is_the_worst_shape(mode, mt):
    kernel = _kernel(mode, *mt)
    loader = GL2PrefetchLoad()
    for tc in "AB":
        tp = _tp(tc)
        loader.init(_Writer(), kernel, tp)
        per = [loader.geometry(_Writer(), kernel, _tp(tc), cd) for cd in clusterRuntimeShapes(kernel)]
        assert tp["gl2nl"] == max(g["nl"] for g in per)
        assert len(tp["gl2Shapes"]) == len(per)
        assert tp["gl2nlMin"] == min(g["nl"] for g in per)


def test_slot_count_depends_on_one_axis():
    # A's chunk block spans Ck tiles and is shared by Cs*Ck workgroups; B's spans Cs tiles. With the
    # cooperative thread count growing with the other axis, nl_A is a function of Ck alone and nl_B of Cs alone
    # whenever the block is large enough to need more than one instruction (nl > 1).
    kernel = _kernel(2, 256, 256, 64)
    loader = GL2PrefetchLoad()
    nlA, nlB = {}, {}
    for cs, ck in clusterRuntimeShapes(kernel):
        nlA.setdefault(ck, set()).add(loader.geometry(_Writer(), kernel, _tp("A"), (cs, ck))["nl"])
        nlB.setdefault(cs, set()).add(loader.geometry(_Writer(), kernel, _tp("B"), (cs, ck))["nl"])
    assert all(len(v) == 1 for v in nlA.values()), nlA
    assert all(len(v) == 1 for v in nlB.values()), nlB


def test_lead_is_the_max_over_shapes():
    kernel = _kernel(3)
    loader = GL2PrefetchLoad()
    tps = []
    for tc in "AB":
        tp = _tp(tc)
        loader.init(_Writer(), kernel, tp)
        tps.append(tp)
    lead = GL2PrefetchLoad.leadCycles(kernel, tps)
    per = []
    for i in range(len(tps[0]["gl2Shapes"])):
        chunks = [c for tp in tps for c in GL2PrefetchLoad.chunksPerInst(kernel, tp, tp["gl2Shapes"][i])]
        per.append(GL2PrefetchLoad._leadCycles(chunks))
    assert lead == max(per)
