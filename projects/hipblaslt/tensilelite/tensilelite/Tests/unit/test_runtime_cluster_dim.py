#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
################################################################################
# Unit test: runtime ClusterDim [-1, -1] parameter and validation.
#
# ClusterDim = [-1, -1] leaves the cluster shape to the host, which always picks
# more than one workgroup. It must classify as a cluster everywhere [1, 1] does
# not, and Solution.assignDerivedParameters accepts it only on the
# non-persistent path and the StaticGrid persistent spatial cluster (no other
# persistent policy or fused A2A). GL2 prefetch needs GSU 1 and an operand layout
# the runtime address math covers.
#
# Usage:
#   pytest test_runtime_cluster_dim.py -v
################################################################################

import copy
import importlib
import os
import sys

import pytest

pytestmark = pytest.mark.unit

_DESIGNED = os.path.join(
    os.path.dirname(__file__), "characterization",
    "_codegen", "data", "test_data", "_designed", "gfx1250")
# Known-good gfx1250 non-persistent ClusterDim=[2,4] config.
_NON_PERSISTENT = os.path.join(_DESIGNED, "cluster_padding_npot_mt1.yaml")
# Known-good gfx1250 persistent DataParallel/StaticGrid cluster config.
_PERSISTENT = os.path.join(_DESIGNED, "streamk_cluster_coop_load.yaml")
# Known-good gfx1250 non-persistent BF16 TN (K-contiguous A and B) GSU 1 cluster config.
_BF16_TN = os.path.join(_DESIGNED, "xccremap.yaml")

_ARCH = "gfx1250"
_RUNTIME = [-1, -1]


def _write_variant(tmp_path, base, name, overrides):
    """Copy base, replacing/appending the given fork parameter values."""
    from tensilelite import LibraryIO
    import yaml

    cfg = copy.deepcopy(LibraryIO.read(base))
    fork = cfg["BenchmarkProblems"][0][1]["ForkParameters"]
    for key, val in overrides.items():
        for entry in fork:
            if key in entry:
                entry[key] = val
                break
        else:
            fork.append({key: val})
    out = tmp_path / name
    with open(out, "w") as f:
        yaml.safe_dump(cfg, f, default_flow_style=None)
    return str(out)


def _derive_states(cfg_path):
    from config_harness import derive_states
    return derive_states(cfg_path, arch=_ARCH, limit_solutions=8)


@pytest.fixture
def rejections(monkeypatch):
    """Messages passed to Solution's reject(), so a test can tell which check fired.

    Solutions must derive in this process for the patch to see them, so this
    pins CpuThreads = 1 instead of relying on conftest's session value."""
    from tensilelite.Common.GlobalParameters import globalParameters
    monkeypatch.setitem(globalParameters, "CpuThreads", 1)
    solutionModule = importlib.import_module("tensilelite.SolutionStructs.Solution")
    messages = []
    original = solutionModule.reject

    def recordingReject(state, printSolutionRejectionReason=True, *args):
        messages.append(" ".join(str(a) for a in args))
        return original(state, printSolutionRejectionReason, *args)

    monkeypatch.setattr(solutionModule, "reject", recordingReject)
    return messages


def _rejectedForRuntimeCluster(messages, requirement):
    return any(m.startswith("Runtime ClusterDim") and requirement in m for m in messages)


@pytest.mark.parametrize("clusterDim, enabled", [
    ([1, 1], False), ([2, 1], True), ([1, 2], True), ([4, 4], True),
    (_RUNTIME, True), (tuple(_RUNTIME), True),
])
def test_cluster_enabled(clusterDim, enabled):
    """[-1, -1] multiplies to 1 like [1, 1] but is a cluster."""
    from tensilelite.Common import clusterEnabled, isRuntimeClusterDim
    assert clusterEnabled(clusterDim) is enabled
    assert isRuntimeClusterDim(clusterDim) is (list(clusterDim) == _RUNTIME)


def test_runtime_cluster_dim_is_valid_parameter():
    from tensilelite.Common.ValidParameters import validParameters
    assert _RUNTIME in validParameters["ClusterDim"]


def test_kernel_name_abbreviation():
    from tensilelite.SolutionStructs.Naming import getParameterValueAbbreviation
    assert getParameterValueAbbreviation("ClusterDim", _RUNTIME) == "n1_n1"


def test_non_persistent_runtime_cluster_derives_like_fixed_cluster(tmp_path):
    """[-1, -1] derives on the non-persistent path with the same cluster
    features as a fixed cluster, and keeps its value for the host."""
    fixed = _derive_states(_write_variant(tmp_path, _NON_PERSISTENT, "fixed.yaml",
                                          {"ClusterDim": [[2, 4]]}))
    runtime = _derive_states(_write_variant(tmp_path, _NON_PERSISTENT, "runtime.yaml",
                                            {"ClusterDim": [_RUNTIME]}))
    assert fixed and runtime
    for state in runtime:
        assert list(state["ClusterDim"]) == _RUNTIME
        assert state["Multicast"] == fixed[0]["Multicast"]
        assert state["ClusterBarrier"] == fixed[0]["ClusterBarrier"]


def test_non_persistent_no_cluster_has_no_cluster_features(tmp_path):
    states = _derive_states(_write_variant(tmp_path, _NON_PERSISTENT, "none.yaml",
                                           {"ClusterDim": [[1, 1]]}))
    assert states
    assert not any(s["Multicast"] or s["ClusterBarrier"] for s in states)


@pytest.mark.parametrize("policy", [
    {},
    {"TileProcessingStrategy": ["StreamK"], "WorkAssignment": ["StaticGrid"]},
], ids=["DataParallel", "StreamK"])
def test_persistent_spatial_runtime_cluster_derives(tmp_path, policy):
    """A StaticGrid persistent spatial cluster (DataParallel or StreamK) derives
    with [-1, -1] and keeps its value for the host."""
    from tensilelite.Common import persistentSpatialCluster
    runtime = _derive_states(_write_variant(tmp_path, _PERSISTENT, "runtime.yaml",
                                            {**policy, "ClusterDim": [_RUNTIME]}))
    assert runtime, "persistent spatial clusters should accept runtime ClusterDim"
    for state in runtime:
        assert list(state["ClusterDim"]) == _RUNTIME
        assert persistentSpatialCluster(state)


def test_persistent_runtime_cluster_aid_remap_derives(tmp_path):
    """The persistent ClusterAIDRemap is emitted for [-1, -1] and checks the launched
    shape at runtime."""
    from tensilelite.Components.WorkGroupMappingAlgos import persistentClusterAIDRemap
    runtime = _derive_states(_write_variant(tmp_path, _PERSISTENT, "runtime.yaml",
                                            {"ClusterDim": [_RUNTIME], "ClusterAIDMapping": [-2]}))
    assert runtime
    assert all(persistentClusterAIDRemap(state) for state in runtime)


@pytest.mark.parametrize("policy", [
    {"StreamK": [4]},
    {"StreamK": [5]},
    {"TileProcessingStrategy": ["StreamK"], "WorkAssignment": ["DynamicWorkQueue"]},
    {"TileProcessingStrategy": ["StreamK"], "WorkAssignment": ["Hybrid"]},
], ids=["SK4", "SK5", "DynamicWorkQueue", "Hybrid"])
def test_non_spatial_persistent_policy_rejects_runtime_cluster(tmp_path, rejections, policy):
    """Legacy StreamK selectors normalize to a persistent strategy before
    derivation, so they hit the same runtime ClusterDim check."""
    runtime = _derive_states(_write_variant(tmp_path, _NON_PERSISTENT, "runtime.yaml",
                                            {**policy, "ClusterDim": [_RUNTIME]}))
    assert runtime == []
    assert _rejectedForRuntimeCluster(rejections, "TileProcessingStrategy=None"), rejections


@pytest.mark.parametrize("prefetchGL2", [1, 2])
def test_gl2_prefetch_runtime_cluster_derives(tmp_path, prefetchGL2):
    """K-contiguous A/B at GSU 1 prefetch under a runtime ClusterDim. The prologue takes
    the cluster position from TTMP6, so a GSU request at launch is turned off."""
    states = _derive_states(_write_variant(tmp_path, _BF16_TN, "runtime.yaml",
                                           {"ClusterDim": [_RUNTIME], "PrefetchGL2": [prefetchGL2]}))
    assert states
    for state in states:
        assert list(state["ClusterDim"]) == _RUNTIME
        assert state["PrefetchGL2"] == prefetchGL2
        assert state["PrefetchGL2PadGuard"] == 0
        assert state["InternalSupportParams"]["SupportUserGSU"] is False


@pytest.mark.parametrize("policy", [
    {},
    {"TileProcessingStrategy": ["StreamK"], "WorkAssignment": ["StaticGrid"]},
], ids=["DataParallel", "StreamK"])
@pytest.mark.parametrize("prefetchGL2", [1, 2])
def test_gl2_prefetch_persistent_runtime_cluster_derives(tmp_path, policy, prefetchGL2):
    """Persistent kernels have GlobalSplitU=0, which the GSU 1 requirement must not reject."""
    states = _derive_states(_write_variant(tmp_path, _PERSISTENT, "runtime.yaml",
                                           {**policy, "ClusterDim": [_RUNTIME], "PrefetchGL2": [prefetchGL2]}))
    assert states
    for state in states:
        assert list(state["ClusterDim"]) == _RUNTIME
        assert state["PrefetchGL2"] == prefetchGL2
        assert state["GlobalSplitU"] == 0


def test_gl2_prefetch_pad_guard(tmp_path):
    """PrefetchGL2PadGuard only means something for a runtime ClusterDim with PrefetchGL2."""
    runtime = _derive_states(_write_variant(tmp_path, _BF16_TN, "runtime.yaml", {
        "ClusterDim": [_RUNTIME], "PrefetchGL2": [1], "PrefetchGL2PadGuard": [1]}))
    fixed = _derive_states(_write_variant(tmp_path, _BF16_TN, "fixed.yaml", {
        "ClusterDim": [[2, 2]], "PrefetchGL2": [1], "PrefetchGL2PadGuard": [1]}))
    off = _derive_states(_write_variant(tmp_path, _BF16_TN, "off.yaml", {
        "ClusterDim": [_RUNTIME], "PrefetchGL2": [0], "PrefetchGL2PadGuard": [1]}))
    assert runtime and fixed and off
    assert all(s["PrefetchGL2PadGuard"] == 1 for s in runtime)
    assert all(s["PrefetchGL2PadGuard"] == 0 for s in fixed + off)


def test_gl2_prefetch_runtime_cluster_needs_gsu1(tmp_path, rejections):
    control = _derive_states(_write_variant(tmp_path, _BF16_TN, "fixed.yaml",
                                            {"ClusterDim": [[2, 2]], "PrefetchGL2": [1], "GlobalSplitU": [2]}))
    runtime = _derive_states(_write_variant(tmp_path, _BF16_TN, "runtime.yaml",
                                            {"ClusterDim": [_RUNTIME], "PrefetchGL2": [1], "GlobalSplitU": [2]}))
    assert control, "control: the fixed-cluster GSU 2 PrefetchGL2 config should derive"
    assert runtime == []
    assert _rejectedForRuntimeCluster(rejections, "GlobalSplitU=1 with PrefetchGL2"), rejections


def _gl2State(**overrides):
    problemType = {"FusedA2A": "Disabled", "TLUA": False, "TLUB": False, "MXBlockA": 0, "MXBlockB": 0,
                   "Sparse": 0, "SwizzleTensorA": False, "SwizzleTensorB": False}
    problemType.update(overrides.pop("ProblemType", {}))
    state = {
        "ClusterDim": list(_RUNTIME), "ISA": [12, 5, 0], "CustomKernel": {"generated": True},
        "TileProcessingStrategy": "None", "PrefetchGL2": 1, "GlobalSplitU": 1,
        "SpaceFillingAlgo": [], "TDMInst": 3, "InternalSupportParams": {"SupportUserGSU": True},
        "ProblemType": problemType,
    }
    state.update(overrides)
    return state


@pytest.mark.parametrize("overrides, requirement", [
    ({}, None),
    ({"ProblemType": {"TLUA": True, "SwizzleTensorA": True}}, None),
    ({"ProblemType": {"TLUB": True, "SwizzleTensorB": True}}, None),
    ({"ProblemType": {"Sparse": 1, "TLUMetadata": False}}, None),
    ({"GlobalSplitU": -1}, "GlobalSplitU=1"),
    ({"TileProcessingStrategy": "DataParallel", "GlobalSplitU": 0}, None),
    ({"SpaceFillingAlgo": [1, 1]}, "SpaceFillingAlgo=[]"),
    ({"ProblemType": {"TLUA": True}}, None),
    ({"ProblemType": {"TLUB": True, "SwizzleTensorB": True}, "TDMInst": 1}, None),
    ({"ProblemType": {"MXBlockB": 32}}, None),
    ({"ProblemType": {"Sparse": 2, "TLUMetadata": True}}, None),
], ids=["nt", "swizzled-tdm-a", "swizzled-tdm-b", "sparse", "gsu", "persistent", "sfc", "tlua", "tlub-no-tdm",
        "mx", "tlu-metadata"])
def test_gl2_prefetch_runtime_cluster_layouts(rejections, overrides, requirement):
    """The runtime prefetch math covers A/B in every layout, MX scales and metadata in both layouts."""
    from types import SimpleNamespace
    solutionModule = importlib.import_module("tensilelite.SolutionStructs.Solution")
    state = _gl2State(**overrides)
    isaInfoMap = {(12, 5, 0): SimpleNamespace(archCaps={"WorkGroupIdFromTTM": True})}

    accepted = solutionModule._validateRuntimeClusterDim(state, False, isaInfoMap)
    assert accepted is (requirement is None)
    if requirement is None:
        assert state["InternalSupportParams"]["SupportUserGSU"] is False
    else:
        assert _rejectedForRuntimeCluster(rejections, requirement), rejections


@pytest.mark.parametrize("customKernel, accepted", [
    ({"name": "Generated_MT64x64", "generated": True}, True),
    ({"name": "Handwritten_MT64x64"}, False),
])
def test_custom_kernel_runtime_cluster_rejected(rejections, customKernel, accepted):
    """A handwritten custom kernel declares one shape and its own launch grid;
    every Tensile-generated kernel also carries a CustomKernel marked generated."""
    from types import SimpleNamespace
    solutionModule = importlib.import_module("tensilelite.SolutionStructs.Solution")
    state = {
        "ClusterDim": list(_RUNTIME), "ISA": [12, 5, 0], "CustomKernel": customKernel,
        "TileProcessingStrategy": "None", "PrefetchGL2": 0,
        "ProblemType": {"FusedA2A": "Disabled"},
    }
    isaInfoMap = {(12, 5, 0): SimpleNamespace(archCaps={"WorkGroupIdFromTTM": True})}

    assert solutionModule._validateRuntimeClusterDim(state, False, isaInfoMap) is accepted
    assert _rejectedForRuntimeCluster(rejections, "custom kernel") is not accepted


def test_non_persistent_masks_drop_padded_peers(tmp_path):
    """The multicast masks follow the launched cluster shape and keep only the
    WGs of a boundary cluster that map to real tiles, as the compile-time masks
    did (maskA: column 0 of each valid row; maskB: the valid WGs of the row)."""
    from config_harness import emit_kernels_from_config
    from multicast_mask_sim import kernel_multicast_masks

    cx, cy = 2, 4
    cfg = _write_variant(tmp_path, _NON_PERSISTENT, "fixed.yaml", {"ClusterDim": [[cx, cy]]})
    state = _derive_states(cfg)[0]
    _base, src, err = emit_kernels_from_config(cfg, limit=1, arch=_ARCH)[0]
    assert err == 0
    mt0, mt1 = state["MacroTile0"], state["MacroTile1"]
    # 3 x 5 tiles: the last cluster column has 1 of 2 WGs, the last row 1 of 4.
    tilesX, tilesY = 3, 5
    sizes = {"SizeI": tilesX * mt0 - 1, "SizeJ": tilesY * mt1 - 1, "GSU": 1}
    for clusterX in range(-(-tilesX // cx)):
        for clusterY in range(-(-tilesY // cy)):
            validX = min(tilesX - clusterX * cx, cx)
            validY = min(tilesY - clusterY * cy, cy)
            for wgX in range(cx):
                for wgY in range(cy):
                    for wave in (0, 1):
                        masks = kernel_multicast_masks(src, (cx, cy), wg=(wgX, wgY), wave=wave,
                                                       sgprs=sizes, cluster=(clusterX, clusterY, 0))
                        if wave == 0:
                            want = sum(1 << (row * cx) for row in range(validY)) << wgX
                        else:
                            want = ((1 << validX) - 1) << (wgY * cx)
                        assert masks["MulticastMask"] == want, (clusterX, clusterY, wgX, wgY, wave)


@pytest.mark.parametrize("clusterDim, remap", [
    ([2, 4], True), ([3, 2], False), (_RUNTIME, True),
], ids=["fixed-pow2", "fixed-npot", "runtime"])
def test_cluster_aid_remap_emitted(tmp_path, clusterDim, remap):
    """The AID remap needs a power-of-2 cluster shape. A fixed shape is checked at codegen;
    a runtime ClusterDim always emits it and reads the launched shape from TTMP6."""
    from config_harness import emit_kernels_from_config

    cfg = _write_variant(tmp_path, _NON_PERSISTENT, "aid.yaml",
                         {"ClusterDim": [clusterDim], "ClusterAIDMapping": [-2]})
    _base, src, err = emit_kernels_from_config(cfg, limit=1, arch=_ARCH)[0]
    assert err == 0
    assert ("label_ClusterAIDApply:" in src) is remap
    assert ("launched cluster shape" in src) is (clusterDim == _RUNTIME)


def _librarySolution(index, clusterDim):
    from types import SimpleNamespace
    return SimpleNamespace(index=index, sizeMapping=SimpleNamespace(clusterDim=clusterDim))


def test_prediction_library_keeps_runtime_cluster():
    """The host ranks a runtime ClusterDim with the shape it resolves for the problem."""
    from tensilelite.SolutionLibrary import FreeSizeLibrary, PredictionLibrary
    solutions = [_librarySolution(0, [2, 4]), _librarySolution(1, _RUNTIME)]

    table = PredictionLibrary.FromOriginalState({"table": [0, 2]}, solutions).table
    assert [entry.solution.index for entry in table] == [0, 1]
    assert len(FreeSizeLibrary.FromOriginalState({"table": [0, 2]}, solutions).table) == 2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
