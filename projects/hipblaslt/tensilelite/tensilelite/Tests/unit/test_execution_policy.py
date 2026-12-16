# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Public execution-policy contracts, including legacy configuration boundaries."""

import copy
import itertools
import sys

from tensilelite.Components.TDMStoreInst import _handoffBarriersLds

import pytest

from tensilelite.ExecutionPolicy import (
    normalize_execution_policy,
    normalize_execution_policy_with_defaults,
    normalize_hybrid_assignment_policy,
    resolve_policy,
    hasStaticAssignment,
    hasDynamicAssignment,
    hasHybridAssignment,
    isStreamKSpatialCluster,
)

# tensilelite.Component initialises tensilelite.Components; importing WorkAssignment
# directly first hits a circular import via Components/TileProcessingStrategy.
import tensilelite.Component  # noqa: F401
from tensilelite.Components.WorkAssignment import StaticGrid

pytestmark = pytest.mark.unit

STRATEGIES = ("None", "DataParallel", "StreamK")
ASSIGNMENTS = ("StaticGrid", "DynamicWorkQueue", "Hybrid")
LEGACY_PAIRS = (
    ({"StreamK": 0}, "None", "StaticGrid"),
    ({"StreamK": 3}, "StreamK", "StaticGrid"),
    ({"StreamK": 3, "StreamKForceDPOnly": 1}, "DataParallel", "StaticGrid"),
    ({"StreamK": 4}, "StreamK", "DynamicWorkQueue"),
    ({"StreamK": 5}, "StreamK", "Hybrid"),
)


@pytest.mark.parametrize("strategy,assignment", tuple(itertools.product(STRATEGIES, ASSIGNMENTS)))
def test_supported_pair_matrix(strategy, assignment):
    state = {"TileProcessingStrategy": strategy, "WorkAssignment": assignment}
    if strategy == "DataParallel" and assignment != "StaticGrid":
        with pytest.raises(ValueError, match=f"{strategy} supports WorkAssignment=StaticGrid only"):
            normalize_execution_policy(state)
        return
    state = normalize_execution_policy(state)
    policy = resolve_policy(state)
    assert state["_PersistentLoop"] is (strategy != "None")
    assert policy.persistent is (strategy != "None")
    assert policy.persistent_data_parallel is (strategy == "DataParallel")
    assert policy.stream_k is (strategy == "StreamK")
    if strategy == "None":
        assert state["WorkAssignment"] == "StaticGrid"
        assert not hasStaticAssignment(state)
        assert not hasDynamicAssignment(state)
        assert not hasHybridAssignment(state)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_omitted_assignment_uses_static_grid(strategy):
    state = normalize_execution_policy({"TileProcessingStrategy": strategy})
    assert state["WorkAssignment"] == "StaticGrid"


def test_omitted_selectors_disable_persistent_processing():
    state = normalize_execution_policy({})
    assert state["TileProcessingStrategy"] == "None"
    assert state["WorkAssignment"] == "StaticGrid"
    assert state["_PersistentLoop"] is False


@pytest.mark.parametrize("assignment", ASSIGNMENTS)
def test_assignment_alone_does_not_infer_strategy(assignment):
    state = normalize_execution_policy({"WorkAssignment": assignment})
    assert state == normalize_execution_policy({})
    raw = {"TileProcessingStrategy": "None", "WorkAssignment": assignment}
    assert not hasStaticAssignment(raw)
    assert not hasDynamicAssignment(raw)
    assert not hasHybridAssignment(raw)


@pytest.mark.parametrize("key,values", (
    ("TileProcessingStrategy", (None, False, 0, "none", "Data Parallel", "SK3")),
    ("WorkAssignment", (None, False, 0, "Static", "Queue", "SK5")),
))
def test_selectors_require_canonical_string_enum_values(key, values):
    for value in values:
        with pytest.raises(ValueError, match=key):
            normalize_execution_policy({key: value})


@pytest.mark.parametrize("value", (False, True, 0, 1))
def test_persistence_is_not_an_independent_tuning_switch(value):
    with pytest.raises(ValueError, match="PersistentLoop is derived"):
        normalize_execution_policy({"PersistentLoop": value})


@pytest.mark.parametrize("strategy,cached", (("None", True), ("DataParallel", False)))
def test_cached_persistence_must_match_selectors(strategy, cached):
    with pytest.raises(ValueError, match="_PersistentLoop disagrees"):
        normalize_execution_policy({"TileProcessingStrategy": strategy, "_PersistentLoop": cached})


@pytest.mark.parametrize("legacy,strategy,assignment", LEGACY_PAIRS)
def test_legacy_selectors_normalize_to_canonical_pair(legacy, strategy, assignment):
    original = copy.deepcopy(legacy)
    state = normalize_execution_policy(legacy)
    assert state["TileProcessingStrategy"] == strategy
    assert state["WorkAssignment"] == assignment
    assert "StreamK" not in state
    assert "StreamKForceDPOnly" not in state
    assert legacy == original
    assert normalize_execution_policy(state) == state


@pytest.mark.parametrize("legacy,strategy,assignment", LEGACY_PAIRS)
def test_consistent_explicit_legacy_and_canonical_selectors_are_accepted(legacy, strategy, assignment):
    state = normalize_execution_policy(dict(legacy, TileProcessingStrategy=strategy, WorkAssignment=assignment))
    assert state["TileProcessingStrategy"] == strategy
    assert state["WorkAssignment"] == assignment


@pytest.mark.parametrize("legacy,strategy,assignment", LEGACY_PAIRS)
def test_conflicting_explicit_strategy_fails_before_defaults(legacy, strategy, assignment):
    conflict = "DataParallel" if strategy != "DataParallel" else "StreamK"
    with pytest.raises(ValueError, match="Conflicting legacy StreamK and TileProcessingStrategy"):
        normalize_execution_policy(dict(legacy, TileProcessingStrategy=conflict))


@pytest.mark.parametrize("legacy,strategy,assignment", LEGACY_PAIRS)
def test_conflicting_explicit_assignment_fails_before_defaults(legacy, strategy, assignment):
    conflict = "Hybrid" if assignment != "Hybrid" else "StaticGrid"
    if strategy == "None":
        assert normalize_execution_policy(dict(legacy, WorkAssignment=conflict)) == normalize_execution_policy(legacy)
        return
    with pytest.raises(ValueError, match="Conflicting legacy StreamK and WorkAssignment"):
        normalize_execution_policy(dict(legacy, WorkAssignment=conflict))


@pytest.mark.parametrize("assignment", ASSIGNMENTS)
def test_legacy_disabled_assignment_is_inactive(assignment):
    assert normalize_execution_policy({"StreamK": 0, "WorkAssignment": assignment}) == normalize_execution_policy({"StreamK": 0})


@pytest.mark.parametrize("assignment", (None, False, 0, "Queue", "Static"))
def test_legacy_disabled_assignment_still_validates_spelling(assignment):
    with pytest.raises(ValueError, match="WorkAssignment must be"):
        normalize_execution_policy({"StreamK": 0, "WorkAssignment": assignment})


def test_inherited_legacy_defaults_do_not_override_canonical_request():
    config = {"StreamK": 0, "StreamKForceDPOnly": 0, "TileProcessingStrategy": "DataParallel"}
    state = normalize_execution_policy(config, explicit_keys={"TileProcessingStrategy"})
    assert state["TileProcessingStrategy"] == "DataParallel"


def test_inherited_canonical_defaults_do_not_mask_legacy_request():
    config = {"StreamK": 4, "TileProcessingStrategy": "None", "WorkAssignment": "StaticGrid"}
    state = normalize_execution_policy(config, explicit_keys={"StreamK"})
    assert state["TileProcessingStrategy"] == "StreamK"
    assert state["WorkAssignment"] == "DynamicWorkQueue"


@pytest.mark.parametrize("mode", (1, 2, -1, 6, "3", False, True))
def test_invalid_or_retired_legacy_modes_remain_rejected(mode):
    with pytest.raises(ValueError, match="Legacy StreamK must be"):
        normalize_execution_policy({"StreamK": mode})


@pytest.mark.parametrize("regenerate", (False, True))
@pytest.mark.parametrize("mode,force", ((0, False), (3, False), (4, False), (5, False), (3, True)))
def test_legacy_dp_boolean_flag_matches_integer_flag(mode, force, regenerate):
    boolean = {"StreamK": mode, "StreamKForceDPOnly": force}
    integer = {"StreamK": mode, "StreamKForceDPOnly": int(force)}
    assert normalize_execution_policy(boolean, regenerate=regenerate) == normalize_execution_policy(
        integer, regenerate=regenerate
    )


@pytest.mark.parametrize("force", (-1, 2, 0.0, 1.0, "0", "1", None))
def test_legacy_dp_flag_rejects_other_values(force):
    with pytest.raises(ValueError, match="StreamKForceDPOnly must be 0 or 1"):
        normalize_execution_policy({"StreamK": 3, "StreamKForceDPOnly": force})


@pytest.mark.parametrize("force", (1, True))
@pytest.mark.parametrize("mode,atomic", ((0, 0), (4, 0), (5, 0), (3, 1)))
def test_legacy_dp_rejects_invalid_original_combinations(mode, atomic, force):
    with pytest.raises(ValueError, match="StreamKForceDPOnly requires non-atomic StreamK=3"):
        normalize_execution_policy({"StreamK": mode, "StreamKForceDPOnly": force, "StreamKAtomic": atomic})


@pytest.mark.parametrize("old,new,value", (
    ("StreamKXCCMapping", "PersistentXCCMapping", 8),
    ("StreamKWorkStealing", "WorkQueueStealing", 1),
))
def test_shared_parameter_aliases_preserve_values_and_detect_conflicts(old, new, value):
    base = {"TileProcessingStrategy": "StreamK", "WorkAssignment": "DynamicWorkQueue"}
    state = normalize_execution_policy(dict(base, **{old: value}))
    assert old not in state
    assert state[new] == value
    assert normalize_execution_policy(dict(base, **{old: value, new: value})) == state
    with pytest.raises(ValueError, match=f"Conflicting {old} and {new}"):
        normalize_execution_policy(dict(base, **{old: value, new: 0}))


@pytest.mark.parametrize("option", ("PrefetchAcrossPersistent", "ReuseAcrossPersistent"))
def test_explicit_prefetch_or_reuse_requires_persistence(option):
    with pytest.raises(ValueError, match=f"{option} requires a persistent TileProcessingStrategy"):
        normalize_execution_policy({"TileProcessingStrategy": "None", option: 1})
    # Historical inactive options remain loadable at the legacy boundary.
    assert normalize_execution_policy({"StreamK": 0, option: 1})[option] == 0


@pytest.mark.parametrize("strategy", ("None", "DataParallel"))
@pytest.mark.parametrize("option", ("StreamKAtomic", "StreamKFixupTreeReduction", "DebugStreamK"))
def test_explicit_reduction_controls_require_streamk(strategy, option):
    with pytest.raises(ValueError, match=f"{option} requires TileProcessingStrategy=StreamK"):
        normalize_execution_policy({"TileProcessingStrategy": strategy, option: 1})




@pytest.mark.parametrize("version", (-1, 3, False, True, "1"))
def test_unknown_persistent_argument_layout_is_rejected(version):
    with pytest.raises(ValueError, match="Unsupported PersistentLoopArgsVersion"):
        normalize_execution_policy({"TileProcessingStrategy": "DataParallel", "InternalSupportParams": {"PersistentLoopArgsVersion": version}}, regenerate=False)


@pytest.mark.parametrize("version", (False, True))
def test_boolean_outer_argument_versions_remain_rejected(version):
    with pytest.raises(ValueError, match="Unsupported KernArgsVersion"):
        normalize_execution_policy({"TileProcessingStrategy": "DataParallel", "InternalSupportParams": {"KernArgsVersion": version}}, regenerate=False)


@pytest.mark.parametrize("strategy", ("None", "StreamK"))
def test_argument_layout_v1_requires_data_parallel(strategy):
    with pytest.raises(ValueError, match="PersistentLoopArgsVersion=1 requires DataParallel/StaticGrid"):
        normalize_execution_policy({"TileProcessingStrategy": strategy, "InternalSupportParams": {"PersistentLoopArgsVersion": 1}}, regenerate=False)


def test_prebuilt_dp_defaults_to_legacy_layout_and_preserves_explicit_v1_layout():
    state = normalize_execution_policy({"StreamK": 3, "StreamKForceDPOnly": 1}, regenerate=False)
    assert state["InternalSupportParams"]["PersistentLoopArgsVersion"] == 0
    data_parallel_v1 = normalize_execution_policy({"TileProcessingStrategy": "DataParallel", "InternalSupportParams": {"PersistentLoopArgsVersion": 1}}, regenerate=False)
    assert data_parallel_v1["InternalSupportParams"]["PersistentLoopArgsVersion"] == 1


@pytest.mark.parametrize("name,value", (("Default", 0), ("DynamicWorkQueue", 1), ("Auto", 2)))
def test_hybrid_runtime_alias_preserves_existing_encoding(name, value):
    canonical = normalize_hybrid_assignment_policy({"HybridAssignmentPolicy": [name]})
    legacy = normalize_hybrid_assignment_policy({"StreamKHybridMode": [value]})
    assert canonical == legacy
    assert canonical["StreamKHybridMode"] == [value]
    assert canonical["HybridAssignmentPolicy"] == [name]
    assert normalize_hybrid_assignment_policy(canonical) == canonical


def test_hybrid_policy_sweep_preserves_order_and_compiled_assignment():
    state = normalize_hybrid_assignment_policy({
        "TileProcessingStrategy": "StreamK", "WorkAssignment": "Hybrid",
        "HybridAssignmentPolicy": ["Default", "DynamicWorkQueue", "Auto"],
    })
    assert state["StreamKHybridMode"] == [0, 1, 2]
    assert state["WorkAssignment"] == "Hybrid"


@pytest.mark.parametrize("canonical,legacy", ((["Default"], [1]), (["Auto"], [0]), (["Default", "DynamicWorkQueue"], [1, 0])))
def test_conflicting_explicit_hybrid_aliases_are_rejected(canonical, legacy):
    with pytest.raises(ValueError, match="Conflicting StreamKHybridMode and HybridAssignmentPolicy"):
        normalize_hybrid_assignment_policy({"HybridAssignmentPolicy": canonical, "StreamKHybridMode": legacy})


@pytest.mark.parametrize("outer", (0, 1, 2, 3))
@pytest.mark.parametrize("regenerate", (False, True))
def test_data_parallel_selects_layout_at_the_generation_boundary(outer, regenerate):
    state = normalize_execution_policy({
        "StreamK": 3,
        "StreamKForceDPOnly": 1,
        "InternalSupportParams": {"KernArgsVersion": outer},
    }, regenerate=regenerate)
    assert state["InternalSupportParams"] == {
        "KernArgsVersion": 3 if regenerate else outer,
        "PersistentLoopArgsVersion": int(regenerate),
    }


@pytest.mark.parametrize("strategy,assignment,shape,spatial,version", (
    ("StreamK", "StaticGrid", [2, 1], True, 2),
    ("StreamK", "StaticGrid", [2, 2], True, 2),
    ("StreamK", "StaticGrid", [1, 1], False, 0),
    ("StreamK", "StaticGrid", [1, 2], True, 2),
    ("StreamK", "DynamicWorkQueue", [2, 1], False, 0),
    ("StreamK", "Hybrid", [2, 1], False, 0),
    ("DataParallel", "StaticGrid", [2, 1], False, 1),
    ("None", "StaticGrid", [2, 1], False, 0),
))
def test_streamk_spatial_schedule_uses_the_public_policy_and_geometry(strategy, assignment, shape, spatial, version):
    raw = {"TileProcessingStrategy": strategy, "WorkAssignment": assignment, "ClusterDim": shape}
    assert isStreamKSpatialCluster(raw) is spatial
    state = normalize_execution_policy(raw)
    assert isStreamKSpatialCluster(state) is spatial
    assert state["InternalSupportParams"]["PersistentLoopArgsVersion"] == version


@pytest.mark.parametrize("outer", (0, 1, 2, 3))
@pytest.mark.parametrize("version", (None, 0))
def test_streamk_cluster_legacy_payload_upgrades_only_on_source_regeneration(outer, version):
    support = {"KernArgsVersion": outer}
    if version is not None:
        support["PersistentLoopArgsVersion"] = version
    source = {"StreamK": 3, "ClusterDim": [2, 1], "InternalSupportParams": support,
              "AssignedDerivedParameters": True, "AssignedProblemIndependentDerivedParameters": True}
    prebuilt = normalize_execution_policy(source, regenerate=False)
    assert prebuilt["InternalSupportParams"] == {"KernArgsVersion": outer, "PersistentLoopArgsVersion": 0}
    assert prebuilt["AssignedDerivedParameters"] is True
    regenerated = normalize_execution_policy(source)
    assert regenerated["InternalSupportParams"] == {"KernArgsVersion": 3, "PersistentLoopArgsVersion": 2}
    assert regenerated["AssignedDerivedParameters"] is False
    assert regenerated["AssignedProblemIndependentDerivedParameters"] is False


@pytest.mark.parametrize("version", (0, 2))
def test_streamk_cluster_artifact_uses_its_declared_payload(version):
    source = {"TileProcessingStrategy": "StreamK", "ClusterDim": [2, 1],
              "InternalSupportParams": {"KernArgsVersion": 3, "PersistentLoopArgsVersion": version}}
    state = normalize_execution_policy(source, regenerate=False)
    assert state["InternalSupportParams"] == source["InternalSupportParams"]


@pytest.mark.parametrize("override", (
    {"TileProcessingStrategy": "DataParallel"}, {"TileProcessingStrategy": "None"},
    {"WorkAssignment": "DynamicWorkQueue"}, {"WorkAssignment": "Hybrid"},
    {"ClusterDim": [1, 1]}, {"ClusterDim": [1, 2]},
))
@pytest.mark.parametrize("regenerate", (False, True))
def test_explicit_streamk_cluster_payload_requires_matching_policy(override, regenerate):
    source = {"TileProcessingStrategy": "StreamK", "WorkAssignment": "StaticGrid", "ClusterDim": [2, 1],
              "InternalSupportParams": {"KernArgsVersion": 3, "PersistentLoopArgsVersion": 2}}
    source.update(override)
    if override == {"ClusterDim": [1, 2]}:
        state = normalize_execution_policy(source, regenerate=regenerate)
        assert state["InternalSupportParams"]["PersistentLoopArgsVersion"] == 2
        return
    with pytest.raises(ValueError, match="PersistentLoopArgsVersion=2 requires StreamK/StaticGrid"):
        normalize_execution_policy(source, regenerate=regenerate)


@pytest.mark.parametrize("override,version", (
    ({"ClusterDim": [1, 1]}, 0),
    ({"TileProcessingStrategy": "DataParallel"}, 1),
    ({"WorkAssignment": "Hybrid"}, 0),
))
def test_inherited_streamk_cluster_payload_is_rederived_when_source_policy_changes(override, version):
    defaults = {"TileProcessingStrategy": "StreamK", "WorkAssignment": "StaticGrid", "ClusterDim": [2, 1],
                "InternalSupportParams": {"KernArgsVersion": 3, "PersistentLoopArgsVersion": 2},
                "AssignedDerivedParameters": True, "AssignedProblemIndependentDerivedParameters": True}
    state = normalize_execution_policy_with_defaults(override, defaults)
    assert state["InternalSupportParams"]["PersistentLoopArgsVersion"] == version
    assert state["AssignedDerivedParameters"] is False
    assert state["AssignedProblemIndependentDerivedParameters"] is False


@pytest.mark.parametrize("strategy, assignment, overrides, fences", [
    ("DataParallel", "StaticGrid", {}, True),
    ("DataParallel", "StaticGrid", {"enableTDMA": False, "enableTDMB": False}, True),
    ("StreamK", "DynamicWorkQueue", {"enableTDMA": False, "enableTDMB": False}, True),
    ("StreamK", "Hybrid", {"enableTDMA": False, "enableTDMB": False}, True),
    ("StreamK", "DynamicWorkQueue",
     {"enableTDMA": False, "enableTDMB": False, "DebugPersistentKernelLoopForever": True}, False),
    ("DataParallel", "StaticGrid",
     {"enableTDMA": False, "enableTDMB": False, "_PersistentVectorEpilogueLds": True}, True),
    ("DataParallel", "StaticGrid", {"NumThreads": 32, "WavefrontSize": 32}, False),
    ("DataParallel", "StaticGrid", {"NumThreads": 32, "WavefrontSize": 32, "_PersistentVectorEpilogueLds": True},
     True),
    ("DataParallel", "StaticGrid", {"NumThreads": 32, "WavefrontSize": 32, "_PersistentVectorEpilogueLds": True,
                                    "PrefetchAcrossPersistent": 1}, False),
], ids=["tdm", "no_tdm", "queue", "hybrid", "queue_debug", "epilogue_lds", "one_wave", "one_wave_epilogue_lds",
        "one_wave_epilogue_lds_pap"])
def test_handoff_fences_lds(strategy, assignment, overrides, fences):
    """The persistent tile handoff ends with a workgroup barrier on more than one wave, with the
    epilogue vectors in LDS, in a spatial cluster or with the dynamic work queue; the
    TDM flush relies on it and emits none of its own. _handoffBarriersLds mirrors the predicate of
    WorkAssignment.splitPersistentTileHandoff, which drops the epilogue-vector term with
    PrefetchAcrossPersistent, and the rows below pin it: one wave keeps the barrier for the vectors
    without PrefetchAcrossPersistent and has none with it.

    The DynamicWorkQueue row is True: DynamicWorkQueue.closeLoop emits both phases of the handoff
    before its back-edge and checks the next work item only after re-entry, so every tile ends with
    the queue barrier. The Hybrid row is True: its static arm runs StaticGrid.closeLoop, whose
    multi-wave handoff has the barrier too. With DebugPersistentKernelLoopForever the predicate
    reports no barrier, so the flush keeps its own and that row is False.
    DataParallel pairs only with StaticGrid -- resolve_policy rejects every other assignment -- so
    the queue and hybrid rows exercise those assignments under StreamK.
    """
    kernel = {"TileProcessingStrategy": strategy, "WorkAssignment": assignment, "ClusterDim": [1, 1],
              "NumThreads": 128, "WavefrontSize": 32, "enableTDMA": True, "enableTDMB": True}
    kernel.update(overrides)
    assert _handoffBarriersLds(kernel) == fences


def test_handoff_barriers_lds_mirrors_split_persistent_tile_handoff(gfx1250_iim):
    """_handoffBarriersLds against the barrier WorkAssignment.splitPersistentTileHandoff emits, over its inputs: TDM
    loads of A, of B or of both (TDMInst 1, 2 and 3) on one wave or four, the epilogue vectors in LDS, a spatial
    cluster with and without ClusterBarrier, DebugPersistentKernelLoopForever and each assignment, with
    PrefetchAcrossPersistent off and on, which drops the epilogue-vector term of the handoff. Where it reports a
    barrier every arm of the handoff emits one. Outside
    DebugPersistentKernelLoopForever it reports the barrier of the static arm (StaticGrid, and the static arm of
    Hybrid) or of the queue (DynamicWorkQueue), and where a Hybrid kernel has none the queue fences its dynamic arm.
    With DebugPersistentKernelLoopForever it reports none, so the flush keeps its own. The handoff of a spatial cluster
    signals the next cluster tile through the writer's SGPR pool, for which a stub stands in, and its arrive signal is
    an SBarrier too, so a cell finds the workgroup barrier by its comment. With DebugPersistentKernelLoopForever the
    cluster handoff also reads the static partition of a whole writer, so those cells check only that the predicate
    reports no barrier; test_flush_has_no_duplicate_persistent_barrier emits a StreamK 3 cluster kernel."""
    import itertools
    from types import SimpleNamespace

    from tensilelite.Components.TDMStoreInst import _hybridStaticArmOnly
    from tensilelite.Components.WorkAssignment import DynamicWorkQueue, StaticGrid
    from toolchain_test_helpers import use_isa

    use_isa((12, 5, 0), 32)
    writer = SimpleNamespace(states=SimpleNamespace(memTokenEpilogue=0, asmCaps={"HasClusterBarrier": True}),
                             labels=SimpleNamespace(getNameInc=lambda name: name + "_0"),
                             sgprPool=SimpleNamespace(checkOut=lambda num, tag=None, **kwargs: 100,
                                                      checkIn=lambda idx: None))
    workgroupBarriers = ("hand compute LDS back to persistent TDM prefetch",
                         "hand epilogue LDS back to persistent compute", "Sync before persistent re-entry")

    def barrier(arm, kernel):
        text = "".join(str(module) for module in arm().splitPersistentTileHandoff(writer, kernel))
        return any(comment in text for comment in workgroupBarriers)

    arms = {"StaticGrid": [StaticGrid], "DynamicWorkQueue": [DynamicWorkQueue], "Hybrid": [StaticGrid, DynamicWorkQueue]}
    checked = 0
    for assignment, (tdmA, tdmB), waves, vectors, (clusterDim, clusterBarrier), debug, pap in itertools.product(
            arms, ((False, False), (True, False), (False, True), (True, True)), (1, 4), (False, True),
            (([1, 1], True), ([2, 1], True), ([2, 1], False)), (False, True), (0, 1)):
        kernel = {"TileProcessingStrategy": "StreamK", "WorkAssignment": assignment, "ClusterDim": clusterDim,
                  "ClusterBarrier": clusterBarrier, "NumThreads": 32 * waves, "WavefrontSize": 32,
                  "PrefetchAcrossPersistent": pap, "enableTDMA": tdmA, "enableTDMB": tdmB,
                  "_PersistentVectorEpilogueLds": vectors, "DebugPersistentKernelLoopForever": debug}
        fences = _handoffBarriersLds(kernel)
        if debug:
            assert not fences, kernel
            if clusterDim != [1, 1]:
                continue
        emitted = [barrier(arm, kernel) for arm in arms[assignment]]
        assert not fences or all(emitted), kernel
        if not debug:
            assert fences == emitted[0], kernel
            if assignment == "Hybrid":
                assert _hybridStaticArmOnly(kernel) and emitted[1], kernel
        checked += 1
    # Without a cluster with and without the debug loop, and the two cluster settings without it, each with
    # PrefetchAcrossPersistent off and on.
    assert checked == 3 * 4 * 2 * 2 * (2 + 2) * 2
