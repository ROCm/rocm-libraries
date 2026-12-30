# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The dispatch replay follows the host's launch-grid task predicate and its policy."""

import re
import types
from pathlib import Path

import numpy as np
import pytest
from kintsugi.advisor.zeroshot import launch

from . import pick_cases
from .advisor_cases import needs_generator
from .pick_cases import needs_scorer

HIPBLASLT = Path(__file__).resolve().parents[3]
HOST = HIPBLASLT / "tensilelite"
PLAIN = {
    "WorkGroup": [8, 8, 1],
    "MacroTile0": 16,
    "MacroTile1": 16,
    "DepthU": 16,
    "InternalSupportParams": {"KernArgsVersion": 3},
}
STREAM = dict(PLAIN, TileProcessingStrategy="StreamK")
# 64 threads and one work group per batch give 167471200 * 64 work items.
HUGE = {"m": 2, "n": 1, "k": 8, "batch": 167471200}
SMALL = {"m": 2, "n": 1, "k": 8, "batch": 4}


def _record(order):
    """A launch record for a device that runs with uniform summation order on or off."""
    scorer = types.SimpleNamespace(policy={"uniform_summation_order": order})
    return launch.record("any", scorer)


def test_constants_and_policy_follow_the_host_sources():
    predicates = (HOST / "include/Tensile/ContractionTaskPredicates.hpp").read_text()
    body = predicates.split("struct LaunchLimits", 1)[1].split("struct WorkspaceCheck", 1)[0]
    limit = re.search(r"workItems > std::numeric_limits<(\w+)_t>::max\(\)", body).group(1)
    assert launch.WORK_ITEMS_MAX == np.iinfo(limit).max
    grid = re.search(
        r"MaxClusterGridDimYZ\s*=\s*(\d+)", (HOST / "include/Tensile/Tensile.hpp").read_text()
    )
    assert launch.CLUSTER_GRID_MAX == int(grid.group(1))
    # Every task predicate the host can deserialize is evaluated somewhere in the replay.
    traits = (HOST / "include/Tensile/Serialization/Predicates.hpp").read_text()
    task = traits.split("SubclassMappingTraits<Predicates::Predicate<Task>, IO>", 1)[1]
    task = task.split("GetSubclasses()", 1)[1].split("return rv;", 1)[0]
    assert set(re.findall(r"Pair<Predicates::Contraction::(\w+)>", task)) == set(launch.CLASSIFIED)
    # The loader never packs a batch into the grid's x or y.
    state = (HOST / "src/msgpack/SolutionState.cpp").read_text()
    assert re.findall(r"packBatchDims\s*=\s*(\w+);", state) == ["0"]
    # The generator and the loader attach the predicate to every kernel that is not persistent.
    generator = (HOST / "tensilelite/Contractions.py").read_text()
    extra = generator.split("def ExtraPredicates(cls, state):", 1)[1].split("return rv", 1)[0]
    assert re.search(r"if not isPersistent\(state\):\s*rv \+= \[cls\('LaunchLimits'\)\]", extra)
    assert re.search(
        r"if\(!policyOf\(d\)\.persistent\(\)\)\s*predicates\.push_back\(\s*"
        r"std::make_shared<Predicates::Contraction::LaunchLimits>\(\)\);",
        state,
    )
    # The handle's default, as the policy table copies it.
    table = launch.POLICY["uniform_summation_order"]
    handle = (HIPBLASLT / "library/src/amd_detail/rocblaslt/src/handle.cpp").read_text()
    off = handle.split("uniform_summation_order = 0;", 1)[0].rsplit("gcnArchName", 1)[1]
    assert re.findall(r'arch\.find\("(\w+)"\)', off) == table["off_when_arch_contains"]
    header = (HIPBLASLT / "library/src/amd_detail/rocblaslt/src/include/handle.h").read_text()
    default = re.search(r"uniform_summation_order\s*=\s*(\d+);", header).group(1)
    assert int(default) == table["default"] == 1
    assert launch.policy("another") == (True, "hipBLASLt handle default")
    for pattern in table["off_when_arch_contains"]:
        assert launch.policy(pattern + "0")[0] is False


def test_the_scorer_policy_replaces_the_handle_default():
    class Scorer:
        policy = {"uniform_summation_order": False}

    assert launch.policy("another", Scorer()) == (False, "scorer launch policy")
    Scorer.policy = lambda self: {"uniform_summation_order": True}
    off = launch.POLICY["uniform_summation_order"]["off_when_arch_contains"][0]
    assert launch.record(off, Scorer())["uniform_summation_order"] is True


def test_work_items_and_cluster_grids():
    assert launch.work_items(PLAIN, 2, 1, 167471200) == 10_718_156_800
    assert launch.reason(PLAIN, HUGE) == "work items"
    assert launch.reason(PLAIN, SMALL) is None
    edge = launch.WORK_ITEMS_MAX // 64
    assert launch.reason(PLAIN, dict(HUGE, batch=edge)) is None
    assert launch.reason(PLAIN, dict(HUGE, batch=edge + 1)) == "work items"
    # 17 x 33 tiles of 16 x 16 in each of two batches.
    assert launch.work_items(PLAIN, 257, 513, 2) == 64 * 17 * 33 * 2
    cluster = dict(PLAIN, ClusterDim=[2, 2], GlobalSplitU=1)
    assert launch.reason(cluster, SMALL) is None
    assert launch.reason(cluster, dict(SMALL, batch=65536)) == "cluster grid"
    rows = 16 * 2 * 65535
    assert launch.reason(cluster, dict(SMALL, n=rows)) is None
    assert launch.reason(cluster, dict(SMALL, n=rows + 1)) == "cluster grid"
    assert launch.reason(dict(cluster, GlobalSplitU=2), dict(SMALL, n=rows)) == "cluster grid"
    automatic = dict(cluster, GlobalSplitU=-1)
    assert launch.reason(automatic, SMALL) == "unresolved"
    assert launch.reason(automatic, dict(SMALL, n=rows + 1)) == "cluster grid"


def _counts(**found):
    return {**dict.fromkeys(launch.OUTCOMES, 0), **found}


@needs_generator
def test_the_replay_follows_the_host_under_either_order():
    solutions = [PLAIN, STREAM]
    assert [launch.carries(s) for s in solutions] == [True, False]
    shapes = [SMALL, HUGE]
    admitted = np.ones((2, 2), dtype=bool)

    def replay(order, kernels=solutions):
        record = _record(order)
        rows = len(kernels)
        selectable, launchable = launch.apply(admitted[:rows], kernels, shapes, record)
        # The plain kernel ranks first at every size, so the pick is the first selectable row.
        picks = [
            next((row for row in range(rows) if selectable[row, column]), -1)
            for column in range(len(shapes))
        ]
        return picks, selectable, launchable, record["kernel_sizes"]

    # With the order on, the host passes over the plain kernel and launches the persistent one.
    picks, selectable, launchable, counts = replay(True)
    assert picks == [0, 1] and not selectable[0, 1] and selectable[1].all()
    assert (selectable == launchable).all() and counts == _counts(refused=1)
    # With the order off, the host selects the plain kernel and its launch is refused.
    picks, selectable, launchable, counts = replay(False)
    assert picks == [0, 0] and selectable.all()
    assert launchable.tolist() == [[True, False], [True, True]]
    assert counts == _counts(launch_refused=1)
    assert admitted.all()
    # Without a persistent kernel the size is served by nothing under the order.
    assert replay(True, solutions[:1])[0] == [0, -1]
    # A grid the host does not fold into x has no work-item guard, so the outcome is the host's.
    older = dict(PLAIN, InternalSupportParams={"KernArgsVersion": 0})
    picks, selectable, launchable, counts = replay(False, [older])
    assert launchable.all() and counts == _counts(selected_above_limit=1)


@needs_generator
@needs_scorer
def test_the_runtime_scorers_pick_follows_the_host_under_either_order():
    """The replay above over kernels TensileLite derived, with ``RuntimeScorer.picks`` on a
    device under either policy. The selection reads the masks ``launch.apply`` returns."""
    from kintsugi.advisor.zeroshot import scoring, synth

    arch = pick_cases.DEVICES[0]
    search = pick_cases.synthesis(arch)
    probe = synth.mi_probe_genome(search.instruction)
    plain, stream = (
        search._stored(found) for found in pick_cases.derive(search, [probe, dict(probe, sk=3)])
    )
    # A tile deeper than LDS holds and of lower intensity, so Origami ranks it after the plain one.
    stream = dict(stream, MacroTile0=16, MacroTile1=16, DepthU=65536, SolutionIndex=1)
    solutions = [plain, stream]
    assert [launch.carries(s) for s in solutions] == [True, False]
    assert launch.linear_grid(plain)
    assert [launch.reason(plain, shape) for shape in (SMALL, HUGE)] == [None, "work items"]
    shapes = [SMALL, HUGE]
    admitted = np.ones((2, 2), dtype=bool)

    def replay(order, kernels=solutions):
        policy = {"uniform_summation_order": int(order)}
        device = pick_cases.reference(arch)
        scorer = scoring.RuntimeScorer(arch, search.logic_type, device=device, policy=policy)
        record = launch.record(arch, scorer)
        assert record["uniform_summation_order"] is order
        rows = len(kernels)
        selectable, launchable = launch.apply(admitted[:rows], kernels, shapes, record)
        for shape in shapes:  # the plain kernel ranks first at every size
            assert scorer.native_order(kernels, shape)[0] == 0, shape
        picks = scorer.picks(kernels, shapes, selectable)
        return picks.tolist(), selectable, launchable, record["kernel_sizes"]

    # With the order on, the host passes over the plain kernel and launches the persistent one.
    picks, selectable, launchable, counts = replay(True)
    assert picks == [0, 1] and not selectable[0, 1] and selectable[1].all()
    assert (selectable == launchable).all() and counts == _counts(refused=1)
    # With the order off, the host selects the plain kernel and its launch is refused.
    picks, selectable, launchable, counts = replay(False)
    assert picks == [0, 0] and selectable.all()
    assert launchable.tolist() == [[True, False], [True, True]]
    assert counts == _counts(launch_refused=1)
    assert admitted.all()
    # Without a persistent kernel the size is served by nothing under the order.
    assert replay(True, solutions[:1])[0] == [0, -1]
    # A grid the host does not fold into x has no work-item guard, so the outcome is the host's.
    support = dict(plain["InternalSupportParams"], KernArgsVersion=0)
    older = dict(plain, InternalSupportParams=support)
    assert not launch.linear_grid(older)
    picks, selectable, launchable, counts = replay(False, [older])
    assert picks == [0, 0] and launchable.all() and counts == _counts(selected_above_limit=1)


@needs_generator
def test_an_unresolved_cluster_grid_is_counted_and_fails_the_certificate():
    automatic = dict(PLAIN, ClusterDim=[2, 2], GlobalSplitU=-1)
    admitted = np.ones((1, 2), dtype=bool)
    record = _record(True)
    assert launch.unresolved_reason(record) is None
    selectable, launchable = launch.apply(admitted, [automatic], [SMALL, HUGE], record)
    assert not selectable.any() and not launchable.any()
    assert record["kernel_sizes"] == _counts(refused=1, unresolved=1)
    assert "1 kernel-size pairs" in launch.unresolved_reason(record)
    off = _record(False)
    selectable, launchable = launch.apply(admitted, [automatic], [SMALL, HUGE], off)
    # HUGE has 167,471,200 batches, which are as many clusters in z. The launch guard refuses
    # a cluster launch above the cluster limit, whatever its work items are.
    assert selectable.all() and launchable.tolist() == [[True, False]]
    assert off["kernel_sizes"] == _counts(launch_refused=1)
    assert launch.unresolved_reason(off) is None
    # The cluster limit is the launch guard's too.
    fixed = dict(automatic, GlobalSplitU=1)
    selectable, launchable = launch.apply(admitted, [fixed], [SMALL, dict(SMALL, batch=65536)], off)
    assert selectable.all() and launchable.tolist() == [[True, False]]
    assert off["kernel_sizes"] == _counts(launch_refused=2)


@needs_generator
def test_a_cluster_launch_above_the_cluster_limit_is_refused_whatever_its_work_items():
    """The launch guard of a cluster launch counts its clusters, not its work items. A batch
    count above the cluster limit is refused at launch also where the work items are above
    their limit, and is never left to an unknown outcome."""
    cluster = dict(PLAIN, ClusterDim=[2, 2], GlobalSplitU=1)
    automatic = dict(cluster, GlobalSplitU=-1)
    # At HUGE both limits are exceeded: 64 work items for each of 167,471,200 batches, and as
    # many clusters in z as batches.
    assert launch.work_items(cluster, 2, 1, HUGE["batch"]) > launch.WORK_ITEMS_MAX
    assert HUGE["batch"] > launch.CLUSTER_GRID_MAX
    assert launch.reason(cluster, HUGE) == launch.reason(automatic, HUGE) == "cluster grid"
    # 2^20 tiles in x for each of 100 batches are above the work-item limit alone.
    wide = {"m": 16 << 20, "n": 1, "k": 8, "batch": 100}
    assert launch.work_items(cluster, wide["m"], 1, 100) > launch.WORK_ITEMS_MAX
    assert launch.reason(cluster, wide) == launch.reason(automatic, wide) == "work items"
    # A kernel without a cluster launch has no cluster grid, so its work items are its reason.
    assert launch.reason(PLAIN, HUGE) == "work items"
    shapes, admitted = [SMALL, wide, HUGE], np.ones((2, 3), dtype=bool)
    # With the order off the host selects either kernel everywhere. Its launch guard refuses
    # HUGE, and the outcome of the wide grid is the host's.
    off = _record(False)
    selectable, launchable = launch.apply(admitted, [cluster, automatic], shapes, off)
    assert selectable.all() and launchable.tolist() == [[True, True, False]] * 2
    assert off["kernel_sizes"] == _counts(selected_above_limit=2, launch_refused=2)
    # With the order on the host passes over both kernels at both sizes, by either reason.
    on = _record(True)
    selectable, launchable = launch.apply(admitted, [cluster, automatic], shapes, on)
    assert (selectable == launchable).all()
    assert selectable.tolist() == [[True, False, False], [False, False, False]]
    assert on["kernel_sizes"] == _counts(refused=4, unresolved=1)


@pytest.mark.parametrize("order", [True, False])
def test_rows_without_an_admitted_size_are_left_alone(order):
    record = _record(order)
    nothing = np.zeros((1, 2), dtype=bool)
    for mask in launch.apply(nothing, [PLAIN], [SMALL, HUGE], record):
        assert not mask.any()
    assert not any(record["kernel_sizes"].values())
