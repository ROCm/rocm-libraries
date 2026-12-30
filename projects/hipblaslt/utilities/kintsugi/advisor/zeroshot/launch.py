# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The host's launch-grid limits in the dispatch replay.

TensileLite attaches ``LaunchLimits`` to every kernel that is not persistent
(``Contractions.TaskPredicate``). The Prediction library evaluates task predicates only under
uniform summation order, where it passes over a kernel whose launch grid exceeds the limit.
With the order off it selects the kernel, and the launch guard of the solution adapter then
refuses a linear grid above the same work-item count or a cluster grid above the cluster
limit, so nothing serves the size. Nothing here judges a kernel. The replay follows what
the host selects and launches.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

PREDICATE = "LaunchLimits"
# Task predicates TensileLite can attach, and where the replay evaluates each.
CLASSIFIED = {PREDICATE: "launch.reason", "WorkspaceCheck": "models.runtime_predicates"}
WORK_ITEMS_MAX = int(np.iinfo(np.uint32).max)  # LaunchLimits, ContractionTaskPredicates.hpp
CLUSTER_GRID_MAX = 65535  # KernelInvocation::MaxClusterGridDimYZ
# The handle's defaults per architecture, copied from the sources the file names.
POLICY = json.loads(Path(__file__).with_name("runtime_policy.json").read_text())
# Outcomes of a kernel at a size. With the order on it is passed over (refused) or undecidable
# on the CPU (unresolved). With the order off it is selected and refused at launch, or selected
# with an unknown outcome.
OUTCOMES = ("refused", "unresolved", "launch_refused", "selected_above_limit")


def policy(arch, scorer=None):
    """Whether hipBLASLt runs ``arch`` under uniform summation order, and where that is from.

    The scorer's launch policy if it reports one, else the handle's default for ``arch``.
    """
    found = getattr(scorer, "policy", None)
    found = found() if callable(found) else found
    if found is not None:
        return bool(found["uniform_summation_order"]), "scorer launch policy"
    order = POLICY["uniform_summation_order"]
    off = any(pattern in arch for pattern in order["off_when_arch_contains"])
    return bool(order["default"]) and not off, "hipBLASLt handle default"


def record(arch, scorer=None):
    """The JSON-ready record a synthesis keeps, with the policy and the cases it counts."""
    order, source = policy(arch, scorer)
    return {
        "predicate": PREDICATE,
        "uniform_summation_order": order,
        "policy_source": source,
        "kernel_sizes": dict.fromkeys(OUTCOMES, 0),
    }


def unresolved_reason(launch):
    """The certificate reason for pairs the replay could not decide, or None."""
    count = launch["kernel_sizes"]["unresolved"]
    if not count:
        return None
    return (
        f"host launch: {count} kernel-size pairs need the host's automatic split to tell "
        "whether the cluster grid fits"
    )


def carries(solution):
    """Whether TensileLite attaches the predicate to the kernel. It does to every kernel that is
    not persistent (``Contractions.TaskPredicate.ExtraPredicates``)."""
    from tensilelite.ExecutionPolicy import isPersistent

    return not isPersistent(solution)


def work_items(solution, m, n, batch):
    """Threads times work groups of the launch grid (the host packs no batch into x or y)."""
    threads = math.prod(solution.get("WorkGroup") or [solution["NumThreads"]])
    return threads * -(-m // solution["MacroTile0"]) * -(-n // solution["MacroTile1"]) * batch


def reason(solution, problem):
    """Why ``LaunchLimits`` rejects a kernel that carries it at a size, or None.

    A cluster launch also limits its cluster counts in y and z. Counts above that limit are
    the reason of a cluster launch whatever its work items are, because its launch guard
    refuses on them, so a batch count above the limit is never left to an unknown outcome.
    With an automatic split the y count is the host's to compute, so the answer is
    ``unresolved`` unless a split of one already exceeds it.
    """
    m, n, batch = problem["m"], problem["n"], problem["batch"]
    over = work_items(solution, m, n, batch) > WORK_ITEMS_MAX
    cluster = solution.get("ClusterDim") or [1, 1]
    if max(cluster[:2]) <= 1:
        return "work items" if over else None
    split = solution.get("GlobalSplitU", 1)
    rows = -(-n // solution["MacroTile1"]) * max(split, 1)
    if batch > CLUSTER_GRID_MAX or -(-rows // cluster[1]) > CLUSTER_GRID_MAX:
        return "cluster grid"
    if over:
        return "work items"
    return "unresolved" if split == -1 else None


def linear_grid(solution):
    """Whether the launch folds the grid into x, so its guard counts every work item."""
    version = (solution.get("InternalSupportParams") or {}).get("KernArgsVersion", 0)
    return version >= 1 and max((solution.get("ClusterDim") or [1, 1])[:2]) <= 1


def apply(admitted, solutions, shapes, launch):
    """``(selectable, launchable)`` of ``admitted`` (kernels x sizes), as the host behaves.

    ``launch`` is a ``record``; its counts grow. With the order on, a rejected or unresolved
    pair is neither. With it off every pair stays selectable, and one the launch guard refuses
    is not launchable. Selected at run time, it serves nothing.
    """
    selectable, launchable = admitted.copy(), admitted.copy()
    counts = launch["kernel_sizes"]
    order = launch["uniform_summation_order"]
    m, n, batch = (np.array([s[axis] for s in shapes], dtype=float) for axis in ("m", "n", "batch"))
    for row, solution in enumerate(solutions):
        if not admitted[row].any() or not carries(solution):
            continue
        clustered = max((solution.get("ClusterDim") or [1, 1])[:2]) > 1
        suspect = clustered | (work_items(solution, m, n, batch) > WORK_ITEMS_MAX)
        for column in np.flatnonzero(admitted[row] & suspect):
            why = reason(solution, shapes[column])
            if why is None or (why == "unresolved" and not order):
                continue
            if order:
                selectable[row, column] = launchable[row, column] = False
                counts["unresolved" if why == "unresolved" else "refused"] += 1
            elif why == "cluster grid" or linear_grid(solution):
                launchable[row, column] = False
                counts["launch_refused"] += 1
            else:
                counts["selected_above_limit"] += 1
    return selectable, launchable
