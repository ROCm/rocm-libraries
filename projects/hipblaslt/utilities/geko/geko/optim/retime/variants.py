# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The (strategy, XCC) variants of a tuned winner."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable

from geko.config_generator.fork_params.hw_profiles.gfx950.optimization_param import (
    SUBTILE_TILE_PROCESSING_STRATEGIES,
    SUBTILE_WORK_GROUP_MAPPING_XCC,
)

RETIME_VARIANTS = tuple(
    (strategy, xcc)
    for strategy in SUBTILE_TILE_PROCESSING_STRATEGIES
    for xcc in SUBTILE_WORK_GROUP_MAPPING_XCC
)

# Keys that name the old strategy and kernel; TensileLite regenerates them.
_STALE_KEYS = ("SolutionNameMin", "KernelNameMin", "SolutionUID")

_STREAMK_DIRECT_STORE_REASON = (
    "rejected by TensileLite: DirectStoreEpilogue needs TileProcessingStrategy None or DataParallel"
)


@dataclass
class Variant:
    """One (strategy, XCC) variant of a winner; ``state is None`` means dropped.

    ``sibling`` marks the winner's own pair with DirectStoreEpilogue off.
    """

    strategy: str
    xcc: int
    state: dict | None
    baseline: bool = False
    sibling: bool = False
    reason: str = ""
    index: int = -1


def _policy_tools() -> tuple[Callable[..., dict], type]:
    """Return TensileLite's execution-policy normalizer and the error type it raises."""
    try:
        from tensilelite.ExecutionPolicy import normalize_execution_policy
    except ImportError as exc:
        raise ImportError(
            "re-timing needs the tensilelite package; install it or pass the correct path to hipBLASLt. "
            f"Error: {exc}"
        ) from exc
    return normalize_execution_policy, ValueError


def _apply_policy(solution: dict, strategy: str, xcc: int) -> dict:
    """Change the selector pair the way TensileLite's ExperimentalLibrary does."""
    normalize, _ = _policy_tools()
    normalized = normalize(copy.deepcopy(solution), regenerate=False)
    normalized.pop("_PersistentLoop", None)
    normalized.update({"TileProcessingStrategy": strategy, "WorkGroupMappingXCC": xcc})
    normalized = normalize(
        normalized, explicit_keys={"TileProcessingStrategy", "WorkGroupMappingXCC"}
    )
    normalized["AssignedDerivedParameters"] = False
    normalized["AssignedProblemIndependentDerivedParameters"] = False
    return normalized


def _drop_stale_keys(state: dict) -> None:
    """Remove what pins the variant to the winner's kernel; a pinned CustomKernel makes TensileCreateLibrary
    dedup every variant into the winner's kernel."""
    for key in _STALE_KEYS:
        state.pop(key, None)
    custom = state.get("CustomKernel")
    if isinstance(custom, dict) and custom.get("generated"):
        del state["CustomKernel"]


def is_retimable(solution: dict) -> bool:
    """Whether the solution is a generated subtile solution (hand-written kernels are left alone)."""
    custom = solution.get("CustomKernel")
    if custom and not (isinstance(custom, dict) and custom.get("generated")):
        return False
    if solution.get("CustomKernelName"):
        return False
    return bool(solution.get("UseSubtileImpl"))


def _selector_pair(solution: dict, default_solution: dict) -> tuple[Any, Any]:
    return tuple(
        solution.get(key, default_solution.get(key))
        for key in ("TileProcessingStrategy", "WorkGroupMappingXCC")
    )


def _make_variant(
    solution: dict, strategy: str, xcc: int, baseline_pair: tuple[Any, Any]
) -> Variant:
    if (strategy, xcc) == baseline_pair:
        return Variant(strategy, xcc, copy.deepcopy(solution), baseline=True)
    # Mirrors TL's check, so the library build does not need a retry for each StreamK variant.
    if strategy == "StreamK" and solution.get("DirectStoreEpilogue"):
        return Variant(strategy, xcc, None, reason=_STREAMK_DIRECT_STORE_REASON)
    _, policy_error = _policy_tools()
    try:
        state = _apply_policy(solution, strategy, xcc)
    except policy_error as exc:
        return Variant(
            strategy, xcc, None, reason=f"rejected by TensileLite execution policy: {exc}"
        )
    _drop_stale_keys(state)
    return Variant(strategy, xcc, state)


def _direct_store_sibling(solution: dict, baseline_pair: tuple[Any, Any]) -> Variant:
    state = copy.deepcopy(solution)
    state["DirectStoreEpilogue"] = False
    state["AssignedDerivedParameters"] = False
    state["AssignedProblemIndependentDerivedParameters"] = False
    _drop_stale_keys(state)
    return Variant(*baseline_pair, state, sibling=True)


def make_variants(solution: dict, default_solution: dict) -> list[Variant]:
    """Build one variant per entry of RETIME_VARIANTS, in order, without mutating the solution.

    The GA winner's own pair is the baseline and carries the original solution. A baseline pair
    outside RETIME_VARIANTS is appended so the winner is always measured. The StreamK variants of a
    DirectStoreEpilogue winner are dropped with a reason, and its sibling is appended last.
    """
    baseline_pair = _selector_pair(solution, default_solution)
    variants = [
        _make_variant(solution, strategy, xcc, baseline_pair) for strategy, xcc in RETIME_VARIANTS
    ]
    if not any(v.baseline for v in variants):
        variants.append(Variant(*baseline_pair, copy.deepcopy(solution), baseline=True))
    if solution.get("DirectStoreEpilogue"):
        variants.append(_direct_store_sibling(solution, baseline_pair))
    return variants


def winner_index(size: list) -> int:
    """The SolutionIndex a logic size row points at."""
    return int(size[1][0])
