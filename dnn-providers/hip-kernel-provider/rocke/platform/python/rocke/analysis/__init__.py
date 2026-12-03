# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Static analysis helpers for CK DSL kernels.

The optimisation runbook repeatedly asks for evidence from the lowered
program: how many MFMAs were issued, whether an async DRAM->LDS intrinsic
actually appeared, whether the epilogue lowered to vector stores, how many
barriers/waits are in the hot path, and what resources the code object uses.

This package turns those checks into reusable Python APIs instead of ad hoc
`llvm-objdump | grep` shell fragments.
"""

from __future__ import annotations

from .hot_loop import (
    HotLoop,
    diff_hot_loops,
    find_hot_loop,
    find_hot_loops,
    hot_loop_of_hsaco,
    kernel_counts,
)
from .ir import LlvmIrStats, analyze_llvm_ir
from .isa import (
    HsacoAnalysis,
    IsaStats,
    ResourceInfo,
    analyze_hsaco,
    parse_isa,
    parse_resources,
)
from .report import VariantReport, compare_variant_reports

__all__ = [
    "HotLoop",
    "HsacoAnalysis",
    "IsaStats",
    "LlvmIrStats",
    "ResourceInfo",
    "VariantReport",
    "analyze_hsaco",
    "analyze_llvm_ir",
    "compare_variant_reports",
    "diff_hot_loops",
    "find_hot_loop",
    "find_hot_loops",
    "hot_loop_of_hsaco",
    "kernel_counts",
    "parse_isa",
    "parse_resources",
]
