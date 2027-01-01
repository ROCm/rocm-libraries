# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tiling ANALYSIS / modeling layer -- PURE calc, no matplotlib. The shared, tested backend that the
visualization package, the ``/coalescing`` skill, and agents all ground on so nobody re-rolls the math.

Public API:
- vectorization: ``vector_transactions`` (b128-capped hardware-transaction pattern of a global or LDS access),
  ``widest_vector_units`` (a run's widest access), ``widest_word_group`` (a packed run's widest access of
  whole word groups), ``MAX_ACCESS_BITS`` (the one home of the 128-bit access cap),
  ``addr_fn_from_strides``, ``MEMORY_SPACES``.
- coalescing:    ``analyze_coalescing`` -> ``CoalescingReport`` (cross-lane cache-line fusion; fused vs scattered).
- geometry:      ``resolve_origin`` / ``resolve_value`` (symbolic-origin resolver).
- roundtrip:     ``verify_lds_roundtrip`` (gate 1: the per-half LDS addressing round-trip).
- soundness:     ``verify_mma_soundness`` (gate 2: the recorded-MMA sound-MAC check).
"""

from .coalescing import (
    CoalescingReport,
    Instruction,
    analyze_coalescing,
    assert_asm_backed,
)
from .geometry import OriginResolutionError, resolve_origin, resolve_value
from .roundtrip import RoundTripError, verify_lds_roundtrip
from .soundness import MmaSoundnessError, verify_mma_soundness
from .vectorization import (
    MAX_ACCESS_BITS,
    MEMORY_SPACES,
    addr_fn_from_strides,
    vector_transactions,
    widest_vector_units,
    widest_word_group,
)

__all__ = [
    "vector_transactions",
    "widest_vector_units",
    "widest_word_group",
    "MAX_ACCESS_BITS",
    "addr_fn_from_strides",
    "MEMORY_SPACES",
    "analyze_coalescing",
    "CoalescingReport",
    "Instruction",
    "assert_asm_backed",
    "resolve_origin",
    "resolve_value",
    "OriginResolutionError",
    "verify_lds_roundtrip",
    "RoundTripError",
    "verify_mma_soundness",
    "MmaSoundnessError",
]
