# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The exact text of an attention band-bound refusal, for the tests that pin it.

``rocke.helpers.attention_band`` refuses a band bound at or past ``I32_FAR``
(2**30) with ``"{name} must be < 1073741824 (2**30): a larger bound is past every
key and would overflow the i32 band arithmetic; use {hint}, got {value}"``, the
hint saying how that bound spells "no bound", and a bound where -1 means
unbounded that is below -1 with ``"{name} must be >= -1 (-1 = unbounded), got
{value}"``. The Python tests spell the expected text through these functions
rather than restating it. Two other homes restate it: the emitter pairs'
``_EXPECTED_REJECTIONS``, regular expressions the byte-identity gate reads
without importing the emitter, and the C test programs under
``platform/tests/instances``, which spell their own.
"""

from __future__ import annotations

__all__ = [
    "band_bound_past_i32_far_reason",
    "left_or_right_bound_below_minus_one_reason",
    "left_or_right_bound_past_i32_far_reason",
    "sliding_window_past_i32_far_reason",
]


def band_bound_past_i32_far_reason(
    name: str, value: int, *, unbounded_hint: str
) -> str:
    """The reason for the band bound ``name = value`` at or past ``I32_FAR``;
    ``unbounded_hint`` is what the bound takes for no bound."""
    return (
        f"{name} must be < 1073741824 (2**30): a larger bound is past every key "
        f"and would overflow the i32 band arithmetic; use {unbounded_hint}, got "
        f"{value}"
    )


def sliding_window_past_i32_far_reason(value: int) -> str:
    """The reason for a ``sliding_window`` (0 = no window) at or past ``I32_FAR``."""
    return band_bound_past_i32_far_reason(
        "sliding_window", value, unbounded_hint="0 for no window"
    )


def left_or_right_bound_past_i32_far_reason(name: str, value: int) -> str:
    """The reason for a bound ``name`` where -1 means unbounded, at or past
    ``I32_FAR``."""
    return band_bound_past_i32_far_reason(
        name, value, unbounded_hint="-1 for unbounded"
    )


def left_or_right_bound_below_minus_one_reason(name: str, value: int) -> str:
    """The reason for a bound ``name`` where -1 means unbounded, below -1."""
    return f"{name} must be >= -1 (-1 = unbounded), got {value}"
