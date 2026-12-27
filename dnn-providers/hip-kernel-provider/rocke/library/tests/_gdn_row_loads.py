# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Shared GDN/KDA decode test helper: the single-wave ``fuse_conv`` specs the
``row_loads`` tests run, on the host and on the device.

A ``row_loads`` spec is one wave on a BPV=1 fused tile with ``fuse_conv``; a
named variant (:func:`row_loads_variants`) adds the knobs it runs with.
"""

from __future__ import annotations

import dataclasses as dc

from kernels.gfx950.gdn_decode import (
    GdnDecodeSpec,
    auto_late_row_inputs,
    row_loads_overrides,
)

# Heads of the fused tests: Hk == Hv, the one head layout fuse_conv takes.
FUSED_HEADS = dict(num_k_heads=16, num_v_heads=16)


def row_loads_variants(state_dtype: str) -> dict[str, dict]:
    """The knob sets a row_loads spec runs with, by name: none, conv_once
    (auto loads first at DK = DV = 128, WTK 4 / 8), conv_once under a
    waves_per_eu floor, and conv_once with the register-heavy knobs."""
    return {
        "plain": {},
        "conv_once": dict(conv_once=True),
        "conv_once_wpe4": dict(conv_once=True, waves_per_eu=4),
        "heavy": dict(
            conv_once=True,
            stream_rows=True,
            dpp_reduce=True,
            interleave_cols=state_dtype == "f32",
            state_load_hint="streaming",
            state_store_hint="streaming",
        ),
    }


def row_loads_auto(
    gate: str,
    state_dtype: str,
    head_dim: int,
    dtype: str,
    wtk: int,
    norm: bool,
    variant: str,
) -> GdnDecodeSpec:
    """The auto-order spec on the single-wave BPV=1 fused tile with ``wtk`` K
    lanes, with fuse_conv, the per-lane norm when ``norm`` and the knobs of
    ``variant``. Not validated."""
    return dc.replace(
        GdnDecodeSpec(),
        **FUSED_HEADS,
        num_warps=1,
        warp_threads_k=wtk,
        blocks_per_v_dim=1,
        **row_loads_variants(state_dtype)[variant],
        head_k_dim=head_dim,
        head_v_dim=head_dim,
        dtype=dtype,
        gate_kind=gate,
        state_dtype=state_dtype,
        fuse_conv=True,
        fuse_out_norm=norm,
    )


def row_loads_forced(auto: GdnDecodeSpec) -> GdnDecodeSpec:
    """``auto`` forced to the row order auto does not choose."""
    forced = dc.replace(
        auto, row_loads="first" if auto_late_row_inputs(auto) else "late"
    )
    assert row_loads_overrides(forced), forced.kernel_name()
    return forced
