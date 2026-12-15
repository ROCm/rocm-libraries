# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Four-tile refills into the eleven-stage activation ring."""
from tensilelite.Components.Subtile import mxopt


def grouped_activation_prefetch_n512_refills(kernel, tile, distance):
    if not mxopt.enabled(kernel,'grouped-activation-prefetch'):
        return [tile+distance] if tile+distance<20 else []
    if tile==0:return [11]
    return list(range(tile+8,min(tile+12,20))) if tile>=4 and tile%4==0 else []


def grouped_activation_prefetch_n512_cohort_slots(kernel, future_tiles, groups):
    """Start a four-tile burst in the low half, preserving native copy groups."""
    if (mxopt.lds_ring.lds_ring_n512_gate(kernel)
            and not mxopt.enabled(kernel,'wide-row-activation-copies')
            and len(future_tiles)==4):
        assert len(groups)==20
        return (3,4,3,4,4,2)
    return None
