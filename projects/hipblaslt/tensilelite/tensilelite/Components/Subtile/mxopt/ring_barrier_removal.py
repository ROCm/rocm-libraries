"""Shape-specific ring barrier removal implementations."""
from tensilelite.Components.Subtile import mxopt
from rocisa.instruction import SWaitCnt

# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

def ring_barrier_removal_n512_reuse_is_private(kernel):
    """The two per-half WAR barriers are redundant in a three-stage ring."""
    return (mxopt.enabled(kernel,'ring-barrier-removal')
        and mxopt.lds_ring.lds_ring_n512_gate(kernel))





def ring_barrier_removal_n2048_gate(kernel):
    return (mxopt.variant(kernel,'ring-barrier-removal') == 'n2048'
        and mxopt.common.common_has_n2048_tile(kernel)
        and mxopt.variant(kernel,'decoupled-weight-waits') == 'n2048'
        and mxopt.variant(kernel,'scale-preload') == 'n2048')


def ring_barrier_removal_n2048_can_omit_war(kernel, tile):
    """The publication barrier retires prefetched B reads after a DS drain.

    Tile zero reads B after its publication barrier, so it retains the startup
    WAR barrier. Preloaded scale panels never reuse a live activation stage.
    """
    return ring_barrier_removal_n2048_gate(kernel) and tile > 0


def ring_barrier_removal_n2048_publication_wait(kernel, tile, frontier, prefetched_scales):
    """Retire prefetched B operands before the publication barrier reuses LDS."""
    retired = ring_barrier_removal_n2048_can_omit_war(kernel, tile)
    return SWaitCnt(vlcnt=frontier, dscnt=0 if retired or prefetched_scales else -1)
