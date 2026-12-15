# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Publish both K halves once when they share a private whole-K stage."""
from rocisa.instruction import DSLoadB32, DSLoadB128, MFMAInstruction, MXMFMAInstruction, MUBUFReadInstruction, SBarrier, SWaitCnt
from tensilelite.Components.Subtile import mxopt


def coalesced_lds_reuse_n512_whole_stage(kernel):
    return mxopt.lds_ring.lds_ring_n512_gate(kernel)


def coalesced_lds_reuse_n512_publish_once(kernel, state, tile):
    """The final PLR iteration reuses the stage already published at tile18."""
    if not coalesced_lds_reuse_n512_whole_stage(kernel):
        return False
    published=state.setdefault('published_stages',set())
    repeated=tile in published
    published.add(tile)
    return repeated


def coalesced_lds_reuse_mt256_loop(kernel, label, module):
    """Read all current activation operands before one LDS reuse barrier."""
    if not mxopt.common.common_mt256_config(kernel) or not label.startswith('MAINLOOP'):
        return module
    items = list(module.flatitems())
    # Develop's follower schedule reads both operands and scales between its two reuse barriers.
    current = [x for x in items if isinstance(x, (DSLoadB128, DSLoadB32))
               and ' MT=n ' in x.comment]
    assert len(current) in (16, 20)  # C1 refreshes its follower scales in the late shadow.
    items = [x for x in items if x not in current]
    first = next(i for i,x in enumerate(items) if isinstance(x,(MFMAInstruction,MXMFMAInstruction)))
    items[first:first] = current
    barriers = [i for i,x in enumerate(items) if isinstance(x,SBarrier)]
    assert len(barriers) == 2
    remove = set(barriers)
    for i in barriers:
        wait = next(j for j in range(i-1,-1,-1) if isinstance(items[j], SWaitCnt) and items[j].dscnt == 0)
        remove.add(wait)
    items = [x for i,x in enumerate(items) if i not in remove]
    first = next(i for i,x in enumerate(items) if isinstance(x,MUBUFReadInstruction))
    items[first:first] = [SWaitCnt(dscnt=0,comment='MT256 all old LDS reads before reuse'),
                         SBarrier(comment='MT256 single current-tile reuse barrier')]
    next_read = next(i for i,x in enumerate(items) if isinstance(x,DSLoadB128) and ' MT=n+1 ' in x.comment)
    items[next_read:next_read] = [SWaitCnt(dscnt=0,vlcnt=0,comment='MT256 next epoch publication drain'), SBarrier(comment='MT256 next epoch publication')]
    module.setItems(items)
    return module


def coalesced_lds_reuse_is_mt256(kernel):
    """Select this optimization's exact four-wave owner."""
    return (mxopt.variant(kernel, "coalesced-lds-reuse") == "mt256"
            and mxopt.common.common_mt256_config(kernel))
