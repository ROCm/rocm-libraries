# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""PrefetchGL2FixedG: GL2PrefetchLoad.padNumInst raises the prefetch instruction counts to a fixed total."""
import math

import pytest

from tensilelite.Common.GL2PrefetchFixedG import FIXED_G, fixedG
from tensilelite.Components.GL2Prefetch import GL2PrefetchLoad


def _problem(a="H", b="H", mx=False):
    return {"DataTypeA": a, "DataTypeB": b, "MXBlockA": 32 if mx else 0, "MXBlockB": 32 if mx else 0}


def _tp(nc, nl):
    return {"gl2nc": nc, "gl2nl": nl, "gl2Padded": False}


def _kernel(fixed=True, **problem):
    return {"PrefetchGL2FixedG": fixed, "ProblemType": _problem(**problem)}


def test_table_lookup():
    assert fixedG(_problem("H", "H")) == 10
    assert fixedG(_problem("F8", "F8", mx=True)) == 8
    assert fixedG(_problem("F8", "F4")) == 0
    assert all(g > 0 for g in FIXED_G.values())


def test_off_leaves_counts_alone():
    tps = [_tp(512, 8), _tp(128, 2)]
    GL2PrefetchLoad.padNumInst(_kernel(fixed=False), tps)
    assert [t["gl2nl"] for t in tps] == [8, 2]
    assert not any(t["gl2Padded"] for t in tps)


def test_already_at_target_is_not_padded():
    tps = [_tp(512, 8), _tp(128, 2)]
    GL2PrefetchLoad.padNumInst(_kernel(), tps)
    assert [t["gl2nl"] for t in tps] == [8, 2]
    assert not any(t["gl2Padded"] for t in tps)


@pytest.mark.parametrize("nc, nl", [((1024, 1024), (1, 1)), ((256, 40), (1, 1)), ((512, 128), (3, 1))])
def test_total_reaches_target_and_only_grows(nc, nl):
    tps = [_tp(c, n) for c, n in zip(nc, nl)]
    GL2PrefetchLoad.padNumInst(_kernel(), tps)
    assert sum(t["gl2nl"] for t in tps) == 10
    assert all(t["gl2nl"] >= n for t, n in zip(tps, nl))
    assert [t["gl2Padded"] for t in tps] == [t["gl2nl"] > n for t, n in zip(tps, nl)]


def test_extra_goes_to_the_busiest_tensor():
    # A covers 512 chunks per instruction, B 16: the three extra all go to A (256, 171, 128 chunks).
    tps = [_tp(512, 1), _tp(16, 1)]
    GL2PrefetchLoad.padNumInst(_kernel(a="I8", b="I8"), tps)  # G = 5
    assert [t["gl2nl"] for t in tps] == [4, 1]


def test_too_many_instructions_is_an_error():
    with pytest.raises(AssertionError):
        GL2PrefetchLoad.padNumInst(_kernel(a="I8", b="I8"), [_tp(2000, 3), _tp(2000, 3)])


@pytest.mark.parametrize("nc, nl, coop", [(1024, 3, 2048), (1024, 5, 2048), (130, 6, 64), (1, 4, 64), (512, 8, 64), (37, 5, 128)])
def test_padded_chunk_indices_cover_the_block(nc, nl, coop):
    """Mirror of calculateStartAddr: thread shift, per-instruction chain, clamp of every index."""
    ncPerInst = math.ceil(nc / nl)
    bits = int(math.log2(coop // ncPerInst))
    seen = set()
    for i in range(nl):
        for t in range(coop):
            seen.add(min((t >> bits) + i * ncPerInst, nc - 1))
    assert seen == set(range(nc))
