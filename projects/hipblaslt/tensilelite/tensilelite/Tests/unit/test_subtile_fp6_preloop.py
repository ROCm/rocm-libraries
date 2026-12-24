# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The preloop of a gfx950 fp6 K-step ring kernel.

The preloop reads K step 0 from ring slot 0, then refills that slot with
K step R.  Other waves may still be reading the slot, so the refill must sit
behind a barrier as well as the wave's own lgkmcnt wait.
"""

import re

import pytest

from subtile_fp6_test_helpers import emit

pytestmark = pytest.mark.unit

_MT64x64 = [16, 16, 128, 1, 1, 2, 2, 2, 2]


def test_preloop_ring_refill_waits_for_every_wave(gp_gfx950, gfx950_iim, assembler):
    src = emit(gfx950_iim, assembler, _MT64x64, depth_u=512, problem={"SwizzleTensorA": True},
               PrefetchGlobalRead=1)
    lines = src.splitlines()
    loop = next(i for i, l in enumerate(lines) if l.startswith("label_LoopBeginL"))
    refill = next(i for i, l in enumerate(lines[:loop])
                  if re.search(r"buffer_load_dwordx4 .*SrdA.* lds // A \w+ K 2 ", l))
    lastRead = max(i for i, l in enumerate(lines[:refill]) if "ds_read" in l and "SubtileA" in l)
    between = lines[lastRead:refill]
    assert any(l.startswith("s_waitcnt lgkmcnt(0)") for l in between)
    assert any(l.startswith("s_barrier") for l in between)
