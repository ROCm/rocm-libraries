# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit coverage for the W2 width-neutral wave-mask opcodes.

The front end no longer hard-selects ``SMovB32 if WavefrontSize == 32 else
SMovB64`` (and the SAnd / SOr / SCMov / SAndSaveExec / SOrSaveExec equivalents).
Instead it emits a single width-neutral opcode (``SMovMask`` et al.) whose rocisa
constructor picks the b32 / b64 form from ``kernel().wavefront`` at build time.

Production on gfx1250 only ever exercises the wave32 (b32) arm because gfx1250 is
wave32-only. These tests drive the constructor under both an explicit wave32 and
an explicit wave64 ``setKernel`` context so the b64 arm -- the one real wave64
CDNA kernels (gfx942 / gfx950) take through the pure-rocisa path -- is pinned too.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_test_helpers import init_rocisa  # noqa: E402

from rocisa.container import sgpr  # noqa: E402
from rocisa.instruction import (  # noqa: E402
    SAndMask,
    SAndSaveExecMask,
    SBfmMask,
    SCMovMask,
    SMovMask,
    SOrMask,
    SOrSaveExecMask,
)

pytestmark = pytest.mark.unit

# (opcode class, mnemonic stem without the b32/b64 width suffix).
_CASES = [
    (SMovMask, "s_mov_b"),
    (SAndMask, "s_and_b"),
    (SOrMask, "s_or_b"),
    (SBfmMask, "s_bfm_b"),
    (SCMovMask, "s_cmov_b"),
    (SAndSaveExecMask, "s_and_saveexec_b"),
    (SOrSaveExecMask, "s_or_saveexec_b"),
]


def _build(cls, lane):
    """Construct @p cls with register operands sized to @p lane sgprs."""
    if cls in (SAndMask, SOrMask, SBfmMask):
        return cls(dst=sgpr(0, lane), src0=sgpr(2, lane), src1=sgpr(4, lane))
    return cls(dst=sgpr(0, lane), src=sgpr(2, lane))


@pytest.mark.parametrize("cls,stem", _CASES, ids=[c.__name__ for c, _ in _CASES])
def test_wave32_picks_b32(cls, stem):
    """wave32 (gfx1250) context -> the constructor emits the b32 form."""
    init_rocisa("gfx1250", 32)
    asm = str(_build(cls, 1)).strip()
    assert asm.startswith(stem + "32"), asm


@pytest.mark.parametrize("cls,stem", _CASES, ids=[c.__name__ for c, _ in _CASES])
def test_wave64_picks_b64(cls, stem):
    """wave64 (gfx942) context -> the constructor emits the b64 form.

    This is the arm gfx1250 production can never reach; wave64 CDNA kernels do,
    through the pure-rocisa constructor, so the b64 selection is load-bearing."""
    init_rocisa("gfx942", 64)
    asm = str(_build(cls, 2)).strip()
    assert asm.startswith(stem + "64"), asm
