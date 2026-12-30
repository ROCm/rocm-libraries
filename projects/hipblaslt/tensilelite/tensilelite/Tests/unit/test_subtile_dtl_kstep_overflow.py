# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""_dtlKStepOperands: the soffset SGPR a DTL K step needs fails fast when it would pass MaxSgpr."""

from types import SimpleNamespace

import pytest

from rocisa.code import Module
from rocisa.container import sgpr
from rocisa.enum import RegisterType
from rocisa.register import RegisterPool

from tensilelite.Common import DebugConfig
from tensilelite.Common.Utilities import MUBUF_OFFSET12_MAX
from tensilelite.Components.Subtile.SubtileGREmit import _checkInKStepSoffset, _dtlKStepOperands
from tensilelite.KernelWriterAssembly import KernelWriterAssembly

pytestmark = pytest.mark.unit

MAX_SGPR = 102
BIG_STEP = MUBUF_OFFSET12_MAX + 1


def _writer(freeSgprs, assertOnOverflow=False, forceGenerateKernel=False):
    """Writer whose SGPR pool has every register below MaxSgpr - freeSgprs checked out."""
    kw = object.__new__(KernelWriterAssembly)
    kw.debugConfig = DebugConfig(forceGenerateKernel=forceGenerateKernel)
    kw.db = {"AssertOnSgprOverflow": assertOnOverflow}
    kw.states = SimpleNamespace(
        regCaps={"MaxSgpr": MAX_SGPR},
        overflowedResources=0,
        overflowPendingRA=0,
        postLoopStoreInNll=False,
        subtileOverflowIsFatal=False,
        kernel={},
        kernelName="KernelUnderTest",
    )
    kw.sgprPool = RegisterPool(0, RegisterType.Sgpr, defaultPreventOverflow=False)
    kw.sgprPool.checkOut(MAX_SGPR - freeSgprs, tag="filler")
    kw.vgprPool = RegisterPool(0, RegisterType.Vgpr, defaultPreventOverflow=False)
    return kw


def test_step_within_offset12_needs_no_sgpr():
    kw = _writer(freeSgprs=0)
    module = Module("t")
    assert _dtlKStepOperands(module, kw, "A", MUBUF_OFFSET12_MAX, 0) == (MUBUF_OFFSET12_MAX, 0, None)
    assert kw.states.overflowedResources == 0
    assert str(module) == ""


def test_step_past_offset12_takes_the_last_free_sgpr():
    kw = _writer(freeSgprs=1)
    offset12, soffset, temp = _dtlKStepOperands(Module("t"), kw, "A", BIG_STEP, 0)
    assert (offset12, temp) == (0, MAX_SGPR - 1)
    assert str(soffset) == f"s{temp}"
    assert kw.states.overflowedResources == 0


def test_step_past_offset12_with_a_full_pool_is_an_sgpr_overflow(capsys):
    kw = _writer(freeSgprs=0)
    with pytest.raises(RuntimeError, match="resulted in error 2$"):
        _dtlKStepOperands(Module("t"), kw, "A", BIG_STEP, 0)
    assert kw.states.overflowedResources == 2
    assert "for grKStepSoffsetA" in capsys.readouterr().out


def test_overflow_continues_with_force_generate_kernel():
    kw = _writer(freeSgprs=0, forceGenerateKernel=True)
    _, _, temp = _dtlKStepOperands(Module("t"), kw, "B", BIG_STEP, 0)
    assert temp == MAX_SGPR
    assert kw.states.overflowedResources == 2


def test_overflow_raises_and_releases_the_sgpr_under_assert_on_sgpr_overflow():
    kw = _writer(freeSgprs=0, assertOnOverflow=True)
    with pytest.raises(RuntimeError, match="k step soffset SGPR overflow"):
        _dtlKStepOperands(Module("t"), kw, "A", BIG_STEP, 0)
    assert kw.states.overflowedResources == 2


@pytest.mark.parametrize("step", [-1, 1 << 32])
def test_step_outside_a_32_bit_soffset_is_rejected(step):
    with pytest.raises(AssertionError, match="k step does not fit a 32-bit soffset"):
        _dtlKStepOperands(Module("t"), _writer(freeSgprs=1), "A", step, 0)


def test_row_soffset_is_added_to_the_step_sgpr():
    kw = _writer(freeSgprs=2)
    module = Module("t")
    _, soffset, temp = _dtlKStepOperands(module, kw, "A", BIG_STEP, sgpr(7))
    asm = str(module)
    assert f"s_mov_b32 s{temp}, {hex(BIG_STEP)}" in asm
    assert f"s_add_u32 s{temp}, s{temp}, s7" in asm
    assert asm.index("s_mov_b32") < asm.index("s_add_u32")
    assert str(soffset) == f"s{temp}"


def test_check_in_releases_the_step_sgpr():
    kw = _writer(freeSgprs=1)
    _, _, temp = _dtlKStepOperands(Module("t"), kw, "A", BIG_STEP, 0)
    _checkInKStepSoffset(kw, temp)
    # The released register is the next one handed out.
    assert kw.sgprPool.checkOut(1, tag="again", preventOverflow=False) == temp
    _checkInKStepSoffset(kw, None)
