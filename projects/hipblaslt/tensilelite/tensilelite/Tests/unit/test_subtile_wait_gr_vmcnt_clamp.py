# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A global-read wait that leaves more loads in flight than the vmcnt counter holds is emitted as vmcnt(63).

PrefetchGlobalRead 3 keeps three batches of loads in flight, so on a big tile the count a wait has to leave
outstanding exceeds the 6-bit vmcnt field. rocisa clamps it, which is exact: no more than 63 loads can be
outstanding, so vmcnt(63) is already satisfied by construction.
"""

import re

import pytest

from subtile_mxfp8_odd_test_helpers import emit

pytestmark = pytest.mark.unit

_MAX_VMCNT = 63
_MT112X80 = [16, 16, 128, 1, 1, 7, 5, 1, 1]
_MT128X256 = [16, 16, 128, 1, 1, 4, 8, 1, 1]
_WAIT_GR = re.compile(r"s_waitcnt vmcnt\((\d+)\)\s*// Wait GR \(per-subIterK\): A=(\d+) B=(\d+) SA=(\d+) SB=(\d+)")


def _pgr3(gfx950_iim, assembler, mi):
    return emit(gfx950_iim, assembler, mi, depth_u=256, PrefetchLocalRead=1, PrefetchGlobalRead=3,
                WorkGroup=[16, 4, 1], LocalReadVectorWidth=16)


@pytest.mark.parametrize("mi", [_MT112X80, _MT128X256], ids=["mt112x80", "mt128x256"])
def test_no_emitted_vmcnt_exceeds_the_counter_limit(gp_gfx950, gfx950_iim, assembler, mi):
    counts = [int(n) for n in re.findall(r"vmcnt\((\d+)\)", _pgr3(gfx950_iim, assembler, mi))]
    assert counts
    assert max(counts) <= _MAX_VMCNT


@pytest.mark.parametrize("mi", [_MT112X80, _MT128X256], ids=["mt112x80", "mt128x256"])
def test_a_wait_that_leaves_more_than_the_limit_in_flight_is_emitted_as_the_limit(gp_gfx950, gfx950_iim, assembler, mi):
    # Three batches of loads hold more than the counter can count, so these waits have no exact count.
    assert any(int(w[0]) == _MAX_VMCNT for w in _WAIT_GR.findall(_pgr3(gfx950_iim, assembler, mi)))


def test_the_emitter_wait_renders_an_over_limit_count_as_the_limit(gp_gfx950, gfx950_iim):
    import shutil

    import rocisa
    from rocisa.instruction import SWaitCnt
    from rocisa_test_state import preserve_rocisa_kernel_state
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.Toolchain.Validators import validateToolchain

    isa = gfxToIsa("gfx950")
    with preserve_rocisa_kernel_state():
        # rocisa needs an ISA and a wavefront size before instructions stringify.
        inst = rocisa.rocIsa.getInstance()
        inst.init(tuple(isa), shutil.which(validateToolchain("amdclang++")))
        inst.setKernel(tuple(isa), 64)
        assert "vmcnt(63)" in str(SWaitCnt(vlcnt=70, vscnt=-1))
        assert "vmcnt(62)" in str(SWaitCnt(vlcnt=62, vscnt=-1))
