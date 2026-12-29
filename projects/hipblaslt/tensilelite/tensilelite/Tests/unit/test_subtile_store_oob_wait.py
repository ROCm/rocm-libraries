# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from itertools import count
from types import SimpleNamespace

import pytest

from rocisa.code import Module
from rocisa.container import sgpr
from rocisa.instruction import SAddU32
from tensilelite.Components.GlobalWriteBatch import GlobalWriteBatchWriter

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "interleaved, c_loads, tdm_load, full_tile, advance_d, expect_wait",
    [
        (True, 2, False, False, False, True),
        (True, 2, False, False, True, True),
        (False, 2, False, False, False, False),
        (True, 0, False, False, False, False),
        (True, 2, True, False, False, False),
        (True, 2, False, True, False, False),
    ],
    ids=["beta", "beta-srd-advance", "pre-waited", "no-c-load", "lds-c-load", "full-tile"],
)
def test_subtile_store_guard_wait(
    gfx950_rocisa, interleaved, c_loads, tdm_load, full_tile, advance_d, expect_wait
):
    writer = object.__new__(GlobalWriteBatchWriter)
    names = count()
    writer.parentWriter = SimpleNamespace(
        labels=SimpleNamespace(getNameInc=lambda name: f"{name}_{next(names)}"),
        states=SimpleNamespace(
            asmCaps={"HasSCMPK": True},
            storeAlign8=False,
            subtileM32ValidBlocksSgpr=None if full_tile else 5,
            subtileN16ValidBlocksSgpr=None if full_tile else 4,
        ),
        _plsinFusedNoGuards=lambda: full_tile,
    )
    writer._subtilePrevBlockIdxN = -1
    writer._subtileNGroupSkipLabel = None
    writer._subtileAllStoresEndLabel = None
    writer._subtilePendingSrdDInc = None
    writer.batchIdx = 0
    writer.numBatches = 2
    writer.loadsBetaIssued = c_loads
    writer.tdmStoreLoadC = tdm_load

    stores = Module("stores")
    writer._emitSubtileOobGuard(stores, blockIdxM=0, blockIdxN=0)
    n_exit = writer._subtileAllStoresEndLabel.getLabelName()
    m_exit = writer._subtileNGroupSkipLabel.getLabelName()
    if advance_d:
        advance = Module("advance D")
        advance.add(SAddU32(dst=sgpr("SrdD"), src0=sgpr("SrdD"), src1=64))
        writer._subtilePendingSrdDInc = advance
    epilogue = Module("batch end")
    writer._finalizeSubtileOobGuards(epilogue, interleaved)

    branches = [
        fields[1]
        for line in str(stores).splitlines()
        if (fields := line.split()) and fields[0] == "s_cbranch_scc0"
    ]
    if full_tile:
        assert not branches
    else:
        assert branches == [n_exit, m_exit]

    insns = [line.split("//")[0].strip() for line in str(epilogue).splitlines()]
    if expect_wait:
        branch = next(i for i in insns if i.startswith("s_branch "))
        join_label = branch.split()[1]
        branch_index = insns.index(branch)
        m_exit_index = insns.index(f"{m_exit}:")
        n_exit_index = insns.index(f"{n_exit}:")
        wait_index = insns.index("s_waitcnt vmcnt(0)")
        join_index = insns.index(f"{join_label}:")
        assert branch_index < m_exit_index < n_exit_index < wait_index < join_index
        advances = [i for i, insn in enumerate(insns) if insn.startswith("s_add_u32")]
        if advance_d:
            normal_advance, m_advance = advances
            assert normal_advance < branch_index
            assert m_exit_index < m_advance < n_exit_index
        else:
            assert not advances
    else:
        assert not any(i.startswith(("s_waitcnt", "s_branch ")) for i in insns)
