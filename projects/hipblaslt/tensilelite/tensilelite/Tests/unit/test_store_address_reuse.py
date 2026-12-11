# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from types import SimpleNamespace

import pytest

from rocisa.code import Module
from rocisa.container import sgpr
from tensilelite.AsmAddressCalculation import AddrCalculation
from tensilelite.AsmStoreState import VectorDataTypes
from tensilelite.KernelWriterAssembly import KernelWriterAssembly
from toolchain_test_helpers import use_isa

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("single_column", [True, False], ids=["single-column", "shared-column"])
@pytest.mark.parametrize(
    "dirty, unit_stride, first_update",
    [(False, True, False), (True, True, False), (False, False, False), (False, True, True)],
)
def test_reused_column_address_preserves_required_updates(
    monkeypatch, single_column, dirty, unit_stride, first_update
):
    use_isa((12, 5, 0), 32)
    stride = "constStrideDI" if unit_stride else sgpr("StrideDI")
    writer = SimpleNamespace(
        states=SimpleNamespace(bpeCexternal=4, bpeCinternal=4, bpeE=4, bpeGate=4, laneSGPRCount=1),
        vgprs=SimpleNamespace(coord0=4, coutRowPtrD=8),
        strideRef=lambda tc, dim: stride,
        isConstUnitStride=lambda stride: KernelWriterAssembly.isConstUnitStride(None, stride),
    )
    store = SimpleNamespace(
        optSingleColVgpr=single_column, optSharedColVgpr=not single_column,
        singleColDAddrUpdated=False,
    )
    address = AddrCalculation(
        writer, store, addrCVgpr=9, addrDVgpr=10, addrGSUSyncVgprs=None, addrEVgpr=None,
        addrBiasVgpr=None, addrScaleAVecVgpr=None, addrScaleBVecVgpr=None, addrScaleAlphaVecVgpr=None,
        element=(int(not first_update), 0, 0, 0), coordOffset0=0, coord1Vgpr=5, coordOffset1=1,
        rowInc=0, newCoord1=False, vectorDataTypes=VectorDataTypes(),
    )
    address.coord0Vgpr = writer.vgprs.coord0
    address.rowIncDirtyRowPtr = dirty
    if not first_update and not dirty and unit_stride:
        def unexpected_row_ptr(*args):
            pytest.fail("A reused clean address should not look up its row pointer")
        monkeypatch.setattr(address, "getRowPtr", unexpected_row_ptr)

    kernel = {
        "GlobalSplitU": 1,
        "BufferStore": True,
        "StoreRemapVectorWidth": 0,
        "NumWaveSplitK": 1,
        "PackedC0IndicesX": [0],
    }
    module = address.emitLdChange(
        kernel, store, "D", edge=True, beta=False, mask=2, bufferOOB=11, singleUpdate=first_update,
        tmpVgpr=12, tmpSgpr=4, addrVgpr=10, BufAddr=None, dim=0,
    )
    asm = str(module)

    assert "LDD clip if OOB" in asm
    assert ("scale element by non-unit stride" in asm) == (not unit_stride)
    assert ("Update address with new rowPtr" in asm) == dirty
    assert ("scaleToBpe:" in asm or "scaleToBpe for first row:" in asm) == (first_update or dirty)
    assert store.singleColDAddrUpdated == (first_update and single_column)
    assert all(item.name != "emitScaleToBpe" for item in module.items() if isinstance(item, Module))
