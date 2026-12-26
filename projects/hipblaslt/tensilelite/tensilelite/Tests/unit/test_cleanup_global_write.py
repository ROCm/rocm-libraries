# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from types import SimpleNamespace

from tensilelite.Common import DataDirection
from tensilelite.KernelWriter import StateVgprs
from tensilelite.KernelWriterAssembly import KernelWriterAssembly


class _StrictUnsignedRegisterPool:
    """Mimics rocisa.RegisterPool.checkIn(size_t) by rejecting negative/None indices."""

    def __init__(self):
        self.checked_in = []

    def checkIn(self, start):
        if not isinstance(start, int) or isinstance(start, bool) or start < 0:
            raise TypeError(f"checkIn(): incompatible unsigned register index {start!r}")
        self.checked_in.append(start)


def _make_writer(vgprs=None, use_bias=DataDirection.NONE):
    writer = KernelWriterAssembly.__new__(KernelWriterAssembly)
    writer.vgprPool = _StrictUnsignedRegisterPool()
    writer.vgprs = vgprs if vgprs is not None else StateVgprs()
    writer.states = SimpleNamespace(useBias=use_bias)
    return writer


def test_cleanup_global_write_skips_unallocated_sentinels_buffer_store():
    writer = _make_writer()
    kernel = {"StoreRemapVectorWidth": 0, "BufferStore": True}

    writer.cleanupGlobalWrite(kernel)

    assert writer.vgprPool.checked_in == []


def test_cleanup_global_write_skips_sentinels_flat_store_and_store_remap():
    vgprs = StateVgprs()
    vgprs.storeRemapAS = [-1, None, 24]
    vgprs.addrScaleAVec = -1
    vgprs.addrScaleBVec = None
    vgprs.addrScaleAlphaVec = -1
    writer = _make_writer(vgprs=vgprs, use_bias=DataDirection.READ)
    kernel = {"StoreRemapVectorWidth": 4, "BufferStore": False}

    writer.cleanupGlobalWrite(kernel)

    assert writer.vgprPool.checked_in == [24]


def test_cleanup_global_write_checks_in_allocated_vgprs_and_resets_optionals():
    vgprs = StateVgprs(
        coord0=0,
        coord1=1,
        storeRemapLW=2,
        storeRemapLR=3,
        storeRemapCoord0=4,
        storeRemapCoord1=5,
        storeRemapOffsetCoord1=6,
        cinRowPtr=7,
        coutRowPtrD=8,
        coutRowPtrE=9,
        coutRowPtrBias=10,
        coutRowPtrGate=11,
    )
    vgprs.storeRemapAS = [12, -1, 13]
    writer = _make_writer(vgprs=vgprs)
    kernel = {"StoreRemapVectorWidth": 4, "BufferStore": True}

    writer.cleanupGlobalWrite(kernel)

    assert writer.vgprPool.checked_in == [0, 1, 2, 3, 4, 5, 6, 12, 13, 7, 8, 9, 10, 11]
    assert vgprs.coutRowPtrE == -1
    assert vgprs.coutRowPtrBias == -1
    assert vgprs.coutRowPtrGate == -1


def test_cleanup_global_write_flat_store_checks_in_allocated_and_resets():
    vgprs = StateVgprs(
        coord0=0,
        coord1=1,
        addrD=2,
        addrC=4,
        addrE=6,
        addrBias=8,
    )
    vgprs.addrScaleAVec = 10
    vgprs.addrScaleBVec = 12
    vgprs.addrScaleAlphaVec = 14
    writer = _make_writer(vgprs=vgprs, use_bias=DataDirection.READ)
    kernel = {"StoreRemapVectorWidth": 0, "BufferStore": False}

    writer.cleanupGlobalWrite(kernel)

    assert writer.vgprPool.checked_in == [0, 1, 2, 4, 6, 8, 10, 12, 14]
    assert vgprs.addrE == -1
    assert vgprs.addrBias == -1
    assert vgprs.addrScaleAVec == -1
    assert vgprs.addrScaleBVec == -1
    assert vgprs.addrScaleAlphaVec == -1
