# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Codegen tests for the contiguous per-XCD work-item order of dynamic StreamK
(see StreamK._contiguousQueueItem), for DynamicWorkQueue and the dynamic
sub-mode of Hybrid: emitted instructions, runtime gate and registers, call
sites, plus the formula on a reference.
"""

import itertools
from types import SimpleNamespace

import pytest

# Prime the component registry before StreamK imports (avoids circular import).
from tensilelite.KernelWriterAssembly import KernelWriterAssembly  # noqa: F401

from rocisa.code import Label, Module, TextBlock
from rocisa.instruction import (
    SAddU32,
    SAndB32,
    SCBranchSCC0,
    SCmpEQU32,
    SLShiftRightB32,
    SMinU32,
    SMulI32,
)

from tensilelite.Component import Component
from tensilelite.Components.StreamK import StreamKDynamic, StreamKHybrid

pytestmark = pytest.mark.unit

_NUM_QUEUES = 8
_ITEM = 40  # SGPR holding the popped work item
_KERNEL = {"WorkGroupMappingXCC": -1, "WavefrontSize": 64}

_STRATEGIES = (StreamKDynamic, StreamKHybrid)


class _Pool:
    def __init__(self):
        self._next = 60
        self.out = set()

    def checkOut(self, size, tag="", preventOverflow=True):
        idx = self._next
        self._next += size
        self.out.add(idx)
        return idx

    def checkIn(self, idx):
        self.out.remove(idx)


def _writer():
    counter = itertools.count()
    return SimpleNamespace(
        labels=SimpleNamespace(getNameInc=lambda n: "%s_%d" % (n, next(counter))),
        sgprPool=_Pool(),
    )


def _queues(monkeypatch, numQueues):
    wa = SimpleNamespace(queueConstants=lambda w, k: (numQueues, numQueues - 1, numQueues.bit_length() - 1, 7))
    monkeypatch.setattr(Component.WorkAssignment, "find", classmethod(lambda cls, w, *a, **k: wa))


@pytest.fixture(autouse=True)
def _eight_queues(monkeypatch):
    _queues(monkeypatch, _NUM_QUEUES)


@pytest.fixture(params=list(_STRATEGIES), ids=lambda c: c.__name__)
def strategy(request):
    return request.param


def _emit(strategy, kernel=_KERNEL):
    w = _writer()
    items = list(strategy()._contiguousQueueItem(w, kernel, _ITEM).flatitems())
    return w, items


def _params(inst):
    return [str(p) for p in inst.getParams()]


def _imm_in(inst, value):
    for p in inst.getParams():
        try:
            if int(str(p), 0) == value:
                return True
        except (TypeError, ValueError):
            continue
    return False


def test_emitted_sequence(strategy):
    _, items = _emit(strategy)
    assert [type(i) for i in items] == [
        SAndB32, SCmpEQU32, SCBranchSCC0,    # static uses a block order
        SAndB32, SLShiftRightB32,            # q, cnt
        SLShiftRightB32, SMulI32, SAddU32,   # + q * floor(T / numQueues)
        SAndB32, SMinU32, SAddU32,           # + min(q, T % numQueues)
        Label,
    ]


def test_gate_branches_to_the_end(strategy):
    _, items = _emit(strategy)
    done = items[-1].getLabelName()
    branches = [i for i in items if isinstance(i, SCBranchSCC0)]
    assert len(branches) == 1 and _params(branches[0])[0] == done


def test_gate_operands(strategy):
    _, items = _emit(strategy)
    wgm, mode, branch = items[:3]
    # WGM bits: WGMXCC [13:10], chunk [21:14] (any), K [31:22] with bit 22 masked out.
    assert "s[sgprWGM]" in _params(wgm) and _imm_in(wgm, 0xFF803C00)
    assert _params(mode)[0] == _params(wgm)[0] and _imm_in(mode, _NUM_QUEUES << 10)
    assert isinstance(branch, SCBranchSCC0), "other WGMXCC or K-coherent: skip"


@pytest.mark.parametrize("wgmxcc,chunk,k,taken", [
    (_NUM_QUEUES, 0, 0, True),
    (_NUM_QUEUES, 1, 0, True),
    (_NUM_QUEUES, 30, 0, True),
    (_NUM_QUEUES, 255, 1, True),
    (_NUM_QUEUES, 30, 2, False),
    (_NUM_QUEUES, 0, 1023, False),
    (4, 0, 0, False),
    (1, 30, 0, False),
])
def test_gate_mask_on_wgm_values(strategy, wgmxcc, chunk, k, taken):
    _, items = _emit(strategy)
    mask = next(int(str(p), 0) for p in items[0].getParams() if str(p).startswith("0x"))
    wgm = 1 | wgmxcc << 10 | chunk << 14 | k << 22
    assert ((wgm & mask) == _NUM_QUEUES << 10) == taken


@pytest.mark.parametrize("low", [0, 1, 4, 0x3FF])
def test_gate_ignores_the_wgm_low_field(strategy, low):
    # A negative WGM reaches the kernel as wgm & 0x3FF in bits 9:0.
    _, items = _emit(strategy)
    mask = next(int(str(p), 0) for p in items[0].getParams() if str(p).startswith("0x"))
    assert ((low | _NUM_QUEUES << 10) & mask) == _NUM_QUEUES << 10


def test_queue_and_count_immediates(strategy):
    _, items = _emit(strategy)
    _wgm, _mode, _branch, q, cnt, floorT, mul, add1, modT, minQ, add2, _done = items
    assert _params(q)[1] == "s%d" % _ITEM and _imm_in(q, _NUM_QUEUES - 1)
    assert _params(cnt)[:2] == ["s%d" % _ITEM, "s%d" % _ITEM] and _imm_in(cnt, 3)
    assert "s[sgprTotalItems]" in _params(floorT) and _imm_in(floorT, 3)
    assert "s[sgprTotalItems]" in _params(modT) and _imm_in(modT, _NUM_QUEUES - 1)
    item, sQ, sTmp = "s%d" % _ITEM, _params(q)[0], _params(floorT)[0]
    assert sQ not in (item, sTmp) and sTmp != item
    assert _params(mul) == [sTmp, sQ, sTmp], "q * floor(T / numQueues)"
    assert _params(add1) == [item, item, sTmp]
    assert _params(minQ) == [sTmp, sTmp, sQ], "min(q, T % numQueues)"
    assert _params(add2) == [item, item, sTmp], "the renumbered item replaces the popped one"


def test_temporaries_checked_back_in(strategy):
    w, _ = _emit(strategy)
    assert not w.sgprPool.out


def test_one_queue_emits_nothing(monkeypatch, strategy):
    _queues(monkeypatch, 1)
    w, items = _emit(strategy)
    assert not items and not w.sgprPool.out


@pytest.mark.parametrize("wgmxcc", [1, 8])
def test_fixed_wgmxcc_emits_nothing(strategy, wgmxcc):
    # Only auto-WGMXCC kernels use the runtime contiguous remap.
    w, items = _emit(strategy, {"WorkGroupMappingXCC": wgmxcc, "WavefrontSize": 64})
    assert not items and not w.sgprPool.out


def _reference(i, total, numQueues=_NUM_QUEUES):
    q, cnt = i % numQueues, i // numQueues
    return q * (total // numQueues) + min(q, total % numQueues) + cnt


@pytest.mark.parametrize("total", [1, 7, 8, 9, 63, 256, 300, 8197])
def test_reference_gives_each_queue_a_contiguous_range(total):
    start, seen = 0, []
    for q in range(_NUM_QUEUES):
        mapped = [_reference(i, total) for i in range(q, total, _NUM_QUEUES)]
        assert mapped == list(range(start, start + len(mapped)))
        start += len(mapped)
        seen += mapped
    assert sorted(seen) == list(range(total))


def _marker(text):
    m = Module(text)
    m.add(TextBlock("// %s\n" % text))
    return m


def test_tile_identity_reads_the_renumbered_item(monkeypatch):
    # The renumbering runs first, on the popped item's SGPR, before the tile decode.
    monkeypatch.setattr(StreamKHybrid, "_contiguousQueueItem",
                        lambda self, w, k, sidx: _marker("renumber s%d" % sidx))
    monkeypatch.setattr(StreamKHybrid, "computeTotalTiles", lambda self, w, k, dst: _marker("total tiles"))
    w = _writer()
    w.vgprPool = _Pool()
    w.sgprPool.out.add(_ITEM)  # the caller's popped item, checked in by the helper
    text = str(StreamKHybrid()._computeNextTileIdentity(w, _KERNEL, _ITEM))
    assert text.index("renumber s%d" % _ITEM) < text.index("total tiles")


@pytest.mark.parametrize("site", ["activateWorkItem", "_computeNextTileIdentity"])
def test_dynamic_decode_sites_read_the_renumbered_item(monkeypatch, site):
    # DynamicWorkQueue: main path and PAP next tile both renumber before the decode.
    monkeypatch.setattr(StreamKDynamic, "_contiguousQueueItem",
                        lambda self, w, k, sidx: _marker("renumber s%d" % sidx))
    monkeypatch.setattr(StreamKDynamic, "computeTotalTiles", lambda self, w, k, dst: _marker("total tiles"))
    monkeypatch.setattr("tensilelite.Components.StreamK.BranchIfNotZero", lambda *a, **k: _marker("alpha"))
    w = _writer()
    w.vgprPool = _Pool()
    w.longBranchScc0 = lambda label, posNeg=0: _marker("branch")
    w.sgprPool.out.add(_ITEM)  # the caller's popped item
    kernel = dict(_KERNEL, ProblemType={"ComputeDataType": SimpleNamespace(toEnum=lambda: 0)})
    sk = StreamKDynamic()
    if site == "activateWorkItem":
        module = sk.activateWorkItem(w, kernel, None, None, _ITEM)
    else:
        module = sk._computeNextTileIdentity(w, kernel, _ITEM, None, None)
    text = str(module)
    assert text.count("renumber s%d" % _ITEM) == 1
    assert text.index("renumber s%d" % _ITEM) < text.index("total tiles")
