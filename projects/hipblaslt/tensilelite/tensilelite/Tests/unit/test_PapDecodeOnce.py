# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""PAP decodes the next tile once: its record feeds the next tile's head.

Checks are order and pattern assertions on emitted kernels (CPU only): every PAP
path writes the PapNext* record, it survives to the next head, and a primed head
copies it instead of decoding (no divide, no WGM remap on that path).
"""

import re

import pytest

from tensilelite.Component import Component
from tensilelite.Components.PersistentLoop import PersistentKernelState
from tensilelite.Components.TileProcessingStrategy import DataParallel, TileWork
from tensilelite.Components.StreamK import StreamKTwoTileDPFirst

from test_PrefetchAcrossPersistent import _NO_MX_EMIT, _emit_asm, _gp_gfx1250  # noqa: F401  (fixture)

pytestmark = pytest.mark.unit

_DP = dict(StreamKForceDPOnly=1)
_SK = dict(StreamKForceDPOnly=0)
_RUNTIME_WGM = dict(WorkGroupMapping=0)


class _RecordWriter(PersistentKernelState):
    def __init__(self, processing):
        self._processing = processing

    def isPrefetchAcrossPersistentEnabled(self, kernel):
        return bool(kernel["PrefetchAcrossPersistent"])


@pytest.mark.parametrize("processing,kernel,expected", [
    (StreamKTwoTileDPFirst(), dict(WorkAssignment="StaticGrid", TileProcessingStrategy="StreamK"),
     ["WorkGroup0", "WorkGroup1", "WorkGroup2", "StreamKLocalStart", "StreamKLocalEnd"]),
    (DataParallel(), dict(WorkAssignment="StaticGrid", TileProcessingStrategy="DataParallel"),
     ["WorkGroup0", "WorkGroup1", "WorkGroup2"]),
    (StreamKTwoTileDPFirst(), dict(WorkAssignment="DynamicWorkQueue", TileProcessingStrategy="StreamK"), []),
])
def test_record_holds_the_borrowed_identity(monkeypatch, processing, kernel, expected):
    kernel = dict(dict(PrefetchAcrossPersistent=1, SpaceFillingAlgo=[], ClusterDim=[1, 1]), **kernel)
    monkeypatch.setattr(Component.TileProcessingStrategy, "find", lambda writer: processing)
    monkeypatch.setattr(TileWork, "borrowedIdentity", TileWork.borrowedIdentity)
    writer = _RecordWriter(processing)
    names = writer.papRecordNames(kernel)
    assert [n for _, n in names] == expected
    assert all(r == "PapNext" + n for r, n in names)
    assert writer.papRecordNames(dict(kernel, PrefetchAcrossPersistent=0)) == []


def _region(asm, start, end):
    a = asm.index(start)
    return asm[a:asm.index(end, a)]


def _lines(text):
    return [l.split("//", 1)[0].strip() for l in text.splitlines() if l.split("//", 1)[0].strip()]


def _record_regs(asm):
    return sorted(set(re.findall(r"\.set sgpr(PapNext\w+),", asm)))


@pytest.fixture(scope="module")
def emitted(request):
    return {}


def _emit(cache, gfx1250_iim, assembler, capsys, key, **overrides):
    if key not in cache:
        sol, asm = _emit_asm(gfx1250_iim, assembler, **dict(_NO_MX_EMIT, **overrides))
        capsys.readouterr()
        assert asm, "shape rejected: %s" % key
        cache[key] = asm
    return cache[key]


_KINDS = {"dp": dict(_DP, **_RUNTIME_WGM), "sk": dict(_SK, **_RUNTIME_WGM)}


@pytest.mark.parametrize("kind", sorted(_KINDS))
def test_primed_head_copies_the_record_and_skips_the_decode(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, emitted, kind):
    asm = _emit(emitted, gfx1250_iim, assembler, capsys, kind, PrefetchAcrossPersistent=1, **_KINDS[kind])
    records = _record_regs(asm)
    expected = 5 if kind.startswith("sk") else 3
    assert len(records) == expected, records
    head = _region(asm, "label_PersistentLoopStart:", "label_TDMInitA:")
    # The primed branch: from the bit-0 test to the cold label.
    m = re.search(r"s_cbranch_scc0 (label_PapCold\w+)", head)
    assert m, "head has no primed/cold split"
    cold = head.index(m.group(1) + ":")
    primed = head[m.end():cold]
    for reg in records:
        name = reg[len("PapNext"):]
        assert "s_mov_b32 s[sgpr%s], s[sgpr%s]" % (name, reg) in primed
    assert "v_rcp" not in primed and "WGM" not in primed
    # The cold path decodes, and the WGM remap is part of it: every remap is
    # reached only through a cold label, and the primed tile skips all of it.
    assert head.count("WGM > 1 ?") == 1
    wgm = head.index("WGM > 1 ?")
    assert wgm > cold
    if kind.startswith("sk"):
        skip = re.search(r"s_cbranch_scc1 (label_PapPrimedCoordinates\w*)", head)
        assert skip and skip.start() < wgm < head.index(skip.group(1) + ":")
    else:
        decoded = re.search(r"s_branch (label_PapDecoded\w+)", primed).group(1)
        assert cold < wgm < head.index(decoded + ":")


@pytest.mark.parametrize("kind", sorted(_KINDS))
def test_pap_writes_every_record_field_and_the_store_path_keeps_it(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, emitted, kind):
    asm = _emit(emitted, gfx1250_iim, assembler, capsys, kind, PrefetchAcrossPersistent=1, **_KINDS[kind])
    records = _record_regs(asm)
    pap = _region(asm, "label_toPGR1:", "label_PersistentSkipPrefetch:")
    written = {re.match(r"\S+ s\[sgpr(PapNext\w+)\]", l).group(1)
               for l in _lines(pap) if re.match(r"\S+ s\[sgpr(PapNext\w+)\]", l)}
    assert records and written == set(records)
    # Released nowhere: the record crosses the store path to the next head.
    for reg in records:
        assert not re.search(r"\.set sgpr%s, UNDEF" % reg, asm)
