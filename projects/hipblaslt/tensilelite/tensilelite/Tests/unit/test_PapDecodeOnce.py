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


# ---------------------------------------------------------------------------
# The NGLL decode leaf and the issue from the record.

def _ngll(asm):
    return _region(asm, "label_LoopEndL:", "label_toPGR1:")


@pytest.mark.parametrize("kind", sorted(_KINDS))
def test_ngll_leaf_writes_the_record_and_is_pure(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, emitted, kind):
    asm = _emit(emitted, gfx1250_iim, assembler, capsys, kind, PrefetchAcrossPersistent=1, **_KINDS[kind])
    ngll = _lines(_ngll(asm))
    records = _record_regs(asm)
    written = {m.group(1) for l in ngll for m in [re.match(r"\S+ s\[sgpr(PapNext\w+)\]", l)] if m}
    assert written == set(records)
    assert "s_or_b32 s[sgprPersistentPrefetchState], s[sgprPersistentPrefetchState], 4" in ngll
    assert not [l for l in ngll if l.startswith(("s_cbranch", "s_branch")) or " exec" in l.split(",")[0]]
    # It shares the NGLL's basic block with the WMMAs, so the scheduler may move
    # it among them (this tile's NGLL is too short to cover it; the census measures
    # placement on the shipped kernels).
    raw = [l for l in _ngll(asm).splitlines() if l.split("//", 1)[0].strip()]
    wmma = [i for i, l in enumerate(raw) if l.startswith("v_wmma")]
    first = min(i for i, l in enumerate(raw) if "WGM < 0" in l or "1/(nWG0*nWG1)" in l)
    assert wmma and first < wmma[-1]


@pytest.mark.parametrize("kind", sorted(_KINDS))
def test_issue_reads_the_record_not_the_current_tile(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, emitted, kind):
    asm = _emit(emitted, gfx1250_iim, assembler, capsys, kind, PrefetchAcrossPersistent=1, **_KINDS[kind])
    pap = _region(asm, "label_toPGR1:", "label_PersistentSkipPrefetch:")
    lines = _lines(pap)
    assert not [l for l in lines if re.search(r"s\[sgpr(WorkGroup[012]|StreamKLocal\w+)\]", l)]
    assert "checkpoint" not in pap and "restore current" not in pap
    assert not [l for l in lines if re.match(r"\S+ s\[sgpr(LoopCounterL|OrigLoopCounter)\]", l)]
    assert "Next assignment data already issued?" not in pap
    # The NGLL bypass decodes here, into the record, before the ready label.
    ready = pap.index("label_PapRecordReady:")
    assert "s_bitcmp1_b32 s[sgprPersistentPrefetchState], 2" in pap[:ready]
    serial = {m.group(1) for l in _lines(pap[:ready]) for m in [re.match(r"\S+ s\[sgpr(PapNext\w+)\]", l)] if m}
    assert serial == set(_record_regs(asm))
    assert pap.index("tensor_load_to_lds") > ready


class _LeafWriter(PersistentKernelState):
    """Enough writer for papDecodeLeaf: pools, scratch and the StreamK constants in SGPRs."""

    def __init__(self, kernel):
        from contextlib import contextmanager
        from types import SimpleNamespace
        from rocisa.enum import RegisterType
        from rocisa.register import RegisterPool
        self.states = SimpleNamespace(kernel=kernel)
        self.vgprPool = RegisterPool(0, RegisterType.Vgpr, defaultPreventOverflow=False)
        self.sgprPool = RegisterPool(0, RegisterType.Sgpr, defaultPreventOverflow=False)
        self.sgprPool.add(60, 40, "test")

        @contextmanager
        def alloc(size, alignment=1, tag=""):
            idx = self.sgprPool.checkOutAligned(size, alignment or 1, tag)
            try:
                yield SimpleNamespace(idx=idx, size=size)
            finally:
                self.sgprPool.checkIn(idx)
        self.allocTmpSgpr = alloc

    def isPrefetchAcrossPersistentEnabled(self, kernel):
        return True

    def isPersistentConstantsToVgprEnabled(self, kernel, name=None):
        return False

    def acquirePersistentConstSgpr(self, kernel, name):
        return name

    def releasePersistentConstSgpr(self, name):
        pass


@pytest.mark.parametrize("processing,strategy", [(DataParallel(), "DataParallel"), (StreamKTwoTileDPFirst(), "StreamK")])
def test_decode_leaf_is_pure_and_reads_no_scratch_before_writing_it(monkeypatch, processing, strategy):
    kernel = dict(PrefetchAcrossPersistent=1, SpaceFillingAlgo=[], ClusterDim=[1, 1], WorkAssignment="StaticGrid",
                  TileProcessingStrategy=strategy, WorkGroupMappingXCC=-1, WavefrontSize=32)
    monkeypatch.setattr(Component.TileProcessingStrategy, "find", lambda writer: processing)
    lines = _lines(str(_LeafWriter(kernel).papDecodeLeaf(kernel)))
    assert not [l for l in lines if l.startswith(("s_cbranch", "s_branch", "s_wait", "s_load", "buffer_", "tensor_"))
                or " exec" in l.split(",")[0]]
    # Program order is a valid order: no scratch register is read before the leaf
    # writes it (named registers are the leaf's inputs and outputs).
    written = set()
    for line in lines:
        op, _, args = line.partition(" ")
        regs = [re.findall(r"\b[sv]\d+\b", a) for a in args.split(",")]
        no_dst = op.startswith(("s_cmp", "s_bitcmp"))
        for r in (r for a in (regs if no_dst else regs[1:]) for r in a):
            assert r in written, "%s read before written: %s" % (r, line)
        if not no_dst and regs:
            written.update(regs[0])


@pytest.mark.parametrize("change,reason", [
    (dict(PrefetchGlobalRead=1), "no no-global-load loop"),
    (dict(HalfPLR=1, SuppressNoLoadLoop=1, ReuseAcrossPersistent=1), "HalfPLR loop entry"),
    (dict(SpaceFillingAlgo=[1]), "space-filling"),
    (dict(enableTDMA=False, enableTDMB=False), "buffer-load"),
    (dict(WorkAssignment="DynamicWorkQueue"), "no next-tile record"),
])
def test_ngll_decode_reasons(monkeypatch, change, reason):
    processing, strategy = DataParallel(), "DataParallel"
    base = dict(PrefetchAcrossPersistent=1, SpaceFillingAlgo=[], ClusterDim=[1, 1], WorkAssignment="StaticGrid",
                TileProcessingStrategy=strategy, PrefetchGlobalRead=2, SuppressNoLoadLoop=0,
                enableTDMA=True, enableTDMB=True,
                NoTailLoop=0, TDMFuse=1, WorkGroupMapping=0, ClusterBarrier=True, Multicast=0,
                HalfPLR=0, UseCustomMainLoopSchedule=0, ReuseAcrossPersistent=0)
    monkeypatch.setattr(Component.TileProcessingStrategy, "find", lambda writer: processing)
    writer = _RecordWriter(processing)
    assert writer.papNgllDecodeUnsupportedReason(base) is None
    # A DataParallel cluster decodes branch-free; HalfPLR decodes at its loop entry.
    assert writer.papNgllDecodeUnsupportedReason(dict(base, ClusterDim=[2, 1])) is None
    assert writer.papNgllDecodeUnsupportedReason(dict(base, HalfPLR=1, SuppressNoLoadLoop=1)) is None
    got = writer.papNgllDecodeUnsupportedReason(dict(base, **change))
    assert got and reason in got, got


def test_a_leaf_that_does_not_fit_falls_back_to_the_serial_decode(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    """MX f8f4 DataParallel on two waves with TDMFuse 2 has no SGPRs to spare in its NGLL."""
    from test_PrefetchAcrossPersistent import _MI_W2
    sol, asm = _emit_asm(gfx1250_iim, assembler, PrefetchAcrossPersistent=1, TDMFuse=2, mi=_MI_W2)
    out = capsys.readouterr().out
    assert asm, "rejected or not emitted: %r" % out
    assert "overflowed" not in out
    assert "PAP record holds the next tile" not in asm
    pap = _region(asm, "label_toPGR1:", "label_PersistentSkipPrefetch:")
    assert "NGLL decoded the next tile?" not in pap and "label_PapRecordReady" not in pap
    written = {m.group(1) for l in _lines(pap) for m in [re.match(r"\S+ s\[sgpr(PapNext\w+)\]", l)] if m}
    assert written == set(_record_regs(asm)) and written


def test_cluster_halfplr_pap_decodes_the_next_tile_at_the_loop_entry(_gp_gfx1250, gfx1250_iim, assembler, capsys):
    """HalfPLR has no NGLL: the decode leaf heads the unrolled loop's first trip, so the
    PAP block before the last trip programs the next tile from the record, with no
    divide and no borrowed tile identity."""
    _, asm = _emit_asm(gfx1250_iim, assembler, **_NO_MX_EMIT, ClusterDim=[2, 2], PrefetchAcrossPersistent=1,
                       ForceDisableShadowInit=True, ClusterLocalRead=0, HalfPLR=1)
    assert asm, capsys.readouterr().out
    entry = asm[re.search(r"^label_ReturnFromHalfPlrPAP_0:", asm, re.M).end():]
    entry = entry[:re.search(r"^label_LoopBeginL:", entry, re.M).start()]
    assert "PAP record holds the next tile" in entry
    block = asm[re.search(r"^label_HalfPlrPrefetchAcrossPersistent:", asm, re.M).end():]
    ready = block[re.search(r"^label_PapRecordReady\w*:", block, re.M).end():]
    ready = ready[:re.search(r"^label_PersistentSkipPrefetch\w*:", ready, re.M).start()]
    # The loads themselves are the last trip's (test_last_trip_issues_the_pap_group).
    assert "undo the last trip's increment" in ready
    assert not re.search(r"v_rcp_iflag_f32|v_cvt_f32_u32|for PAP restore|swap: next \^ current", ready)
