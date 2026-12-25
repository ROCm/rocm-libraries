# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""PAP decodes the next tile once: its record feeds the next tile's head.

Checks are order and pattern assertions on emitted kernels (CPU only): every PAP
path writes the PapNext* record, it survives to the next head, and a primed head
copies it instead of decoding (no divide, no WGM remap on that path).
"""

import collections
import re

import pytest

from tensilelite.Component import Component
from tensilelite.Components.PersistentLoop import PersistentKernelState
from tensilelite.Components.TileProcessingStrategy import DataParallel
from tensilelite.Components.StreamK import StreamKKernelState, StreamKTwoTileDPFirst

from test_PrefetchAcrossPersistent import _NO_MX_EMIT, _emit_asm, _gp_gfx1250  # noqa: F401  (fixture)

pytestmark = pytest.mark.unit

_DP = dict(StreamKForceDPOnly=1)
_SK = dict(StreamKForceDPOnly=0)
_RUNTIME_WGM = dict(WorkGroupMapping=0)


class _RecordWriter(PersistentKernelState):
    def __init__(self, processing):
        self._processing = processing
        self.papRecordDisabled = False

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
    kernel = dict(dict(PrefetchAcrossPersistent=1, SpaceFillingAlgo=[], ClusterDim=[1, 1],
                       enableTDMA=True, enableTDMB=True), **kernel)
    monkeypatch.setattr(Component.TileProcessingStrategy, "find", lambda writer: processing)
    writer = _RecordWriter(processing)
    names = writer.papRecordNames(kernel)
    assert [n for _, n in names] == expected
    assert all(r == "PapNext" + n for r, n in names)
    assert writer.papRecordNames(dict(kernel, PrefetchAcrossPersistent=0)) == []
    # Buffer-load PAP (any target but gfx1250 TDM) and the SGPR fallback have no record.
    assert writer.papRecordNames(dict(kernel, enableTDMA=False)) == []
    assert writer.papRecordNames(dict(kernel, enableTDMB=False)) == []
    writer.papRecordDisabled = True
    assert writer.papRecordNames(kernel) == []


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
    if kind.startswith("sk"):
        # StreamK takes the primed tile's bounds back from the record, not from a decode.
        assert "primed: tile start iteration" in primed
        assert "primed: tile end iteration" in primed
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
    records = _record_regs(asm)
    serial = {m.group(1) for l in _lines(pap[:ready]) for m in [re.match(r"\S+ s\[sgpr(PapNext\w+)\]", l)] if m}
    assert records and serial == set(records)
    # Released nowhere: the record crosses the store path to the next head.
    assert not [reg for reg in records if re.search(r"\.set sgpr%s, UNDEF" % reg, asm)]
    assert pap.index("tensor_load_to_lds") > ready


def test_record_that_overflows_the_sgprs_falls_back_to_no_record(monkeypatch, tmp_path):
    """A kernel the record pushes past MaxSgpr is generated again without the record,
    as if it never had one, instead of being rejected. MaxSgpr is capped at what
    paired_lds_pap.yaml's StreamK MX kernel uses without the record, so only the
    record can overflow it. The tail loop is kept: its stagger removal is where the
    record leaves no SGPR to spare."""
    import importlib
    from pathlib import Path
    from config_harness import emit_kernels_from_config
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly

    monkeypatch.setattr(importlib.import_module("tensilelite.SolutionStructs.Solution"), "tailFoldable",
                        lambda state: False)
    monkeypatch.setattr(importlib.import_module("tensilelite.Common.Parallel"), "CPUThreadCount", lambda enable=True: 1)
    source = Path(__file__).resolve().parents[1].joinpath("common", "streamk", "gfx1250", "core",
                                                          "paired_lds_pap.yaml").read_text()
    fork = "    - TileProcessingStrategy: [StreamK, DataParallel]\n"
    assert fork in source
    config = tmp_path / "paired_lds_pap_streamk.yaml"
    config.write_text(source.replace(fork, "    - TileProcessingStrategy: [StreamK]\n"))

    cap, used = [None], []
    initKernel, checkResources = KernelWriterAssembly._initKernel, KernelWriterAssembly.checkResources

    def capped(self, *args, **kwargs):
        out = initKernel(self, *args, **kwargs)
        if cap[0] is not None:
            self.states.regCaps = dict(self.states.regCaps, MaxSgpr=cap[0])
        return out

    def measured(self, *args, **kwargs):
        used.append(self.sgprPool.size())
        return checkResources(self, *args, **kwargs)
    monkeypatch.setattr(KernelWriterAssembly, "_initKernel", capped)
    monkeypatch.setattr(KernelWriterAssembly, "checkResources", measured)

    def emit():
        used.clear()
        (name, asm, error), = emit_kernels_from_config(config, arch="gfx1250", limit=1, canonical=False,
                                                       problem_index=2)
        assert error == 0, name
        return asm, used[-1]

    withRecord, recordSgprs = emit()
    assert "PapNext" in withRecord
    possible = PersistentKernelState.papRecordPossible
    monkeypatch.setattr(PersistentKernelState, "papRecordPossible", lambda self, kernel: False)
    _, plainSgprs = emit()
    assert plainSgprs < recordSgprs
    cap[0] = plainSgprs
    noRecord, _ = emit()
    monkeypatch.setattr(PersistentKernelState, "papRecordPossible", possible)
    fallback, _ = emit()
    assert "PapNext" not in fallback
    assert fallback == noRecord, "the fallback differs from the kernel generated without a record"


def test_a_record_sgpr_the_setup_still_holds_falls_back_to_no_record(
        _gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch):
    """The head lends the record's SGPRs to the tile setup (papLendRecord). If the setup
    still holds one when setupNewTile takes them back, the kernel is generated again
    without the record, as on an SGPR overflow, instead of failing."""
    lend = PersistentKernelState.papLendRecord

    def lendAndKeepOne(self, kernel):
        lend(self, kernel)
        record = self.papRecordNames(kernel)[0][0]
        self.sgprPool.remove(self.sgprs[record], 1, "tile setup")

    overrides = dict(_NO_MX_EMIT, PrefetchAcrossPersistent=1, **_DP)
    monkeypatch.setattr(PersistentKernelState, "papLendRecord", lendAndKeepOne)
    _, fallback = _emit_asm(gfx1250_iim, assembler, **overrides)
    assert fallback, capsys.readouterr().out
    assert "PapNext" not in fallback
    monkeypatch.setattr(PersistentKernelState, "papRecordPossible", lambda self, kernel: False)
    _, without = _emit_asm(gfx1250_iim, assembler, **overrides)
    assert fallback == without, "the fallback differs from the kernel generated without a record"


@pytest.mark.parametrize("kind", sorted(_KINDS))
def test_borrowing_issue_writes_every_record_field(_gp_gfx1250, gfx1250_iim, assembler, capsys, emitted, kind):
    """PGR1 has no NGLL to decode in: the issue borrows the tile identity and swaps the
    next tile into the record as it restores the current one."""
    asm = _emit(emitted, gfx1250_iim, assembler, capsys, "pgr1-" + kind, PrefetchAcrossPersistent=1,
                PrefetchGlobalRead=1, **_KINDS[kind])
    pap = asm[:asm.index("label_PersistentSkipPrefetch:")]
    written = re.findall(r"^\S+ s\[sgpr(PapNext\w+)\],[^\n]*// PAP record: next ", pap, re.M)
    assert written and sorted(written) == _record_regs(asm)


class _LeafWriter(PersistentKernelState):
    """Enough writer for papDecodeLeaf: pools, scratch and the StreamK constants in SGPRs."""

    def __init__(self, kernel):
        from contextlib import contextmanager
        from types import SimpleNamespace
        from rocisa.enum import RegisterType
        from rocisa.register import RegisterPool
        self.states = SimpleNamespace(kernel=kernel)
        self.db = {"AssertOnSgprOverflow": False}
        self.papRecordDisabled = False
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


@pytest.mark.parametrize("change", [
    dict(PrefetchGlobalRead=1),
    dict(HalfPLR=1, _HalfPLR=1, SuppressNoLoadLoop=1, ReuseAcrossPersistent=1),
    dict(SpaceFillingAlgo=[1]),
    dict(enableTDMA=False, enableTDMB=False),
    dict(WorkAssignment="DynamicWorkQueue"),
    dict(ClusterDim=[2, 2], ClusterAIDMapping=-2),
], ids=["pgr1", "halfplr-rap", "space-filling", "buffer-load", "work-queue", "cluster-aid-remap"])
def test_ngll_decode_reasons(monkeypatch, change):
    processing, strategy = DataParallel(), "DataParallel"
    base = dict(PrefetchAcrossPersistent=1, SpaceFillingAlgo=[], ClusterDim=[1, 1], WorkAssignment="StaticGrid",
                TileProcessingStrategy=strategy, PrefetchGlobalRead=2, SuppressNoLoadLoop=0,
                enableTDMA=True, enableTDMB=True,
                NoTailLoop=0, TDMFuse=1, WorkGroupMapping=0, ClusterBarrier=True, Multicast=0,
                HalfPLR=0, _HalfPLR=0, UseCustomMainLoopSchedule=0, ReuseAcrossPersistent=0, ClusterAIDMapping=0,
                ProblemType={"FusedA2A": ""})
    monkeypatch.setattr(Component.TileProcessingStrategy, "find", lambda writer: processing)
    writer = _RecordWriter(processing)
    assert writer.papNgllDecodeUnsupportedReason(base) is None
    # A DataParallel cluster decodes branch-free; HalfPLR decodes at its loop entry.
    assert writer.papNgllDecodeUnsupportedReason(dict(base, ClusterDim=[2, 1])) is None
    assert writer.papNgllDecodeUnsupportedReason(dict(base, HalfPLR=1, _HalfPLR=1, SuppressNoLoadLoop=1)) is None
    assert writer.papNgllDecodeUnsupportedReason(dict(base, **change)) is not None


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


class _ParkedLeafWriter(StreamKKernelState, _LeafWriter):
    """The leaf writer with StreamK's constants parked in VGPRs, as on gfx1250: each one
    is read back into a fresh SGPR (StreamKKernelState.acquirePersistentConstSgpr)."""

    def __init__(self, kernel, maxSgpr):
        super().__init__(kernel)
        self.states.regCaps = {"MaxSgpr": maxSgpr, "MaxVgpr": 256}
        self.states.persistentConstVgprs = collections.defaultdict(
            int, MagicNumberItersPerTile=10, MagicShiftItersPerTile=11)

    def isPersistentConstantsToVgprEnabled(self, kernel, name=None):
        return True

    def setOverflowedResources(self, kernel, code):
        self.states.overflowedResources = code
        raise RuntimeError("kernel rejected: overflowedResources %d" % code)


_SK_LEAF_KERNEL = dict(PrefetchAcrossPersistent=1, SpaceFillingAlgo=[], ClusterDim=[1, 1],
                       enableTDMA=True, enableTDMB=True, ISA=(12, 5, 0),
                       WorkAssignment="StaticGrid", TileProcessingStrategy="StreamK",
                       WorkGroupMappingXCC=-1, WavefrontSize=32)


def test_a_leaf_whose_constant_readback_passes_max_sgpr_falls_back(monkeypatch):
    """The StreamK decode reads its parked constants back into fresh SGPRs. One past MaxSgpr
    drops the leaf (the issue decodes serially), not the kernel."""
    kernel = _SK_LEAF_KERNEL
    monkeypatch.setattr(Component.TileProcessingStrategy, "find", lambda writer: StreamKTwoTileDPFirst())
    assert _ParkedLeafWriter(kernel, maxSgpr=256).papDecodeLeafIfItFits(kernel) is not None
    # Every SGPR the pool hands out is past MaxSgpr: the first readback overflows.
    tight = _ParkedLeafWriter(kernel, maxSgpr=60)
    size = tight.sgprPool.size()
    assert tight.papDecodeLeafIfItFits(kernel) is None
    assert tight.sgprPool.size() == size and not hasattr(tight.states, "overflowedResources")


def test_a_leaf_that_grows_the_vgprs_past_max_vgpr_falls_back(monkeypatch):
    """The leaf's reciprocals take VGPRs. Growing the pool past MaxVgpr drops the leaf, not
    the kernel; a pool already past it (a proposal allocation settles) fails only by growing."""
    kernel = _SK_LEAF_KERNEL
    monkeypatch.setattr(Component.TileProcessingStrategy, "find", lambda writer: StreamKTwoTileDPFirst())
    tight = _ParkedLeafWriter(kernel, maxSgpr=256)
    tight.states.regCaps["MaxVgpr"] = 0
    assert tight.papDecodeLeafIfItFits(kernel) is None
    assert tight.vgprPool.size() == 0 and not hasattr(tight.states, "overflowedResources")
    over = _ParkedLeafWriter(kernel, maxSgpr=256)
    over.states.regCaps["MaxVgpr"] = 0
    over.vgprPool.add(0, 8, "already past MaxVgpr")
    assert over.papDecodeLeafIfItFits(kernel) is not None and over.vgprPool.size() == 8


class _TmpOverflowLeafWriter(_ParkedLeafWriter):
    """The leaf writer with the kernel writer's own scratch allocator and its overflow report."""

    from tensilelite.KernelWriterAssembly import KernelWriterAssembly as _KWA
    allocTmpSgpr = _KWA.allocTmpSgpr
    _reportTmpSgprOverflow = _KWA._reportTmpSgprOverflow

    def __init__(self, kernel, maxSgpr):
        super().__init__(kernel, maxSgpr)
        del self.allocTmpSgpr

    def isPersistentConstantsToVgprEnabled(self, kernel, name=None):
        return False

    def stopOnOverflowedResources(self, kernel, mkb=None, afterAllocation=False):
        if getattr(self.states, "overflowedResources", 0):
            raise RuntimeError("kernel rejected: overflowedResources %d" % self.states.overflowedResources)


def test_a_leaf_whose_scratch_overflows_falls_back_under_assert_on_sgpr_overflow(monkeypatch):
    """AssertOnSgprOverflow raises from the scratch allocator; inside the trial the leaf is
    dropped instead, the pools are restored and the setting is kept."""
    kernel = _SK_LEAF_KERNEL
    monkeypatch.setattr(Component.TileProcessingStrategy, "find", lambda writer: StreamKTwoTileDPFirst())
    assert _TmpOverflowLeafWriter(kernel, maxSgpr=256).papDecodeLeafIfItFits(kernel) is not None
    tight = _TmpOverflowLeafWriter(kernel, maxSgpr=60)
    tight.db["AssertOnSgprOverflow"] = True
    sizes = (tight.sgprPool.size(), tight.vgprPool.size())
    assert tight.papDecodeLeafIfItFits(kernel) is None
    assert (tight.sgprPool.size(), tight.vgprPool.size()) == sizes
    assert tight.db["AssertOnSgprOverflow"] and not hasattr(tight.states, "overflowedResources")


def test_serial_streamk_decode_reads_the_parked_magic_number_and_shift_apart(monkeypatch):
    """skTileIndex reads a parked magic shift back into its fourth temp, so the serial decode
    reserves four: with three, the pool hands that register out again for the magic number."""
    import tensilelite.Components.WorkGroupMappingAlgos as wgm
    from rocisa.code import Module
    kernel = _SK_LEAF_KERNEL
    monkeypatch.setattr(Component.TileProcessingStrategy, "find", lambda writer: StreamKTwoTileDPFirst())
    monkeypatch.setattr(wgm, "DefaultWGM", lambda *args, **kwargs: Module("DefaultWGM"))
    lines = _lines(str(_ParkedLeafWriter(kernel, maxSgpr=256).papDecodeSerial(kernel)))
    reads = dict(reversed(re.match(r"v_readfirstlane_b32 (\S+), (v\d+)$", l).groups())
                 for l in lines if l.startswith("v_readfirstlane_b32") and l.endswith(("v10", "v11")))
    assert set(reads) == {"v10", "v11"} and reads["v10"] != reads["v11"], reads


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
    assert not [l for l in _lines(entry) if l.startswith(("s_cbranch", "s_branch")) or " exec" in l.split(",")[0]]
    block = asm[re.search(r"^label_HalfPlrPrefetchAcrossPersistent:", asm, re.M).end():]
    ready = block[re.search(r"^label_PapRecordReady\w*:", block, re.M).end():]
    ready = ready[:re.search(r"^label_PersistentSkipPrefetch\w*:", ready, re.M).start()]
    # The loads themselves are the last trip's (test_last_trip_issues_the_pap_group).
    assert "undo the last trip's increment" in ready
    assert not re.search(r"v_rcp_iflag_f32|v_cvt_f32_u32|for PAP restore|swap: next \^ current", ready)
