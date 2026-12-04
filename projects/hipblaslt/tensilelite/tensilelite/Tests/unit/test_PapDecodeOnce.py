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
    monkeypatch.setattr(TileWork, "borrowedIdentity", TileWork.borrowedIdentity)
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
