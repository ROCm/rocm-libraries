# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The shortened subtile work-group mapping is exact.

Under UseSubtileImpl the WGMXCC remap drops its second divide, WGM decodes straight from the kernarg, and a
persistent DataParallel kernel fuses the tile map with WGM. The emitted scalar code is run on the CPU and
compared with the formulas it replaces, and the places where the fusion must stay off are checked.
"""

import itertools

import pytest
from rocisa.code import Module, TextBlock
from rocisa.container import sgpr

import tensilelite.Components.TileProcessingStrategy as strategy_module
import tensilelite.Components.WorkGroupMappingAlgos as wgm_algos
from tensilelite.Components.StreamK import StreamK, StreamKDynamic, StreamKHybrid
from tensilelite.Components.TileDecode import _reg, udiv32 as realUdiv32
from tensilelite.Components.TileProcessingStrategy import DataParallel, TileProcessingStrategy
from tensilelite.Components.WorkGroupMappingAlgos import DefaultWGM, decodeWGM, wgmXCC
from test_ReuseAcrossPersistent import _PeekWriter as _BaseWriter, _run_scalar, _wgm_field, _wgm_map

pytestmark = pytest.mark.unit

TMP = 90  # Below the _PeekWriter pool, so the fixture's scratch never overlaps it.


class _PeekWriter(_BaseWriter):
    """The chunked WGMXCC path is emitted even when it is not taken, and names its labels differently."""

    def __init__(self):
        super().__init__()
        self.labels.getUniqueNamePrefix = self.labels.getNameInc


def _marker(q, d, divisor, r):
    return TextBlock("/*DIVIDE q=%s d=%s div=%s r=%s rem=1*/\n" % (_reg(q), _reg(d), _reg(divisor), _reg(r)))


def _udiv32(q, r, n, d, vTmp, sTmp, comment=""):
    realUdiv32(q, r, n, d, vTmp, sTmp, comment)  # Keeps its aliasing asserts.
    module = Module("udiv32 marker")
    module.add(_marker(q, n, d, r))
    return module


def _divide(qReg, dReg, divReg, rReg, tmpVgprRes=None, wavewidth=64, doRemainder=True, **kwargs):
    module = Module("divide marker")
    module.add(_marker(qReg, dReg, divReg, rReg))
    return module


def _dividePair(qReg, dReg, divReg, rReg, tmpVgprRes, wavewidth, doRemainder=True, doQuotient=True):
    assert tmpVgprRes.size >= 6 and tmpVgprRes.idx % 2 == 0, "the pair divide needs six aligned vgprs"
    assert len({str(x) for x in (*qReg, *rReg)}) == 4, "pair divide outputs must be distinct"
    module = Module("pair divide marker")
    for i in range(2):
        module.add(_marker(qReg[i], dReg[i], divReg[i], rReg[i]))
    return module


@pytest.fixture
def exactDivides(monkeypatch):
    for module in (wgm_algos, strategy_module):
        monkeypatch.setattr(module, "udiv32", _udiv32)
    monkeypatch.setattr(wgm_algos, "scalarUInt24DivideAndRemainder", _divide)
    monkeypatch.setattr(wgm_algos, "scalarUInt24DivideAndRemainderPair", _dividePair)


def _kernel(subtile=True, wgmxcc=-1, **overrides):
    kernel = {"TileProcessingStrategy": "DataParallel", "WorkAssignment": "StaticGrid",
              "UseSubtileImpl": subtile, "WorkGroupMappingXCC": wgmxcc, "ClusterDim": [1, 1],
              "WavefrontSize": 32, "SpaceFillingAlgo": [], "ReuseAcrossPersistent": 0,
              "GlobalSplitU": 0}
    kernel.update(overrides)
    return kernel


def _regs(**named):
    return {str(sgpr(name)): value for name, value in named.items()}


def _opcodes(module):
    lines = (line.split("//", 1)[0].strip() for line in str(module).splitlines())
    return [line for line in lines if line and not line.endswith(":")]


# ---------------------------------------------------------------------------
# Fusion predicate.
# ---------------------------------------------------------------------------
def test_fusion_applies_to_persistent_subtile_data_parallel_only():
    assert DataParallel().fusesTileMapWithWGM(_kernel())


@pytest.mark.parametrize("overrides", [
    {"UseSubtileImpl": False},
    {"ClusterDim": [2, 1]},
    {"SpaceFillingAlgo": [[1, 2]]},
    {"ReuseAcrossPersistent": 1},
    {"GlobalSplitU": 1},
    {"GlobalSplitU": -1},
    {"TileProcessingStrategy": "None"},
    {"TileProcessingStrategy": "StreamK", "WorkAssignment": "DynamicWorkQueue"},
])
def test_fusion_is_off_where_the_plain_tile_coordinates_are_read(overrides):
    assert not DataParallel().fusesTileMapWithWGM(_kernel(**overrides))


def test_stream_k_never_fuses():
    # The strategies are abstract; the predicate needs no instance state.
    for strategy in (StreamK, StreamKDynamic, StreamKHybrid, TileProcessingStrategy):
        assert not strategy.fusesTileMapWithWGM(None, _kernel(TileProcessingStrategy="StreamK"))


def test_unfused_data_parallel_keeps_the_full_tile_split():
    ops = _opcodes(DataParallel().tileIndexToWorkGroup(_PeekWriter(), _kernel(subtile=False), TMP))
    assert sum(op.startswith("v_rcp_iflag_f32") for op in ops) == 2
    assert not any(op.startswith("s_cmp_lt_u32") for op in ops)


# ---------------------------------------------------------------------------
# The fused tile map and WGM against the unfused flow and the WGM formula.
# ---------------------------------------------------------------------------
def _tileMapCases():
    for n0, n1, batches, wgmxcc in itertools.product([1, 3, 5], [1, 2, 4, 7], [1, 3], [-1, 1]):
        for wgm in [-511, -9, -4, -1, 0, 1, 2, 3, 4, 5, 8, 24, 511]:
            yield n0, n1, batches, wgmxcc, wgm


def _mapTile(modules, regs):
    for module in modules:
        regs = _run_scalar(module, regs)
    return tuple(regs[str(sgpr("WorkGroup%d" % i))] for i in range(3))


@pytest.mark.parametrize("n0, n1, batches, wgmxcc, wgm", list(_tileMapCases()))
def test_fused_tile_map_matches_the_unfused_flow(exactDivides, n0, n1, batches, wgmxcc, wgm):
    kernel = _kernel(wgmxcc=wgmxcc)
    fused = [DataParallel().splitBatch(_PeekWriter(), TMP), DefaultWGM(_PeekWriter(), kernel, "WGM", tileInWg1=True)]
    unfused = [TileProcessingStrategy.tileIndexToWorkGroup(DataParallel(), _PeekWriter(), kernel, TMP),
               DefaultWGM(_PeekWriter(), kernel, "WGM")]
    common = _regs(NumWorkGroups0=n0, NumWorkGroups1=n1, WGM=_wgm_field(wgm, wgmxcc))
    for tile in range(n0 * n1 * batches):
        regs = {**common, "s%d" % TMP: tile}
        batch, inBatch = divmod(tile, n0 * n1)
        expected = (*_wgm_map(inBatch % n0, inBatch // n0, n0, n1, wgm), batch)
        assert _mapTile(unfused, dict(regs)) == expected, ("unfused", tile)
        assert _mapTile(fused, dict(regs)) == expected, ("fused", tile)


def test_fused_wgm_remap_leaves_the_kernarg_alone(exactDivides):
    regs = _regs(NumWorkGroups0=3, NumWorkGroups1=4, WGM=_wgm_field(3, -1), WorkGroup1=5)
    out = _run_scalar(DefaultWGM(_PeekWriter(), _kernel(), "WGM", tileInWg1=True), regs)
    assert out[str(sgpr("WGM"))] == _wgm_field(3, -1)


# ---------------------------------------------------------------------------
# WGM decode.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("wgmxcc", [-1, 1])
@pytest.mark.parametrize("wgm", [-511, -9, -1, 0, 1, 2, 3, 511])
def test_decode_wgm_forms_agree(wgmxcc, wgm):
    field = _wgm_field(wgm, wgmxcc)
    decoded = []
    for subtile in (False, True):
        out = _run_scalar(decodeWGM(_kernel(subtile, wgmxcc), 80, "WGM"), _regs(WGM=field))
        value = out["s80"]
        decoded.append(value - (1 << 32) if value >> 31 else value)
    assert decoded == [wgm, wgm]


# ---------------------------------------------------------------------------
# WGMXCC remap, both divide strategies against the formulas.
# ---------------------------------------------------------------------------
def _contiguousModel(wg, wgs, x):
    base, g = divmod(wg, x)
    q, r = divmod(wgs, x)
    return base + (0 if g < r else r) + g * (q + (g < r))


def _cuModel(wg, wgs, cu, x):
    log = x.bit_length() - 1
    if wg >= (wgs >> log) << log:
        return wg
    if cu == 0:
        return (wg >> log) + (wg & (x - 1)) * (wgs >> log)
    full = (wgs // cu) * cu
    size = wgs - full if wg > full else cu
    return (wg // cu) * cu + (wg % cu >> log) + (wg & (x - 1)) * (size >> log)


def _remap(kernel, field, wg, wgs):
    module = wgmXCC(_PeekWriter(), kernel, TMP)
    out = _run_scalar(module, {**_regs(WGM=field, WorkGroup0=wg), "s%d" % TMP: wgs})
    return out[str(sgpr("WorkGroup0"))]


@pytest.mark.parametrize("subtile", [False, True])
def test_contiguous_group_remap(exactDivides, subtile):
    kernel = _kernel(subtile)
    for x, wgs in itertools.product(range(2, 16), range(1, 41)):
        for wg in range(wgs):
            assert _remap(kernel, x << 10, wg, wgs) == _contiguousModel(wg, wgs, x), (x, wgs, wg)


@pytest.mark.parametrize("subtile", [False, True])
def test_cu_count_remap(exactDivides, subtile):
    kernel = _kernel(subtile, wgmxcc=0)
    # CU_Count not a multiple of WGMXCC, a CU_Count above the work-group count, and none at all.
    for x, cu, wgs in itertools.product([2, 4, 8], [0, 1, 2, 3, 5, 6, 8, 100], range(1, 41)):
        for wg in range(wgs):
            assert _remap(kernel, (x << 16) | (cu << 22), wg, wgs) == _cuModel(wg, wgs, cu, x), (x, cu, wgs, wg)


def test_wgmxcc_drops_a_divide_only_under_subtile():
    for wgmxcc, dropped in ((-1, "divmod(numWGs, WGMXCC)"), (0, "(WGs//CU_Count) * CU_Count")):
        original = str(wgmXCC(_PeekWriter(), _kernel(False, wgmxcc), TMP))
        subtile = str(wgmXCC(_PeekWriter(), _kernel(True, wgmxcc), TMP))
        assert dropped in original and dropped not in subtile
        assert ("min(g, r)" in subtile) == (wgmxcc == -1) and "min(g, r)" not in original


# ---------------------------------------------------------------------------
# Emitted divides keep their hardware wait states.
# ---------------------------------------------------------------------------
def test_every_divide_keeps_the_reciprocal_scale_between_rcp_and_mul():
    writer = _PeekWriter()
    modules = [DataParallel().splitBatch(writer, TMP), DefaultWGM(writer, _kernel(), "WGM", tileInWg1=True)]
    count = 0
    for module in modules:
        ops = _opcodes(module)
        for i, op in enumerate(ops):
            if not op.startswith("v_rcp_iflag_f32"):
                continue
            count += 1
            assert ops[i + 1].startswith("v_mov_b32") and ops[i + 1].endswith("0x4f7ffffe"), ops[i + 1]
            assert ops[i + 2].startswith("v_mul_f32"), ops[i + 2]
    assert count == 7  # The batch, the tile split, three for the negative WGM and two for the positive.
