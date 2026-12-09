# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The PAP handoff refreshes the next tile's TDM descriptors in place.

The checks are on the emitted text, by the initializer's named setters: the refresh
runs none of the setters of the words the loop keeps from tile to tile, runs each
tile-dependent setter as often as the full initializer does, and its instructions
are the full initializer's, in the same order.
"""

from contextlib import contextmanager
import re
from types import SimpleNamespace

import pytest

from rocisa.code import Module
from rocisa.container import ContinuousRegister, sgpr
from rocisa.enum import RegisterType
from tensilelite.Common import INDEX_CHARS
from tensilelite.Common.DataType import DataType
from rocisa.register import RegisterPool
from tensilelite.Components.ClusterLoad import ClusterLoadTDM
from tensilelite.Components.TDMFuse import TdmArrangementNotEmittable
from tensilelite.Components.TensorDataMover import TensorDataMoverLoad
from tensilelite.KernelWriterAssembly import KernelWriterAssembly

pytestmark = pytest.mark.unit


class _Writer(KernelWriterAssembly):
    def __init__(self, kernel):
        self.states = SimpleNamespace(kernel=kernel, laneSGPRCount=1, unrollIdx=0,
                                      asmCaps={"HasSMulHi": True},
                                      indexChars=INDEX_CHARS, IncLdsBufSwitch=False, tileRegOverride={},
                                      staggerUCode=False, numSgprSizesSum=1,
                                      batchOffsetAKernArgOffset=8, batchOffsetBKernArgOffset=16)
        self.vgprPool = RegisterPool(0, RegisterType.Vgpr, defaultPreventOverflow=False)
        self._tmp = 200
        self.max_tmp = self._tmp
        self._label = 0
        self.labels = SimpleNamespace(getNameInc=self._next_label)
        self._tfSplitDefer, self._tfSplitPending = None, []

    def _next_label(self, name):
        self._label += 1
        return f"{name}_{self._label}"

    @contextmanager
    def allocTmpSgpr(self, size, alignment=1, tag=""):
        previous = self._tmp
        base = (previous + alignment - 1) // alignment * alignment
        self._tmp = base + size
        self.max_tmp = max(self.max_tmp, self._tmp)
        try:
            yield ContinuousRegister(base, size)
        finally:
            self._tmp = previous

    def strideRef(self, tc, dim):
        return sgpr(f"Stride{tc}{INDEX_CHARS[dim]}")


def _kernel(dtype="H", *, iterate=False, scales=False, tlu=False,
            cluster=(1, 1), waves=4, fuse=0, paired=False):
    pt = {"DataTypeA": DataType(dtype), "DataTypeB": DataType(dtype),
          "DataTypeMXSA": DataType("E8"), "DataTypeMXSB": DataType("E8"),
          "MXBlockA": 32 if scales else 0, "MXBlockB": 32 if scales else 0,
          "Sparse": 0, "SupportUserArgs": False, "Batched": True,
          "StridedBatched": True, "GroupedGemm": False, "IndicesSummation": [3],
          "ComputeDataType": DataType("S")}
    kernel = {"TileProcessingStrategy": "DataParallel", "WorkAssignment": "StaticGrid",
              "TDMInst": 3, "TDMFuse": fuse, "enableTDMA": True, "enableTDMB": True,
              "NumWaves": waves, "WavefrontSize": 32, "UseSubtileImpl": False,
              "TDMSplit": False, "TDMPlusLdsBuf": 0, "GlobalSplitU": 0,
              "DepthU": 256, "MacroTile0": 256, "MacroTile1": 128,
              "MatrixInstK": 128, "ClusterDim": list(cluster),
              "Multicast": cluster != (1, 1), "ProblemType": pt,
              "LdsOffsetA_Blk": 0x18000, "1LDSBuffer": 0, "StoreSwapAddr": True,
              "StaggerU": 0, "ReuseAcrossPersistent": 0,
              "PrefetchGlobalRead": 2, "PrefetchGlobalReadA": 2, "PrefetchGlobalReadB": 2,
              "_TDMIterateModeA": iterate, "_TDMIterateModeB": iterate}
    if isinstance(iterate, tuple):
        kernel["_TDMIterateModeA"], kernel["_TDMIterateModeB"] = iterate
    tensors = {}
    for tc, idx in (("A", 0), ("B", 1), ("MXSA", 0), ("MXSB", 1)):
        is_scale = tc.startswith("MX")
        kernel[f"LdsOffset{tc}"] = 0x10000 if is_scale else 0
        kernel[f"LdsBlockSizePerPad{tc}"] = 256 if is_scale else 2048
        kernel[f"LdsPad{tc}"] = 16
        tensors[tc] = {"tensorChar": tc, "idx": idx, "tileChar": INDEX_CHARS[idx],
                       "bpeGR": pt[f"DataType{tc}"].numBytes(), "tlu": tlu,
                       "isA": tc == "A", "isB": tc == "B", "isM": False,
                       "ia": [3, idx, 2], "is_sparse": False}
    if scales:
        for tc in ("A", "B"):
            tensors[tc]["MX"] = tensors["MXS" + tc]
    if paired:
        kernel["LDSSegInterleaveOffsets"] = {"pairedBuffers": True, "bufferStrideA": 0x8100, "bufferStrideB": 0x4100,
                                             "bufferStrideMXSA": 0x400, "bufferStrideMXSB": 0x200}
    return kernel, tensors


@pytest.fixture(autouse=True)
def _descriptor_components(monkeypatch):
    monkeypatch.setattr(TensorDataMoverLoad, "find", lambda writer: TensorDataMoverLoad())
    monkeypatch.setattr(ClusterLoadTDM, "find", lambda writer: ClusterLoadTDM())


# Setters of words the loop keeps from tile to tile: LDS address, data type, padding,
# iterate enable and increments, tiles, multicast mask and paired swap mask.
_KEPT_SETTERS = ("TDM set LDS addr", "Reset data_size", "TDM set padding", "iterate_enable",
                 "set lds increment", "TDM set tensor tile", "Paired TDM buffer base", "sgprMulticastMask")
# Setters of the words that depend on the output tile: global address, tensor dims, iterate count.
_TILE_SETTERS = ("TDM set global addr", "TDM set tensor dim 0", "TDM set tensor dim 1")
_ITERATE_COUNT = re.compile(r"^s_lshl_b32 s\[sgprtdm\w+Group2\+3\]", re.M)
_STRIDE_WRITE = re.compile(r"^\w+ s\[sgprtdm\w+Group1\+[56]\]", re.M)
_REENABLE = re.compile(r"^s_mov_b32 s\[sgprtdm(\w+)Group0\+0\], 1\s*(?://.*)?$", re.M)
_WRITTEN_SET = re.compile(r"^\w+ s\[sgprtdm(\w+?)Group\d", re.M)


def _instructions(text):
    """Instruction and label lines with comments dropped and label counters erased."""
    lines = [line.split("//", 1)[0].rstrip() for line in str(text).splitlines()]
    return [re.sub(r"(label_\w+?)_\d+", r"\1", line) for line in lines if line.strip()]


def _is_subsequence(needle, haystack):
    it = iter(haystack)
    return all(line in it for line in needle)


def _refresh_and_reference(kernel, tensors, offsets=True):
    """The PAP refresh of every pair, and the full initializer of the same sets.

    offsets=False leaves the WaveIdx recompute and the tile and StreamK offsets out of
    the refresh, so it holds the descriptor writes alone.
    """
    writer = _Writer(kernel)
    if not offsets:
        writer.papTdmRecomputeWaveIdx = lambda *args: Module()
        writer.tdmGlobalOffsetWaveSeparated = lambda *args, **kwargs: Module()
        writer.tdmApplyTileKOffsetWaveSeparated = lambda *args: Module()
    refresh = Module("refresh")
    for a, b in _pairs(kernel):
        refresh.add(writer.papTdmUpdateDescriptor(kernel, tensors[a], tensors[b]))
    return writer, str(refresh), _reference(writer, kernel, tensors)


def _pairs(kernel):
    return [("A", "B")] + ([("MXSA", "MXSB")] if kernel["ProblemType"]["MXBlockA"] else [])


def _reference(writer, kernel, tensors):
    """The full initializer of the sets the refresh writes."""
    reference = Module("full initializer")
    with writer.allocTmpSgpr(1) as waveIdx:
        for a, b in _pairs(kernel):
            for pa, pb in writer.papTdmRefreshPairs(kernel, tensors[a], tensors[b]):
                reference.add(writer.initTDMDescriptorWaveSeparated(kernel, pa, pb, waveIdx.idx))
    return str(reference)


# dtype, iterate (per tensor), MX scales, TLU, TDMFuse, waves, cluster, paired LDS buffers
_CASES = [("H", False, False, True, 0, 4, (1, 1), False),
          ("F8", True, True, False, 0, 4, (2, 4), False),
          ("F8", (True, False), True, False, 1, 4, (1, 1), False),
          ("F4", True, True, False, 2, 2, (1, 1), False),
          ("F4", True, True, False, 3, 4, (2, 4), False),
          ("F6", False, False, False, 1, 2, (1, 1), False),
          ("F8", True, True, False, 0, 4, (1, 1), True)]


@pytest.mark.parametrize("dtype,iterate,scales,tlu,fuse,waves,cluster,paired", _CASES)
def test_refresh_rewrites_exactly_the_tile_fields(dtype, iterate, scales, tlu, fuse, waves, cluster, paired):
    kernel, tensors = _kernel(dtype, iterate=iterate, scales=scales, tlu=tlu,
                              cluster=cluster, waves=waves, fuse=fuse, paired=paired)
    try:
        _reference(_Writer(kernel), kernel, tensors)
    except TdmArrangementNotEmittable:
        pytest.skip("grouping not emittable on this wave count")
    # Past the check, a refresh that cannot be emitted fails.
    writer, refresh, reference = _refresh_and_reference(kernel, tensors, offsets=False)
    assert "restore PAP LDS bank" not in refresh
    for setter in _KEPT_SETTERS:
        assert setter not in refresh, setter
    assert not _STRIDE_WRITE.search(refresh)
    for setter in _TILE_SETTERS:
        assert refresh.count(setter) == reference.count(setter) > 0, setter
    assert len(_ITERATE_COUNT.findall(refresh)) == len(_ITERATE_COUNT.findall(reference))
    # Every set the full initializer writes is re-enabled once (HalfPLR/RAP can null it).
    reenabled = _REENABLE.findall(refresh)
    assert sorted(reenabled) == sorted(set(_WRITTEN_SET.findall(reference)))
    # And the rest is computed the same way, in the same order.
    body = [line for line in _instructions(refresh) if not _REENABLE.match(line)]
    assert _is_subsequence(body, _instructions(reference))


@pytest.mark.parametrize("fuse", [2, 3])
def test_refresh_keeps_a_stashed_scale_null_outside_its_wave(fuse):
    """The refresh re-enables a stash on every wave, so the other waves NULL it again."""
    kernel, tensors = _kernel("F8", scales=True, waves=2, fuse=fuse)
    writer = _Writer(kernel)
    text = str(writer.papTdmUpdateDescriptor(kernel, tensors["A"], tensors["B"]))
    reenable = text.index("s_mov_b32 s[sgprtdmMXSBGroup0+0], 1")
    assert "s_cmov_b32 s[sgprtdmMXSBGroup0+0], 0" in text[reenable:]


def _tail_folded_streamk(scales):
    kernel, tensors = _kernel("F8", scales=scales)
    kernel["TileProcessingStrategy"] = "StreamK"
    kernel["_TailFolding"] = True
    kernel["ProblemType"]["TLUA"] = kernel["ProblemType"]["TLUB"] = False
    return kernel, tensors


@pytest.mark.parametrize("record", [False, True])
@pytest.mark.parametrize("scales", [False, True])
def test_tail_folding_streamk_refresh_starts_the_k_dim_at_the_unit(scales, record):
    """Tail folding on StreamK: the refresh rewrites the K dim to K, so it takes off the next
    unit's start k-tile as the tile start does; otherwise a unit whose first iteration is the
    partial one is not clamped at K. The start comes from the register the refreshed address's
    StreamK K offset reads, once per descriptor set and after the last tensor dim setter, and
    no deferred split start is left for a later flush."""
    # The borrowing handoff holds the next unit's start in StreamKLocalStart; the record-driven
    # issue reads it from the record (papTileRegisters).
    kernel, tensors = _tail_folded_streamk(scales)
    writer = _Writer(kernel)
    start = "StreamKLocalStart"
    if record:
        start = "PapNextStreamKLocalStart"
        writer.states.tileRegOverride = {"StreamKLocalStart": start}
    pairs = [("A", "B")] + ([("MXSA", "MXSB")] if scales else [])
    text = "\n".join(str(writer.papTdmUpdateDescriptor(kernel, tensors[a], tensors[b])) for a, b in pairs)
    assert writer._tfSplitDefer is None and writer._tfSplitPending == []
    assert set(re.findall(r"s_mul_i32 s\d+, s\[sgpr(\w+)\], [^\n]*StreamK K-offset", text)) == {start}
    assert re.findall(r"s_mov_b32 s\d+, s\[sgpr(\w+)\][^\n]*TailFolding: start k-tile", text) == [start]
    lines = text.splitlines()
    last_dim = max(i for i, line in enumerate(lines) if "TDM set tensor dim 1" in line)
    data = [i for i, line in enumerate(lines) if "TailFolding: K dim = K - split start (low half)" in line]
    scale = [i for i, line in enumerate(lines) if "TailFolding: scale K dim = split start result" in line]
    assert len(data) == 1 and len(scale) == (1 if scales else 0)
    assert all(i > last_dim for i in data + scale)
