# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The PAP handoff refreshes the next tile's TDM descriptors in place.

A field model (_TILE_FIELDS) names the descriptor words that depend on the output
tile. The checks are on the emitted text: the refresh writes only those words, it
writes every one of them the full initializer writes, and its instructions are the
full initializer's, in the same order.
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
                                      indexChars=INDEX_CHARS, IncLdsBufSwitch=False,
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
            cluster=(1, 1), waves=4, fuse=0):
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
    return kernel, tensors


@pytest.fixture(autouse=True)
def _descriptor_components(monkeypatch):
    monkeypatch.setattr(TensorDataMoverLoad, "find", lambda writer: TensorDataMoverLoad())
    monkeypatch.setattr(ClusterLoadTDM, "find", lambda writer: ClusterLoadTDM())


# (Group, word) of every descriptor word that depends on the output tile: the enable
# word, the global address, the tensor dims (Group1 words 1-3) and the iterate count.
# Everything else (LDS address, data type, padding, multicast mask, iterate enable,
# tiles, strides, iterate increments) is set once per tile start and kept by the loop.
_TILE_FIELDS = {(0, 0), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3), (2, 3)}
_DEST = re.compile(r"^\s*[sv]_\w+\s+s\[sgprtdm(\w+?)Group(\d)\+(\d+)(?::sgprtdm\w+Group\d\+(\d+)\+(\d+))?\]")
_INIT_CONST = re.compile(r"^\s*s_mov_b32 s\[sgprtdm\w+Group\d\+\d+\], [01]\s*$")


def _instructions(text):
    """Instruction and label lines with comments dropped and label counters erased."""
    lines = [line.split("//", 1)[0].rstrip() for line in str(text).splitlines()]
    return [re.sub(r"(label_\w+?)_\d+", r"\1", line) for line in lines if line.strip()]


def _written(lines):
    """{(set, group, word)} of the descriptor words the lines write."""
    out = set()
    for line in lines:
        match = _DEST.match(line)
        if match:
            tc, group, word = match[1], int(match[2]), int(match[3])
            last = int(match[4]) + int(match[5]) if match[4] else word
            out.update((tc, group, w) for w in range(word, last + 1))
    return out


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
    pairs = [("A", "B")] + ([("MXSA", "MXSB")] if kernel["ProblemType"]["MXBlockA"] else [])
    refresh = Module("refresh")
    for a, b in pairs:
        refresh.add(writer.papTdmUpdateDescriptor(kernel, tensors[a], tensors[b]))
    reference = Module("full initializer")
    with writer.allocTmpSgpr(1) as waveIdx:
        for a, b in pairs:
            for pa, pb in writer.papTdmRefreshPairs(kernel, tensors[a], tensors[b]):
                reference.add(writer.initTDMDescriptorWaveSeparated(kernel, pa, pb, waveIdx.idx))
    return writer, str(refresh), str(reference)


# dtype, iterate (per tensor), MX scales, TLU, TDMFuse, waves, cluster
_CASES = [("H", False, False, True, 0, 4, (1, 1)),
          ("F8", True, True, False, 0, 4, (2, 4)),
          ("F8", (True, False), True, False, 1, 4, (1, 1)),
          ("F4", True, True, False, 2, 2, (1, 1)),
          ("F4", True, True, False, 3, 4, (2, 4)),
          ("F6", False, False, False, 1, 2, (1, 1))]


@pytest.mark.parametrize("dtype,iterate,scales,tlu,fuse,waves,cluster", _CASES)
def test_refresh_rewrites_exactly_the_tile_fields(dtype, iterate, scales, tlu, fuse, waves, cluster):
    kernel, tensors = _kernel(dtype, iterate=iterate, scales=scales, tlu=tlu,
                              cluster=cluster, waves=waves, fuse=fuse)
    try:
        writer, refresh, reference = _refresh_and_reference(kernel, tensors, offsets=False)
    except TdmArrangementNotEmittable:
        pytest.skip("grouping not emittable on this wave count")
    assert "restore PAP LDS bank" not in refresh
    assert "Init TDM Descriptor" not in refresh
    # The handoff borrows no persistent register: one WaveIdx and a few temporaries.
    assert writer.max_tmp <= 207
    update = _instructions(refresh)
    full = _instructions(reference)
    written = _written(update)
    assert {(group, word) for _, group, word in written} <= _TILE_FIELDS, sorted(written)
    # Every tile field the full initializer computes is refreshed (its zero/one
    # initialization of a word is not a tile dependency, except the enable word).
    computed = _written([line for line in full if not _INIT_CONST.match(line)])
    owners = {tc for tc, _, _ in _written(full)}
    expected = {f for f in computed if f[1:] in _TILE_FIELDS} | {(tc, 0, 0) for tc in owners}
    assert written == expected, (sorted(expected - written), sorted(written - expected))
    # And it is computed the same way, in the same order.
    reenable = [line for line in update if re.fullmatch(r"s_mov_b32 s\[sgprtdm\w+Group0\+0\], 1", line.strip())]
    assert len(reenable) == len(owners | {tc for tc, g, w in written if (g, w) == (0, 2)})
    body = [line for line in update if line not in reenable]
    assert _is_subsequence(body, full)


@pytest.mark.parametrize("fuse", [2, 3])
def test_refresh_keeps_a_stashed_scale_null_outside_its_wave(fuse):
    """The refresh re-enables a stash on every wave, so the other waves NULL it again."""
    kernel, tensors = _kernel("F8", scales=True, waves=2, fuse=fuse)
    writer = _Writer(kernel)
    text = str(writer.papTdmUpdateDescriptor(kernel, tensors["A"], tensors["B"]))
    reenable = text.index("s_mov_b32 s[sgprtdmMXSBGroup0+0], 1")
    null = text.index("s_cmov_b32 s[sgprtdmMXSBGroup0+0], 0", reenable)
    assert text.index("calc start addr", null) > null


@pytest.mark.parametrize("fuse,scales", [(0, True), (1, True)])
def test_streamk_offsets_the_refreshed_address(fuse, scales):
    """StreamK adds its K offset to the refreshed global address, after the tile offset."""
    kernel, tensors = _kernel("F8", iterate=True, scales=scales, fuse=fuse)
    kernel["TileProcessingStrategy"] = "StreamK"
    writer = _Writer(kernel)
    pairs = [("A", "B")] + ([("MXSA", "MXSB")] if scales else [])
    calls = [str(writer.papTdmUpdateDescriptor(kernel, tensors[a], tensors[b])) for a, b in pairs]
    for text in calls:
        if not text.strip():
            continue  # a separate-set row refreshes its scales on the A/B call
        last_update = text.rindex("PAP: re-enable TDM for the next tile")
        first_offset = text.index("calc start addr")
        k_offset = re.search(r"s_add_u32 s\[sgprtdm\w+Group0\+2\][^\n]*StreamK K-offset", text)
        assert k_offset and last_update < first_offset < k_offset.start()
    assert sum(bool(text.strip()) for text in calls) == (len(pairs) if fuse == 0 else 1)

