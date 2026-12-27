"""Unit tests for the packed-FP16 fragment pairing in LocalReadVALU.

Regression test for the bug fixed by the "TensileLite VALU packed-FP16
fragment loads" change (Components/LocalRead.py): on the non-dot2 VALU
path a packed FP16 fragment has blockWidth == 0.5, so two consecutive
LDS reads fill the low and high halves of ONE register. Before the fix
every read was emitted as a plain zero-extending ds_load_u16 whose
destination index advanced by the fractional blockWidth and truncated
back to the same register -- the second read clobbered the first and
the register's high half was always zero, so three of the four products
of each 2x2 tile multiplied by 0 (silently wrong GEMM results).

The test drives LocalReadVALU.__call__ with a fake writer and a fake
local-read instruction, and records what _emitLdsRead is asked to emit.
It needs no GPU and no toolchain. Seam notes:

* the fake instruction mirrors the rocisa interface the component
  uses: attributes numOffsets / blockWidth and getInst(highBits=...)
  (pre-fix code calls getInst() with no argument, which the fake
  records as highBits=0);
* the destination register index is parsed from the symbolic vgpr tag
  the component builds ("Valu<tc>_X<buf>_I<iui>+<idx>").
"""

import re
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from tensilelite.Components.LocalRead import LocalReadVALU

pytestmark = pytest.mark.unit


class _FakeInstruction:
    """Stands in for a rocisa local-read instruction descriptor."""

    def __init__(self, blockWidth, numOffsets=1):
        self.blockWidth = blockWidth
        self.numOffsets = numOffsets

    def getInst(self, highBits=0):
        return SimpleNamespace(highBits=highBits)


class _RecordingReadVALU(LocalReadVALU):
    """LocalReadVALU with the emission seam replaced by a recorder."""

    def __init__(self):
        self.reads = []  # list of (dest_index:int, highBits:int)

    def _emitLdsRead(self, writer, kernel, tP, inst, dst=None, src=None,
                     ds=None, module=None):
        m = re.findall(r"\+(\d+)", str(dst))
        assert m, f"could not parse destination index from {dst!r}"
        self.reads.append((int(m[-1]), inst.highBits))


class _FakeWriter:
    def __init__(self):
        self.states = SimpleNamespace(
            localReadDoCntA=0, localReadDoCntB=0,
            localReadDoCntMetadata=0, lrvwUnrollA=4)
        self.db = {"CheckValue1A": False, "CheckValue1B": False,
                   "CheckValue1Metadata": False}
        self.asmCaps = {}

    @contextmanager
    def allocTmpSgpr(self, n, tag=""):
        yield SimpleNamespace(idx=0)


def _run(kernel, tP):
    reader = _RecordingReadVALU()
    reader(_FakeWriter(), kernel, bufferIdx=0, iui=0, epsi=0, tP=tP)
    return reader.reads


def _packed_fp16_case():
    kernel = {"UseDotInstruction": False,
              "ThreadTile0": 4, "VectorWidthA": 4, "SubGroup0": 0}
    tP = {"tensorChar": "A", "tile01Idx": 0,
          "localReadInstruction": _FakeInstruction(blockWidth=0.5),
          "bpe": 2, "localReadOffset": 0, "localReadSwapByteOffset": 0}
    return kernel, tP


def test_packed_fp16_second_element_loads_into_high_half():
    # ThreadTile0 // VectorWidthA = 1 vector;
    # ceil(VectorWidthA * bpe / (blockWidth * 4)) = ceil(8 / 2) = 4 reads,
    # i.e. two packed pairs.
    reads = _run(*_packed_fp16_case())
    assert [idx for idx, _ in reads] == [0, 0, 1, 1], \
        "packed pairs share one destination register per pair"
    assert [hi for _, hi in reads] == [0, 1, 0, 1], \
        "the second read of each pair must load into the register's " \
        "high half (ds_load_u16_d16_hi); before the fix all four reads " \
        "were plain loads and the second read clobbered the first"


def test_unpacked_fp32_path_never_requests_high_half():
    kernel = {"UseDotInstruction": False,
              "ThreadTile0": 2, "VectorWidthA": 2, "SubGroup0": 0}
    tP = {"tensorChar": "A", "tile01Idx": 0,
          "localReadInstruction": _FakeInstruction(blockWidth=1),
          "bpe": 4, "localReadOffset": 0, "localReadSwapByteOffset": 0}
    reads = _run(kernel, tP)
    assert [idx for idx, _ in reads] == [0, 1]
    assert [hi for _, hi in reads] == [0, 0]


def test_dot2_path_never_requests_high_half():
    kernel = {"UseDotInstruction": True,
              "ThreadTile0": 4, "VectorWidthA": 4, "SubGroup0": 0,
              "LdsPadA": 0, "LdsBlockSizePerPadA": 0,
              "_DepthUA": 64, "UnrollMajorLDSA": True}
    tP = {"tensorChar": "A", "tile01Idx": 0,
          "localReadInstruction": _FakeInstruction(blockWidth=0.5),
          "bpe": 2, "localReadOffset": 0, "localReadSwapByteOffset": 0}
    reads = _run(kernel, tP)
    assert reads, "dot2 path emitted no reads"
    assert all(hi == 0 for _, hi in reads), \
        "the pairing fix is gated on the non-dot2 path; dot2 reads " \
        "must stay plain"
