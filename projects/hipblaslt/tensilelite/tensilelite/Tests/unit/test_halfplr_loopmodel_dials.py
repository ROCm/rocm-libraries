# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""HalfPLR and the UseLoopModel dials are one statement, said two ways.

Under ``UseLoopModel`` the bit writes the halved operand's
``(VgprGroup, PrefetchLocalRead, VgprAlloc)`` -- in that order, because each depends on the one
before -- and dials that spell the half write the bit back, so a kernel keeps one name whichever
spelling asked for it.  ``_HalfPLR`` -- the value every legacy-schedule branch reads -- stays 0
there; off the loop model nothing moves at all.
"""

import pytest

from test_halfplr_streamk_rejects import _derive

#: StreamK is rejected under UseLoopModel, so the base solution's SK3 is traded for GSU.
_ULM = dict(UseLoopModel=True, StreamK=0, GlobalSplitU=1, ScheduleIterAlg=0,
            PrefetchGlobalRead=1, PrefetchLocalRead=1, TDMInst=3, UseSubtileImpl=False,
            InnerUnroll=1)

#: PrefetchLocalRead=1 at VgprGroup=1 is PrefetchLocalRead=2 at VgprGroup=2: PLR counts BUFFERS.
_VG, _PLR, _VA = 2, 2, 3


@pytest.mark.parametrize("halfPlr", [1, 2, 3])
def test_bit_writes_the_halved_operands_dials(gp_gfx1250, gfx1250_iim, assembler, capsys, halfPlr):
  sol, out = _derive(gfx1250_iim, assembler, capsys, HalfPLR=halfPlr, **_ULM)
  assert sol["Valid"], out
  for bit, side in ((0x1, "A"), (0x2, "B")):
    if halfPlr & bit:
      assert (sol["VgprGroup" + side], sol["PrefetchLocalRead" + side],
              sol["VgprAlloc" + side]) == (_VG, _PLR, _VA), side


@pytest.mark.parametrize("halfPlr", [1, 2, 3])
def test_the_global_read_ahead_is_the_one_that_was_asked_for(gp_gfx1250, gfx1250_iim, assembler,
                                                             capsys, halfPlr):
  """Registers.calculate raises the global PLR to the doubled per-operand count; undo that."""
  sol, out = _derive(gfx1250_iim, assembler, capsys, HalfPLR=halfPlr, **_ULM)
  assert sol["Valid"], out
  assert sol["PrefetchLocalRead"] == _ULM["PrefetchLocalRead"]


@pytest.mark.parametrize("halfPlr", [1, 2, 3])
def test_the_request_survives_for_the_name(gp_gfx1250, gfx1250_iim, assembler, capsys, halfPlr):
  """The name must not read HPLR0 for a kernel that was asked for as HPLR1/2/3."""
  sol, out = _derive(gfx1250_iim, assembler, capsys, HalfPLR=halfPlr, **_ULM)
  assert sol["Valid"], out
  assert sol["HalfPLR"] == halfPlr


@pytest.mark.parametrize("halfPlr", [1, 2, 3])
def test_the_legacy_schedule_stays_off(gp_gfx1250, gfx1250_iim, assembler, capsys, halfPlr):
  """`_HalfPLR` is what the emitter branches on, and the loop model owns the shape instead."""
  sol, out = _derive(gfx1250_iim, assembler, capsys, HalfPLR=halfPlr, **_ULM)
  assert sol["Valid"], out
  assert sol["_HalfPLR"] == 0
  assert sol["HalfPLRA"] is False and sol["HalfPLRB"] is False


# ---------------------------------------------------------------------------
# WmmaInnerOrder: -1 derives the nest bit 0 of HalfPLR picks on the legacy path.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("halfPlr,wio", [(0, 2), (1, 1), (2, 2), (3, 1)])
def test_auto_inner_order_follows_bit_zero(gp_gfx1250, gfx1250_iim, assembler, capsys,
                                           halfPlr, wio):
  sol, out = _derive(gfx1250_iim, assembler, capsys, HalfPLR=halfPlr, WmmaInnerOrder=-1, **_ULM)
  assert sol["Valid"], out
  assert sol["WmmaInnerOrder"] == wio
  assert sol["LoopOrder"] == ("KMN" if wio == 1 else "KNM")


def test_a_stated_inner_order_is_not_overridden(gp_gfx1250, gfx1250_iim, assembler, capsys):
  sol, out = _derive(gfx1250_iim, assembler, capsys, HalfPLR=1, WmmaInnerOrder=4, **_ULM)
  assert sol["Valid"], out
  assert sol["WmmaInnerOrder"] == 4


def test_off_the_loop_model_auto_is_the_only_order_that_was_reachable(gp_gfx1250, gfx1250_iim,
                                                                      assembler, capsys):
  """-1 is "derive", not a stated order, so it must not trip the UseLoopModel-only reject."""
  sol, out = _derive(gfx1250_iim, assembler, capsys, HalfPLR=1, WmmaInnerOrder=-1)
  assert sol["Valid"], out
  assert sol["WmmaInnerOrder"] == 1


# ---------------------------------------------------------------------------
# The dials are written in dependency order, and each has its own acceptance rule.
# ---------------------------------------------------------------------------
def test_a_stated_prefetch_local_read_is_overwritten(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """PLR derives from the global one and is then overwritten at VG times that -- never rejected."""
  sol, out = _derive(gfx1250_iim, assembler, capsys, HalfPLR=1, PrefetchLocalReadA=5, **_ULM)
  assert sol["Valid"], out
  assert sol["PrefetchLocalReadA"] == _PLR


@pytest.mark.parametrize("dial,good,bad", [("VgprGroupA", _VG, 4), ("VgprAllocA", _VA, 2)])
def test_a_stated_dial_is_used_when_it_agrees_and_rejected_when_it_does_not(
        gp_gfx1250, gfx1250_iim, assembler, capsys, dial, good, bad):
  sol, out = _derive(gfx1250_iim, assembler, capsys, HalfPLR=1, **{dial: good}, **_ULM)
  assert sol["Valid"], out
  assert sol[dial] == good

  sol, out = _derive(gfx1250_iim, assembler, capsys, HalfPLR=1, **{dial: bad}, **_ULM)
  assert not sol["Valid"]
  assert "HalfPLR=1" in out and dial in out, out


# ---------------------------------------------------------------------------
# Reverse: the dials name the shape whether they were stated or derived.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("side,bit", [("A", 1), ("B", 2)])
def test_dials_stated_as_the_shape_set_the_bit(gp_gfx1250, gfx1250_iim, assembler, capsys,
                                               side, bit):
  sol, out = _derive(gfx1250_iim, assembler, capsys, HalfPLR=0,
                     **{"VgprGroup" + side: _VG, "PrefetchLocalRead" + side: _PLR,
                        "VgprAlloc" + side: _VA}, **_ULM)
  assert sol["Valid"], out
  assert sol["HalfPLR"] == bit
  assert sol["_HalfPLR"] == 0


@pytest.mark.parametrize("side,bit", [("A", 1), ("B", 2)])
def test_dials_derived_into_the_shape_set_the_bit(gp_gfx1250, gfx1250_iim, assembler, capsys,
                                                  side, bit):
  """PrefetchLocalRead is left to derive from the global one -- the loopmodel_hplr spelling."""
  sol, out = _derive(gfx1250_iim, assembler, capsys, HalfPLR=0, PrefetchLocalRead=2,
                     **{"VgprGroup" + side: _VG, "VgprAlloc" + side: _VA},
                     **{k: v for k, v in _ULM.items() if k != "PrefetchLocalRead"})
  assert sol["Valid"], out
  assert sol["PrefetchLocalRead" + side] == _PLR
  assert sol["HalfPLR"] == bit
  assert sol["PrefetchLocalRead"] == _PLR // 2, "the global read-ahead comes back"


def test_a_stated_peer_prefetch_holds_the_scalar(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """The half spelling restores the scalar. A stated count on the other operand is a floor."""
  sol, out = _derive(gfx1250_iim, assembler, capsys, HalfPLR=1, PrefetchLocalReadB=2, **_ULM)
  assert sol["Valid"], out
  assert sol["PrefetchLocalReadB"] == 2
  assert sol["PrefetchLocalRead"] == 2


@pytest.mark.parametrize("side", ["A", "B"])
def test_an_odd_buffer_count_is_not_the_half(gp_gfx1250, gfx1250_iim, assembler, capsys, side):
  """The forward rule doubles, so an odd count is a different ring and must not halve back."""
  sol, out = _derive(gfx1250_iim, assembler, capsys, HalfPLR=0,
                     **{"VgprGroup" + side: _VG, "PrefetchLocalRead" + side: 1,
                        "VgprAlloc" + side: 2}, **_ULM)
  assert sol["Valid"], out
  assert sol["HalfPLR"] == 0
  assert sol["PrefetchLocalRead"] >= 1


def test_a_partial_spelling_does_not_set_the_bit(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """VgprGroup=1 is a whole prefetch unit per buffer, whatever the ring depth is."""
  sol, out = _derive(gfx1250_iim, assembler, capsys, HalfPLR=0, VgprGroupA=1, VgprAllocA=3,
                     **_ULM)
  assert sol["Valid"], out
  assert sol["HalfPLR"] == 0


# ---------------------------------------------------------------------------
# A VgprAlloc stated at the size ClusterLocalRead=1 derives is ClusterLocalRead=1.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("vg", [1, 2])
@pytest.mark.parametrize("side", ["A", "B"])
def test_a_stated_full_ring_is_cluster_local_read(gp_gfx1250, gfx1250_iim, assembler, capsys,
                                                  side, vg):
  clr = "ClusterLocalRead" + side
  config = {**_ULM, "HalfPLR": 0, "VgprGroup" + side: vg}
  sol, out = _derive(gfx1250_iim, assembler, capsys, **{clr: 1}, **config)
  assert sol["Valid"], out
  full = sol["VgprAlloc" + side]
  for va, want in ((full, 1), (full + 1, 0)):
    sol, out = _derive(gfx1250_iim, assembler, capsys, **{"VgprAlloc" + side: va}, **config)
    assert sol["Valid"], out
    assert (sol["VgprAlloc" + side], sol[clr]) == (va, want)


# ---------------------------------------------------------------------------
# Off the loop model nothing moves.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("halfPlr", [1, 2, 3])
def test_off_the_loop_model_nothing_moves(gp_gfx1250, gfx1250_iim, assembler, capsys, halfPlr):
  sol, out = _derive(gfx1250_iim, assembler, capsys, HalfPLR=halfPlr)
  assert sol["Valid"], out
  assert sol["HalfPLR"] == halfPlr and sol["_HalfPLR"] == halfPlr
  assert sol["HalfPLRA"] is bool(halfPlr & 0x1)
  assert sol["HalfPLRB"] is bool(halfPlr & 0x2)
  for side in ("A", "B"):
    assert sol["VgprGroup" + side] == -1 and sol["VgprAlloc" + side] == -1
