# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""TDM descriptor primitives with the region walk taken out, for GIR to place.

`globalReadDo` reconstructs which region it is on from the loop it is running; GIR replaces
that reconstruction, so these expose the same work one region at a time.  `tdmGirIsIter`,
`tdmSplitDim1ForRegion` and `tdmMaskShortMembers` are per-region facts the scaffold's own split
walk needs too, so they have two callers and one derivation.
"""

from typing import NamedTuple, Optional

from rocisa.code import Module
from rocisa.container import sgpr
from rocisa.instruction import SAddCU32, SAddU32, SAddU64, SAndB32, SCSelectB32, SCmpEQU32, \
    SCmpLtU32, SLShiftLeftB32, SLShiftLeftB64, SLShiftRightB32, SMovB32, SOrB32, SSubBU32, SSubU32

from .. import TDMSplit as _tdm_split
from ...ExecutionPolicy import isPersistent, isStreamK
from ..GirFrame.Recorder import operand, recorderOf
from ..TensorDataMover import TensorDataMoverLoad
from ..TDMFuse import TDM_SCALE_TENSORS, tdmKDimField, tdmSetIncsSgpr, tdmSetOwner, \
    tdmTailFoldKDimField, tdmTailFoldKDimInRows


class TdmIncrementPlan(NamedTuple):
  """Which SGPRs one chunk advance holds, and the flags the emit reads.

  ``outer_count`` lives for the staggered address step and the shrink that reads
  that delta. ``wave_tmp`` lives only for the wrap select and is released before
  the shrink, which allocates temps of its own.
  """
  fused: bool
  staggered: bool
  outer_count: int
  tf_step: bool
  wave_tmp: bool
  module_name: str
  tc: str
  tc_peer: Optional[str]
  inc_sgpr: str
  tf_group1: str
  tf_wrap: bool
  tf_mixed: bool
  tf_split: bool
  tf_rows: bool
  tail_fold: bool
  members: tuple
  ranges: object


def tdm_increment_plan(writer, kernel, tP, wrapLead=None, tPFused=None, *,
                        stagger_u) -> TdmIncrementPlan:
  """The temps and flags for one GIR chunk advance. Does not allocate.

  ``stagger_u`` is the writer's StaggerU fact. The advance is staggered only when a wrap lead
  is also present.
  """
  fused = tPFused is not None
  if not (kernel.get("UseSubtileImpl") or fused):
    tc_here = tP["tensorChar"]
    owner = writer.tdmDescriptorOwners(kernel).get(tc_here, tc_here)
    assert owner == tc_here, \
        (f"unfused advance requested for {tc_here} while it aliases {owner}'s descriptor "
         f"(TDMFuse={kernel['TDMFuse']}) — two independent advances against one aliased set")
  tc = tP["tensorChar"]
  tc_peer = tPFused["tensorChar"] if fused else None
  inc_sgpr = tdmSetIncsSgpr(kernel, tc) if fused else f"GlobalReadIncs{tc}"
  staggered = bool(stagger_u) and wrapLead is not None
  tail_fold = bool(kernel.get("_TailFolding", False))
  tf_wrap = tail_fold and staggered and not kernel["ReuseAcrossPersistent"]
  fold = tail_fold and fused and not kernel["ReuseAcrossPersistent"]
  members = (writer.tdmFuseGroupOf(kernel, tc)[0] or ()) if fused else ()
  tf_mixed = fold and any(m in TDM_SCALE_TENSORS for m in members) \
      and any(m not in TDM_SCALE_TENSORS for m in members)
  tf_split = fold and not tf_mixed \
      and not writer.tailFoldPairUniform(kernel, tc, tPFused["tensorChar"])
  tf_rows = fold and not tf_mixed and not tf_split and tdmTailFoldKDimInRows(kernel, tc)
  tf_step = tf_wrap and fused and not (tf_mixed or tf_split or tf_rows)
  if tail_fold and not fused and kernel["ReuseAcrossPersistent"]:
    raise RuntimeError(
        f"tail folding: unfused RAP GIR advance for {tc}, which has no paired K dim to shrink")
  ranges = None
  wave_tmp = False
  if fused and staggered:
    members, ranges = writer.tdmFuseGroupOf(kernel, tc)
    members = members or ()
    if ranges is None:
      wave_tmp = not writer.isTdmWaveIdxLive(kernel)
    else:
      wave_tmp = bool(writer._tdmWaveIdxNeedsTmp(kernel))
  return TdmIncrementPlan(
      fused=fused,
      staggered=staggered,
      outer_count=(4 if fused else 2) if staggered else 0,
      tf_step=tf_step,
      wave_tmp=wave_tmp,
      module_name="TDM increment (GIR, fused)" if fused else "TDM increment (GIR)",
      tc=tc,
      tc_peer=tc_peer,
      inc_sgpr=inc_sgpr,
      tf_group1="tdm%sGroup1" % (
          writer._tdmPairedParityOrder(kernel, tP, tPFused)[0]["tensorChar"] if fused else tc),
      tf_wrap=tf_wrap,
      tf_mixed=tf_mixed,
      tf_split=tf_split,
      tf_rows=tf_rows,
      tail_fold=tail_fold,
      members=tuple(members),
      ranges=ranges,
  )


def tdm_increment_select_wrap(writer, mod, kernel, plan, outer_idx, wave_idx) -> None:
  """Materialise the per-operand WrapU into the upper half of the outer temps."""
  wrap_lo = outer_idx + 2
  wrap_hi = outer_idx + 3
  tc, tc_peer = plan.tc, plan.tc_peer
  if plan.ranges is None:
    if writer.isTdmWaveIdxLive(kernel):
      writer._emitTdmWaveParitySCC(mod, kernel, comment="check wave parity")
    else:
      writer._emitTdmWaveParitySCC(mod, kernel, wave_idx, "check wave parity")
    mod.add(SCSelectB32(dst=sgpr(wrap_lo), src0=sgpr(f"WrapU{tc_peer}+0"),
                        src1=sgpr(f"WrapU{tc}+0"),
                        comment="select WrapU by wave parity (lo)"))
    mod.add(SCSelectB32(dst=sgpr(wrap_hi), src0=sgpr(f"WrapU{tc_peer}+1"),
                        src1=sgpr(f"WrapU{tc}+1"),
                        comment="select WrapU by wave parity (hi)"))
    return
  if not writer._tdmWaveIdxNeedsTmp(kernel):
    writer._emitTdmWrapUSelectChain(mod, plan.members, plan.ranges,
                                    sgpr(writer._emitTdmWaveIdx(mod, kernel)),
                                    wrap_lo, wrap_hi)
  else:
    wid = writer._emitTdmWaveIdx(mod, kernel, wave_idx)
    writer._emitTdmWrapUSelectChain(mod, plan.members, plan.ranges,
                                    sgpr(wid), wrap_lo, wrap_hi)


def tdm_increment_stagger_body(writer, mod, kernel, tP, wrapLead, tPFused, plan, outer_idx,
                               kstep_idx, loop_counter) -> None:
  """Select the delta, add it to the descriptor, and shrink K from that delta."""
  inc_lo = outer_idx
  inc_hi = outer_idx + 1
  if plan.fused:
    wrap_lo, wrap_hi = sgpr(outer_idx + 2), sgpr(outer_idx + 3)
  else:
    wrap_lo, wrap_hi = sgpr(f"WrapU{plan.tc}+0"), sgpr(f"WrapU{plan.tc}+1")
  if wrapLead:
    if wrapLead > 0:
      mod.add(SAddU32(dst=sgpr(inc_lo),
                      src0=loop_counter,
                      src1=wrapLead, comment="GIR wrap lead(+%u)" % wrapLead))
    else:
      mod.add(SSubU32(dst=sgpr(inc_lo),
                      src0=loop_counter,
                      src1=-wrapLead, comment="GIR wrap lead(-%u)" % -wrapLead))
    mod.add(SCmpEQU32(src0=sgpr("StaggerUIter"), src1=sgpr(inc_lo),
                      comment="Is this wrapIter? (GIR lead)"))
  else:
    mod.add(SCmpEQU32(src0=loop_counter,
                      src1=sgpr("StaggerUIter"), comment="Is this the wrapIter? (GIR)"))
  mod.add(SCSelectB32(dst=sgpr(inc_lo), src0=wrap_lo, src1=sgpr(plan.inc_sgpr),
                      comment="select WrapU or normal inc (lo)"))
  mod.add(SCSelectB32(dst=sgpr(inc_hi), src0=wrap_hi, src1=0,
                      comment="select WrapU or normal inc (hi)"))
  if plan.tf_step:
    shift = writer.tailFoldStepShift(kernel)
    mod.add(SLShiftLeftB64(dst=sgpr(kstep_idx, 2), shiftHex=hex(shift), src=sgpr(inc_lo, 2),
                           comment="TailFolding: K dim step = (wrapIter ? WrapU : inc) << %u" % shift))
  tdm_group0 = f"tdm{plan.tc}Group0"
  mod.add(SAddU64(dst=sgpr(f"{tdm_group0}+2", 2), src0=sgpr(f"{tdm_group0}+2", 2),
                  src1=sgpr(inc_lo, 2), comment="TDM addr += inc (with wrap, 64-bit)"))
  if plan.tf_step:
    mod.add(writer.tailFoldingShrinkTdmKDim(kernel, tP, tPFused,
                                            (sgpr(kstep_idx), sgpr(kstep_idx + 1))))
  elif plan.tf_mixed:
    mod.add(writer.tailFoldMixedSet(kernel, plan.tf_group1, tdmSetOwner(kernel, plan.tc),
                                    incSel=inc_lo, wrapPrefetchIndex=wrapLead))
  elif plan.tf_split:
    mod.add(writer.tailFoldSplitPair(kernel, plan.tf_group1, plan.tc, tPFused["tensorChar"],
                                     incSel=inc_lo, wrapPrefetchIndex=wrapLead))
  elif plan.tf_wrap and not plan.fused:
    mod.add(writer.tailFoldTensorKDim(kernel, plan.tf_group1, plan.tc, incSel=inc_lo,
                                      wrapPrefetchIndex=wrapLead))


def tdm_increment_plain(writer, mod, plan) -> None:
  """One stride add when this advance has no StaggerU wrap."""
  comp = TensorDataMoverLoad.find(writer)
  mod.add(comp.incrementGlobalAddr(writer, f"tdm{plan.tc}Group0", plan.inc_sgpr))


def tdm_increment_after(writer, mod, kernel, tP, tPFused, plan, wrap_lead, unroll_idx) -> None:
  """The shrink that does not read the stagger delta. Runs after those temps are released."""
  if plan.staggered and plan.tf_rows:
    mod.add(writer.tailFoldScaleKDim(kernel, plan.tf_group1, tdmTailFoldKDimField(kernel, plan.tc),
                                     None, "step", wrap_lead, fromInc=plan.tc in TDM_SCALE_TENSORS))
  if plan.tail_fold and not plan.tf_wrap:
    if kernel["ReuseAcrossPersistent"]:
      mod.add(writer.tailFoldingShrinkTdmKDim(kernel, tP, tPFused))
    elif not plan.fused:
      mod.add(writer.tailFoldTensorKDim(
          kernel, plan.tf_group1, plan.tc,
          incOperand=writer.globalReadIncsOperand(plan.tc, unroll_idx)))
    elif plan.tf_mixed:
      mod.add(writer.tailFoldMixedSet(kernel, plan.tf_group1, tdmSetOwner(kernel, plan.tc),
                                      incOperand=sgpr(plan.inc_sgpr)))
    else:
      mod.add(writer.tailFoldingShrinkTdmKDim(kernel, tP, tPFused))


def tdmGirIsIter(writer, kernel, tc) -> bool:
  """Whether this operand's descriptor uses the iterate-enabled (group2/group3) form.

  True for the operand's own `_TDMIterateMode` or any peer's: an aliased descriptor is one
  register set, so either member asking for iterate mode puts the pair in it.  The peers are the
  operand's Φ group, not a fixed A/B pair -- under `A_MX` the group is (A, MXSA, MXSB) and B is
  unfused with its own descriptor.
  """
  members, _ = writer.tdmFuseGroupOf(kernel, tc)
  isIter = kernel.get("_TDMIterateMode%s" % tc, False)
  for _m in (members or ()):
    if _m != tc:
      isIter = isIter or kernel.get("_TDMIterateMode%s" % _m, False)
  return bool(isIter)


def tdm_split_dim1_needs_wave_tmp(writer, kernel, tP) -> bool:
  """A shared A/B descriptor with unequal spans selects halfRows by parity.

  The parity compare needs one SGPR when the wave index is not already live.
  """
  members, _ = writer.tdmFuseGroupOf(kernel, tP["tensorChar"])
  if not (members and "A" in members and "B" in members):
    return False
  half_a = writer.tdmSplitGeometry(kernel, writer.tPA).dim1SpanPerRegion
  half_b = writer.tdmSplitGeometry(kernel, writer.tPB).dim1SpanPerRegion
  return half_a != half_b and not writer.isTdmWaveIdxLive(kernel)


def tdmSplitDim1ForRegion(writer, mod, kernel, tP, hrIdx, h0Idx, h1Idx, wave_tmp=None):
  """Recompute (H0, H1), the full and second-half dim1 extents, from the live descriptor.

  Multi-wave only.  A split tile's two storage regions differ along dim1: region 1 covers
  `H0 - halfRows`, clamped at 0.  `halfRows` is per-wave and parity-selected, since even waves
  move A and odd move B off one aliased descriptor.  Reading the live `Group1+2/+3` rather than a
  cached value makes this safe to call at any point in the walk.
  """
  group1 = f"tdm{tP['tensorChar']}Group1"
  # Parity means A-vs-B only while the two share this descriptor; a Φ grouping that separates
  # them leaves one tensor here, and every wave shortens by its own span.
  _members, _ = writer.tdmFuseGroupOf(kernel, tP["tensorChar"])
  if not (_members and "A" in _members and "B" in _members):
    halfRowsA = halfRowsB = writer.tdmSplitGeometry(kernel, tP).dim1SpanPerRegion
  else:
    halfRowsA = writer.tdmSplitGeometry(kernel, writer.tPA).dim1SpanPerRegion
    halfRowsB = writer.tdmSplitGeometry(kernel, writer.tPB).dim1SpanPerRegion
  if halfRowsA == halfRowsB:
    mod.add(SMovB32(sgpr(hrIdx), halfRowsA, "halfRows"))
  else:
    if writer.isTdmWaveIdxLive(kernel):
      writer._emitTdmWaveParitySCC(mod, kernel)
    else:
      if wave_tmp is None:
        raise RuntimeError(
            "tdmSplitDim1ForRegion: the caller allocates the parity SGPR (tdmSplitDim1ParityGir)")
      writer._emitTdmWaveParitySCC(mod, kernel, wave_tmp)
    mod.add(SMovB32(sgpr(hrIdx), halfRowsA, "halfRows = A"))
    mod.add(SCSelectB32(sgpr(hrIdx), halfRowsB, sgpr(hrIdx), "halfRows = parity ? B : A"))
  mod.add(SLShiftRightB32(sgpr(h0Idx), hex(16), sgpr(f"{group1}+2"), "H0 = dim1 lo"))
  mod.add(SLShiftLeftB32(sgpr(h1Idx), hex(16), sgpr(f"{group1}+3"), "H0 hi << 16"))
  mod.add(SOrB32(sgpr(h0Idx), sgpr(h0Idx), sgpr(h1Idx), "H0 = full dim1"))
  mod.add(SSubU32(sgpr(h1Idx), sgpr(h0Idx), sgpr(hrIdx), "H1 = H0 - halfRows"))
  mod.add(SCSelectB32(sgpr(h1Idx), 0, sgpr(h1Idx), "clamp H1 to 0"))
  return group1


def tdm_load_region_open(writer, kernel, tP, girTokens, in_tail_loop):
  """Checks and the memory token. Returns the load component and the iterate groups.

  The persistent/Stream-K tail LDS bank select and the `enableTDM{A,B}` guard raise rather than
  being dropped: both lie outside what GIR models, and a load against the wrong bank is silent.
  """
  tc = tP["tensorChar"]
  if not kernel.get(f"enableTDM{tc}", False):
    raise NotImplementedError(
        f"tdmLoadRegionGir({tc}): enableTDM{tc} is off, so the scaffold's arm emits nothing "
        f"while this primitive would emit a load (#236).")
  # Two separate strategies, neither supported here; name both rather than let one stand in.
  if (in_tail_loop and not kernel["1LDSBuffer"]
          and (isPersistent(kernel) or isStreamK(kernel))):
    raise NotImplementedError(
        f"tdmLoadRegionGir({tc}): a persistent or Stream-K grid selects the tail's LDS bank per "
        f"tile (PAP bank select), which GIR does not model, and both are rejected under "
        f"UseLoopModel (#236).  The ordinary tail rebinds both pointers itself.")
  comp: TensorDataMoverLoad = TensorDataMoverLoad.find(writer)
  recorderOf(writer).tdmIssue(comp, operand(tc), [writer.states.ldsTensorTokenIdx],
                              girTokens=girTokens)
  is_iter = tdmGirIsIter(writer, kernel, tc)
  g2 = f"tdm{tc}Group2" if is_iter else None
  g3 = f"tdm{tc}Group3" if is_iter else None
  return comp, g2, g3


def tdm_load_region_issue(comp, mod, writer, tc, g2, g3, group1, h0, h1) -> None:
  """Narrow dim1, load, restore dim1. The parity SGPR is already released."""
  mod.add(comp.setTensorDim1(group1, h1, writer))
  mod.add(comp.issueLoad(f"tdm{tc}Group0", f"tdm{tc}Group1", g2, g3))
  mod.add(comp.setTensorDim1(group1, h0, writer))


def tdmLoadRegionGir(writer, kernel, tP, girTokens, region: int = 0, split_tmp=None, *,
                     in_tail_loop) -> Module:
  """One `tensor_load_to_lds` for one region, carrying the token GIR assigned to it.

  No region loop and no descriptor mutation: the caller has already placed the descriptor via
  `tdmRegionIncrementGir`, and `globalReadDo`'s internal load-advance-load would double-walk.
  `girTokens` names this region's buffer, so each region gets its own token; None leaves the load
  on the tensor cursor's token. A multi-wave load of region > 0 narrows dim1 with three SGPRs the
  caller allocated (`split_tmp`).

  When the dim1 spans differ and the wave index is dead, the writer method brackets the parity
  SGPR around the narrow and releases it before this issue. This function does not allocate.
  """
  tc = tP["tensorChar"]
  comp, g2, g3 = tdm_load_region_open(writer, kernel, tP, girTokens, in_tail_loop)
  if kernel["NumWaves"] > 1 and region:
    # A non-zero region has its own dim1 under multi-wave, so the load is bracketed: narrow to
    # H1, issue, restore H0.  The descriptor is loop-carried, so leaving it narrowed would
    # shrink every later load, region 0 included.
    if split_tmp is None:
      raise RuntimeError(
          "tdmLoadRegionGir: the caller allocates the 3 split SGPRs (tdmSplitDim1Gir)")
    if tdm_split_dim1_needs_wave_tmp(writer, kernel, tP):
      raise RuntimeError(
          "tdmLoadRegionGir: the writer allocates the parity SGPR around the narrow "
          "(tdmSplitDim1ParityGir) and releases it before the load")
    mod = Module(f"GIR region {region} load {tc}")
    h0, h1, hr = split_tmp, split_tmp + 1, split_tmp + 2
    group1 = tdmSplitDim1ForRegion(writer, mod, kernel, tP, hr, h0, h1)
    tdm_load_region_issue(comp, mod, writer, tc, g2, g3, group1, h0, h1)
    return mod
  return comp.issueLoad(f"tdm{tc}Group0", f"tdm{tc}Group1", g2, g3)


def tdm_descriptor_enable_needs_tmp(writer, kernel, tP) -> bool:
  """The range form materialises a wave index when it is not already live, or biases it."""
  if not writer.isTdmWaveSeparated(kernel):
    return False
  members, ranges = writer.tdmFuseGroupOf(kernel, tP["tensorChar"])
  if not members or ranges is None:
    return False
  tc = tP["tensorChar"]
  first, _count = next((f, c) for _mi, f, c in ranges if members[_mi] == tc)
  return not (writer.isTdmWaveIdxLive(kernel) and not first)


def tdmDescriptorEnableGir(writer, kernel, tP, enabled: bool, wave_tmp=None) -> Module:
  """Set the descriptor `count` for the waves carrying `tP`: 0 NULLs the load, 1 leaves it valid.

  A fused group whose members own different region counts NULLs the short member on the steps it
  does not move.  The SGPRs are per-wave, so the write is scoped to that member's waves.  Only
  `tc`'s arm writes anything, which lowers to the ownership test plus one `s_cselect` -- no
  branch and no label, unlike `tdmWaveSelect`'s two-sided form.
  """
  tc = tP["tensorChar"]
  mod = Module("tdmDescriptorEnableGir%s" % tc)
  if not writer.isTdmWaveSeparated(kernel):
    return mod
  members, ranges = writer.tdmFuseGroupOf(kernel, tc)
  if not members:
    return mod

  # Null the descriptor the set's LOAD reads.  `tdmDescriptorOwners` names the register owner,
  # which is not always the issuer, so ask who issues first.  Nulling anything else is a no-op.
  owner = next((m for m in members if writer.tdmIssuesOwnLoad(kernel, m)),
               writer.tdmDescriptorOwners(kernel).get(tc, tc))
  dst = sgpr(f"tdm{owner}Group0+0")
  value = 1 if enabled else 0
  comment = "%s descriptor %s" % (tc, "valid" if enabled else "NULL")

  def _select(owns):
    """`dst = owns ? value : dst`, reading the SCC just set."""
    src0, src1 = (value, dst) if owns else (dst, value)
    return SCSelectB32(dst=dst, src0=src0, src1=src1, comment=comment)

  if ranges is None:
    # Parity: member 0 is the even waves, member 1 the odd, and SCC carries "odd".
    writer._emitTdmWaveParitySCCAuto(mod, kernel, comment="wave parity",
                                   tmpTag="tdmDescriptorEnableGir_waveIdTmp")
    mod.add(_select(members.index(tc) == 1))
    return mod

  # Contiguous wave ranges: `first <= wId < first+count` is one UNSIGNED compare of `wId - first`,
  # because a wave below `first` underflows past `count`.
  first, count = next((f, c) for mi, f, c in ranges if members[mi] == tc)
  owns = f"{tc} owns waves {first}..{first + count - 1}?"
  if writer.isTdmWaveIdxLive(kernel) and not first:
    mod.add(SCmpLtU32(src0=sgpr("WaveIdx"), src1=count, comment=owns))
    mod.add(_select(True))
    return mod
  if wave_tmp is None:
    raise RuntimeError(
        "tdmDescriptorEnableGir: the caller allocates the wave-index SGPR "
        "(tdmDescriptorEnableGir_waveIdTmp)")
  wid = writer._emitTdmWaveIdx(mod, kernel, wave_tmp)
  if first or wid != wave_tmp:
    mod.add(SSubU32(dst=sgpr(wave_tmp), src0=sgpr(wid), src1=first, comment=f"wId - {first}"))
  mod.add(SCmpLtU32(src0=sgpr(wave_tmp), src1=count, comment=owns))
  mod.add(_select(True))
  return mod


def tdmMaskShortMembers(writer, mod, kernel, tc: str, region: int, enabled: bool):
  """NULL (or restore) the Φ group members of `tc` that do not reach storage region `region`.

  A group is ONE descriptor, so a member with fewer regions rides a region step it does not
  carry and loads at a displaced address.  GIR brackets its copies with this
  (`gir_to_rocisa._emit_copy_masked`); `globalReadDo`'s own region loop owes the same, and it
  is that path the tail runs.

  `tc` ITSELF can be short: the walk length is the set's, so the arm issuing it need not be the
  member that reaches the last region.
  """
  members, _ = writer.tdmFuseGroupOf(kernel, tc)
  for m in (members or ()):
    if _tdm_split.split_of(kernel, m)[0] <= region:
      mod.add(writer.tdmDescriptorEnableGir(kernel, writer.tdmTpByChar(m), enabled))
  return mod


def tailFoldRegionKSave(writer, kernel, tc) -> Optional[str]:
  """The SGPR holding `tc`'s folded K extent across its region walk, or None when it owes none.

  ONE reading, shared by the `defineSgpr` that declares it and the walk that uses it, so the
  declaration and the use cannot drift apart.
  """
  if not kernel.get("_TailFolding", False) or not kernel.get(f"enableTDM{tc}", False):
    return None
  # Only a DU split steps K; an MT split walks the free axis and leaves the extent alone.
  if not writer.tdmSplitUnrollRegionMembers(kernel, tc):
    return None
  return f"tdm{tc}TailFoldK"


def _tailFoldRegionKDim(writer, kernel, tP, mod, back: bool, fold_tmp=None) -> None:
  """Move the folded K dim with the region step, for the members whose split cuts K.

  Tail folding measures the K extent from the descriptor's CURRENT base, so every move of that
  base owes it a matching move -- the chunk advance in `tdmIncrementGir`, and this walk.  Without
  it region r > 0 of the partial last k-tile reads a full region past K instead of zero-filling.
  Only a DU split steps K; an MT split walks the free axis and leaves the extent alone.

  The extent SATURATES at zero here, where the per-k-tile step in `_tailFoldingShrinkTdmKDim32`
  does not have to: that step may go negative because nothing loads after the last k-tile, but a
  region step lands in the MIDDLE of a k-tile and region r > 0 still loads.  On the partial last
  k-tile the remainder is smaller than one region, and an unsigned wrap turns `tensor_dim0` --
  the bound the hardware clamps against -- into ~4e9, so the region reads real data past K
  instead of the zeros it owes.  Saturating is what makes the whole region out of bounds, which
  is how it gets zero-filled.

  Saturating destroys the pre-step extent, and the walk back owes it: StaggerU wraps to k-tile 0,
  so k-tiles DO follow the partial one and its extent still has to be right.  So the extent is
  saved whole and put back whole rather than stepped back -- a saturating subtract has no inverse.
  """
  if not kernel.get("_TailFolding", False):
    return
  tc = tP["tensorChar"]
  # An MT split moves no K at all, and a set that owes no K move owes no K field either.  This is
  # the same answer `tdmSplitUnrollRegionStep` returns, asked without emitting the step, so the
  # walk back -- which restores rather than steps -- does not materialise one it never reads.
  if fold_tmp is None:
    raise RuntimeError(
        "tdmRegionIncrementGir: the caller allocates the 3 K-dim SGPRs "
        "(tdmRegionIncrementGir_tailFoldK)")
  if not writer.tdmSplitUnrollRegionMembers(kernel, tc):
    return
  fields = tdmKDimField(kernel, tc, allowIterate=not kernel["ReuseAcrossPersistent"])
  # Multi-wave shares ONE descriptor set, so the step is parity-selected and both members must
  # convert it by the same shift.  Single-wave gives `tc` a set of its own, so its own split
  # increment is the step and its own shift converts it.
  multiWave = kernel["NumWaves"] > 1
  shift = writer.tailFoldStepShift(kernel) if multiWave else writer.tailFoldTensorShift(kernel, tc)
  if fields is None or shift is None:
    # The region step is a BYTE count, so a K dim that counts dim1 rows or MatrixInstK groups
    # has no conversion for it; `Solution.loopModelCarriesFoldedKRegionWalk` keeps the tail loop
    # for exactly this shape.  Say so rather than walk the extent by a wrong unit.
    raise RuntimeError(
        f"tail folding: {tc}'s K dim does not step by its address increment, so a DU split's "
        f"region walk has no K step to move it by")
  saved = tailFoldRegionKSave(writer, kernel, tc)
  if saved is None:
    raise RuntimeError(
        f"tail folding: {tc}'s region walk saturates the K extent but no SGPR was declared to "
        f"hold it; `tailFoldRegionKSave` and the `defineSgpr` that reads it disagree")
  dword = fields[0]
  group1 = f"tdm{tc}Group1"   # the set's own registers; `tdmRegionIncrementGir` walks this one
  lo, hi = sgpr(f"{group1}+{dword}"), sgpr(f"{group1}+{dword + 1}")
  # `tensor_dim0` is one 32-bit field at bit 16 of the dword pair -- its low half in the high half
  # of `lo`, its high half in the low half of `hi` -- wherever `initTDMDescriptor` puts the extent
  # (`SizeL << 0x10`). `shift` is NOT that position: it is where a BYTE increment lands to remove
  # one K dim unit from bit 16, so it says only how big a unit is (2^(16-shift) bytes). The two
  # coincide for a byte-counted K dim (f8/f6/f4, shift 16) and nowhere else -- at bf16's shift 15
  # the field was read one bit low, which doubled the extent and cut into the field below it.
  POS = 16
  keepLo, keepHi = (1 << POS) - 1, 0xFFFFFFFF & ~((1 << POS) - 1)
  if not back:
    if multiWave:
      writer.tdmSplitUnrollRegionStep(mod, kernel, fold_tmp + 2, fold_tmp + 1, tc)
    else:
      mod.add(SMovB32(dst=sgpr(fold_tmp + 2), src=sgpr(f"tdm{tc}GlobalSplitIncs"),
                      comment=f"TailFolding: {tc} K region step is its own split increment"))
    # The step is a BYTE count and the extent counts K dim units of 2^(16-shift) bytes each, so
    # one region is `step >> (16 - shift)` of them -- the same amount the field-positioned
    # `step << shift` used to remove from bit 16 of the dword pair.
    if shift < 16:
      mod.add(SLShiftRightB32(dst=sgpr(fold_tmp + 2), shiftHex=hex(16 - shift),
                              src=sgpr(fold_tmp + 2),
                              comment="TailFolding: region step in K dim units (%u bytes each)"
                                      % (1 << (16 - shift))))
    mod.add(SLShiftRightB32(dst=sgpr(fold_tmp), shiftHex=hex(POS), src=lo,
                            comment="TailFolding: K extent (low half)"))
    mod.add(SLShiftLeftB32(dst=sgpr(fold_tmp + 1), shiftHex=hex(32 - POS), src=hi,
                           comment="TailFolding: K extent (high half)"))
    mod.add(SOrB32(dst=sgpr(fold_tmp), src0=sgpr(fold_tmp), src1=sgpr(fold_tmp + 1),
                   comment="TailFolding: K extent = the whole 32-bit field"))
    mod.add(SMovB32(dst=sgpr(saved), src=sgpr(fold_tmp),
                    comment="TailFolding: keep it; the walk back cannot undo a saturate"))
    mod.add(SSubU32(dst=sgpr(fold_tmp), src0=sgpr(fold_tmp), src1=sgpr(fold_tmp + 2),
                    comment="TailFolding: K extent -= region step"))
    mod.add(SCSelectB32(dst=sgpr(fold_tmp), src0=0, src1=sgpr(fold_tmp),
                        comment="TailFolding: a borrow means this region is wholly past K -> 0"))
  else:
    mod.add(SMovB32(dst=sgpr(fold_tmp), src=sgpr(saved),
                    comment="TailFolding: K extent = the one the walk started from"))
  mod.add(SAndB32(dst=lo, src0=lo, src1=hex(keepLo),
                  comment="TailFolding: clear the K extent, keep the fields below it"))
  mod.add(SAndB32(dst=hi, src0=hi, src1=hex(keepHi),
                  comment="TailFolding: clear the K extent, keep tensor_dim1"))
  mod.add(SLShiftLeftB32(dst=sgpr(fold_tmp + 1), shiftHex=hex(POS), src=sgpr(fold_tmp),
                         comment="TailFolding: K extent (low half) back in place"))
  mod.add(SOrB32(dst=lo, src0=lo, src1=sgpr(fold_tmp + 1), comment="TailFolding: K extent (low half)"))
  mod.add(SLShiftRightB32(dst=sgpr(fold_tmp + 1), shiftHex=hex(32 - POS), src=sgpr(fold_tmp),
                          comment="TailFolding: K extent (high half) back in place"))
  mod.add(SOrB32(dst=hi, src0=hi, src1=sgpr(fold_tmp + 1), comment="TailFolding: K extent (high half)"))


def tdm_region_increment_temp_count(kernel, tP) -> int:
  """SGPRs the multi-wave address step holds. Released before the K-dim fold."""
  tc = tP["tensorChar"]
  if "MXS" in tc:
    return 0
  return 2 if kernel["NumWaves"] > 1 else 0


def tdm_region_address_step(writer, mod, kernel, tP, back: bool, inc_tmp):
  """Add or subtract one region step. ``inc_tmp`` is the 2-SGPR base when multi-wave."""
  tc = tP["tensorChar"]
  g0 = f"tdm{tc}Group0"
  if kernel["NumWaves"] > 1:
    gIncIdx, scratchIdx = inc_tmp, inc_tmp + 1
    ldsIncOp = writer._tdmSplitGroupInc(mod, kernel, gIncIdx, scratchIdx, tc)
    if back:
      mod.add(SSubU32(sgpr(f"{g0}+1"), sgpr(f"{g0}+1"), ldsIncOp, f"tdm{tc} region -= lds"))
      mod.add(SSubU32(sgpr(f"{g0}+2"), sgpr(f"{g0}+2"), sgpr(gIncIdx), f"tdm{tc} region -= glb"))
      mod.add(SSubBU32(sgpr(f"{g0}+3"), sgpr(f"{g0}+3"), 0, f"tdm{tc} region borrow"))
    else:
      mod.add(SAddU32(sgpr(f"{g0}+1"), sgpr(f"{g0}+1"), ldsIncOp, f"tdm{tc} region += lds"))
      mod.add(SAddU32(sgpr(f"{g0}+2"), sgpr(f"{g0}+2"), sgpr(gIncIdx), f"tdm{tc} region += glb"))
      mod.add(SAddCU32(sgpr(f"{g0}+3"), sgpr(f"{g0}+3"), 0, f"tdm{tc} region carry"))
    return
  lds = sgpr(f"tdm{tc}LdsSplitIncs")
  glb = sgpr(f"tdm{tc}GlobalSplitIncs")
  if back:
    mod.add(SSubU32(sgpr(f"{g0}+1"), sgpr(f"{g0}+1"), lds, f"tdm{tc} region -= lds split"))
    mod.add(SSubU32(sgpr(f"{g0}+2"), sgpr(f"{g0}+2"), glb, f"tdm{tc} region -= global split"))
    mod.add(SSubBU32(sgpr(f"{g0}+3"), sgpr(f"{g0}+3"), 0, f"tdm{tc} region borrow"))
  else:
    mod.add(SAddU32(sgpr(f"{g0}+1"), sgpr(f"{g0}+1"), lds, f"tdm{tc} region += lds split"))
    mod.add(SAddU32(sgpr(f"{g0}+2"), sgpr(f"{g0}+2"), glb, f"tdm{tc} region += global split"))
    mod.add(SAddCU32(sgpr(f"{g0}+3"), sgpr(f"{g0}+3"), 0, f"tdm{tc} region carry"))


def tdmRegionIncrementGir(writer, kernel, tP, back: bool = False, inc_tmp=None,
                          fold_tmp=None) -> Module:
  """Move the TDM descriptor by one storage region; `back=True` for the inverse.

  The per-region step `globalReadDo` performs inline between its two loads, lifted out for GIR to
  place.  GIR walks the regions forward and closes the walk with `back=True`, so the descriptor
  ends each chunk where it started and `tdmIncrementGir` applies the plain stride.

  MX-scale raises: a scale is never split, and its multi-wave path recomputes the split increments
  transiently and brackets the second load with `setTensorDim1`, so the advance is not separable
  from the load.  A sparse kernel's data operands walk like a dense kernel's; the metadata is
  never split and has no region walk.
  """
  tc = tP["tensorChar"]
  if "MXS" in tc:
    raise NotImplementedError(
        f"tdmRegionIncrementGir({tc}): MX-scale region splits are out of scope (#106).")
  mod = Module(f"GIR region {'back' if back else 'fwd'} {tc}")
  if kernel["NumWaves"] > 1:
    # The 2 step SGPRs must be released before the K-dim fold allocates its own 3.
    if inc_tmp is None:
      raise RuntimeError(
          "tdmRegionIncrementGir: the caller allocates the 2 step SGPRs (tdmSplitIncGir)")
    tdm_region_address_step(writer, mod, kernel, tP, back, inc_tmp)
    if kernel.get("_TailFolding", False):
      # Released only after the step temps are gone. The writer method allocates these.
      if fold_tmp is None:
        raise RuntimeError(
            "tdmRegionIncrementGir: the caller allocates the 3 K-dim SGPRs "
            "(tdmRegionIncrementGir_tailFoldK)")
      _tailFoldRegionKDim(writer, kernel, tP, mod, back, fold_tmp)
    return mod
  tdm_region_address_step(writer, mod, kernel, tP, back, None)
  if kernel.get("_TailFolding", False):
    # Single-wave owes the extent the same move: the base walks here too, and the extent is
    # measured from it. This arm needs no step temps, so the K-dim temps are all it allocates.
    if fold_tmp is None:
      raise RuntimeError(
          "tdmRegionIncrementGir: the caller allocates the 3 K-dim SGPRs "
          "(tdmRegionIncrementGir_tailFoldK)")
    _tailFoldRegionKDim(writer, kernel, tP, mod, back, fold_tmp)
  return mod
