# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""
gir_to_rocisa -- the layer 2 -> 3 lowering, the THIN rocisa adapter.
"""

from __future__ import annotations

from rocisa.code import Module

from .gir.analysis import AnalysisManager
from .gir.analyses.reg_band import RegBandAnalysis
from .gir.coverage import plan_coverage
from .gir.emit_plan import plan_program
from .gir.frame_contract import build_contract
from .gir.nodes import BlockRoleKind, FILL_OPS, Move, frame_contract_basis
from .gir.render import inst_line
from .leaves import LeafEmitters, facts_from_writer, gir_tag
from dataclasses import dataclass
from ..Components.TDMFuse import tdmFusedGroups, tdmSetOwner
from rocisa.instruction import GirActionKind, SSchedulingFence

#: theta's name for the sparsity index operand, which is also its tensorChar.
_METADATA = "Metadata"


def _register_depth(prog, band=None):
    """`{operand: W}` -- the register ring width the leaves use for their `m = u % W` FALLBACK, a
    GIR fact (`Ref.reg_ring`, validated by RegBand, B3).

    The fallback only runs when GIR did not supply a per-act slot, which for a GIR-planned wmma or
    read it always does; W is therefore a legacy path, not the authority.
    """
    per_op = {}
    items = band.items() if band is not None else {}
    if not items:
        items = {}
        for blk in prog.blocks.values():
            for inst in blk.body:
                if isinstance(inst, Move):
                    for ref in inst.dsts:
                        if ref.tile.space == "register" and ref.reg_ring:
                            items[(ref.tile.operand, ref.group)] = ref.reg_ring
    for (op, _group), w in items.items():
        per_op[op] = max(per_op.get(op, 1), int(w))
    return per_op


@dataclass
class ScaffoldHooks:
    """Writer helpers the GIR emitter calls. The emitter does not hold the writer."""

    gl2_increment: object
    gl2_issue: object
    silence_mask: object
    increment_mask: object
    wave_separated: object
    read_swap: object
    tdm_swap: object
    tdm_increment: object
    descriptor_enable: object
    region_increment: object
    rap_skips_resident: object = None


def hooks_from_writer(writer) -> ScaffoldHooks:
    return ScaffoldHooks(
        gl2_increment=writer.gl2PrefetchIncrementFor,
        gl2_issue=writer.gl2PrefetchIssueLoad,
        silence_mask=writer.graPrefetchSilenceMask,
        increment_mask=writer.graIncrementMask,
        wave_separated=writer.isTdmWaveSeparated,
        read_swap=writer.localReadSwapOffsets,
        tdm_swap=writer.tdmSwapLdsOffset,
        tdm_increment=writer.tdmIncrementGir,
        descriptor_enable=writer.tdmDescriptorEnableGir,
        region_increment=writer.tdmRegionIncrementGir,
        rap_skips_resident=writer.rapSkipsResidentLoads,
    )


class GirToRocisa:
    """Emit a finalized GIR block into a rocisa Module via the L3 `LeafEmitters`.

    `writer` is the active KernelWriterAssembly.  Construction builds the loop-order-invariant
    leaf contexts ONCE, then `emit_block` realizes any phase's plan.
    """

    def __init__(self, writer, kernel, tPA, tPB, prog):
        self.hooks = hooks_from_writer(writer)
        self.kernel = kernel
        self.tPA, self.tPB = tPA, tPB
        # Leaf emitters provide the layer-2-to-3 realization. The register ring
        # width is a GIR fact passed as a field.
        prologue = next(
            (
                block for block in prog.blocks.values()
                if block.block_role.kind is BlockRoleKind.PROLOGUE
            ),
            None,
        )
        self._M = (
            0 if prologue is None else int(prologue.block_role.count)
        )
        import os as _os, sys as _sys
        if _os.environ.get("ST_DUMP_PEEL"):
            print(
                "[peel] M=%d PLR=%s"
                % (self._M, kernel.get("PrefetchLocalRead")),
                file=_sys.stderr,
            )
        self._memberRegions = dict(prog.meta.get("unit_member_regions", {}) or {})
        self._regLayout = dict(prog.meta.get("register_layout", {}) or {})
        self._coveredReads = frozenset((prog.meta.get("read_coverage", {}) or {}).keys())
        # Instruction anchors and accesses are carried by the frame contract;
        # only generation and phi-edge data remains in the module metadata.
        contract = build_contract(prog)
        # The act plan is program-wide and loop-order invariant, like the contract above.
        self._plans = plan_program(prog)
        self._actionAnchors = {a.id: a.anchor for a in contract.actions.values()}
        self._actionAccesses = {}
        for access in contract.accesses:
            self._actionAccesses.setdefault(access.action, []).append(access)
        band = AnalysisManager().get(RegBandAnalysis(), prog)
        self._leaf = LeafEmitters(
            facts_from_writer(writer), reg_depth=_register_depth(prog, band))
        self._ctxMfma = self._leaf.buildMfmaContext(kernel, tPA, tPB)
        self._ctxRd = {"A": self._leaf.buildLdsReadContext(kernel, tPA),
                       "B": self._leaf.buildLdsReadContext(kernel, tPB)}
        self._tp = {"A": tPA, "B": tPB}
        # Microscaling tensors are ordinary operands here. Theta gives MXSA and
        # MXSB their own paths, so GIR emits their reads like A and B.
        for _parent in (tPA, tPB):
            _mx = _parent.get("MX")
            if _mx is not None:
                _tc = _mx["tensorChar"]
                self._tp[_tc] = _mx
                self._ctxRd[_tc] = self._leaf.buildMxScaleReadContext(kernel, _mx)
        # The sparsity metadata is the same kind of companion, and its LDS image is a data
        # tensor's, so it takes the data-tensor read builder rather than the scale one.
        _meta = tPA.get("tpsMetadata") or tPB.get("tpsMetadata")
        if _meta is not None:
            self._tp[_meta["tensorChar"]] = _meta
            self._ctxRd[_meta["tensorChar"]] = self._leaf.buildLdsReadContext(kernel, _meta)

    # Scaffold metadata consumed by the tags handed in for each stage.
    def emit_block(self, prog, phase, *, tpByOperand=None, internalPointerSwap=False,
                   kinds=None) -> Module:
        """Realize the finalized GIR block `phase` into a rocisa Module.

        `kinds` keeps only those act kinds, so one block can be emitted at two points in the
        scaffold -- the prologue's copies go where legacy issues its global prefetch, its
        register fill where legacy fills.  The acts keep their relative order either way.
        """
        tpByOperand = tpByOperand or self._tp
        w = self._leaf                      # reg_depth already set at construction (a GIR fact)
        out = Module("GIR %s body" % phase)
        self._relativeBasis = frame_contract_basis(
            prog, prog.blocks[phase])

        acts = list(self._plans[phase])
        if kinds is not None:
            acts = [a for a in acts if a.kind in kinds]
        cplan = plan_coverage(
            acts, lambda op: (prog.meta.get("read_coverage", {}) or {}).get(op),
            # A folded read axis makes a lone leader act a complete carrier
            # group because it carries the whole span.
            folded_of=lambda op: bool((prog.meta.get("read_fold", {}) or {}).get(op))
                              or bool((prog.meta.get("coverage_axes", {}) or {}).get(op)))
        for _v in cplan.violations:
            raise RuntimeError(
                "GIR %s: %s\n  theta's merge and the acts in this block disagree; the emitted "
                "instruction would write a register whose act lives elsewhere." % (phase, _v))

        for _i, act in enumerate(acts):
            # Every tag this act produces quotes the line `render_gir` prints for the node.
            self._actLine = (
                inst_line(act.source, self._relativeBasis)
                if getattr(act, "source", None)
                else act.kind
            )
            self._emit_loop_masks(out, act)
            before = len(out.flatitems())
            kind, at = act.kind, act.at
            if kind == "wmma":
                self._tag_act(out, phase, act)
                out.add(w.emitWmmaTile(self.kernel, self.tPA, self.tPB, self._ctxMfma,
                                       idx0=at["idx0"], idx1=at["idx1"], u=at["u"],
                                       bufA=at.get("bufA"), bufB=at.get("bufB"),
                                       bufMXA=at.get("bufMXA"), bufMXB=at.get("bufMXB"),
                                       unitA=at.get("unitA"), unitB=at.get("unitB"),
                                       unitMXA=(None if "MXSA" in self._coveredReads
                                                else at.get("unitMXA")),
                                       unitMXB=(None if "MXSB" in self._coveredReads
                                                else at.get("unitMXB")),
                                       baseA=self._reg_base("A", at.get("groupA"), at.get("bufA")),
                                       baseB=self._reg_base("B", at.get("groupB"), at.get("bufB")),
                                       baseMXA=self._reg_base(
                                           "MXSA", at.get("groupMXA"), at.get("bufMXA")),
                                       baseMXB=self._reg_base(
                                           "MXSB", at.get("groupMXB"), at.get("bufMXB")),
                                       slotMXA=self._slot_shape("MXSA"),
                                       slotMXB=self._slot_shape("MXSB"),
                                       girComment=self._actLine,
                                       **self._metadata_slot(at)))
            elif kind in FILL_OPS:
                tc = at["tc"]
                # `tile` is the WITHIN-REGION index and `tile_flat` the register index; they differ
                # only for a region-split operand, and passing one for both is the defect.
                self._tag_act(out, phase, act)
                _merge = cplan.decision(_i)
                out.add(w.emitLdsReadTile(self.kernel, self._tp[tc], self._ctxRd[tc],
                                          tileIdx=at["tile"], kIdx=at["k"],
                                          bufferIdx=at["reg_buf"],
                                          region=at.get("address_region", at.get("region", 0)),
                                          regTileIdx=at.get("tile_flat", at["tile"]),
                                          regUnitIdx=at.get("unit_index"),
                                          regBase=self._reg_base(tc, at.get("group"),
                                                                 at.get("reg_buf")),
                                          kFlat=at.get("k_flat", at["k"]),
                                          merge=_merge, gen=at.get("gen"),
                                          girComment=self._actLine))
            elif kind == "swap":
                # Both hops name a POINTER -- see `gir/nodes.read_pointer_unit` / `copy_unit`.
                who = at["operand"] if at["hop"] == "ds_load" else at["unit"]
                self._tag_act(out, phase, act)
                self._emit_swap(out, at["hop"], who, tpByOperand, internalPointerSwap,
                                advance_write=bool(at.get("advance_write")),
                                swap_parity=at.get("swap_parity"))
            elif kind == "gl2_prefetch":
                #: GIR chose the POINT, the MOVEMENT, and the tensor list.
                _listed = at.get("tensors", ())
                _tcs = None if _listed is None else set(_listed)
                _unit = tuple(at.get("unit") or ())
                _gl2tag = "gl2 %s depth=%s (cache warm, no consumer)" % (
                    self._who(_unit) if _unit else "all", at.get("depth"))
                _inc = self.hooks.gl2_increment(
                    self.kernel, self._tp["A"], self._tp["B"], _tcs)
                _issue = self.hooks.gl2_issue(
                    self.kernel, self._tp["A"], self._tp["B"], _tcs)
                self._append_tag(_inc, _gl2tag + " inc")
                self._append_tag(_issue, _gl2tag + " issue")
                out.add(_inc)
                out.add(_issue)
            elif kind == "gr_inc":
                self._tag_act(out, phase, act)
                self._emit_gr_inc(out, at["unit"], tpByOperand, at.get("chunks", 1),
                                  at.get("to_chunk"), phase=phase)
            elif kind == "tensor_load":
                self._tag_act(out, phase, act)
                self._emit_copy_masked(out, at, tpByOperand)
            elif kind == "desc_enable":
                self._emit_desc_enable(out, tuple(at["unit"]), at["member"],
                                       bool(at["enabled"]), tpByOperand)
            elif kind == "region_inc":
                self._emit_region_inc_act(out, phase, at, tpByOperand)
            elif kind == "guard_anchor":
                # The block's only content: an otherwise-empty block has nothing for an action to
                # ride on, so it gets no identity of its own. `_stamp_action` gives this kind
                # `Other` with no accesses -- enough to name the block, nothing a hazard reads.
                out.add(SSchedulingFence("GIR guard anchor"))
            self._stamp_action(out.flatitems()[before:], act)
        self._drop_mem_tokens(out)
        return out

    def _emit_loop_masks(self, out, act):
        """Emit a mask the plan marked on this act.

        The steady block's first copy and first increment carry the marks. The scaffold used to
        emit both from inside ``globalReadDo`` / ``globalReadIncrementAB``.
        """
        if act.at.get("prefetch_mask"):
            mask = Module("GIR prefetch silence")
            self.hooks.silence_mask(self.kernel, mask)
            if mask.count():
                out.add(mask)
        elif act.at.get("increment_mask"):
            mask = self.hooks.increment_mask(self.kernel, self.tPA, self.tPB)
            if mask is not None and mask.count():
                out.add(mask)

    #: A `global_load` names no LDS instruction, so it falls through to `Other`.
    _ACTION_KINDS = {"ds_load": GirActionKind.Ds, "tensor_load": GirActionKind.Tensor,
                     "wmma": GirActionKind.Wmma}

    @staticmethod
    def _drop_mem_tokens(code):
        """Strip the legacy LDS memory token; `setGirActionData` already names the storage."""
        for item in code.flatitems():
            setter = getattr(item, "setMemToken", None)
            if callable(setter):
                setter(None)

    def _stamp_action(self, items, act):
        """Attach this action's GIR facts to every physical realization of it.

        The id, its block anchor, its kind and what it touches are facts ABOUT THE INSTRUCTION,
        so they ride on it rather than in a contract table the consumer joins by id.
        """
        kind = self._ACTION_KINDS.get(act.kind, GirActionKind.Other)
        accesses = [
            {"is_write": access.is_write, "operand": access.operand, "ring": access.ring,
             "gen": access.gen, "gdelta": access.gdelta, "absolute": access.absolute,
             "cross_agent": access.cross_agent}
            for access in self._actionAccesses.get(act.action_id, ())]
        anchor = self._actionAnchors.get(act.action_id, act.action_id)
        for item in items:
            setter = getattr(item, "setGirActionData", None)
            if not callable(setter):
                continue
            setter(int(act.action_id), int(anchor), kind, accesses)

    def _reg_base(self, operand, group, slot):
        if operand not in self._regLayout or group is None or slot is None:
            return None
        return self._regLayout[operand]["slots"].get((int(group), int(slot)))

    def _metadata_slot(self, at) -> dict:
        """The swmmac metadata source's ring position, from whichever companion slot holds it.

        A scale and a sparsity index are the same thing to the dataflow -- a companion riding one
        matmul input -- so the plan seats both in the `MX` slot and names the occupant.  Only the
        name says which, and only one of the two can be present (no instruction carries both).
        """
        for side in ("A", "B"):
            if at.get("opMX" + side) != _METADATA:
                continue
            buf, group = at.get("bufMX" + side), at.get("groupMX" + side)
            return {"bufM": buf,
                    "unitM": (None if _METADATA in self._coveredReads
                              else at.get("unitMX" + side)),
                    "baseM": self._reg_base(_METADATA, group, buf),
                    "slotM": self._slot_shape(_METADATA)}
        return {}

    def _slot_shape(self, operand):
        """`(carriers a slot holds, registers one carrier is)`, or None when a slot is the walk."""
        entry = self._regLayout.get(operand) or {}
        if "units" not in entry:
            return None
        return int(entry["units"]), int(entry["unit_regs"])

    @staticmethod
    def _who(unit):
        """The act's subject for a comment: `A` for an operand, `A+B` for a fused movement.

        A fused movement's tag must NAME both members -- the whole point of the tag is that a reader
        of the `.s` can tell which acts GIR emitted and what each covers, and "copy A" over an
        instruction that also moves B is worse than no tag."""
        return "+".join(unit) if isinstance(unit, tuple) else unit

    def _append_tag(self, code, tag):
        """APPEND the act's dump line to each comment in `code`; `tag` is the fallback."""
        mark = gir_tag(getattr(self, "_actLine", "") or tag)
        for item in code.flatitems():
            c = getattr(item, "comment", None)
            if c is None:
                continue
            item.comment = "  ".join(part for part in (c, mark) if part)

    def _tag(self, out, phase, kind, detail):
        """Stamp a GIR act so a finding in the `.s` names the node that emitted it."""
        out.addComment0(gir_tag("%s %s %s" % (phase, kind, detail)))

    def _tag_act(self, out, phase, act):
        """Stamp an act with the GIR dump line of the node that produced it."""
        node = getattr(act, "source", None)
        out.addComment0(gir_tag("%s %s" % (
            phase,
            inst_line(node, self._relativeBasis)
            if node is not None
            else act.kind,
        )))

    def _fused_tp(self, unit, tpByOperand, what):
        """`(tP_even, tP_odd)` for a fused movement, after checking the scaffold can realize it.

        The scaffold's fused form is ONE aliased descriptor: `tdm{tcA}Group0` serves both operands,
        each wave's copy of those SGPRs addressing its own, and wave parity selecting which
        (`KernelWriterAssembly.isTdmWaveSeparated`).

        GROUP ORDER, which is PARITY order — not ownership.  A caller that programs the descriptor
        wants `_ownerTp`; the two coincide on every row but `paired`, whose second set is
        `(MXSB, B)`.
        """
        members = tuple(unit)
        # The sets the scaffold aliases, READ FROM THE ONE TABLE (`Components/TDMFuse.py`) theta reads
        pairs = [tuple(g) for g in tdmFusedGroups(self.kernel)]
        if members not in pairs or not self.hooks.wave_separated(self.kernel):
            raise NotImplementedError(
                f"GIR emitted a fused {what} for movement {members} "
                f"(isTdmWaveSeparated={self.hooks.wave_separated(self.kernel)}).  The scaffold "
                f"aliases one descriptor per PAIR at NumWaves>1, and this kernel's pairs are "
                f"{pairs}.  A group outside them (a `paired` MX/data cross, or any fuse at single "
                f"wave) has no emitter; see task.")
        # From `tpByOperand`, not `self._tp`: the fork may hand in a different map (MX/meta), and
        # reading the constructor's copy would ignore it for fused movements only -- a discrepancy
        missing = [m for m in members if tpByOperand.get(m) is None]
        if missing:
            raise NotImplementedError(
                f"fused {what} for {members} but no tensor parameters for {missing}")
        return tpByOperand[members[0]], tpByOperand[members[1]]

    def _ownerTp(self, unit, tpByOperand, fallback):
        """The tP of the member whose SGPRs the set physically is — the only one that may issue.

        `globalReadDo` refuses a load from a member that aliases someone else's descriptor, so a
        copy handed the wrong member emits NOTHING and the set is silently never loaded.
        """
        return tpByOperand.get(tdmSetOwner(self.kernel, unit[0]), fallback)

    def _wave_separated_group(self, member):
        """Return the multi-member fused descriptor group carrying `member`, or None."""
        if not self.hooks.wave_separated(self.kernel):
            return None
        for group in tdmFusedGroups(self.kernel):
            members = tuple(group)
            if len(members) > 1 and member in members:
                return members
        return None

    def _emit_swap(self, out, hop, who, tpByOperand, internalPointerSwap, advance_write=False,
                   swap_parity=None):
        """Realize ONE buffer-pointer swap via the scaffold's primitive.

        `who` is the POINTER, so a grouped read swap rotates it ONCE and rebuilds each member's
        address from it, in the order the model named them.
        """
        if hop == "ds_load":
            members = [m for m in who if tpByOperand.get(m) is not None]
            if not members:
                return
            code = Module("GIR read swap %s" % self._who(who))
            for index, member in enumerate(members):
                code.add(self.hooks.read_swap(
                    self.kernel, internalPointerSwap, tpByOperand[member],
                    advanceSharedInc=(index == 0),
                    swap_parity=swap_parity))
        elif len(who) > 1:
            tP, _peer = self._fused_tp(who, tpByOperand, "descriptor swap")
            code = self.hooks.tdm_swap(self.kernel, self._ownerTp(who, tpByOperand, tP),
                                       advanceSharedInc=advance_write)
        else:
            tP = tpByOperand.get(who[0])
            if tP is None:
                return
            if self._wave_separated_group(who[0]) is not None:
                tP = self._ownerTp(who, tpByOperand, tP)
            code = self.hooks.tdm_swap(self.kernel, tP, advanceSharedInc=advance_write)
        if code is not None and code.count():
            self._append_tag(code, "swap %s %s-hop" % (self._who(who), hop))
            out.add(code)

    def _emit_gr_inc(self, out, unit, tpByOperand, chunks=1, to_chunk=None,
                     phase=None):
        """Realize ONE global-read increment for a fused movement, via `writer.tdmIncrementGir`
        (s_add tdm+=inc, with the StaggerU WrapU cselect).  GIR OWNS the placement (a gr_increment
        Mark from the dataflow); the magnitude is L3's.

        `chunks` is how many summation chunks GIR's dataflow says the address must advance here.
        """
        if chunks != 1:
            raise NotImplementedError(
                f"gr_increment for {self._who(unit)!r} advances {chunks} summation chunks, but "
                f"tdmIncrementGir emits exactly one DepthU stride; a multi-chunk advance needs a "
                f"scaled increment on the scaffold side.")
        if len(unit) > 1:
            tP, tPFused = self._fused_tp(unit, tpByOperand, "global-read increment")
        else:
            ws_group = self._wave_separated_group(unit[0])
            if ws_group is not None:
                tP, tPFused = self._fused_tp(ws_group, tpByOperand, "global-read increment")
            else:
                tP, tPFused = tpByOperand.get(unit[0]), None
                if tP is None:
                    return
        # `prefetchIndex` shifts the StaggerU WRAP COMPARE: `tdmIncrementAB` adds it to the loop
        # counter before deciding whether this increment is the one that must wrap the staggered
        pfi = self._wrap_lead(to_chunk, self._M) if to_chunk is not None else 0
        # `tdmIncrementGir`, not `tdmIncrementAB`: the GIR path owns the wrap decision, and the
        # shared function reconstructs it from PGR + phase.  Same emitted instructions today.
        code = self.hooks.tdm_increment(self.kernel, tP, wrapLead=pfi, tPFused=tPFused)
        if code is not None and code.count():
            self._append_tag(code, "gr_inc %s ->chunk%s pf=%d"
                                   % (self._who(unit), to_chunk, pfi))
            out.add(code)

    _STAGGER_PF_CONST = 2

    @classmethod
    def _wrap_lead(cls, to_chunk, M):
        """The shift that puts the wrap compare in the frame THIS advance runs in."""
        return cls._STAGGER_PF_CONST - min(to_chunk, M + 1)

    def _emit_region_inc_act(self, out, phase, at, tpByOperand):
        """Step the TDM descriptor one storage region, in the direction GIR chose."""
        self._tag(out, phase, "region_inc", "%s descriptor region %s->%s"
                  % (self._who(at["unit"]), at.get("from_region"), at.get("to_region")))
        # L3 DOES NOT GAIN THE 2-D CAPABILITY: GIR carries a per-axis step vector, and a step
        # moving SEVERAL region axes at once has no realization here.
        axis_steps = at.get("axis_steps") or {}
        if len(axis_steps) > 1:
            raise NotImplementedError(
                "region_increment for %s moves several region axes at once (%s): the TDM "
                "descriptor walks one axis per step, so a grid step needs one add per "
                "non-zero axis with its own stride.  GIR expresses it; L3 does not "
                "implement it.  TDMSplitA/B in {0,1,2} cannot produce this shape."
                % (self._who(at["unit"]), axis_steps))
        self._emit_region_inc(out, at["unit"], tpByOperand, int(at["steps"]))

    def _emit_copy_masked(self, out, at, tpByOperand):
        """The copy, with the descriptor group's non-members nulled across it.

        A SOLO movement still issues on the SHARED wave-separated descriptor, so a member this
        movement does not carry would move too unless it is nulled for the span of the load.
        Under RAP reuse (`rapSkipsResidentLoads`), `setupNewTile` (`rapNullResidentTdmDescriptor`)
        already permanently nulled the resident operand's waves for the entire reuse copy, so
        bracketing each load would be redundant and would re-enable the descriptor after
        `graPrefetchSilenceMask` zeroes it on small-K problems.
        """
        unit = tuple(at["unit"])
        skips = self.hooks.rap_skips_resident
        absent = tuple(
            member for member in (at.get("absent") or ())
            if not (skips is not None and skips(self.kernel, member))
        )
        for member in absent:
            self._emit_desc_enable(out, unit, member, False, tpByOperand)
        self._emit_copy(out, at["unit"], at.get("gen", 0), tpByOperand,
                        regions=at.get("regions", 1), region=at.get("region"))
        for member in absent:
            self._emit_desc_enable(out, unit, member, True, tpByOperand)

    def _emit_desc_enable(self, out, unit, member, enabled, tpByOperand):
        """Null (count=0) or restore the descriptor for the waves carrying `member`."""
        tP = tpByOperand.get(member)
        if tP is None:
            return
        code = self.hooks.descriptor_enable(self.kernel, tP, enabled)
        if code is not None and code.count():
            self._append_tag(code, "desc_%s %s in %s"
                             % ("enable" if enabled else "null", member, self._who(unit)))
            out.add(code)

    def _walkTp(self, unit, tpByOperand, fallback):
        """The tP of the member that owns the region walk; a shorter member shares the descriptor
 but not its stride or its per-region load."""
        per = self._memberRegions.get(tuple(unit), {})
        if per and len(set(per.values())) > 1:
            return tpByOperand.get(max(per, key=lambda m: per[m]), fallback)
        return fallback

    def _emit_region_inc(self, out, unit, tpByOperand, steps):
        """Realize a descriptor walk of `steps` storage regions, via `tdmRegionIncrementGir`."""
        if len(unit) > 1:
            tP, _peer = self._fused_tp(unit, tpByOperand, "region_inc")
            # The walk belongs to the member that HAS the regions; a shorter member shares the
            # descriptor but not the stride.  Equal counts fall back to the set's owner.
            tP = self._walkTp(unit, tpByOperand, self._ownerTp(unit, tpByOperand, tP))
        else:
            tP = tpByOperand.get(unit[0])
            if tP is None:
                return
            if self._wave_separated_group(unit[0]) is not None:
                tP = self._ownerTp(unit, tpByOperand, tP)
        back = steps < 0
        for _ in range(abs(steps)):
            code = self.hooks.region_increment(self.kernel, tP, back=back)
            if code is not None and code.count():
                self._append_tag(code, "region_inc %s %s"
                                 % (self._who(unit), "back" if back else "fwd"))
                out.add(code)

    def _emit_copy(self, out, unit, gen, tpByOperand, regions=1, region=None):
        """Realize ONE global->shared movement, for the buffer generation GIR's Move names.

        One call per Move -- so the prologue's M peel fills each emit, which a single pre-built
        module per operand could not do.  Everything else about the load (addressing, vector width,
        DTL/DTV variants) stays in the scaffold's `globalReadDo`, reached through the leaf.
        """
        if len(unit) > 1:
            tP, _peer = self._fused_tp(unit, tpByOperand, "tensor_load")
            tP = self._walkTp(unit, tpByOperand, self._ownerTp(unit, tpByOperand, tP))
        else:
            tP = tpByOperand.get(unit[0])
            if tP is None:
                return
            if self._wave_separated_group(unit[0]) is not None:
                tP = self._ownerTp(unit, tpByOperand, tP)
        if regions > 1 and region is None:
            raise NotImplementedError(
                f"copy of {self._who(unit)!r} is split into {regions} storage regions but its "
                f"coordinate names NO region axis, so the walk cannot be derived. The"
                f"region count and the coordinate enumeration disagree; check that the axis "
                f"survived `translate._keep` and `aRegions`/`bRegions` (both gate on extent > 1) "
                f"while `Operand.split` still reports {regions}.")
        code = self._leaf.emitCopyTile(self.kernel, tP, bufIdx=int(gen), regions=regions,
                                       region=int(region or 0))
        if code is not None and code.count():
            self._append_tag(code, "copy %s gen=%s" % (self._who(unit), gen))
            out.add(code)

