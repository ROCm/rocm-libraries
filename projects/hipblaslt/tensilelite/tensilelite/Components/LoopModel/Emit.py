# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Emit the LoopModel prologue, steady body, and drain stages."""

from rocisa.code import Label, Module
from rocisa.container import sgpr
from rocisa.instruction import SCBranchSCC0, SCmpEQU32, SSchedulingFence

from ...Lowering.gir.nodes import (
    BlockRoleKind, block_for_role, blocks_for_role, prefetch_guard)
from ...Lowering.gir_to_rocisa import GirToRocisa

from .Program import loopModelGirProgram


def _lookup_emitter_cache(writer, prog, tPA, tPB):
  cache = getattr(writer, "_loopModelEmitterCache", None)
  if (cache and cache[0] is prog and cache[1] == prog.version
      and cache[2] is tPA and cache[3] is tPB):
    return cache[4]
  return None


def _store_emitter_cache(writer, cache):
  writer._loopModelEmitterCache = cache


def _girEmitter(writer, kernel, tPA, tPB, prog):
  """The ONE emitter for this program, as its docstring says it is built to be.

  Construction settles the frame contract, the act plan and the leaf contexts -- all facts of
  the finalized program, so a per-stage rebuild re-derives them for every stage.
  KernelWriter stores the cache.
  """
  cached = _lookup_emitter_cache(writer, prog, tPA, tPB)
  if cached is not None:
    return cached
  emitter = GirToRocisa(writer, kernel, tPA, tPB, prog)
  _store_emitter_cache(writer, (prog, prog.version, tPA, tPB, emitter))
  return emitter


def girEmitStage(writer, kernel, tPA, tPB, phase, *, internalPointerSwap=False, kinds=None):
  """Emit one GIR stage from the cached program."""
  prog = loopModelGirProgram(writer, kernel)
  return _girEmitter(writer, kernel, tPA, tPB, prog).emit_block(
      prog, phase, internalPointerSwap=internalPointerSwap, kinds=kinds)


def loopModelSteadyBlocks(writer, kernel) -> list:
  """GIR's steady chain for this kernel, in program order."""
  prog = loopModelGirProgram(writer, kernel)
  if loopModelHasRap(writer, kernel):
    prefix = "reuse_k" if writer.states.rapDropResidentLoads else "fill_k"
    sections = [
        block for block in blocks_for_role(prog, BlockRoleKind.RAP_SECTION)
        if block.label.startswith(prefix)
    ]
    sections.sort(key=lambda block: int(block.block_role.index))
    return [block.label for block in sections]
  return [
      block.label
      for block in blocks_for_role(prog, BlockRoleKind.STEADY_COPY)
  ]


def _rolePhase(writer, kernel, kind, index=0) -> str:
  """Resolve one scaffold stage from GIR's structural role."""
  return block_for_role(
      loopModelGirProgram(writer, kernel),
      kind,
      index,
  ).label


def _hasRole(writer, kernel, kind) -> bool:
  """True when the cached GIR program has at least one block with `kind`."""
  return bool(blocks_for_role(loopModelGirProgram(writer, kernel), kind))


def loopModelHasPap(writer, kernel) -> bool:
  """True when GIR lowered a PrefetchAcrossPersistent (NestedPapShape) pipeline."""
  return _hasRole(writer, kernel, BlockRoleKind.PAP_COLD_LOAD)


def loopModelHasRap(writer, kernel) -> bool:
  """True when GIR lowered a ReuseAcrossPersistent (RapLoopShape) pipeline."""
  return _hasRole(writer, kernel, BlockRoleKind.RAP_REUSE_GUARD)


def _activeRolePhase(writer, kernel, kind, suffix) -> str:
  """Resolve the active block for `kind` (fill vs reuse copy under RAP)."""
  if loopModelHasRap(writer, kernel):
    prefix = "reuse" if writer.states.rapDropResidentLoads else "fill"
    target = f"{prefix}_{suffix}"
    prog = loopModelGirProgram(writer, kernel)
    if target in prog.blocks:
      return target
  return _rolePhase(writer, kernel, kind)


def _activeProloguePhase(writer, kernel) -> str:
  """Resolve the active PROLOGUE block (fill vs reuse copy under RAP)."""
  return _activeRolePhase(writer, kernel, BlockRoleKind.PROLOGUE, "prologue")


def _roleCount(writer, kernel, kind) -> int:
  """Number encoded by the unique structural role."""
  return int(block_for_role(
      loopModelGirProgram(writer, kernel),
      kind,
  ).block_role.count)


def loopModelSteadyPhase(writer, kernel, loopCopy) -> str:
  """The chain block this unrolled copy emits.

  ONE block serves every scaffold copy: the copies then differ only in scaffold-owned state,
  which is what ExpandPointerSwap's pair has always done.  A longer chain is GIR's own unroll --
  the copies hold different buffers -- so there the copy index selects the block.
  """
  chain = loopModelSteadyBlocks(writer, kernel)
  if len(chain) <= 1:
    if not chain:
      raise RuntimeError("UseLoopModel: GIR has no STEADY_COPY block")
    return chain[0]
  if not 0 <= int(loopCopy) < len(chain):
    raise RuntimeError(
        "UseLoopModel: unrolled loop copy %s has no GIR steady block -- the chain is %r.  The "
        "scaffold copy count must match LoopIR's derived steady ring period."
        % (loopCopy, chain))
  return chain[int(loopCopy)]


def _prologueEntryGuard(writer, kernel, tensorParametersA, tensorParametersB, module, guard):
  """The second skipPGR diamond, placed on the edge into the loop body itself.

  Same ladder as the first -- fall-through arm, a branch over the taken one, the taken label, the
  taken arm -- except the branch goes to the loop body, so the taken block falls into it. That is
  the whole point: the body gets two predecessors, and the one a single trip alone reaches is
  somewhere its drain can sit without the every-trip path paying for it. Both arms carry only
  their anchor, so the only instructions are the branch pair.
  """
  if not guard.get("skip_entry") or not guard.get("entry"):
    return
  module.add(writer.openPrefetchGlobalReadEntryGuard(kernel, guard["gen"]))
  module.add(girEmitStage(
      writer, kernel, tensorParametersA, tensorParametersB, guard["entry"]))
  module.add(writer.closePrefetchGlobalReadEntryGuard(kernel, 0))
  module.add(girEmitStage(
      writer, kernel, tensorParametersA, tensorParametersB, guard["skip_entry"]))
  module.add(writer.closePrefetchGlobalReadEntryGuard(kernel, 1))


def _prologueGuardLadder(writer, kernel, tensorParametersA, tensorParametersB, module,
                        open_prefetch, close_prefetch, prologue_label=None):
  """The single-trip skipPGR ladder; it brackets the COPIES, so it follows them to their site.

  ``open_prefetch`` and ``close_prefetch`` are the writer's bracket calls. This function
  places the GIR stages; it does not look up the writer methods.
  """
  prog = loopModelGirProgram(writer, kernel)
  guard = prefetch_guard(prog, prologue_label=prologue_label)
  if not guard:
    return
  peel_depth = (
      int(prog.blocks[prologue_label].block_role.count)
      if prologue_label is not None
      else _roleCount(writer, kernel, BlockRoleKind.PROLOGUE)
  )
  module.add(open_prefetch(
      kernel, tensorParametersA, tensorParametersB, guard["gen"]))
  module.add(girEmitStage(
      writer, kernel, tensorParametersA, tensorParametersB, guard["block"]))
  for idxPgr in range(0, peel_depth + 1):
    module.add(close_prefetch(
        kernel, tensorParametersA, tensorParametersB, idxPgr))
    if idxPgr == 1 and guard.get("skip"):
      module.add(girEmitStage(
          writer, kernel, tensorParametersA, tensorParametersB, guard["skip"]))
  module.add(girEmitStage(
      writer, kernel, tensorParametersA, tensorParametersB, guard["join"]))
  _prologueEntryGuard(writer, kernel, tensorParametersA, tensorParametersB, module, guard)


#: The PROLOGUE block is emitted at two scaffold sites, as the legacy prologue is: the global
#: loads and the descriptor steps between them in `setupNewTile`, the register fill after the
#: shadow init.  Every other act kind belongs to the second site.
_FIRST_LOAD_KINDS = frozenset({"tensor_load", "desc_enable", "region_inc", "gr_inc", "swap"})
_PROLOGUE_FILL_KINDS = frozenset({"ds_load", "global_load", "gl2_prefetch", "guard_anchor", "wmma"})


def loopModelFirstLoad(writer, kernel, tensorParametersA, tensorParametersB):
  """The first load set -- chunk 0 of every operand -- at the end of `setupNewTile`.

  The shadow init that follows runs while these loads are in flight.  `loopModelPrologue`
  emits the rest of the prologue.  Without a shadow init no label separates the two sites, and
  the scheduler would move one operand's reads, and the wait they need, ahead of the next
  operand's load; the fence keeps the set back to back.

  When PAP is active (`PAP_COLD_LOAD` exists), only the cold chunk-0 `tensor_load`s sit inside
  the `usePrimedSkip` branch; the descriptor advance and bank swap live in `TILE_SETUP` and are
  emitted by `loopModelTileSetup` after `SK_PrefetchPrimedMerge` so primed tiles run them too.
  """
  module = Module("LoopModel first load")
  if loopModelHasRap(writer, kernel) and not writer.states.rapDropResidentLoads:
    # Never-taken CFG edge into RAP_IterN inside the loopWithPrefetch scope
    # before any fill-copy LDS access: PersistentLoopClose enters RAP_IterN
    # indirectly via s_setpc_b64 after draining LDS and barriering, so placing
    # the synthetic reachability edge at the end of the fill copy makes GIR
    # fence analysis see un-fenced fill LDS ops reaching the reuse prologue
    # and inject redundant barriers into every reuse tile.
    iterNLabel = Label("RAP_IterN", "")
    module.add(SCmpEQU32(src0=sgpr(0), src1=sgpr(0),
                         comment="RAP: always true; keeps a clean CFG edge into iterN"))
    module.add(SCBranchSCC0(labelName=iterNLabel.getLabelName(),
                            comment="RAP: never taken; reaches iterN with no prior LDS ops"))
  if loopModelHasPap(writer, kernel):
    module.add(girEmitStage(
        writer, kernel, tensorParametersA, tensorParametersB,
        _activeRolePhase(writer, kernel, BlockRoleKind.PAP_COLD_LOAD, "pap_cold_load")))
  else:
    module.add(girEmitStage(
        writer, kernel, tensorParametersA, tensorParametersB,
        _activeProloguePhase(writer, kernel), kinds=_FIRST_LOAD_KINDS))
    if not writer.states.doShadowInit:
      module.add(SSchedulingFence("LoopModel first load set"))
  return module


def loopModelTileSetup(writer, kernel, tensorParametersA, tensorParametersB):
  """Per-tile post-merge setup for PAP (`gr_inc` / `swap` for chunk 0).

  Emitted after `SK_PrefetchPrimedMerge` so both cold (tile 0) and primed (tile p > 0)
  entries advance the TDM descriptor and LDS bank past chunk 0 identically.
  """
  module = Module("LoopModel PAP tile setup")
  if not loopModelHasPap(writer, kernel):
    return module
  module.add(girEmitStage(
      writer, kernel, tensorParametersA, tensorParametersB,
      _activeRolePhase(writer, kernel, BlockRoleKind.TILE_SETUP, "setup")))
  if not writer.states.doShadowInit:
    module.add(SSchedulingFence("LoopModel PAP tile setup"))
  return module


def loopModelPapGuard(writer, kernel, tensorParametersA, tensorParametersB):
  """Pre-prefetch actions on `PAP_GUARD` (e.g. tail-handoff `gr_inc` for PGR=1)."""
  module = Module("LoopModel PAP guard")
  if not _hasRole(writer, kernel, BlockRoleKind.PAP_GUARD):
    return module
  module.add(girEmitStage(
      writer, kernel, tensorParametersA, tensorParametersB,
      _activeRolePhase(writer, kernel, BlockRoleKind.PAP_GUARD, "pap_guard")))
  return module


def loopModelPapPrefetch(writer, kernel, tensorParametersA, tensorParametersB):
  """Emit the PAP next-tile chunk-0 `tensor_load` block inside `setupPrefetchAcrossPersistentLoads`."""
  module = Module("LoopModel PAP prefetch")
  module.add(girEmitStage(
      writer, kernel, tensorParametersA, tensorParametersB,
      _activeRolePhase(writer, kernel, BlockRoleKind.PAP_PREFETCH, "pap_prefetch")))
  return module


def loopModelPrologue(writer, kernel, tensorParametersA, tensorParametersB, module, pack, packPre,
                      open_prefetch, close_prefetch, num_iters_plr):
  """Emit the prologue past its first load set, which `loopModelFirstLoad` already issued.

  ``num_iters_plr`` is the writer's prefetch-local-read iteration count. This
  function does not read it off the writer.
  """
  # Keep empty pack modules for the steady loop; the drain no longer consumes
  # localReadDo's offset state.
  for plrIdx in range(0, num_iters_plr):
    packPre[plrIdx] = Module()
    pack[plrIdx] = Module()
  prologue_phase = _activeProloguePhase(writer, kernel)
  module.add(girEmitStage(
      writer, kernel, tensorParametersA, tensorParametersB,
      prologue_phase, kinds=_PROLOGUE_FILL_KINDS))
  _prologueGuardLadder(writer, kernel, tensorParametersA, tensorParametersB, module,
                       open_prefetch, close_prefetch,
                       prologue_label=(prologue_phase if loopModelHasRap(writer, kernel) else None))


def loopModelSteadyIter(writer, kernel, tensorParametersA, tensorParametersB, module,
                        LoopModelScaffold, u, waitLWCode, syncCode, loopCopy=0,
                        perIterLocalWrite=None):
  """One steady substep.

  The walker unrolls the whole inner loop, so the order-independent scaffold accumulates across
  u and is emitted once, after the unroll, at the last substep.  `loopCopy` selects this copy's
  block in GIR's steady chain: with one copy that is the only block, and nothing changes.
  """
  LoopModelScaffold.add(waitLWCode)
  LoopModelScaffold.add(syncCode)
  if perIterLocalWrite is not None and perIterLocalWrite.count():
    LoopModelScaffold.add(perIterLocalWrite)
  if u == kernel["LoopIters"] - 1:
    # Copies, swaps, and GR increments are GIR leaves, just like reads and
    # WMMA operations.
    module.add(girEmitStage(
        writer, kernel, tensorParametersA, tensorParametersB,
        loopModelSteadyPhase(writer, kernel, loopCopy),
        internalPointerSwap=kernel["ExpandPointerSwap"]))
    module.add(LoopModelScaffold)


def loopModelDrainIter(writer, kernel, tensorParametersA, tensorParametersB, module,
                       LoopModelDrainScaffold, u, waitLWCode, syncCode, remainPgr,
                       perIterLocalWrite=None):
  """Emit one drain substep."""
  drains = blocks_for_role(
      loopModelGirProgram(writer, kernel), BlockRoleKind.DRAIN)
  _lmDrainStep = len(drains) - 1 - int(remainPgr)
  if not 0 <= _lmDrainStep < len(drains):
    raise RuntimeError(
        "UseLoopModel: drain scaffold step %s has no GIR DRAIN role "
        "(remainPgr=%s, drains=%d)"
        % (_lmDrainStep, remainPgr, len(drains)))
  LoopModelDrainScaffold.add(waitLWCode)
  LoopModelDrainScaffold.add(syncCode)
  # The drain block already carries the copies issued by the peel.
  if perIterLocalWrite is not None and perIterLocalWrite.count():
    LoopModelDrainScaffold.add(perIterLocalWrite)
  if u == kernel["LoopIters"] - 1:
    # GIR places the swap and global-read increment for the drain.
    module.add(girEmitStage(
        writer, kernel, tensorParametersA, tensorParametersB,
        _rolePhase(writer, kernel, BlockRoleKind.DRAIN, _lmDrainStep),
        internalPointerSwap=False))
    module.add(LoopModelDrainScaffold)
