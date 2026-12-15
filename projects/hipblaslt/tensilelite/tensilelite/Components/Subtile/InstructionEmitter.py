# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Instruction emitter for LogicalScheduler.

Converts the logical schedule (EmittedModule chains) into concrete GPU
instructions by dispatching each opType to its emit method.
"""

from __future__ import annotations

from .Kernel import emitMfmaInstruction
from .SubtileGREmit import (
    emitSingleBufferLoad, globalReadPtrUpdates, globalReadLDSBufferSwap,
)
from .SubtileLREmit import (
    emitSingleDsRead, localReadLDSBufferSwap,
)
from .SubtileScaleEmit import (
    globalReadDoScaleSubtile, globalReadScalePtrUpdates,
    SCALE_SUBTILES_PER_GROUP,
)
from rocisa.code import Module
from rocisa.instruction import (
    SWaitCnt, SBarrier, DSLoadB32, SBitcmp1B32, SCmpEQU32, SCmpLeU32,
    SCBranchSCC0, SCBranchSCC1, SMovB32, SNop, VAddU32, VAndB32, VCmpGEI32, VCmpGTI32, VCmpLeI32,
    VCmpLtI32, VCndMaskB32, VLShiftLeftB32, VLShiftRightB32, VMovB32, VPermB32, VSubI32,
    LocalReadInstruction,
)
from rocisa.instruction import SWaitTensorcnt
from rocisa.container import vgpr, sgpr, DSModifiers, ContinuousRegister
from rocisa.code import Label


class SWaitCntEx(SWaitCnt):
    """SWaitCnt with adjustVmcnt flag for the instruction scheduler post-pass.

    isWaitGr is a typed marker the instruction scheduler uses to identify the
    wait_gr SWaitCnt (instead of substring-matching the instruction comment).
    """
    def __init__(self, adjustVmcnt=True, isWaitGr=True, **kwargs):
        super().__init__(**kwargs)
        self._adjustVmcnt = adjustVmcnt
        self._isWaitGr = isWaitGr

    @property
    def adjustVmcnt(self):
        return self._adjustVmcnt

    @property
    def isWaitGr(self):
        return self._isWaitGr

    def __deepcopy__(self, memo):
        return SWaitCntEx(
            adjustVmcnt=self._adjustVmcnt,
            isWaitGr=self._isWaitGr,
            vlcnt=self.vlcnt, vscnt=self.vscnt,
            dscnt=self.dscnt, kmcnt=self.kmcnt,
            comment=self.comment)


def _zigzag_order(rows, cols):
    """Return (row, col) pairs in boustrophedon (zigzag/snake) order.

    Even rows traverse left-to-right, odd rows right-to-left.
    Row transitions share the column coordinate with the last element
    of the previous row, so every consecutive pair shares exactly one
    coordinate -- guaranteeing a VGPR source-cache hit at every step.
    """
    result = []
    for r in range(rows):
        if r % 2 == 0:
            for c in range(cols):
                result.append((r, c))
        else:
            for c in range(cols - 1, -1, -1):
                result.append((r, c))
    return result

def mfmaTilePairs(aTiles, bTiles, zigzag=False):
    """(A tile, B tile) of each MFMA one partition issues, in issue order.

    ``zigzag`` (WMMA source cache) traverses the AxB tile grid in snake
    order so every consecutive pair shares exactly one operand (A or B),
    guaranteeing a VGPR source-cache hit at every step.  It always sweeps
    along the longer tile dimension for maximum reuse.
    """
    if zigzag and len(aTiles) > 1 and len(bTiles) > 1:
        if len(aTiles) >= len(bTiles):
            return [(aTiles[c], bTiles[r])
                    for r, c in _zigzag_order(len(bTiles), len(aTiles))]
        return [(aTiles[r], bTiles[c])
                for r, c in _zigzag_order(len(aTiles), len(bTiles))]
    return [(a, b) for a in aTiles for b in bTiles]


class InstructionEmitter:
    """Emits GPU instructions for each opType in the LogicalScheduler output.

    VGPR tile indexing uses placement-level tile maps (tileId → vgprTileId)
    set by assign_vgpr_tiles(). Per-tensor VGPR tile lists are indexed by
    vgprTileId. All tensors (A, B, SA, SB) use the same tile-map approach.
    """

    def __init__(self, writer, kernel, config,
                 tileInfoA, tileInfoB, dtileInfo,
                 vgprTilesA, vgprTilesB,
                 scaleTileInfoA=None, scaleTileInfoB=None,
                 vgprTilesSA=None, vgprTilesSB=None,
                 tensorParametersA=None, tensorParametersB=None):
        self.writer = writer
        self.kernel = kernel
        self.config = config
        self.tileInfoA = tileInfoA
        self.tileInfoB = tileInfoB
        self.dtileInfo = dtileInfo
        self.vgprTilesA = vgprTilesA
        self.vgprTilesB = vgprTilesB
        self.vgprTilesSA = vgprTilesSA or []
        self.vgprTilesSB = vgprTilesSB or []
        self.tensorParametersMap = {}
        if tensorParametersA is not None:
            self.tensorParametersMap['A'] = tensorParametersA
        if tensorParametersB is not None:
            self.tensorParametersMap['B'] = tensorParametersB

        # Derived state
        self.hasScale = scaleTileInfoA is not None and scaleTileInfoB is not None
        # Scale tensors of an odd per-wave tile count, read as one aligned
        # dword per tile pair ("perm" and "modtile"; the two follow the same
        # operand rule: a "modtile" pair part is even by construction and its
        # mod tile is fixed up to byte 0).
        self._scaleModTensors = tuple(config.scaleModTensors)
        self._scaleGroupReadTensors = tuple(config.scaleGroupReadTensors)
        self.tileInfoMap = {'A': tileInfoA, 'B': tileInfoB}
        if self.hasScale:
            self.tileInfoMap['SA'] = scaleTileInfoA
            self.tileInfoMap['SB'] = scaleTileInfoB

        # Per-uid K-window: numSubIterK / numUnroll[t].  Single-DU configs
        # (numUnroll=1) span the full numSubIterK range; multi-DU slices it.
        self._per_uid_k = {
            t: config.numSubIterK // config.numUnroll.get(t, 1)
            for t in ('A', 'B')
        }
        if self.hasScale:
            self._per_uid_k['SA'] = config.numSubIterK // config.numUnroll.get('SA', 1)
            self._per_uid_k['SB'] = config.numSubIterK // config.numUnroll.get('SB', 1)

        # Dispatch table — unroll_iter is passed for mfma/lr
        self._dispatch = {
            'mfma':         lambda em, ui: self.emit_mfma(em.source, ui),
            'lr':           lambda em, ui: self.emit_lr(em.source, ui, em),
            'gr':           lambda em, ui: self.emit_gr(em.source, ui, em),
            'wait_gr':      lambda em, ui: self.emit_wait_gr(em.source, ui),
            'wait_lr':      lambda em, ui: self.emit_wait_lr(),
            'sync':         lambda em, ui: self.emit_sync(),
            'lr_inc':       lambda em, ui: self.emit_lr_inc(em.source, ui),
            'gr_inc':       lambda em, ui: self.emit_gr_inc(em.source, ui),
            'skip':         lambda em, ui: self.emit_skip(em.source),
            'mask_k':       lambda em, ui: self.emit_mask_k(em.source),
            'inline':       lambda em, ui: self.emit_inline(em.source),
            'scale_fix':    lambda em, ui: self.emit_scale_fix(em.source, ui),
            'gl2_prefetch':     lambda em, ui: self.emit_gl2_prefetch(),
            'gl2_prefetch_inc': lambda em, ui: self.emit_gl2_prefetch_inc(),
        }

        # Sentinel for the long-lived per-lane diff vgpr. Set by
        # emit_mask_k_init, consumed by every emit_mask_k call in the tail body.
        self._tail_vDiff = None

    def _first_consumer_rank(self, placement, tile_id):
        """Return an LR or GR atom's next MFMA-use ordinal.

        Partition-prefetch local reads execute after the current partition's
        MFMA block.  Rank their destination tile by scanning the configured
        partition traversal from that point.  A rank is relative to the end of
        the producer partition, so it is comparable for every LR in the same
        scheduling cell without baking in a macrotile, tile id, or partition
        count.

        The current partition-prefetch implementation requires numSubIterK=1,
        which makes a partition the scheduling cell.  Return None outside that
        path so unrelated kernels keep their issue order.
        """
        cfg = self.config
        if not getattr(cfg, "prefetchNextPartition", False) \
                or cfg.numSubIterK != 1:
            return None

        tensor = placement.tensor
        if tensor not in ("A", "B", "SA", "SB"):
            return None
        gran = {
            "A": cfg.lrA, "B": cfg.lrB,
            "SA": cfg.lrSA, "SB": cfg.lrSB,
        }[tensor]
        if gran is None:
            return None

        target_epoch = placement.mtIteration
        rank = 0
        num_partitions = cfg.numPartitions
        has_wmma_source_cache = self.writer.states.asmCaps.get(
            "HasWMMA_V3", False)

        # LR prefetch normally targets the next partition or next MT. PGR2
        # requests may target two MTs ahead, so scan as many complete
        # partition traversals as the semantic target epoch requires.
        max_steps = max(
            num_partitions,
            (max(0, target_epoch) + 1) * num_partitions,
        )
        for step in range(1, max_steps + 1):
            linear_partition = placement.partition + step
            epoch = linear_partition // num_partitions
            pi = linear_partition % num_partitions
            pm, pn = cfg.partition_coords(pi)
            a_tiles = list(range(cfg._prefixM[pm], cfg._prefixM[pm + 1]))
            b_tiles = list(range(cfg._prefixN[pn], cfg._prefixN[pn + 1]))
            ab_pairs = mfmaTilePairs(a_tiles, b_tiles, has_wmma_source_cache)

            if epoch == target_epoch:
                tile_end = tile_id + gran.mn
                for local_rank, (a, b) in enumerate(ab_pairs):
                    consumed_tile = a if tensor in ("A", "SA") else b
                    if tile_id <= consumed_tile < tile_end:
                        return rank + local_rank
            rank += len(ab_pairs)

        return None

    def _local_read_group_metadata(self, instructions, placement, tile_id):
        """Return scheduler metadata aligned with one atomic LR group."""
        instructions = list(instructions)
        first_consumer = self._first_consumer_rank(placement, tile_id)
        group_span = len(instructions)
        return [(first_consumer, group_span)] * group_span

    def emit_mfma(self, placement, unroll_iter=0):
        """Emit MFMA instructions from MFMAPlacement."""
        module = Module()
        subIterK = placement.subIterK
        # Dual-period MXFP8: the data body is unrolled scaleReuse times per
        # 256-K scale epoch (unroll_iter in [0, scaleReuse)).  Scales live on
        # the epoch, not on the data subIterK axis (numSubIterK == 1), so the
        # K-phase that selects the scale byte within the shared 4B dword is the
        # data-iteration parity, i.e. unroll_iter, NOT subIterK (always 0).
        dualPeriodScale = self.hasScale and getattr(self.config, 'dualPeriodScale', False)
        scalePhase = (unroll_iter % self.config.scaleReuse) if dualPeriodScale else subIterK
        tile_maps = {t: placement.vgpr_tile_maps[t][unroll_iter]
                     for t in placement.vgpr_tile_maps}

        aTiles = placement.tileA.tileId_list
        bTiles = placement.tileB.tileId_list

        hasWmmaSourceCache = self.writer.states.asmCaps.get("HasWMMA_V3", False)
        abPairs = mfmaTilePairs(aTiles, bTiles, hasWmmaSourceCache)

        for a, b in abPairs:
            groupA = (a // self.config.lrA.mn) * self.config.lrA.mn
            groupB = (b // self.config.lrB.mn) * self.config.lrB.mn
            aTile = self.vgprTilesA[tile_maps['A'][groupA]]
            if mxopt.enabled(self.kernel, 'preshuffle-to-registers') and mxopt.preshuffle_to_registers.preshuffle_to_registers_n512_gate(self.kernel, 'A'):
                aTile = mxopt.preshuffle_to_registers.preshuffle_to_registers_n512_mfma_bank(self, subIterK, unroll_iter)
            if (mxopt.enabled(self.kernel,'preshuffle-to-registers')
                    and mxopt.preshuffle_to_registers.preshuffle_to_registers_n2048_gate(self.kernel)):
                aTile = mxopt.preshuffle_to_registers.preshuffle_to_registers_n2048_mfma_bank(self,groupA,subIterK,unroll_iter) or aTile
            if (mxopt.enabled(self.kernel, 'preshuffle-to-registers', exclude_variants=('mt16',))
                    and mxopt.preshuffle_to_registers.preshuffle_to_registers_can_weight_mfma_registers(self)
            ):
                aTile = mxopt.preshuffle_to_registers.preshuffle_to_registers_weight_mfma_registers(self, subIterK)
            bTile = self.vgprTilesB[tile_maps['B'][groupB]]
            if (mxopt.enabled(self.kernel, 'cross-tile-lds-prefetch', exclude_variants=('n2048', 'mt256'))
                    and mxopt.cross_tile_lds_prefetch.cross_tile_lds_prefetch_can_weight_half_mfma_registers(
                            subIterK,
                            self,
                        )
            ):
                bTile = mxopt.cross_tile_lds_prefetch.cross_tile_lds_prefetch_weight_half_mfma_registers(b, self)
            dTile = self.dtileInfo.vgprTiles[a + b * self.dtileInfo.localMMATileGrid[0]]

            if self.hasScale:
                scaleGroupA = (a // self.config.lrSA.mn) * self.config.lrSA.mn
                scaleGroupB = (b // self.config.lrSB.mn) * self.config.lrSB.mn
                # group-read tensors: the pair's dword sits in the even tile's register
                if 'SA' in self._scaleGroupReadTensors:
                    scaleGroupA = a - (a % SCALE_SUBTILES_PER_GROUP)
                if 'SB' in self._scaleGroupReadTensors:
                    scaleGroupB = b - (b % SCALE_SUBTILES_PER_GROUP)
                scaleATile = self.vgprTilesSA[tile_maps['SA'][scaleGroupA]]
                scaleBTile = self.vgprTilesSB[tile_maps['SB'][scaleGroupB]]
                scaleAVgpr = next(iter(scaleATile))
                scaleBVgpr = next(iter(scaleBTile))
                mShapeA = self.tileInfoMap['SA'].lrSubtileShape[0]
                mShapeB = self.tileInfoMap['SB'].lrSubtileShape[0]
                kShapeA = self.tileInfoMap['SA'].lrSubtileShape[1]
                kShapeB = self.tileInfoMap['SB'].lrSubtileShape[1]
                mSelA = a % mShapeA
                mSelB = b % mShapeB
                # ... and is in the even-tile byte order after the fix-up
                if 'SA' in self._scaleGroupReadTensors:
                    mSelA = a % SCALE_SUBTILES_PER_GROUP
                if 'SB' in self._scaleGroupReadTensors:
                    mSelB = b % SCALE_SUBTILES_PER_GROUP
                sAsel = mSelA + mShapeA * (scalePhase % kShapeA)
                sBsel = mSelB + mShapeB * (scalePhase % kShapeB)
                # PROTOTYPE (compress): compact 32x32 A scales: one VGPR per
                # MFMA K step holding that step's byte in byte 0 (as FlyDSL feeds
                # one scale byte per MFMA with opsel 0); both 16-row halves share
                # the 32-row group.
                if mxopt.enabled(self.kernel, "AIHPBLAS-5999-compact-scales") and aihpblas_5999_compact_scales_is_compact_subtile(self.kernel, 'MXSA'):
                    scaleAVgpr, sAsel = mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_mfma_scale_register(
                            scaleAVgpr,
                            scalePhase,
                            kShapeA,
                            self,
                        )
            else:
                scaleAVgpr = scaleBVgpr = -1
                sAsel = sBsel = 0

            epilogue_trim_acc_zero = False
            if mxopt.enabled(self.kernel, 'accumulator-zero-init'):
                epilogue_trim_acc_zero = mxopt.accumulator_zero_init.accumulator_zero_init_n2048_initializes_c(self, subIterK)
            module.add(emitMfmaInstruction(
                self.writer, self.kernel, aTile, bTile, dTile, dTile,
                scaleAVgpr=scaleAVgpr, scaleBVgpr=scaleBVgpr,
                scaleAsel=sAsel, scaleBsel=sBsel,
                accZero=epilogue_trim_acc_zero,
                comment=f"MFMA C[{a},{b}] += A[{a},K={scalePhase}] * B[{b},K={scalePhase}]"))
        return list(module.flatitems())

    def _commentMt(self, placement):
        """The MT iteration named in dual-period LR/GR comments, for readers of
        the asm and its tests; None keeps every other kernel's comments."""
        if getattr(self.config, 'dualPeriodScale', False):
            return placement.mtIteration
        return None

    def emit_lr(self, placement, unroll_iter=0, emitted_module=None):
        """Emit LR (ds_read) instructions from LRPlacement."""
        module = Module()
        instruction_metadata = []
        if emitted_module is not None:
            emitted_module.instructionMetadata = instruction_metadata
        tensor = placement.tensor
        if mxopt.enabled(self.kernel, 'preshuffle-to-registers') and mxopt.preshuffle_to_registers.preshuffle_to_registers_n512_gate(self.kernel, tensor):
            return []
        if (mxopt.enabled(self.kernel, 'preshuffle-to-registers', exclude_variants=('mt16',))
                and mxopt.preshuffle_to_registers.preshuffle_to_registers_can_skip_weight_lds_reads(tensor, self)
        ):
            return []
        if (tensor == 'A' and mxopt.enabled(self.kernel, 'preshuffle-to-registers')
                and mxopt.preshuffle_to_registers.preshuffle_to_registers_n2048_gate(self.kernel)):
            return mxopt.preshuffle_to_registers.preshuffle_to_registers_n2048_local_read(self, placement, unroll_iter)
        tile_map = placement.vgpr_tile_map[unroll_iter] if placement.vgpr_tile_map else {}

        if tensor in ('A', 'B'):
            ti = self.tileInfoMap[tensor]
            vgprTiles = self.vgprTilesA if tensor == 'A' else self.vgprTilesB
            lrGran = self.config.lrA if tensor == 'A' else self.config.lrB
            # `per_uid_k` (= numSubIterK / numUnroll) folds k into a
            # uid-local subtile coordinate so multi-DU (numUnroll > 1)
            # uids each iterate [0, per_uid_k). Under single-DU
            # (numUnroll == 1) per_uid_k == numSubIterK and the modulo
            # is a no-op for in-window k, but it ALIASES wrap-LRs that
            # use k >= numSubIterK to address the alternate LDS half
            # (PGR>=1 prefetch target) back to k=0 — losing the half
            # offset. Skip the modulo in that case.
            nUnroll = self.config.numUnroll.get(tensor, 1)
            per_uid_k = self._per_uid_k[tensor] if nUnroll > 1 else None
            # K extent of one subtile is per-tensor: TLU=1 stacks along the free
            # dim (K extent 1) while TLU=0 stacks along K, and NN / TT pair one
            # of each in the same kernel.
            subtileShapeK = int(ti.subtileShape[1])
            mt = self._commentMt(placement)
            for tileId in range(placement.tiles.tileId_start, placement.tiles.tileId_end, lrGran.mn):
                for k in range(placement.tiles.subIterK_start, placement.tiles.subIterK_end, lrGran.k):
                    local_k = (k % per_uid_k) if per_uid_k is not None else k
                    subtileK = local_k // subtileShapeK
                    subIterK_within = local_k % subtileShapeK
                    dstTile = vgprTiles[tile_map[tileId]]
                    if (mxopt.enabled(self.kernel, 'cross-tile-lds-prefetch', exclude_variants=('n2048', 'mt256'))
                            and mxopt.cross_tile_lds_prefetch.cross_tile_lds_prefetch_can_weight_half_read_registers(
                                    tensor,
                                    self,
                                    placement,
                                )
                    ):
                        dstTile = mxopt.cross_tile_lds_prefetch.cross_tile_lds_prefetch_weight_half_read_registers(
                                      self,
                                      tileId,
                                  )
                    swizzled = self.writer.states.subtileLdsSwizzle
                    reads = emitSingleDsRead(
                        ti, tileId, subtileK, subIterK_within, dstTile, swizzled=swizzled,
                        mt=mt, k_index=None if mt is None else k, kernel=self.kernel)
                    # Asm annotation only. The scheduler finds these reads through
                    # placement.balancedCurrentCell, not through this comment.
                    if placement.balancedCurrentCell:
                        for inst in reads.flatitems():
                            if isinstance(inst, LocalReadInstruction):
                                inst.comment = f"{inst.comment}; balanced current-cell"
                    instruction_metadata.extend(
                        self._local_read_group_metadata(
                            reads.flatitems(), placement, tileId))
                    module.add(reads)
        elif tensor in ('SA', 'SB'):
            # Dual-period MXFP8: one scale dword covers both K phases of the
            # epoch and lives in a globally-colored VGPR that survives across
            # the scaleReuse-unrolled data iterations.  Read it once per epoch,
            # in the one unroll body its placement names (body 0 unless the
            # logical schedule moved it, see _place_scale_LRs_epoch); the other
            # data iterations reuse the resident dword (the MFMA selects the
            # K-phase byte via op_sel_hi).  This keeps the steady-state epoch
            # at exactly six scale ds_reads.
            if getattr(self.config, 'dualPeriodScale', False) \
                    and unroll_iter != (placement.unrollBody or 0):
                return []
            ti = self.tileInfoMap[tensor]
            lrGran = self.config.lrSA if tensor == 'SA' else self.config.lrSB
            vgprTilesScale = self.vgprTilesSA if tensor == 'SA' else self.vgprTilesSB
            # Same uid-local fold as A/B above, and inert for the same reason:
            # numUnroll > 1 for a scale tensor means its LDS region holds one
            # uid's worth of k and the base register swaps between them, so k
            # has to come back to the start of the region rather than running
            # past its end. Multi-DU proper leaves the scales at numUnroll == 1
            # — there the region really does span every k — so only the
            # four-deep tail takes this branch.
            mt = self._commentMt(placement)
            nUnroll = self.config.numUnroll.get(tensor, 1)
            k_start = placement.tiles.subIterK_start
            if nUnroll > 1:
                k_start %= self._per_uid_k[tensor]
            for tileId in range(placement.tiles.tileId_start, placement.tiles.tileId_end, lrGran.mn):
                kGroupIdx = k_start // ti.lrSubtileShape[1]
                numKGroups = ti.lrLocalSubtileGrid[1]
                if tensor in self._scaleGroupReadTensors:
                    # One aligned dword per tile pair, into the even tile's
                    # register; the ScaleFixOp that follows the read orders
                    # the bytes for a wave that starts mid-group.
                    if tileId % SCALE_SUBTILES_PER_GROUP:
                        continue
                    scaleGroupIdx = tileId // SCALE_SUBTILES_PER_GROUP
                    groupKey = tileId
                    srcReg = ti.sharedVgprLROffset[0]
                    what = f"group{scaleGroupIdx}"
                    if tensor in self._scaleModTensors and tileId == int(ti.localMMATileGrid[0]) - 1:
                        # the wave's mod tile: its own address register
                        scaleGroupIdx = 0
                        srcReg = ti.sharedVgprLROffset[1]
                        what = "modtile"
                else:
                    scaleGroupIdx = tileId // lrGran.mn
                    groupKey = scaleGroupIdx * lrGran.mn
                    srcReg = ti.sharedVgprLROffset[0]
                    what = f"group{scaleGroupIdx}"
                dsOffset = int(ti.lrSubtileSize) * (scaleGroupIdx * numKGroups + kGroupIdx)
                if (mxopt.enabled(self.kernel, 'scale-preload')
                        and mxopt.scale_preload.scale_preload_can_scale_panel_read_offset(tensor, self)
                ):
                    dsOffset = mxopt.scale_preload.scale_preload_scale_panel_read_offset(kGroupIdx, scaleGroupIdx)
                vdst = next(iter(vgprTilesScale[tile_map[groupKey]]))
                if mxopt.enabled(self.kernel, "AIHPBLAS-5999-compact-scales") and aihpblas_5999_compact_scales_is_compact_subtile(self.kernel, ti.tc):
                    compactReads = Module()
                    mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_load_subtile_scale(
                        self,
                        compactReads,
                        ti,
                        vdst,
                        dsOffset,
                        placement,
                    )
                    instruction_metadata.extend(self._local_read_group_metadata(
                        compactReads.flatitems(), placement, tileId))
                    module.add(compactReads)
                    continue
                if mt is None:
                    comment = "scale%s[%s,K=%u]: load 4B from LDS" % (
                        'MXSA' if tensor == 'SA' else 'MXSB', what,
                        placement.tiles.subIterK_start)
                else:
                    comment = "%s MT=%s tile=%u K=%u" % (
                        tensor, "n" if mt == 0 else "n+%d" % mt,
                        tileId, placement.tiles.subIterK_start)
                read = DSLoadB32(
                    dst=vgpr(vdst),
                    src=vgpr(srcReg),
                    ds=DSModifiers(offset=dsOffset),
                    comment=comment)
                instruction_metadata.extend(
                    self._local_read_group_metadata(
                        [read], placement, tileId))
                module.add(read)
            # "perm" on a dimension read in pieces: a piece that ends inside
            # the dimension also fetches the dword of the group behind it, into
            # the register of its last (odd) tile (MFMASchedulerConfig.
            # scalePieceEndTiles; the ScaleFixOp takes it from there).
            pieceEnd = placement.tiles.tileId_end
            if pieceEnd - 1 in self.config.scalePieceEndTiles(tensor) \
                    and placement.tiles.tileId_start < pieceEnd:
                kGroupIdx = k_start // ti.lrSubtileShape[1]
                numKGroups = ti.lrLocalSubtileGrid[1]
                nextGroupIdx = pieceEnd // SCALE_SUBTILES_PER_GROUP
                dsOffset = int(ti.lrSubtileSize) * (nextGroupIdx * numKGroups + kGroupIdx)
                vdst = next(iter(vgprTilesScale[tile_map[pieceEnd - 1]]))
                if mt is None:
                    comment = "scale%s[group%u,K=%u]: load 4B from LDS" % (
                        'MXSA' if tensor == 'SA' else 'MXSB', nextGroupIdx,
                        placement.tiles.subIterK_start)
                else:
                    comment = "%s MT=%s tile=%u K=%u" % (
                        tensor, "n" if mt == 0 else "n+%d" % mt,
                        pieceEnd - 1, placement.tiles.subIterK_start)
                read = DSLoadB32(
                    dst=vgpr(vdst),
                    src=vgpr(ti.sharedVgprLROffset[0]),
                    ds=DSModifiers(offset=dsOffset),
                    comment=comment + " (the group behind this piece, for a start mid-group)")
                instruction_metadata.extend(
                    self._local_read_group_metadata(
                        [read], placement, pieceEnd - 1))
                module.add(read)
        instructions = list(module.flatitems())
        assert len(instruction_metadata) == len(instructions)
        return instructions

    def emit_scale_fix(self, source, unroll_iter=0):
        """Emit the "perm" byte fix-ups of a ScaleFixOp.

        Per pair register: R = perm(src0=S, src1=R, sel), with S the register
        its upper tile's bytes come from, still as read (ScaleFixOp.fixes).
        The selector is the identity for a wave that starts on a group
        boundary.
        """
        # Dual-period: the reads this op follows are issued at unroll_iter 0
        # only (see emit_lr); the other bodies reuse the fixed dwords.
        if getattr(self.config, 'dualPeriodScale', False) and unroll_iter > 0:
            return []
        module = Module()
        for tensor in ('SA', 'SB'):
            perUnroll = source.fixes.get(tensor)
            if not perUnroll:
                continue
            ti = self.tileInfoMap[tensor]
            tiles = self.vgprTilesSA if tensor == 'SA' else self.vgprTilesSB
            for i, dstId, srcId in perUnroll[unroll_iter % len(perUnroll)]:
                r, nxt = next(iter(tiles[dstId])), next(iter(tiles[srcId]))
                if (mxopt.enabled(self.kernel, 'AIHPBLAS-5999-compact-scales')
                        and mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_can_select_scale_bytes(
                                tensor,
                            )
                ):
                    mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_select_scale_bytes(
                        module,
                        r,
                        self,
                        ti,
                    ); continue
                module.add(VPermB32(
                    dst=vgpr(r), src0=vgpr(nxt), src1=vgpr(r), src2=vgpr(ti.scalePermSelVgpr),
                    comment=(f"scale{ti.tc}[modtile]: byte fix-up for the 2nd half of the shared group"
                             if tensor in self._scaleModTensors
                             else f"scale{ti.tc}[group{i}]: start-parity byte fix-up")))
        return list(module.flatitems())

    def emit_gr(self, placement, unroll_iter=0, emitted_module=None):
        """Emit GR (buffer_load) instructions from GRPlacement."""
        module = Module()
        instruction_metadata = []
        if emitted_module is not None:
            emitted_module.instructionMetadata = instruction_metadata
        tensor = placement.tensor
        if mxopt.enabled(self.kernel, 'preshuffle-to-registers') and mxopt.preshuffle_to_registers.preshuffle_to_registers_n512_gate(self.kernel, tensor):
            return mxopt.preshuffle_to_registers.preshuffle_to_registers_n512_gr(self, placement)
        if (mxopt.enabled(self.kernel, 'preshuffle-to-registers', exclude_variants=('mt16',))
                and mxopt.preshuffle_to_registers.preshuffle_to_registers_can_skip_weight_lds_reads(tensor, self)
        ):
            return mxopt.preshuffle_to_registers.preshuffle_to_registers_read_remaining_weight_tile(placement, self)
        if (tensor == 'A' and mxopt.enabled(self.kernel, 'preshuffle-to-registers')
                and mxopt.preshuffle_to_registers.preshuffle_to_registers_n2048_gate(self.kernel)):
            return mxopt.preshuffle_to_registers.preshuffle_to_registers_n2048_global_read(self, placement)
        if tensor in ('A', 'B'):
            ti = self.tileInfoMap[tensor]
            grGran = self.config.grA if tensor == 'A' else self.config.grB
            uid_k_base = placement.unrollId * grGran.k
            subtileShapeK = int(ti.subtileShape[1])
            for tileId in range(placement.tiles.tileId_start, placement.tiles.tileId_end, grGran.mn):
                for k in range(placement.tiles.subIterK_start, placement.tiles.subIterK_end, grGran.k):
                    subtileK = (k - uid_k_base) // subtileShapeK
                    stage=None
                    if (mxopt.enabled(self.kernel, 'preshuffle-to-registers', exclude_variants=('mt16',))
                            and mxopt.preshuffle_to_registers.preshuffle_to_registers_can_activation_read_stage(tensor)
                    ):
                        stage = mxopt.preshuffle_to_registers.preshuffle_to_registers_activation_read_stage(
                                    placement,
                                    self,
                                )
                    request = emitSingleBufferLoad(
                        ti, self.kernel, tileId, subtileK,
                        writer=self.writer, mt=self._commentMt(placement), ldsStage=stage)
                    request_instructions = list(request.flatitems())
                    first_consumer = self._first_consumer_rank(
                        placement, tileId)
                    instruction_metadata.extend(
                        [(first_consumer, len(request_instructions))]
                        * len(request_instructions))
                    module.add(request)
        elif tensor in ('SA', 'SB'):
            # Dual-period MXFP8: one scale epoch (256 K) feeds scaleReuse data
            # iterations.  Prefetch the next epoch's scales (SRD advance + DTL
            # load) exactly once per epoch (unroll_iter 0); later data
            # iterations must NOT re-advance the scale SRD or re-issue the load.
            if getattr(self.config, 'dualPeriodScale', False) and unroll_iter > 0:
                return []
            tc = 'MXSA' if tensor == 'SA' else 'MXSB'
            request = globalReadDoScaleSubtile(
                tc, self.writer, self.kernel, mt=self._commentMt(placement))
            request_instructions = list(request.flatitems())
            first_consumer = self._first_consumer_rank(
                placement, placement.tiles.tileId_start)
            instruction_metadata.extend(
                [(first_consumer, len(request_instructions))]
                * len(request_instructions))
            module.add(request)
        return list(module.flatitems())

    def emit_wait_gr(self, source, unroll_iter=0):
        """Emit SWaitCnt for wait_gr from BaseOp with wait_gr_counts."""
        if mxopt.enabled(self.kernel, 'preshuffle-to-registers') and mxopt.preshuffle_to_registers.preshuffle_to_registers_n512_gate(self.kernel, 'A'):
            return mxopt.preshuffle_to_registers.preshuffle_to_registers_n512_wait(self, source)
        if (mxopt.enabled(self.kernel, 'preshuffle-to-registers')
                and mxopt.preshuffle_to_registers.preshuffle_to_registers_n2048_gate(self.kernel)):
            return mxopt.preshuffle_to_registers.preshuffle_to_registers_n2048_wait(self,source)
        counts_by_unroll = getattr(source, 'wait_gr_counts_by_unroll', None)
        if counts_by_unroll:
            counts = counts_by_unroll[unroll_iter % len(counts_by_unroll)]
        else:
            counts = source.wait_gr_counts
        if counts is None:
            return []

        # force_drain means "wait for every outstanding global read to retire"
        # (full vmcnt(0) drain); the per-tensor counts are kept only for the
        # diagnostic comment. See WaitGROp.force_drain in LogicalScheduler.py.
        force_drain = getattr(source, 'force_drain', False)

        if self.kernel.get("enableTDMA", False) and self.kernel.get("enableTDMB", False):
            tdmCnt = 0 if force_drain else (counts.A + counts.B + counts.SA + counts.SB)
            label = "full drain" if force_drain else "tensor_load_to_lds"
            return [SWaitTensorcnt(tensorcnt=tdmCnt,
                                   comment=f"Wait TDM ({label}): A={counts.A} B={counts.B} SA={counts.SA} SB={counts.SB}")]

        # TODO. Hardcoded for now, but we should just get this from atomic emit codes (emitSingleBufferLoad, ...)
        grMap = {'A': max(1,int(1.0/self.tileInfoA.loadRatioGR)),
                 'B':  max(1,int(1.0/self.tileInfoB.loadRatioGR)),
                 'SA': 1, 
                 'SB': 1}  
        if force_drain:
            grCnt = 0
            label = "full drain"
        elif counts.use_gr_placement_counts:
            # Multi-partition (block scheduling forces four; VGPR pressure can
            # also split). A partition boundary need not land on a GR-subtile
            # boundary, so the raw GRPlacement atom counts convert to
            # buffer_loads by ceil rather than through the grMap table.
            import math
            sa_info = self.tileInfoMap.get('SA')
            sb_info = self.tileInfoMap.get('SB')
            def _to_loads(n, ratio):
                return math.ceil(n / ratio) if (n and ratio) else 0
            nA  = _to_loads(counts.A,  self.tileInfoA.loadRatioGR)
            nB  = _to_loads(counts.B,  self.tileInfoB.loadRatioGR)
            nSA = _to_loads(counts.SA, sa_info.loadRatioGR) if sa_info else 0
            nSB = _to_loads(counts.SB, sb_info.loadRatioGR) if sb_info else 0
            grCnt = nA + nB + nSA + nSB
            assert grCnt > 0, (
                f"use_gr_placement_counts=True but buffer_load sum is 0 "
                f"(nA={nA} nB={nB} nSA={nSA} nSB={nSB}); "
                f"check mt1_ops GRPlacement counts at build_preloop call site"
            )
            label = f"mt1-partition-0: A={nA} B={nB} SA={nSA} SB={nSB}"
        elif counts.use_num_gr_total:
            # Single-partition fast path: exact buffer_load count from tileInfo.
            # Avoids the grMap formula which miscounts when loadRatioGR >= 1.
            sa_info = self.tileInfoMap.get('SA')
            sb_info = self.tileInfoMap.get('SB')
            nA  = self.tileInfoA.numGRTotal
            nB  = self.tileInfoB.numGRTotal
            nSA = sa_info.numGRTotal if sa_info else 0
            nSB = sb_info.numGRTotal if sb_info else 0
            grCnt = nA + nB + nSA + nSB
            assert grCnt > 0, (
                f"use_num_gr_total=True but numGRTotal sums to 0 "
                f"(nA={nA} nB={nB} nSA={nSA} nSB={nSB})"
            )
            label = f"per-subIterK: A={nA} B={nB} SA={nSA} SB={nSB}"
        else:
            grCnt = (counts.A * grMap['A'] +
                     counts.B * grMap['B'] +
                     counts.SA * grMap['SA'] +
                     counts.SB * grMap['SB'])
            label = "per-subIterK"
        swait = SWaitCntEx(vlcnt=grCnt, vscnt=-1,
                           adjustVmcnt=source.adjustVmcnt,
                           comment=f"Wait GR ({label}): A={counts.A} B={counts.B} SA={counts.SA} SB={counts.SB}")
        return [swait]

    def emit_wait_lr(self):
        return [SWaitCnt(dscnt=0, vlcnt=-1, vscnt=-1,
                         comment="Wait for LR to complete")]

    def emit_sync(self):
        if (mxopt.enabled(self.kernel, 'k-loop-unroll', exclude_variants=('mt256',))
                and mxopt.k_loop_unroll.k_loop_unroll_can_skip_one_wave_barrier(self)
        ):
            return []
        return [SBarrier(comment="Barrier")]

    def emit_inline(self, source):
        """Emit a writer-built Module supplied by an InlineModuleOp callback."""
        if source.build is None:
            return []
        mod = source.build(self)
        return list(mod.flatitems()) if mod is not None else []

    def emit_lr_inc(self, source, unroll_iter=0):
        """Emit localReadLDSBufferSwap for a single tensor."""
        tensor = source.tensor
        if (mxopt.enabled(self.kernel, 'preshuffle-to-registers', exclude_variants=('mt16',))
                and mxopt.preshuffle_to_registers.preshuffle_to_registers_can_skip_weight_lds_reads(tensor, self)
        ):
            return []
        tc = {'A': 'A', 'B': 'B', 'SA': 'MXSA', 'SB': 'MXSB'}.get(tensor, tensor)
        module = Module()
        # Dual-period MXFP8: the scale LDS double-buffer is driven on the 256-K
        # epoch cadence.  Toggle the scale LR read-half once per epoch
        # (unroll_iter 0) so it tracks the GR write-half swap; toggling on every
        # data iteration would net to zero over the epoch and leave the LR
        # reading the stale half.
        if tensor in ('SA', 'SB') and getattr(self.config, 'dualPeriodScale', False) \
                and unroll_iter > 0:
            return []
        if (mxopt.common.common_can_advance_scale_panel(self, tensor)
        ):
            return mxopt.common.common_scale_lr_advance(self, tensor, tc, module)
        if mxopt.common.common_has_fixed_stage(self):
            mxopt.common.common_advance_local_read_stage(self, tensor, tc, module)
            return list(module.flatitems())
        module.add(localReadLDSBufferSwap(tc, self.writer, self.kernel))
        return list(module.flatitems())

    def emit_gr_inc(self, source, unroll_iter=0):
        """Emit globalReadPtrUpdates + globalReadLDSBufferSwap for a single tensor."""
        tensor = source.tensor
        if (mxopt.enabled(self.kernel, 'prefetch-lookahead')
                and mxopt.prefetch_lookahead.prefetch_lookahead_can_skip_weight_pointer_updates(tensor, self)
        ):
            return []
        tc = {'A': 'A', 'B': 'B', 'SA': 'MXSA', 'SB': 'MXSB'}.get(tensor, tensor)
        if mxopt.common.common_can_skip_scale_pointer_updates(self, tensor): return []
        hold = getattr(source, 'holdOnLastIter', False)
        module = Module()
        if tensor in ('SA', 'SB'):
            # Dual-period MXFP8: advance the scale SRD and swap the scale LDS
            # double-buffer once per 256-K epoch (unroll_iter 0).  Advancing on
            # every data iteration would over-stride the scale pointer by
            # scaleReuse and desynchronize scales from data.
            if getattr(self.config, 'dualPeriodScale', False) and unroll_iter > 0:
                return []
            module.add(globalReadScalePtrUpdates(tc, self.writer, self.kernel, hold))
        else:
            module.add(globalReadPtrUpdates(tc, self.writer, self.kernel, hold,
                                            getattr(source, 'tightenLimit', False)))
        if mxopt.common.common_has_fixed_stage(self):
            mxopt.common.common_advance_global_read_stage(self, tensor, tc, module)
            return list(module.flatitems())
        module.add(globalReadLDSBufferSwap(tc, self.writer, self.kernel))
        return list(module.flatitems())

    def emit_gl2_prefetch(self):
        """Emit GL2 prefetch loads (global_prefetch_b8) for all tensors."""
        writer = self.writer
        kernel = self.kernel
        tPA = self.tensorParametersMap['A']
        tPB = self.tensorParametersMap['B']
        mod = writer.gl2PrefetchIssueLoad(kernel, tPA, tPB)
        return list(mod.flatitems())

    def emit_gl2_prefetch_inc(self):
        """Emit GL2 prefetch address increment with end-of-K guard.

        Mirrors the SIA path: when LoopCounterL <= PGR + PrefetchGL2,
        zero the increment SGPRs so prefetch stops advancing past K.
        Then advance all GL2 prefetch addresses by the (possibly zeroed) increment.
        """
        writer = self.writer
        kernel = self.kernel
        tPA = self.tensorParametersMap['A']
        tPB = self.tensorParametersMap['B']
        from rocisa.code import Module
        from rocisa.instruction import SCmpLeU32
        mod = Module("GL2 Prefetch Increment")
        loopCounter = writer.loopCounter(kernel, writer.states.unrollIdx)
        pgl = kernel["PrefetchGL2"]
        pgr = kernel["PrefetchGlobalRead"]
        mod.add(SCmpLeU32(src0=loopCounter, src1=pgr + pgl,
                          comment=f"counterL <= PGR({pgr})+PGL({pgl})?"))
        mod.add(writer.gl2PrefetchClearIncrement(kernel, tPA, tPB))
        mod.add(writer.gl2PrefetchIncrementAddr(kernel, tPA, tPB))
        return list(mod.flatitems())

    def emit_skip(self, source):
        """Emit skip guard: compare LoopCounterL and branch."""
        labelName = source.target if source.rawLabel else f"SkipTo{source.target}"
        skipLabel = Label(labelName, "")
        cmpMap = {"EQ": SCmpEQU32, "LE": SCmpLeU32}
        cmpCls = cmpMap[source.compare]
        module = Module()
        # SCMP inline range is -16..64 (signed); stage non-inline via scratch sgpr.
        if -16 <= source.value <= 64:
            module.add(cmpCls(
                src0=sgpr("LoopCounterL"), src1=source.value,
                comment=f"LoopCounter {source.compare} {source.value}?"))
        else:
            with self.writer.allocTmpSgpr(1, tag="InstructionEmitter_skip_tmpSgpr") as litSgprInfo:
                litSgpr = litSgprInfo.idx
                module.add(SMovB32(
                    dst=sgpr(litSgpr), src=hex(source.value),
                    comment=f"stage literal {source.value} (non-inline) for cmp src1"))
                module.add(cmpCls(
                    src0=sgpr("LoopCounterL"), src1=sgpr(litSgpr),
                    comment=f"LoopCounter {source.compare} {source.value}?"))
        # PostLoopStoreInNll bias/SAV bloats the NLL bodies so this preloop skip
        # (e.g. SkipToNLL, which jumps across the whole preloop+mainloop+NGLL) can
        # exceed the +-simm16 short-branch range. Emit a 32-bit long branch in that
        # mode; every other kernel keeps the original short branch (byte-identical).
        if getattr(self.writer.states, "postLoopStoreInNll", False):
            module.add(self.writer.longBranchScc1(
                skipLabel, posNeg=1,
                comment=(source.branchComment or f"skip to {source.target}") + " (long)"))
        else:
            module.add(SCBranchSCC1(
                labelName=skipLabel.getLabelName(),
                comment=source.branchComment or f"skip to {source.target}"))
        return list(module.flatitems())

    def _mfma_K_constants(self):
        """Constants used by both mask emitters.

        Returns (numMIInUnroll, dividerFortidInK):
          * numMIInUnroll    = MI_M * MI_K / WavefrontSize — per-lane K chunk
            consumed by one MFMA call (contiguous K-elements held by each lane).
          * dividerFortidInK = MI_M — lanes with the same
            (Serial % WavefrontSize) / MI_M share the same K-position;
            WavefrontSize / MI_M = number of K-groups in the wave.
        """
        kernel = self.kernel
        MI_M             = kernel["MatrixInstM"]
        MI_K             = kernel["MatrixInstK"]
        waveSize         = kernel["WavefrontSize"]
        numMIInUnroll    = MI_M * MI_K // waveSize
        dividerFortidInK = MI_M
        return numMIInUnroll, dividerFortidInK

    def emit_mask_k_init(self):
        """Stage the per-subIterK invariants for emit_mask_k.

        Only two vgprs survive past this routine and into emit_mask_k:
          * self._tail_vDiff           — rem - laneK_0 (for subIterK=n the
            effective diff is diff - n*MatrixInstK, folded into cmp constants)
          * self._tail_boundaryMask[4] — BF16 only; precomputed boundary masks
            indexed by vgpr i, derived from d = rem % 8

        """
        numMIInUnroll, dividerFortidInK = self._mfma_K_constants()
        writer = self.writer
        module = Module()

        # Compute K per lane (numMIInUnroll, dividerFortidInK are power of 2)
        waveSize = self.kernel["WavefrontSize"]
        divLog2  = (dividerFortidInK).bit_length() - 1
        mulLog2  = (numMIInUnroll).bit_length() - 1

        kReg = writer.vgprPool.checkOut(1, "tail_kReg")
        module.add(VAndB32(
            dst=vgpr(kReg), src0=waveSize - 1, src1=vgpr("Serial"),
            comment=f"tail_kReg = Serial & {waveSize - 1} (Serial % {waveSize})"))
        module.add(VLShiftRightB32(
            dst=vgpr(kReg), shiftHex=divLog2, src=vgpr(kReg),
            comment=f"tail_kReg >>= {divLog2} (tail_kReg / {dividerFortidInK})"))

        # laneK_0 and diff = rem - laneK_0 are shared across all subIterK.
        workKVgpr = writer.vgprPool.checkOut(1, "tail_workK")
        self._tail_vDiff = writer.vgprPool.checkOut(1, "tail_vDiff")
        loopCounterName = writer.loopCounterName(
            self.kernel, writer.states.unrollIdx)
        module.add(VLShiftLeftB32(
            dst=vgpr(workKVgpr), shiftHex=mulLog2, src=vgpr(kReg),
            comment=f"laneK_0 = tail_kReg << {mulLog2} (tail_kReg * {numMIInUnroll})"))
        writer.vgprPool.checkIn(kReg)
        module.add(VSubI32(
            dst=vgpr(self._tail_vDiff),
            src0=sgpr(loopCounterName), src1=vgpr(workKVgpr),
            comment="diff = rem - laneK_0 (shared across all subIterK)"))
        writer.vgprPool.checkIn(workKVgpr)

        self._tail_boundaryMask = None
        laneSGPRCount = writer.states.laneSGPRCount
        if self.kernel["ProblemType"]["DataTypeA"].isBFloat16():
            halfMaskVgpr = writer.vgprPool.checkOut(1, "tail_halfMask")
            module.add(VMovB32(
                dst=vgpr(halfMaskVgpr), src="0x0000FFFF",
                comment="BF16 half-mask: keep K0 (low 16b), zero K1 (high 16b)"))

            # Precompute the boundary masks from d = rem % numMIInUnroll.
            # The boundary-mask pattern (which vgprs are full/half/zero)
            # depends only on rem % numMIInUnroll: laneK_0 is always a
            # multiple of numMIInUnroll, and (assuming MatrixInstK is a
            # multiple of numMIInUnroll) every "boundary" lane in every
            # subIterK has effective_diff ≡ rem (mod numMIInUnroll). So all
            # boundary lanes share the same mask pattern (one per vgpr held
            # per lane: numMIInUnroll // kStride masks).
            kStride = 2  # BF16: 2 K-elements packed per 32-bit vgpr
            assert numMIInUnroll % kStride == 0, \
                f"numMIInUnroll ({numMIInUnroll}) must be a multiple of kStride ({kStride})"
            numBoundaryMasks = numMIInUnroll // kStride
            vDLaneRem = writer.vgprPool.checkOut(1, "tail_vDLaneRem")
            module.add(VAndB32(
                dst=vgpr(vDLaneRem),
                src0=sgpr(loopCounterName), src1=numMIInUnroll - 1,
                comment=f"d = rem % {numMIInUnroll} (boundary-mask pattern depends only on this)"))
            self._tail_boundaryMask = [
                writer.vgprPool.checkOut(1, f"tail_boundaryMask{i}")
                for i in range(numBoundaryMasks)
            ]
            with writer.allocTmpSgpr(laneSGPRCount, alignment=laneSGPRCount, tag="InstructionEmitter_mask_k_init_tmpSgpr") as tmpSgprInfo:
                maskSgpr = tmpSgprInfo.idx
                for i in range(numBoundaryMasks):
                    bm = self._tail_boundaryMask[i]
                    hiBound = i * kStride + kStride  # d < hiBound → half-keep
                    loBound = i * kStride + 1        # d < loBound → zero
                    module.add(VCmpLtI32(
                        dst=sgpr(maskSgpr, laneSGPRCount),
                        src0=vgpr(vDLaneRem), src1=hiBound,
                        comment=f"boundary[{i}]: d < {hiBound} ? halfKeep : full"))
                    module.add(VCndMaskB32(
                        dst=vgpr(bm),
                        src0=-1,
                        src1=vgpr(halfMaskVgpr),
                        src2=sgpr(maskSgpr, laneSGPRCount),
                        comment=f"boundaryMask[{i}] = (d<{hiBound}) ? halfKeep : full"))
                    module.add(VCmpLtI32(
                        dst=sgpr(maskSgpr, laneSGPRCount),
                        src0=vgpr(vDLaneRem), src1=loBound,
                        comment=f"boundary[{i}]: d < {loBound} ? 0 : prev"))
                    module.add(VCndMaskB32(
                        dst=vgpr(bm), src0=vgpr(bm), src1=0,
                        src2=sgpr(maskSgpr, laneSGPRCount),
                        comment=f"boundaryMask[{i}] = (d<{loBound}) ? 0 : prev"))
            writer.vgprPool.checkIn(halfMaskVgpr)
            writer.vgprPool.checkIn(vDLaneRem)

        return list(module.flatitems())

    def emit_mask_k(self, source):
        """Per-lane K-mask for one subIterK, applied to A/B tiles via V_AND_B32.

        Uses diff = rem - laneK_0 from emit_mask_k_init. For subIterK=n the
        effective per-lane diff is diff - n*MatrixInstK, folded into the
        cmp immediates (no per-call sub).

        BF16 (kStride=2 K positions per vgpr) builds a per-vgpr 3-state mask
        from the precomputed boundary masks (full / boundary[i] / zero).
        Non-BF16 (e.g. FP4) builds a single 2-state mask shared across all
        vgprs, assuming rem aligns to the per-lane K stride (true for
        rem=32 with FP4 MIK=128). A boundary inside a non-BF16 vgpr would
        need per-byte/nibble handling.
        """
        assert self._tail_vDiff is not None, \
            "emit_mask_k_init must run before emit_mask_k"

        writer = self.writer
        kernel = self.kernel
        subIterK = source.subIterK
        kBaseConst = subIterK * kernel["MatrixInstK"]

        laneSGPRCount = writer.states.laneSGPRCount
        isBF16 = kernel["ProblemType"]["DataTypeA"].isBFloat16()
        kStride = 2  # BF16: 2 elements packed per 32-bit vgpr (low=K0, high=K1)

        module = Module()

        def _unique_ids(key):
            m = source.vgpr_tile_map.get(key, [{}])[0]
            return sorted(set(m.values()))

        aIds, bIds = _unique_ids('A'), _unique_ids('B')
        # BF16 A/B tiles share the same vgprs-per-lane count and K layout,
        # so the i-th vgpr of every tile gets the same mask. Other types use
        # one shared mask, and with mixed MX operands (e.g. MXFP4 x MXFP8) a
        # B tile can hold more vgprs than an A tile, so size for the largest.
        refTiles = self.vgprTilesA if aIds else self.vgprTilesB
        refIds = aIds or bIds
        vgprPerInUnroll = len(list(refTiles[refIds[0]])) if refIds else 0
        if not isBF16:
            vgprPerInUnroll = max([vgprPerInUnroll]
                                  + [len(list(self.vgprTilesA[t])) for t in aIds]
                                  + [len(list(self.vgprTilesB[t])) for t in bIds])

        with writer.allocTmpSgpr(laneSGPRCount, alignment=laneSGPRCount, tag="InstructionEmitter_mask_k_tmpSgpr") as tmpSgprInfo:
            maskSgpr = tmpSgprInfo.idx

            def _emit_cmp(cmpCls, literal, comment):
                # VOPC inline range is -16..64; stage out-of-range via scratch sgpr
                # (e.g. BF16 MI_K=32 subIterK>=2, or FP4 MI_K=128 subIterK>=1).
                if -16 <= literal <= 64:
                    module.add(cmpCls(
                        dst=sgpr(maskSgpr, laneSGPRCount),
                        src0=vgpr(self._tail_vDiff), src1=literal,
                        comment=comment))
                else:
                    with writer.allocTmpSgpr(1, tag="InstructionEmitter_mask_k_litSgprInfo") as litSgprInfo:
                        litSgpr = litSgprInfo.idx
                        module.add(SMovB32(
                            dst=sgpr(litSgpr), src=hex(literal),
                            comment=f"stage literal {literal} (non-inline)"))
                        module.add(cmpCls(
                            dst=sgpr(maskSgpr, laneSGPRCount),
                            src0=vgpr(self._tail_vDiff), src1=sgpr(litSgpr),
                            comment=comment))

            if isBF16:
                # 3-way per (lane, subIterK), 2 cmps shared across all i:
                #   sFull = effective_diff_n >= numMIInUnroll → -1
                #   sZero = effective_diff_n <= 0            → 0
                #   else                                     → boundary[i]
                numMIInUnroll = vgprPerInUnroll * kStride
                fullLit = kBaseConst + numMIInUnroll - 1
                zeroLit = kBaseConst
                maskVgprs = [writer.vgprPool.checkOut(1, f"mask_k_msk{i}_k{subIterK}")
                             for i in range(vgprPerInUnroll)]
                _emit_cmp(VCmpGTI32, fullLit,
                          f"sFull: diff > {fullLit} (effective_diff_{subIterK} >= {numMIInUnroll})")
                for i in range(vgprPerInUnroll):
                    module.add(VCndMaskB32(
                        dst=vgpr(maskVgprs[i]),
                        src0=vgpr(self._tail_boundaryMask[i]), src1=-1,
                        src2=sgpr(maskSgpr, laneSGPRCount),
                        comment=f"mask[{i}] = sFull ? full : boundary[{i}]"))
                _emit_cmp(VCmpLeI32, zeroLit,
                          f"sZero: diff <= {zeroLit} (effective_diff_{subIterK} <= 0)")
                for i in range(vgprPerInUnroll):
                    module.add(VCndMaskB32(
                        dst=vgpr(maskVgprs[i]), src0=vgpr(maskVgprs[i]), src1=0,
                        src2=sgpr(maskSgpr, laneSGPRCount),
                        comment=f"mask[{i}] = sZero ? 0 : prev"))
            else:
                # 2-state shared mask: diff < kBaseConst+1 → 0, else -1.
                literal = kBaseConst + 1
                sharedMask = writer.vgprPool.checkOut(1, f"mask_k_msk_k{subIterK}")
                maskVgprs = [sharedMask] * vgprPerInUnroll
                _emit_cmp(VCmpLtI32, literal,
                          f"mask: diff < {literal} (laneK_{subIterK} >= rem)")
                module.add(VCndMaskB32(
                    dst=vgpr(sharedMask), src0=-1, src1=0,
                    src2=sgpr(maskSgpr, laneSGPRCount),
                    comment=f"mask = (diff < {literal}) ? 0 : -1"))

            # MX-scaled paths apply the K mask via the scale lanes (host
            # zero-pads OOB scale bytes to 0x00, which v_mfma_scale treats
            # as ~2^-127 and underflows the contribution to zero). Emitting
            # a second data mask here is redundant and, in practice on
            # gfx950, the per-lane V_AND against the cndmask-derived mask
            # corrupts the v_mfma_scale operand bypass and double-zeros
            # valid residual lanes (~0.5% wrong outputs at K%MIK!=0).
            #
            # Skip the data K-mask for the MX paths that the gfx950 corruption
            # actually hits: all multi-DU MX kernels, and all MX kernels with an
            # 8-bit-float (MXFP8) operand regardless of unroll depth. GPU-validated on
            # gfx950 (full-element, K%MIK!=0 tails): single-DU MXFP8 fails with
            # the mask and passes without it, while MXFP4 (4-bit) passes either
            # way -- so single-DU MXFP4 keeps the mask and stays develop-
            # identical, but single-DU MXFP8 must skip it like multi-DU does.
            _emit_mask_multi_du = (self.config.numUnroll.get('A', 1) > 1
                                   or self.config.numUnroll.get('B', 1) > 1)
            _data_is_8bit_float = (kernel["ProblemType"]["DataTypeA"].is8bitFloat()
                                   or kernel["ProblemType"]["DataTypeB"].is8bitFloat())
            _skip_data_kmask = self.hasScale and (_emit_mask_multi_du
                                                  or _data_is_8bit_float)
            if not _skip_data_kmask:
                for label, ids, tilesDict in (("A", aIds, self.vgprTilesA),
                                              ("B", bIds, self.vgprTilesB)):
                    for tid in ids:
                        for i, v in enumerate(list(tilesDict[tid])):
                            module.add(VAndB32(
                                dst=vgpr(v), src0=vgpr(v), src1=vgpr(maskVgprs[i]),
                                comment=f"mask {label}[{i}] (K=[{i*kStride},{i*kStride+kStride-1}])"))

            # Scale-mask reuse (non-BF16 hasScale only): AND the scale
            # vgprs with the data mask we just built. Redundant when
            # host zero-padding leaves OOB scale bytes at 0x00 (0x00
            # AND 0 = 0x00) but kept to stay explicit under any input
            # pattern.
            # One scale dword serves scaleStride K-steps, which read it back
            # through op_sel rather than reloading it, but each K-step takes a
            # different lane mask because laneK_n grows with n. Masking only on
            # the step that loads the dword therefore leaves the later steps'
            # out-of-range lanes carrying live scale bytes. The masks nest -- a
            # lane past the end at step n is past it at every later step -- so
            # re-ANDing per step only ever clears more lanes.
            scaleStride = self.config.lrSA.k if self.hasScale else 0
            if (not isBF16) and self.hasScale \
                    and (self.vgprTilesSA or self.vgprTilesSB) \
                    and scaleStride > 0:
                scaleVgprs = []
                for tensor, tilesList in (('SA', self.vgprTilesSA),
                                          ('SB', self.vgprTilesSB)):
                    tileIds = source.vgpr_tile_map.get(tensor, [{}])[0]
                    if tensor in self._scaleGroupReadTensors:
                        # only the even tiles' registers hold a scale dword
                        tileIds = {t: v for t, v in tileIds.items()
                                   if t % SCALE_SUBTILES_PER_GROUP == 0}
                    liveIds = sorted(set(tileIds.values()))
                    for tid in liveIds:
                        for v in list(tilesList[tid]):
                            scaleVgprs.append(v)
                            module.add(VAndB32(
                                dst=vgpr(v), src0=vgpr(v),
                                src1=vgpr(maskVgprs[0]),
                                comment=f"mask scale vgpr (reuse A/B mask, subIterK={subIterK})"))

                # The tail is populated with unroll_iter=0, so its MFMAs select
                # scale byte 0 of the shared dword. That is the live K-phase
                # only when the tail starts a fresh scale epoch; after an odd
                # number of DepthU iterations the tail continues the epoch and
                # owns byte 2. op_sel is encoded in the instruction, so shift
                # the dword down by one phase instead -- byte 2 lands in byte 0
                # for both subtiles the group packs.
                # Unlike the mask above, this rewrites the dword itself, so it
                # belongs to the step that loaded it and must not repeat.
                if scaleVgprs and (subIterK % scaleStride == 0) \
                        and getattr(self.config, 'dualPeriodScale', False):
                    phaseBit = kernel["DepthU"].bit_length() - 1
                    aligned = Label("SubtileTailScalePhase0_k%u" % subIterK, "")
                    module.add(SBitcmp1B32(
                        src0=sgpr(f"SizesSum+{writer.states.unrollIdx}"),
                        src1=phaseBit,
                        comment="dual-period tail: test completed-DepthU parity"))
                    module.add(SCBranchSCC0(
                        labelName=aligned.getLabelName(),
                        comment="even completed DepthU count: tail owns phase 0"))
                    for v in scaleVgprs:
                        module.add(VLShiftRightB32(
                            dst=vgpr(v), shiftHex=8 * SCALE_SUBTILES_PER_GROUP,
                            src=vgpr(v),
                            comment="odd count: advance scale dword to phase 1"))
                    module.add(aligned)

                # The first MFMA of this step reads these vgprs as its scale
                # operands, and a VALU write needs two wait states before any
                # MFMA source read. The mask/shift order does not track MFMA
                # order, so pad here rather than rely on the instructions
                # between the last write and its reader.
                if scaleVgprs and _data_is_8bit_float:
                    module.add(SNop(
                        waitState=1,
                        comment="VALU scale write -> MFMA scale read: 2 wait states"))

        for m in set(maskVgprs):
            writer.vgprPool.checkIn(m)
        return list(module.flatitems())

    def emit_mask_k_done(self):
        """Release the long-lived tail-loop vgprs (scratch ones are released
        at the end of emit_mask_k_init)."""
        if getattr(self, "_tail_vDiff", None) is not None:
            self.writer.vgprPool.checkIn(self._tail_vDiff)
            self._tail_vDiff = None
        if getattr(self, "_tail_boundaryMask", None) is not None:
            for bm in self._tail_boundaryMask:
                self.writer.vgprPool.checkIn(bm)
            self._tail_boundaryMask = None
        return []

    def populate(self, emitted, unroll_iter=0):
        """Walk emitted partitions and fill em.instructions."""
        for partition_emitted in emitted:
            for ki, emitted_group in enumerate(partition_emitted):
                byId={em.moduleId:em for em in emitted_group}
                for em in emitted_group:
                    handler = self._dispatch.get(em.opType)
                    if handler:
                        em.instructions = handler(em, unroll_iter)
                    if (mxopt.enabled(self.kernel, 'epilogue-trim', exclude_variants=('mt256',))
                            and mxopt.epilogue_trim.epilogue_trim_can_discard_final_stage_updates(self, em)
                    ):
                        mxopt.epilogue_trim.epilogue_trim_discard_final_stage_updates(em)
                    if (mxopt.enabled(self.kernel, 'cross-tile-lds-prefetch', exclude_variants=('n2048', 'mt256'))
                            and mxopt.cross_tile_lds_prefetch.cross_tile_lds_prefetch_can_retain_weight_half_reads(
                                    self,
                                    em,
                                )
                    ):
                        mxopt.cross_tile_lds_prefetch.cross_tile_lds_prefetch_retain_weight_half_reads(em, self)
                    if (mxopt.enabled(self.kernel, 'lds-ring')
                            and mxopt.lds_ring.lds_ring_can_discard_overwrite_barriers(self, em)
                    ):
                        mxopt.lds_ring.lds_ring_discard_overwrite_barriers(byId, em)
                    if (mxopt.enabled(self.kernel, 'lds-ring')
                            and mxopt.lds_ring.lds_ring_can_track_stage_requests(self)
                    ):
                        mxopt.lds_ring.lds_ring_track_stage_requests(byId, em, ki, self)
                    if (mxopt.enabled(self.kernel, 'kernarg-preload-loads', exclude_variants=('mt16',))
                            and mxopt.kernarg_preload_loads.kernarg_preload_loads_can_discard_first_stage_waits(
                                    ki,
                                    self,
                                )
                    ):
                        mxopt.kernarg_preload_loads.kernarg_preload_loads_discard_first_stage_waits(byId, em)
                    acceptedPreloop=getattr(self,'_mxfp8AcceptedPreloop',False)
                    if acceptedPreloop and em.opType=='skip':
                        em.instructions=[]
                    if (mxopt.enabled(self.kernel, 'preshuffle-to-registers')
                            and mxopt.preshuffle_to_registers.preshuffle_to_registers_can_skip_preloop_lr(
                            self,
                            em,
                            acceptedPreloop,
                        )
                    ):
                        continue
                    if (mxopt.enabled(self.kernel, 'kernarg-preload-loads', exclude_variants=('mt16',))
                    ):
                        mxopt.kernarg_preload_loads.kernarg_preload_loads_track_preloaded_requests(
                            acceptedPreloop,
                            em,
                            ki,
                            self,
                        )
                if (mxopt.enabled(self.kernel,'preshuffle-to-registers')
                        and mxopt.preshuffle_to_registers.preshuffle_to_registers_n2048_pipeline_gate(self.kernel)):
                    mxopt.preshuffle_to_registers.preshuffle_to_registers_n2048_prepare_group(self,emitted_group,unroll_iter)

                if mxopt.enabled(self.kernel, 'preshuffle-to-registers') and mxopt.preshuffle_to_registers.preshuffle_to_registers_n512_gate(self.kernel, 'A'):
                    mxopt.preshuffle_to_registers.preshuffle_to_registers_n512_prepare_group(self, emitted_group, unroll_iter)

from ...Components.Subtile import mxopt

from tensilelite.Components.Subtile.mxopt.aihpblas_5999_compact_scales import aihpblas_5999_compact_scales_is_compact_subtile

from tensilelite.Components.Subtile.mxopt.common import common_has_a_panel
