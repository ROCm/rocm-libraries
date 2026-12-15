# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native k-loop-unroll emission hooks."""
from rocisa.instruction import SMovB32, VAddU32, DSLoadB32, SNop, SAddU32, SAddCU32
from rocisa.container import DSModifiers

from rocisa.code import Label, Module
from rocisa.container import sgpr
from rocisa.instruction import SBranch, SCBranchSCC1, SCBranchSCC0, SCmpEQU32, SSubU32
from tensilelite.Components.Subtile import mxopt




from rocisa.instruction import VMovB32
from rocisa.container import vgpr

def k_loop_unroll_clear_one_wave_row_partition(module, rowOffset):
    module.add(VMovB32(dst=vgpr(rowOffset),src=0,comment="native one-wave row partition"))
    return

def k_loop_unroll_initialize_data_stage_bases(module, writer):
    for tc,base in (("A",0),("B",writer.ldsStartOffsetB)):
      module.add(SMovB32(dst=sgpr("LocalWriteBaseAddr"+tc),src=base))
      module.add(SMovB32(dst=sgpr("Swap"+tc),src=base^(base+writer.ldsTotalSize)))
    return module

def k_loop_unroll_initialize_scale_stage_bases(module, writer):
    for tc,base in (("MXSA",writer.ldsStartOffsetMXSA),("MXSB",writer.ldsStartOffsetMXSB)):
      module.add(SMovB32(dst=sgpr("LocalWriteBaseAddr"+tc),src=base))
      module.add(SMovB32(dst=sgpr("Swap"+tc),src=base^(base+writer.ldsTotalSize)))
    return module

def k_loop_unroll_clear_one_wave_scale_partition(module, tiA_, tiB_):
    for ti in (tiA_,tiB_):
      module.add(VMovB32(dst=vgpr(ti.sharedVgprLROffset[0]),src=0,comment="native one-wave scale partition"))


def k_loop_unroll_append_fixed_k_tiles(endLabel, kernel, module, plsin, plsinFusedExitLabel, self, writer):
    if mxopt.variant(kernel, "k-loop-unroll") in ("mt128", "splitk128", "n32"):
        return
    module.add(mxopt.k_loop_unroll.k_loop_unroll_build_fixed_k_tiles(self, writer, kernel, endLabel,
                                           plsinFusedExitLabel if plsin else None))


def k_loop_unroll_build_fixed_k_tiles(self, writer, kernel, endLabel, fusedExitLabel):
    """Unroll one exact five-tile owner using the native scheduler and store.

    The ordinary preloop has already issued its native PGR2 requests and
    populated its PLR tiles. Reuse every emitted dependency atom; only
    replace the loop-back control with three consecutive mainloop copies.
    Other launch shapes keep the original mainloop and tail paths below.
    """

    stages=mxopt.common.common_k_stages(kernel)
    module = Module("Mxfp8FixedFiveTiles")
    fallback = (writer._mxfp8FixedFallbackLabel if mxopt.enabled(kernel, "lds-ring")
                else Label(writer.labels.getNameInc("Mxfp8FixedFiveFallback"), ""))
    checks = ([("Mxfp8EarlyA",1)] if mxopt.enabled(kernel, "kernarg-preload-loads")
              else [("LoopCounterL", stages), ("StreamKLocalStart", 0),
                    ("StreamKLocalEnd", stages), ("SizeI", kernel.get("MxDescriptorM",4096)),
                    ("SizeJ", kernel.get("MxDescriptorN",32)), ("SizesSum", mxopt.common.common_exact_shape_k(kernel))])
    for name, value in ([] if mxopt.enabled(kernel, "lds-ring") else checks):
        module.add(SCmpEQU32(src0=sgpr(name), src1=value))
        module.add(SCBranchSCC0(labelName=fallback.getLabelName()))
    ring = mxopt.enabled(kernel, "lds-ring")
    main, ngll, nll = ((self._mxfp8RingMain, self._mxfp8RingNgll, self._mxfp8RingNll)
                       if ring else (self._emitted_per_unroll, self._ngll_per_unroll, self._nll_per_unroll))
    if (mxopt.enabled(kernel, 'activation-lookahead')
        and mxopt.activation_lookahead.activation_lookahead_load_third_activation_stage_applies(kernel)
    ):
        mxopt.activation_lookahead.activation_lookahead_load_third_activation_stage(module, self, writer)
    # Native preloop leaves GR bases at stage 1; each fixed body's
    # native GR advance selects stage 2, then 3, then 4.
    for tile in range(stages-2):
        ui = tile % self.unroll_factor
        body=self._emitLoop(writer, kernel, "MXFP8_FIXED_MAIN_%u" % tile,
                                  self._mxfp8EarlyMain[tile] if ring else main[ui])
        if mxopt.enabled(kernel, 'cross-tile-lds-prefetch'):
            body = mxopt.cross_tile_lds_prefetch.cross_tile_lds_prefetch_insert_next_weight_half(body, tile, writer)
        module.add(body)
        module.add(SSubU32(dst=sgpr("LoopCounterL"), src0=sgpr("LoopCounterL"), src1=1))
    ngll_ui = (stages-2) % self.unroll_factor
    nll_ui = (stages-1) % self.unroll_factor
    writer._mxfp8FixedStoreOwner=True
    body=self._emitNgllMaybeFused(writer, kernel, "MXFP8_FIXED_NGLL",ngll[ngll_ui])
    if mxopt.enabled(kernel, 'cross-tile-lds-prefetch'):
        mxopt.cross_tile_lds_prefetch.cross_tile_lds_prefetch_append_final_weight_half(body, writer)
    module.add(body)
    module.add(self._emitNllMaybeFused(writer, kernel, "MXFP8_FIXED_NLL",
                                      nll[nll_ui],
                                      fusedExitLabel=fusedExitLabel,
                                      unroll_iter=nll_ui))
    writer._mxfp8FixedStoreOwner=False
    module.add(SBranch(labelName=endLabel.getLabelName()))
    module.add(fallback)
    if mxopt.enabled(kernel, 'mfma-lds-interleave'):
        module = mxopt.mfma_lds_interleave.mfma_lds_interleave_relax_operand_waits(kernel, module)
    return module


def k_loop_unroll_validate_exact_geometry(printRejectionReason, state):
    if mxopt.variant(state, "k-loop-unroll") in ("mt128", "splitk128", "n32"):
        return False
    """Select the assign derived parameters path."""
    return (mxopt.enabled(
        state,
        'k-loop-unroll',
    ) or mxopt.enabled(
        state,
        'specialized-prologue',
    )) and mxopt.specialized_prologue.specialized_prologue_can_assign_derived_parameters(
            printRejectionReason,
            state,
        )


def k_loop_unroll_can_apply_wave_partitionlr_offset(kernel):
    """Select the initialize scale stage bases path."""
    return kernel['NumThreads'] == kernel['WavefrontSize']


def k_loop_unroll_can_skip_one_wave_barrier(self):
    """Select the emit sync path."""
    return self.kernel['NumThreads'] == self.kernel['WavefrontSize'] and (getattr(self, '_mxfp8FixedTile', None) is not None or getattr(self, '_mxfp8AcceptedPreloop', False))


def k_loop_unroll_mt128_main(module, scheduler, writer, kernel, state):
    activation_stage = (mxopt.activation_lookahead.activation_lookahead_mt128_stage
        if mxopt.enabled(kernel, 'activation-lookahead') else lambda state,tile: 98304+tile%4*16384)
    state['unrolled'] = True
    state['fold_activation_lr'] = mxopt.enabled(kernel, 'activation-lookahead')
    for tile in range(22):
        # Constant stage selection removes runtime wraps from the unrolled
        # owner. The SRDs still advance through the original request order.
        for name, value in [('writeA', (tile+2)%3*32768),
                ('writeB', activation_stage(state,tile+state.get('activation_distance',2))),
                ('readA', tile%3*32768), ('readB', activation_stage(state,tile))]:
            if name in ('writeA','readA') and mxopt.enabled(kernel, 'preshuffle-to-registers'):
                continue
            if name in ('readB','writeB') and state['fold_activation_lr']:
                continue
            module.add(SMovB32(dst=sgpr(state[name]), src=value))
        state.update(current_tile=tile, issue_tile=tile+state.get('weight_distance', 2), issue_activation_tile=tile+state.get('activation_distance',2))
        module.add(mxopt.lds_ring.lds_ring_mt128_body(scheduler, writer, kernel, state, True, 12))
    for name, value in [('readA', 22%3*32768), ('readB', activation_stage(state,22))]:
        module.add(SMovB32(dst=sgpr(state[name]), src=value))


def k_loop_unroll_fixed_lr_offset(tile_info, offset):
    """Fold the active fixed activation stage into native DS offset immediates."""
    return offset + getattr(tile_info, "_mxoptFixedLdsReadOffset", getattr(tile_info,"_mxoptMt128LdsReadOffset",0))


def k_loop_unroll_mt128_seed_config(kernel, state):
    if mxopt.enabled(kernel, 'activation-lookahead') and mxopt.enabled(kernel, 'preshuffle-to-registers'):
        state.update(unrolled=True, fold_activation_lr=True)


def k_loop_unroll_splitk128_main(scheduler, writer, kernel, state, distance):
    module = Module("k-loop-unroll five fixed split-K tiles")
    iterations = 20//(5 if mxopt.enabled(kernel, "five-way-split-k") else 4)
    for tile in range(iterations):
        state.update(read_bank=tile%4,issue_bank=(tile+distance)%4)
        state["scale_tile"] = tile
        refill = tile+distance<iterations and not (tile == 0 and mxopt.enabled(kernel, "entry-fill"))
        state["read_tile"] = tile
        if "fixed_lr" not in state:
            module.add(SMovB32(dst=sgpr(state["read"]),src=tile%3*state.get("stage_bytes",33792)))
        if refill:
            module.add(SMovB32(dst=sgpr(state["write"]),src=(tile+distance)%3*state.get("stage_bytes",33792)))
        module.add(mxopt.lds_ring.lds_ring_splitk128_body(scheduler,writer,kernel,state,
            refill,tile<iterations-1,distance if refill else (3 if tile == 0 and mxopt.enabled(kernel, "entry-fill") else iterations-tile)))
    return module


def k_loop_unroll_splitk128_prepare(scheduler, writer, state):
    """Precompute the three fixed-stage operand addresses once."""
    module = Module("k-loop-unroll split-K fixed LR addresses")
    v = writer.vgprPool.checkOut(16, tag="mxopt fixed split-K local reads", preventOverflow=False)
    state["fixed_lr"] = v
    state["read_tile"] = 0
    for stage in range(3):
        for tensor, index in (("A", 0), ("B", 2)):
            for i, source in enumerate(scheduler._emitter.tileInfoMap[tensor].sharedVgprLROffset):
                module.add(VAddU32(dst=vgpr(v+stage*4+index+i),src0=stage*state.get("stage_bytes",33792),src1=vgpr(source)))
    if state.get("scale_preload"):
        for tensor, target in (("SA",v+12),("SB",v+13)):
            mxopt.scale_preload.scale_preload_splitk128_read(module,state,tensor,target)
    return module


def k_loop_unroll_splitk128_addresses(state, tensor):
    base = state["fixed_lr"]
    if tensor in ("SA", "SB"):
        return [base+12+(tensor == "SB")]
    base += state["read_tile"]%3*4+(2 if tensor == "B" else 0)
    return [base,base+1]


def k_loop_unroll_splitk128_scale_read(module, state, tensor, address):
    if tensor == 'SA' and 'compact_weight_scales' in state:
        mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_split_read(module, state)
        return
    offset = state["read_tile"]*256 if state.get("scale_preload") else 0
    module.add(DSLoadB32(dst=vgpr(state["fixed_lr"]+14+(tensor == "SB")),
        src=vgpr(address),ds=DSModifiers(offset=offset)))


def k_loop_unroll_splitk128_scale_use(module, scheduler, state):
    if 'compact_weight_scales' in state:
        mxopt.aihpblas_5999_compact_scales.aihpblas_5999_compact_scales_split_extract(module, state)
    for tensor, index in (("SA",0),("SB",1)):
        tiles = scheduler._emitter.vgprTilesSA if tensor == "SA" else scheduler._emitter.vgprTilesSB
        destination = list(tiles[0])[0]
        module.add(VMovB32(dst=vgpr(destination),src=vgpr(state["fixed_lr"]+14+index)))
    module.add(SNop(1))


def k_loop_unroll_splitk128_write_origin(module, state, tile):
    """The fixed schedule supplies each write stage without a runtime wrap."""
    module.add(SMovB32(dst=sgpr(state["write"]),src=tile%3*state.get("stage_bytes",33792)))


def k_loop_unroll_splitk128_spread(state, groups):
    return "fixed_lr" in state and state.get("scale_preload") and len(groups) == 8


def k_loop_unroll_splitk128_advance_spread(module, tensor):
    step = 4096 if tensor == "A" else 256
    module.add(SAddU32(dst=sgpr("Srd"+tensor),src0=sgpr("Srd"+tensor),src1=step))
    module.add(SAddCU32(dst=sgpr("Srd"+tensor+"+1"),src0=sgpr("Srd"+tensor+"+1"),src1=0))


def k_loop_unroll_mt256_main(kernel, normal, scheduler, writer, bodies):
    """Four native main bodies with the original NGLL/NLL fused-store tail."""
    if not mxopt.common.common_mt256_config(kernel):
        return normal
    out = Module('MT256 four-copy K loop')
    generic = Label(writer.labels.getNameInc('MT256GenericMain'), '')
    begin = Label(writer.labels.getNameInc('MT256FourMain'), '')
    for name,value in [('SizeI',25600),('SizeJ',8192),('SizesSum',6144),
                       ('StreamKLocalStart',0),('StreamKLocalEnd',48)]:
        out.add(SCmpEQU32(src0=sgpr(name),src1=value))
        out.add(SCBranchSCC0(labelName=generic.getLabelName()))
    out.add(begin)
    for tile in range(4):
        # Reuse checked native bodies: develop scheduling consumes logical wait metadata.
        out.add(bodies[tile % 2])
        out.add(SSubU32(dst=sgpr('LoopCounterL'),src0=sgpr('LoopCounterL'),src1=1))
        if tile == 1:
            out.add(SCmpEQU32(src0=sgpr('LoopCounterL'),src1=2))
            out.add(SCBranchSCC1(labelName='label_SkipMainloop'))
    out.add(SBranch(labelName=begin.getLabelName()))
    out.add(generic)
    out.add(normal)
    return out


def k_loop_unroll_is_mt256(kernel):
    """Select this optimization's exact four-wave owner."""
    return (mxopt.variant(kernel, "k-loop-unroll") == "mt256"
            and mxopt.common.common_mt256_config(kernel))
