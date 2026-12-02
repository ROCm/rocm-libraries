// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <iosfwd>
#include <string>
#include <string_view>
#include <unordered_map>

#include "stinkytofu/Export.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"

namespace stinkytofu {
class BasicBlock;
class Function;
struct StinkyInstruction;

// TODO(next PR): move these gfx1250 HW constants into Gfx1250Formats.def and derive them
// from there; they are duplicated here only to keep this PR self-contained.
/// Global byte offsets for SW prefetch (128*255, then every 32*128).
inline constexpr int64_t kSwPrefetchFirstGlobalByte = int64_t(128) * 255;
inline constexpr int64_t kSwPrefetchSpacingBytes = int64_t(32) * 128;

/// klength simm5: 31 => 32 instruction cache lines (128 B each).
inline constexpr int32_t kSwPrefetchPcRelKlengthImm = 31;

/// Whether a SW instruction prefetch may emit `s_wait_xcnt 0` is decided per run and threaded in
/// as `bool emitXnackWait`. A shader must drain outstanding address translations before an
/// `s_prefetch_inst[_pc_rel]` that could otherwise be caught in an XNACK replay group -- but only
/// where XNACK replay can happen at all, so the relative passes take it from
/// `AsmCapsConfig::enableXnackReplay`. A gfx1250 built for a driver configuration with XNACK off
/// reports false and pays nothing. With it on, relative prefetch uses the hazard pass's
/// single-group model and emits a wait only when an SMEM replay group reaches the insertion site,
/// including across a fall-through block boundary. Absolute prefetch emits a scalar address setup
/// before each burst, which is already a non-memory boundary, so it never emits one. Insertion is
/// additionally gated on opcode availability (`getMCIDByUOp(GFX::s_wait_xcnt) != nullptr`), so it
/// is a no-op off gfx1250.

/// Grid boundary P(k) = kSwPrefetchFirstGlobalByte + k * kSwPrefetchSpacingBytes.
inline constexpr int64_t swPrefetchGridOffset(int64_t k) {
    return kSwPrefetchFirstGlobalByte + k * kSwPrefetchSpacingBytes;
}

/// Sentinel: `SwPrefetchRelPhase1Accum::firstPostCpLayoutByte` when the BB has no post-CP bytes.
inline constexpr int64_t kSwPrefetchNoPerBbGridAnchor = int64_t(-1);

/// Per-BB anchored grid: `P_bb(localK) = bbAnchorGlobal + localK * kSwPrefetchSpacingBytes`
/// (4 KiB steps from the first post-CP byte in the BB). \p bbAnchorGlobal must be ≥ `P(0)` when
/// valid. The original dynamic pass uses global `swPrefetchGridOffset(k)` instead; both are
/// global layout coordinates for ISA lowering.
inline int64_t swPrefetchPerBbAnchorGridOffset(int64_t localK, int64_t bbAnchorGlobal) {
    return bbAnchorGlobal + localK * kSwPrefetchSpacingBytes;
}

/// Even base of the 3 SGPRs (pair + scratch) an abs-prefetch burst at KERNEL
/// ENTRY can write after SGPR compact, once Tensile's reserved triple no longer
/// means anything.
///
/// The block fits inside the range the kernel already declares, so it is free,
/// and sits below the pair InsertInitialUnclausedVmemPass takes, so it leaves the
/// SADDR the prologue just read alone. Both passes ask for the same thing, so
/// neither has to go looking for the other. When nothing fits — a small kernel,
/// or no published dispatch line — falls back above every register named.
///
/// Entry only: mid-kernel, as in the abs-dynamic ladder, a register inside the
/// range may still hold a value.
STINKYTOFU_EXPORT uint32_t absPrefetchEntrySgprBase(const Function& function);

/// Place software prefetch (`s_prefetch_inst_pc_rel`) at fixed global byte
/// boundaries P(k), using one forward IR walk per basic block. See
/// SwInstructionPrefetchRelStaticPass.cpp design comments for anchor, getpc
/// window, and tail-flush rules.
///
/// \p blockGlobalByteOffset  Global layout offset of this BB's first byte.
/// \p emitXnackWait  Allow `s_wait_xcnt 0` before a prefetch whose insertion site needs one; from
///                   `AsmCapsConfig::enableXnackReplay`.
/// \p allowSwPrefetchInsertion  If false, identical walk without IR mutation.
///
/// Neither boolean is defaulted. One of them defaulted would let a call that
/// passes a single `true`/`false` keep compiling while meaning the other thing:
/// which parameter it binds to depends on the order, not on the call site, so
/// the change would be silent.
/// \p debugPassTag  Prefix for optional debug lines (e.g. pass name).
STINKYTOFU_EXPORT void insertSwPrefetchLabels(
    BasicBlock& bb, int64_t blockGlobalByteOffset, GfxArchID archId, std::ostream* dbgOut,
    const std::unordered_map<std::string, int64_t>* asmSetSymbols, bool emitXnackWait,
    bool allowSwPrefetchInsertion, const char* debugPassTag = "SwInstructionPrefetchRelStaticPass");

/// Debug-only: list P(k) grid boundaries that fall in this basic block.
STINKYTOFU_EXPORT void debugPrintSwPrefetchGrid(
    std::ostream& os, const std::string& bbLabel, int64_t blockGlobalStart, int64_t blockBytes,
    const char* debugPassTag = "SwInstructionPrefetchRelStaticPass");

/// Phase 1 (dynamic pass): builds the layout map and the per-BB post-CP byte accumulation
/// (`accumByte`); each BB's value is the max over its predecessors, following forward edges only
/// (loop back-edges excluded). No IR mutation.
struct STINKYTOFU_EXPORT SwPrefetchRelPhase1Accum {
    int64_t totalLayoutBytes = 0;
    std::unordered_map<BasicBlock*, int64_t> layoutStart;
    std::unordered_map<BasicBlock*, int64_t> blockLocalBytes;
    std::unordered_map<BasicBlock*, int64_t> blockLocalBytesPostCp;
    /// Per-BB anchor `A(bb)`: global layout offset of each BB's first post-CP byte
    /// (`max(layoutBefore, P(0))` of the first insn with post-CP bytes), or
    /// `kSwPrefetchNoPerBbGridAnchor` if the BB has none. Measured from real insn layout, so
    /// internal alignment gaps that push the first post-CP insn past `layoutStart` are honored.
    std::unordered_map<BasicBlock*, int64_t> firstPostCpLayoutByte;
    std::unordered_map<BasicBlock*, int64_t> accumByte;
    std::unordered_map<BasicBlock*, int64_t> accumExit;
    /// Global layout offset of each real instruction's first byte (PHI/LABEL omitted).
    std::unordered_map<StinkyInstruction*, int64_t> layoutGlobal;
};

/// Two read-only walks: (1) all BBs in function list order to record layout offsets, then (2) a
/// single CFG reverse-post-order pass that fills `accumByte`. A BB's entry value is the max of its
/// predecessors' exit values, taken only over forward edges — every CFG edge except a loop
/// back-edge (an edge that jumps back to a loop header). Ignoring back-edges makes the propagation
/// acyclic, so one pass suffices and every reachable BB is visited exactly once (no BB is skipped;
/// unreachable BBs default to 0). This does not drop any block's own bytes: a loop body's post-CP
/// bytes are still counted when its BBs are visited — only the back-edge's contribution is not fed
/// back around the cycle.
STINKYTOFU_EXPORT void computeSwPrefetchRelPhase1Accum(
    Function& func, const std::unordered_map<std::string, int64_t>* asmSetSymbols,
    SwPrefetchRelPhase1Accum& out, std::ostream* dbgOut = nullptr,
    const char* debugPassTag = "SwInstructionPrefetchRelDynamicPass",
    bool phase2UsesPerBbAnchorGrid = false);

/// Walk the fixed prefetch grid `P(k) = 32640 + k*4096` across this BB and emit
/// `s_prefetch_inst_pc_rel` at a grid point only when two conditions both hold: (1) the point is
/// past the CP window (`P >= 32640`), and (2) it lies within this BB's accumulated post-CP
/// execution range (so each point is prefetched once, along the path that reaches it).
/// \p bbEntryAccum is Phase-1 `accumByte[bb]` (post-CP bytes accumulated before this BB).
/// \p kNextIn is the first grid index `k` not yet consumed by earlier BBs; the walk runs BB-by-BB
/// in layout order and carries `k` forward, so pass 0 only to start a fresh sweep.
/// \p emitXnackWait is as in `insertSwPrefetchLabels`.
/// Returns number of prefetches inserted in this BB.
STINKYTOFU_EXPORT int insertSwPrefetchLabelsDynamic(
    BasicBlock& bb, int64_t blockGlobalByteOffset, int64_t bbEntryAccum, int64_t kNextIn,
    GfxArchID archId, std::ostream* dbgOut,
    const std::unordered_map<std::string, int64_t>* asmSetSymbols, bool emitXnackWait,
    bool allowSwPrefetchInsertion,
    const char* debugPassTag = "SwInstructionPrefetchRelDynamicPass");

/// Minimum spacing between consecutive hints of the per-BB-anchor walk, carried across basic blocks
/// in layout order (the dynamic pass visits them in that order). Each hint prefetches 32 lines
/// (4 KiB) from its own PC, so a hint less than \p minBytes after the previous one mostly re-requests
/// lines already on their way; in block-dense regions (loop tail, epilogue dispatch) one hint per
/// block start otherwise piles up. Layout order stands in for execution order: a block entered by a
/// jump may not have run the previous hint. That approximation is deliberate: also keeping every hint
/// whose block the previous hint does not dominate (epilogue arms, GSU and edge paths) measured worse
/// on gfx1250 (MXF4 big kernels +4.6%, BF16 +0.6%), because those hints prefetch cold code. Measured
/// as a net win with 2 KiB, together with the entry window.
struct SwPrefetchSpacing {
    int64_t minBytes = 0;           ///< 0 = off
    int64_t lastInsertGlobal = -1;  ///< global layout byte of the last emitted hint; -1 = none yet
    int suppressed = 0;             ///< hints dropped by the rule
    bool tooClose(int64_t p) const {
        return minBytes > 0 && lastInsertGlobal >= 0 && p - lastInsertGlobal < minBytes;
    }
};

/// Prefetch the first \p windowBytes of the kernel at kernel entry: ceil(lines / 32) hints whose
/// offsets point at kernel bytes 0, 4096, ..., where lines = min(windowBytes, kernel bytes) / 128, the
/// same sizing as the CP preload (.amdhsa_inst_pref_size = min(kernel bytes / 128, 255)); the last
/// hint is shortened so nothing past the end of the kernel is prefetched. The relative grid
/// starts at P(0) because the hardware CP preload is meant to cover [0, P(0)); on gfx1250 that preload
/// only happens for the first wave of a new entry PC on a compute unit, so in steady state
/// consecutive workgroups start with nothing prefetched. The hints go before the entry block's first
/// instruction. Every wave issues them; restricting them to wave 0 measured the same. Offsets are
/// filled from the final Phase-1 layout, after insertion.
/// Returns the number of hints inserted (0 when the window is empty).
STINKYTOFU_EXPORT int insertSwPrefetchEntryWindow(
    Function& func, GfxArchID archId, int64_t windowBytes,
    const std::unordered_map<std::string, int64_t>* asmSetSymbols, bool emitXnackWait,
    std::ostream* dbgOut, const char* debugPassTag = "SwInstructionPrefetchRelDynamicPass");

/// Alternate Phase-2 pipeline: same two-condition insert test (with **closed-left** match when
/// `P == bbGridAnchorGlobal == layoutBefore` so `P_bb(0)==A==layoutStart` inserts **before** the
/// first insn at the anchor), opcode, and getpc rules as `insertSwPrefetchLabelsDynamic`, but
/// grid targets are **`bbGridAnchorGlobal + localK * kSwPrefetchSpacingBytes`** (anchor from
/// `SwPrefetchRelPhase1Accum::firstPostCpLayoutByte`), not **`32640 + k * step`**. Phase 1 /
/// `accumByte` unchanged. If `bbGridAnchorGlobal == kSwPrefetchNoPerBbGridAnchor`, inserts nothing.
/// \p spacing  Optional minimum-spacing state shared across the blocks of one walk (see
///              SwPrefetchSpacing); nullptr = every qualifying grid point is emitted.
STINKYTOFU_EXPORT int insertSwPrefetchLabelsDynamicPerBbAnchor(
    BasicBlock& bb, int64_t blockGlobalByteOffset, int64_t bbEntryAccum, int64_t bbGridAnchorGlobal,
    int64_t kLocalNextIn, GfxArchID archId, std::ostream* dbgOut,
    const std::unordered_map<std::string, int64_t>* asmSetSymbols, bool emitXnackWait,
    bool allowSwPrefetchInsertion,
    const char* debugPassTag = "SwInstructionPrefetchRelDynamicPassPerBbAnchor",
    SwPrefetchSpacing* spacing = nullptr);

}  // namespace stinkytofu
