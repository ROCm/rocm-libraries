// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/WmmaFlipPlacementPass.hpp"

#include <algorithm>
#include <bitset>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"

#define DEBUG_TYPE "WmmaFlipPlacementPass"

namespace {
using namespace stinkytofu;

constexpr unsigned kNumVgprs = 1024;
constexpr int kMaxDscnt = 63;    // largest s_wait_dscnt count
constexpr int kNoBound = 1000;   // no wait seen: any number of ds_loads may be in flight
constexpr int kReplayTrips = 3;  // trips replayed after the entry; the state repeats after one
using VgprSet = std::bitset<kNumVgprs>;
using Seq = std::vector<StinkyInstruction*>;

std::vector<unsigned> vgprs(const std::vector<StinkyRegister>& regs) {
    std::vector<unsigned> out;
    for (const auto& r : regs)
        if (r.isRegister() && r.reg.type == RegType::V)
            for (unsigned i = 0; i < r.reg.num; ++i)
                if (r.reg.idx + i < kNumVgprs) out.push_back(r.reg.idx + i);
    return out;
}

/// The VGPR an in-place `v_xor_b32 v, <sgpr or literal>, v` flips, -1 for anything else.
int flippedVgpr(const StinkyInstruction& inst) {
    if (inst.getUnifiedOpcode() != GFX::v_xor_b32) return -1;
    const auto d = vgprs(inst.getDestRegs());
    const auto s = vgprs(inst.getSrcRegs());
    return d.size() == 1 && s.size() == 1 && d[0] == s[0] ? static_cast<int>(d[0]) : -1;
}

bool isFlip(const StinkyInstruction& inst) {
    return flippedVgpr(inst) >= 0;
}

bool isDscntWait(const StinkyInstruction& inst) {
    return inst.getUnifiedOpcode() == GFX::s_wait_dscnt;
}

int dscntOf(const StinkyInstruction& inst) {
    const auto& srcs = inst.getSrcRegs();
    return !srcs.empty() && srcs[0].dataType == StinkyRegister::Type::LiteralInt
               ? srcs[0].getLiteralInt()
               : 0;
}

/// Instructions that need every earlier ds_load to have finished.
bool needsDrain(const StinkyInstruction& inst) {
    return isBarrier(inst) || isTensorOp(inst) || isDSWrite(inst) || isDSAtomic(inst);
}

const std::string* labelOf(const StinkyInstruction& inst) {
    if (!isLabel(inst)) return nullptr;
    const auto* ld = inst.getModifier<LabelData>();
    return ld ? &ld->label : nullptr;
}

/// Label \p inst jumps to, empty when it does not jump or the label is unknown. A long branch is an
/// s_setpc_b64 that carries its label.
std::string jumpLabel(const StinkyInstruction& inst) {
    if (isBranch(inst) && !isIndirectBranch(inst)) return getBranchTarget(inst);
    if (isIndirectBranch(inst))
        if (const auto* ld = inst.getModifier<LabelData>()) return ld->label;
    return "";
}

bool isJump(const StinkyInstruction& inst) {
    return isBranch(inst) || isIndirectBranch(inst);
}

/// Control never continues with the next instruction.
bool endsFlow(const StinkyInstruction& inst) {
    return isUnconditionalBranch(inst) || isIndirectBranch(inst) || isEndOfFunction(inst);
}

/// The function's instructions in layout order, with its labels and branches.
struct Layout {
    Seq seq;
    std::unordered_map<std::string, size_t> label;    // label -> position of what follows it
    std::unordered_map<std::string, Seq> branchesTo;  // label -> branches to it
    std::unordered_map<const StinkyInstruction*, size_t> pos;

    explicit Layout(Function& func) {
        for (BasicBlock& bb : func) {
            if (!bb.getLabel().empty()) label.emplace(bb.getLabel(), seq.size());
            for (IRBase& node : bb) {
                auto* inst = dyn_cast<StinkyInstruction>(&node);
                if (inst == nullptr) continue;
                if (const std::string* l = labelOf(*inst)) label.emplace(*l, seq.size());
                if (isJump(*inst)) branchesTo[jumpLabel(*inst)].push_back(inst);
                pos[inst] = seq.size();
                seq.push_back(inst);
            }
        }
    }

    std::optional<size_t> target(const StinkyInstruction& branch) const {
        auto it = label.find(jumpLabel(branch));
        return it == label.end() ? std::nullopt : std::optional<size_t>(it->second);
    }
};

/// A place where control enters the loop from outside.
struct Entry {
    size_t at;                  // position in the loop
    StinkyInstruction* branch;  // the branch that enters; nullptr: the loop top is fallen into
};

struct Loop {
    size_t begin, end;  // layout positions [begin, end); end - 1 is the back-edge branch
    Seq seq;
    std::vector<Entry> entries;
};

/// The outcome of the placement: the loop in its new order, and what each entry has to flip.
struct Placement {
    Seq seq;
    std::vector<std::vector<unsigned>> entryFlips;
};

class LoopPlacer {
   public:
    LoopPlacer(const Layout& layout, Loop loop, const WmmaFlipPlacementOptions& opt)
        : layout_(layout), loop_(std::move(loop)), opt_(opt) {}

    /// Why the loop cannot be handled, empty when it can.
    std::string analyze() {
        for (StinkyInstruction* inst : loop_.seq) {
            if (isMatrixInstruction(*inst)) ++numWmmas_;
            if (isIndirectBranch(*inst) || isCall(*inst)) return "indirect control flow";
            for (const auto& r : inst->getDestRegs())
                if (r.isRegister() && isExecRegType(r.reg.type)) return "EXEC changes in the loop";
            if (int r = flippedVgpr(*inst); r >= 0) flipped_.set(r);
            if (isDSRead(*inst))
                for (unsigned r : vgprs(inst->getDestRegs())) loaded_.set(r);
        }
        if (numWmmas_ == 0 || flipped_.none()) return "no operand flip";
        // A mask that toggles per K step ties each flip to its place; the replay does not see it.
        if (std::string why = checkMasks(); !why.empty()) return why;
        if ((flipped_ & ~loaded_).any()) return "a flipped operand is not loaded in the loop";
        for (StinkyInstruction* inst : loop_.seq) {
            if (isMatrixInstruction(*inst) || isFlip(*inst)) continue;
            for (unsigned r : vgprs(inst->getSrcRegs()))
                if (flipped_[r]) return "a flipped operand is read by something else than a WMMA";
        }
        if (std::string why = checkBranches(); !why.empty()) return why;
        if (loop_.entries.empty()) return "no entry found";
        return checkAfterLoop();
    }

    std::optional<Placement> place() {
        std::map<size_t, Seq> at;  // WMMA number in the trip -> flips in front of it
        if (!planFlips(at)) return std::nullopt;
        Placement p;
        size_t w = 0;
        for (StinkyInstruction* inst : loop_.seq) {
            if (isFlip(*inst)) continue;
            if (isMatrixInstruction(*inst)) {
                if (auto it = at.find(w); it != at.end())
                    p.seq.insert(p.seq.end(), it->second.begin(), it->second.end());
                ++w;
            }
            p.seq.push_back(inst);
        }
        for (const Entry& e : loop_.entries) {
            p.entryFlips.push_back(entryFlips(p.seq, e));
            if (replay(loop_.seq, e, {}) != replay(p.seq, e, p.entryFlips.back()))
                return std::nullopt;
        }
        return p;
    }

    /// The ds_loads before the loop, seen from one of its entries.
    struct LoadHistory {
        std::vector<int>
            age;       // per VGPR: ds_loads known to be issued after its own; never too large
        int inFlight;  // ds_loads that can still be in flight; never too small
    };

    /// Counting stops where another path may join.
    LoadHistory historyBefore(const Entry& e) const {
        LoadHistory h{std::vector<int>(kNumVgprs, -1), kNoBound};
        int n = 0;
        for (size_t i = e.branch ? layout_.pos.at(e.branch) : loop_.begin; i-- > 0;) {
            const StinkyInstruction& inst = *layout_.seq[i];
            if (endsFlow(inst)) break;
            if (const std::string* l = labelOf(inst)) {
                if (!skipsNoLoad(*l, i)) break;
            } else if (isDscntWait(inst)) {
                h.inFlight = std::min(h.inFlight, dscntOf(inst) + n);
            } else if (isDSRead(inst)) {
                for (unsigned r : vgprs(inst.getDestRegs()))
                    if (h.age[r] < 0) h.age[r] = n;
                ++n;
            }
        }
        for (int& a : h.age)
            if (a < 0) a = n;
        return h;
    }

    const Loop& loop() const {
        return loop_;
    }

    /// The last instruction in front of the loop.
    StinkyInstruction* beforeLoop() const {
        return layout_.seq[loop_.begin - 1];
    }

    const VgprSet& loaded() const {
        return loaded_;
    }

    /// VGPRs that only code outside the loop loads. Such a load can be in flight at an entry.
    VgprSet loadedOutside() const {
        VgprSet out;
        for (const StinkyInstruction* inst : layout_.seq)
            if (isDSRead(*inst))
                for (unsigned r : vgprs(inst->getDestRegs())) out.set(r);
        return out & ~loaded_;
    }

   private:
    /// All flips use the same mask, and nothing in the loop writes it.
    std::string checkMasks() const {
        const StinkyRegister* mask = nullptr;
        for (const StinkyInstruction* inst : loop_.seq) {
            if (!isFlip(*inst)) continue;
            for (const auto& r : inst->getSrcRegs()) {
                if (r.isRegister() && r.reg.type == RegType::V) continue;
                if (mask != nullptr && !(*mask == r)) return "the flips use different masks";
                mask = &r;
            }
        }
        if (mask == nullptr || !mask->isRegister()) return "";
        const auto& m = mask->reg;
        for (const StinkyInstruction* inst : loop_.seq)
            for (const auto& r : inst->getDestRegs())
                if (r.isRegister() && r.reg.type == m.type && r.reg.idx < m.idx + m.num &&
                    m.idx < r.reg.idx + r.reg.num)
                    return "the flip mask changes in the loop";
        return "";
    }

    /// Branches inside the loop may only leave it, close it, or skip code without VALUs and loads.
    std::string checkBranches() const {
        for (size_t i = 0; i < loop_.seq.size(); ++i) {
            const StinkyInstruction& inst = *loop_.seq[i];
            if (!isBranch(inst)) continue;
            const auto t = layout_.target(inst);
            if (!t) return "a branch target is unknown";
            if (*t < loop_.begin || *t >= loop_.end || i + 1 == loop_.seq.size()) continue;
            if (*t <= loop_.begin + i) return "nested loop";
            for (size_t j = loop_.begin + i; j < *t; ++j)
                if (isVectorALU(*layout_.seq[j]) || isMatrixInstruction(*layout_.seq[j]) ||
                    isDSAccess(*layout_.seq[j]))
                    return "a branch skips a VALU or a ds_load";
        }
        return "";
    }

    /// Every branch to label \p l (at position \p at) comes from just before it and skips no
    /// ds_load or wait.
    bool skipsNoLoad(const std::string& l, size_t at) const {
        auto it = layout_.branchesTo.find(l);
        if (it == layout_.branchesTo.end()) return true;
        for (const StinkyInstruction* br : it->second) {
            const size_t from = layout_.pos.at(br);
            if (from > at) return false;
            for (size_t j = from; j < at; ++j)
                if (isDSRead(*layout_.seq[j]) || isDscntWait(*layout_.seq[j]) ||
                    endsFlow(*layout_.seq[j]))
                    return false;
        }
        return true;
    }

    /// Code after the loop must not read a VGPR the loop loads: its flip state there may change.
    std::string checkAfterLoop() const {
        std::vector<std::pair<size_t, VgprSet>> work;
        for (StinkyInstruction* inst : loop_.seq)
            if (isBranch(*inst))
                if (size_t t = *layout_.target(*inst); t < loop_.begin || t >= loop_.end)
                    work.emplace_back(t, loaded_);
        work.emplace_back(loop_.end, loaded_);
        std::unordered_map<size_t, VgprSet> seen;
        while (!work.empty()) {
            auto [i, live] = work.back();
            work.pop_back();
            VgprSet& s = seen[i];
            if ((live & ~s).none()) continue;
            s |= live;
            for (; i < layout_.seq.size() && live.any(); ++i) {
                const StinkyInstruction& inst = *layout_.seq[i];
                if (isCall(inst)) return "a call after the loop";
                for (unsigned r : vgprs(inst.getSrcRegs()))
                    if (live[r])
                        return "v" + std::to_string(r) + " is read after the loop at " +
                               std::to_string(i);
                for (unsigned r : vgprs(inst.getDestRegs())) live.reset(r);
                if (isJump(inst)) {
                    const auto t = layout_.target(inst);
                    if (!t) return "unknown branch target " + jumpLabel(inst);
                    work.emplace_back(*t, live);
                }
                if (endsFlow(inst)) break;
            }
        }
        return "";
    }

    /// Windows (in front of WMMA w of the trip) where the queue should fill: the last clearWindows
    /// before each barrier wait and each stage end. Shorter gaps between them are closed.
    std::vector<bool> clearWindows() const {
        const int n = static_cast<int>(numWmmas_);
        const int c = std::min(opt_.clearWindows, n);
        std::vector<bool> clear(n, false);
        int w = 0;
        std::set<int> marks;
        for (StinkyInstruction* inst : loop_.seq) {
            if (isMatrixInstruction(*inst)) ++w;
            const bool stageEnd = isBranch(*inst) && [&] {
                const size_t t = *layout_.target(*inst);
                return t < loop_.begin || t >= loop_.end || inst == loop_.seq.back();
            }();
            if (!isBarrierWait(*inst) && !stageEnd) continue;
            for (int k = w - c; k < w; ++k) clear[((k % n) + n) % n] = true;
            marks.insert(w);
        }
        for (auto a = marks.begin(); a != marks.end() && std::next(a) != marks.end(); ++a) {
            const int gapEnd = *std::next(a) - c;
            if (gapEnd > *a && gapEnd - *a < c)
                for (int k = *a; k < gapEnd; ++k) clear[k % n] = true;
        }
        return clear;
    }

    /// Chooses the window of every flip on an unrolled loop and returns the steady trip.
    bool planFlips(std::map<size_t, Seq>& at) const {
        struct Flip {
            StinkyInstruction* inst;
            long earliest;  // first window behind the load and the last use before the flip
            long use = -1;  // first WMMA that reads the flipped operand
        };
        constexpr int kTrips = 4, kSteady = 2;
        const long n = static_cast<long>(numWmmas_);
        std::vector<Flip> flips;
        std::unordered_map<unsigned, size_t> open;
        std::unordered_map<unsigned, long> ready;
        long w = 0;
        for (int trip = 0; trip < kTrips; ++trip)
            for (StinkyInstruction* inst : loop_.seq) {
                if (int r = flippedVgpr(*inst); r >= 0) {
                    if (open.count(r)) return false;  // flipped twice without a use
                    auto it = ready.find(r);
                    open[r] = flips.size();
                    flips.push_back({inst, it == ready.end() ? 0 : it->second});
                } else if (isDSRead(*inst)) {
                    for (unsigned r : vgprs(inst->getDestRegs())) ready[r] = w + opt_.loadLeadWmmas;
                } else if (isMatrixInstruction(*inst)) {
                    for (unsigned r : vgprs(inst->getSrcRegs())) {
                        if (!flipped_[r]) continue;
                        if (auto it = open.find(r); it != open.end()) {
                            flips[it->second].use = w;
                            open.erase(it);
                        }
                        ready[r] = std::max(ready[r], w + 1);
                    }
                    ++w;
                }
            }

        // One tile = the flips with the same first use; it is ready when its last load is.
        std::map<long, std::vector<Flip>> tiles;
        for (const Flip& f : flips)
            if (f.use >= 0) tiles[f.use].push_back(f);
        const std::vector<bool> clear = clearWindows();
        std::map<long, Seq> slots;
        for (auto& [use, tile] : tiles) {
            std::stable_sort(tile.begin(), tile.end(), [](const Flip& a, const Flip& b) {
                return flippedVgpr(*a.inst) < flippedVgpr(*b.inst);
            });
            long lo = 0;
            for (const Flip& f : tile) lo = std::max(lo, f.earliest);
            // Loads close to the use: take what is left behind them.
            if (lo > use) lo = std::max(0L, lo - opt_.loadLeadWmmas + 1);
            size_t next = 0;
            const auto fill = [&](long window) {
                Seq& s = slots[window];
                while (next < tile.size() && static_cast<int>(s.size()) < opt_.maxPerWindow)
                    s.push_back(tile[next++].inst);
            };
            for (long k = lo; k <= use && next < tile.size(); ++k)
                if (!clear[k % n]) fill(k);
            for (long k = use; k >= lo && next < tile.size(); --k) fill(k);
            while (next < tile.size()) slots[use].push_back(tile[next++].inst);
        }
        size_t placed = 0, wanted = 0;
        for (StinkyInstruction* inst : loop_.seq) wanted += isFlip(*inst);
        std::set<StinkyInstruction*> once;
        for (const auto& [k, s] : slots)
            if (k >= kSteady * n && k < (kSteady + 1) * n) {
                at[k - kSteady * n] = s;
                placed += s.size();
                once.insert(s.begin(), s.end());
            }
        return placed == wanted && once.size() == wanted;
    }

    /// Flips seen by each VGPR since its load, at entry \p e on a steady trip (mod 2).
    VgprSet flipsAt(const Seq& seq, const Entry& e) const {
        VgprSet odd;
        for (int trip = 0; trip < 2; ++trip)
            for (StinkyInstruction* inst : seq) {
                if (trip == 1 && inst == loop_.seq[e.at]) return odd;
                if (int r = flippedVgpr(*inst); r >= 0)
                    odd.flip(r);
                else if (isDSRead(*inst))
                    for (unsigned d : vgprs(inst->getDestRegs())) odd.reset(d);
            }
        return odd;
    }

    /// The flips entry \p e needs so the new order continues with the operands it expects:
    /// the difference to the old order, for operands a WMMA still reads before their next load.
    std::vector<unsigned> entryFlips(const Seq& seq, const Entry& e) const {
        const VgprSet diff = flipsAt(loop_.seq, e) ^ flipsAt(seq, e);
        VgprSet live = flipped_;
        std::set<unsigned> out;
        bool on = false;
        for (int trip = 0; trip < 2; ++trip)
            for (StinkyInstruction* inst : loop_.seq) {
                on |= inst == loop_.seq[e.at];
                if (!on) continue;
                if (isDSRead(*inst))
                    for (unsigned r : vgprs(inst->getDestRegs())) live.reset(r);
                else if (isMatrixInstruction(*inst))
                    for (unsigned r : vgprs(inst->getSrcRegs()))
                        if (live[r] && diff[r]) out.insert(r);
            }
        return {out.begin(), out.end()};
    }

    /// Operand values every VALU and ds_load sees from entry \p e on, as hashes.
    std::vector<uint64_t> replay(const Seq& seq, const Entry& e,
                                 const std::vector<unsigned>& flips) const {
        constexpr uint64_t kFlip = 0x9e3779b97f4a7c15ull;
        const auto mix = [](uint64_t h, uint64_t v) {
            h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            h *= 0xbf58476d1ce4e5b9ull;
            return h ^ (h >> 31);
        };
        std::vector<uint64_t> value(kNumVgprs);
        for (unsigned r = 0; r < kNumVgprs; ++r) value[r] = mix(1, r);
        for (unsigned r : flips) value[r] ^= kFlip;
        std::vector<uint64_t> trace;
        bool on = false;
        uint64_t serial = 0;
        for (int trip = 0; trip <= kReplayTrips; ++trip)
            for (StinkyInstruction* inst : seq) {
                on |= inst == loop_.seq[e.at];
                if (!on) continue;
                if (int r = flippedVgpr(*inst); r >= 0) {
                    value[r] ^= kFlip;
                    continue;
                }
                const auto dst = vgprs(inst->getDestRegs());
                const auto src = vgprs(inst->getSrcRegs());
                if (dst.empty() && src.empty()) continue;
                // The serial number stands for everything but the VGPR operands: the order of
                // these instructions does not change.
                uint64_t h = mix(++serial, layout_.pos.at(inst));
                for (unsigned r : src) h = mix(h, value[r]);
                trace.push_back(h);
                for (size_t i = 0; i < dst.size(); ++i) value[dst[i]] = mix(h, i + 1);
            }
        return trace;
    }

    const Layout& layout_;
    Loop loop_;
    const WmmaFlipPlacementOptions& opt_;
    size_t numWmmas_ = 0;
    VgprSet flipped_, loaded_;
};

/// ds_loads in flight along one path: the age of each VGPR's load and the bound the last waits
/// give.
struct DsState {
    long loads = 0;
    std::vector<long> issued = std::vector<long>(kNumVgprs, -1000000);
    int bound = kNoBound;

    void onLoad(const StinkyInstruction& inst) {
        ++loads;
        bound = std::min(bound + 1, kNoBound);
        for (unsigned r : vgprs(inst.getDestRegs())) issued[r] = loads;
    }
    long age(unsigned r) const {
        return loads - issued[r];
    }
};

struct WaitToInsert {
    StinkyInstruction* before;
    int count;
};

/// The s_wait_dscnt of the new order. \p dropped: waits of the old order that only served a VALU.
/// A wait in front of anything else stays.
class WaitPlanner {
   public:
    WaitPlanner(const LoopPlacer& placer, const Placement& placement)
        : placer_(placer),
          placement_(placement),
          outside_(placer.loadedOutside()),
          tracked_(placer.loaded() | outside_) {}

    void run() {
        const Seq& old = placer_.loop().seq;
        for (size_t i = 0; i < old.size(); ++i) {
            if (!isDscntWait(*old[i])) continue;
            size_t j = i + 1;
            while (j < old.size() && isDscntWait(*old[j])) ++j;
            if (j < old.size() && (isMatrixInstruction(*old[j]) || isFlip(*old[j])))
                dropped.insert(old[i]);
        }
        const std::set<const StinkyInstruction*> drained = drainedPoints(old);

        std::vector<DsState> paths(1);
        for (StinkyInstruction* inst : placement_.seq)
            if (isDSRead(*inst)) paths[0].onLoad(*inst);
        paths[0].bound = kNoBound;
        // The first path stands for every trip but the one a loop entry starts. A load from
        // before the loop is then as old as that entry's part of a trip makes it.
        for (const Entry& e : placer_.loop().entries) {
            const DsState s = entryState(e);
            long after = 0;
            bool on = false;
            for (const StinkyInstruction* inst : placement_.seq) {
                on |= inst == placer_.loop().seq[e.at];
                after += on && isDSRead(*inst);
            }
            for (unsigned r = 0; r < kNumVgprs; ++r)
                if (outside_[r])
                    paths[0].issued[r] =
                        std::max(paths[0].issued[r], paths[0].loads - after - s.age(r));
        }
        const auto wait = [&](StinkyInstruction* before, int count) {
            inserts.push_back({before, count});
            for (DsState& p : paths) p.bound = std::min(p.bound, count);
        };
        for (StinkyInstruction* inst : placement_.seq) {
            for (const Entry& e : placer_.loop().entries)
                if (inst == placer_.loop().seq[e.at]) paths.push_back(entryState(e));
            if (dropped.count(inst)) continue;
            if (isDscntWait(*inst)) {
                for (DsState& p : paths) p.bound = std::min(p.bound, dscntOf(*inst));
                continue;
            }
            if (isVectorALU(*inst) || isMatrixInstruction(*inst)) {
                // Each path needs its own count; one wait has to satisfy all of them.
                int count = kNoBound;
                for (const DsState& p : paths) {
                    long need = kNoBound;
                    for (const auto& regs : {vgprs(inst->getSrcRegs()), vgprs(inst->getDestRegs())})
                        for (unsigned r : regs)
                            if (tracked_[r]) need = std::min(need, p.age(r));
                    if (need <= kMaxDscnt && need < p.bound)
                        count = std::min(count, static_cast<int>(need));
                }
                if (count != kNoBound) wait(inst, count);
            } else if (drained.count(inst)) {
                bool done = true;
                for (const DsState& p : paths) done &= p.bound == 0;
                if (!done) wait(inst, 0);
            }
            if (isDSRead(*inst))
                for (DsState& p : paths) p.onLoad(*inst);
        }
    }

    std::set<StinkyInstruction*> dropped;
    std::vector<WaitToInsert> inserts;

   private:
    /// Where the old order had no ds_load in flight and something may rely on it.
    std::set<const StinkyInstruction*> drainedPoints(const Seq& old) const {
        std::set<const StinkyInstruction*> out;
        int bound = kNoBound;
        for (int trip = 0; trip < 2; ++trip)
            for (StinkyInstruction* inst : old) {
                if (isDscntWait(*inst)) bound = std::min(bound, dscntOf(*inst));
                if (bound == 0 && (needsDrain(*inst) || isBranch(*inst))) out.insert(inst);
                if (isDSRead(*inst)) bound = std::min(bound + 1, kNoBound);
            }
        return out;
    }

    DsState entryState(const Entry& e) const {
        DsState s;
        const LoopPlacer::LoadHistory h = placer_.historyBefore(e);
        s.bound = h.inFlight;
        for (unsigned r = 0; r < kNumVgprs; ++r)
            if (tracked_[r]) s.issued[r] = -h.age[r];
        return s;
    }

    const LoopPlacer& placer_;
    const Placement& placement_;
    const VgprSet outside_, tracked_;
};

class WmmaFlipPlacementPass : public StinkyInstPass {
   public:
    static char ID;

    explicit WmmaFlipPlacementPass(WmmaFlipPlacementOptions options) : options_(options) {}

    const char* getName() const override {
        return "WmmaFlipPlacementPass";
    }

    PassID getPassID() const override {
        return &WmmaFlipPlacementPass::ID;
    }

    PreservedAnalyses run(Function& func, PassContext& passCtx, AnalysisManager& /*AM*/) override {
        if (options_.clearWindows <= 0) return preserveCFGAnalyses();
        const auto& arch = passCtx.getGemmTileConfig().arch;
        archId_ = getGfxArchID(arch[0], arch[1], arch[2]);
        std::optional<Layout> layout(std::in_place, func);
        for (const StinkyInstruction* backEdge : backEdges(*layout)) {
            // A placed loop has other waits than before, and the old ones are freed.
            if (!layout) layout.emplace(func);
            std::optional<Loop> loop = loopEndingAt(*layout, layout->pos.at(backEdge));
            if (!loop) continue;
            const size_t begin = loop->begin;
            LoopPlacer placer(*layout, std::move(*loop), options_);
            std::string why = placer.analyze();
            std::optional<Placement> placement;
            if (why.empty()) {
                placement = placer.place();
                if (!placement) why = "no placement with the same data flow";
            }
            PASS_DEBUG(std::cerr << "[WmmaFlipPlacementPass] loop at " << begin << ": "
                                 << (why.empty() ? "placed" : why) << "\n");
            if (placement) {
                commit(placer, *placement);
                layout.reset();
            }
        }
        return preserveCFGAnalyses();
    }

   private:
    /// Every branch back to a label. The pass never removes a branch.
    static Seq backEdges(const Layout& layout) {
        Seq out;
        for (size_t i = 0; i < layout.seq.size(); ++i) {
            if (!isBranch(*layout.seq[i])) continue;
            if (const auto t = layout.target(*layout.seq[i]); t && *t <= i)
                out.push_back(layout.seq[i]);
        }
        return out;
    }

    /// The loop that the back-edge at position \p i closes, if it has an operand flip and every
    /// entry can take more of them.
    static std::optional<Loop> loopEndingAt(const Layout& layout, size_t i) {
        const auto t = layout.target(*layout.seq[i]);
        if (!t || *t > i) return std::nullopt;
        Loop loop{*t, i + 1, {}, {}};
        loop.seq.assign(layout.seq.begin() + *t, layout.seq.begin() + i + 1);
        if (std::none_of(loop.seq.begin(), loop.seq.end(),
                         [](const StinkyInstruction* inst) { return isFlip(*inst); }))
            return std::nullopt;
        if (!findEntries(layout, loop)) return std::nullopt;
        return loop;
    }

    /// All ways into \p loop but its back-edge. False if one of them cannot take extra flips.
    static bool findEntries(const Layout& layout, Loop& loop) {
        for (const auto& [name, branches] : layout.branchesTo) {
            auto l = layout.label.find(name);
            if (l == layout.label.end() || l->second < loop.begin || l->second >= loop.end)
                continue;
            for (StinkyInstruction* br : branches) {
                const size_t from = layout.pos.at(br);
                if (from >= loop.begin && from < loop.end) continue;
                // In front of a conditional branch the flips would also reach its other path.
                if (!endsFlow(*br)) return false;
                loop.entries.push_back({l->second - loop.begin, br});
            }
        }
        if (loop.begin > 0) {
            const StinkyInstruction& prev = *layout.seq[loop.begin - 1];
            if (isJump(prev) && !endsFlow(prev)) return false;
            // Fallen into: the flips of the entry need a block of their own in front of the loop.
            if (!endsFlow(prev) && prev.getParent() == layout.seq[loop.begin]->getParent())
                return false;
            if (!endsFlow(prev)) loop.entries.push_back({0, nullptr});
        }
        // The first instruction behind the label marks the entry, so it must stay in place.
        return std::all_of(loop.entries.begin(), loop.entries.end(), [&](const Entry& e) {
            return !isFlip(*loop.seq[e.at]) && !isDscntWait(*loop.seq[e.at]);
        });
    }

    /// \p before == nullptr: at the end of \p bb.
    void insertWait(BasicBlock& bb, StinkyInstruction* before, int count) const {
        AsmIRBuilder builder(bb, archId_);
        StinkyInstruction* w = builder.create(getMCIDByUOp(GFX::s_wait_dscnt, archId_), before);
        w->addSrcReg(StinkyRegister(count));
        SWaitCntData data;
        data.dlcnt = count;
        w->addModifier<SWaitCntData>(data);
    }

    void commit(const LoopPlacer& placer, const Placement& placement) const {
        WaitPlanner waits(placer, placement);
        waits.run();

        // Entries first: they copy a flip of the same register.
        std::unordered_map<unsigned, StinkyInstruction*> flipOf;
        for (StinkyInstruction* inst : placement.seq)
            if (int r = flippedVgpr(*inst); r >= 0) flipOf[r] = inst;
        for (size_t i = 0; i < placement.entryFlips.size(); ++i) {
            const auto& regs = placement.entryFlips[i];
            if (regs.empty()) continue;
            const Entry& e = placer.loop().entries[i];
            const std::vector<int> age = placer.historyBefore(e).age;
            int count = kMaxDscnt;
            for (unsigned r : regs) count = std::min(count, age[r]);
            BasicBlock& bb = *(e.branch ? e.branch : placer.beforeLoop())->getParent();
            insertWait(bb, e.branch, count);
            for (unsigned r : regs)
                bb.insertIR(e.branch ? BasicBlock::iterator(e.branch) : bb.end(),
                            flipOf.at(r)->clone());
        }

        for (size_t i = placement.seq.size(); i-- > 0;) {
            StinkyInstruction* inst = placement.seq[i];
            if (!isFlip(*inst)) continue;
            StinkyInstruction* next = placement.seq[i + 1];  // a loop ends with a branch
            inst->getParent()->removeIR(inst);
            next->getParent()->insertIR(BasicBlock::iterator(next), inst);
        }
        for (const WaitToInsert& w : waits.inserts)
            insertWait(*w.before->getParent(), w.before, w.count);
        for (StinkyInstruction* w : waits.dropped) w->getParent()->eraseIR(BasicBlock::iterator(w));
    }

    WmmaFlipPlacementOptions options_;
    GfxArchID archId_{};
};

char WmmaFlipPlacementPass::ID = 0;
}  // namespace

namespace stinkytofu {
std::unique_ptr<Pass> createWmmaFlipPlacementPass(WmmaFlipPlacementOptions options) {
    return std::make_unique<WmmaFlipPlacementPass>(options);
}
}  // namespace stinkytofu
