// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <climits>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "stinkytofu/core/Types.hpp"

namespace stinkytofu {

// Tells the scheduler how many ds_loads to put into each batch of WMMAs. It never picks a
// ds_load: it only says how many the current batch may take.
//
// A batch is `batch` WMMAs, counted from the stage's own start. A ds_load belongs to a stage: it
// can not start before the barrier it reads behind (`start`, a WMMA index) and must be done
// `drain` WMMAs before the barrier it feeds (`end`; INT_MAX = the region end, which needs no
// drain because the loop returns to its start). The barrier is the source of truth: its planned
// window less the drain it was planned with is where its last load goes. The loads of
// a stage are spread over the stage's batches in proportion to the WMMAs they cover: by the end of
// batch k, ceil(loads * min(k * batch, span) / span) are placed (63 loads over 12 full batches:
// 5 5 5 6 ...), so the last batch ends the stage. A stage whose span is not a multiple of the
// batch width ends in a short batch, which takes a short share (1 WMMA of 25 takes 1 / 25). A
// sparse stage gets a small quota, so its loads leave room for stalls; a dense one a quota above
// what one batch holds at the LDS rate (the LDS credits then throttle it). A batch that began
// behind the stage's even line (a dependency delayed its loads) may take `catchUp` more, so the
// stage closes the gap gradually, or what the stage needs to end on time up to the LDS credits the
// batch has (Manual), or all the stage is behind, so that it ends back on the line (Auto). The
// Manual bound is in credit cycles, not loads: each load holds a credit for its own lifetime, so a
// batch of b64 loads takes about twice as many as a batch of b128 loads, and a mix takes what its
// loads cost. A stage the drain leaves no room for (its end falls at or before its start) has one
// batch: all its loads are released at once, as early as the graph lets them.
// Stages are paced independently: two stages open at the same time each take their own quota. Once
// the region's last WMMA has issued nothing is held.
//
// `start` is the opening barrier's planned window. noteOpen() moves it to where that barrier
// actually issued, when that is later and the stage has not issued a load yet, and recounts the
// batches over the remaining span. The end stays, so the last load is still due at the barrier it
// feeds. A stage whose loads name different opening barriers keeps its plan. noteHeldUntil() does
// the same for every such stage when all ds_loads were held (the WMMA queue fill), and due() says
// a stage has reached its end with loads left.
class DsSpreadPacer {
   public:
    struct Load {
        unsigned nodeId;
        int start;         // WMMA index of the barrier the load waits behind (0 = none)
        int end;           // WMMA index of the barrier it feeds (INT_MAX = the region end)
        int earliest = 0;  // WMMA count the graph lets it issue at the soonest
        int drain = 0;     // WMMAs its barrier keeps for the last load to return
        // DAG node of the barrier that sets `start` (UINT_MAX = none). Loads of one stage that
        // name different barriers leave the stage without one, so a late barrier cannot move
        // loads that do not wait behind it.
        unsigned opener = UINT_MAX;
        int credit = 0;  // cycles the load holds an LDS read credit
    };

    // A stage the LDS rate can not finish by its end: its loads need `needed` WMMAs from its start
    // at cyclesPerLoad, but it has end - start. Its last load lands late, whatever the pace.
    struct RateLimited {
        int start;
        int end;
        int total;
        int needed;
    };
    const std::vector<RateLimited>& rateLimited() const {
        return rateLimited_;
    }
    // One line per planned stage: the window it spreads over, its loads, and the batches it got.
    // `batches == 1` is the collapsed case -- every load of that stage is released at once.
    std::string planSummary() const {
        std::ostringstream os;
        for (const Stage& st : stages_)
            os << "  stage [" << st.start << ", " << st.end << ") loads=" << st.total
               << " batches=" << st.batches << " lastDs=" << st.lastDs
               << " perBatch=" << (st.batches > 0 ? (st.total + st.batches - 1) / st.batches : 0)
               << (st.batches <= 1 ? "  <<< COLLAPSED (all at once)" : "") << "\n";
        return os.str();
    }
    // The debug warning for a rate-limited stage, at the rate the stage was planned with.
    static std::string rateLimitedMessage(const RateLimited& r, int cyclesPerLoad) {
        std::ostringstream os;
        os << "stage [" << r.start << ", " << r.end << ") has " << r.total << " ds_loads that need "
           << r.needed << " WMMAs at " << cyclesPerLoad << " cycles per load but has "
           << (r.end - r.start)
           << ": the pace is too sparse for the stage, its last ds_load will land late (lower "
              "DsReadCyclesPerLoad)";
        return os.str();
    }

    void reset() {
        rateLimited_.clear();
        active_ = false;
        stageOf_.clear();
        ordinalOf_.clear();
        earliestOf_.clear();
        creditOf_.clear();
        stages_.clear();
        wmmaTotal_ = 0;
    }

    // loads: the region's ds_loads. wmmaTotal: the region's WMMAs.
    // creditPerWmma: the LDS read credit cycles one WMMA window gives (the credits times the
    // window's cycles; 0 = not bounded). A batch that is behind its line takes loads until their
    // credits use up what the WMMAs it covers give (Manual; Auto has no bound).
    // cyclesPerLoad, windowCycles: the LDS return rate and the WMMA window (0 = no rate floor). A
    // stage's loads can not all be placed before start + total * cyclesPerLoad / windowCycles.
    // catchUpMode: how a batch that began behind its even line catches up (default Manual).
    void plan(
        const std::vector<Load>& loads, int wmmaTotal, int batch, int catchUp,
        int creditPerWmma = 0, int cyclesPerLoad = 0, int windowCycles = 0,
        PassFeatureConfig::DsCatchUpMode catchUpMode = PassFeatureConfig::DsCatchUpMode::Manual) {
        reset();
        if (loads.empty() || wmmaTotal <= 0) return;
        active_ = true;
        batch_ = std::max(1, batch);
        catchUp_ = std::max(0, catchUp);
        catchUpMode_ = catchUpMode;
        wmmaTotal_ = wmmaTotal;
        creditPerWmma_ = std::max(0, creditPerWmma);
        std::map<std::pair<int, int>, int> index;
        for (const Load& l : loads) {
            const int start = std::clamp(l.start, 0, wmmaTotal);
            // Only a barrier needs the drain: the region end loops back to the start, so the last
            // load of the region has nothing to be done before.
            const int drain = l.end == INT_MAX ? 0 : std::max(0, l.drain);
            const int end = std::clamp(std::min(l.end, wmmaTotal) - drain, start, wmmaTotal);
            auto [it, fresh] = index.try_emplace({start, end}, static_cast<int>(stages_.size()));
            if (fresh) {
                Stage st;
                st.start = start;
                st.end = end;
                st.opener = l.opener;
                stages_.push_back(st);
            }
            Stage& cur = stages_[it->second];
            if (!fresh && cur.opener != l.opener) cur.opener = UINT_MAX;
            ordinalOf_[l.nodeId] = cur.total;
            earliestOf_[l.nodeId] = l.earliest;
            const int credit = std::max(0, l.credit);
            creditOf_[l.nodeId] = credit;
            cur.credits.push_back(credit);
            cur.creditLeft += credit;
            ++cur.total;
            cur.lastDs = std::max(cur.lastDs, l.earliest);
            stageOf_[l.nodeId] = it->second;
        }
        // The stage ends at the later of its planned end and where its last load can first issue
        // (the dependencies fix that, the pacer cannot move it), so the plan is what happens.
        for (Stage& st : stages_) {
            // Loads can not all be returned before start + total * cyclesPerLoad / windowCycles, so
            // a stage planned to end later than that ends there, never before its last load's slot.
            const int atRate =
                cyclesPerLoad > 0 && windowCycles > 0
                    ? st.start + (st.total * cyclesPerLoad + windowCycles - 1) / windowCycles
                    : 0;
            if (atRate > 0) st.end = std::min(st.end, atRate);
            if (st.lastDs > st.end) st.end = std::min(st.lastDs, wmmaTotal);
            if (atRate > st.end)
                rateLimited_.push_back({st.start, st.end, st.total, atRate - st.start});
            st.batches = std::max(1, (st.end - st.start + batch_ - 1) / batch_);
        }
    }

    // WMMA windows the even spread gives `count` ds_loads of a region: wmmaTotal / dsTotal per
    // load, rounded up.
    static int windowsFor(int count, int wmmaTotal, int dsTotal) {
        if (count <= 0 || wmmaTotal <= 0 || dsTotal <= 0) return 0;
        return static_cast<int>((static_cast<long long>(count) * wmmaTotal + dsTotal - 1) /
                                dsTotal);
    }

    bool active() const {
        return active_;
    }

    // Whether the ds_load may issue with `wmmaIssued` WMMAs of the region issued so far.
    bool released(unsigned nodeId, int wmmaIssued) const {
        auto it = stageOf_.find(nodeId);
        if (!active_ || it == stageOf_.end() || wmmaIssued >= wmmaTotal_) return true;
        const Stage& st = stages_[it->second];
        const int idx = batchOf(st, wmmaIssued);
        if (idx >= st.batches)
            return true;  // past the stage's end: what is left is late, not paced
        const bool open = st.batchIdx == idx;  // the batch already took its first load
        return admits(open ? st.allow : allowFor(st, idx), open ? st.inBatch : 0,
                      open ? st.batchCredit : 0);
    }

    // Loads the even line has placed by the current batch minus the loads the stage has issued
    // (> 0: the load's stage is behind its line).
    int behind(unsigned nodeId, int wmmaIssued) const {
        auto it = stageOf_.find(nodeId);
        if (!active_ || it == stageOf_.end() || wmmaIssued >= wmmaTotal_) return 0;
        const Stage& st = stages_[it->second];
        const int idx = batchOf(st, wmmaIssued);
        if (idx >= st.batches) return 0;
        return std::max(0, evenLine(st, idx) - st.issued);
    }

    // Whether the ds_load's stage has reached its end with loads left: the last ones are due now.
    bool due(unsigned nodeId, int wmmaIssued) const {
        auto it = stageOf_.find(nodeId);
        if (!active_ || it == stageOf_.end() || wmmaIssued >= wmmaTotal_) return false;
        const Stage& st = stages_[it->second];
        return st.issued < st.total && wmmaIssued >= st.end;
    }

    // Estimated WMMA window in which this load's ordinal is released. `heldUntil` models a
    // queue fill that prevents all remaining loads from issuing before that WMMA count. An
    // unopened stage is restarted there exactly as noteHeldUntil() would restart it; a stage
    // that already issued loads keeps its original batches and catches up from the current one.
    // Dependencies are represented by earliest, but ready-set hazards and credit retirement are
    // intentionally outside this pre-schedule estimate. A batch's credit bound charges the loads
    // left in their planned order.
    int plannedIssueWindow(unsigned nodeId, int heldUntil = 0) const {
        const auto stageIt = stageOf_.find(nodeId);
        const auto ordinalIt = ordinalOf_.find(nodeId);
        const auto earliestIt = earliestOf_.find(nodeId);
        if (!active_ || stageIt == stageOf_.end() || ordinalIt == ordinalOf_.end() ||
            earliestIt == earliestOf_.end())
            return -1;

        Stage st = stages_[stageIt->second];
        restartLate(st, heldUntil);
        const int ordinal = ordinalIt->second;
        if (ordinal < st.issued) return -1;

        const int firstBatch = std::min(st.batches - 1, batchOf(st, heldUntil));
        for (int idx = firstBatch; idx < st.batches; ++idx) {
            const Allowance allow = allowFor(st, idx);
            int taken = 0;
            long long used = 0;
            while (st.issued + taken < st.total && admits(allow, taken, used))
                used += st.credits[st.issued + taken++];
            if (ordinal < st.issued + taken)
                return std::max({earliestIt->second, heldUntil, st.start + idx * batch_});
            st.issued += taken;
            st.creditLeft -= used;
        }
        return std::max({earliestIt->second, heldUntil, st.end});
    }

    // The barrier `openerId` issued with `wmmaIssued` WMMAs of the region issued so far. A stage
    // it opens, and that has not issued a load yet, takes this as its start and recounts its
    // batches up to the same end. On time, or after a load has already been paced, this is a no-op.
    void noteOpen(unsigned openerId, int wmmaIssued) {
        if (!active_) return;
        for (Stage& st : stages_)
            if (st.opener == openerId) restartLate(st, wmmaIssued);
    }

    // Every ds_load was held until `wmmaIssued` WMMAs of the region had issued (the queue fill
    // after a reset). An open stage that has not issued a load yet starts there, as for a late
    // opener (noteOpen).
    void noteHeldUntil(int wmmaIssued) {
        if (!active_) return;
        for (Stage& st : stages_) restartLate(st, wmmaIssued);
    }

    // The stages a queue fill of `fill` WMMAs from `wmmaIssued` holds (open by the fill's end,
    // loads left): their loads, their earliest end, and the longest back-to-back run it leaves.
    // Each restarts at the fill's end as noteHeldUntil() does and spreads its loads over the
    // WMMAs left in proportion, as evenLine() does, so a full batch takes the largest share; with
    // no WMMA left before its end they all go in a row.
    struct Held {
        int loads = 0;
        int end = INT_MAX;
        int run = 0;
    };
    Held heldByFill(int wmmaIssued, int fill) const {
        Held h;
        if (!active_) return h;
        const int at = wmmaIssued + std::max(0, fill);
        for (Stage st : stages_) {
            const int left = st.total - st.issued;
            if (left <= 0 || st.start > at) continue;
            restartLate(st, at);
            const int spanLeft = at >= wmmaTotal_ ? 0 : st.end - std::max(at, st.start);
            const int widest = std::min(batch_, spanLeft);
            h.loads += left;
            h.end = std::min(h.end, st.end);
            const long long run =
                spanLeft > 0 ? (static_cast<long long>(left) * widest + spanLeft - 1) / spanLeft
                             : left;
            h.run = std::max(h.run, static_cast<int>(run));
        }
        return h;
    }

    // A ds_load issued with `wmmaIssued` WMMAs of the region issued so far.
    void noteIssue(unsigned nodeId, int wmmaIssued) {
        auto it = stageOf_.find(nodeId);
        if (!active_ || it == stageOf_.end()) return;
        Stage& st = stages_[it->second];
        const int idx = batchOf(st, wmmaIssued);
        if (idx != st.batchIdx) {  // the allowance is set when a batch gets its first load
            st.batchIdx = idx;
            st.inBatch = 0;
            st.batchCredit = 0;
            st.allow = allowFor(st, idx);
        }
        const int credit = creditOf_.at(nodeId);
        ++st.inBatch;
        ++st.issued;
        st.batchCredit += credit;
        st.creditLeft -= credit;
    }

   private:
    // What a batch may take: `loads` loads, and past those, more while the loads it took hold
    // fewer than `credit` credit cycles (0 = no credit allowance).
    struct Allowance {
        int loads = 0;
        long long credit = 0;
    };
    struct Stage {
        int start = 0;  // WMMA index the stage opens at
        int end = 0;    // WMMA index the stage ends at
        unsigned opener = UINT_MAX;
        int lastDs = 0;   // WMMA count its last load can first issue at
        int batches = 1;  // batches between its start and its end minus the drain
        int total = 0;    // its loads
        int issued = 0;
        std::vector<int> credits;  // each load's credit cycles, by ordinal
        long long creditLeft = 0;  // credit cycles of the loads not issued yet
        int batchIdx = -1;
        int inBatch = 0;
        long long batchCredit = 0;  // credit cycles of the loads the open batch took
        Allowance allow;
    };

    static bool admits(const Allowance& allow, int inBatch, long long batchCredit) {
        return inBatch < allow.loads || batchCredit < allow.credit;
    }

    // Loads the even line has placed by the start of batch `idx`, counted by the WMMAs the batches
    // before it cover: ceil(total * min(idx * batch, span) / span). With a span that is a multiple
    // of the batch this is ceil(total * idx / batches), so a stage of 63 loads over 12 batches
    // takes 5 5 5 6 ... and ends with its last batch; a short last batch of 1 WMMA in 25 takes
    // 1 / 25 of the loads, not 1 / 7.
    int evenLine(const Stage& st, int idx) const {
        const long long span = std::max(1, st.end - st.start);
        const long long covered = std::min<long long>(static_cast<long long>(idx) * batch_, span);
        return static_cast<int>(
            std::min<long long>(st.total, (st.total * covered + span - 1) / span));
    }

    // What batch `idx` (inside the stage) may take: its slice of the even line, plus the catch-up
    // step when the stage is behind that line.
    Allowance allowFor(const Stage& st, int idx) const {
        const int quota = evenLine(st, idx + 1) - evenLine(st, idx);
        if (st.issued >= evenLine(st, idx)) return {quota, 0};
        // Behind the line. Auto: all the stage is behind, so the batch ends back on the line; the
        // LDS credits and the dependencies, not a pace or a cap, decide how much of it issues, and
        // what they hold back is owed by the next batch.
        if (catchUpMode_ == PassFeatureConfig::DsCatchUpMode::Auto)
            return {evenLine(st, idx + 1) - st.issued, 0};
        // Manual: the catch-up step, or what the stage needs to end on time if that is more, up to
        // the credit cycles the WMMAs the batch covers give.
        Allowance allow{quota + catchUp_, 0};
        if (creditPerWmma_ > 0) {
            const int left = std::max(1, st.batches - idx);
            const long long need = (st.creditLeft + left - 1) / left;
            const int covered = std::max(1, std::min(batch_, st.end - st.start - idx * batch_));
            allow.credit = std::min(need, static_cast<long long>(covered) * creditPerWmma_);
        }
        return allow;
    }

    // The stage's batch holding `wmmaIssued`. Counted from the stage's start, so every batch is a
    // full `batch_` WMMAs wide whatever WMMA index the barrier it waits behind sits at (the plan
    // counts `batches` the same way).
    int batchOf(const Stage& st, int wmmaIssued) const {
        return std::max(0, wmmaIssued - st.start) / batch_;
    }

    // A stage that has not issued a load yet and could only start at `wmmaIssued`, past its planned
    // start, starts there and recounts its batches up to the same end.
    void restartLate(Stage& st, int wmmaIssued) const {
        if (st.issued != 0 || wmmaIssued <= st.start) return;
        st.start = wmmaIssued;
        if (st.end < st.start) st.end = st.start;
        st.batches = std::max(1, (st.end - st.start + batch_ - 1) / batch_);
        st.batchIdx = -1;
        st.inBatch = 0;
        st.batchCredit = 0;
        st.allow = {};
    }

    int creditPerWmma_ = 0;
    std::vector<RateLimited> rateLimited_;
    std::unordered_map<unsigned, int> stageOf_;
    std::unordered_map<unsigned, int> ordinalOf_;
    std::unordered_map<unsigned, int> earliestOf_;
    std::unordered_map<unsigned, int> creditOf_;
    std::vector<Stage> stages_;
    int batch_ = 1;
    int catchUp_ = 0;
    PassFeatureConfig::DsCatchUpMode catchUpMode_ = PassFeatureConfig::DsCatchUpMode::Manual;
    int wmmaTotal_ = 0;
    bool active_ = false;
};

}  // namespace stinkytofu
