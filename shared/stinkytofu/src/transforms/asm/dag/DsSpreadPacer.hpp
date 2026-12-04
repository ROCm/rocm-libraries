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

namespace stinkytofu {

// Tells the scheduler how many ds_loads to put into each batch of WMMAs. It never picks a
// ds_load: it only says how many the current batch may take.
//
// A batch is `batch` WMMAs, counted from the stage's own start (a stage marked `defaultPacing` has
// its own default width and per-batch cap). A ds_load belongs to a stage: it
// can not start before the barrier it reads behind (`start`, a WMMA index) and must be done
// `drain` WMMAs before the barrier it feeds (`end`; INT_MAX = the region end, which needs no
// drain because the loop returns to its start). The barrier is the source of truth: its planned
// window less the drain it was planned with is where its last load goes. The loads of
// a stage are spread evenly over the stage's batches: by the end of batch k, ceil(loads * k /
// batches) are placed (63 loads over 12 batches: 5 5 5 6 ...), so the last batch ends the stage. A
// sparse stage gets a small quota, so its loads leave room for stalls; a dense one a quota above
// what one batch holds at the LDS rate (the LDS credits then throttle it). A batch that began
// behind the stage's even line (a dependency delayed its loads) may take `catchUp` more, so the
// stage closes the gap gradually. A stage the drain leaves no room for (its end falls at or before
// its start) has one batch: all its loads are released at once, as early as the graph lets them.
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
    // How a stage's loads are spread over its batches. A stage whose WMMA span is not a multiple
    // of the batch width ends in a short batch; the two options below deal with it.
    //   Equal:        every batch takes the same share of the loads (the short last batch too).
    //   Proportional: a batch takes a share in proportion to its WMMA width, so the short last
    //                 batch takes a short share. Batches are still ceil(span / batch).
    //   MergeTail:    the short last batch joins the one before it: floor(span / batch) batches,
    //                 the last one wider. Every batch takes the same share.
    enum class Spacing { Equal, Proportional, MergeTail };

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
        // The load's stage keeps the default pacing (plan's defaultBatch / defaultMaxPerBatch)
        // instead of the configured one. A stage whose loads disagree keeps the configured pacing.
        bool defaultPacing = false;
        // WMMAs the load's closing barrier was moved later by (DsBorrowAsDeadline). They are not
        // paced: the stage's batches end at end - borrow - drain, and the barrier's own place,
        // end - drain, is the deadline of its last load. 0 = none.
        int borrow = 0;
        // No load of the stage issues before its start, even when the barrier it opens at has
        // issued earlier (a tensor-side barrier pulled earlier, DsPlanIgnoresTensorBarrierPull):
        // the stage is paced from `start`, as if that barrier had not moved. A stage whose loads
        // disagree is not held.
        bool holdToStart = false;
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
               << (st.defaultPacing ? " batch=" + std::to_string(st.batch) + " (default pacing)"
                                    : std::string())
               << (st.spacing == Spacing::Proportional ? " (proportional)" : std::string())
               << (st.spacing == Spacing::MergeTail ? " (tail merged)" : std::string())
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
        stages_.clear();
        wmmaTotal_ = 0;
    }

    // loads: the region's ds_loads. wmmaTotal: the region's WMMAs.
    // maxPerBatch: the most loads the hardware takes in one batch (0 = not bounded), which caps
    // what a batch that is behind its line may take.
    // cyclesPerLoad, windowCycles: the LDS return rate and the WMMA window (0 = no rate floor). A
    // stage's loads can not all be placed before start + total * cyclesPerLoad / windowCycles.
    // defaultBatch, defaultMaxPerBatch: the batch width and the per-batch cap of a stage whose
    // loads are all marked defaultPacing (0 = no such stage; the configured pacing applies).
    // spacing: how every stage's loads are spread over its batches (see Spacing).
    void plan(const std::vector<Load>& loads, int wmmaTotal, int batch, int catchUp,
              int maxPerBatch = 0, int cyclesPerLoad = 0, int windowCycles = 0,
              int defaultBatch = 0, int defaultMaxPerBatch = 0, Spacing spacing = Spacing::Equal) {
        reset();
        if (loads.empty() || wmmaTotal <= 0) return;
        active_ = true;
        batch_ = std::max(1, batch);
        catchUp_ = std::max(0, catchUp);
        wmmaTotal_ = wmmaTotal;
        maxPerBatch_ = std::max(0, maxPerBatch);
        std::map<std::tuple<int, int, int>, int> index;
        for (const Load& l : loads) {
            const int start = std::clamp(l.start, 0, wmmaTotal);
            // Only a barrier needs the drain: the region end loops back to the start, so the last
            // load of the region has nothing to be done before.
            const int drain = l.end == INT_MAX ? 0 : std::max(0, l.drain);
            const int deadline = std::clamp(std::min(l.end, wmmaTotal) - drain, start, wmmaTotal);
            const int borrow = l.end == INT_MAX ? 0 : std::max(0, l.borrow);
            const int end = std::clamp(deadline - borrow, start, wmmaTotal);
            auto [it, fresh] = index.try_emplace({start, end, deadline}, static_cast<int>(stages_.size()));
            if (fresh) {
                Stage st;
                st.start = start;
                st.end = end;
                st.deadline = deadline;
                st.opener = l.opener;
                st.defaultPacing = l.defaultPacing && defaultBatch > 0;
                st.holdToStart = l.holdToStart;
                st.spacing = spacing;
                stages_.push_back(st);
            }
            Stage& cur = stages_[it->second];
            if (!fresh && cur.opener != l.opener) cur.opener = UINT_MAX;
            if (!fresh && cur.defaultPacing != (l.defaultPacing && defaultBatch > 0))
                cur.defaultPacing = false;
            if (!fresh && !l.holdToStart) cur.holdToStart = false;
            ordinalOf_[l.nodeId] = cur.total;
            earliestOf_[l.nodeId] = l.earliest;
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
            // Record the borrow before the rate moves end. DsBorrowAsDeadline is the only path
            // that plans deadline later than end; due stays at the barrier then. Otherwise due
            // follows end, including one the LDS rate pulled earlier.
            const bool borrowed = st.deadline > st.end;
            if (atRate > 0) st.end = std::min(st.end, atRate);
            if (st.lastDs > st.end) st.end = std::min(st.lastDs, wmmaTotal);
            st.deadline = borrowed ? std::max(st.deadline, st.end) : st.end;
            if (atRate > st.end)
                rateLimited_.push_back({st.start, st.end, st.total, atRate - st.start});
            st.batch = st.defaultPacing ? std::max(1, defaultBatch) : batch_;
            st.maxPerBatch = st.defaultPacing ? std::max(0, defaultMaxPerBatch) : maxPerBatch_;
            st.batches = batchesFor(st);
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
        if (st.holdToStart && wmmaIssued < st.start) return false;
        const int idx = batchOf(st, wmmaIssued);
        if (idx >= st.batches)
            return true;  // past the stage's end: what is left is late, not paced
        const bool open = st.batchIdx == idx;  // the batch already took its first load
        return (open ? st.inBatch : 0) < (open ? st.allow : allowFor(st, idx));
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

    // Whether the batch holding `wmmaIssued` in the ds_load's stage began behind the even line, so
    // it may take more than its quota (the catch-up step).
    bool catchingUp(unsigned nodeId, int wmmaIssued) const {
        auto it = stageOf_.find(nodeId);
        if (!active_ || it == stageOf_.end() || wmmaIssued >= wmmaTotal_) return false;
        const Stage& st = stages_[it->second];
        const int idx = batchOf(st, wmmaIssued);
        if (idx >= st.batches) return false;
        const int quota = evenLine(st, idx + 1) - evenLine(st, idx);
        return (st.batchIdx == idx ? st.allow : allowFor(st, idx)) > quota;
    }

    // Whether the ds_load's stage is past its last batch with loads left: what is left is late, not
    // paced, so behind() and catchingUp() are false there. DsCatchUpSkipPastEnd lets such a load
    // keep the catch-up skip.
    bool pastEnd(unsigned nodeId, int wmmaIssued) const {
        auto it = stageOf_.find(nodeId);
        if (!active_ || it == stageOf_.end() || wmmaIssued >= wmmaTotal_) return false;
        const Stage& st = stages_[it->second];
        return st.issued < st.total && batchOf(st, wmmaIssued) >= st.batches;
    }

    // One line of the ds_load's stage state for debug logs: the stage window as it stands now, the
    // batch the WMMA count falls in, how many loads that batch has taken against its allowance,
    // and how far the stage is behind its even line.
    std::string debugState(unsigned nodeId, int wmmaIssued) const {
        auto it = stageOf_.find(nodeId);
        if (!active_ || it == stageOf_.end()) return "no-stage";
        const Stage& st = stages_[it->second];
        const int idx = batchOf(st, wmmaIssued);
        const bool open = st.batchIdx == idx;
        std::ostringstream os;
        os << "stage[" << st.start << "," << st.end << ")" << " deadline=" << st.deadline
           << " batch=" << st.batch << " idx=" << idx
           << "/" << st.batches << " issued=" << st.issued << "/" << st.total
           << " inBatch=" << (open ? st.inBatch : 0)
           << " allow=" << (idx >= st.batches ? -1 : (open ? st.allow : allowFor(st, idx)))
           << " evenLine=" << (idx >= st.batches ? st.total : evenLine(st, idx))
           << " behind=" << behind(nodeId, wmmaIssued)
           << " catchingUp=" << catchingUp(nodeId, wmmaIssued);
        return os.str();
    }

    // Whether the ds_load's stage keeps the default pacing (see plan).
    bool defaultPacing(unsigned nodeId) const {
        auto it = stageOf_.find(nodeId);
        return active_ && it != stageOf_.end() && stages_[it->second].defaultPacing;
    }

    // Whether the ds_load's stage has reached its end with loads left: the last ones are due now.
    bool due(unsigned nodeId, int wmmaIssued) const {
        auto it = stageOf_.find(nodeId);
        if (!active_ || it == stageOf_.end() || wmmaIssued >= wmmaTotal_) return false;
        const Stage& st = stages_[it->second];
        return st.issued < st.total && wmmaIssued >= st.deadline;
    }

    // Whether the ds_load's stage has a grace span: its barrier was borrowed later, so its
    // deadline is past the end its batches are paced to.
    bool hasGrace(unsigned nodeId) const {
        auto it = stageOf_.find(nodeId);
        return active_ && it != stageOf_.end() &&
               stages_[it->second].deadline > stages_[it->second].end;
    }

    // Whether the ds_load's stage is past its paced batches with loads left, but still short of
    // its deadline: the late loads of a stage with a grace span.
    bool inGrace(unsigned nodeId, int wmmaIssued) const {
        auto it = stageOf_.find(nodeId);
        if (!active_ || it == stageOf_.end()) return false;
        const Stage& st = stages_[it->second];
        return st.deadline > st.end && pastEnd(nodeId, wmmaIssued) && wmmaIssued < st.deadline;
    }

    // Whether the ds_load's stage has a grace span, has loads left, and has reached its deadline.
    bool pastDeadline(unsigned nodeId, int wmmaIssued) const {
        auto it = stageOf_.find(nodeId);
        if (!active_ || it == stageOf_.end()) return false;
        const Stage& st = stages_[it->second];
        return st.deadline > st.end && st.issued < st.total && wmmaIssued >= st.deadline;
    }

    // Estimated WMMA window in which this load's ordinal is released. `heldUntil` models a
    // queue fill that prevents all remaining loads from issuing before that WMMA count. An
    // unopened stage is restarted there exactly as noteHeldUntil() would restart it; a stage
    // that already issued loads keeps its original batches and catches up from the current one.
    // Dependencies are represented by earliest, but ready-set hazards and credit retirement are
    // intentionally outside this pre-schedule estimate.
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
            const int allow = std::min(st.total - st.issued, allowFor(st, idx));
            if (ordinal < st.issued + allow)
                return std::max({earliestIt->second, heldUntil, st.start + idx * st.batch});
            st.issued += allow;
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

    // A ds_load issued with `wmmaIssued` WMMAs of the region issued so far.
    void noteIssue(unsigned nodeId, int wmmaIssued) {
        auto it = stageOf_.find(nodeId);
        if (!active_ || it == stageOf_.end()) return;
        Stage& st = stages_[it->second];
        const int idx = batchOf(st, wmmaIssued);
        if (idx != st.batchIdx) {  // the allowance is set when a batch gets its first load
            st.batchIdx = idx;
            st.inBatch = 0;
            st.allow = allowFor(st, idx);
        }
        ++st.inBatch;
        ++st.issued;
    }

   private:
    struct Stage {
        int start = 0;  // WMMA index the stage opens at
        int end = 0;    // WMMA index the stage ends at
        int deadline = 0;  // the latest its last load is due; end unless a borrow made it later
        unsigned opener = UINT_MAX;
        int lastDs = 0;   // WMMA count its last load can first issue at
        int batches = 1;  // batches between its start and its end minus the drain
        int batch = 1;    // WMMAs per batch
        int maxPerBatch = 0;
        bool defaultPacing = false;
        bool holdToStart = false;  // no load issues before `start` (Load::holdToStart)
        Spacing spacing = Spacing::Equal;
        int total = 0;    // its loads
        int issued = 0;
        int batchIdx = -1;
        int inBatch = 0;
        int allow = 0;
    };

    // Loads the even line has placed by the start of batch `idx`: ceil(total * idx / batches), so a
    // stage of 63 loads over 12 batches takes 5 5 5 6 ... and ends with its last batch.
    // Spacing::Proportional counts by the WMMAs the batches cover instead of by batches: by the
    // end of batch k - 1 the line is ceil(total * min(k * batch, span) / span), so a short last
    // batch of 1 WMMA in 25 takes 1 / 25 of the loads, not 1 / 7.
    static int evenLine(const Stage& st, int idx) {
        if (st.spacing == Spacing::Proportional) {
            const long long span = std::max(1, st.end - st.start);
            const long long covered = std::min<long long>(static_cast<long long>(idx) * st.batch, span);
            return static_cast<int>(
                std::min<long long>(st.total, (st.total * covered + span - 1) / span));
        }
        return std::min(st.total, (st.total * idx + st.batches - 1) / st.batches);
    }

    // Batches between a stage's start and its end. A span that is not a multiple of the batch
    // width ends in a short batch, which Spacing::MergeTail folds into the one before it.
    static int batchesFor(const Stage& st) {
        const int span = std::max(0, st.end - st.start);
        if (st.spacing == Spacing::MergeTail) return std::max(1, span / st.batch);
        return std::max(1, (span + st.batch - 1) / st.batch);
    }

    // The loads batch `idx` (inside the stage) may take: its slice of the even line, plus the
    // catch-up step when the stage is behind that line.
    int allowFor(const Stage& st, int idx) const {
        const int quota = evenLine(st, idx + 1) - evenLine(st, idx);
        if (st.issued >= evenLine(st, idx)) return quota;
        // Behind the line: the catch-up step, or what the stage needs to end on time if that is
        // more, up to what the hardware takes in a batch.
        int allow = quota + catchUp_;
        if (st.maxPerBatch > 0) {
            const int left = std::max(1, st.batches - idx);
            const int need = (st.total - st.issued + left - 1) / left;
            allow = std::max(allow, std::min(need, st.maxPerBatch));
        }
        return allow;
    }

    // The stage's batch holding `wmmaIssued`. Counted from the stage's start, so every batch is a
    // full `batch_` WMMAs wide whatever WMMA index the barrier it waits behind sits at (the plan
    // counts `batches` the same way).
    int batchOf(const Stage& st, int wmmaIssued) const {
        const int idx = std::max(0, wmmaIssued - st.start) / st.batch;
        // MergeTail: the WMMAs of the short remainder belong to the last batch until the stage ends.
        if (st.spacing == Spacing::MergeTail && wmmaIssued < st.end)
            return std::min(idx, st.batches - 1);
        return idx;
    }

    // A stage that has not issued a load yet and could only start at `wmmaIssued`, past its planned
    // start, starts there and recounts its batches up to the same end.
    void restartLate(Stage& st, int wmmaIssued) const {
        if (st.issued != 0 || wmmaIssued <= st.start) return;
        st.start = wmmaIssued;
        if (st.end < st.start) st.end = st.start;
        if (st.deadline < st.end) st.deadline = st.end;
        st.batches = batchesFor(st);
        st.batchIdx = -1;
        st.inBatch = 0;
        st.allow = 0;
    }

    int maxPerBatch_ = 0;
    std::vector<RateLimited> rateLimited_;
    std::unordered_map<unsigned, int> stageOf_;
    std::unordered_map<unsigned, int> ordinalOf_;
    std::unordered_map<unsigned, int> earliestOf_;
    std::vector<Stage> stages_;
    int batch_ = 1;
    int catchUp_ = 0;
    int wmmaTotal_ = 0;
    bool active_ = false;
};

}  // namespace stinkytofu
