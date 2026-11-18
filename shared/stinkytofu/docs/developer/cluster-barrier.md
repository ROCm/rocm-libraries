# Insert Cluster Barrier Pass

`createInsertClusterBarrierPass` inserts cluster-barrier handshakes at four rules
covering the main and tail loops.

The pass is created via:

```cpp
STINKYTOFU_EXPORT std::unique_ptr<Pass> createInsertClusterBarrierPass();
```

## Overview

Rules are numbered in **kernel-execution order** -- the rule with the lowest
number is the first to fire when the kernel runs.

The cluster handshake uses signal/wait pairs at two scopes:

- **Workgroup scope**: `s_barrier_signal -1` / `s_barrier_wait -1`
- **Cluster scope**: `s_barrier_signal -3` / `s_barrier_wait -3`

`<HASH>` in the emitted labels is a fresh 16-character alphanumeric identifier
generated per insertion. Only the first wave (`WaveIdx == 0`) executes the
cluster signal; the other waves fall through to the label.

**Idempotency:** each rule has its own skip check, so re-running the pass is a
no-op when the handshake is already present.

---

## Rule 1 -- Post-GSU==1 signal-only

Signal-only (no leading cluster wait), emitted immediately **after** each
`label_GSU_1:` label, wrapped in an outer `LoopCounterL != 0` gate so the
cluster-barrier signal only fires on non-zero iterations.

A workgroup-scope `s_barrier_signal -1` / `s_barrier_wait -1` pair sits **inside**
the outer LCL skip region (and **before** the inner `WaveIdx` gate) so every wave
in the workgroup has reached the post-`GSU==1` join before any wave issues the
cluster signal:

```asm
    s_cmp_eq_u32 s[sgprLoopCounterL], 0
    s_cbranch_scc1 label_skipCBPreSignal_LCL_<HASH_OUTER>
    s_barrier_signal -1
    s_barrier_wait -1
    s_cmp_eq_u32 s[sgprWaveIdx], 0
    s_cbranch_scc0 label_skipCBPreSignal_<HASH_INNER>
    s_barrier_signal -3
  label_skipCBPreSignal_<HASH_INNER>:
  label_skipCBPreSignal_LCL_<HASH_OUTER>:
```

---

## Rule 2 -- First kernel load wait and local rendezvous

The first `tensor_load_to_lds` of the kernel is preceded by a cluster wait.
Every path from that wait to the next cluster phase must also pass a complete
local workgroup rendezvous. When existing barriers do not establish this
handoff, Rule 2 supplies it immediately after the entry wait:

```asm
    s_barrier_wait -3
    s_barrier_signal -1
    s_barrier_wait -1
    <any existing wait-cnt drains>
    tensor_load_to_lds ...
```

Every local wave must finish the cluster wait before it can post its local
signal. The local wait therefore prevents the elected wave from posting the
next cluster signal until all local waves have finished the previous cluster
wait. This entry handoff is needed because Rule 3 can place the first loop
signal above that iteration's head workgroup rendezvous. The steady-state
signal lead is unchanged.

Rule 2 handles both an existing first-load cluster wait and one it inserts.
It recognizes a complete immediately following local signal/wait pair,
including one carrying memory-token annotations. That recognition and Rule 2's
[drain hoisting](#drain-hoisting) stay within the first load's straight-line
segment, so a different predecessor cannot supply the entry wait or pair.

After all cluster signals have been placed, the pass checks whether its newly
added entry pair is redundant. It resolves direct and annotated indirect branch
targets and stops each feasible path at a complete existing local signal/wait pair.
Scalar equality/inequality facts from a preceding fall-through guard are retained
across the walk; writes invalidate them, and merges retain only common facts.
Thus a nonzero-K entry guard can rule out a later zero-trip bypass of a prefetch
barrier. A label between the guard and entry prevents borrowing that condition
from a different predecessor. Unsupported conditions leave both paths possible. If another cluster signal or wait is
reachable without such a pair, the entry pair stays. Calls, unresolved targets,
and uncovered exits also keep it. Only the new Rule 2 pair may be removed;
existing barriers retain their LDS synchronization responsibilities and placement.

This rule is independent of the optimization level. For example, SIA0 can retain
the Python prefetch-prologue barrier after its first tensor loads. SIA4's
LDS-token barrier reconstruction can remove that barrier and place its replacement
after the next early cluster signal. The former reuses the existing join; the
latter needs the added entry pair. No steady-state signal lead is shortened.

Nonpersistent kernels use the same rule. With PGR2 and requested PLR1, the
DU128 regression has effective PLR0 and needs the entry pair under both SIA0 and
SIA4. DU256 has effective PLR1 and reuses its existing prefetch rendezvous.
Immediate adjacency to the cluster wait is not required when a later local
rendezvous supplies the ordering before the next cluster signal.

This follows the local-before-cluster ordering used by
[LLVM's cluster-barrier lowering](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AMDGPU/AMDGPULowerIntrinsics.cpp):
all waves arrive at a local barrier, wait there, and one elected wave signals
the cluster. The requirement here concerns ordering between phases; it does
not depend on a claim about the hardware's internal notification storage.
Memory readiness remains the responsibility of the existing LDS/tensor drains.

The writer must ensure every local wave takes this first-load path under uniform
tile/K/alpha guards; textual load order alone does not prove that condition.

---

## Rule 3 -- Loop-body cluster handshake

Rule 3 applies only to **`tensor_load_to_lds` inside a loop**. For each qualifying
load whose segment contains a preceding workgroup `s_barrier_signal -1` (the
**trigger**), the pass emits a full handshake independent of Rules 1 and 2:

- **Rule 3(a)** -- WaveIdx-gated `s_barrier_signal -3` at the signal anchor.
- **Rule 3(b)** -- bare `s_barrier_wait -3` immediately before the trigger.

Multiple loads sharing the same workgroup signal receive one handshake.

`ReduceClusterBarrierPerLoop` (module option, `<0` unset, `0` off, `>0` on)
selects the reduced cadence. Off, every loop trigger handshakes. Unset resolves
through `SchedulingKnobHeuristics`.

On, the pass first scans the whole block and records every Rule 3 trigger of each
enclosing loop as a candidate, then decides per loop which candidates handshake
(`selectReducedHandshakeTriggers`):

1. **Lead.** Each candidate is scored with the signal lead its Rule 3 climb reaches,
   capped at `ClusterBarrierRule3SignalLeadCycles`. A trigger whose signal is pinned
   by the loop head, a tensor-counter drain or a prior handshake scores below the
   cap and loses to one with room.
2. **Count.** A loop takes `max(1, ceil(period / 2000))` handshakes
   (`kReducedClusterBarrierIntervalCycles`), where `period` is the estimated cycles
   of one trip, loop head to latch.
3. **Picks.** The first pick is the highest score, the earliest on a tie. Each later
   pick is, among the highest score still unpicked, the candidate whose distance to
   the nearest earlier pick is closest to 2000 cycles. Distance is measured around
   the loop (the shorter way), since the body repeats. The interval therefore
   decides how many handshakes there are and breaks lead ties; it is not a hard
   minimum spacing.

A loop that already holds a cluster wait is left as it is (the period estimate moves
once a handshake is in, so recounting would add more on every pass).
`propose()` turns it on when the `loopWithPrefetch` WMMA latency sum is greater
than 2500 and that sum covers at least 5 cycles per ds_load (integer division,
`sumWmmaLatencyCycles / dsLoadCount >= 5`). A main loop missing WMMAs or
ds_loads stays off, so every trigger still handshakes.

### Anchor resolution

1. The **wait anchor** (Rule 3(b)) is the workgroup `s_barrier_signal -1`.
2. The **signal anchor** (Rule 3(a)) is found by walking backward from the wait
   anchor until it stands `ClusterBarrierRule3SignalLeadCycles` estimated cycles
   ahead of it (default 100; 0 co-locates signal and wait), somewhere the
   handshake may legally go. The lead is a target, not a cap: a spot inside a
   live SCC range is not one the walk may take, so it keeps climbing, and
   `kRule3SignalMaxLeadCycles` is what bounds the answer. Past that ceiling it
   turns around and sinks back towards the wait instead.

   It stops outright at a preceding handshake or at any `s_barrier_wait -3`,
   preserving cluster wait/signal order within each wave. The local rendezvous
   required between the entry wait and the next signal (Rule 2), and the joins
   after loop waits, supply the cross-wave ordering. The search also stops at a call or
   an unconditional branch. With `kRule3CrossLoop` false every label and branch
   stops it too, which confines it to the wait's own segment.

When cycle estimates are unavailable, the signal co-locates with the wait.

Cross-segment hoisting and loop-carried compensation are gated by the compile-time
switch `cluster_barrier::kRule3CrossLoop` in
`InsertClusterBarrierPass.hpp` (default **false**). See
[`kRule3CrossLoop`](#krule3crossloop) below.

### GIR frame RAW points and the Rule 3 signal

The Rule 3 backward signal search treats `s_wait_tensorcnt` as a hard stop and settles after that
RAW point's workgroup fence. Therefore no tensor-counter wait may occur between a Rule 3
`s_barrier_signal -3` and its matching `s_barrier_wait -3`. This is in-segment behavior and does
not enable `kRule3CrossLoop`.

### WaveIdx compare lead

The gated cluster signal is the WaveIdx compare, the branch, the signal, and
the skip label:

```asm
    s_cmp_eq_u32 s[sgprWaveIdx], 0
    s_cbranch_scc0 label_skipCBPreSignal_<HASH>
    s_barrier_signal -3
  label_skipCBPreSignal_<HASH>:
```

The WaveIdx `s_cmp` moves
immediately after a matrix instruction so that up to two WMMAs sit between it
and the anchor, in the same straight-line segment. The compare therefore sits
behind the third WMMA counted back from the anchor. A clear two-WMMA gap beats
a shorter one. The `s_cbranch`, cluster signal, and skip label stay at the
(dscnt-hoisted) anchor. A candidate is skipped when SCC is live there or any
SCC read/write sits between it and the branch; the next nearer WMMA is tried,
and with none left the four instructions stay consecutive. A signal that has to
save a live SCC keeps the compare behind the save, at the anchor. The LoopCounterL
outer gate of Rule 1 is unchanged.

### SCC

The signal block opens with `s_cmp_eq_u32 s[sgprWaveIdx], 0`, so wherever it
lands it destroys the SCC value standing there. Nothing puts that value back;
the anchor search is what keeps the block out of a live range in the first
place, and it may give up lead to do so — climbing to a spot in front of the
def, or sinking below the range towards the wait. A range the loop closes
across its back edge counts too, which is why the climb carries a liveness flag
of its own alongside the forward scan the placement check runs. When the
compare lead moves only the compare, that early site is checked
the same way, and the path down to the branch must stay free of other SCC
accesses.

#### Liveness without a CFG — `isSccLiveIn`

`isSccLiveIn(at)` answers "is SCC live at the point in front of `at`". Liveness
is a property of the code that *follows* a point, so the walk runs forward while
the answer describes where it started — the name says which point it is about,
not which way the walk goes. Both the backward anchor climb and the downward
correction ask it about the spot they are standing on, which is where the
handshake's `s_cmp_eq_u32` would land.

This pass runs before `CFGBuilderPass`, on one flat block holding the whole
kernel with its labels and branches still inline, so reading the block top to
bottom describes the fall-through and nothing else. That is not good enough for
SCC, whose consumer is typically a branch — the reader is frequently *not* on
the fall-through, and the code below an unconditional branch may not be
reachable at all. The flat layout is also the way out: every branch target is a
label in the same block, so the walk resolves each branch and follows both of
its edges. It is a worklist over instruction positions, with a `walked` set that
both merges joins and terminates back edges, and a label index built lazily on
the first branch so the common case (an SCC access within a few instructions)
pays nothing for it.

Only a `false` grants permission to clobber SCC, so anything the walk cannot see
through reads as live. Two things are left:

| Encountered | Answer |
|---|---|
| Reads SCC | live |
| Rewrites SCC | dead — nothing past it wants the old value |
| Call | **live** — the callee may use SCC as scratch |
| Branch with no matching label in the block | **live** — target unknown |
| Branch with a matching label | follow both edges (fall-through only if conditional) |
| `s_endpgm`, or the end of the block | dead — no successor block to run |

The last row is why the end of the block is not an unknown: with branches
followed, running out of instructions is a genuine path end rather than an
artifact of having strolled past a branch. `s_endpgm` is stopped at explicitly
for the same reason — it ends that path, and the code textually below it belongs
to some other one.

#### Placement stops vs. liveness stops

`findSccDeadAnchorBelow` and `isSccLiveIn` stop at different things, on purpose,
because they answer different questions. The first is a *placement* search
("where may this signal go?"); the second is a *dataflow* question ("does
anything read SCC from here?").

| | `findSccDeadAnchorBelow` | `isSccLiveIn` |
|---|---|---|
| The wait being led (`limit`) | stops — a signal below its own wait is not a handshake | reads through — a value consumed below the wait is live above it |
| `s_barrier_wait -3` | stops — the signal would lose its token there | reads through — a barrier neither reads nor writes SCC |
| Segment boundary | stops, except the SCC-reading exit branch that holds the range open | reads through, following the branch |

Each stop rule is load-bearing in its own walk and would be wrong in the other.
A range that reaches the wait is the shape that leaves the placement walk with
nothing to return; the caller then aborts rather than clobber (`Rule 3 signal
anchor: SCC live at the wait`).

What `findSccDeadAnchorBelow` returns is an *anchor* — the instruction the
handshake is planted in front of, as everywhere else in this pass — not the
instruction that clobbers SCC, though the two often coincide. A range is held
open by its last reader, so the first dead point is directly below that reader:
the clobber when the clobber is what directly follows, and just the next
instruction along otherwise.

### Drain hoisting

`StinkyWaitCntInsertionPass` runs before this pass and anchors its counter
drains on the same instructions the cluster waits target, so the slot right
before an anchor is usually already occupied by an `s_wait_tensorcnt` (or
another `s_wait_*cnt`). Every cluster wait -- Rules 2, 3(b) and 4(b) -- is
therefore emitted **above** that run of drains:

```asm
    s_barrier_wait -3
    s_wait_tensorcnt N
    s_barrier_signal -1
```

Both orders are correct; the inverted one measured materially slower, and that
measurement is the entire justification. **The mechanism is not established.**
Both instructions block on independent conditions -- a per-wave local counter,
and peer arrival at the barrier -- and two such waits commute, so the obvious
"the drain overlaps the barrier latency" argument does not actually hold.

Wait-cnt instructions never write SCC, so hoisting past them cannot move a
cluster wait into or out of a live SCC range.

### Emitted shape (separated anchors)

```asm
    s_cmp_eq_u32 s[sgprWaveIdx], 0
    s_cbranch_scc0 label_skipCBPreSignal_<HASH>
    s_barrier_signal -3
  label_skipCBPreSignal_<HASH>:
    ...
    s_barrier_wait -3
    <wait-cnt drains hoisted below the cluster wait>
    s_barrier_signal -1
    s_barrier_wait -1
    tensor_load_to_lds ...
```

---

## Rule 4 -- Tail-loop cluster handshake (paired)

Two emission sites because the workgroup wait and the tail load sit in different
label/branch-delimited segments:

- **Rule 4(a)** -- signal-only handshake immediately **after** the nearest
  preceding `s_barrier_wait -1` of the tail load.
- **Rule 4(b)** -- bare `s_barrier_wait -3` immediately **before** the first
  `tensor_load_to_lds` after the `/* Tail Loop */` TEXTBLOCK marker.

Rule 4(a) is skipped when Rule 3 already targets the same workgroup signal.
Region-scope invocations never observe the TEXTBLOCK marker, so Rule 4
self-disables there.

---

## kRule3CrossLoop

Compile-time switch in `cluster_barrier::kRule3CrossLoop`
(`include/stinkytofu/transforms/asm/InsertClusterBarrierPass.hpp`). Rebuild
rocisa after changing it. It gates **Rule 3 cross-loop hoisting** and the
scheduler **live-out SCC lead ceiling** in `StinkyDAGSchedulerPass`.

### Shared behavior (true and false)

With cluster barrier enabled:

- Rules 1, 2, and 4 are unchanged.
- Rule 3 still inserts signal/wait handshakes for each qualifying load segment.
- Rule 3 still walks backward from the wait for cycle lead and SCC clearance.
- `StinkyDAGSchedulerPass::applyClusterBarrierSccRule` still **pins** live-out
  SCC defs (loop counter compares) **after** every cluster barrier wait in the
  region — the compare may not issue before the last wait completes.

### `kRule3CrossLoop == false` (default)

**InsertClusterBarrierPass**

- `maxSegmentHops = 0`: the Rule 3 climb cannot leave the wait's segment.
- Signals stay **in-segment**, paired near their waits.
- No **loop-wrap** at the latch: the climb stops at the loop head rather than
  following the back edge.
- No **preheader signal**, **loop-exit drain wait**, or **`skipCBWait`**
  bypass labels (`emitLoopCarriedCompensation` is never called).

**StinkyDAGSchedulerPass**

- Live-out SCC defs get barrier-pin edges only.
- `DAGNode::earliestClock` stays `INT_MIN`.
- Once the pin frees the compare, the scheduler may issue it immediately — often
  far from the latch branch that reads SCC.

**Typical assembly:** signal and wait remain close in the loop body; loop exit
has no `drain loop-carried cluster signal` wait.

### `kRule3CrossLoop == true` (opt-in)

**InsertClusterBarrierPass**

- `maxSegmentHops = kMaxSegmentHops` (1): Rule 3 may cross **one** segment
  boundary per climb.
- When the climb reaches the loop head short of the lead target, it **follows the
  latch** (`findLatchBranchFor`) rather than leaving the loop textually into the
  preheader, and keeps accumulating from there — so the lead is the sum of the
  two parts (wait→head and latch→anchor). It only crosses while the preheader
  has a spot for the compensating signal
  (`preheaderCanTakeCompensatingSignal`); otherwise it comes to rest below the
  head as if the hops had run out.
- When `found.hops > 0`, **loop-carried compensation** runs via
  `emitLoopCarriedCompensation`:
  - Optional **preheader signal** when the climb crossed the back edge.
    `findPreLoopSignalAnchor` climbs from the loop head and comes to rest below the
    nearest `s_barrier_wait -1`, `s_barrier_wait -3`, kernel `label_*`, or
    `tensor_load_to_lds` (pass `skipCB*` labels are skipped). A cluster wait stops
    it for a second reason: that wait drinks a token, so a signal planted above one
    never reaches the first trip. Signal-only after a workgroup wait — the one stop
    that already proves the group has gathered — and workgroup barrier + signal
    after anything else. The anchor slides down to the first SCC-dead spot when SCC
    is live where it landed, and a preheader offering no spot at all is why the
    climb declines to cross the back edge in the first place.
  - **Drain wait** at loop exit: `s_barrier_wait -3` with comment
    `drain loop-carried cluster signal`.
  - **`label_*_skipCBWait`** on paths that leave the loop with no token in
    flight (zero-trip guards, exits below a wait, etc.).

**StinkyDAGSchedulerPass**

- In addition to barrier pins, live-out SCC defs get
  `earliestClock = regionCycles - kLiveOutSccDefLeadCycles` (50 cycles).
- The compare is held near the latch branch instead of issuing immediately after
  the last barrier wait.

**Typical assembly:** signals appear earlier in the loop body (hoisted from
waits); loop latch may compare `counterL==0` before the back-edge branch; loop
exit has drain wait + skip path.

### Code map

| Location | false | true |
|----------|-------|------|
| `maxSegmentHops` in Rule 3 | 0 | 1 |
| Segment-boundary climb | stops at boundary | may cross one hop |
| Latch follow at the loop head | not reached | wraps when the climb is short of the lead |
| `if (found.hops > 0)` block | skipped | preheader + hoistedLoops |
| `emitLoopCarriedCompensation` | not called | drain / skipCBWait |
| Live-out SCC `earliestClock` | not set | ≤50 cycles from region end |

### Tests

- `InsertClusterBarrierPassTest` / `DAGSchedulerPassTest`: cross-loop cases use
  `IF_RULE3_CROSS_LOOP`, so they are omitted from the binary while
  `STINKY_KRULE3_CROSS_LOOP` is 0. Cases that need the switch off stay in the binary
  and `GTEST_SKIP` themselves when it is 1. Covering the pass therefore means
  building and running both settings.

---

## Entry handoff regression tests

`tensilelite/Tests/unit/test_cluster_entry_handoff_codegen.py` loads the executable
`common/gemm/gfx1250/cluster_entry_handoff.yaml` through the real Python and
backend pipeline. It checks SIA0 barrier reuse and the required SIA4 entry pair
for three layouts, with iteration cloning enabled and disabled, and assembles all
12 generated kernels. The common GPU runner executes the YAML with full output
validation. The YAML is selected on gfx1250 and gfx1250-strict and skipped on
other supported architectures. Independent process reruns are part of manual
hang validation.

---

## Source files

- `src/transforms/asm/InsertClusterBarrierPass.cpp` -- implementation
- `include/stinkytofu/transforms/asm/InsertClusterBarrierPass.hpp` -- public API
