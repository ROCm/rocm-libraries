# GIR Frame Passes and Analyses

## Status

This document defines the GIR frame synchronization algorithms.

Two analyses and two GIR-owned passes turn the
[GIR frame contract](gir-frame-contract.md) into scheduling edges, workgroup
barriers and wait counts. The DAG scheduler consumes same-trip hazard edges, and
the generic wait pass contributes register waits that the GIR counter flow must
credit. StinkyTofu owns the final synchronization; the contract supplies
rotation and control-flow facts while instruction modifiers supply the accesses.

| Component | File |
| --- | --- |
| `GirFrameContractImportPass` | `src/transforms/asm/GirFrameContractImportPass.cpp` |
| `GirLowerToMemTokenPass` | `src/transforms/asm/GirLowerToMemTokenPass.cpp` |
| `GirFrameEdgeCheckPass` | `src/transforms/asm/GirFrameEdgeCheckPass.cpp` |
| `GirFrameDumpPass`, `GirFrameCoverageDumpPass` | `src/transforms/asm/GirFrameDumpPass.cpp` |
| `GirFrameAnalysis` | `src/analysis/asm/GirFrameAnalysis.cpp` |
| `GirFrameHazardAnalysis` | same file, `GirFrameHazardAnalysis::run` |
| Split-fence window constraints | same file, `buildGirFenceWindowConstraints` |
| Same-trip scheduling edges | `src/transforms/asm/dag/RegionDAG.cpp`, `addGirFrameHazardEdges` |
| Per-ring barrier window reconcile | `src/transforms/asm/dag/CDNA5.hpp` |
| `GirFencePlacementPass` | `src/transforms/asm/GirFencePlacementPass.cpp` |
| Fence discharge record (`GirFenceCoverage`) | `include/stinkytofu/analysis/asm/GirFrameAnalysis.hpp` |
| Barrier memory tokens | `src/transforms/asm/StinkyBuildImplicitDependencyPass.cpp` |
| Generic register waits and `insertGirFrameWaits` | `src/transforms/asm/StinkyWaitCntInsertionPass.cpp` |
| Counter flow (the wait solver) | `src/transforms/asm/waitcnt/GirFrameCounterFlow.cpp` |

```cpp
STINKYTOFU_EXPORT std::unique_ptr<Pass> createGirFencePlacementPass();
```

## Pipeline Position

```mermaid
flowchart TD
  imp["GirFrameContractImportPass"] --> dump["GirFrameDumpPass (with GirFrameDumpPath)"]
  dump --> edge["GirFrameEdgeCheckPass"]
  edge -->|Lower| cover["GirFrameCoverageDumpPass (with GirFrameDumpPath)"]
  cover --> lower["GirLowerToMemTokenPass, then the same passes as Off"]
  edge -->|Own| region["addGfx1250RegionPasses (peepholes, wait removal, ...)"]
  region --> fence["GirFencePlacementPass"]
  fence --> dep["StinkyBuildImplicitDependencyPass (barrier memory tokens)"]
  dep --> sched["StinkyDAGSchedulerPass + StinkyMergeBarrierPass"]
  sched --> swait["StinkyWaitCntInsertionPass: register/token dataflow, then insertGirFrameWaits (storage/frame dataflow)"]
  swait --> later["cluster barriers and later passes"]
```

`GirFrameContractImportPass` runs before ST region scheduling and only moves
data: it copies the module's contract onto each function as struct metadata.
It fails loudly when the module carries no contract or no instruction carries an
action tag. See
[How the contract reaches a function](gir-frame-contract.md#how-the-contract-reaches-a-function).

The loop copy `RegionClonePass` makes for `WmmaHiPrec: FlipNegate` comes between
the dump and the edge check. The copy has labels of its own, so the pass adds the
copy of each divergent label to the function's contract, which therefore has to be
imported by then.

`GirFrameEdgeCheckPass` runs after the import, the dump and that copy. When the
contract carries `edge` records, a physical anchor-to-anchor transition that is
not one of them is fatal: a branch GIR has no edge for would otherwise leave the
frame unchanged on that path. It runs after the dump so the dump is still
written.

`GirFrameCoverageDumpPass` runs under Lower only, after the edge check, when
`GirFrameDumpPath` is set. It appends to the function's dump section what the
GIR passes would synchronize next to what the code already does:

- a `coverage` record for every cross-agent hazard, from
  `buildGirPlanFenceCoverage` over the barriers the code holds: the barrier that
  covers it on each path (`fences`, as `label:index`) and whether a path reaches
  the consumer with none (`unfenced=1`);
- a `raw-fence` record for every RAW publication point
  `computeGirRawPlacementPlan` names (`tensor=1` when it would wait on the tensor
  counter).

```text
coverage kind=RAW prod=10 cons=11 gap=1 storage=0 paths=1 unfenced=0 fences=loop:0
raw-fence at=loop:2 tensor=1 action=11
```

It only reads the analyses and records no `GirFenceCoverage`, so it changes no
code. For a kernel written without the loop model, TensileLite's `FrameDiff`
reads these records: an uncovered cross-agent hazard means the frame and the
kernel's own barriers disagree.

`GirLowerToMemTokenPass` turns the contract into memory tokens and removes it.
A token names an LDS buffer by its index, shared by every operand, along the
order the code is written in. The contract's `text` records give the phase each
generation has on that path at the start of a block, so every access of an
action gets

```text
token = (text[anchor][gen] + gdelta) mod ring      (or its absolute phase)
```

and an instruction carries the tokens of all its accesses. A workgroup barrier
is a `fence` action, whose accesses name the buffers it guards, and gets its
tokens the same way. The pass aborts rather than guess:

- an instruction already carries tokens: the contract is their only source, and
  the producer of a lowered kernel writes none;
- a workgroup barrier is not a `fence` action;
- a generation has no text phase in the block, or no path of `GirFrameAnalysis`
  enters the block with that phase;
- the ring has three or more buffers, which no token can order.

Fence placement runs before wait insertion. `StinkyWaitCntInsertionPass` then
emits register def-use waits and, with `girFrameWaits`, adds the GIR waits last
in the same pass. The ordering invariants are:

1. a fence must exist before its residual can be measured;
2. generic waits change the DS and tensor FIFO ranks; and
3. the GIR flow must see and credit that final incoming wait stream instead of
   deriving a count that an earlier generic wait immediately makes stale.

Neither GIR pass is gated on the scheduler. `GirFencePlacementPass` is the only
source of GIR workgroup barriers on this path, and the GIR wait pass anchors on
them at every optimisation level. When scheduling is enabled, however, the
scheduler also consumes the hazard analysis; see
[Scheduler integration](#scheduler-integration).

### Enabling

The `GirFrameMode` module option (`ModuleOptions::girFrameMode()`) selects one
of three modes:

- **Off** (0): no contract is imported.
- **Lower** (1): the contract is imported, dumped and its edges checked, its
  coverage dumped, then `GirLowerToMemTokenPass` derives the memory tokens from
  it and removes it. A contract on the function changes scheduler region cuts,
  DAG edges, barrier pairing and waits by its presence alone, so nothing after
  that pass may see it. The kernel is then ordered by its tokens and comes out
  exactly as one the producer wrote with tokens.
- **Own** (2): GIR owns LDS ordering, as below.

TensileLite's solution parameter `GirFrameMode` asks for one of them. Left at
-1, it picks the first that fits (`selectMode` in
`Components/GirFrame/Mode.py`): Lower for a two-buffer kernel whose LDS
accesses the GIR frame recorder describes (the families `Mode.LOWERED_FAMILIES`
lists, less the kernels `Mode.whyNot` refuses), Own for a UseLoopModel kernel,
for one with three LDS buffers (`tdm3`), for PrefetchAcrossPersistent in a
spatial cluster or with HalfPLR or ReuseAcrossPersistent, whose fill of the next
tile carries the token of a buffer it does not write, and for decoupled PGR with one LDS buffer for one of A and B,
whose tokens may name no buffer, and Off for the others.
`Mode.whyNot` says which modes a kernel can have, and a solution that asks for
another is rejected with that reason. The `StinkyTofuGirFrameMode` global
overrides the choice for comparing code: it forces Off, or keeps every kernel
that tokens can order on tokens. The contract of a kernel written without the loop model is
derived from the LDS-address swaps the recorder marked; see [Contracts from the
TensileLite
recorder](gir-frame-contract.md#28-contracts-from-the-tensilelite-recorder).

`Gfx1250Backend.cpp` runs fence placement and GIR wait insertion only when all
three hold:

```cpp
moduleOptions.EnableWaitCntInsertion &&
moduleOptions.girFrameMode() == GirFrameMode::Own &&
moduleOptions.EnableGirFrameWaitCntInsertion
```

The other Own-only effects are the scheduler's `dagFeatures.girFramePipeline`,
keeping dscnt pruning off, and the tensor-counter stop rule of
`InsertClusterBarrierPass`. `StinkyWaitCntInsertionPass` is gated by
`EnableWaitCntInsertion` and runs whatever the mode. A module that GIR does not
own therefore still gets generic register waits, but no GIR fence or storage
wait.

Independently of the options, both passes return `PreservedAnalyses::all()`
immediately when `GirFrameAnalysis` or `GirFrameHazardAnalysis` is empty — no
contract means no work, not a fallback.

### Debugging

The counter-flow traces are `PASS_DEBUG` under
`DEBUG_TYPE "GirFrameWaits"`, so they are enabled by adding that name
to `PassManagerDebugConfig::addDebugOnly`. For each accepted hazard the trace
reports counter, kind, cross-agent flag, gap, producer, consumer and chosen
anchor; then for each emitted anchor, the wait it settled on and the producers
that constrained it:

```text
[gir-haz] fn=temp counter=tensor kind=0 crossAgent=1 gap=0 prod=label_LoopBeginL#10/act19 ...
[gir-wait] fn=temp anchor=label_LoopBeginL#12 counter=tensor wait=0 <- label_LoopBeginL#1 ...
[gir-relax] anchor=label_LoopBeginL#18 counter=ds
```

`[gir-relax]` means a provisional site was proved unnecessary and removed. Only
finite decisions produce `[gir-wait]` records.
Materialized barrier waits carry comments such as
`GIR fence (RAW,WAR)` so the owning hazard kinds are visible in assembly.

To see what each barrier discharges and under which frame, enable
`DEBUG_TYPE "StinkyBuildImplicitDependencyPass"` (in production,
`StinkyTofuDebugPass: "StinkyBuildImplicitDependencyPass"`). The `[GirCover]`
dump lists every frame a fence carries entries on, marks the one the scheduler
selected, and names both endpoints of each discharged hazard:

```text
[GirCover] s_barrier_wait at label_LoopBeginL #2  (3 frames)
  -> gen0=0 gen1=0 gen2=0 gen3=0 gen4=2 gen5=0   [scheduled]
       RAW LDS3  tensor_load_to_lds entry#52 -> ds_load_b128 label_LoopBeginL#9  (5 nodes on)
     gen0=0 gen1=0 gen2=0 gen3=0 gen4=2 gen5=1
       RAW LDS3  tensor_load_to_lds label_LoopBeginL_1#335 -> ds_load_b128 label_LoopBeginL#9  (2 nodes on)
     gen0=1 gen1=1 gen2=1 gen3=1 gen4=2 gen5=1
       RAW LDS7  tensor_load_to_lds label_LoopBeginL_1#335 -> ds_load_b128 label_LoopBeginL#9  (2 nodes on)
```

Only the `[scheduled]` frame's slots become memory tokens — here, `LDS3` alone.
A barrier carrying entries on several frames is normal and is *not* evidence of
over-tagging: this one discharges a single `ds_load`, reached on the prologue
path from `entry#52` and on the back edge from `label_LoopBeginL_1#335`, and the
ring names that slot `LDS3` on two frames and `LDS7` on a third. Over-tagging
looks different — several *distinct* storages on the one `[scheduled]` line.

`ST_GIR_SPAN_STATS=1` separately reports span walks that ended without either
reaching the anchor or retiring — see [Unaccounted spans](#unaccounted-spans).

---

## GirFrameAnalysis

Builds the **frame graph**: the finite unrolling of the CFG in which every
rotating buffer's phase is known.

### Contract ingestion

Production code receives a structured module contract through
`GirFrameContractImportPass`. Tests and hand-written STIR may instead attach
string metadata beginning with `gir-frame-contract`;
`parseGirFrameContract` parses `gen`, `incoming` and `requires` records. Actions
and accesses are not duplicated in that text: they are reconstructed from the
`GirActionData` on instructions. A malformed record, unknown tag or missing
marker is fatal.

A *frame* is an assignment of a phase to every generation. A *frame node* is a
`(BasicBlock, frame, incomingAction)` tuple. `incomingAction` preserves which
logical action reached an untagged block even when two paths have the same
phase. The analysis starts at the entry block with every phase 0 and propagates:

```cpp
const bool backEdge = to == loop->headerBB && loop->contains(from);
if (backEdge)          next.setPhase(genId, frame.phaseOf(genId) % gen.ring);
else if (to == header) next.setPhase(genId, gen.entry % gen.ring);

if (matchingIncoming) {
    int value = incoming.value;
    if (incoming.relative) value = (frame.phaseOf(genId) + value) % gen.ring;
    next.setPhase(genId, value);
}
```

Only an edge into the header applies the loop entry rule. Rotation itself comes
from a relative `incoming` record. The back-edge `setPhase` also ensures the
generation remains part of the frame's identity when its numeric phase is
unchanged.

### Mapping generations to loops

A generation must know which loop rotates it. An `incoming` destination gives
the exact containing loop when all matching records agree. Otherwise the
analysis votes: for every access naming that generation, it finds the containing
loop of each realizing instruction and takes the strict majority. Ambiguous
mapping, or a rotating generation with no loop at all, is fatal rather than a
default — see [Validation](gir-frame-contract.md#validation).

### Guard generations

`Requires` records let a correlated branch be modelled. `edgeFeasible` refuses an
edge whose destination requires a phase this frame does not hold. A guard whose
value is undecided satisfies every constraint, so kernels without correlated
branches are unaffected.

### Result

| Field | Meaning |
| --- | --- |
| `contract` | The parsed contract |
| `actionInstructions` | actionId to every instruction realizing it |
| `blockFrames` | Every frame reachable at a block |
| `edges` | Frame-node successor lists, including incoming-action identity |
| `occurrences` | Every `(instruction, access, frame)` with its storage id |
| `backEdges` | Latch-to-header edge keys |
| `girBlockOf` | Which GIR block an asm block lowered from. Lowering may split one GIR block across several asm blocks, and those seams are not frame-graph distance |
| `storageRing` | The ring each storage id belongs to. A storage id is keyed `(operand, generation)`, so a storage's ring is exactly its `operand`, and two storages share a ring iff they are slots of one operand's LDS buffer set |

State explosion is bounded by `kMaxFrameStates` (2^20).

### `lastBarrierBefore`

```cpp
std::pair<StinkyInstruction*, GirFrame> lastBarrierBefore(
    frames, block, frame, limit, alsoFences = {});
```

**The single definition of "a barrier stands here"**, shared by the pass that
places barriers and the pass that anchors waits on them. `alsoFences` lets a
caller that has decided on a fence but not yet materialised it ask the same
question of its own plan, rather than maintaining a second walk that can drift.

Three ordering rules live here:

- **A split all-wave barrier is one barrier, named by its signal.** Both halves
  of an `s_barrier_signal -1` / `s_barrier_wait -1` pair satisfy `isBarrier`, so
  returning the later one would place a drain *between* the halves — the wave
  would announce completion before its own writes had landed.
- **The pair must be complete before the query point.** If scheduling puts the
  hazard consumer between signal and wait, that signal has not synchronized the
  workgroup and cannot own the hazard. The preceding completed fence remains
  the owner.
- **Predecessors are examined in program order.** `frames.edges` is hashed on
  the block address, so predecessor lists are explicitly sorted before choosing
  the nearest preceding fence.
- **A virtual marker at `limit` is already before that instruction.** A marker
  names the instruction that materialization will insert a barrier before, so
  `alsoFences` may match exactly at `limit`. An already materialized instruction
  at that index is not before itself.

---

## GirFrameHazardAnalysis

Turns occurrences into hazards by walking the frame graph and reporting every
pair that touches one storage id with at least one write.

```text
producer write, consumer read   -> RAW
producer write, consumer write  -> WAW
producer read,  consumer write  -> WAR
read/read                       -> not a hazard
```

`GirFrameHazard` carries both endpoints with their blocks, indices and frames,
plus:

- **`gap`** — frame-graph edges traversed between the two occurrences, not a
  generation delta. `0` means the pair executes in program order in one frame
  node; `>= 1` means another node was entered, which is a later trip only when
  both ends sit in the same loop block.
- **`crossAgent`** — whether other waves observe the access, which is what makes
  a hazard need a barrier rather than only a wait. It is true only when
  `NumWaves > 1` and at least one endpoint is marked cross-agent.

### Program-order gap versus logical generation distance

Ring reduction can make both of these examples name the same physical ring-2
slot:

```text
read  gdelta=0
write gdelta=2
```

If the read appears before the write in the block, no loop edge is crossed.
That is a same-trip WAR and its **program-order gap is 0**. The `+2` is only a
logical generation name reduced modulo the ring; it must not rewrite the
execution distance to 2. This remains true in a multi-wave kernel: a workgroup
barrier orders waves, but does not retire the issuing wave's outstanding
`ds_load`, so the local DS wait still anchors before the barrier.

The unreduced `gdelta` difference is used only when program order proves a wrap:
the producer and consumer are in one block, name the same relative generation,
and the producer's instruction index is at or after the consumer's. In that
case a positive `consumer.gdelta - producer.gdelta` recovers the logical span
lost by ring reduction. For example, a copy later in the body at `gdelta=0`
feeding a read earlier in the body at `gdelta=2` is loop-carried with `gap=2`.

### Additional hazard rules

**WAW suppressed by an intervening read.** A WAW is dropped only when a read of
the same concrete slot intervenes on **every** path that carries the first write
to the second. RAW pins that read after the first write and WAR pins the second
write after the read, so the pair is already ordered and the WAW adds nothing.

The fact is carried on the live write itself (`LiveWrite::readOrdered`) during
the reaching walk: a read sets it, a join clears it unless every incoming path
agrees, and a path that reaches the second write without the read keeps its WAW.
Sharing an operand is not sharing a slot — a read of another generation orders
nothing. The claim is made for rotating storage only; at ring 1 the write pair
keeps its own WAW. Every read still receives its own RAW: the first read does
not stand in for a later one.

**Single-wave accesses are not cross-agent.** Contract access flags describe
visibility, but a function with one wave cannot require inter-wave publication.
Its RAW, WAR and WAW hazards still receive scheduler edges and waits where
needed, but no workgroup barrier.

---

## Scheduler integration

`StinkyDAGSchedulerPass` obtains `GirFrameAnalysis` and
`GirFrameHazardAnalysis` before scheduling each region. After the ordinary
register DAG is built, `addGirFrameHazardEdges` turns every non-self
`gap == 0` frame hazard into an ordinary DAG edge:

```text
producer --same-trip RAW/WAR/WAW--> consumer
```

An edge means the consumer is not in the ready set until the producer has
issued. The ready queue may choose among other legal nodes, but it cannot invert
this pair. A pair split across scheduling regions is already ordered by region
sequence; an in-region edge that would form a cycle is a frame-model error.

`buildGirFenceWindowConstraints` also resolves alternate-frame WAR paths on the
incoming order. It classifies ring aliases, non-neighbor paths, loop wraps,
exact-owner precedence, and mixed-direction ambiguity once in GIR analysis.
`pinGirFenceWindows` then filters those endpoints to the current scheduling
region and applies them to both halves of a split fence before ready-queue
planning. The DAG applicator does not read `GirActionData`.

The same integration chains all physical pieces of one GIR fence action in
their emitted order. `validateGirFrameHazardOrder` checks the incoming order and
the scheduled order, and the pass invalidates and rebuilds the hazard analysis
after scheduling. In GIR frame mode the scheduler does not use the legacy LDS
memory-token dependencies; the frame hazards are the ordering authority.

### Barrier linking is per ring

The ready queue reconciles the WMMA windows of a WAR barrier and the RAW barrier
after it, because `WAR -> tensor_load -> RAW` is one ring's refill cycle. That
pairing is only meaningful within a ring: with two operand units in flight, the
full cross product also orders one unit's WAR fence against the other unit's RAW
fence, two barriers naming no common storage. `RegionDependencies` carries
`storageRing` to the queue, and a pair whose ring sets are disjoint is skipped.

The map is optional. Without a frame graph it is null, every ring set is empty,
and all pairs stay eligible — so a scaffold barrier keeps the linking it has
without the pipeline.

---

## GirFencePlacementPass

Decides where workgroup barriers go over **one unchanging program**. It returns
immediately if no hazard is cross-agent. Nothing touches the IR until the plan
is final, so no hazard index goes stale under an insertion and an undo costs a
set erase.

The plan is a `Markers` set of instructions a fence has been decided to precede.

### The frame CFG

`buildFrameCFG` numbers every `(block, frame)` node and records its predecessors.
Nodes are assigned in program order; a `(block, frame)` reachable only through
the edge set still gets a node, because dropping its edge for want of one is
what leaves a hazard undischarged.

### Mandatory RAW ownership

Before the general cut, `rawMarkers` gives each cross-agent RAW a latest
physical publication point. RAWs from the same logical producer action and
counter may share an earlier deadline when that slot is legal for every edge,
both sides share at least one frame-graph distance (`gap`), and no same-counter
issue, existing wait or barrier lies between their deadlines. Requiring a
shared `gap` keeps distinct dynamic instances of a loop-carried producer (for
example `gap=2` from two trips ago, already drained on the prior iteration, vs
`gap=1` from the previous trip, still in flight) on separate markers while still
merging multi-path consumers of the same dynamic write. Crossing no issue is
what keeps each edge's FIFO rank.

A crossed issue is not disqualifying when **every** hazard on both sides names
one producer *instruction* (`sharesOneProducer`). A fused unit writes several
operands from one `tensor_load_to_lds` — A and MXSA under TDMFuse — and those
accesses are discharged together, so the earlier deadline is the same proof
taken sooner: stricter, never weaker. Without that case the two halves of one
fused unit land on separate markers, and the second fence protects a storage the
first already published.

Fences are **not** merged by distance. Folding a later fence into a nearby
earlier one removes the work that was paying for its wait, which costs more than
the barrier it saves; the dscnt-neutral WAR reuse below is a different rule and
moves no wait earlier.

These markers are ownership points, not ordinary hitting-set candidates. Moving
a RAW to an older barrier can shorten its in-flight interval and turn a graded
wait into an unnecessary drain.

### Phase 1 — cut

Least fixpoint of the may-reach set over producers with no fence crossed since.
The meet is **union**, so a producer unfenced on any incoming path is unfenced
here. A materialized barrier publishes everything, so its kill is total, and a
virtual marker kills by storage class (`coversHazard`) — deliberately coarse,
because a finer test here invents redundant fences: each one then looks like it
covers only its own hazard.

While any hazard is violated, mark the slot with the deepest residual and
re-solve.

This coarseness is why ownership cannot be read off this walk. Phase 3c replays
the same dataflow with a narrower kill once placement is settled.

### Phase 2 — cover position

The fixpoint answers *liveness*; the wait pass asks *position* — does a barrier
stand before this consumer. For every cross-agent hazard with no barrier before
its consumer, mark the consumer. The query goes through `lastBarrierBefore` with
the plan as `alsoFences`, so both phases speak of the same fences.

### Phase 3 — shrink auxiliary cuts

Greedy placement overshoots. Drop each auxiliary WAR/WAW marker in turn and
keep it dropped if no violation reappears. Mandatory RAW ownership markers are
not candidates.

### Phase 3b — wait-aware ownership

The pass calls `buildGirFrameWaitPlan` against the still-virtual marker set. A
tensor RAW that produces no tensor wait publishes no new completion, so its RAW
ownership is removed, unless it is cross-agent and no other barrier covers every
path of it: a wait alone does not order the waves. One marker can own tensor RAWs and LDS RAWs at once (a
`ds_load` reading both a tensor-written tile and a cross-wave `ds_store`), so
only the tensor RAWs are removed and the LDS RAWs stay with their dscnt wait. An
LDS RAW without a dscnt wait was retired at an earlier fence, as when every wave
reads a StreamK ticket before the tiles that reuse its storage; it is removed too,
but only when the other fences cover every path of the hazard.
If that leaves a marker with no LDS RAW and no owned hazard kind, the marker is
retired and the cut, positional coverage, auxiliary shrink and wait plan are
closed again. A WAR/WAW path that merely happened to cross the retired
RAW marker therefore receives its own marker and counter wait. A retired marker
may not be selected again; doing so means fence placement and wait ownership
have no common fixpoint.

The final plan rejects a marker owning a tensor RAW without a tensor wait, except
one kept because no other barrier covers the RAW, and one owning an LDS RAW
without a dscnt wait. It also checks that two pure WAR barriers with no LDS write
between them (a tensor fill, or a DS store such as storeRemap's) were not left
mergeable.

### Phase 3c — the discharge

Placement is now final; what each fence *discharges* is read off that final set.

Placement is multi-staged: `rawMarkers` proposes RAW sites, the wait plan
confirms which are real, and merge, shrink and wait-aware retirement move them.
A discharge recorded while that was still happening names fences that later
merged or retired, so the record built along the way is kept only as "what this
marker was **placed for**" and is then replaced by one replay of the
materialization dataflow over the surviving markers.

Two things make that replay answer the ownership question rather than the
placement question:

- **The kill is gated on what each marker was placed for on the current frame,
  not on `markerCoverage` or a flattened set across frames.** Phase 0 seeds
  `markerCoverage` from a path query, which widens it, and flattening
  `finalOwnership` across frames would let an earlier marker in a `ring >= 2`
  loop borrow another frame's storage class and steal hazards from a later
  marker in the same block.
- **The kill class is per producer occurrence and gap-ordered.** `coversHazard`
  compares kind and storage only, which is the right question for placement —
  *is some generation of this slot fenced here* — but too coarse for ownership,
  because a fence answering for `RAW:7` in one frame would kill another frame's
  `RAW:7`, and a fence placed for a larger `gap` (an older trip's copy) must not
  kill a smaller-`gap` (newer) hazard of the same producer. The replay passes
  the per-frame `placedFor` table, narrowing the class to
  `kind && storage && producer && producerFrame && covered->gap <= hazard.gap`.
  It is the only caller that does; every placement call site passes `nullptr`,
  so the fixpoint is untouched.

Each killed hazard is filed under its **consumer's** frame — that is the frame
the query at the fence's block will ask about.

The result is a `GirFenceCoverage`: `fence -> frame -> hazards`. Hazards are
held **by value**; placement invalidates the hazard analysis before any consumer
reads the record. `merge(into, from)` folds one fence's entries into another,
frame by frame, as a barrier merge does to the fences it collapses.

### Phase 4 — materialise

Only now does the plan become instructions. Each marker gets a signal/wait pair
inserted before it:

```asm
    s_barrier_signal -1
    s_barrier_wait -1        // GIR fence
```

A marker in a block only some waves reach is moved first, since a barrier there
hangs the workgroup: out of a GIR block's skipped seam, and out of the divergent
region of each branch the contract's `divergent` records name, to ahead of the
outermost such branch. The kernel is refused when memory the marker covers moves
between that branch and the marker, or when the branch leaves a loop, so that no
place ahead of it is on every wave's path. A generation may advance in between,
as when only some waves swap an LDS address: the discharge is then filed under
the frames that lead from the branch to each consumer. The kernel is refused when
the marker led to a consumer and the branch does not.

The loaded frame contract disables the legacy token-absence fallback;
the frame counter flow supplies this barrier's waits.

The wait half also carries a diagnostic comment listing every kind the barrier
owns, for example:

```asm
    s_wait_dscnt 0
    s_barrier_signal -1
    s_barrier_wait -1        // GIR fence (WAR)
```

Materialization also writes the Phase 3c discharge onto each fence and stores it
on the function under `kGirFenceCoverageKey` for later passes to query.

---

## The barrier's memory token

`StinkyBuildImplicitDependencyPass` reads `GirFenceCoverage` and gives each
materialized barrier the LDS slots of the hazards it discharges, on its block's
**selected scheduling frame**. For a split all-wave barrier both halves get the
same set, since both answer for the same cut.

**The token is the discharge set, not the live set.** A barrier's `live.clear()`
in the placement fixpoint is liveness moving on, not a discharge: a hazard an
earlier fence already answered must not be tagged again on a later one. Tagging
it anyway makes a barrier look like it publishes slots it does not, which shows
up as spurious `s_wait_dscnt` on the token chain.

The token does double duty, and both jobs need it to be exactly the discharge
set:

- it is the **ownership record** — which slots this fence publishes; and
- it is the scheduler's **anti-hoist constraint** — a read may not float above a
  fence that carries its slot.

That second role is why narrowing the token without also fixing where the
discharge is computed is unsafe: a read floats above the fence that was its only
publication point, and the counter flow then reports
`Cross-agent GIR hazard has an unfenced exact frame-graph path`.

### Worked example

Three unrolled loop copies over an eight-slot ring, as the assembly comments
show them (`GIR to sync LDSn`):

```text
B1 {RAW:3}                B2 {WAR:0,1,2  RAW:4,5}   B3 {WAR:3  RAW:6}
B4 {RAW:7}                B5 {WAR:4,5,6  RAW:0,1}   B6 {WAR:7  RAW:2}
B7..B9 repeat B1..B3
```

To check a barrier's token by hand, read the segment that follows it: the WAR
slots are the ones its `tensor_load`s overwrite, and the RAW slots are the ones
its `ds_load`s consume **minus whatever an earlier barrier already discharged**.
`B1`'s segment reads slots 0, 1, 2 and 3, but 0 and 1 were discharged at `B5`
and 2 at `B6` of the previous sub-iteration, so `B1` owns slot 3 alone.

`tests/filecheck/gir_fence_token_discharge.stir` pins both directions: a loop
barrier that must *not* re-tag a slot the prologue already fenced, and one that
must carry both slots because it is the first to answer for either.

---

## insertGirFrameWaits

Derives every wait from the frame graph. It calls `buildGirFrameWaitPlan` and
emits the result. It is not a pass of its own: the gfx1250 pipeline runs it as
the last step of `StinkyWaitCntInsertionPass` (`WaitCntInsertionOptions::girFrameWaits`),
and `stinkytofu-opt` reaches it with `--StinkyWaitCntInsertionPass=girFrameWaits`.

### Counters

Only `CK_DS` and `CK_Tensor` are handled here. `counterFor` picks by hazard kind:
a RAW takes the producer's counter; otherwise a DS endpoint on either side makes
it DS, and everything else is tensor.

`waitToDrain(counter, n) = clampWaitCount(n - 1)` — if `n` same-counter issues
stand at or after the producer when control reaches the anchor, retiring the
producer means waiting until `n - 1` remain.

### Anchors

```cpp
if (!hazard.crossAgent) { addPotential(hazard.consumer, hazard.consumerFrame, hazard.gap); }
else for (const GirHazardFenceOwner& owner : plan.byHazard[h].owners)
    addPotential(owner.anchor, owner.anchorNode.frame, owner.producerToAnchorGap);
```

A same-wave WAW between two DS stores gets no wait: one wave's DS instructions
complete in the order they issue, and the scheduler edge fixes that order. Any
other same-wave hazard anchors on its consumer. A cross-agent hazard anchors on the
barrier that discharges it, resolved **by position** through `lastBarrierBefore`
rather than by any fence-to-hazard table, so a barrier StinkyTofu placed itself
anchors exactly like one it inherited. A cross-agent hazard with no barrier is a
fatal error.

`buildGirPlanFenceCoverage` runs that position query once for every cross-agent
hazard and returns a `GirHazardFenceCover` per hazard: the fences covering it on
each exact dynamic path, the frame each stands on, and whether any path is left
unfenced. One walk, so every consumer reads the same answer. Placement asks it
repeatedly while marks change, so it goes through `GirPlanFenceCoverageCache`,
which rewalks a hazard only when a mark flipped in a block that walk entered.
`GirFrameWaitCache` does the same for the wait flow's span walks against the
waits decided in each block. Note this is a
*different* question from Phase 3c's discharge record: this one asks **which
fences stand on the path** (and may name several), while the discharge asks
**which single fence answered for this hazard**. Both exist; do not substitute
one for the other.

For a split all-wave barrier, the anchor is its signal. A same-trip cross-agent
WAR therefore emits its `s_wait_dscnt` before the signal, not between signal and
wait and not after the barrier.

### Infeasible branch paths

A PrefetchGlobalRead=2 prologue skips its second fill when the loop counter is
1, then tests the same unchanged counter again to send that path to the
one-trip exit. In the static CFG the skipping path still reaches the loop with
only the first fill in flight, so the loop's reads would wait for the newest
fill on every trip.

Each path of the span walk therefore carries the `ScalarBranchFacts` its own
instructions prove from the producer on (eq/ne `s_cmp_*_u32` against a literal;
a write of the register clears them) and does not take an `s_cbranch_scc0/1`
edge they contradict. `WaitDataflow` applies the same rule to its queues, and
both read the edge through `edgeScc`. Other compares and branches prove nothing.

The hazard analysis keeps only the nearest distance of a producer-consumer pair,
and in that prologue it is the skipping path's: the path that runs crosses one
GIR block more, the second fill's. When the facts rule out every path that
reaches the anchor at the hazard's distance, which a walk without the facts
confirms by reaching it, `walkSpan` looks up to `kMaxFeasibleDetour` GIR blocks
further for the nearest distance at which a path that can run reaches it. If
none does, it answers without the facts, which is never weaker. A walk that
misses the anchor even without the facts disagrees with the hazard analysis and
is reported as such. A ruled-out path is not an unaccounted one: it ends where
the program would.

Fence placement counts the issues across a span with the same walk
(`girFrameIssuesAcrossSpan`), so the facts apply to the waits it plans as well.

### The span walk

`walkSpan` counts how many same-counter issues stand at or after the producer
when control reaches the anchor. It walks the hazard's **own span** rather than
reading a per-node state, because a state keyed by `(instruction, frame)` cannot
hold an occurrence a full ring period back: with ring 2 the read two trips ago
and this trip's read are the same key, so the newer overwrites the older and the
lookup answers 1 for a producer a full loop of issues has since buried.

Three properties are deliberate:

- **State deduplication, not a budget.** The frame graph is a graph, so the same
  state is reachable many ways. Deduplicating the full state makes the walk
  finite and complete.
- **`perPred` takes the minimum over all paths through each predecessor**, not
  merely the predecessor of one globally cheapest path.
- **`count = -1` is not the same as "unaccounted".** See below.
- **The anchor must match at the hazard's exact span**, or at the nearest one a
  path that can run reaches (see above). Seeing the same static barrier on an
  earlier frame step does not let a RAW bind to an unrelated publication point.
- **Existing waits retire entries.** `observedWaitDrains` decodes the opcode and
  literal operand (using modifiers only as a fallback), so waits inserted by the
  generic pass participate in the same simulation.

#### Unaccounted spans

A walk that reaches the anchor on no path proves the producer retired *only* if
every path got there by retiring. A path that ran out of span, or off the end of
the frame graph, was never modelled at all. The two must not share a return
value: treating "I could not model this" as "no constraint" is how a missing
wait becomes silent. `SpanResult::unaccounted` records it, and
`ST_GIR_SPAN_STATS=1` reports the count per function. It should be 0.

### Closing the decisions

`closeDecisions` reaches a fixpoint by **strengthening only**, from "no wait"
downwards. Both directions converge, but only this one reaches the weakest safe
assignment: seeding every anchor at 0 drains the queue at each anchor before the
queue is ever read, so a loop-carried producer is never in flight, its rank is
never observed, and 0 re-derives itself — self-consistent and maximally strong.
Seeding at `kUnused` leaves the pipeline at its real depth.

A final `simulate` re-checks every site; a decision weaker than the requirement
is a fatal error, never a pass.

### Removing and rejecting redundant waits

Strengthening closure can make a later provisional site unnecessary after an
earlier wait is chosen. The solver tries removing one site at a time, re-closes
the full decision system, and accepts the removal only if it and every earlier
accepted removal remain unused. Accepted removals produce `[gir-relax]` traces.

After materialization planning, a forward CFG dataflow computes the upper bound
already established for DS and tensor counters by existing waits and
intervening issues. A planned wait that is weaker than or equal to that bound
cannot change the counter and is a fatal counter-model defect
(`GIR counter flow produced redundant ...`), not an instruction silently kept
in the output.

### Promotions and tail drains

Where several predecessors reach one anchor with different requirements, the
anchor can take the *weakest* common wait and each cheaper edge gets a drain in
its predecessor's tail instead. `derivePromotions` does this only when the
predecessor is in the pass's covered region, has this block as its sole
successor, and no wait already stands in the anchor's prefix.

### Emission

```cpp
if (spec.dsCount     != kUnused) -> s_wait_dscnt <n>
if (spec.tensorCount != kUnused) -> s_wait_tensorcnt <n>   (+ MemTokenData)
```

Tail drains are emitted before the predecessor's terminator when that terminator
is a branch.

---

## Relationship to `StinkyWaitCntInsertionPass`

**Two passes insert waits and they answer different questions.** The frame walk
covers storage hazards named by the contract. The token dataflow in
`StinkyWaitCntInsertionPass` covers register def-use — for instance the `dscnt`
before a `v_wmma` that consumes a `ds_load`'s destination registers.

The generic pass runs first. The GIR pass credits its waits, then emits only the
additional storage ordering still required. Consequently:

- a `dscnt 0` before a WMMA, with no GIR WAR fence or overwrite there, is
  normally a generic register RAW wait;
- a same-trip GIR WAR can emit `dscnt 0` immediately before a same-wave
  `tensor_load`, or before the signal of a cross-agent GIR fence;
- a GIR WAR need not be zero: if newer DS issues may remain in flight, a graded
  `dscnt N` retires only the aliased reader; and
- absence of a finite `counter=ds` `[gir-wait]` record means the GIR pass emitted
  no DS wait at that anchor. Compare pass dumps with and without
  `girFrameWaits` for definitive attribution.

## Related documents

- [GIR Frame Contract](gir-frame-contract.md) — the input
- [Insert Cluster Barrier Pass](cluster-barrier.md) — the `-3` barriers, a
  separate mechanism with its own placement rules
- [Architecture](architecture.md) — pass pipeline overview
