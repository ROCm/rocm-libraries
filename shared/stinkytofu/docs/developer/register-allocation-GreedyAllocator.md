# The greedy allocator

Weighted first-fit with eviction. Five registered names share one implementation, differing only in two flags and a placement policy.

- [Register allocation](register-allocation.md) — the framework this plugs into, including the scope axes of `AllocationScope` (section 3) and the rules table (section 14)
- [SSA representation](ssa-representation.md) — values, use lists, `AllocationResult`
- [Lift Asm registers to SSA](lift-asm-registers-to-ssa-pass.md) — where the `PhysicalBinding` hints come from

## 1. Five names, one implementation

| Registered name | Class | Hints | Policy | Purpose |
|---|---|---|---|---|
| `greedy` | `GreedyAllocator` | follow | weight | prefer the register the producer chose; reproduces the input |
| `greedy-compact` | `CompactingGreedyAllocator` | ignore | weight | pack from the bottom, which is how the high-water mark comes down |
| `greedy-compact-freedom` | `FreedomOrderedGreedyAllocator` | ignore | freedom | the same, ordered by how boxed-in a block is rather than how hot |
| `greedy-compact-program` | `ProgramOrderedGreedyAllocator` | ignore | program | the same, in the order blocks become live |
| `greedy-compact-largest` | `LargestFirstGreedyAllocator` | ignore | largest | the same, the block needing the most register-time first |

All five are thin wrappers over one file-private `Greedy` class, reached through `runGreedyPlacement(context, followHints, policy)`. All five report an empty `AllocatorCapabilities`:

- `mayRecolourMerges = false` — an affinity set keeps a merge and its incoming values on one register, so lowering never needs a copy on a merge edge;
- `maySpill = false` — no range is ever split, so there is nothing for scratch or waitcnt to integrate.

Both flags false is what makes the output applicable at all, so no variant can be refused by the capability gate.

A policy never sees a rule and never sees an architecture. It queries `context.rules`, so every variant — and anything added later — is subject to every Active rule of whatever chip it runs on. Placement goes through `reachableAt`; preference goes through `pickBase`, shared by placement and eviction (section 6.1).

A function with no SSA values returns an empty `AllocationResult`, not an error.

## 2. Six phases

```mermaid
flowchart TD
    Start["runGreedyPlacement(context, followHints, policy)"] --> Build["1 - buildBlocks<br/>tie values into placeable blocks"]
    Build -->|infeasible| Fail["Expected error<br/>nothing mutated"]
    Build --> Fold{"followHints?"}
    Fold -->|yes, hints on| Measure
    Fold -->|no| FoldPairs["2 - foldPairs<br/>merge blocks a preference wants on one register"]
    FoldPairs --> Measure["3 - measure<br/>weight, freedom, hint base, pin reason"]
    Measure --> Plan["4 - planBanks<br/>quadrant=plan only: a VGPR bank per block used in a loop"]
    Plan --> Place["5 - place<br/>pinned, capped, planned, then policy order, with eviction"]
    Place -->|"no register, and a plan was made"| Replan["rerun without the plan"]
    Place -->|"no register, and something was folded"| Retry["retry with folding off"]
    Place -->|"no register, nothing folded"| Fail
    Replan --> Emit
    Replan -->|"no register, and something was folded"| Retry
    Replan -->|"no register, nothing folded"| Fail
    Place --> Emit["6 - assign<br/>base + offset per member"]
    Retry --> Emit
    Retry -->|still no register| Fail
    Emit --> Result["AllocationResult"]
```

Every refusal is an `Expected` error naming the kernel. The driver mutates nothing on failure, so a refused greedy run is indistinguishable from one that never ran.

Two things about that diagram are worth saying out loud.

**Folding only happens with hints off.** Hint-following exists to reproduce the producer's numbering. Folding two blocks the producer kept apart leaves them with no hint they agree on, so the run would stop reproducing anything, which is the one thing it is for.

**A fold never decides whether a kernel colours.** Folding asks placement for one long run of registers where two shorter runs would have done. If that is what refused the colouring, the whole run is retried with folding off. A soft rule may make a colouring better; it may not make it impossible. When the retry refuses too, its refusal is the one returned, with the folded attempt's own appended on a `with folding:` line, so a fold that ran and also failed does not read like no fold at all.

**Neither does a bank plan.** Under `quadrant=plan` the context carries a cost for each choice of VGPR banks (`AllocationContext::bankCost`), and a compacting run gives each block used in a loop a bank before it places anything (section 6.1). Those blocks are placed right after the capped ones, most register-time first, so each finds room in its bank before the queue fills it. A plan sees neither alignment nor fragmentation, so placing by it can refuse where placing without it would not. The run then starts over without the plan, folding retry included. That rerun is the one `quadrant=any` makes, so a refused plan leaves the kernel the colouring it has without one; a planned run without folding is not tried, since it would be neither. The planned attempt's refusal goes to `AllocationContext::planOutcome` for the report, or onto a `with the bank plan:` line when the rerun refuses too. A hint-following run never plans, for the reason it never folds.

## 3. It places blocks, not values

Two constraints tie values together, and both must hold at once:

| Constraint | Requirement | Expressed as |
|---|---|---|
| `tupleRuns()` | unit *i* of an operand sits at `base + i` | `relate(first, unit_i, i)` |
| `affinitySets()` | a merge and its incoming values share one register | `relate(first, member_i, 0)` |

Both have the shape *b sits δ units from a*, so a single union-find that carries an offset to its root absorbs both. Each resulting class becomes a **block**: a contiguous span whose members sit at fixed offsets and which is placed as a unit.

Solving them together is required, not tidier, because tuple runs overlap in real code:

```text
v[4:7] = ds_load_b128(...)      run A: %2 %3 %4 %5 consecutive
ds_store_b64(..., v[4:5])       run B: %2 %3       consecutive
v4     = v_add_f32(...)         defines %6
ds_store_b128(..., v[4:7])      run C: %6 %3 %4 %5 consecutive
```

Runs A and C force `%2` and `%6` onto the *same* offset — a partial overwrite of a wide range must land where the original unit went. Honouring each run on its own would let a later placement silently break an earlier one.

After grouping, each block is normalised: its lowest offset becomes 0, `width` is `highest - lowest + 1`, members are sorted by `(offset, value)`, and the leader is the smallest member ID. Nothing downstream depends on which value happened to become the union-find root.

### 3.1. What a block carries

Beyond its members, a block records four things the policies read:

| Field | Meaning |
|---|---|
| `weight` | how hot the block is; see section 5 |
| `maxIndex` | the tightest ceiling any member is under, when an operand field cannot reach the whole file |
| `placementFreedom` | how many bases the block could legally take, ignoring who holds them |
| `preferences` | indexes into `constraints.preferences()` naming one of its members |

`placementFreedom` is one number for how boxed-in a block is. An unconstrained single register has the whole file; an 8-wide range restricted to even bases has about half of it; a 2-wide range capped to the first bank has an eighth. That single number is what lets the freedom policy replace a special case (section 5.1).

### 3.2. Rejected before any placement

| Check | Condition | Message |
|---|---|---|
| Offset contradiction | two runs imply different offsets for one pair | `operands disagree about where %6 sits relative to %2` |
| Merge vs operand | an affinity set needs δ 0 where a run needs δ ≠ 0 | `%9 and %5 need one register, as a merge and its incoming values do, but an operand needs them apart`; a set a rule made names the rule (`describeAffinity`) |
| Mixed class | members of one block are in different classes | `%3 is class s but is tied to %2 in class v` |
| Class not allocated | `indexCount(class) == 0` | `%2 is class a, which this target does not allocate` |
| Too wide | `width > indexCount(class)` | `values tied to %2 span 9 registers, more than the 8 v registers ...` |
| Same offset, both live | two members share an offset and their ranges overlap | `%2 and %6 are forced onto one register by their operands but are live at the same point` |
| No legal base | every index is forbidden by an Active `forbidsBase` rule | `no s base is legal for %2: rule ScalarTupleAlignment (...)` |

Two members sharing an offset is legal — it is the overlapping-run case above — and is sound exactly while their ranges are disjoint. The last-but-one check is what enforces that, before placement rather than during it. The last check is `checkFeasible` consulting the table so a block that can *never* be placed names the rule instead of exhausting every base and reporting "no register is free".

## 4. Folding a pairing

A pairing rule says two values would rather share a register (see [register allocation](register-allocation.md) section 14). There are two ways to grant that wish, and this is the stronger one: put both values in one block, so they share by construction rather than by luck of placement order.

```mermaid
flowchart LR
    subgraph before [Before]
        H1["block A<br/>%acc0 at offset 0"]
        G1["block B<br/>%acc1 at offset 0"]
    end
    subgraph after [After]
        F1["one block<br/>%acc0 and %acc1 both at offset 0"]
    end
    before -->|"foldPair"| after
```

`foldPairs()` walks every preference and tries `foldPair` on each. Folding is deliberately conservative — it declines in six cases, and every decline simply leaves the pairing to scoring instead:

| Declines when | Why |
|---|---|
| the rule does not want one register | asked as `satisfiedBy(k, k)`: would a single register satisfy you? A rule wanting its pair merely *near*, or *apart*, says no |
| the two are already in one block | nothing to do |
| either block is pinned | folding would drag the partner onto a fixed register, deciding the colouring instead of preferring one |
| the ceilings differ | a ceiling belongs to the one value whose field cannot reach past it; folding would apply it to every member, and one capped scale operand could confine a whole accumulator chain to the first bank |
| two members would land on one register while both live | that is a real conflict, not a preference |
| the folded block has no legal base | it could never be placed |

That first row is the neat part: because folding means "one register", asking a rule about a key against *itself* asks exactly the right question. Nothing in the allocator needs to know what any rule means.

Folding cannot produce a wrong colouring — two values are folded only when their ranges are disjoint at every register they would share. It can only ask more of placement, which is what the retry in section 2 is for, and a refusal after that retry still says where the folded attempt stopped.

## 5. Order

Order is most of the policy, and a policy is three small decisions:

```cpp
struct PlacementPolicy {
    const char* name;
    bool (*placesEarly)(const Block&);                       // ahead of the queue
    bool (*placesBefore)(const Block& lhs, const Block& rhs); // order within it
    bool (*mayEvict)(const Block& evictor, const Block& occupant);
};
```

Function pointers rather than virtuals: a policy is three stateless decisions, and this way each lives entirely in its own file while the engine branches on none of it. Invariants that are *not* a matter of policy stay in the engine — it decides that a pinned block never moves and that nothing is evicted past `kMaxEvictionsPerBlock`; the policy only answers which of two blocks has the stronger claim.

Weight itself is the same in every policy, whether it orders the queue or only settles evictions:

```text
weight(block) = Σ over members:  useCount × 10^min(depth, 4) / max(1, length)
```

| Term | Source |
|---|---|
| `useCount` | `StinkySSAValue::useCount()` |
| `depth` | how many loops in `AllocationContext::loops` contain the member's defining block |
| `length` | `LiveRange::length()` |

| Constant | Value | Role |
|---|---|---|
| `kBankCostLoopWeight` | 10.0 | multiplier per loop level (`loopNestWeight`, `BankCostModel.hpp`) |
| `kBankCostMaxLoopDepth` | 4 | depth stops growing here |
| `kMaxEvictionsPerBlock` | 2 | per-block eviction cap |

Depth enters as a *multiplier*, not a factor. Written literally as `useCount × depth / length` it would zero every value outside a loop. As it stands, a short range read often inside a loop outranks a long-lived value read once, which is the usual block-frequency intuition without a frequency analysis to draw on.

### 5.1. The policies compared

| | `weight` | `freedom` | `program` | `largest` |
|---|---|---|---|---|
| `placesEarly` | blocks with a ceiling, in a phase ahead of the queue | nothing; the order already says it | as `weight` | as `weight` |
| `placesBefore` | heaviest first, ties by leader | fewest legal bases first, then weight among equals | earliest first live slot first, the wider block among equal starts | most width × live span first |
| `mayEvict` | a strictly heavier block, and never a capped occupant | a block with fewer places to go displaces one with more | as `freedom` | as `weight` |

The difference is a special case versus a principle. A capped block is confined to one bank that every low-packing block competes for, and weight order reaches it far too late — so the weight policy needs a phase ahead of the queue, and has to refuse to evict a capped occupant as well, since evicting one returns it to the worklist where the same ordering failure happens again one block at a time.

The freedom policy needs neither. A ceiling is simply a small `placementFreedom`, so ordering by freedom says what the phase was saying. Weight still decides between blocks that are equally free, which is most of them: an unconstrained single register has the whole file, so singles tie and sort exactly as before. A bank plan is the exception (section 6.1): its blocks go ahead of the queue, where no freedom order can put a capped block in front of them, so under a plan the engine places capped blocks in the phase ahead of them whatever the policy.

The program and largest-first policies reuse those decisions and change only the queue order (`OrderedGreedyAllocators.cpp`). Each block records `start`, the first slot any member is live, and `span`, the slots from there to where the last member's range ends; a block that is never live starts after everything.

- **Program order** is the linear-scan idea. A register comes free when the range in it ends, and the next range to start takes the lowest free one, so for single registers in straight-line code it needs no more registers than are live at the peak. Weight order can need more: placing a heavy late value first can split the registers early values would have shared. Wide blocks, alignment and ceilings are where program order can still need more, or refuse. It evicts as `freedom` does, so a late, boxed-in block can still reclaim a register an earlier, more mobile block took.
- **Largest first** is the order LLVM's greedy allocator assigns in: a long or wide block needs the same registers free for all of its life, so it is the hardest to place late. It evicts by weight, as LLVM evicts by spill weight.

Neither is the default. On the 39-kernel corpus that motivated them, program order with held scale operands coloured every kernel, but packing late values into low registers can add `s_set_vgpr_msb` switches inside a loop, so the choice is per kernel, through an allocator chain if need be (register-allocation.md section 12.2).

## 6. Placement and candidates

```text
place every pinned block at its hint base          # refuses the function if it cannot
sort the rest by policy.placesBefore
while worklist:
    b = pop
    if b is already placed: continue
    if tryPlace(b): continue
    base = lowest base whose occupants policy.mayEvict allows
    if there is none, or the global budget is spent: refuse the function
    unbind every occupant at base, requeue it, then bind b
```

Pinned blocks go first, so a freely placed block sees the registers it cannot move as already taken.

| Pin reason | Trigger | Note |
|---|---|---|
| `a function live-in` | any member is `isPinned()` | holds in every policy; a compacting run may not trade it away |
| `in a class this run is not colouring` | class outside `AllocationScope::classes()` | this is how one class moves while the rest stay put |
| `outside the region this run is colouring` | live range not contained in `AllocationScope::regionCut()` | this is how `regionEnd` keeps the remainder byte-identical |
| `in a register this run is holding` | a register named by `pinRegisters` | keeps the value lifted into it and takes no other |
| `in a register an operand with no VGPR bank selector names` | `holdUnbankableOperands`, under `unbankable=hold` or the first attempt of `unbankable=auto` | the producer's choice is known reachable; under `unbankable=allocate` these are placed under a ceiling instead |

One pinned member fixes the whole block, since members sit at fixed offsets from each other. A pinned block that cannot take its base refuses the function, and the message says which case it is:

```text
@kernel: %1 is a function live-in, so it must keep its original register, but it has none recorded
@kernel: %1 is a function live-in, so it must keep its original register, but v20 is already taken
@kernel: %1 is a function live-in, so it must keep its original register, but v300 is not allocatable
```

`already taken` versus `not allocatable` is exactly the `availableAt` / `reachableAt` split below.

`tryPlace` tries two candidates, in order:

1. the block's **hint base**, when `followHints` is set and it is available;
2. **`pickBase`**, which is first fit when nothing prices the choice and cheapest-base otherwise.

A hint base exists only when every member has a `PhysicalBinding` in the block's class, each `idx` is at least its own offset, and all members agree on `idx - offset`. Any disagreement drops the hint entirely.

Availability is asked in two separate steps:

| Test | Asks |
|---|---|
| `reachableAt` | the run fits the class, every index is allocatable and under any ceiling, no Active `forbidsBase` veto, and a held register takes only the value lifted from it |
| `availableAt` | `reachableAt`, plus every member's range is conflict-free in the matrix |

Keeping them apart is what lets a refusal say whether a register is off limits or merely occupied.

### 6.1. `reachableAt` and `pickBase`

`reachableAt` is the single funnel every candidate base passes through — `availableAt`, the evictable-base search, and the pinned path all reach it — so one call subjects placement, eviction, and hint-following to an Active `forbidsBase` rule at once. A held register is the same funnel (`mayOccupy`): a value not lifted from that register cannot sit there, including during eviction.

When `place()` still has no register, the message names a rule that narrowed the search rather than blaming pressure alone: `no s register is free for %41 ... (rule ScalarTupleAlignment also forbids some bases)`.

`pickBase` is shared by `tryPlace` and the evictable-base search on purpose. A preference honoured in placement and ignored in eviction is worse than none: the allocator would spend an eviction to reach a base it was told to avoid.

It scores a base two ways, and both come from the rules table:

```text
costAt(block, base) = baseCost(class, base, width)            # an index that is legal but worse
                    + Σ benefit of each preference this base leaves unmet
```

Preferences are resolved once per `pickBase` call rather than per candidate, and only pairings whose partner is *already placed* count — a block whose partners are all still unplaced scores the same everywhere, so it takes the first-fit path instead of scanning to find that out.

Without an Active price and with no open pairing, `pickBase` is plain ascending first-fit, early exit included, so a chip with no preference keeps exactly today's colouring. With one it takes the cheapest acceptable base, ties going to the lower index so the result stays deterministic. Costs from several Active rules simply sum, so magnitude is load-bearing in a way a veto's is not — calibrate within one chip's table and never across two.

The scan stops as soon as a base costs nothing, since penalties are never negative and zero is the best any base can do. That early exit is why a preference's `benefit` must never be negative.

A block with a planned bank (`Block::plannedBank`) has `pickBase` first scan that 256-register VGPR bank, lowest base first, and take the first acceptable base without scoring; only when that bank has no room does it fall through to the whole-file search above. Under `quadrant=prefer` (`AllocationContext::preferProducerQuadrant`) `measure()` plans every V block with a hint into the bank that holds its hint base. An operand's bank is what its `s_set_vgpr_msb` slot selects, so a block that stays in the producer's bank needs no switch the producer did not already pay for. It is a preference rather than a rule, which is why it sits here and not in `reachableAt`: a block always falls back to wherever it fits.

Under `quadrant=plan`, `planBanks` (`allocators/BankPlanner.hpp`) chooses the bank instead, between `measure()` and `place()`:

- **What it plans.** Every unpinned, uncapped V block no wider than a bank with a member the cost model weights as used in a loop. Pinned blocks stay in the banks their hints imply, and capped blocks in bank 0, where every ceiling lies, since one comes from an operand field with no bank selector (a block capped higher would be undecided); every other block is undecided, which the model prices as `kUnknownBank`.
- **What a bank can hold.** Its free registers, allocatable and not held, against the live width of its planned and fixed members at every slot, kept per bank in a segment tree. A plan therefore never asks a bank for more registers than it has at once, but alignment and fragmentation are left to placement, which falls back to the whole file.
- **How it chooses.** Two starting points: each block in the producer's bank, largest first; and each block, in the order blocks become live, in the bank that costs least next to those already given one. The one that leaves fewer blocks without a bank and then costs less is kept. Deterministic hill climbing follows: a block moves to a cheaper bank with room, or swaps with a block of its width when the cheaper bank is full.
- **What it costs against.** `AllocationContext::bankCost`, a `BankCostModel`. The engine never learns why one bank costs more than another, so no policy names an encoding or a chip.

Two things deliberately *not* priced. A hint still wins outright when it is available and hints are on: following it reproduces the producer's numbering, which the whole shadow-comparison workflow rests on. And a price where the hardware wants a veto is the wrong channel: the compacting policies run with `followHints=false`, and a price binds only policies that ask; the policy most likely to break a placement rule is the one most likely to ignore a preference.

`forbidsBase` sees no instruction. Placement is decided per block of tied values, so a placement rule over-constrains every block of that class and width. [Register allocation](register-allocation.md) section 14.4 is why that is structural rather than an omission.

## 7. Eviction

Eviction is what makes this greedy rather than linear assignment.

A base is evictable when it is `reachableAt`, has at least one occupant, and *every* occupant is:

- not pinned;
- allowed by `policy.mayEvict` — strictly lighter under the weight policy, or less boxed-in under the freedom policy;
- still under `kMaxEvictionsPerBlock`.

The lowest such base wins. Occupants are unbound, counted, and requeued.

Termination needs more than the ordering. Work only ever moves to a block the policy ranks lower, but a requeued block can displace a third one, so a per-block cap plus a global budget of `blocks × kMaxEvictionsPerBlock + 1` bounds the total number of evictions.

With no evictable base the function is refused. The allocator neither splits nor spills; under `split=merges` or `split=all`, `RegisterAllocationPass` may split and colour again ([live-range splitting](register-allocation-live-range-splitting.md)):

```text
@kernel: no v register is free for %41 and the 3 register(s) tied to it (...);
         splitting is up to split=, and spilling is not implemented; ...
```

When `AllocationContext::splitAdvice` is set, this refusal and the capped phase's also write `SplitAdvice` for a split planner. It names the block that found no base. For every base it could take that values only occupy, the closest first, it also names which values hold them and whether each is pinned. A base that a pinned value holds part of comes last; among the others, fewer registers blocked, fewer values holding them and fewer points shared with the block come first, then the lower base. A run that folded writes none, since its retry is the refusal returned. The design that reads it is [live-range splitting](register-allocation-live-range-splitting.md).

## 8. Why `greedy` reproduces the input

**Hint-following cannot lower the high-water mark.** The hint is the producer's own register, the producer's colouring is legal, and a legal colouring never puts two overlapping values on one register — so every block finds its hint free, `pickBase` is never reached, and the output matches the input value for value.

A difference therefore means a hint was *unreachable*: an index past `indexCount`, reserved, or past a ceiling. It never means the hint was contended.

That is why `greedy` is the default of `RegisterAllocationOptions` and `stinkytofu-opt` — a shadow comparison shows genuine pressure rather than churn. The compacting variants skip step 1 of `tryPlace` and pack from the bottom, which is the only way the number comes down, at the cost of renumbering everything: that obscures a shadow diff and hands the post-RA hazard passes a denser schedule. A kernel's configuration defaults to `greedy-compact` anyway, because lowering the number is what the pipeline runs allocation for.

Pinned blocks treat the hint as a requirement in **every** policy, since that is what pinned means.

## 9. Determinism

The same input yields the same colouring. Five things guarantee it:

- members sorted by `(offset, value)`;
- the leader is the smallest member ID, not the union-find root;
- blocks the policy ranks equally are ordered by leader;
- folding walks preferences in table order;
- first fit and the evictable-base search both scan up from index 0.

`GreedyAllocatorTest.ColouringIsDeterministic` covers this, and `HintIsHonouredSoASimpleFunctionMatchesLegacy` covers section 8. `AllocationRulesTest.APreferenceChangesPlacementWithoutForbiddingAnything` covers a `baseCost` that is not a mere function of the index, `PlacementBlocksEvictionToo` covers a veto that `reachableAt` applies to eviction as well as placement, and the folding tests cover a fold that widens a block, a fold that gives way rather than refusing, and the same chain folding under `greedy-compact-freedom`. `ProgramOrderColoursAPathThatWeightOrderCannot` is the case section 5.1 describes, and the two `PreferringTheProducerQuadrant` tests cover section 6.1's bank preference and its fallback.

## 10. The placement table

When `AllocationContext::blockDumpPath` is set (the pipeline sets it under `StinkyTofuRegisterAllocationDump`, `stinkytofu-opt` under `--RegisterAllocationPass=...,dumpBlocks=<prefix>`), the engine writes one row per block after `place()` — whether it finished or refused — to that file:

| Column | Meaning |
|---|---|
| `class`, `leader`, `width`, `members` | what the block is |
| `start`, `span` | the first slot any member is live, and the slots from there to the end of the last range |
| `weight`, `freedom` | the two orderings' keys (section 5) |
| `capped`, `pinned`, `hint` | whether a ceiling limits it, whether it may not move, and its hint base (`-1` for none) |
| `plannedBank` | the VGPR bank `pickBase` searches first (section 6.1), `-1` for none |
| `placed`, `base`, `evictions`, `rank` | where it went, how often it was evicted, and its position in placement order (`0` for pinned blocks) |
| `refused` | `1` on the block the colouring stopped at |

The allocation driver names the file after the allocator and the attempt, `<prefix><allocator>.<allocate|hold>.tsv` (the pipeline's prefix is `<kernel>/ra/blocks.`), so both attempts of `unbankable=auto` leave a table. Every other setting that tries several things names its attempt too: `.<any|prefer|plan>` after the allocator under `quadrant=auto`, `.<shape|pin>` under `matrix=auto`, `round<r>.` after the prefix for split round r, and `sgprs.` for the SGPRs coloured alone under `classes=auto`, as in `blocks.round1.greedy-compact.prefer.pin.hold.tsv`. When folding is retried without folds, the table is from the retry.
