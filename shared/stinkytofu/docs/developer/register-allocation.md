# Register allocation on attached SSA

How a colouring policy plugs in, what it may read, and what it must not touch.

- [SSA representation](ssa-representation.md) — values, use-lists, block arguments, `AllocationResult`, `destroyAttachedSSA`
- [Lift Asm registers to SSA](lift-asm-registers-to-ssa-pass.md) — how physical `RegKey`s become those values
- [The greedy allocator](register-allocation-GreedyAllocator.md) — the three greedy variants, including how they honour placement and preference rules
- [Live-range splitting](register-allocation-live-range-splitting.md) — how to use `split=`, what is built, and the design for cutting a tied range with copies, so a colouring can reach the peak
- [Adding an architecture](adding-architecture.md) — a new triple's rules TU lives beside the pipeline, not inside it

## 1. The contract

Take a function carrying attached SSA, return an `AllocationResult`: every `StinkySSAValue` mapped to a physical `RegKey`.

Two terms recur throughout and mean one thing each:

| Term | Meaning |
|---|---|
| **the producer** | Whatever emitted the input assembly: TensileLite, through rocisa. Unusually for a compiler input, it has already assigned every physical register by hand. |
| **the producer's colouring** | Those original registers. Lifting records each one on its value as a `PhysicalBinding`, and `createLegacyColoring()` is the colouring that hands every value straight back the register the producer chose. |

The registers an input arrives with are therefore variable names and placement hints, not a final assignment — `hintFor()` offers them to a policy, which is free to place a value elsewhere.

Three rules hold for every policy.

| Rule | Consequence |
|---|---|
| `destroyAttachedSSA` is the only writer of `srcRegs` / `destRegs` | a policy never touches an operand, `setPhysicalBinding`, or a use-list |
| A refused colouring changes nothing | operands and attached SSA are left exactly as the lifter produced them |
| Every value must be assigned | a class a policy will not *move* is pinned to its original register, not skipped |

The third rule is easy to miss and shapes everything else: the verifier and destruction both demand a *total* colouring, so "leave this class alone" is expressed by assigning it the register it already had.

## 2. Framework

The policy is one replaceable object; everything around it is shared. A new policy is a class plus a registration line.

```mermaid
flowchart TD
    subgraph inputs ["1 - Shared inputs, rebuilt per function"]
        Slots["SSASlotIndexes"] --> Intervals["SSALiveIntervals"]
        Target["AsmTargetRegisters"] --> Constraints["AllocationConstraints"]
        Rules["AllocationRules"] --> Constraints
        Intervals --> Early["applyRuleWidening"]
        Rules --> Early
    end

    subgraph policy ["2 - Swappable policy"]
        Alloc["RegisterAllocator::allocate"]
        Matrix["PhysRegMatrix<br/>optional utility"] -.-> Alloc
    end

    subgraph driver ["3 - Driver checks, then applies"]
        Verify{"AllocationVerifier"}
        Destroy["destroyAttachedSSA"]
    end

    Early --> Ctx["AllocationContext<br/>all const"]
    Target --> Ctx
    Constraints --> Ctx
    Rules --> Ctx

    Pass["RegisterAllocationPass"] --> Gate{"capabilities<br/>supported?"}
    Gate -->|no| Refuse["refuse<br/>nothing mutated"]
    Gate -->|yes| Alloc

    Ctx --> Alloc
    Alloc --> Result["AllocationResult"]
    Result --> Verify
    Verify -->|fail| Refuse
    Verify -->|ok| Destroy
```

Two refusal points, and the driver owns both. A policy that never runs and a colouring that is rejected leave identical IR behind.

```cpp
/// Everything an allocator may read. Const on purpose: no allocator mutates IR.
struct AllocationContext {
    const Function& function;
    const SSALiveIntervals& intervals;
    const AsmTargetRegisters& target;
    const AllocationConstraints& constraints;
    const std::vector<Loop>& loops;
    const AllocationRules& rules;    // chip facts; a policy queries, never names a chip
    AllocationScope scope;           // classes and optional slot prefix this run may move
};

/// What lowering must support for this allocator's output to be applicable.
struct AllocatorCapabilities {
    bool mayRecolourMerges = false;  // needs copy insertion on merge edges
    bool maySpill = false;           // needs scratch and waitcnt integration
};

class RegisterAllocator {
   public:
    virtual const char* name() const = 0;
    virtual AllocatorCapabilities capabilities() const = 0;
    virtual Expected<AllocationResult> allocate(const AllocationContext&) = 0;
};
```

Everything but `function` is rebuilt on each call, in this order — `constraints` keeps a reference to `target` and `build()` also takes the rules table, so the order is not free:

| Field | Built by |
|---|---|
| `rules` | `AllocationRulesRegistry::forArch(triple, caps)`, then `force(overrides)` |
| `intervals` | `computeSSALiveIntervals(function)` — the program's own ranges, what the shadow report reads |
| `target` | `AsmTargetRegisters::forFunction(function)` |
| `constraints` | `AllocationConstraints::build(function, target, rules)` |
| `loops` | `detectLoops(function)` |
| allocator / verifier intervals | `applyRuleWidening(function, intervals, rules)` — identical until a `clobbersEarly` or `limitsOverlap` rule is Active |
| `scope` | `AllocationScope::wholeFunction`, or `upTo` when `regionEnd` is set, over the allocator intervals |

A policy decides two things: which value to colour next, and which candidate to take when the first is occupied. It does not derive legality from operands, does not verify, and does not apply. It also never learns which chip it is running on: it queries `context.rules`, and that is what keeps every present and future policy subject to whatever table applies. Section 14 is the rules themselves.

| Responsibility | Owner | Varies with |
|---|---|---|
| program points, live ranges | `SSASlotIndexes`, `SSALiveIntervals` | program |
| which registers exist and may be handed out | `AsmTargetRegisters` | chip |
| which placements and sharings are illegal, and which are merely worse | `AllocationRules` | chip, plus module caps |
| tuple runs, merge affinity, hints, pinning, read-write ties | `AllocationConstraints` | program |
| who occupies a register over which range | `PhysRegMatrix` (a utility, not part of the interface) | colouring |
| candidate choice and ordering | the policy | policy |
| capability gate, verification, application | `RegisterAllocationPass` / `allocateRegisters` | — |

`AllocatorCapabilities` is the seam that stops a policy producing a colouring lowering cannot apply. `destroyAttachedSSA` rejects a merge whose inputs and result differ, and nothing implements spilling, so both flags must be false to be applicable.

How the types relate — solid is ownership, dashed is a reference:

```mermaid
classDiagram
    direction LR
    class RegisterAllocator { <<interface>> }
    SSALiveIntervals "1" *-- "0..n" LiveRange
    SSALiveIntervals "1" *-- "1" SSASlotIndexes
    AllocationConstraints "1" *-- "0..n" TupleRun
    AllocationConstraints "1" *-- "0..n" AffinitySet
    AllocationRules "1" *-- "0..*" AllocationRule
    AllocationContext ..> SSALiveIntervals
    AllocationContext ..> AsmTargetRegisters
    AllocationContext ..> AllocationConstraints
    AllocationContext ..> AllocationRules : borrows, never owns
    AllocationContext ..> AllocationScope
    AllocationRulesRegistry ..> AllocationRules : builds by value
    AllocationConstraints ..> AllocationRules : build() calls addRelations
    RegisterAllocator <|-- GreedyAllocator
    RegisterAllocator <|-- CompactingGreedyAllocator
    RegisterAllocator <|-- FreedomOrderedGreedyAllocator
    RegisterAllocator <|-- LegacyIdentityAllocator
    RegisterAllocator ..> AllocationContext : reads only
    RegisterAllocator ..> AllocationResult : produces
    GreedyAllocator ..> PhysRegMatrix : uses
    PhysRegMatrix ..> AsmTargetRegisters : what is allocatable
    PhysRegMatrix ..> LiveRange : references, does not own
    AllocationConstraints ..> AsmTargetRegisters : class is allocatable
    RegisterAllocationPass ..> RegisterAllocator : selects by name
    RegisterAllocationPass ..> AllocationResult : verifies, then applies
```

`AllocationRules` owns its rows by value, so a table is copyable and an unregistered triple is an empty table rather than null. `AllocationContext` borrows it. There is no edge from a rule to any allocator, to `PhysRegMatrix`, or to the verifier: a rule describes, it never participates in search.

`AllocationContext` reaches only the shared side, so a policy cannot see the IR it must not mutate.

Where all of it lives, under both `include/stinkytofu/` and `src/`:

| Directory | Contents |
|---|---|
| `ir/asm/ssa/` | the SSA data model, plus `AllocationResult`, the colouring a policy returns |
| `ir/asm/` | `SymbolicRegName` (the name grammar) and `AsmSetSymbolMap` (`.set` collection), both read by symbol sync in section 11.1 |
| `analysis/asm/ssa/` | `SSASlotIndexes`, `SSALiveIntervals`, `computeFunctionShape` |
| `transforms/asm/ra/` | this pass, the allocator registry, the verifier, `AllocationConstraints`, `AllocationRules`, `AllocationScope`, `PhysRegMatrix`, `RegisterSymbolSync`, `createLegacyColoring`, and the policies under `allocators/` — those are private to `src/`, since selection is by name |
| `transforms/asm/ra/target/` | one rules TU per ISA triple, pulled in by that directory's `CMakeLists.txt`. Pipeline composition stays in `src/pipeline/backend/` |
| `transforms/asm/ssa/` | the lift pass and `destroyAttachedSSA`, the two ends of the SSA lifetime |

### 2.1. Selection

`AllocatorRegistry` maps a name to a factory, mirroring `BackendRegistry` including the `registerAllAllocators()` guard against dead-stripping in static builds. One pass serves every policy, and `stinkytofu-opt` exposes the options as a comma-separated list:

```text
--RegisterAllocationPass=allocator=greedy-compact,classes=v,regionEnd=C,apply,report
```

The list is the one TensileLite's `StinkyTofuRegisterAllocation` takes, read by the same parser. Section 12.2 lists every key with its default in the tool and in a kernel, which differ for six of them: the tool keeps `shadow`, `classes=v` and `allocator=greedy`, and colours only as it is told, while a kernel defaults to `off` and to every way of colouring a kernel that would otherwise be refused. Section 14 covers the rule table that `rules=` and `noRule=` name.

Conformance tests are parameterized over `registeredAllocatorNames()`, so registering a policy is what subscribes it to the suite.

## 3. Scope: what a run may relocate

Three answers, two of them on `AllocationScope` (this run's remit) and one on the
arena (what even exists as SSA). Remit is not folded into `isPinned()`: that
accessor is legality — a colourer that ignores it produces wrong code rather than
a slower kernel.

| | Lift | Allocation, class | Allocation, region | Allocation, held registers |
|---|---|---|---|---|
| Where | `SSAArena::liftedClasses()` | `AllocationScope::classes()` | `AllocationScope::regionCut()` | `AllocationScope::isPinnedRegister()` |
| Question | which classes became SSA values | which lifted classes may *move* | which of those values may *move* | which registers keep what they hold |
| Outside it | no values, never rewritten | original register | original register | original register |
| Set by | `LiftAsmRegistersToSSAOptions::classes` | `RegisterAllocationOptions::allocate` | `RegisterAllocationOptions::regionEnd` | `RegisterAllocationOptions::pinRegisters` |

Holding names registers rather than values, and has two halves: the value lifted
into a held register keeps it, and no other value may be placed there. Both are
needed — a held register is free wherever its occupant is dead, so freezing only
the occupant would still let scratch move in. It is deliberately not
`AsmTargetRegisters::reserve()`, which withholds a register from everyone and so
rejects the value already in it, a live-in most of all.

Bounds are inclusive, reading like the `s[6:26]` the IR prints:
`{{RegType::S, 24, 26}}` holds s24 through s26. `GreedyAllocator` asks from
`reachableAt`, so placement, eviction and hint-following all inherit it, and
`verifyAllocation` rechecks it independently.

```mermaid
flowchart LR
    lift["LiftAsmRegistersToSSAPass<br/>whole function"] --> driver["allocateRegisters"]
    driver --> scope["AllocationScope"]
    scope --> ctx["AllocationContext"]
    ctx --> greedy["GreedyAllocator pinReasonOf"]
    ctx --> ver["verifyAllocation"]
    pin["AllocationConstraints isPinned<br/>function live-ins"] --> ctx
```

Three reasons a value cannot move, in the order greedy reports them:

| Reason string | Source | Kind |
|---|---|---|
| `a function live-in` | `AllocationConstraints::isPinned()` | legality |
| `in a class this run is not colouring` | class axis of `AllocationScope` | remit |
| `outside the region this run is colouring` | region axis of `AllocationScope` | remit |

Pinned / immobile blocks are placed first and are never evictable. The verifier
checks both pin and scope, then still binds the occupant so a mobile value
overlapping that register is caught.

### 3.1. Class

Narrow the lift when a class should be invisible — cheaper, and nothing about it
is analysed. Narrow allocation when a class should be *measured but not moved*:
lift both classes and colour one, and the other's intervals and peak pressure
are still available.

The allocation set must be a subset of the lift, so a request for a class with
no values is reported rather than silently colouring nothing:

```text
@kernel: asked to allocate v but this function was lifted for s
```

`RegisterAllocationOptions` and `stinkytofu-opt` default to VGPRs alone. No ABI
range is reserved, and scalar allocation is still an explicit opt-in there even
when a placement rule forbids some bases (section 14.5). A kernel's configuration
is the exception: it defaults to `classes=vs`, both classes, and `classes=auto`
adds the SGPRs alone as a fallback (section 12.2).

```bash
--LiftAsmRegistersToSSAPass=classes=s \
--RegisterAllocationPass=allocator=greedy,classes=s,apply
```

### 3.2. Region

Lift the whole function, then relocate only values whose live range lies in a
slot prefix ending at a named block. The remainder keeps the producer's
registers. No copy insertion, no partial lift.

Because section 4 numbers the function in block-list order, a prefix of the
block list *is* a prefix of the slot space, and the region is one integer:

```text
entry → A → B → C → D → E
[--------- region R --------][-- remainder --]
                             cut = blockEnd(C)
```

`cut` is `intervals.slots().blockEnd(endBlock)`. The pass uses `ContainedIn`;
`DefinedIn` exists on `AllocationScope::upTo` for tests and custom drivers only.

| Containment | Test | Used by |
|---|---|---|
| `ContainedIn` (default) | `rangeOf(id).end() <= cut` | `RegisterAllocationPass` when `regionEnd` is set |
| `DefinedIn` | `rangeOf(id).start() < cut` | `AllocationScope::upTo(..., DefinedIn)` only |

| Value | Live range vs cut | Result |
|---|---|---|
| defined and used only in `R` | `end() <= cut` | may move |
| defined in `C`, used in `D` | range crosses the cut | immobile; `D` stays byte-identical |
| defined in `D` or `E` | range starts after the cut | immobile, but does not overlap `R`, so `R` may reuse those registers |
| live across a backedge `E → B` | range extends past the cut | immobile — no CFG-closure check needed |

No `s_mov` / `v_mov`. Every use is an SSA use, so `destroyAttachedSSA` rewrites
them consistently. A physical/SSA seam never exists inside the function.

`greedy` follows hints and reproduces the input, so a region is a no-op.
`legacy` assigns every hint. **`greedy-compact` is the policy that relocates.**

`regionPeak` is pressure over `[0, cut)`. `highest` still walks every assigned
value, including pinned tail values, so compacting `R` cannot lower the kernel's
declared count unless the function peak is inside `R`.

`PassContext` block filtering still refuses ("skip this block"): allocation
needs a total colouring. Region scope means *colour everything, relocate only
these*.

Not a partial lift, not copy insertion, not an occupancy tool unless
`regionPeak` shows the peak is inside `R`. `pinRegisters` perturbs the whole
colouring; `regionEnd` shrinks the movable set monotonically.

### 3.3. Use

```bash
# VGPRs whose live range ends at or before ^C; D and E stay as written.
stinkytofu-opt kernel.stir \
  --LiftAsmRegistersToSSAPass=classes=v \
  --RegisterAllocationPass=allocator=greedy-compact,classes=v,regionEnd=C,apply,report \
  --DumpStinkyModulePass=stdout \
  --remarks
```

```bash
# Same for SGPRs. Lift and allocate must name the same class.
stinkytofu-opt kernel.stir \
  --LiftAsmRegistersToSSAPass=classes=s \
  --RegisterAllocationPass=allocator=greedy-compact,classes=s,regionEnd=C,apply
```

`regionEnd=^C` and `regionEnd=C` are equivalent. Pick the label from a dump
(`^label:` lines). An unknown label refuses: `region end block 'X' was not found`.

```cpp
pm.addPass(createRegisterAllocationPass(RegisterAllocationOptions{
    .allocator = "greedy-compact",
    .allocate = RegClassSet::only(RegType::S),
    .regionEnd = "C",
    .applyToOperands = true,
    .report = true,
}));
```

A production pipeline that opts in via `ModuleOptions::RegisterAllocation`
(TensileLite's `StinkyTofuRegisterAllocation`) lifts and colours what that
kernel's configuration names, SGPRs unless it says otherwise: 0 off,
1 shadow, 2 apply, with the rest of the configuration in
`ModuleOptions::RegisterAllocationConfig` (section 12.2). TensileLite reads a
fourth mode, 3, as "apply, and let a kernel the pool estimate called
over-budget reach allocation so the emitted counts decide"; the pipeline builds
the same passes for it as for apply, since nothing here changes. That fourth
mode covers the VGPR budget as well as the SGPR one even when the backend
colours only SGPRs, because the count a deferred verdict is re-judged on comes
from `refreshVgprCount` — which runs as part of emitting, whatever was coloured
— and not from the colouring. The backend runs over the whole function after
schedule and waitcnt. With `ModuleOptions::RegisterAllocationDump` (TensileLite's
`StinkyTofuRegisterAllocationDump`) each kernel writes what allocation saw to
`<outputDir>/<kernel>/ra/`, or `./<kernel>/ra/` without an output directory:

| File | What to check |
|---|---|
| `before_lift.stir` | physical IR before colouring |
| `ssa.stir` | SSA form; pick `regionEnd` from `^label:` |
| `live_ranges.txt` | live ranges and function peak |
| `blocks.<allocator>.<allocate\|hold>.tsv` | one row per block and attempt: width, live span, weight, legal bases, placement rank, base, and which block the colouring was refused on. Attempts that differ in bank, placement, split round or classes get names of their own ([the greedy allocator](register-allocation-GreedyAllocator.md) section 10) |

The physical IR after `apply` is the kernel's own output.

Diff before vs after: blocks after the cut must be identical; blocks in the
region may change under `greedy-compact`. A miss names the reason (unknown
label, class mismatch, or `no s register is free for ...`).

```bash
./build/tests/unit_tests --gtest_filter="AllocationScopeTest.*:GreedyAllocatorTest.RegionScopeKeepsTailBlocksByteIdentical:RegisterAllocationPassTest.RefusesAnUnknownRegionEndBlock:RegisterAllocationPassTest.ShadowReportIncludesRegionPeak"
```

| Test | Asserts |
|---|---|
| `AllocationScopeTest.*` | class vs region, `ContainedIn` vs `DefinedIn`, backedge extends past the cut |
| `AllocationVerifierTest.CatchesARelocatedValueOutsideRegion` | region remit is machine-checked |
| `GreedyAllocatorTest.RegionScopeKeepsTailBlocksByteIdentical` | `entry→A→B→C→D→E`, `D`/`E` byte-identical, a region-only value compacted |
| `RegisterAllocationPassTest.RefusesAnUnknownRegionEndBlock` | missing label is an error |
| `RegisterAllocationPassTest.ShadowReportIncludesRegionPeak` | report contains `regionPeak=` |

## 4. Coordinates: slot indexes

`computeSSASlotIndexes()` numbers the function in block-list order, which is emission order. Each instruction gets **two** consecutive indexes; each block a leading pair.

| Index | Meaning |
|---|---|
| `blockStart(B)` | a value live into `B` starts here |
| `blockStart(B) + 1` | `B`'s arguments are defined here (`blockArgDef`) |
| `useSlot(I)` | `I` reads its operands |
| `useSlot(I) + 1` | `I` writes its results (`defSlot`) |
| `blockEnd(B)` | one past `B`'s last index |

Blocks tile the space with no gaps, so layout-adjacent blocks are numerically adjacent. Block `B` with two instructions, then `C` with one:

```text
        block B                     block C
slot    0u  1d │ 2u  3d │ 4u  5d ││ 6u  7d │ 8u  9d
        args   │   I0   │   I1   ││ args   │   I2
```

A dump tags each index with the half it names: `u` for the read point, `d` for the write point. The letter is a *position*, not a claim about a value — `d` does not mean "defined here". LLVM does the same with four sub-slots per instruction (`B`, `e`, `r`, `d`) where this has two.

Ranges are half-open, which gives two rules:

- a value defined by `I` starts at `I`'s `d` point;
- a value last read by `I` ends at `I`'s `d` point, so it is still live at `I`'s `u` point where the read happens.

**Why two slots per instruction matter.** At `v40 = wmma(..., v40)` the old value ends at the `d` point and the new one starts there: they touch without overlapping, so both can live in `v40`. Collapse the pair into one index and they would overlap, no policy could share the register, and even the identity colouring would fail verification.

No policy queries slot indexes directly; they are the coordinate system intervals are expressed in.

An early-clobber destination starts at the `u` point instead of the `d` point, so it overlaps sources dying at that instruction. That widening is not this numbering: `applyRuleWidening` derives a second interval set for the allocator and the verifier (section 14.4). The dump and the shadow report still read the unwidened ranges.

## 5. Live intervals

`computeSSALiveIntervals()` produces ranges over `StinkySSAValue`, which is what decides whether two values may share a register. A `LiveRange` is a sorted list of half-open segments.

| Query | Use |
|---|---|
| `rangeOf(id)` | the value's live range |
| `overlap(a, b)` | may `a` and `b` share a register |
| `LiveRange::length()` | denominator of a spill weight |
| `peakPressure(class)` | pressure floor per class |

Where a value's range starts:

- `Kind::Register`: at `defSlot(defOp())`; each entry in `uses()` is a read at `useSlot(owner())`.
- `Kind::BlockArgument`: at `blockArgDef()` of its block. Incoming values are consumed on the predecessor **edge** — live to the end of that predecessor, not inside the join — which is why a merge and its inputs can share one register.

```text
liveOut[B] = union of liveIn[successors] + values used on B's outgoing edges
liveIn[B]  = uses in B whose def is elsewhere + (liveOut[B] - defs in B)
```

A range is a *set* of segments rather than one span, because a value can be dead across a region and live again after it.

### 5.1. Worked example

`tests/filecheck/lift_asm_registers_to_ssa_diamond.stir`, dumped by `DumpStinkyModulePass` with `ssaLiveOut` set:

```text
^entry:  v9 = v_add_f32(v20, v21)      Successors: ^left, ^right
^left:   v5 = v_add_f32(v22, v23)      Successors: ^join
^right:  v5 = v_add_f32(v24, v25)      Successors: ^join
^join:   v6 = v_add_f32(v5, v9)
```

```text
slots=22 values=13
%1:v [1d,5d)     %2:v [1d,5d)     %3:v [1d,3d)     %4:v [1d,3d)
%5:v [1d,11d)    %6:v [1d,11d)    %7:v [1d,8u) [14u,17d)
%8:v [1d,8u) [14u,17d)            %9:v [19d,21d)   %10:v [3d,21d)
%11:v [17d,18u)  %12:v [11d,14u)  %13:v [21d,22u)
peak v=8
```

Four things to read off it:

| Observation | Why |
|---|---|
| `%3 [1d,3d)` is `v20` | born as an entry argument at 1, killed by the add that reads it at 2 |
| `%10 [3d,21d)` is `v9` | defined at 3, not read until the join at 20, so live across the diamond |
| `%7`, `%8` have a **hole** | `v24`/`v25` are read only by `^right`, but `^left` sits between in layout order; one span would hold two registers across a block that needs neither |
| `%9`, `%11`, `%12` never overlap | the merge starts at `19d`, each incoming ends at its own arm's end, so one register holds all three and no copy is needed |

`peak v=8` is measured at slot 1, where all eight live-ins are live at once.

Peak pressure comes off the same segments, so there is no separate pressure analysis. It is a *lower bound*: it ignores tuple fragmentation, so a peak of 40 DWORDs can still fail if 4-DWORD operands do not fit the free runs. It is also not occupancy — `getWavesPerSimd()` takes the final allocated count.

`SSALiveIntervalsAnalysis` caches the result and is deliberately absent from `preserveCFGAnalyses()`: reordering instructions or rewriting operands invalidates intervals even when the CFG is untouched.

## 6. Interference: the physreg matrix

`PhysRegMatrix` records which live ranges occupy each allocatable unit `(RegType, idx)`. Interference is asked of a *register*, not of a pair of values, so no interference graph exists.

Each unit holds a **list** of bindings, which is what lets several values share one register:

```text
class          index      bindings: value + range (borrowed from SSALiveIntervals)
V ──────────▶  v0    ──▶  (empty)
               v1    ──▶  %12 [11d,14u)   %31 [17d,21d)   ← disjoint, both legal here
               v2    ──▶  %7  [1d,8u) [14u,17d)
S ──────────▶  s0    ──▶  %40 [3d,9d)
```

Construction takes the class set from `target.allocatableClasses()` and sizes each class to `indexCount(class)`, so a class the target allows can never be silently skipped.

| Query | Purpose |
|---|---|
| `available(class, idx, range)` | allocatable, and nothing bound there is live where `range` is |
| `collectConflicts(class, idx, range, out)` | *who* the conflict is with — what an evicting policy needs |
| `runAvailable(class, base, width, range)` | every unit of `[base, base+width)` is free, and the run stays inside the class |
| `findFreeRun(class, width, range)` | lowest such base, scanning up from 0. First-fit, no alignment applied |
| `bind` / `unbind` | `unbind` is silent when the value does not hold the unit, so undoing a partial tuple needs no bookkeeping |
| `highestBound(class)` | the width a resource descriptor cares about, which is not the peak pressure |

`available()` is the whole legality test, and it is three checks:

1. the target calls `(class, idx)` allocatable — this is also what excludes reserved ranges;
2. the class has storage and `idx` is inside it;
3. no binding already on that unit has a range overlapping the candidate's.

Two consequences of the borrowed ranges. `SSALiveIntervals` must outlive the matrix, and `bind` deletes its rvalue overload, so passing a temporary range is a compile error rather than a dangling pointer — the query methods take temporaries safely, since they only read during the call.

Only allocatable classes have storage. EXEC, VCC, SCC, M0, literals, and memtokens are not values and never occupy a unit; VCC and EXEC are their own `RegType`, so colouring SGPRs cannot alias them by index.

The matrix is a utility rather than part of the interface: a linear-scan or graph-colouring policy may want a different structure and should not pay for this one.

When a `clobbersEarly` or `limitsOverlap` rule is Active, the allocator and the verifier see the widened ranges from `applyRuleWidening`, so `available()` refuses the reuse the rule forbids without the matrix knowing what a rule is.

## 7. Target registers

`AsmTargetRegisters` answers which registers may be handed out. It sits beside `ArchHelper` rather than under `analysis/`, because it derives nothing from the IR — it is architecture description. Every limit comes from the architecture's own `DEF_ARCH` block in `hardware/src/gfx/<Arch>/<Arch>Formats.def`:

| Field | Meaning |
|---|---|
| `.maxVGPR`, `.maxSGPR`, `.maxAGPR` | indexes an operand can encode → `indexCount(class)` |
| `.totalVgprPerSimd` | physical register file → `totalPerSimd(class)` |
| `.vgprAllocGranule` | step occupancy is measured in → `allocationGranule(class)` |
| `.maxWavesPerSimd` | wave slots per SIMD, the cap `getWavesPerSimd` applies once registers stop binding |
| `.packedWorkitemId` | whether the dispatch packs the work-item ID dimensions into `v0` → `hasPackedWorkitemId`, which fixes how many VGPRs arrive filled and so which vector live-ins may be pinned |

Nothing is keyed on an architecture, so supporting a target means editing that target's `.def`.

**`indexCount()` and `totalPerSimd()` are different numbers.** The first is what an operand can encode; the second is the physical file, which can be several times larger. Reaching the rest of that file needs high-register encoding, which is not modelled, so a kernel whose pressure exceeds the addressable range has no colouring here.

`forFunction()` reads `SSAArena::liftedClasses()`, so allocatable classes are exactly the lifted ones — a class the lifter cannot model and a class this lift left physical are both excluded. `allocatableClasses()` enumerates the set once, so a consumer cannot restate a shorter list and silently skip a class.

`reservedRanges()` starts empty. Which registers late passes and each ABI mode hold back is not encoded, so a caller that knows calls `reserve(class, first, count)` rather than reading a guess.

## 8. Constraints the colourer reads

`AllocationConstraints::build()` walks the function once. A policy reads the result; it never repeats the walk, so tuple and merge rules cannot drift between policies.

> `AllocationConstraints` is a function of the *program*.
> `AllocationRules` is a function of the *chip*.

Falsifiable: run one `.stir` through two architectures and the constraints are identical while the table differs; run two functions through one architecture and the constraints differ while the table is the same and could be built once per module. Not merged because the storage disagrees — constraints are dense per-value vectors rebuilt per function, a table is a handful of rows valid for a whole module.

They touch at one point, one-way: `addRelations` appends to the constraints during `build()`. Otherwise they compose without referencing each other. An alignment rule meets the program only in the candidate loop — constraints contributing that two values form a width-2 block, the table contributing that such a block may not start odd.

Four sources, five products from the program, plus whatever Active offset rules append:

```mermaid
flowchart LR
    Arena["SSAArena::values()"] --> ClassOf["classOf()"]
    Arena --> Hint["hintFor()<br/>from PhysicalBinding"]
    Ops["srcRegs / destRegs<br/>via liftedSSAUnits()"] --> Tuple["tupleRuns()"]
    Args["block ssaArguments()"] -->|"has incoming, less the undefined ones"| Aff["affinitySets()"]
    Args -->|"no incoming, dispatch-filled"| Pin["isPinned()"]
    Args -->|"no incoming, above its class's line"| Undef["undefinedLiveIns()"]
    RMW["read-write dest/src pair"] --> Aff
    Rules["AllocationRules::addRelations"] --> Tuple
    Rules --> Aff
```

Everything is stored per value ID, so every query is an array lookup. Only `isAllocatable()` defers to the target at query time, which is what makes a later `reserve()` visible.

| Constraint | Source | Rule |
|---|---|---|
| Consecutive range | operand + `liftedSSAUnits()` | `tupleRuns()`: one operand's slots occupy consecutive units, in operand order |
| Merge | `SSABlockArgument.incoming` | `affinitySets()`: the argument and every incoming value the program defines get one colour |
| Pinned | block argument with no incoming, in a register the dispatch fills | `isPinned()`: must keep its original register |
| Hint | `PhysicalBinding` | `hintFor()`: first candidate, not an obligation |
| Class | `StinkySSAValue::type()` | `classOf()` / `isAllocatable()` |
| Tied / RMW | overlapping bindings on a src and a dest, or `isReadWrite` | may share a unit; `collectReadWriteTies` adds an `AffinitySet` so they must |
| Index ceiling | an operand field with no VGPR-bank selector | `maxIndexFor()`: the value cannot sit past the bank that field reaches |
| Preference | chip, via `addPreferences` | `preferences()`: two values that would rather share a register. A wish, not a requirement |
| Ignored specials | not lifted | never in the matrix |
| Alignment | chip, via `forbidsBase` | not a constraint; see section 14.5 |

**An index ceiling is legality, like pinning.** Some operand fields carry eight bits of index and no bank selector, so they can only name a register inside one 256-register window. A value used through such a field has to live there. Ignoring it emits an operand naming a register the instruction cannot reach, which is wrong arithmetic rather than a slower kernel — so `maxIndexFor()` is a hard limit the allocator places under, not a cost. Note that "bank" here means that addressing window, not the `index % 4` read port of the register file; the two are unrelated and this framework models only the first.

Four things deliberately yield no constraint, which is as useful to know:

- a one-unit operand — a run needs two or more units, so single-DWORD operands are free;
- an affinity set that collapses to one member after sort and dedup, so a merge already agreeing with its incoming value adds nothing;
- a merge edge whose incoming value is undefined, which is the paragraph on `StinkySSAValue::isUndefined()` below;
- a reserved hint — `isAllocatable()` is class-level and never consults `hintFor()`, so a value whose original register is reserved stays a candidate that simply cannot keep its hint.

**Read-write operands must share a colour.** `s_cmov_b32 d, s` is `if (SCC) d = s`: on the untaken path `d` keeps what it already held. `HwInstDesc` marks that field `isReadWrite` and `AsmVerifierPass` already requires the register in both `destRegs` and `srcRegs`. The IR models the old value as an extra implicit source that the assembler does not print. Both lowerings add it (`legalizeReadWriteSources`), and the lift adds it to input that does not list it, such as raw asm and `.stir`: without it the old value has no reader, and the colourer could give its register away. The lift adds it once the CFG checks have passed, so a function with an unreachable block comes back as it was handed; one refused later, for an operand the lift cannot model, keeps the sources added, which is harmless since they are what the lowerings write and the emitter does not print them. Overlapping bindings *permit* sharing; `collectReadWriteTies` adds an `AffinitySet` per pair so the colourer *must* keep them together — the same mechanism as a merge. `tests/filecheck/allocation_read_write_tie_test.stir` writes the cmov as raw asm reads, and orders its inputs so that compaction alone would part the two; `allocation_read_write_source_added_test.stir` does the same for a pack's half writes.

**Pinning is legality, not policy.** A block argument with no incoming edges is a function live-in: its value arrives in a specific register that the dispatch filled before any instruction ran, so nothing in the function defines it and relocating it changes what the kernel reads. A policy that ignores `isPinned()` emits wrong code, not a slower kernel. A placement rule that forbids that register has no repair: the kernel comes out uncoloured.

**But only up to where the dispatch stops writing.** "No incoming edge" says nothing defines the value; the pin claims something *else* does, and that holds only inside the ABI prefix — `settledDispatchFilledSgprCount()`: preloaded kernargs plus two for the kernarg segment pointer, then one per enabled workgroup id, so 32 for a kernel with `.amdhsa_user_sgpr_count 29`. A scalar live-in above that line was written by nobody, so any register serves it equally and a pin there preserves contents that do not exist — at `s[100:107]` on a 106-register chip it cannot be honoured at all, which is why an SGPR-heavy kernel came back uncoloured. Those values stay movable and are listed in `undefinedLiveIns()`, which the shadow report names: "nothing defines it" and "it is undefined" differ by whether lifting saw every definition, so a run that moves one should be able to say which.

Every unknown pins. The line arrives as `kSigDispatchFilledSgprsMetaKey` on the Function, the descriptor not being reachable from a pass, and absent or zero reads as the whole file — so a `.stir` file or a test keeps the old behaviour. A kernel with no preloaded kernargs never publishes it at all, the descriptor leaving it unsettled whether the kernarg segment pointer sits in `s[0:1]` ahead of the workgroup ids; understating the line is the one direction that produces wrong code.

**Vectors have a line of their own, and it is `v0`.** The only VGPRs a dispatch fills hold the workitem id, and `.amdhsa_system_vgpr_workitem_id` counts enabled *dimensions*, not registers. Which of the two conventions a target uses is `.packedWorkitemId` in its `DEF_ARCH`, read through `hasPackedWorkitemId()` — packed means x, y and z share `v0`'s bits 0:9, 10:19 and 20:29, so one register arrives filled whatever the field says, and `settledDispatchFilledVgprCount()` answers 1 without consulting the descriptor at all. An unpacked target needs the field, which the allocator cannot reach, so the answer is nothing and every vector live-in stays pinned as before. No metadata key either way: `markUndefinedLiveIns()` has `target.arch()`, which is the whole question.

**Undefined is a property of the value, decided once.** `markUndefinedLiveIns()` runs before `build()` and stamps `StinkySSAValue::setUndefined()` on every entry live-in above its class's line. Three readers need that answer and none can hand it to the others: `build()` uses it for the pin split and for the merge exclusion below, and `SSADestruction::checkPhis` uses it having been given a function and a colouring and nothing else. False is the safe default — a value nobody stamps stays defined and therefore pinned, so a forgotten marker loses an optimisation where the reverse would lose what the dispatch wrote.

**An undefined merge edge asks for nothing.** Unpinning the live-ins is not enough on its own: a live-in that feeds a merge is also an incoming value, and welding it to the merge puts it back under a hard constraint by another route. The merge reads garbage along that edge whichever register it takes, so `build()` leaves the member out; the result stays welded to the edges that genuinely define it, and to any pinned live-in among them, so a filled register still forces agreement. `checkPhis` grants the matching exception, a copy having no contents to move. The two sides have to move together — either alone is a contradiction between the colouring and the check — and the effect is `f8_tn_maf`-scale, 505 merges in one kernel.

This matters more than the scalar line does. A kernel lifted mid-stream can name hundreds of VGPRs nothing in the function defines — an F8 GEMM came back with 506, of which only `v0` had arrived holding anything. Pinning the other 505 left no aligned 16-wide window free anywhere in the file and the kernel would not colour, which is why the shadow report prints a count and a sample rather than the list.

**Alignment is a placement rule, not a constraint.** Neither `AllocationConstraints` nor `destroyAttachedSSA` checks it — both check consecutiveness alone. A row such as `ScalarTupleAlignment` forbids a bad base through `forbidsBase`, and the verifier rechecks it, so a policy that ignores the table is refused rather than assembled. A chip with an empty table still does not enforce alignment. Do not route an arch preference through `hintFor()`: that is the register the producer used, so it would vanish for any value with no hint.

Partial redefinition is already separate values, so no extra constraint is needed:

```text
v[20:27] = old
v[20:21] = ds_load_b64(...)     %new20, %new21 are new values
consume(v[20:27])               %old22..%old27 keep their reaching values
```

They constrain each other only when they appear together in one operand.

## 9. The shipped policies

| Name | Class | Summary |
|---|---|---|
| `greedy` | `GreedyAllocator` | weighted first-fit with eviction, preferring each value's original register. The default of `RegisterAllocationOptions` and `stinkytofu-opt`. A kernel's configuration defaults to the chain `greedy-compact+greedy-compact-largest+greedy-compact-program` |
| `greedy-compact` | `CompactingGreedyAllocator` | the same, with hints off, so placement packs from the bottom |
| `greedy-compact-freedom` | `FreedomOrderedGreedyAllocator` | the same again, but ordering blocks by how few legal bases they have rather than by how hot they are |
| `greedy-compact-program` | `ProgramOrderedGreedyAllocator` | packing from the bottom in program order: the block that becomes live first goes first |
| `greedy-compact-largest` | `LargestFirstGreedyAllocator` | packing from the bottom, the block needing the most register-time (width × live span) first |
| `legacy` | `LegacyIdentityAllocator` | hands every value straight back the producer's register, via `createLegacyColoring()` |

All six report empty `AllocatorCapabilities`, so none is refused by the gate in section 2.

[The greedy allocator](register-allocation-GreedyAllocator.md) covers the five greedy policies in full: how tuple runs and affinity sets fold into placeable blocks, how a pairing rule can fold two blocks into one, how each order places, the eviction rule and why it terminates, why hint-following reproduces the input, and how `reachableAt` / `pickBase` honour the rules table.

## 10. Verifier

`verifyAllocation(function, result, context)` is independent of the colourer and runs on every result, including the identity colouring:

- `result.shape()` matches the arena, and the function has not changed since it was lifted
- every value is assigned a full-DWORD register of its own class
- that register is allocatable and not reserved
- a pinned value, and a value with a non-null `immobileReason`, keep their lifted register
- no two overlapping intervals share a unit
- every `tupleRuns()` entry is consecutive in operand order
- every `affinitySets()` entry shares one colour
- a value that leads a tuple run (or a singleton) sits at a base no Active `forbidsBase` rule rejects; interior members of a run are skipped, because the rule constrains the run's start, not each lane

Failure names the `valueId`, class, interval, and conflicting occupant, and a placement miss names the rule: `rule <Name>: <description>`. Because it runs on the identity colouring too, live intervals are computed even for a policy that only copies `PhysicalBinding`. The verifier reconstructs run width from `tupleRuns()` rather than from greedy's `OffsetUnion`, so a block formed only by an affinity set spanning different widths is checked per member — conservative, not exact (section 14.7).

**The verifier is deliberately stricter than destruction, never looser.** Whatever it accepts, `destroyAttachedSSA` can lower — that one-directional guarantee is what makes `apply` safe, since a colouring cannot get past review and then fail at the last step. It requires the two check sets to stay aligned, so both reject a stale program shape *and* a colouring built under a different lift scope: two lifts of one program share a shape, because the shape hashes physical operands, but they number their values differently.

The identity colouring is not automatically legal. A producer that used a register outside the encodable range fails the allocatable check, since high-register encoding is not modelled:

```text
@kernel: %1 is assigned v300, which is not allocatable
```

That is the verifier being stricter than the raw lowering path underneath it. `destroyAttachedSSA` will happily write `v300` back, because it is putting back exactly what was there, so a kernel the producer wrote that way is still lowerable — reachable as `noVerify`, which is the only way past this check.

Overlap is checked against the same `SSALiveIntervals` the allocator used, so an error in that analysis makes policy and verifier wrong together and silent. Reaching definitions over STIR dumps keep a stable SSA identity across a rewrite; comparing them per *register* between two assemblies does not, because a register hosts a different set of values afterwards.

## 11. Applying a colouring

`applyToOperands` calls `destroyAttachedSSA` once the verifier passes. Only then does anything reach the operands, and only the register class and base index of each operand change: widths, modifiers, symbolic names, and the instruction stream are all preserved. Destruction plans every rewrite before performing any, so a rejection leaves the function exactly as the lifter produced it, attached SSA included.

Preserving the symbolic name is deliberate — some operands carry nothing else — but it is also why applying a colouring takes a second step. A preserved name and a rewritten index can now disagree, and the emitter believes the name. Section 11.1 is that step.

That contract is checked one kernel at a time: `register_allocation_legacy_identity.stir` and `register_allocation_sgpr_only.stir` re-print a coloured kernel through FileCheck, and the unit tests in `tests/unit/ra` drive each refusal path directly. There is no corpus-wide sweep.

When a kernel comes out uncoloured, the reason is one of these, which is more useful to know than a pass rate:

| Reason | Meaning |
|---|---|
| `no attached SSA` | the lift refused the function, so allocation never ran |
| `pinned live-in unplaceable` | a live-in's register is reserved or not encodable |
| `register not encodable` | the producer used a register past `indexCount` |
| `no free register` | pressure exceeds the class, and there is no splitting or spilling |
| `tuple not consecutive` / `affinity split` | a policy broke a constraint the verifier enforces |
| `rule <Name>: <description>` | an Active placement or interference rule rejected the colouring |
| `capability refused` | the policy needs copy insertion or spilling |
| `scope mismatch` | the allocation class set is not a subset of the lift, or `regionEnd` names no block |
| `outside the region` | greedy-compact could not place a region value around the pinned remainder |

Comparing two policies on the same input is what the report in section 12.1 is for: it prints the pressure and high-water mark a colouring implies without applying it.

### 11.1. Symbolic names and the `.set` block

`StinkyRegister` carries two independent identities: a numeric one (`reg.idx`) and an optional name (`literalValue`). Nothing links the name to the `.set` directive that gives it a value — the producer simply writes the two consistently. Production emits with `useSymbolicNames = true`, and that path prints the name and **never prints `idx`**.

Rewriting `idx` alone is therefore not enough. A reallocated operand still prints the producer's name, the assembler resolves the producer's `.set`, and the colouring is silently discarded for that operand. It is not a mislabelled register; it is the wrong register.

Take this input, with the live-ins pinned and the temp moved to `s18` by `greedy-compact`:

```text
.set sgprWorkGroup0, 0
.set sgprTmp, 7
s_mul_i32  s[sgprTmp],        s[sgprWorkGroup1], s[sgprNumWorkGroups0]
s_sub_u32  s[sgprWorkGroup0], s[sgprWorkGroup0], s[sgprTmp]
```

| Operand | `idx` after apply | Printed | Assembler binds |
|---|---|---|---|
| `s[sgprTmp]`, dest of the mul | 18 | `s[sgprTmp]` | **s7** — wrong |
| `s[sgprWorkGroup0]`, src of the sub | 0 | `s[sgprWorkGroup0]` | s0 — correct, pinned |
| `s[sgprWorkGroup0]`, dest of the sub | 18 | `s[sgprWorkGroup0]` | **s0** — wrong |

Two different failures. `sgprTmp` moved wholesale, so its `.set` is merely out of date. `sgprWorkGroup0` **split**: one name would have to mean both `s0` and `s18`, which no single `.set` can express.

**Turning names off is not the fix.** Four combinations of (name valid) × (`idx` valid) all occur in real input:

| | `idx` | name | Where from | Correct emit |
|---|---|---|---|---|
| Q1 | valid | agrees | untouched operands, `greedy` | either |
| Q2 | valid | **stale** | operands this run moved | **numeric** |
| Q3 | **placeholder `0`** | valid | `makeSymbolicSgpr("sgprGSU")` | **symbolic** |
| Q4 | valid | malformed | legalization regex on a shape it does not handle | numeric |

Q2 and Q3 want opposite global settings: `makeSymbolicSgpr` builds `RegType::S, idx = 0` and puts the truth in the name, so `useSymbolicNames = false` would print those operands as `s0`. The repair has to be per operand, in the IR.

> **The invariant.** A register operand may keep its symbolic name only if the name's base symbol resolves to some `v` with `operand.idx == v + sum(offset terms)`. Otherwise the name is cleared and the operand prints numerically.
>
> **Exemption.** An operand this run did not rewrite is left exactly as the producer wrote it. That is what keeps Q3 printable.

`syncRegisterSymbols` restores the invariant, and runs only after a successful apply — no `apply`, no rewrite list, no sync:

```cpp
if (options.applyToOperands) {
    const SSADestructionResult destroyed = destroyAttachedSSA(function, *allocated);
    if (!destroyed.ok()) return Expected<AllocationResult>::Error(destroyed.toString());

    SymbolSyncOptions syncOptions;
    syncOptions.emitRegisterMap = options.emitRegisterMap;
    syncOptions.emitBreadcrumbs = options.emitSymbolBreadcrumbs;
    syncRegisterSymbols(function, destroyed.rewritten, syncOptions);
}
```

There is no window between `destroyAttachedSSA` and `clearAttachedSSA` — the clear is internal — so sync cannot read SSA. It reads `SSADestructionResult::rewritten`, the list destruction already built privately and now publishes:

```cpp
struct RewrittenOperand {
    StinkyInstruction* instruction = nullptr;
    bool isDestination = false;
    size_t operand = 0;
    RegType beforeType = RegType::UNKNOWN;
    uint32_t beforeIdx = 0;
    RegType afterType = RegType::UNKNOWN;
    uint32_t afterIdx = 0;
};
```

Both identities are load-bearing: `beforeIdx` says where the name used to be right, `afterIdx` says where the operand is now. A rejected destruction returns the list empty, so a refusal cannot half-strip a function.

`legacy` and `greedy` with `apply` still run sync. Every named use is still at its `.set` value, so every symbol classifies as stable and the assembly is byte-identical. `greedy-compact` is the policy that actually moves names.

### 11.2. How a symbol is classified

A name is only as good as the `.set` it resolves against, so sync reads both first. `collectAsmSetSymbolInfo` walks every block — Tensile does not keep its `.set` directives in the entry block — and records how many times each symbol is defined. A symbol defined twice is unresolvable, even though the flat map still holds the last value. `parseSymbolicRegName` handles the five shapes that appear in `literalValue`:

| Shape | Example | Resolves to |
|---|---|---|
| bare | `sgprGSU` | `v` |
| single offset | `vgprValuA_X0_I0+4` | `v + 4` |
| multi offset | `vgprFoo+1+2` | `v + 1 + 2` |
| negative / MSB | `vgprSerial-512` | `v - 512` |
| explicit range | `vgprFoo+0:vgprFoo+3` | start; `regNum` must match the operand width |

Anything that does not parse, or whose base is missing from the map, is unresolvable and loses its name.

**Per operand.** For each rewritten operand that still carries a name, resolve the name and compare against **`beforeIdx`** — where the operand was, not where it now is:

| Resolution vs `beforeIdx` | Meaning | Action |
|---|---|---|
| resolves, equal | an ordinary named operand | **eligible** to vote on its symbol |
| resolves, differs | name and index never agreed: a Q3 placeholder, or corruption | **keep the name**, record in `suspectOperands` |
| does not resolve | no usable `.set` | **strip** |

The middle row is what keeps `s[sgprGSU]` with `idx = 0` intact even if a scalar run does rewrite it.

**Per symbol.** One `.set` legitimately names several registers: `.set sgprSrdD, 20` covers `s[sgprSrdD+0]` at `s20` and `s[sgprSrdD+1]` at `s21`. Classifying on the raw index set would call that a split and strip `+1`, because `21 != 20`. So the decision is made on the **delta** between where an operand sits and where its own name claims it sits:

```text
delta = idx - resolveNamedIndex(fullName, setMap, regNum)
```

Offsets are part of the claim, so every member of an untouched tuple has delta `0`, and moving a tuple shifts every member by the *same* delta. That is exactly what makes one `.set` rewrite sufficient for a whole group.

| Case | Eligible deltas | `.set` | Eligible names |
|---|---|---|---|
| **stable** | all `0` | keep | keep |
| **moved uniquely** | all equal to one `d != 0` | rewrite to `old + d` | keep |
| **split** | two or more distinct | keep `old` | **strip** where `delta != 0` |
| **unresolvable** | base missing from the map, or defined more than once | keep | **strip** eligible uses |
| **out of scope** | no register operand names it (immediates, macros) | keep | n/a |

```mermaid
flowchart TD
    start["rewritten operand with a name"] --> res{"resolve against<br/>the .set map"}
    res -- fail --> clear["strip the name"]
    res -- "!= beforeIdx" --> suspect["keep the name<br/>suspectOperands"]
    res -- "== beforeIdx" --> elig["eligible"]
    elig --> perSym{"delta set for the symbol<br/>idx - claimed"}
    perSym -- "all zero" --> stable["stable: keep .set, keep names"]
    perSym -- "one shared d" --> moved["moved uniquely:<br/>.set += d, keep names"]
    perSym -- "deltas differ" --> split["split: keep .set<br/>strip where delta != 0"]
```

Only rewritten operands are ever stripped, and only rewritten operands vote. In practice every named operand in a lifted class is rewritten, identity or not, so a live-in that stayed put votes with delta `0`; the genuinely non-voting operands are those outside the lifted classes, and a symbol whose uses are all outside the lift is left completely alone. A region run (section 3.2) is the same story one level down: the immobile remainder is never rewritten, so nothing there is stripped and nothing there votes.

Two properties make this safe. Stripping is never wrong for a rewritten operand, because `idx` is the allocator's own output and the numeric form says exactly that. And rewriting a `.set` is only an optimisation so that ABI names survive compaction — every moved-uniquely case could legally have been handled as a split.

Applied to the example from section 11.1, with an `sgprSrdD` pair added to show the offset case:

| Symbol | Eligible uses | Deltas | Case | Result |
|---|---|---|---|---|
| `sgprWorkGroup1` | none, outside the lift | n/a | exempt | `.set` and name unchanged |
| `sgprTmp` | dest and src, both at 18, claiming 7 | `{+11}` | moved uniquely | `.set sgprTmp, 18`, names kept |
| `sgprWorkGroup0` | src at 0, dest at 18, both claiming 0 | `{0, +18}` | split | `.set` stays 0, the dest loses its name |
| `sgprSrdD` | `+0` at 20, `+1` at 21, claiming 20 and 21 | `{0}` | stable | `.set` stays 20, both names kept |

```text
.set sgprWorkGroup0, 0
.set sgprTmp, 18
.set sgprSrdD, 20
s_mul_i32  s[sgprTmp],        s[sgprWorkGroup1], s[sgprNumWorkGroups0]
s_sub_u32  s18,               s[sgprWorkGroup0], s[sgprTmp]
s_add_u32  s[sgprSrdD+0],     s[sgprSrdD+0],     s[sgprTmp]
s_addc_u32 s[sgprSrdD+1],     s[sgprSrdD+1],     0
```

Mutating an already-linked `.set` in place is new — no earlier transform did it — and the write walks every block for the same reason the collection does.

### 11.3. Debug output

Two mechanisms, both off by default, both gated at construction through `RegisterAllocationOptions`:

| Option | Effect |
|---|---|
| `emitRegisterMap` | one TEXTBLOCK at the front of the entry block |
| `emitSymbolBreadcrumbs` | a trailing `//` note on each instruction that lost a name |

The register map is attached to no instruction. The emitter writes TEXTBLOCK payloads verbatim and does not consult `emitComments`, so it exists only when asked for:

```text
// register-map: producer -> allocated
// sgprTmp  7 -> 18  moved, .set rewritten
// sgprWorkGroup0  0 -> 0, 18  SPLIT, name kept where it still resolves
```

This is the only artifact that can express a split, one name against several numbers. `ScopeAdaptor` erases TEXTBLOCK on its preserve path, so it is not a data channel between passes.

Breadcrumbs answer the opposite question — what *was* this operand:

```text
v_add_f32    v0, v[vgprSrd+0], v2   // v0 was vgprSrd+0 (split)
s_mul_i32    s1, s0, s4             // s1 was sgprTmp (unresolved .set), s0 was sgprWorkGroup0 (unresolved .set)
ds_load_b128 v[20:23], v1           // v[20:23] was vgprValuA+0:vgprValuA+3 (unresolved .set)
```

Every other outcome is legible in the assembly on its own: a kept name is visible, a rewritten `.set` is visible. A stripped operand is the one case that prints as a bare number with nothing recording that it was ever named, which is what makes the note worth turning on when reading a before/after diff, and why it stays off otherwise.

| Detail | Why |
|---|---|
| the reason in parentheses | `split` means the allocator moved one use of a shared name and the numeric operand is correct; `unresolved .set` means sync never saw the binding, so the directive is outside the processed region or defined more than once. Opposite remedies, so the note has to distinguish them |
| the whole register range | a 4-DWORD operand reads `v[20:23] was ...`, matching what the emitter prints beside it rather than naming only the first register |
| operand order, each fact once | notes are attached by walking the function, not the hash set of stripped operands, so two names lost on one instruction list in dest-then-src order on every run, and a dest and a src that shared both a register and a name state it once |

`CommentData` is effectively single-valued — `getModifier` returns the first match, so a second `addModifier<CommentData>` is silently dropped — so sync appends to any existing comment, which is how a producer comment and a note coexist. Reaching printed assembly then needs `emitComments`, which defaults to true, plus `--preserve-comments` under `stinkytofu-opt`.

Seeing any of this under `stinkytofu-opt` takes two **tool** flags that are not pass arguments: `--preserve-symbolic-regs` to print names at all, and `--preserve-comments` to keep the notes.

```bash
stinkytofu-opt --arch <arch> kernel.s \
  --from-label label_ASM_Start --to-label label_ASM_End \
  --LiftAsmRegistersToSSAPass=classes=s \
  --RegisterAllocationPass=allocator=greedy-compact,classes=s,apply,emitRegisterMap,emitSymbolBreadcrumbs \
  --preserve-symbolic-regs --preserve-comments
```

Without `--preserve-symbolic-regs` every operand prints numerically and there is nothing to compare; the `.set` block is rewritten either way, so the file still assembles correctly. `--emit-asm` is implied for a `.s` input and needed explicitly otherwise, because a `.stir` dump goes through `AsmPrinter`, which never prints names.

That last point is also why `physicalIR()` is useless for testing this. Every name assertion goes through `StinkyAsmEmitter` with `useSymbolicNames = true`, or through FileCheck with `--emit-asm --preserve-symbolic-regs`:

| Test | Pins |
|---|---|
| `tests/filecheck/register_symbol_sync_compact.s` | a moved temp keeps its name against a rewritten `.set` |
| `tests/filecheck/register_symbol_sync_offsets.s` | `v[vgprSrd+1]` never degrades to `v41` |
| `tests/filecheck/register_symbol_sync_strip_note.s` | breadcrumbs reach printed assembly, with the reason |
| `tests/unit/ra/RegisterSymbolSyncTest.cpp` | every classification branch, plus note order and range spelling |
| `tests/unit/ir/SymbolicRegNameTest.cpp` | all five name shapes |

### 11.4. Known gaps

| Gap | Consequence |
|---|---|
| `reg.offset` is stale the same way | destruction rewrites `type` and `idx` and leaves `offset`. Closed for the backend path and listed because the shape of the hazard remains: were the converter to bake MSB (`msb * -256`) into `offset` before allocation, moving a VGPR across a 256 boundary would mis-address. It does not — `toStinkyRegister` leaves `offset` free of bank bias, and `InsertVgprMsbPass` derives MSB from the final index, after allocation (section 12). Anything that reintroduces a pre-allocation bias reopens this |
| a `.set` outside the extracted region is invisible | under `--from-label` / `--to-label` the preamble is not part of the function, so a `.set` above the start label never reaches `collectAsmSetSymbolInfo`, and every name using it is stripped. Stripping is the safe direction, so this costs readability rather than correctness, and the backend path is unaffected because the `.set` block is inside the kernel body there. The name-keeping fixtures put their `.set` inside the region for this reason; `register_symbol_sync_strip_note.s` puts it outside on purpose, which is how it forces a strip |
| rewriting a `.set` moves non-register references too | the classifier only sees register operands, so a symbol that is both a register name and part of an immediate expression (`s_mov_b32 s0, sgprTmp*4`) would have that expression silently revalued. Not observed in Tensile output; treating such symbols as splits is the conservative fix |
| an unresolved `.set` right-hand side counts as resolved | `sgprBase+2` and `MT0*2` enter the map with `value = 0` when resolution fails, and sync trusts `definitionCount == 1` |
| `adjustSymbolicRegName` still uses a regex | the one in `LegalizationUtils.cpp` corrupts the range shape `vgprFoo+0:vgprFoo+3`; `parseSymbolicRegName` should replace it |
| a Q3 placeholder whose `.set` is `0` is indistinguishable | it looks like an ordinary agreeing operand. Harmless today because the passes that insert placeholders, `InsertClusterBarrierPass` and `RegionClonePass`, resolve them at once (`resolveSymbolicOperands`), so allocation sees real indices, SGPRs included, which a kernel lifts by default. A producer that leaves them to allocation needs an explicit "the name is the truth" marker |

`SymbolSyncReport::suspectOperands` records the middle row of the per-operand table, but nothing consumes it yet.

### 11.5. Kernel descriptor

Rewriting operands invalidates the declared register count and nothing else. `RegisterBudget.hpp` computes the replacement per class — `requiredSgprCount` and `requiredVgprCount` — and the emit path applies it through `refreshSgprCount` and `refreshVgprCount`. Each reaches both places a count appears: `.amdhsa_next_free_sgpr` with the `.sgpr_count` metadata, and `.amdhsa_next_free_vgpr` with `.vgpr_count`. Without that step compaction is invisible: the shadow report says `highest=93->72` while the kernel still declares 94 and gets exactly the occupancy it started with.

The count is **not** `highest used + 1`. It is the maximum of that and what the dispatch fills before the first instruction — for scalars, `numSgprPreload + 2` for the preloaded kernargs and the kernarg segment pointer, then one per enabled entry of `sgprWorkGroup`. A preloaded argument the kernel never reads appears in no operand at all, so a count taken purely from usage can declare fewer registers than the hardware writes.

**The VGPR count moves in both directions, and this is the part that surprises people.** Allocation works in the architecture's whole addressable file, not the pool the producer happened to stop at, so a colouring may legitimately need *more* registers than were reserved. `setDeclaredVgprs` therefore writes whichever way the count moved:

```mermaid
flowchart LR
    Colour["colouring"] --> Req["requiredVgprCount"]
    Req --> Cmp{"vs declared"}
    Cmp -->|lower| Down["lower it<br/>occupancy improves"]
    Cmp -->|higher| Up["raise it<br/>the wave needs the registers"]
    Cmp -->|"above getMaxVGPR"| Err["error: nothing can encode it"]
```

Declaring too many costs occupancy on every dispatch. Declaring too few is worse: the wave is handed fewer registers than the code names, and the hardware reads whatever happens to be there. A requirement above what the architecture can address is raised as an error rather than quietly clamped, because no descriptor can express it. `originalTotalVgprs` is deliberately left alone, so `Num VGPR` keeps reporting what the producer reserved and both numbers stay comparable in a dump. Where AGPRs share the register file the count is `accumOffset + totalAgprs` and this is not the place to compute it, so the update declines.

Everything else in the descriptor is an ABI statement about what happens before entry and must not be touched: `.amdhsa_user_sgpr_count`, `.amdhsa_user_sgpr_kernarg_preload_length` and `_offset`, `.amdhsa_user_sgpr_kernarg_segment_ptr`, `.amdhsa_system_sgpr_workgroup_id_*`, `.amdhsa_system_vgpr_workitem_id`. One related trap: `RawAsmParser` round-trips unmodelled `.amdhsa_*` directives as verbatim pass-through text, so a recompute must leave that list alone.

## 12. Pipeline placement

Scheduling and every pass that creates temporaries or reorders instructions run **before** lift, on physical IR. Allocation is kernel-scope and whole-function: attached SSA does not survive `ScopeAdaptor` splice-back.

```mermaid
flowchart TD
    Elim["StinkyUnreachableBlockElimPass<br/>every block must be reachable"]
    Rm["RemoveDefUseAnalysisPass<br/>lifting rejects a leftover GFX::PHI"]
    Tie["TieExecMaskedWritesPass<br/>adds the read a masked write performs"]
    Lift["LiftAsmRegistersToSSAPass<br/>needs final instruction order"]
    RA["RegisterAllocationPass"]
    Shadow["shadow mode stops here<br/>nothing is rewritten"]
    Destroy["destroyAttachedSSA"]
    Sync["syncRegisterSymbols<br/>symbolic names and the .set block"]
    Msb["InsertVgprMsbPass"]
    Rest["waitcnt / delay / hazard / emit"]

    Elim --> Rm --> Tie --> Lift --> RA
    RA -->|"no apply"| Shadow
    RA -->|apply| Destroy --> Sync --> Msb --> Rest
```

`TieExecMaskedWritesPass` must precede the lift, because it adds an operand the lift has to bind; see [Lift Asm registers to SSA](lift-asm-registers-to-ssa-pass.md) section 4.2 for why a write under a narrowed `EXEC` reads its own destination.

Under `split=merges` and `split=all`, `RegisterAllocationPass` edits the program itself when no allocator colours it, in rounds ([live-range splitting](register-allocation-live-range-splitting.md)). Each round takes the splits the last refusal planned and inserts their copies: merge splits, and under `split=all` local splits too. A copy is a move of a register to itself, one per DWORD unit, marked `SplitCopyData`: for a merge split at the end of a predecessor, outside every loop unless `split=all` asks, and for a local split before an instruction of the block where the refused block and what holds its register meet, in a loop body too. The round then lifts again as the function was lifted, with the same classes and lift settings, and colours again. While copies exist, an architecture-independent pairing row, `SplitCopyCoalesce`, asks for each copy's destination on its source. A round that colours is applied as any colouring is, and after the symbol sync the copies it left as moves to themselves are erased. `AsmMovePropagationPass` would erase those too, but `stinkytofu-opt` does not run it. When no round colours within `splitRounds` and `splitCopies`, every copy is erased, which leaves the program the pass was given, and it is lifted again. The first refusal stands, with a line saying what splitting tried. Only an applied colouring of the whole function is split. A shadow run, or one bounded by `regionEnd`, reports as `split=report` does.

It must precede every consumer of physical numbers: `InsertVgprMsbPass`, `InsertWaitAluPass`, `InsertCoexecHazardPass`, `InsertDelayAluPass`, `SetMatrixReusePass`, and the per-arch hazard pass.

### 12.1. Reporting

`RegisterAllocationOptions::report` emits one line per kernel comparing the colouring against the producer's, as a `ShadowReport` analysis remark. `stinkytofu-opt` exposes it as `report` (needs `--remarks`):

```text
@kernel: greedy-compact shadow: values=10937 v[peak=387 highest=648->648 waves=1->1] msb[label_InitCIterWmma_target_0=69->69] rule[SmemSelfOverlapUnderXnackReplay=active] rule[ScalarTupleAlignment=active] rule[VectorTupleAlignment=active] rule[MatrixDestinationOverlap=active] rule[WmmaAccumulatorReuse=off] rule[ProducerPinMatrix=active] rule[ProducerShapeMatrix=off] rule[ProducerPinAccumulator=off] pref[WmmaAccumulatorReuse=off 0/0] undefinedLiveIn[116 %2=v12 %3=v13 %4=v14 %5=v15 %6=v16 %7=v17 %8=v18 %9=v19 +108 more] unreadPartialWrite[128 %5749=v1 %5759=v1 %5769=v1 %5779=v1 %5789=v1 %5799=v1 %5809=v1 %5819=v1 +120 more]
```

`peak` is the pressure floor from the live intervals, `highest` is the high-water mark before and after, `regionPeak` is pressure over `[0, cut)` when `regionEnd` is set, and `waves` is `getWavesPerSimd()` on the VGPR count each implies. Occupancy moves in granule steps, so a lower index need not buy a wave. A region run cannot lower `highest` unless the function peak is inside the region — the pinned tail still contributes. Each declared rule is listed as `rule[<Name>=<status>]`, and a pairing rule adds `pref[...]` with its satisfaction, so a report is interpretable without knowing the triple or the caps. `undefinedLiveIn[...]` counts the live-ins nothing defines, which stay movable (section 8), and `unreadPartialWrite[...]` the narrow writes whose result nothing reads, usually a read nobody saw (`AllocationConstraints::unreadPartialWrites()`); each names its first eight values with their registers, and neither constrains the colouring. `unbankable[...]` says what was done about operands that cannot name a VGPR bank — `held <registers>` or `allocated <n> value(s) max <ceiling>`, prefixed `auto` when the treatment was found by trying — and when `auto` allocated them because holding them was refused, a second line, `allocated them because the hold attempt was refused: ...`, quotes that refusal (section 12.2). It explains the treatment; it is not a refusal of the kernel, which only a `missed` remark is.

On a target with a VGPR MSB mode (`AsmCapsConfig::vgprMsbMode`), `msb[<header>=<producer>-><chosen> ...]` gives, for each loop header `detectLoops` finds (the loops of two latches to one header count as one), how many `s_set_vgpr_msb` `InsertVgprMsbPass` will emit in that loop's blocks under the producer's colouring and under this one. Where a value sits decides the bank word every instruction needs, so this is a cost of the colouring like `highest`, one that otherwise shows only in the final asm. Loops where both counts are zero are left out, and `n/a` means the colouring puts an operand of that loop past the encodable file, where no word exists to count; a producer that used `v1024` and up reads `n/a`. After a split round, the producer's count leaves out every split copy, since the program it wrote had none, and the chosen count leaves out the copies whose two sides it gives one register, which destruction erases (`SplitCopyCount`). The count is `predictLoopVgprMsbSwitches` (`VgprMsbPrediction.hpp`), which follows the pass's own rule: a switch whenever the word in force does not serve the next VGPR instruction, with every block, label and call starting from none. Both step one `VgprMsbTracker`, under the policy the capabilities ask for. By default (`AsmCapsConfig::vgprMsbUnusedSlotsDontCare`, module option `VgprMsbUnusedSlotsDontCare`) the slots an instruction does not use are don't-care: any word that agrees on the slots it uses serves it, a new setter keeps the slots it does not set, and when nothing since the last setter has read the slots that must change, that setter is rewritten rather than a second emitted. An instruction with a slotless VGPR field still depends on every slot. The setters then cut each block into the longest stretches whose instructions agree on every slot they use, the fewest the order allows, so for a fixed order the policy never emits more than comparing whole words does. With the option off, an instruction is served only by its own word, compared in every slot with 0 in the slots it does not use. A rewrite costs nothing, so the count is of setters emitted, under whichever policy is in force. `AsmMovePropagationPass` runs between allocation and insertion and may still change an instruction, so it is a prediction; `tests/filecheck/vgpr_msb_prediction_test.stir` holds it to the pass. A loop is named by the header the depth-first walk finds, so a loop entered at two points, such as a main loop whose first iteration is an InitC clone that jumps in mid-body, is named by the entry reached first.

When the configuration chooses how matrix operands are placed (`matrix=`, section 12.2), `matrix[<placement>]` follows: `shape` or `accumulators`, or under `auto` the attempt that coloured, `auto shape` or `auto pin`. After `auto pin`, a line of its own, `pinned the matrix operands because placing them by shape was refused: ...`, quotes that refusal. Silent under `pin`, the tool's default, and when no VGPR is coloured, since only VGPRs are matrix operands.

Under `quadrant=plan` (section 12.2), `plan[<honoured>/<planned>]` follows: how many of the blocks the plan gave a bank were placed wholly inside it. `plan[dropped]` means placing by the plan was refused and the colouring was made without it; the refusal follows on a line of its own. Silent without a plan.

Last comes a line per loop header `detectLoops` finds, over the bodies of every latch to it, saying what fills its VGPRs where it peaks:

```text
  pressure[loop]: peak 27 (acc 8, frag 16, scale 0, passengers 1, invariant 1, local 1), 1 wave, 2 waves at 512 VGPRs: fits
```

`peak` is the most VGPR units live at one point of the loop's blocks, taken from the program's own ranges, and the six counts say what is live there. The loop's blocks are the ones a trip can run, those of its body its header reaches: a loop entered at two points, such as a main loop whose first iteration is an InitC clone that jumps in mid-body, has a body that reaches back past the clone to the entry, and those blocks are left out. The counts add up to the peak. A value takes the first kind it fits. `acc` is a matrix instruction's dst or the src2 it adds into, anywhere in the function, `frag` its src0 or src1 or a `v_swmmac`'s sparse index, and `scale` a matrix field that selects no bank slot. A merge and its inputs share a register, so they share these roles too: the load of the next iteration's tile flows into the merge a WMMA reads, and is a fragment. A passenger is live through every block of the loop and is neither read nor written in it. An invariant is defined outside the loop and read in it. `local` is everything the loop defines, temporaries and loop-carried values alike. Where the rules widen ranges past that peak, as `MatrixDestinationOverlap` does when a WMMA's C is kept apart from its D and dies there, the line goes on with `, P as the rules widen it`, and P, not the program's peak, is what the rest of the line measures, since no colouring under the rules goes below it; `tests/filecheck/allocation_pressure_widened_test.stir` holds an example. Then come the waves this colouring's VGPR count runs, the right side of `waves=`, and `getMaxVgprsForWaves()` for one wave more: the most VGPRs that still run it. `N over` is how far the peak is above that, and no colouring can close it. `fits` means the kernel's VGPR peak is already low enough, so the colouring, not the program, stands between the kernel and that wave. `fits here, but the kernel peaks at P elsewhere` means this loop's peak is low enough but the kernel's, widened as the loop's is and outside the loop, is not, as in a global-write epilogue that holds more than the main loop: lowering the peak has to start there. `at the wave limit` replaces the last part when the target runs no more waves. Without occupancy data the line stops after the counts, and it is left out when VGPRs were not lifted. No colouring goes below the peak, so the counts say which values a lower register count would have to lose, and with that which way of lowering the peak can pay: a smaller tile removes accumulators and fragments, rematerialization removes values the loop only reads, and taking a value out of the loop removes a passenger. The line is `measureLoopPressure` (`LoopPressure.hpp`), and `tests/filecheck/allocation_pressure_report_test.stir` holds an example.

Three cautions on reading it, all of which have caught someone out.

The word `shadow` is part of the report string, so an `apply` run prints it too. It says nothing about whether the colouring was written.

`peak` and `highest` answer different questions. `peak` is what the kernel needs; `highest` is where this colouring put things. Only `highest` is what the hardware must provide, and the example above is a case where they disagree sharply — a peak of 387 with a colouring reaching 648, where `ProducerPinMatrix` holds the matrix operands; with `noRule=ProducerPinMatrix`, `greedy-compact` reaches 483 and runs 2 waves.

`highest=a->b` carries no promise that `b <= a`. A compacting run usually lowers it, but a preference can move a block upward to reach its partner, and nothing currently prices that distance (section 14.7). Read `pref[...]` and `highest=` together, and use `noRule=<name>` to see what a rule is actually buying.

The report reads attached SSA, which destruction clears, so it is built before a colouring is applied and returned through an out-parameter.

A refusal is a `missed` remark. Under `split=report` it is followed by a `SplitAdvice` analysis remark for each block a refusing greedy run could not place, then one that counts them by kind:

```text
@kernel: split advice for %33 (1 unit, capped at v255): merge split of v254 at the end of ^entry, 1 copy, cost 1
@kernel: split advice: merge 1 (1 ready), region 0, local 0 (0 ready), use 0, none 0
```

Each line names the split that would reach that refusal, with its copies and its cost (`planSplit`, `LiveRangeSplit.hpp`), or says why none would: no kind fits, the kind is not built yet, or a rule refuses it, such as a copy that would sit in a loop or read a value still arriving from memory. A local split is planned in full, `local split of v2 in ^B, 2 copies, cost 20; local splits are made under split=all`. A kind not built yet names where its copies would go, `region split around ^B, about 2 copies, cost 2`, and a cost counts 10 per copy for each loop around them. When a rule refuses the merge split but another kind would reach the refusal, the line names that kind and the refused merge split after it, and the count ends with `; 1 with a merge split a rule refuses`. A refusal made before any block is placed, such as a tie wider than its operands can address, names no block, and the line says so. Nothing is edited. `tests/filecheck/allocation_split_report_test.stir` and `allocation_split_report_refused_test.stir` hold examples.

Under `split=merges` and `split=all`, a colouring a round made ends the report with `split[...]`, then a line per split with its round and the copies it kept. Only the symbol sync's warnings, which are given whether or not `report` is set, come after it:

```text
split[rounds=1 copies=1 kept=1 merge=1]
  round 1: %33 (1 unit, capped at v255): merge split of v254 at the end of ^entry, 1 copy, cost 1; kept 1
```

`rounds` is the rounds taken and `copies` the copies they inserted. `kept` is the copies the colouring did not leave as moves to themselves, `merge` the merge splits made, and `local`, written when there are any, the local splits made. A `Split` remark says the same for each kept split. A `SplitNotKept` missed remark names each split planned and not kept, and why: a rule refused it, its kind is not built, it would pass the copy budget, no round was left to make it, the colouring needed none of its copies, or no round coloured the function. `tests/filecheck/allocation_split_merge_test.stir` and `allocation_split_merge_refused_test.stir` hold examples.

Two ordering hazards:

- **Waitcnt.** Recolouring after wait insertion is unsound — a value moved into a register an outstanding load will land in has no wait. Rewriting therefore requires waitcnt insertion to run after destruction. Shadow mode is unaffected, because it never rewrites.
- **Calls.** `kernelHasCallSites()` keeps a call-connected kernel off this path: caller and callee agree on registers only through the convention the producer used, and nothing records it.

### 12.2. Configuring allocation

One comma-separated list configures a run, wherever it comes from. TensileLite's `StinkyTofuRegisterAllocation` kernel parameter, `ModuleOptions::RegisterAllocationConfig` in the pipeline, and `stinkytofu-opt --RegisterAllocationPass=...` all go through `parseRegisterAllocationConfig` (`RegisterAllocationConfig.hpp`), so a word means the same in each:

```yaml
- StinkyTofuRegisterAllocation: ["apply,classes=vs,allocator=greedy-compact-program+greedy-compact"]
```

What a list leaves out does not: the tool and a kernel have different defaults, so a configuration found in a replay runs the same in a kernel only once the keys whose defaults differ are spelled out. The words may come in any order. A list that names no mode is mode `off` for a kernel and `shadow` for the tool:

| Key | Tool default | Kernel default | Meaning |
|---|---|---|---|
| `shadow`, `apply`, `force`, or `0`..`3`, bare or as `mode=` | `shadow` | `off` | the mode. 1 colours and reports; 2 (`apply`) and 3 (`force`) also write the colouring through `destroyAttachedSSA`, and TensileLite reads 3 as apply that may re-judge an over-budget kernel. The tool refuses `off`: leave the pass out instead |
| `allocator=<name>` | `greedy` | `greedy-compact+greedy-compact-largest+greedy-compact-program` | `greedy`, `greedy-compact`, `greedy-compact-freedom`, `greedy-compact-program`, `greedy-compact-largest`, `legacy` (section 9). Several joined with `+` are tried in turn, and the first that colours the function is applied |
| `classes=s\|v\|vs\|auto` | `v` | `vs` | the class axis of allocation scope (section 3): what to lift and allocate; any other class keeps the producer's registers. `auto` lifts and colours both, and when that is refused colours the SGPRs alone; see below |
| `unbankable=auto\|hold\|allocate` | `auto` | `auto` | what to do about an operand whose field cannot select a VGPR bank. `allocate` places it under a ceiling, ahead of the free blocks; `hold` keeps the register the producer chose; `auto` tries `hold`, then `allocate`; see below |
| `matrix=pin\|accumulators\|shape\|auto` | `pin` | `auto`, or `pin` when the configuration names a matrix rule or sets every rule at once (`rules=all`, `noRules`, `ruleAudit`) | how matrix operands are placed. `pin` keeps each on the register the producer chose; `shape` keeps the producer's grouping and lets the tuples move; `accumulators` pins the accumulators and moves A and B by shape; `auto` tries `shape`, then `pin`, or `pin` alone when no VGPR is coloured; see below |
| `quadrant=any\|prefer\|plan\|auto` | `any` | `auto` | where a free block may start. `any` takes the lowest legal base; `prefer` searches the 256-register bank the producer used for the block before the rest of the file; `plan` chooses that bank for each block used in a loop by predicted `s_set_vgpr_msb`; `auto` colours as `any` does and, when that is refused, tries `prefer` and then `plan`; see below |
| `occupancy=first\|best` | `first` | `first` | which colouring to keep. `best` keeps the first too, unless it runs fewer waves than the VGPR peak allows, and then whichever of the rest of the chain and the later bank choices runs the most; see below |
| `split=off\|report\|merges\|all` | `off` | `all` | whether a refused colouring is split ([live-range splitting](register-allocation-live-range-splitting.md)). `report` asks each refusing greedy run what stopped it and says which split would reach each refusal, in a `SplitAdvice` remark (section 12.1); it edits nothing. `merges` also makes the merge splits and colours again, in rounds (section 12), but only under `apply` or `force` and without `regionEnd`; elsewhere it reports as `report` does. `all` makes the local splits too, and lets any split put its copies in a loop body. `loops` is designed but not built, and refused |
| `splitRounds=<n>`, `splitCopies=<n>` | `16`, `1024` | `16`, `1024` | bound `split=merges` and `split=all`: at most `n` rounds, a whole number from 1, and at most `n` copies over all of them |
| `splitLoopCopies=<n>` | `256` | `256` | refuse a colouring that keeps more than `n` split copies in loop bodies, where each runs on every trip; a whole number from 0 |
| `regionEnd=<label>` | none | none | the region axis: only values whose live range ends at or before this block may move (`^` prefix optional). See section 3.2 |
| `pinReg=<range>` | none | none | leave these registers exactly as found: each keeps the value lifted into it and takes no other. One as `pinReg=s0`, an inclusive run as `pinReg=s0:19`. Repeat the key, or join with `+`, for disjoint runs |
| `rules=<name>` | none | none | force this architecture rule `Active`, ignoring the chip's capability gate. Repeat the key (`rules=A,rules=B`) or join with `+` (`rules=A+B`), since a comma already separates the words. `rules=all` forces every rule the triple declares |
| `noRule=<name>` | none | none | force this rule `Off`, so a rule the chip ships Active can be measured against without a rebuild. Spelled as `rules=` is |
| `ruleAudit` | off | off | force every hard rule to `Audit` |
| `noRules` | off | off | empty the table: the pre-framework behaviour |
| `noVerify` | off | off | skip the verifier: a testing hatch, not a production switch |
| `report` | off | refused | emit peak, highest, `regionPeak`, rules, preferences and per-loop pressure as an analysis remark (`--remarks`, section 12.1) |
| `emitRegisterMap` | off | refused | with `apply`, insert a producer→allocated map as a TEXTBLOCK at the entry block; see section 11.3 |
| `emitSymbolBreadcrumbs` | off | refused | with `apply`, note on each instruction whose operand lost a symbolic name; see section 11.3 |
| `dumpBlocks=<prefix>` | none | refused | write each attempt's placement table to `<prefix><allocator>.<allocate\|hold>.tsv`, with the bank, placement, split round and classes named where those vary, creating the directory. Only the greedy allocators write one; [the greedy allocator](register-allocation-GreedyAllocator.md) section 10 lists the columns. A kernel gets the same tables from `StinkyTofuRegisterAllocationDump` |

A rule name the triple does not declare refuses the run when the pass resolves the rules, and so does naming one rule in both `rules=` and `noRule=`, rather than a coin toss. The parser does not know the names, so TensileLite's validation accepts either, and the kernel keeps the producer's registers.

**Why a kernel defaults to the rescues.** A refused colouring keeps the producer's registers, and under mode 3 drops a kernel the producer left over budget, so colouring as many kernels as possible comes first and speed second. `quadrant=auto` and `split=all` act only at a refusal, so a kernel that colours without them is coloured as it was; [live-range splitting](register-allocation-live-range-splitting.md), section 3.10, has how many of the gfx1250 `maf` configurations they rescue. `matrix=auto` is the one that changes a colouring that already works: it tries `shape` first, which can compact the matrix operands and so rescue a kernel the pin leaves over budget, and falls back to the pin, so it loses no kernel the pin colours. It places all five gfx1250 `maf` kernels by shape. Against the producer's registers, the two timed by shape are MXF8, 0.28% slower (see "What each placement costs" below), and F8, 0.11% faster under `2,classes=v,matrix=shape,allocator=greedy-compact` (interval 0.03–0.20%, 12 rounds). A configuration that names a rule with a matrix role, or sets every rule at once, keeps the pin instead, so the spelling from before `matrix=` means what it did. `classes=auto` and `occupancy=best` are opt-in: of the two gfx1250 `mab` kernels `occupancy=best` gives a wave, `bbs_tn_mab` runs no faster and `mxf8_tn_mab` 0.28% slower (see "Occupancy at a near miss" below).

Two dialects read the list. A kernel's configuration, which is what TensileLite and the pipeline read, has the defaults above and refuses `report`, `emitRegisterMap`, `emitSymbolBreadcrumbs` and `dumpBlocks`: those only shape diagnostics, and the pipeline always reports, always writes breadcrumbs, and writes placement tables under `StinkyTofuRegisterAllocationDump`. The tool's dialect accepts them, and defaults to `shadow`, `classes=v` and `allocator=greedy`, as `stinkytofu-opt` always has. A word the dialect does not know, a value a key does not take, two different modes, an unregistered allocator, `noRule=all` (`noRules` turns every rule off), or a rule both `rules=` and `noRule=` name is an error that names the word. TensileLite reports it when it validates the YAML, rather than the kernel keeping the producer's registers because the pass refused the configuration. A request no allocator can colour, whatever it is given, such as one with nothing lifted, a class the lift left physical, or a placement whose rule the table lacks, is refused before any attempt: no split round or fallback retries it.

**Canonical spelling and kernel names.** `canonicalRegisterAllocationConfig` writes a configuration back out as the shortest list that means the same thing: the mode as a digit, then only the settings that differ from the kernel defaults, in a fixed order with lists sorted: `classes`, `allocator`, `unbankable`, `matrix`, `quadrant`, `occupancy`, `split`, `splitRounds`, `splitCopies`, `splitLoopCopies`, `rules`, `noRule`, `noRules`, `ruleAudit`, `pinReg`, `regionEnd`, `noVerify`. `pinReg` ranges of one class that overlap or touch are written as one, `regionEnd` without the caret, and counts without leading zeros. A configuration that is only a mode is just the digit, and mode off is `0` whatever else it sets. TensileLite keeps that spelling in the solution, so `"apply"`, `"2,classes=vs"` and `2` are one kernel, and the solution (in the benchmark data and the library logic) is where a kernel's full configuration is recorded.

The kernel name records only the mode: no tag for mode 0, so a kernel that does not opt in keeps its name, and `STRA1`, `STRA2` or `STRA3` otherwise. The other settings stay in the solution and out of the name. Tensile compiles and deduplicates by that name, so two configurations with one mode are one kernel, and the first of them is the one compiled. Tensile prints a warning for each configuration it does not compile, naming the first kernel affected (`RegisterAllocationMerges`, when solutions are deduplicated and when kernels are grouped). A benchmark that compares such configurations needs one run for each.

`rocisa.parseRegisterAllocationConfig(value)` returns `(canonical, mode)` and raises `ValueError` for a value that does not parse. TensileLite's validator, solution, naming and kernel writer all go through it.

**Operands that cannot name a bank.** On gfx1250 a WMMA scale field selects no `s_set_vgpr_msb` slot, so the register it names must sit at or below `v255`. `ProducerPinMatrix` keeps every matrix operand that does have a slot where the producer put it, and those pins can fill most of bank 0. The scale operands can be treated two ways, and each refuses kernels the other colours:

- `allocate` re-places them under the ceiling, ahead of the free blocks. It owes the producer nothing, so it can bring an out-of-reach operand back into the bank. But it can also run out of room among the pins, because it does not reuse the arrangement the producer found.
- `hold` keeps the producer's registers, which fit alongside the pins by construction. It cannot help an operand the producer left out of reach.

`auto` tries `hold` and, when that colouring is refused, `allocate`. With no such operand in the kernel, or when no VGPR is coloured, it is a single attempt. Constraints and live ranges are built once, only the scope differs between attempts, and only the colouring that succeeds is applied. The report names the treatment that won and, after a fallback, quotes the refusal; when both refuse, the missed remark gives each reason. `tests/filecheck/allocation_unbankable_bank0_conflict_test.stir` is the conflict in miniature. In an allocator chain, each allocator makes its own attempts before the next one is tried, so the order decides which treatment a colouring uses, not whether one is found before splitting starts.

- **Why `hold` comes first.** The schedule was made for the producer's registers. Re-placing the scale operands adds write-after-read waits it never saw: on the gfx1250 `nvf4` and `mxf4` `maf` kernels, 27 and 4 more `s_wait_alu depctr_va_vdst` in the main loop. Under `hold` the main loop has the producer's waits.
- **Measured.** Through TensileLite under mode 3, `hold` against `allocate`, which is what `auto` chose before, over 12 rounds each. No kernel is slower, and against the producer's VGPRs none is slower under `hold`:

  | Kernel | `hold` against `allocate` |
  | --- | --- |
  | `nvf4_tn_maf` | 3.95% faster (3.75–4.22%) |
  | `mxf4_tn_maf` | 0.83% faster (0.70–0.97%) |
  | `mxf8_tn_maf` | 0.46% faster (0.36–0.50%), though its main loop is the same either way |
  | `mxf4_tn_mab` | 0.09% faster (0.01–0.14%) |
  | `nvf4_tn_mab` | no detectable change, interval within 0.11%, with 118 VGPRs instead of 110 |
  | `mxf8_tn_mab` | no detectable change, interval reaching 0.35% |
  | `mxf4_tn_medium` | no detectable change, interval within 0.19% |

  The 125 single-policy configurations, the 33 gfx1250 perf YAMLs and 45 variants that raise register pressure colour the same kernels either way. Measured before the logical lowering listed the read-write sources (commit "add read-write sources when lowering logical IR"), which ties the half-register packs of the fp8 epilogues.

**Matrix operands without the pin.** `ProducerPinMatrix` ships `Active`, so under `matrix=pin` every matrix operand keeps the producer's register, and with it the producer's banks. `matrix=` chooses among the rules the architecture tags with a matrix role (section 14.5) instead:

- `shape` keeps each accumulator chain and each A or B tile on one register tuple, and lets all of them move. On gfx1250 that is `ProducerShapeMatrix` without `ProducerPinMatrix`.
- `accumulators` keeps the accumulators where the producer put them, and moves A and B by shape: `ProducerPinAccumulator` and `ProducerShapeMatrix`, without `ProducerPinMatrix`.
- `auto` tries `shape` and, when that colouring is refused, `pin`. The live ranges, loops and bank model are built once; only what the rules change is rebuilt for the second attempt. In an allocator chain, every allocator tries `shape` before any tries `pin`. The report names the placement that coloured and, after a fallback, quotes the shape refusal; when both refuse, the missed remark gives each reason.

`shape` and `accumulators` have no fallback, so a kernel they cannot colour is dropped, as it would be with the pin simply removed; `auto` is the one that cannot lose a kernel the pin colours. A table with no shape rule refuses `shape` and `accumulators`, and `auto` there is the pin alone. `matrix=` sets the role-tagged rules itself, so with any placement but `pin`, naming one of them in `rules=` or `noRule=`, or setting every rule at once with `rules=all`, `noRules` or `ruleAudit`, is an error, reported when TensileLite validates the YAML. With `pin` the spelling from before `matrix=` still works: `noRule=ProducerPinMatrix,rules=ProducerShapeMatrix` colours as `matrix=shape` does. A kernel's configuration that does either and names no `matrix=` is read as `pin`, and its canonical spelling leaves `matrix=pin` out. As the paragraph on kernel names says, a configuration does not rename the kernel, so comparing placements needs one Tensile run per configuration.

**What each placement costs.** Measured on the MXF8 TN MAF kernel through TensileLite, mode 3, against the producer's VGPRs (`3,classes=s`), over 12 rounds:

| Placement | Main loop against the producer's | Time |
| --- | --- | --- |
| `noRule=ProducerPinMatrix` (`greedy-compact-largest`, after `greedy-compact` refuses) | 21 more `s_wait_alu depctr_va_vdst`, 54 more MSB switches | 4.86% slower, interval 4.80–4.92% |
| `matrix=shape` | 94 fewer MSB switches | 0.28% slower, interval 0.22–0.34% |
| `matrix=shape,quadrant=plan` | 38 fewer MSB switches | 0.34% slower, interval 0.21–0.46% |

- **The waits cost almost all of it.** Each one is a `ds_load` writing a register that a WMMA issued just before it still reads. `InsertWaitAluPass` guards that write-after-read when `EnableESM2TrackValuVsrc` is on, which TensileLite sets for every kernel. The scheduler keeps such a load `WarGateWmmas` WMMAs behind the read, but it schedules the producer's registers. The colouring then gives a load the register of a tile whose last read is the WMMA just before it, a pair the schedule never saw.
- **The evidence.** In the traces the mean trip of the main loop is 13.9% longer, nearly all of it spent waiting before those loads, and the matrix pipe idles 425 cycles per trip instead of 3. With the tracking off, which takes out those 21 waits and nothing else in the loop, the same colouring is 0.39% slower (interval 0.30–0.45%), so the waits are about 92% of the cost.
- **The switches do not set the time.** `VgprMsbUnusedSlotsDontCare` takes 15–19 setters out of the main loop and changes neither colouring's time: no detectable change for the producer's, and 4.87% slower for the unpinned one.
- **Why `shape` adds no wait.** It keeps each A or B tile on one tuple, so a load and a WMMA share a register only where they shared one in the producer's code, a pair the schedule spaced.
- **What would remove the waits.** An interference rule (section 14.4) that makes a load's destination conflict with the WMMA sources read within `WarGateWmmas` WMMAs before it would keep the colouring to pairs the schedule spaced.

**Banks by plan.** `quadrant=plan` gives the compacting allocators a price for each choice of VGPR banks. `VgprMsbStreamModel` replays `InsertVgprMsbPass` over the scheduled stream and weighs each switch `10^min(loop depth, 4)`, as a block's uses are weighed. Before placement, each block used in a loop gets the bank that costs least within what each bank can hold, and goes there when it fits ([greedy allocator](register-allocation-GreedyAllocator.md) section 6.1).

- **Where it applies.** The model is built only on a target with a VGPR MSB mode, and only compacting runs plan; elsewhere the setting behaves as `any`.
- **The exact rule.** The model prices by the whole word, while the insertion pass by default treats unused slots as don't-care (section 12.1). A plan is then made for a rule the pass does not follow. For the same order and colouring that costs no setters, since the don't-care setters are the fewest the order allows and never more than the whole-word count the model works with, but what a plan saves under one rule it need not save under the other.
- **A preference.** When placing by the plan is refused, the run starts over without it, and the report says so (section 12.1).
- **What it buys.** With `ProducerPinMatrix` in force only the address registers can move, so it pays when matrix operands are placed by shape: `matrix=shape,quadrant=plan`, or `matrix=auto,quadrant=plan` to keep the pin as a fallback. On the MXF8 TN MAF loop-model kernel that gives 366 switches per iteration of the main loop under every compacting order, against 420–444 without the plan, with the epilogue at or below the pinned colouring's. On the kernel TensileLite writes it does not pay: `matrix=shape` alone leaves 314 switches in the main loop and the plan 370, and there the switches do not set the time (see "What each placement costs" above).

**Banks at a refusal.** `quadrant=auto` colours as `any` does, and only when every placement and allocator refuses that way tries `prefer`, and then `plan`, each with every placement and allocator again. A bank choice changes which base each block takes first, so one that is refused may colour under another.

- **The order.** The banks are tried outside the placements (`matrix=auto`) and the allocator chain, so a kernel that colours under `any` is coloured as it was. Each placement's rules are built once, whichever bank is tried, and the bank model only when `plan` is reached. Where no VGPR bank is selected, or no VGPR is allocated, it is `any` alone.
- **What `plan` adds.** Standing alone, `quadrant=plan` falls back to the colouring without the plan when placing by it is refused, and colours without one when the plan gives no block a bank. Under `auto` that colouring is the one `any` tried already, so `plan` answers for the plan alone (`AllocationContext::planOnly`): a refused plan is the refusal, a plan that gives no block a bank refuses before anything is placed, and a refusal of the plan advises no split, since splitting goes by what `any` advised. An allocator that plans no bank (`AllocatorCapabilities::plansBanks`), such as `greedy`, which follows the producer's registers, or `legacy`, is not given the plan, and a chain with none of the other kind tries `any` and `prefer` only.
- **What it says.** A colouring after a fallback ends its summary with `, with quadrant=plan, since quadrant=any and quadrant=prefer refused`. When every choice is refused, the refusal names each: `refused under every bank choice quadrant=auto tries`, then a `quadrant=<choice>:` line for each.
- **With splitting.** Splitting starts only when every bank choice is refused, and each round tries them all again.
- **Measured.** On the 125 single-policy configurations of the gfx1250 `maf` YAMLs, `quadrant=auto` with `split=all` colours 124; [live-range splitting](register-allocation-live-range-splitting.md), section 3.10, says how many by a bank choice and how many after splitting.

**Occupancy at a near miss.** The chain keeps the first colouring that succeeds, which need not be the most compact. Under `occupancy=best`, a colouring that runs fewer waves than the VGPR peak allows, a near miss, gives way to whichever of the rest of the chain and the later bank choices `quadrant=` allows runs the most, within the placement that coloured. The peak is taken from the ranges the placement's rules widen, the floor no colouring under them goes below. The earlier of equals is kept, and the search stops once the peak's waves are reached. The candidates are coloured and verified, and only the one kept is applied. A refusal before the near miss keeps its split advice until a colouring is applied, so a kernel whose colourings all fail to apply still has its splits planned.

- **What it says.** The summary of a colouring kept for its waves ends with `, for 9 waves, since greedy-compact ran 8`, after the bank note when a later bank choice coloured first, and names the bank choices when they differ. A winner that cannot be applied gives way to the first colouring, and the summary says so: `, not the colouring for 9 waves greedy-compact-largest made, since applying it was refused: <why>`. A winner under another bank choice reports no shape refusal under `matrix=auto`: shape was refused under the first bank choice, which says nothing of the winner's.
- **What it costs.** One colouring more, even where the first colouring reaches the peak's waves: each is made as a trial first, and the one kept is coloured again to be reported and applied. Short of the peak's waves, up to one colouring more for each allocator and bank choice left.
- **Measured**, before commit "add read-write sources when lowering logical IR" tied the fp8 epilogues' half-register packs. On the ten gfx1250 `mab` and `medium` kernels under `matrix=shape`, it gives `bbs_tn_mab` 9 waves instead of 8 and `mxf8_tn_mab` 6 instead of 5, both with `greedy-compact-largest` in the shipped chain, and leaves the other eight as they were: at the waves their peak allows, or held by the pin. The `maf` kernels, whose peak allows one wave, are unchanged. Over 12 rounds against the first colouring, `bbs_tn_mab` shows no detectable change (interval within 0.18%) and `mxf8_tn_mab` is 0.28% slower (interval 0.22–0.44%).

**SGPRs alone.** `classes=auto` lifts and colours both classes, and when that is refused, lifts the SGPRs alone and colours them as `classes=s` does, leaving every VGPR where the producer put it (`RegisterAllocationOptions::scalarsAlone`). Nothing about a VGPR, such as one the producer left out of reach, can then refuse the SGPR colouring. The two classes have separate files, so a VGPR refusal says nothing about the SGPR colouring. A kernel whose producer needs more SGPRs than the chip has, such as the MXF8 TN MAF kernel's 110, then still gets its SGPRs compacted and keeps its place in the library under mode 3, where a refusal would have dropped it.

- **The order.** Both classes are coloured first, with every placement and allocator of the chain, then split under `split=merges` or `split=all`. Only when all of that is refused are the SGPRs coloured alone, with the same chain.
- **What it says.** The refusal of both classes is a `missed` remark of its own (`ClassesRefused`), followed by what splitting made of it. The summary ends with `, SGPRs alone, since colouring both classes was refused`, and the report describes the SGPRs only. When the SGPRs are refused too, the refusal names both: `\n  SGPRs alone: <why>`, and the function is lifted again as the pass was handed it, with the same classes and lift settings. A shadow run that colours the SGPRs alone applied nothing, so it lifts the function again the same way: a later pass finds the SSA it would have found without the fallback.
- **When it is not worth asking.** A configuration that colours both classes is unchanged by it, and `classes=v` or `classes=s` has nothing to fall back to.
- **Measured.** On the MXF8 TN MAF kernel under `3,classes=auto,noRule=ProducerPinMatrix,allocator=greedy-compact`, whose VGPRs `greedy-compact` cannot colour, the kernel keeps 87 SGPRs and its 1003 VGPRs, and validates; under `classes=vs` it is dropped for 110 SGPRs. It runs as fast as under `3,classes=s`: no detectable change over 12 rounds, an interval within 0.13%.

**Dumps.** `StinkyTofuRegisterAllocationDump` (`ModuleOptions::RegisterAllocationDump`) writes the files listed in section 3.3. It is a global switch rather than part of the configuration, so turning it on renames no kernel.

## 13. Vocabulary, for a reader arriving from LLVM

| LLVM RAGreedy | Here |
|---|---|
| virtreg | `StinkySSAValue` (`valueId()`) |
| `SlotIndex` | `SSASlotIndexes` |
| `LiveInterval` | `SSALiveIntervals`, keyed by `valueId` |
| `LiveRegMatrix` | `PhysRegMatrix` |
| `TargetRegisterInfo` subclass per target | `AsmTargetRegisters` for the file, plus one `AllocationRules` table per triple |
| `TargetSubtargetInfo` feature bits | `AsmCapsConfig`, the rules factory argument |
| `MCOI::EARLY_CLOBBER` / `MCOI::TIED_TO` | `clobbersEarly` / `addRelations`, or `limitsOverlap` for both at once, as a WMMA's `"@earlyclobber $vdst,$vdst = $src2"` says. LLVM puts both on the operand; this IR has no operand flags, so both are derived from `InstFlag` plus operand shape |
| `SlotIndex::Slot_EarlyClobber` | the widening in `applyRuleWidening` (section 14.4). LLVM has 4 sub-slots, this has 2 |
| `TRI::getCostPerUse`, `AllocationOrder` | `baseCost`, honoured in `Greedy::pickBase` |
| `VirtRegMap` | `AllocationResult` |
| copy / preferred physreg | `PhysicalBinding` → `hintFor()` |
| `VirtRegRewriter` | `destroyAttachedSSA` |
| `GCNHazardRecognizer` | the per-arch hazard pass, which stays: it catches what allocation cannot prevent |

Two deliberate differences. There is no `PHIElimination` before colouring: each `StinkySSAValue` is already a single-def range, and a merge plus its incoming values share one colour instead of being lowered to copies. And there is no interference graph — overlap on a unit is a matrix query.

LLVM's granularity is one `SIRegisterInfo` for all of AMDGPU with feature bits inside. Here the unit is the ISA triple, because that is already what owns per-arch behaviour in this tree, and a triple-keyed registry means a build configured for one chip does not compile another chip's rules at all. No register-bank lattice and no subregister lattice: sub-DWORD assignment is rejected outright by `verifyAllocation`.

Two things copied on purpose: facts about instructions are declarative rather than a `switch` in the allocator, and the verifier, not the policy, is the enforcement point — a policy that ignores a rule produces a refused colouring, not wrong code.

## 14. Arch-dependent allocation rules

Hardware constrains where a value may sit and which values may share a register, and which constraints apply varies by chip. That is `AllocationRules`: a value-type table of rows, keyed on the ISA triple the way `BackendRegistry` keys pipelines.

An architecture registers its rows from a TU under `src/transforms/asm/ra/target/`. An unregistered triple yields an empty table, and every query on an empty table answers "no opinion".

### 14.1. Adding a rule

A rule is one row. Fill in the name, the status, and exactly one function:

```cpp
AllocationRule rule;
rule.name        = "ScalarTupleAlignment";
rule.description = "an S block must start on an even index";
rule.status      = RuleStatus::Off;
rule.forbidsBase = [](RegType regClass, uint32_t base, uint32_t width) {
    return regClass == RegType::S && width > 1 && base % 2 != 0;
};
```

Which function follows from what the hardware fact is *about*:

| Fill in | When the fact is | Hard or soft |
|---|---|---|
| `forbidsBase` | which indexes are legal for a value | hard |
| `clobbersEarly` | an instruction writes before it finishes reading | hard |
| `limitsOverlap` | an instruction reads some sources after it starts writing, and may write over another in place | hard |
| `addRelations` | two values must sit a fixed distance apart | hard |
| `pinToProducer` | a value must keep the register the producer assigned | hard |
| `baseCost` | an index is legal but worse | soft |
| `addPreferences` | two values would rather share a register | soft |

Reads like a register rule but is really about *when* an instruction reads versus writes? `clobbersEarly`, or `limitsOverlap` when only some sources are read late, or one may be shared all at once but not in part. A fixed displacement two values *must* keep? `addRelations`. An operand that must sit on the producer's own register? `pinToProducer`. A sharing the chip would merely *like*? `addPreferences`. Otherwise it is about which indexes are acceptable, and the only question left is whether a bad one is illegal (`forbidsBase`) or merely slow (`baseCost`).

`addPreferences` is the one row that needs a second function. It collects the pairs, and `satisfiedBy` judges them:

```cpp
AllocationRule reuse;
reuse.name = "WmmaAccumulatorReuse";
reuse.description = "a matrix destination should reuse its accumulator's registers";
reuse.status = RuleStatus::Active;
reuse.satisfiedBy = [](RegKey d, RegKey c) { return d == c; };
reuse.addPreferences = pairMatrixAccumulator;   // walks one instruction's operands
```

One without the other is a table mistake, and the table says so. `addPreferences` sees one instruction at a time, with its register operands already resolved to SSA values by printed operand position — resolved for the rule rather than left to it, because pairing an operand with its values is the step that is easy to get wrong and silently relate the wrong registers. A rule that needs to pair *across* instructions has no hook yet.

`pinToProducer` uses the same resolved operands, and is the hook for an absolute producer index:

```cpp
AllocationRule pin;
pin.name = "ProducerPinMatrix";
pin.description =
    "VGPR operands of a matrix instruction keep the registers the producer assigned";
pin.status = RuleStatus::Off;
pin.pinToProducer = pinMatrixProducerRegisters;
```

A rule that is one way of placing matrix operands also sets `role`: `MatrixRole::Pin`, `Shape` or `PinAccumulator`. `matrix=` (section 12.2) chooses among those rules by role and sets their status itself, so neither a policy nor the configuration's grammar names an architecture's rule. Every other rule leaves it at `None`.

Each preference carries a `benefit`, and that number must never be negative: `pickBase` stops scanning as soon as a base costs nothing, which is only sound while penalties cannot go below zero.

Then hand the table to the registry from a per-arch TU. Nothing else changes for a new *row*: no policy is edited, no allocator learns the rule exists. A new *kind* is the exception — `pinToProducer` is one, and it is the hook that lets a row name an absolute producer index; `limitsOverlap` is another, which says of one instruction what `clobbersEarly` and `addRelations` can only say apart.

```cpp
// src/transforms/asm/ra/target/<Arch>AllocationRules.cpp
namespace {
// A literal triple, not getArchTriple: this TU may be compiled into a
// stepping-only build where the GfxArchID enumerator does not exist, and
// keying on the triple is what gives a stepping its parent's rules with no
// edit and no duplicate row.
constexpr std::array<int, 3> EXAMPLE_ARCH{0, 0, 0};

AllocationRules buildRules(const AsmCapsConfig& caps) {
    AllocationRule rule;
    rule.name = "ExampleRule";
    rule.description = "one sentence a diagnostic can print verbatim";
    rule.status = caps.someCapability ? RuleStatus::Audit : RuleStatus::Off;
    rule.clobbersEarly = [](const StinkyInstruction& inst) { return matchesFamily(inst); };
    return AllocationRules({rule});
}

struct Registrar {
    Registrar() {
        AllocationRulesRegistry::setArch(EXAMPLE_ARCH, buildRules);
    }
};
static Registrar s_registrar;
}  // namespace

void anchorExampleAllocationRules() {}  // NOLINT(misc-use-internal-linkage)
```

Add the source to `src/transforms/asm/ra/target/CMakeLists.txt` and the anchor to `AllocationRulesRegistry::registerAll()`. [Adding an architecture](adding-architecture.md) has that as a checklist item.

The table already handles status (only `Active` rules answer a query), which rule a diagnostic names (first match in declaration order), and malformed rows (none or more than one function is dropped into `problems()`, and the pass refuses the colouring). A rule never tests its own status.

**A new hard rule starts at `Off`, then `Audit`, then `Active`.** `verifyAllocation` runs on every colouring including the producer's own, so a hard rule the input already violates turns those kernels silently uncoloured. `Audit` answers "does the input already break this" first, by reporting against the producer's registers and enforcing nothing. Promotion is a one-word edit next to the predicate.

**A soft rule only matters if it is modular.** Ascending first-fit already returns the cheapest base for any cost that merely grows with the index, so `baseCost` changes a colouring only when it ranks some higher index above some lower one — which means it must depend on `base % k`. A soft rule has no `Audit` state: there is no violation to report. The table forces such a row to `Off` if it is set to `Audit`.

### 14.2. Why a table

The first version was a polymorphic class with one virtual per shape. The channel was the unit of dispatch, not the rule: one rule split across a constant, a state row, and a method override, reunited by pointer identity. Status had to be checked by the caller — except `addRelations` could not, because an appended relation carries no rule identity. Testing a rule meant defining a subclass. A table makes each of those one field on one row, and a test is a lambda.

`RuleOverrides` mutates a table in place. Because the table is a value, forcing a status for a test or the opt tool is a loop over rows, not a forwarding wrapper.

### 14.3. The triple selects the rules; capabilities parameterize them

| Question | Answered by |
|---|---|
| which rules exist at all | the ISA triple, via the registry |
| whether a conditional rule is in force in *this* module | `AsmCapsConfig`, via the factory argument |

A rule whose capability is unset is listed at `Off` rather than hidden, because "rule present, capability unset" and "no rule" produce identical colourings and completely different fixes.

`AsmCapsConfig` reaches the driver through `RegisterAllocationOptions`. The free driver leaves it defaulted, so a standalone run has every capability unset — which is why the opt-tool overrides in section 2.1 are part of the framework rather than a convenience.

### 14.4. Where each kind takes effect

Each kind is honoured and checked at the sites below, and nowhere else. `limitsOverlap` has two of each, because the sources it reads late are widened while the ones it names in place are tied:

| Fill in | Honoured by | Checked by |
|---|---|---|
| `forbidsBase` | `Greedy::reachableAt()` | the per-value loop in `verifyAllocation` |
| `addRelations` | `OffsetUnion` in `Greedy::buildBlocks()` | the `tupleRuns()` / `affinitySets()` loops in `verifyAllocation` |
| `clobbersEarly` | `PhysRegMatrix::available()`, via widened ranges | the overlap check inside the per-value loop |
| `limitsOverlap` | `PhysRegMatrix::available()`, via widened ranges, and `OffsetUnion` for its ties | the overlap check inside the per-value loop, and the `affinitySets()` loop |
| `pinToProducer` | `AllocationConstraints::build()` → `isPinned()` | the pin check in `verifyAllocation`, and `Greedy::pinReasonOf()` |
| `baseCost` | `Greedy::pickBase()` | **nothing** — paying a price is legal |
| `addPreferences` | `Greedy::foldPairs()` and `Greedy::pickBase()` | **nothing** — an unmet wish is legal |

```mermaid
flowchart TD
    tu["per-arch rules TU"] -->|"static registrar"| reg["AllocationRulesRegistry"]
    caps["AsmCapsConfig"] --> reg
    triple["ISA triple"] --> reg
    reg --> table["AllocationRules<br/>borrowed by AllocationContext"]

    table -->|"forbidsBase"| place["Greedy::reachableAt"]
    table -->|"baseCost"| pick["Greedy::pickBase"]
    table -->|"addPreferences"| pref["Greedy::foldPairs"] --> pick
    table -->|"addRelations"| cons["AllocationConstraints::build"] --> offs["OffsetUnion"]
    table -->|"pinToProducer"| cons
    table -->|"clobbersEarly"| adj["applyRuleWidening"] --> mat["PhysRegMatrix::available"]
    table -->|"limitsOverlap: read late"| adj
    table -->|"limitsOverlap: in place"| cons

    place --> ver{"verifyAllocation"}
    offs --> ver
    mat --> ver
    pick -.->|"never verified"| ver
    ver -->|fail| refuse["refuse, name the rule"]
    ver -->|ok| apply["destroyAttachedSSA"]

    table -->|"any status"| audit["auditRules<br/>against the producer's colouring"]
```

The dotted edge into the verifier is the whole difference between hard and soft: a price or a wish reaches the colouring but never the verifier. `auditRules` ignores status — its question is whether the *input* already breaks a rule. The widened ranges `applyRuleWidening` makes are read once more outside the colouring: they set the floor the report's pressure lines measure against a wave more, and the peak `occupancy=best` searches up to (section 12.1, section 12.2), since no colouring under the rules goes below them. Honouring of the soft kinds is documented with greedy, because those sites are inside that policy; `legacy` still cannot violate the hard ones, because the verifier is the enforcement point.

**A pairing rule has two chances and needs neither.** `foldPairs` is the strong one: it puts both values in one block so they share by construction. It only applies when the rule would accept a single register for the pair, which the allocator discovers by asking `satisfiedBy(k, k)` — so a rule wanting its pair merely *near*, or *apart*, declines automatically and nothing in the allocator has to know what any rule means. Whatever is not folded is still scored in `pickBase`. And because folding asks placement for one long run where two shorter ones would have fitted, a refusal is retried with folding off: a soft rule may improve a colouring, never prevent one.

**`forbidsBase` sees no instruction, on purpose.** Placement is decided per *block* of tied values, and a value in that block may be used by many instructions. A placement rule therefore over-constrains: an alignment rule applies to every block of that class and width, not only to the operands that motivate it. LLVM takes the same trade, putting SGPR pair alignment on the register class. Passing a `StinkyInstruction` would honour one use and ignore the rest.

`reachableAt()` is the single funnel every candidate base passes through — placement, eviction, and hint-following all reach it — so one call subjects all three to the rule. `checkFeasible()` also consults it, so a block that can never be placed names the rule instead of exhausting every base.

**`addRelations` goes through `build()`.** The architecture contributes through `AllocationConstraints::build()`, which calls every Active rule with its own private vectors just before returning. `tupleRuns()` and `affinitySets()` stay the only vocabulary, and the object stays immutable once built. `addRelations` holds only equalities. A disequality — "these two must differ" — is what `clobbersEarly` is for, or `limitsOverlap` for chosen sources. `OffsetUnion::relate()` already reports a contradiction, so a rule that conflicts with an operand's own requirement produces a named error. The ties `limitsOverlap` names reach the same vectors there, one `AffinitySet` per pair of units.

**`pinToProducer` also goes through `build()`.** It sets `isPinned()` on the values it names, so `hintFor()` is a requirement. Live-ins already used that bit; a rule pin is the same obligation for a defined value. `Greedy::pinReasonOf()` reads the reason (`"a function live-in"` or the rule name) and places those blocks first at their hint, even under `greedy-compact`. The verifier checks the assignment against the hint and names the reason. A value with no recorded register is skipped rather than pinned into a hole.

**`clobbersEarly` widens ranges.** A source dying at instruction `I` ends at `I`'s `d` point and a normal destination starts at the same `d` point, so half-open ranges make them touch without overlapping — which is what lets `v40 = wmma(..., v40)` reuse a register. Starting an early-clobber destination at `I`'s `u` point instead makes them genuinely overlap:

| | normal def | early-clobber def |
|---|---|---|
| destination | `[useSlot+1, …)` | `[useSlot, …)` |
| source dying at `I` | `[…, useSlot+1)` | `[…, useSlot+1)` |
| `LiveRange::overlaps` | false — may share | **true** — may not share |

The only newly-conflicting values are those dying at `I`. That is the definition of early clobber.

Two sets of ranges, on purpose. `applyRuleWidening` derives a second set beside the pure one; the allocator, the scope, and the verifier read the widened ranges, while the shadow report reads the pure ones for the peaks it names. Widening raises peak pressure, and the report presents that as the program's pressure floor, so a rule-adjusted peak would report a floor the program does not have; only how far a loop is from a wave more is measured on the widened ranges, since no colouring goes below them (section 12.1). `SSALiveIntervals::widened` takes value/slot pairs and knows nothing about rules. Widening is monotone — a value already live at its override slot is untouched — and an earlier start reaches back from the definition's segment, the first to start after the slot, which need not be the first in slot order when a block that reads the value is laid out before the one that defines it. A `liveAt` slot past the function is ignored.

This is a modelling shortcut with a stated expiry. Widening asserts something false about liveness (the destination is not readable at the `u` point) in order to get the right answer about interference, and it works only because range overlap *is* the interference model. If a real conflict relation ever appears, early clobber belongs there and this widening should be deleted. A required tie that contradicts early clobber is a rule-authoring error: `addRelations` demands they share while `clobbersEarly` demands they do not, and the colouring is refused.

**`limitsOverlap` widens a source instead.** Early clobber cannot single out one source: every source dying at `I` ends at the same point, so a destination starting earlier overlaps them all. A source `limitsOverlap` reads late is made live at `I`'s `d` point instead, through the `liveAt` pairs of `SSALiveIntervals::widened`, which conflicts it with every destination `I` writes there and with nothing else, since a value live across `I` already overlapped it at the `u` point. A source the rule names as written over in place is left alone and tied to its destination unit instead, which is how a WMMA's C may be all of D but no part of it. The widening goes into the same second set of ranges, and the ties into `affinitySets()`.

**`baseCost` is consulted in one place**, `Greedy::pickBase()`, shared by placement and eviction. [The greedy allocator](register-allocation-GreedyAllocator.md) section 5.1 is that site. A hint still wins outright when it is available and hints are on. Costs from several Active rules simply sum.

### 14.5. Example rows

Arch-specific code lives with the subsystem it belongs to, not in `src/pipeline/backend/` — that directory is pipeline composition. A rule table sits under the RA subsystem, in `target/` beside `allocators/`.

#### `SmemSelfOverlapUnderXnackReplay` — interference, `Active` under XNACK replay

A multi-DWORD scalar memory access can return some DWORDs and XNACK on others. Replay re-reads the address, so an access whose destination covers its own address register has nothing left to replay from, and an `s_wait_xcnt` cannot repair it — only a different register allocation can. The hazard pass reports that after the fact; this rule prevents the allocator introducing it.

**Why `clobbersEarly` and not `forbidsBase`.** The hardware fact is about *when* the access reads versus writes; that the destination and the address must differ is derived from it. Expressed as a placement rule it would have to reason about pairs of values, which `forbidsBase` cannot see.

Gated on `enableXnackReplay`, because the same chip can be built either way. With the capability unset the rule is listed at `Off`.

The predicate is duplicated: the hazard pass uses its own family test, the rule uses `smemCanPartiallyComplete`. They must agree on which instructions are at risk; nothing enforces that. Sharing one predicate would mean putting it in `StinkyAsmIR.hpp`. A single DWORD returns all or nothing and is not in the family.

It went through `Audit` first and the audit was silent: TensileLite copies the address to a temp when `EnableXnackReplay` is set, so activating it refuses nothing that used to colour. What it prevents is `greedy-compact` reusing a dead address for the destination:

```
s[4:5] = s_load_b64(s[0:1], 0)   →   s[0:1] = s_load_b64(s[0:1], 0)
```

With the rule Active the destination is pushed clear. `tests/filecheck/allocation_rule_smem_self_overlap.stir` asserts the shipped configuration.

#### `ScalarTupleAlignment` — placement, `Active` always

An SGPR tuple must start on an index its width is aligned to: a pair even, a quad or wider on a multiple of four, a single anywhere. Width 8 is still 4-aligned, not 8-aligned: `s[12:19]` is legal. The assembler rejects anything else with `invalid register alignment`.

Ungated: it is a property of the instruction encoding, true of every module of that chip. No Audit stage is worth running — the producer's registers assemble today.

`forbidsBase`, and this is the shape the framework was designed around: a fact about which indexes are legal, no instruction, every scalar tuple. `greedy-compact` packs against the lowest free index; a pinned live-in at `s0` would otherwise land a pair on `s[1:2]`. `tests/filecheck/allocation_rule_scalar_alignment.stir` pins the fixed colouring.

The rule constrains a *block's* base. A block wider than any single operand — overlapping tuple runs — could still place an interior operand oddly. Section 14.7 records that; the common case of one operand per block is exact.

#### `VectorTupleAlignment` — placement, `Active` always

A VGPR tuple must start on an even index at every width above one; a single VGPR sits anywhere. The assembler rejects anything else with `vgpr tuples must be 64 bit aligned`.

This is a *different* requirement from the scalar one, which is why it is a separate row rather than another arm of `ScalarTupleAlignment`. Scalars align to their width, vectors to a flat 64 bits, so `v[2:5]` is legal where `s[2:5]` is not, and `ds_load_b96 v[2:4]` is legal at a width the scalar rule would round up to four. Neither predicate can answer for the other.

Ungated, for the same reason as its scalar sibling: it is a property of the instruction encoding. It also wants no Audit stage — the producer's own VGPR tuples assemble today.

The row was added after enabling VGPR lifting, and its absence is worth remembering as a category of bug rather than a one-off. `Gfx1250Backend` lifted SGPRs alone for as long as this table had only scalar rows, so every allocated multi-DWORD range was covered by the one rule that existed. Widening the lift scope to `RegType::V` moved allocation into a class the table said nothing about, and because the verifier reads the same table as the allocator, both agreed there was nothing to check and a `v[3:10]` WMMA destination reached the assembler. See `st_register_allocation.md`, "Multi-DWORD VGPR ranges were placed at odd bases". `tests/filecheck/allocation_rule_vector_alignment.stir` pins the fixed colouring.

#### `MatrixDestinationOverlap` — overlap, `Active` always

LLVM's `VOP3PInstructions.td` states it: "Matrices A and B cannot overlap with D. C cannot partially overlap with D, but it is OK for them to be the same." A matrix instruction reads its sources over several passes while it writes D, so a register both name could be read after it was written. LLVM keeps it with `@earlyclobber $vdst`, and ties D to C (`$vdst = $src2`) where C dies at the instruction.

**Why `limitsOverlap` and not `clobbersEarly`.** An early clobber of every source would keep C off D too, and so forbid the in-place accumulation every chain runs on. The rule reads every VGPR source but C late: A, B, the scales of a `v_wmma_scale`, and the index of a `v_swmmac`. C may be all of D, unit for unit, or none of it, and the allocator can only be told one of the two, so the producer chooses: a C it wrote D over is tied to D unit by unit, and any other C is read late like A and B. A `v_swmmac` leaves nothing to choose, since its destination is read-write and the lift already ties the value it reads there to the one it writes. Its src2 is the index, so the accumulator operand is found the same way for `WmmaAccumulatorReuse`, which no longer asks a `v_swmmac` destination to share the index register.

Ungated: it is true of every gfx1250 module. It ships `Active` because the producer's colouring keeps it: in the five gfx1250 `maf` kernels, every WMMA whose C is a register writes D over it, and none writes D over A or B. What it prevents is what colourings without `ProducerPinMatrix` did before it: 13 of the 125 configurations of [live-range splitting](register-allocation-live-range-splitting.md), section 3.10, all of them without the pin, wrote a destination over A or B 132 times and part way over C 31 times. No colouring with the pin, or under a kernel's defaults, did either.

What it changes, measured through TensileLite. Under a kernel's defaults, the 33 gfx1250 perf YAMLs build as they did, each kernel coloured on its first attempt; the widening lengthens A's and B's ranges by one point, which moves some other values, and five of the 32 kernels end 4 to 8 VGPRs lower, at the same occupancy. Of the 125 `maf` configurations, only those without the pin change outcome, and only for the better: the ties keep their accumulator chains whole, so three that needed splitting and six that needed a bank choice colour without, and none of the 66,688 WMMAs they build writes D over a source. The five kernels it moved under the defaults, and every configuration without the pin whose outcome it changed, validate on the GPU over 1024 elements.

While it is Active, `WmmaAccumulatorReuse` adds nothing: an in-place pair is tied, and any other C is kept off D. `tests/filecheck/allocation_rule_matrix_destination_overlap_test.stir` is the end-to-end check, and its comment shows the colouring it prevents; `allocation_rule_matrix_overlap_variants_test.stir` does the same for a `v_swmmac`, a `v_wmma_scale` accumulating in place, and a WMMA whose producer put D apart from C.

#### `ProducerPinMatrix` — pin, `Active`

VGPR operands of a matrix instruction keep the registers the producer assigned. Compaction otherwise packs dest and sources, which changes the packed `s_set_vgpr_msb` word those instructions need.

**Why `pinToProducer` and not a preference.** "This value sits *here*" is an absolute producer index. `forbidsBase` can only veto some bases, `addRelations` can only relate two values, and a preference can only rank legal ones. The pin goes through `AllocationConstraints::isPinned()`, so a compacting run places the block at its hint first — the same path a function live-in already takes — rather than scoring a wish it may leave unmet.

The family is `isMatrixInstruction`: dest and every VGPR source, including slotless scale fields. A vector add in the same function is free to pack. Pinning dest and C at different indexes fights `WmmaAccumulatorReuse`; the pin is hard, so reuse goes unmet.

It ships `Active`. A hard rule the input already violates would turn those kernels silently uncoloured; the producer's own colouring is tautological for a pin, because that colouring *is* the producer registers. `tests/filecheck/allocation_rule_producer_pin_matrix_test.stir` is the end-to-end check.

Its role is `Pin`: `matrix=pin`, the tool's default, leaves it as shipped; `shape` and `accumulators` turn it off; `auto`, a kernel's default, turns it off and leaves it on for the fallback.

This is not `AllocationScope::pinRegisters`. HeldRange withholds a physical register for the whole function; this pins a *value* to its hint, and the register is free again when the value dies.

#### `ProducerShapeMatrix` — offset, `Off`

Matrix operand values the producer put on one register tuple share one tuple, wherever it goes. After lifting, every WMMA destination and every load is a value of its own, so an accumulator chain and a rotating A or B tile arrive as runs of unrelated blocks. In a kernel that fills the register file, those fall apart into hundreds of short blocks that no placement order fits back together: without `ProducerPinMatrix`, every compacting order refuses the MXF8 TN MAF loop-model kernel. The pin avoids that by fixing each block at its producer register. This rule keeps the grouping and gives up only the position, so compaction, or a placement that chooses banks, can move a whole chain or tile.

**Why `addRelations`.** A group spans instructions — a load and the WMMAs that read it, every link of a chain — and `addPreferences` sees one instruction at a time. `addRelations` sees the function, and appends one `AffinitySet` per unit of each producer tuple, keyed on the tuple's base and width as well as the unit. Keying on the register alone joins two tuple shapes that overlap in the producer's numbering: a tail loop reading B at `v[858:873]` next to a main loop reading it at `v[860:875]` chains every tile the two touch into one block.

The family is `isMatrixInstruction`, dest and every source with an MSB slot; slotless scale fields stay with the `unbankable` policy. The members of a set all sat on one register in the producer's colouring, which is legal, so a set is always satisfiable and the audit is silent by construction. `ProducerPinMatrix` implies the rule, and with the pin in force it adds nothing, so it ships `Off`. Its role is `Shape`: `matrix=shape` turns it on and the pin off, `matrix=accumulators` turns it on with `ProducerPinAccumulator`, and `matrix=auto` tries it before the pin. Every in-place accumulator chain becomes one set, so `WmmaAccumulatorReuse` adds nothing on top. `tests/filecheck/allocation_rule_producer_shape_matrix_test.stir` is the end-to-end check, and `tests/filecheck/allocation_matrix_policy_test.stir` reaches the same registers through `matrix=auto`.

#### `ProducerPinAccumulator` — pin, `Off`

The accumulator fields of a matrix instruction, dst and the src2 it adds into, keep the registers the producer assigned; A and B do not. A `v_swmmac` reads and writes its destination, which is its accumulator, and its src2 is the sparse index, which moves as A and B do (`matrixAccumulatorSource`, the same field `WmmaAccumulatorReuse` pairs). The accumulators are most of a GEMM's VGPRs and every register the epilogue reads, so pinning them keeps the epilogue as the producer laid it out while the operands are free to move.

It is meant to run with `ProducerShapeMatrix`, which keeps each A and B tile together as it moves. Its role is `PinAccumulator`, and `matrix=accumulators` turns the two on together and the pin off. On its own it leaves those tiles to fall apart into one block per load, which refuses a crowded kernel just as dropping the pin does. It ships `Off` for the same reason as `ProducerShapeMatrix`. `tests/filecheck/allocation_rule_producer_pin_accumulator_test.stir` is the end-to-end check.

### 14.6. Diagnostics

| Surface | What it gains |
|---|---|
| uncoloured reasons | `rule <Name>: <description>` |
| shadow report | `rule[<Name>=<status>]` per rule, plus `pref[<Name>=<status> met/offered unmet B blocked M missed]` for a pairing rule |
| audit remarks | one per producer violation |
| `AllocationRules::toString()` | per rule: name, kind, status, description |

The `pref[...]` breakdown splits the unmet pairings into two kinds, because the bare ratio does not say whether the remaining ones were ever available. **Blocked** means a third value held the register in both directions, so the wish was impossible. **Missed** means a register was free and placement simply did not take it, which is an ordering problem and therefore the part worth working on.

### 14.7. What the seven functions cannot say

- **Pairwise facts as a hard rule.** A rule relating two *different* instructions' operands — which is what a hazard pass's group rules are — is not one instruction's timing, so `clobbersEarly` cannot express it. `addPreferences` relates two values but only as a wish, and only within one instruction. Real pairwise *exclusion* needs two-phase placement, because a partner may be unplaced when the pair needs checking.
- **Pairings across instructions.** `addPreferences` is handed one instruction with its operands resolved, so a wish spanning two of them has no hook.
- **Reuse cost.** Giving a dead value's register to an unrelated value creates a false dependency that a wait or delay must cover. The cost depends on who held the register before and when they died, not on the index, so `baseCost` cannot carry it.
- **The cost of moving up.** Neither `baseCost` nor a preference's `benefit` has a term for distance, so a satisfied wish beats a lower base by any margin. On a chip where occupancy moves in granule steps that trade can be a bad one, and nothing currently prices it. `pinToProducer` freezes the producer index instead of pricing the move.
- **Whole-colouring preferences.** Stream-level VGPR-MSB churn is the example: `s_set_vgpr_msb` is emitted only when the required word *changes* between instructions, so the true cost is a function of the whole stream rather than of where one block sits. `ProducerPinMatrix` freezes the producer's layout on matrix instructions, which can preserve a word the producer already had. The inter-instruction half now has a hook outside the table: a `BankCostModel` in the `AllocationContext` prices a whole assignment of banks, and the greedy engine plans against it under `quadrant=plan` (section 12.2). It is still not a rule: nothing verifies it, and it chooses only the bank of each block used in a loop, not its position.
- **Placement below a block.** A rule constrains a block's base, and a block is a union of tied values, so two overlapping tuple runs can form a block wider than either operand — an operand at an odd offset inside an aligned block is still misaligned. The verifier and the audit approximate blocks for the same reason: they reconstruct runs from `tupleRuns()` rather than running `OffsetUnion`. Exact for tuples and singletons, conservative otherwise.
