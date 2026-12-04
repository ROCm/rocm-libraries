# Live-range splitting for StinkyTofu

Live-range splitting cuts a value's live range into pieces joined by copies, so each piece may take its own register. StinkyTofu uses it to rescue a colouring the allocators refuse: `RegisterAllocationPass` inserts the copies, lifts the program to SSA again, and colours again.

**Status**

- Built: split advice, merge splits and local splits, under `split=report`, `split=merges` and `split=all`, bounded by `splitRounds=`, `splitCopies=` and `splitLoopCopies=` (section 3).
- Designed, not built: region and use splits, and splitting at a near miss (section 4). Choosing among colourings at a near miss is built, as `occupancy=best`.
- Default: `split=all` in a kernel's configuration, which TensileLite and the pipeline read, and `split=off` in `stinkytofu-opt`. Splitting starts only at a refusal, so a kernel that colours is unchanged.
- Used with: `quadrant=auto` (on by default in a kernel's configuration), which tries other VGPR banks before anything is split, and `classes=auto` (opt-in), which keeps the SGPR colouring when nothing rescues the VGPRs (section 2.1).

**Contents**

1. Overview: the problem, the mechanism, where it runs.
2. Configuration and quick usage: the keys, examples, and how to read the output.
3. Current implementation: what is built, kept current as steps land.
4. Proposals and next steps: the kinds not built yet, and what splitting cannot do.
5. References.

## 1. Overview

### 1.1. The problem: ties cost registers

SSA values that each take one register always fit in `peak` registers, the number live at the busiest point, when they are coloured in dominance order. Ties take that guarantee away:

| Tie | Example | Why it costs registers |
| --- | --- | --- |
| a merge and its inputs share one register (a web) | a loop-carried value and the value it starts from | the register is held from the input's definition through the whole loop |
| a tuple needs consecutive registers at an aligned base | an 8-wide WMMA operand | free registers may exist, but no aligned run of them |
| an operand needs a ceiling, or keeps the producer's register | a WMMA scale operand under `v256`; a pinned matrix operand | the value may only use a small part of the file |

With ties, a colouring may need more than `peak` registers, or none may exist. The greedy then refuses the function; it never inserts code itself.

The smallest case has two registers, `r0` and `r1`. `A` is fixed in `r0` and `B` in `r1`:

```text
entry:
  x = ...              ; x is live to the end of entry
  B = ...              ; B holds r1 while x is live
  ... = B
loop:                  ; m = merge(x from entry, x' from loop)
  A = ...              ; A holds r0 while m is live
  ... = A
  x' = m + 1
```

- `peak` is 2: two registers are enough at every point.
- The web `{x, m, x'}` needs one register for its whole life. `r1` is taken in `entry` and `r0` in `loop`, so no colouring exists.

### 1.2. The fix: an identity copy, then a fresh lift

A copy at the end of `entry`, after `B` has died, cuts `x` off the web:

```text
entry:
  r0 = ...             ; x
  r1 = ...             ; B
  ... = r1
  r1 = v_mov r0        ; the split copy c: the merge's input is now c, not x
loop:                  ; m = merge(c, x'), in r1
  r0 = ...             ; A
  ... = r0
  r1 = r1 + 1          ; x'
```

- **The copy changes nothing when inserted.** In the producer's numbering `x` already sits in its register, say `vR`, so the copy is `v_mov_b32 vR, vR`.
- **The fresh lift cuts the range.** Lifting again gives the copy its own SSA value. `x` is live up to the copy and `c` from it, so they no longer need one register, and `c`, not `x`, is the merge's input.
- **Nothing downstream changes.** Allocation, verification and SSA destruction run as always. Destruction's rule that a merge and its inputs share one register still holds, so no parallel copies or edge splitting are needed.
- **A copy the colouring did not need disappears.** If `x` and `c` get one register, the copy is `v_mov vR, vR` again and is erased.
- **Correctness does not depend on the plan.** The edited program computes what the original does wherever the copy runs with every lane enabled, and its colouring is verified like any other.

### 1.3. Where it runs

```mermaid
flowchart LR
    Lift["LiftAsmRegistersToSSAPass"] --> Colour["RegisterAllocationPass: colour,<br/>each bank choice, placement<br/>and allocator in turn"]
    Colour -->|"coloured"| Apply["apply: destroy SSA, sync symbols"]
    Colour -->|"refused"| Mode{"split="}
    Mode -->|"off"| Refused["refusal stands:<br/>producer's registers kept"]
    Mode -->|"report"| Advice["SplitAdvice remarks"] --> Refused
    Mode -->|"merges or all"| Rounds["rounds: plan, copy,<br/>lift again, colour again"]
    Rounds -->|"a round colours"| Apply
    Rounds -->|"nothing left to try"| Restore["every copy erased"] --> Refused
    Refused -.->|"classes=auto"| Scalars["SGPRs coloured alone,<br/>VGPRs as the producer wrote them"]
```

- Splitting acts only when every attempt refuses: every allocator in the chain, under every matrix placement and, with `quadrant=auto`, every bank choice. A kernel that colours is the same under every `split=` value.
- Allocators still never edit IR. A refusing greedy run says what stopped it (`SplitAdvice`); the pass plans the copies, edits, lifts and colours again.
- Under `classes=auto`, a refusal that splitting does not rescue still gets its SGPRs coloured alone, and the VGPRs keep the producer's registers ([register allocation](register-allocation.md), section 12.2). Under TensileLite's mode 3 that keeps a kernel whose producer needs more SGPRs than the chip has.

### 1.4. Why it works this way

| In StinkyTofu | So splitting |
| --- | --- |
| values are lifted from the producer's registers, one per DWORD unit | uses an identity copy in the producer's numbering, a no-op until coloured |
| an allocator gets a const `AllocationContext`, and only destruction writes registers | is planned by the pass, from the allocator's advice |
| `SSASlotIndexes` are dense, two per instruction | edits the physical program and lifts again, rather than inserting during allocation |
| destruction requires a merge and its inputs on one register | moves a merge's input onto a copy, rather than recolouring the merge |
| allocation runs after scheduling and wait insertion (`StinkyWaitCntInsertionPass`) | keeps copies out of loop bodies unless `split=all` asks, and copies only values that have arrived |
| `TieExecMaskedWritesPass` has already tied writes under a narrowed EXEC | never puts a copy where EXEC may be narrowed |
| gfx1250 selects VGPR banks with `s_set_vgpr_msb` | may cost a setter when a copy crosses banks (section 4.8) |
| `AsmMovePropagationPass` erases `mov x, x` after allocation | costs nothing in the pipeline for a copy the colouring did not need |
| there is no spilling, and LDS is the only memory a kernel controls | cannot lower `peak` (section 4.10) |

### 1.5. Terms

| Term | Meaning |
| --- | --- |
| piece | one part of a split value's live range; it may take its own register |
| split copy | the `v_mov_b32` or `s_mov_b32` joining two pieces, marked `SplitCopyData` |
| web | a merge, its inputs, and whatever is tied to them, placed as one block |
| block | what the greedy places as one: a value, a tuple, or a web |
| base | the first register a block could take |
| blocker | a value holding a register a refused block needs |
| meeting | where a blocker and the member of the refused block it holds a register from are both live |
| advice | what a refusing greedy run says stopped it (`SplitAdvice`) |
| plan | the one split proposed for one refusal (`SplitPlan`) |
| round | insert copies, lift again, colour again |
| cold predecessor | a predecessor of a merge's block that is in no loop body |
| near miss | a colouring that runs fewer waves than its VGPR `peak` allows |
| complement | the part of a split range left where it was; LDS could hold it (section 4.6) |

## 2. Configuration and quick usage

### 2.1. Keys

The keys are `split=` (`off`, `report`, `merges`, `all`: `all` in a kernel, `off` in the tool), `splitRounds=`, `splitCopies=` and `splitLoopCopies=`, which belong to the register allocation configuration; [register allocation](register-allocation.md), section 12.2, lists them with every other key and both dialects' defaults. They mean the same in TensileLite's `StinkyTofuRegisterAllocation` and `stinkytofu-opt`'s `--RegisterAllocationPass=`.

- `merges` and `all` edit only an applied run (mode 2 or 3 in TensileLite, `apply` or `force` in the tool) without `regionEnd`. Anywhere else they report, as `report` does.
- Under `split=all` a split's copies may run on every trip of a loop, and `splitLoopCopies` bounds how many a colouring may keep there. It is the setting for colouring as many kernels as possible; time what it rescues.
- `split=loops` is kept for the next step and rejected today: "'split=loops' is designed but not built yet; split=report says what it would do".
- The canonical spelling drops a kernel's defaults: `"3,split=all"` is `"3"`, `"3,split=off"` stays as it is, and `splitRounds=16` is never written out.
- A round costs a lift and a colouring of every attempt, about a second on a gfx1250 `maf` kernel for each, so a kernel splitting cannot rescue takes up to `splitRounds` of them before it gives up.

Keys that work with splitting ([register allocation](register-allocation.md), section 12.2). A kernel's configuration has the first by default:

| Key | What it adds | With splitting |
| --- | --- | --- |
| `quadrant=auto` | colours as `quadrant=any` does and, when every placement and allocator refuses, tries `prefer` and then `plan` | the banks are tried before anything is split, and again in every round |
| `classes=auto` | when both classes are refused, colours the SGPRs alone and leaves the VGPRs as the producer wrote them | after the rounds give up |
| `occupancy=best` | at a near miss, keeps whichever of the chain and the bank choices runs the most waves | on the colouring a round makes, as on any other |

### 2.2. TensileLite

```yaml
GlobalParameters:
  StinkyTofuEnableRemarks: True        # print the allocation and split remarks
BenchmarkProblems:
  ...
      ForkParameters:
        - StinkyTofuRegisterAllocation: ["3,split=report"]
```

1. To see what splitting would do before anything is edited, run `split=report`. It says whether `split=merges` or `split=all` could help: a ready merge split, or a local split it plans in full.
2. A kernel is rescued by default: `"3"` reads as `"3,classes=vs,matrix=auto,quadrant=auto,split=all"`. At a refusal the greedy tries other VGPR banks before anything is split, and splitting goes on from there. Together they colour all but one of the measured configurations (section 3.10), and adding `classes=auto` still compacts the SGPRs when nothing rescues the VGPRs. When the rounds run out, `split:` says so, and higher bounds may get further: `"3,splitRounds=64,splitCopies=8192"`.
3. Add `occupancy=best` to keep, at a near miss, the colouring that runs the most waves: `"3,occupancy=best"`.
4. To colour without the rescues, spell them out: `"3,matrix=pin,quadrant=any,split=off"`. That is how a kernel coloured before they were its defaults, except that `unbankable=auto` now tries `hold` before `allocate`, and the old order has no spelling.
5. Validate what splitting rescued, and time it against what the producer's registers or another configuration give.
6. Compare settings with one Tensile run each. A kernel name records only the mode, so configurations that differ only in their allocation keys are one kernel to Tensile, and the first one wins.

### 2.3. stinkytofu-opt

```bash
stinkytofu-opt --arch gfx1250 kernel.stir \
    --LiftAsmRegistersToSSAPass=classes=v \
    --RegisterAllocationPass=allocator=greedy-compact,classes=v,quadrant=auto,split=all,apply,report \
    --remarks --print-output
```

The tool's mode defaults to `shadow`, so `split=merges` and `split=all` need `apply` or `force` to edit. `report` prints the allocation report with its `split[...]` field.

### 2.4. Reading the output

**`split=report` on a refusal that a merge split reaches** (`tests/filecheck/allocation_split_report_test.stir`):

```text
missed: RegisterAllocation: @allocation_split_report: no v register at or below index 255 is free for %N, which its operands cannot address past (...)
analysis: RegisterAllocation: @allocation_split_report: split advice for %N (1 unit, capped at v255): merge split of v254 at the end of ^entry, 1 copy, cost 1
analysis: RegisterAllocation: @allocation_split_report: split advice: merge 1 (1 ready), region 0, local 0 (0 ready), use 0, none 0
```

**`split=merges` on the same function** (`tests/filecheck/allocation_split_merge_test.stir`):

```text
remark: RegisterAllocation: @allocation_split_merge: split in round 1: %N (1 unit, capped at v255): merge split of v254 at the end of ^entry, 1 copy, cost 1; kept 1
remark: RegisterAllocation: @allocation_split_merge: coloured N value(s) with greedy-compact, after 1 round(s) of splitting
```

The allocation report gains:

```text
split[rounds=1 copies=1 kept=1 merge=1]
  round 1: %N (1 unit, capped at v255): merge split of v254 at the end of ^entry, 1 copy, cost 1; kept 1
```

**A real kernel under `split=report`.** The gfx1250 `f8_tn_maf.yaml` kernel, under `2,classes=v,noRule=ProducerPinMatrix,allocator=greedy-compact,split=report`, prints the following. A TensileLite kernel prints an empty function name, `@:`.

```text
missed: RegisterAllocation: @: no v register is free for %704 and the 7 register(s) tied to it (509 legal base(s) before occupancy); splitting is up to split=, and spilling is not implemented; ...
analysis: RegisterAllocation: @: split advice for %704 (8 units): local split of v32:39 in ^label_InitCIterWmma_target_0, 8 copies, cost 80; local splits are made under split=all; a merge split of v40:47 at the end of ^label_skipCBPreSignal_<id> is refused: ^label_skipCBPreSignal_<id> is in a loop, so the copies would run on every trip
analysis: RegisterAllocation: @: split advice: merge 0 (0 ready), region 0, local 1 (0 ready), use 0, none 0; 1 with a merge split a rule refuses
```

**A real kernel `split=all` rescues.** The gfx1250 `mxf8_tn_maf.yaml` kernel under `3,classes=vs,allocator=greedy,split=all`. Two SGPRs are split before the main loop; the first split's copies were not needed, the second's are kept, and the kernel validates.

```text
missed: RegisterAllocation: @: split in round 1: %4247 (1 unit): local split of s5 in ^label_ClusterAIDBand, 2 copies, cost 2; the colouring needed none of its copies, so they were erased
remark: RegisterAllocation: @: split in round 2: %4246 (1 unit): local split of s7 in ^label_ClusterAIDBand, 2 copies, cost 2; kept 2
remark: RegisterAllocation: @: coloured 43813 value(s) with greedy, after 2 round(s) of splitting
```

The report then has `split[rounds=2 copies=4 kept=2 merge=0 local=2]`.

What each line says:

| Line | Meaning | Next step |
| --- | --- | --- |
| `split advice for <subject>: merge split of <registers> at the end of ^<block>, <n> copies, cost <c>` | a merge split reaches this refusal, and every rule allows it ("ready") | try `split=merges` |
| the same, followed by `; <reason>` | only a merge split reaches it, and a rule refuses it (section 3.4) | when the rule is the loop one, `split=all` allows it; otherwise out of reach today |
| `<subject>: local split of <registers> in ^<block>, <n> copies, cost <c>; local splits are made under split=all` | a local split reaches it, and its copies can be placed; a cost of 10 or more per copy means they run in a loop | try `split=all` |
| `<subject>: local split in ^<block>, about <n> copies, cost <c>; <reason>` | a local split would reach it, but its copies cannot be placed (section 3.4) | change the configuration |
| `<subject>: <kind> split in ^<block>, about <n> copies, cost <c>; <kind> splits are not built yet` | a region or use split would reach it | see section 4; change the configuration meanwhile |
| any of these, followed by `; a merge split of ... is refused: <reason>` | a merge split reaches it too, but a rule refuses it | as above |
| `<subject>: no split, because <reason>` | no kind of split reaches it | change the configuration |
| `split advice: merge M (R ready), region .., local L (R ready), use .., none ..` | the count by kind over the refusals, ending with `; <n> with a merge split a rule refuses` when any are | add it up over a corpus |
| `split advice: no refusal named a block it could not place, so no split is planned` | the refusals wrote no advice, so nothing is planned. A request refused before any colouring, such as one naming a rule that does not exist, gives no split remark at all | read the refusal |
| `split in round <r>: <plan>; kept <k>` | a split the colouring kept | validate and time the kernel |
| `split in round <r>: <plan>; the colouring needed none of its copies, so they were erased` | the copies changed the order the greedy placed the values in, and the colouring that followed needs none of them | validate and time the kernel |
| `split in round <r>: <plan>; undone, since no round coloured the function` | the rounds gave up and the copy is gone, also when `classes=auto` then colours the SGPRs alone | read the refusal's `split:` line |
| `split: tried <r> round(s) and <n> copies, then <why>; the copies are removed` | splitting ran and nothing coloured; the program is as it was given | change the configuration, or add `classes=auto` |
| `the colouring would keep <k> split copies in loop bodies, more than splitLoopCopies=<n>` | a round's colouring was refused for the copies it keeps in loops, and nothing more was planned | raise `splitLoopCopies=` if the copies are worth their cost |
| `refused under every bank choice quadrant=auto tries`, then a `quadrant=<choice>:` line for each | under `quadrant=auto`: every bank choice refused, so splitting starts | read each refusal |
| `coloured <n> value(s) with <allocator>, with quadrant=<choice>, since quadrant=any ... refused` | under `quadrant=auto`: a later bank choice coloured, before anything was split | validate and time the kernel |
| `coloured <n> value(s) with <allocator>, for <w> waves, since <first> ran <v>` | under `occupancy=best`: the first colouring was a near miss, and one that runs more waves was kept | time it against the first |
| `coloured <n> value(s) with <allocator>, SGPRs alone, since colouring both classes was refused` | under `classes=auto`: the VGPRs were refused and splitting did not rescue them, so only the SGPRs moved | validate and time the kernel |
| `did not split <plan>; <why>` | a plan was not made (section 3.6) | read the reason |

The subject names the refused block by its first value and its size, `%704 (8 units)`, with `, capped at v255` when it has a ceiling. That holds whichever phase refused it: the weight orders place a capped block ahead of the queue, while `greedy-compact-freedom` leaves it in the queue, where a refusal reads as pressure.

### 2.5. When a kernel refuses

A kernel's defaults already try every bank choice and split, and colour the SGPRs alone when the VGPRs stay refused. What is left to try depends on the `split:` line of the refusal:

```mermaid
flowchart TD
    Refused["the kernel's VGPRs stay refused<br/>under its defaults"] --> Why{"what does split: say?"}
    Why -->|"no round coloured it"| Bounds["raise splitRounds= and splitCopies="]
    Bounds --> Check["validate and time what colours"]
    Why -->|"nothing is left to split,<br/>or it was made already"| Report["read the advice: which split<br/>each refusal would need"]
    Report --> Peak{"does pressure[loop] say<br/>the peak is over?"}
    Peak -->|"yes"| Program["no colouring fits: lower the peak,<br/>for example with a smaller tile"]
    Peak -->|"no"| Config["change the configuration:<br/>another allocator chain, or matrix=pin"]
```

Section 3.10 has how many of the gfx1250 `maf` configurations each step rescues.

## 3. Current implementation

> Keep this section current. When a step of section 4 lands, move its design here, and update the status, the flows, the planner, the remarks, the code map, the tests and the measurements.

### 3.1. Status

| Step | What | State | Key |
| --- | --- | --- | --- |
| 1 | advice and planning, report only | built | `split=report` |
| 2 | merge splits from cold predecessors, at a refusal | built | `split=merges` |
| 3 | local splits, inside loop bodies too, at a refusal | built | `split=all` |
| 4 | region splits around loops; the near-miss trigger | designed (4.2, 4.3) | `split=loops`, rejected |
| 5 | use splits | designed (4.5) | `split=all` will make them |
| 6 | LDS as the complement | idea (4.6) | none |

### 3.2. The rounds

`colourAndSplit` in `RegisterAllocationPass.cpp` drives the rounds. `colourFunction` runs it and, under `classes=auto`, colours the SGPRs alone when it is refused. That is the one driver behind `RegisterAllocationPass` and `allocateRegisters`, so a kernel and `stinkytofu-opt` behave alike.

```mermaid
flowchart TD
    First["colourOnce: each bank choice, placement<br/>and allocator of the chain"] --> Ok{"coloured?"}
    Ok -->|"yes"| Done["apply the colouring"]
    Ok -->|"no"| Edits{"split=merges or all, an applied run,<br/>and no regionEnd?"}
    Edits -->|"no"| Advise["SplitAdvice remarks,<br/>the refusal stands"]
    Edits -->|"yes"| Take["round r: take the ready plans<br/>that fit what is left of splitCopies"]
    Take --> Any{"any plan taken?"}
    Any -->|"no"| GiveUp
    Any -->|"yes"| Edit["clear the SSA, insert the copies,<br/>lift with the classes it had"]
    Edit --> Again["colourOnce again"]
    Again --> Ok2{"coloured?"}
    Ok2 -->|"yes"| Kept["apply, erase the copies left as v_mov vR, vR,<br/>report split[...]"]
    Ok2 -->|"no, rounds left"| Take
    Ok2 -->|"no, splitRounds spent"| GiveUp["erase every split copy, lift again,<br/>return the first refusal and what was tried"]
    Advise -.->|"classes=auto"| Scalars["colourOnce on the SGPRs alone,<br/>VGPRs as the producer wrote them"]
    GiveUp -.->|"classes=auto"| Scalars
```

1. **Colour once.** `colourOnce` runs the chain as it would without splitting: each bank choice (`quadrant=auto`), each placement (`matrix=auto`, `unbankable=auto`) and each allocator in turn, and under `occupancy=best` it may keep a later colouring that runs more waves ([register allocation](register-allocation.md), section 12.2). Under any `split=` but `off`, every refusing greedy attempt writes `SplitAdvice`, which `colourWith` keeps with the rules it ran under. A colouring drops it all; only once every attempt has refused does `colourOnce` turn each into a `SplitPlan` with `planSplit`, under that attempt's rules. Plans are kept once per subject, the first one unless only a later attempt's can be made (`onePlanPerBlock`). Under `split=off` no allocator is asked what stopped it.
2. **Decide whether to edit.** Only `split=merges` or `split=all` in an applied run without `regionEnd` edits. Otherwise the plans become `SplitAdvice` remarks and the refusal stands. A local split, and a merge split in a loop body, is ready only under `split=all` (`SplitFacts::splitAll`).
3. **Edit.** A round takes every ready plan whose copies fit `splitCopies` and are not ones an earlier plan made (`sameSplit`: the same copies at the same places, the split copies already there passed over), clears the attached SSA, inserts the copies (`insertSplitCopies`), and lifts again as the SSA was lifted: the same classes, and the same `verify` and `allowInferredLiveIns` (`SSAArena::liftSettings`).
4. **Colour again.** While split copies exist, `resolveRules` adds `SplitCopyCoalesce`, a pairing row that asks each copy's destination for its source's register, so a copy the colouring does not need ends as `v_mov vR, vR`. The compacting greedy folds the pair as it folds any pairing one register satisfies, since the copy's two sides are never live at once. A fold that brings back the refusal before the split costs a second colouring without folding, but it is also how a round can colour with no copy kept: scored instead of folded, the copies of the gfx1250 MXF8 TN `maf` kernel under `3,classes=vs,noRule=ProducerPinMatrix,allocator=greedy-compact,split=all,quadrant=auto` keep 32 of 112, against none, and `allocation_split_local_test.stir` keeps its one. A colouring that would keep more than `splitLoopCopies` copies in loop bodies, comparing each copy's two registers, counts as refused (`keptLoopCopiesOver`).
5. **Keep or undo.** A round that colours is applied like any colouring, and after the symbol sync `eraseIdentitySplitCopies` removes the copies left as moves to themselves. When no round colours, `eraseSplitCopies` removes every copy, which gives back the program the pass was handed, and the function is lifted again; when no round inserted one, nothing needs giving back. Once the pass is done, the copies it kept carry no split mark (`clearSplitCopyMarks`), so the passes after it, another allocation included, see ordinary moves. `allocateRegisters` clears them the same way when it returns a colouring.
6. **SGPRs alone.** When all of that is refused and the configuration says `classes=auto`, `colourFunction` lifts the SGPRs alone and colours them with the same chain, with splitting off, as `classes=s` would, and every VGPR keeps the producer's register. The refusal of both classes, with its `split:` line, is still reported, and a split made in a round reads `undone`, as after any refusal.

### 3.3. The advice

`GreedyAllocator` writes `SplitAdvice` through `AllocationContext::splitAdvice` at its two refusals:

- the capped phase: "no v register at or below index 255 is free for ...";
- the pressure refusal: "no v register is free for ...".

A run that folded writes none, since its retry without folding is the refusal returned. An allocator that writes no advice gets no splits.

```cpp
struct SplitAdvice {
    struct Blocker {
        SSAValueID member;    // the refused block's value it meets
        SSAValueID value;     // the value holding the register
        uint32_t index;       // the register
        bool pinned;          // pinned or held, so no split moves it
    };
    struct Base {
        uint32_t base;
        std::vector<Blocker> blockers;
    };
    RegType regClass;
    std::vector<std::pair<SSAValueID, uint32_t>> members;  // the refused block, each at its offset
    uint32_t width = 0;
    std::optional<uint32_t> ceiling;  // the tightest index a member may occupy; set, it is capped
    std::vector<Base> bases;          // every base values only occupy, closest first
};
```

`bases` holds every base the block could reach where values, not rules, are in the way. They are ordered closest first, by these keys in turn:

| Key | Comes first | Why |
| --- | --- | --- |
| a pinned or held value blocks a register there | no | moving the other values frees nothing |
| registers blocked | fewer | fewer units to free |
| values holding them | fewer | fewer values to move |
| program points those values share with the block | fewer | a shorter conflict is easier to split around |
| base | lower | determinism |

For the F8 refusal in section 2.4, `%704` (8 units), every one of the 509 legal bases is occupied, by 118 blocks with none pinned, so the advice lists all 509.

### 3.4. The planner

`planSplit` returns one `SplitPlan` per refusal. It tries the kinds in this order:

```mermaid
flowchart TD
    Advice["SplitAdvice"] --> Bases{"any base that values only occupy?"}
    Bases -->|"no"| None1["none: every base is ruled out"]
    Bases -->|"yes"| Merge{"does copying an input of the<br/>block's web free some base,<br/>and does every rule allow it?"}
    Merge -->|"yes"| MergePlan["merge split, ready; in a loop body<br/>only under split=all, where a<br/>cheaper local split wins"]
    Merge -->|"no"| Local{"a base whose blockers all meet the<br/>block in one block, with copies<br/>that part them and can be placed?"}
    Local -->|"yes, unless capped<br/>without split=all"| LocalPlan["local split, planned in full;<br/>ready under split=all"]
    Local -->|"no"| Capped{"refused under its ceiling?"}
    Capped -->|"yes"| Use["use split: named, not built"]
    Capped -->|"no"| Scan["each base, closest first, until one<br/>a pinned value holds part of"]
    Scan -->|"its blockers all live through<br/>a loop they are defined outside of"| RegionPlan["region split: named, not built"]
    Scan -->|"its blockers all meet the<br/>refused block in one block"| LocalNamed["local split: named,<br/>with why no copy can be placed"]
    Scan -->|"no base qualifies"| Refused{"was a merge split refused by a rule?"}
    Refused -->|"yes"| RefusedMerge["merge split, with the rule's reason"]
    Refused -->|"no"| None2["none: held by a value that cannot move,<br/>or no kind of split reaches it"]
```

A merge split moves the refused block's own input, so it is tried against every base. A ready one outside every loop costs one copy per unit, which no other kind beats, so it is taken at once. One in a loop body, which only `split=all` allows, is taken unless a local split that can be made costs less. A local split is planned next, and a kind that can be made comes before one that is only named: a local split that can be placed wins over a cheaper region split, which is not built. Under `split=report` and `split=merges` it is still planned in full, with its registers and copies, and says `local splits are made under split=all`. A capped refusal names a use split instead, unless the local split will be made. The named kinds move what is in the way, so the first base whose blockers all move one way decides among them. When a rule refuses the merge split, the other kinds are still tried: a plan of another kind carries the refused merge split after it, `; a merge split of v40:47 at the end of ^B is refused: <reason>`, and `mergeRefused` counts it for the tally. A named kind records where its copies would go (`SplitPlan::where`): the block a local split meets its blockers in, the header of the loop a region split goes around, or the block of a use split's deepest read. It is priced as a merge split is, so its cost shows whether the copies would run in a loop.

**How a merge split is found**

1. **Rebuild the web** from the SSA: the refused block's merges and their inputs, joined with its tuple runs and affinity sets.
2. **List the candidates:** each pair of an input's definition and the predecessor it comes from. Inputs defined by a merge split copy are skipped, so a split copy is never split again by a merge split. Inputs that are merges or live-ins are skipped too.
3. **Keep a candidate** only when both hold:
   - cutting its edge separates the inputs from the merge, since an input tied to it another way, by a rule's tie or another edge, stays in the web;
   - some base is freed: every blocker there meets only members that leave the web with the copied inputs, and none is live where the copies go.
4. **Price it:** `cost = copies × 10^depth(predecessor)`, the bank model's weight per enclosing loop (`loopNestWeight`: `kBankCostLoopWeight` per loop, up to `kBankCostMaxLoopDepth`, four).
5. **Choose:** one that no rule refuses first, then the cheapest, then the lowest value ID, then the earliest definition.

**The rules a merge split must pass**

| Rule | The message when it fails |
| --- | --- |
| the class is VGPR or SGPR | `only VGPRs and SGPRs are split` |
| the predecessor is in no loop body, unless `split=all` asks | `^B is in a loop, so the copies would run on every trip` |
| no block of the function ends with EXEC narrowed, so EXEC is full at every block's end, where the copy goes | `^B ends with EXEC narrowed, so no copy can tell which lanes to move` |
| the copy point is not inside an `s_clause` | `the end of ^B is inside an s_clause` |
| the copy point does not directly follow an `s_getpc_b64` | `a copy there would separate an s_getpc_b64 from the instruction after it` |
| every unit has the producer's register recorded | `%N has no register recorded` |
| every unit has arrived: its definition is not a memory read that completes later (`isDSAccess`, `isGlobalMemLoad`, `isGlobalMemAtomic`, `isReturningAtomic`, `isVmemTex`), unless a read of it comes first in the block or in a block that dominates it | `%N may still be arriving from memory (ds_load_b32) at the end of ^B` |
| no unit is live into another successor of the predecessor, other than through a merge | `%N is live into ^S too, where its copy would still be tied to the merge` |

Waits were placed before allocation, for the program's own reads, so nothing would wait for a copy. A copy of a value still arriving would copy whatever the register held. The test `allocation_split_merge_refused_test.stir` shows this rule refusing a copy of a `ds_load_b32`.

The last rule is there because the lift that follows the copy replaces its unit on every edge out of the predecessor, not only the one into the merge. Where a unit is also read in another successor, such as the exit of a loop whose latch is the predecessor, the copy meets there every value the unit met, and the merge it feeds keeps it in the web, so the base the planner counted as freed may not be. A finer test would check the blockers in those successors too; refusing is the conservative answer.

When no merge split exists, the reason gets a note:

- `; it is a web, but no copy of an input frees a base`
- `; the inputs of its merges are split copies already`
- `; the inputs of its merges are merges or live-ins themselves`

**How a local split is found** (`localSplitOf`)

A local split parts the refused block from what holds one base, with copies inside one block. In the smallest case `x` is refused, and `y`, made and read inside `x`'s life, holds the register it needs at its closest base:

```text
^loop:
  v2 = v_mov 0          ; x
  v2 = v_mov v2         ; copy 1: x's piece through y's life starts here
  v3 = v_mov 0          ; y
  s4 = readlane v3      ; y's last read
  v2 = v_mov v2         ; copy 2: x's piece after y starts here
  s5 = readlane v2      ; x
```

The middle piece of `x` takes another base, the copy after it may bring `x` back, and a copy the colouring did not need is erased.

1. **Scan the bases closest first**, pinned ones included: a block can be copied around a value that cannot move.
2. **Keep a base whose blockers all meet the block in one block** (`meetingBlock`).
3. **Cut what outlives each meeting.** For each blocker and the member it meets:
   - the blocker, when it lives before or after the meeting and is not pinned, so its piece through the meeting moves;
   - otherwise the block, every member at once, when another base is free of the block's blockers over the meeting, so its piece has somewhere to go. The advice lists every base the block could reach, so a base missing from it is not one;
   - otherwise the base is out of reach.
4. **Place the copies:** one just before the instruction where the meeting starts, when the cut value lives before it, and one just after the meeting's last read, before the next instruction, when it lives after it. A point where none of the values it would copy is live makes no copy, so the rules below do not look at it. That happens when a rule's widening, such as a matrix source read late, makes a value outlive the meeting by a slot no instruction reads it at.
5. **Copy whole tuples.** A copy takes every value a tuple run ties the copied one to and that is live there. A unit copied alone would be held next to the others where it is.
6. **Price it** as a merge split is: `cost = copies × 10^depth(block)`.

**The rules a local split must pass**

| Rule | The message when it fails |
| --- | --- |
| the class is VGPR or SGPR | `only VGPRs and SGPRs are split` |
| the meeting does not start at the top of the block, where a merge or a value live in starts | `%M and %B meet from the top of ^B, so no copy in it parts them` |
| the meeting does not last to the end of the block | `%M and %B meet until the end of ^B, so no copy in it parts them` |
| the two are not live at exactly the same points | `%M and %B are live at the same points of ^B, so no copy parts them` |
| a piece of the block has a base to go to | `while %B holds v<r>, every other base is held too` |
| no block of the function ends with EXEC narrowed | `^B ends with EXEC narrowed, so no copy can tell which lanes to move` |
| no copy is under a narrowed EXEC, or inside an `s_clause` | `a copy in ^B would be under a narrowed EXEC`, `a copy in ^B would be inside an s_clause` |
| no copy directly follows an `s_getpc_b64` | `a copy in ^B would separate an s_getpc_b64 from the instruction after it` |
| no copied value is pinned, and each has the producer's register recorded | `%N cannot move`, `%N has no register recorded` |
| each copied value has arrived, as for a merge split; a merge has arrived when every definition that reaches it, through other merges too, is not a memory read (`holdsNoLoad`) | `%N may still be arriving from memory (ds_load_b32) where a copy in ^B would read it`, `%N is a merge whose inputs may still be arriving where a copy in ^B would read it` |

A loop body is allowed: under `split=all` the copies of a local split in the main loop run on every trip, as its cost says. The test `allocation_split_getpc_test.stir` shows an SGPR local split whose copy goes before a long branch's `s_getpc_b64`, after the split that would have put it between the `s_getpc_b64` and the `s_add_i32` is refused.

### 3.5. The copies

| What | How |
| --- | --- |
| instruction | one `v_mov_b32` (VGPR) or `s_mov_b32` (SGPR) per DWORD unit; all units of a tuple at one point, in register order |
| place | merge split: at the end of the predecessor, before its trailing branch, or last when it falls through. Local split: before an instruction of its block, each point with its own registers (`SplitPoint::indexes`) |
| operands | destination and source are the producer's register, so the copy is `vR = v_mov_b32 vR` |
| marker | `SplitCopyData` with its round, its plan and its kind |

`allocation_split_merge_test.stir` shows one round end to end. Its input, with the `s_nop` fillers left out:

```text
^entry:
  ...
  v254 = "st.v_mov_b32"(0)                     ; x, the merge's input
  v[800:807] = "st.v_wmma_scale_f32_16x16x128_f8f6f4"(v[0:15], v[16:31], 0, v255, v255)
  v[808:815] = "st.v_wmma_scale_f32_16x16x128_f8f6f4"(v[0:15], v[16:31], 0, v255, v255)
  "st.s_branch"("loop")
^loop:                                         ; v254 here is the merge of x and x'
  v255 = "st.v_mov_b32"(0)                     ; A
  v[816:823] = "st.v_wmma_scale_f32_16x16x128_f8f6f4"(v[0:15], v[16:31], 0, v254, v255)
  v254 = "st.v_mov_b32"(0)                     ; x'
  "st.s_cbranch_scc1"("loop", SCC0)
```

The scale operands can only use `v254` and `v255`. In the entry, `x` (in `v254`) is live while `B` holds `v255`; in the loop, the merge (in `v254`) is live while `A` holds `v255`. The greedy places `A` in `v254` and `B` in `v255` first, so the web finds no register and is refused.

Round 1 inserts the copy into the physical program, where it changes nothing:

```text
  v254 = "st.v_mov_b32"(v254)                  ; split copy: round 1, plan 0, merge
  "st.s_branch"("loop")
```

After the lift and the colouring:

```text
^entry:
  v[808:815] = "st.v_wmma_scale_f32_16x16x128_f8f6f4"(v[0:15], v[16:31], 0, v255, v255)
  v255 = "st.v_mov_b32"(v254)                  ; kept: x stays in v254, the merge takes v255
  "st.s_branch"(loop)
^loop:
  v254 = "st.v_mov_b32"(0)                     ; A, now in v254
  v[816:823] = "st.v_wmma_scale_f32_16x16x128_f8f6f4"(v[0:15], v[16:31], 0, v255, v254)
  v255 = "st.v_mov_b32"(0)                     ; x', in the merge's register
```

`SplitCopyCoalesce` asked for one register for the copy's two sides and was outvoted. The report counts that under `pref[SplitCopyCoalesce=...]`.

### 3.6. Budget, giving up, and termination

| The rounds stop when | Then |
| --- | --- |
| a round colours | it is applied, and the report gains `split[...]` |
| no plan is ready | `no split the refusals name is built and allowed` |
| every ready plan is a split an earlier round made: its copies are in the program already, and the colouring refused with them | `every split the refusals name was made already` |
| the ready plans would pass `splitCopies` | `the splits left would take more than <n> copies` |
| the last round's colouring would keep more than `splitLoopCopies` copies in loop bodies, and nothing more is planned | `the colouring would keep <k> split copies in loop bodies, more than splitLoopCopies=<n>` |
| `splitRounds` rounds did not colour | `no round coloured it`, or `no round coloured it; in the last, the colouring would keep <k> split copies in loop bodies, more than splitLoopCopies=<n>` when that is why the last round was refused |
| `splitRounds` is 0, which only the API can ask for | `splitRounds=0 allows no round` |
| the edited program does not lift | `the split program does not lift: <error>` |

- **Giving up.** Every copy is erased and the function lifted again. The first refusal is returned with a line of its own, `split: tried <r> round(s) and <n> copies, then <why>; the copies are removed`, or `split: <why>` when no round ran. Under `classes=auto` the SGPRs are then coloured alone (section 3.2, step 6).
- **A plan not made** is a `did not split <plan>` remark, with the rule's reason, `round <r> made the same split`, `another plan of this round makes the same split`, `its copies would take the total past <n> copies`, or `no round is left to make it`. A plan that repeats a split already made says so even once the rounds are spent. The test `allocation_split_repeat_test.stir` shows a refusal that plans the split round 1 made, and the rounds stopping there; `allocation_split_rounds_spent_test.stir` the same refusal with no round left.
- **Termination.** Rounds and copies are bounded, a value a merge split copy defines is never split again by a merge split, and no split is made twice. A local split's copy may be split again in a later round, within the same bounds.
- **Each round colours from scratch.** A round's copies change the lift, so the colouring that follows may place every value differently. A split can rescue a kernel that way with none of its copies kept, and in a kernel that never settles, each round refuses somewhere new (section 3.10).
- **Determinism.** Candidates are ordered by a total key (section 3.4) and plans are kept once per subject, so the same input gives the same copies.

### 3.7. Remarks and the report

Section 2.4 has the text of each remark and what it means. They are named for what they report: `SplitAdvice` (analysis) for the advice, under `split=report` or where `merges` and `all` may not edit, with its tally and the note when a refusal wrote none; `Split` (passed) for a split the colouring kept; and `SplitNotKept` (missed) for a split the colouring did not need, one undone after the rounds gave up (also when `classes=auto` then colours the SGPRs alone), and a plan not made.

`<plan>` is `describeSplitPlan`. A merge split names its registers and predecessor, a local split planned in full its registers and block, a named kind where its copies would go, and a plan with no kind why:

```text
%N (1 unit, capped at v255): merge split of v254 at the end of ^entry, 1 copy, cost 1
%N (1 unit): local split of s7 in ^label_ClusterAIDBand, 2 copies, cost 2
%704 (8 units): local split of v32:39 in ^label_InitCIterWmma_target_0, 8 copies, cost 80; local splits are made under split=all
%N (2 units): local split in ^label_skipCBPreSignal_<id>, about 4 copies, cost 40; while %N holds v988, every other base is held too
%N (1 unit, capped at v255): use split with its deepest read in ^loop, about 1 copy, cost 10; use splits are not built yet; a merge split of v254 at the end of ^entry is refused: %N may still be arriving from memory (ds_load_b32) at the end of ^entry
%2778 (1 unit): no split, because no kind of split reaches it; it is a web, but no copy of an input frees a base
```

When a round colours, the summary remark ends with `, after <r> round(s) of splitting`, and under `report` the report gains `split[rounds=<r> copies=<n> kept=<k> merge=<m>]`, with ` local=<l>` before the `]` when local splits were made, and a `round <r>: <plan>; kept <k>` line per split made. Those lines come before the symbol sync's warnings, which the report carries whether or not `report` is set. When the rounds give up and `classes=auto` colours the SGPRs alone, the summary ends with `, SGPRs alone, since colouring both classes was refused` instead. It follows a `missed` remark of its own (`ClassesRefused`) that quotes the refusal with its `split:` line.

The summary may say more before that ending: `, with quadrant=plan, since quadrant=any and quadrant=prefer refused` when a later bank choice coloured, and `, for 9 waves, since greedy-compact ran 8` when `occupancy=best` kept a colouring for its waves:

```text
remark: RegisterAllocation: @: coloured 46043 value(s) with greedy-compact, with quadrant=plan, since quadrant=any and quadrant=prefer refused, after 9 round(s) of splitting
```

### 3.8. Code map

| Piece | File | Entry points |
| --- | --- | --- |
| advice | `include/stinkytofu/transforms/asm/ra/RegisterAllocator.hpp`, `src/transforms/asm/ra/allocators/GreedyAllocator.cpp` | `SplitAdvice`, `AllocationContext::splitAdvice`, `adviseSplit` |
| planner and copies | `include/stinkytofu/transforms/asm/ra/LiveRangeSplit.hpp`, `src/transforms/asm/ra/LiveRangeSplit.cpp` | `planSplit`, `SplitFacts` (`splitAll`), `SplitPlan` (`where`, `mergeRefused`), `SplitPoint` (`indexes`), `describeSplitPlan`, `onePlanPerBlock`, `sameSplit`, `insertSplitCopies`, `eraseSplitCopies`, `eraseIdentitySplitCopies`, `hasSplitCopies`, `splitCopiesByPlan`, `splitCopyCoalesceRule`; inside, `bestMergeSplit`, `localSplitOf`, `localCopiesAt`, `landsElsewhere`, `TupleIndex`, `holdsNoLoad` |
| rounds and remarks | `src/transforms/asm/ra/RegisterAllocationPass.cpp` | `colourAndSplit`, `colourFunction` (with the `classes=auto` fallback), `colourOnce` (with the `quadrant=auto` and `occupancy=best` attempts), `colourWith`, `keptLoopCopiesOver` (`splitLoopCopies`), `splitMakesCopies`, `SplitRecord`, `emitSplits`, `emitSplitAdvice` |
| marker | `include/stinkytofu/ir/asm/StinkyModifiers.hpp` | `SplitCopyData` |
| configuration | `include/stinkytofu/transforms/asm/ra/RegisterAllocationPass.hpp`, `src/transforms/asm/ra/RegisterAllocationConfig.cpp` | `RegisterAllocationOptions::split` (`Split::All` for `split=all`), `splitRounds`, `splitCopies`, `splitLoopCopies`, and the keys used with splitting: `scalarsAlone` (`classes=auto`), `quadrant` (`Quadrant::Auto`), `occupancy` (`Occupancy::Best`); `splitName`, `quadrantName`, `occupancyName` |
| shared helpers | `include/stinkytofu/analysis/controlflow/Dominance.hpp`, `AllocationConstraints.hpp` | `dominates`, `wavefrontSizeOf` |

### 3.9. Tests

| Test | What it checks |
| --- | --- |
| `tests/unit/ra/LiveRangeSplitTest.cpp` | the planner: merge splits, the legality rules (loop, EXEC, readiness, ties), the advice order; local splits that copy a blocker or the refused value, a whole tuple, the landing base, a meeting from the top of a block, a load or a merge still arriving, EXEC, and an `s_getpc_b64` before the copy; one plan per refused block, and a plan that repeats a round's copies; a local split before an unbuilt region split; the kinds it only names, with where their copies would go, also after a refused merge split; copies in and out; rounds through `allocateRegisters`, a local split colouring what merges cannot, a merge split in a loop under `split=all`, the copy budget, the bound on copies kept in a loop, giving up, and a shadow run |
| `tests/unit/ra/GreedyAllocatorTest.cpp` | advice at the pressure and capped refusals, and none after a colouring |
| `tests/unit/ra/RegisterAllocationPassTest.cpp` | the remarks under `report` and `merges`, a shadow run, no advice when the chain colours, and `classes=auto` after a refusal, with and without `split=merges`; `quadrant=auto`'s order of attempts and its remarks; `occupancy=best` keeping the colouring that runs more waves, and not looking past one at the peak's waves |
| `tests/unit/ra/RegisterAllocationConfigTest.cpp` | the keys, their bounds, and the canonical spelling: `split=all`, `quadrant=auto`, `occupancy=` and `splitLoopCopies=` in both dialects |
| `tests/filecheck/allocation_split_report_test.stir` | `split=report` advises a merge split and edits nothing |
| `tests/filecheck/allocation_split_report_refused_test.stir` | a refused merge split rides along with the use split that reaches the refusal, and the tally counts it |
| `tests/filecheck/allocation_split_merge_test.stir` | one copy colours a refused tie (section 3.5) |
| `tests/filecheck/allocation_split_merge_refused_test.stir` | the readiness rule refuses a copy of a load |
| `tests/filecheck/allocation_split_local_test.stir` | `split=all` colours the kernel of the test above with a local split, whose copy ends unneeded |
| `tests/filecheck/allocation_split_getpc_test.stir` | an SGPR local split puts its copy before a long branch's `s_getpc_b64`, not between it and the `s_add_i32` after it |
| `tests/filecheck/allocation_split_repeat_test.stir` | a refusal that plans the split round 1 made stops the rounds rather than making it again |
| `tests/filecheck/allocation_classes_auto_test.stir` | `classes=auto` colours the SGPRs alone when the VGPRs of the same kernel are refused |

### 3.10. Measurements

**`stinkytofu-opt` on the two MXF8 256×256×256 kernels**, with and without the first iteration's InitC WMMAs: every compacting chain refuses before placing anything. A tie spans 266 registers under a bank-0 ceiling that caps it at 256, so no refusal names a block and nothing is planned.

**The gfx1250 `maf` perf YAMLs through TensileLite** (`bbs`, `f8`, `mxf4`, `mxf8`, `nvf4`), with mode 3 and `classes=vs`. Each kernel was built under each greedy policy alone, with `matrix=pin`, `shape`, `accumulators` and `auto`, and with `noRule=ProducerPinMatrix`: 125 configurations. The shipped chain colours all of them; the refusals are of single policies.

| | `split=merges` | `split=all` with 3 rounds and 64 copies | `split=all` with its defaults, 16 rounds and 1024 copies | `quadrant=auto,split=all` |
| --- | --- | --- | --- | --- |
| colour without splitting | 110 | 110 | 110 | 118 |
| colour after splitting | 0 | 6 | 8 | 6 |
| refuse | 15 | 9 | 7 | 1 |

The last column was measured with `MatrixDestinationOverlap` ([register allocation](register-allocation.md), section 14.5), which keeps a WMMA destination off A, B and part of C. Before it, at commit "say when a peak outside the loop blocks the next wave", the column read 115, 9 and 1. The rule changes the outcome only of colourings without the pin, which are the ones that broke it, and the ties it makes keep their accumulator chains whole: three of them colour without the splitting they needed, and six without the bank choice. Every colouring whose outcome it changed validates on the GPU over 1024 elements. The first three columns, and everything below until "What `quadrant=auto` added", come from before commit "add read-write sources when lowering logical IR", which ties the half-register packs of the `f8` and `mxf8` epilogues, a constraint those colourings did not have, and they have not been measured again.

What `split=all` rescued, each validated on the GPU over 1024 elements:

| Kernel and policy | Rounds | Copies made | Kept | Where |
| --- | --- | --- | --- | --- |
| `mxf8`, `greedy`, under each of the five placements | 2 | 4 | 2 | two SGPRs in `^label_ClusterAIDBand`, before the main loop |
| `mxf8`, `greedy-compact`, without the pin | 1 | 58 | 0 | the copies changed the colouring's order and were not needed |
| `nvf4`, `greedy-compact-largest`, without the pin | 3 | 104 | 0 | as above |
| `nvf4`, `greedy-compact-freedom`, without the pin | 11 | 175 | 73 | all in blocks of the main loop, so they run on every trip; one of its splits is a merge split in the loop, whose copies were not needed |

What it did not, by itself:

- **`mxf4` and `nvf4` under `greedy-compact` without the pin** settle slowly, if at all: each round colours from scratch and refuses somewhere new. With 128 rounds, `nvf4` colours after 86 rounds and 149 local splits, keeping 2368 copies (not validated), and `mxf4` ends after 71 rounds at a refusal no kind reaches.
- **`f8` under `greedy-compact` without the pin** goes on with merge splits in the main loop, now allowed: with 64 rounds, 20 of them and a local split, and then a refusal no kind reaches.
- **`bbs` under `greedy-compact` without the pin** takes 8 rounds, and then no kind reaches its refusal.
- **The three under `greedy-compact-freedom`** (`bbs`, `mxf4`, `mxf8`) are one-register webs no kind reaches: no copy of an input frees a base, and no base's blockers all move one way. For `bbs`, every one of the 1024 registers is held at some point of the web's life, by 996 blocks.

What `quadrant=auto` added, under `split=all` ([register allocation](register-allocation.md), "Banks at a refusal"), with `MatrixDestinationOverlap`. The one it colours validates on the GPU over 1024 elements:

| Kernel and policy, without the pin | Bank that coloured | Rounds | Copies made | Kept |
| --- | --- | --- | --- | --- |
| `mxf8`, `greedy-compact` | `prefer` | 1 | 112 | 0 |
| `mxf8`, `greedy-compact-freedom` | none: refused before any round, since no split the refusals name can be built and allowed | | | |

The five `mxf8` `greedy` rescues take the same two rounds as in the first table; every other configuration colours on its first attempt. Before the rule, at commit "say when a peak outside the loop blocks the next wave", more needed a bank choice or splitting: `f8` and `bbs` under `greedy-compact` coloured under `prefer`, `mxf4` under `greedy-compact` and `greedy-compact-freedom` under `plan`, `mxf8` under `greedy-compact` took 2 rounds and 283 copies, and `nvf4` under `greedy-compact` took `plan` and 3 rounds, under `greedy-compact-freedom` `prefer` and 3 rounds, and under `greedy-compact-largest` 4 rounds. The refusal came after 10 rounds and 104 copies. Those colourings, before commit "add read-write sources when lowering logical IR", validated on the GPU over 1024 elements.

Under `split=merges` the advice for the 15 refusals named 15 local splits, 10 of them with their copies in the main loop, and 3 refusals no kind reached.

- **No change to a kernel that colours.** The 110 kernels that colour without splitting are the same under `split=all` as under `split=merges`, after the label names TensileLite randomizes are normalized; so are the eight rescued kernels between the bounds above. All 125 are the same with `occupancy=best` as without it, since the peak of a `maf` kernel allows one wave.

## 4. Proposals and next steps

### 4.1. Priorities from the measurements

Colouring as many kernels as possible comes first, and then their speed. With `quadrant=auto,split=all` all but one measured configuration colours (section 3.10), so what comes next is:

- **Time what was rescued.** Every colouring without the pin whose outcome `MatrixDestinationOverlap` changed validates on the GPU over 1024 elements (section 3.10); none has been timed. None keeps a split copy, so a speed difference comes from where the colouring put the values, not from copies.
- **The one refusal left.** `mxf8` under `greedy-compact-freedom` without the pin stops before any round, since no split its refusals name can be built and allowed. It coloured after splitting before commit "add read-write sources when lowering logical IR", and is refused from that commit on: at commit "say when a peak outside the loop blocks the next wave", where all 125 results are the same as at that commit, it stopped after 10 rounds.
- **A wider corpus.** Under a kernel's defaults, the 33 gfx1250 perf YAMLs colour on the first attempt, and so do the 29 of 45 variants that raise register pressure (`HalfPLR=0`, `PrefetchLocalRead=2`, `DepthU=256`) that Tensile accepts. `HalfPLR=0` puts all five `maf` producers over 1024 VGPRs: the defaults keep all five, by `matrix=auto`, and validate, where the pin drops them. No kernel there reaches splitting, so the refusals left to find need other variants.
- **Splitting on its own.** Without `quadrant=auto`, seven refusals were left, before commit "add read-write sources when lowering logical IR", that the split kinds do not reach, or reach slowly (section 4.9 has what would reach them). They matter wherever a bank choice cannot help: on a target that selects no banks, or when the configuration fixes `quadrant=`.
- **The speed of kept copies.** The copies kept in the main loop are the ones to price: a bank crossing (section 4.8), and a load writing a register a WMMA just read, the write-after-read wait that costs most of unpinned placement ([register allocation](register-allocation.md), "What each placement costs"). `splitLoopCopies` (256) already refuses a colouring that keeps more than that many in loop bodies.
- **Occupancy.** `occupancy=best` gains a wave on two of the ten `mab` and `medium` kernels, and buys no speed ([register allocation](register-allocation.md), "Occupancy at a near miss", has the measurements).
- **No measured refusal asks for a region split** or a use split yet.

### 4.2. Region split: move a value around a loop

A value live through a loop and read little inside it holds one register the whole time. A copy on the loop's entry edge, and one at each exit where it is still live, let the piece inside the loop take another register:

```text
preheader:  v130 = v_mov v130     ; enter: the loop's piece starts here
loop:       ... reads v130 ...    ; any register free for the whole loop will do
exit:       v130 = v_mov v130     ; leave, when the value is read after the loop
```

- **What it fixes:** placement. The loop's piece can leave a run a tuple needs inside the loop, or move into the bank the loop's instructions use, which `quadrant=plan` already prices.
- **What it does not fix:** pressure. The piece still holds a register, so only keeping a passenger in LDS around the loop lowers the peak (section 4.6).
- **Cost:** one copy per unit at each border, per run of the loop. Loops are tried outermost first.
- **In LLVM:** `tryRegionSplit`, with one candidate region per loop.

### 4.3. The near-miss trigger

Today splitting starts only at a refusal. The near miss is a second trigger: a colouring exists, but its count sits above the next occupancy step while `peak` fits under it. That is the `fits` of the pressure line ([register allocation](register-allocation.md), section 12.1).

- **Choosing among the colourings is built:** `occupancy=best` keeps whichever of the chain and the bank choices runs the most waves ([register allocation](register-allocation.md), "Occupancy at a near miss", which has where it closes one).
- **What is left for splitting:** `mxf8_tn_mab`, whose peak of 143 VGPRs would fit 7 waves, while the best colouring reaches 151. Splitting would have to pack it to its peak, which is as far as splitting ever goes (section 4.10).
- The planner would take the block that sets `highest` and ask what stops it lower, as for a refusal, and keep a split only if the count then reaches the step. It would come with region splits, under `split=loops`.

### 4.4. Local split: what is left

The local split is built (section 3.4). What its design leaves:

- **A landing check for a blocker's piece.** The advice describes the refused block's bases, not the blocker's, so a blocker's piece is copied without knowing it has a register to go to. Only the round says.
- **Meetings at a block's borders.** A meeting that starts at the top of a block, at a merge or a value live in, or lasts to its end, needs its copies on the edges, as a merge split's are. It is refused today.
- **The cheapest base, not the closest.** The closest base whose copies can be placed is taken. A further one may put its copies outside the loop.
- **In LLVM:** `tryLocalSplit`, with eviction choosing the blocker.

### 4.5. Use split: a short piece under a ceiling

A value read by a field that cannot select a bank, such as a WMMA scale operand, must sit under the bank-0 ceiling for its whole life. When bank 0 is what refuses the kernel ("no v register at or below index 255 is free"), only the use needs the ceiling:

```text
v[600:601] = ds_load_b64 ...           ; the value: no ceiling now
...
v[20:21] = v_mov_b64 v[600:601]        ; split: the capped piece, just before its use
v_wmma_scale16 ..., v[20:21], ...
```

- **Cost:** one copy per capped use, so it pays outside hot loops, or when nothing else colours the kernel.
- **In LLVM:** `tryInstructionSplit`, "spilling to a larger register class".

### 4.6. LDS as the complement

Splitting leaves the complement in its register, so it cannot lower pressure. Keeping a passenger or a long invariant in LDS around a loop can: a `ds_store` before the loop and a `ds_load` after it, when the kernel leaves LDS free.

- It needs a free LDS range, wait-count integration, and the producer's agreement on the LDS layout, which is why it comes last.
- Recomputing a passenger at the loop's exit would be its free special case, but on the gfx1250 perf YAMLs no passenger can be recomputed, and each loop that sets a kernel's peak carries one.

### 4.7. Where a copy may go

These rules hold for every kind. Merge and local splits enforce the ones marked "today"; the rest are for the kinds not built yet.

| Rule | Why | Today |
| --- | --- | --- |
| only where EXEC is known to be full: not inside an exec-masked span, not just before the write that closes a span or narrows it further, since a copy runs under the mask in force before the instruction it goes before (`issuedUnderNarrowExec`), not in a function with a span that does not close in its block, and at a block's top after anything that restores EXEC there | a `v_mov` moves only the active lanes, and the tie pass has already run | yes: merge splits at block ends, local splits before an instruction |
| at a block's end: before the terminator, and before any trailing instruction that narrows EXEC | the same rule at the other end | yes |
| only of a value that has arrived (section 3.4) | nothing waits for the copy | yes |
| at a block's top: after labels and pseudo instructions | a label stays first | not used: a local split whose meeting starts at a block's top is refused |
| never inside the instructions an `s_clause` covers | a VALU in a clause changes what the clause covers | yes |
| never directly after an `s_getpc_b64` | the instruction after it takes the PC it returns as its own address: a long branch's `s_add_i32 sX, label, 4` counts the offset to its label from there | yes |
| inside a loop body, its backedge included, only for a kind that allows it, and only on request | the copy would run on every iteration | yes: merge and local splits enter loop bodies only under `split=all`, where a merge split may put its copy at the end of a latch, on the backedge |
| at a block's end only in a block outside every loop body | it runs once each time that block runs, whichever edge follows, so a critical edge costs no more than any other | yes, for merge splits, unless `split=all` asks |
| all of a tuple's units at one point, one `v_mov_b32` per unit for now | a later use reads the run as consecutive registers; `AsmMovePropagationPass` matches only 32-bit moves | yes |
| no copy of a value nothing defines (an undefined live-in) | there is nothing to move | for merge splits, whose candidates are inputs something defines; a local split may copy one, which is not pinned, and so moves nothing at the cost of a copy |
| SGPR copies (`s_mov_b32`) wherever an instruction may go | scalar copies do not depend on EXEC, and `s_mov` writes no SCC | not yet: they follow the VGPR rules |

### 4.8. Cost and acceptance

The full cost the design calls for:

```text
cost(plan) = Σ over its copies:  units × 10^depth(block) × (1 + msb(copy))
```

- `10^depth` is `kBankCostLoopWeight` per enclosing loop, up to four, the weight the bank model gives a block inside loops (`loopNestWeight`). This part is built.
- `msb(copy)` is 1 when the copy reads and writes different 256-register banks, so it may need an `s_set_vgpr_msb` of its own. `BankCostModel` can predict it. Not built.
- A copy right before the instruction that reads it adds a VALU dependency the passes after allocation may wait on. Between two equally cheap points, the planner should take the one farther from the reader. Not built: a merge split has one point, and a local split's copies go at the borders of its meetings.

A plan should be kept only when both hold:

- it makes a refused kernel colour, or lowers the declared count across an occupancy step (section 4.3);
- its copies fit the budget: `splitCopies`, and none in a loop body unless asked for, as `split=all` does, and then no more kept there than `splitLoopCopies`. The two bounds are built; the cost terms above are what they stand in for.

A split that colours a kernel but buys no wave is not worth its VALU slots under the near-miss trigger.

### 4.9. Planner improvements

| Proposal | Why |
| --- | --- |
| plan every refusal of a round at once: the greedy writes advice for each block it cannot place and goes on, and the round takes all the plans | two kernels settle slowly, one refusal per round: about 150 local splits over 70 to 90 rounds |
| keep a round's colouring and repair around its copies, rather than colour from scratch | each round's colouring refuses somewhere new, so earlier copies may stop helping |
| a split of the refused web itself, with copies on block edges | five refusals are left that no kind reaches, all one-register webs |
| a plan for a base that needs two kinds, a region split of some blockers and a local split of others | a base qualifies today only when all its blockers move one way |
| price bank crossings (`msb(copy)`) | a copy between banks can cost an `s_set_vgpr_msb` |
| keep the near-miss and the refusal tallies apart | the two triggers answer different questions |

`split=loops` is reserved for region splits and the near-miss trigger. `split=all`, which makes local splits today, would make use splits too.

### 4.10. What splitting cannot do

- **Lower the peak.** Splitting reaches `peak`, never below it. On the MXF8 kernel, whose main loop peaks at 990 against the 512 that two waves allow, no split buys a wave.
- **Move a pin.** A pinned or held register stays where it is. A function live-in can be split after its first read, but the register it arrives in is still taken at entry.
- **Relax a rule.** Every piece still meets alignment, ceilings and ties where it is used.
- **Change the schedule.** Copies go into the final order. A split that would need another order is the scheduler's job; on the gfx1250 perf YAMLs the scheduled order never raises a block's VGPR peak above the order as written.

### 4.11. Testing a new kind

- **The kind itself.** A small function the greedy refuses, or colours above a step, colours after one round, and is verified and destroyed with its copies where the plan put them.
- **Cleanup.** A split the colouring does not need leaves no copy behind.
- **Safety.** No copy lands inside an exec-masked span, in a function with an open span, inside an `s_clause`, between an `s_getpc_b64` and the instruction after it, or on a backedge, and none reads a value a load is still filling.
- **Termination.** A kernel splitting cannot help stops after `splitRounds`, with the input restored and the first refusal.
- **Determinism.** The same input gives the same copies, also with the tests shuffled.
- **Only at a refusal.** The asm is identical on the A/B corpus, and every kernel that colours is unchanged. A kernel's configuration defaults to `split=all`, so a kind built under `all` reaches every kernel that opts into allocation as soon as it lands.
- **Measurement.** Repeat the scan of section 3.10 and update the tally.

## 5. References

- LLVM: [`SplitKit.h`](https://github.com/llvm/llvm-project/blob/main/llvm/lib/CodeGen/SplitKit.h) (`SplitAnalysis`, `SplitEditor`, `ComplementSpillMode`); [`RegAllocGreedy.cpp`](https://github.com/llvm/llvm-project/blob/main/llvm/lib/CodeGen/RegAllocGreedy.cpp) (`trySplit`, `tryRegionSplit`, `tryBlockSplit`, `tryLocalSplit`, `tryInstructionSplit`); [`RegAllocEvictionAdvisor.h`](https://github.com/llvm/llvm-project/blob/main/llvm/include/llvm/CodeGen/RegAllocEvictionAdvisor.h) (`LiveRangeStage`); [`SpillPlacement.h`](https://github.com/llvm/llvm-project/blob/main/llvm/include/llvm/CodeGen/SpillPlacement.h).
- AMDGPU: [`SILowerWWMCopies.cpp`](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AMDGPU/SILowerWWMCopies.cpp); [#117543](https://github.com/llvm/llvm-project/pull/117543), the `LRSplit` flag; [#117544](https://github.com/llvm/llvm-project/pull/117544), split copies in the block prologue.
- Jakob Stoklund Olesen, [Greedy Register Allocation in LLVM 3.0](https://blog.llvm.org/2011/09/greedy-register-allocation-in-llvm-30.html), LLVM blog, 2011.
- B. Boissinot et al., "Revisiting Out-of-SSA Translation for Correctness, Code Quality, and Efficiency", CGO 2009.
- StinkyTofu: [register allocation](register-allocation.md), [the greedy allocator](register-allocation-GreedyAllocator.md), and [Lift Asm registers to SSA](lift-asm-registers-to-ssa-pass.md).
