# Live-range splitting for StinkyTofu

Live-range splitting cuts a value's live range into pieces joined by copies, so each piece may take its own register. StinkyTofu uses it to rescue a colouring the allocators refuse: `RegisterAllocationPass` inserts the copies, lifts the program to SSA again, and colours again.

**Status**

- Built: split advice and merge splits, `split=report` and `split=merges` (section 3).
- Designed, not built: region, local and use splits, and the near-miss trigger (section 4).
- Default: `split=off`, so nothing changes unless a configuration asks for it.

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
    Lift["LiftAsmRegistersToSSAPass"] --> Colour["RegisterAllocationPass:<br/>colour with the allocator chain"]
    Colour -->|"coloured"| Apply["apply: destroy SSA, sync symbols"]
    Colour -->|"refused"| Mode{"split="}
    Mode -->|"off"| Refused["refusal stands:<br/>producer's registers kept"]
    Mode -->|"report"| Advice["SplitAdvice remarks"] --> Refused
    Mode -->|"merges"| Rounds["rounds: plan, copy,<br/>lift again, colour again"]
    Rounds -->|"a round colours"| Apply
    Rounds -->|"nothing left to try"| Restore["every copy erased"] --> Refused
```

- Splitting acts only when every allocator in the chain refuses. A kernel that colours is the same under every `split=` value.
- Allocators still never edit IR. A refusing greedy run says what stopped it (`SplitAdvice`); the pass plans the copies, edits, lifts and colours again.

### 1.4. Why it works this way

| In StinkyTofu | So splitting |
| --- | --- |
| values are lifted from the producer's registers, one per DWORD unit | uses an identity copy in the producer's numbering, a no-op until coloured |
| an allocator gets a const `AllocationContext`, and only destruction writes registers | is planned by the pass, from the allocator's advice |
| `SSASlotIndexes` are dense, two per instruction | edits the physical program and lifts again, rather than inserting during allocation |
| destruction requires a merge and its inputs on one register | moves a merge's input onto a copy, rather than recolouring the merge |
| allocation runs after scheduling and wait insertion (`StinkyWaitCntInsertionPass`) | keeps copies out of loop bodies, and copies only values that have arrived |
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
| advice | what a refusing greedy run says stopped it (`SplitAdvice`) |
| plan | the one split proposed for one refusal (`SplitPlan`) |
| round | insert copies, lift again, colour again |
| cold predecessor | a predecessor of a merge's block that is in no loop body |
| complement | the part of a split range left where it was; LDS could hold it (section 4.6) |

## 2. Configuration and quick usage

### 2.1. Keys

The keys belong to the register allocation configuration ([register allocation](register-allocation.md), section 12.2). They mean the same in both dialects: TensileLite's `StinkyTofuRegisterAllocation` and `stinkytofu-opt`'s `--RegisterAllocationPass=`.

| Key | Values | Default | What it does |
| --- | --- | --- | --- |
| `split=` | `off`, `report`, `merges` | `off` | `report`: at a refusal, say which split would reach it, and edit nothing. `merges`: also make the merge splits and colour again, in rounds |
| `splitRounds=` | a whole number from 1 | `3` | at most this many rounds under `split=merges` |
| `splitCopies=` | a whole number from 1 | `64` | at most this many copies over all rounds |

- `merges` edits only an applied run (mode 2 or 3 in TensileLite, `apply` or `force` in the tool) without `regionEnd`. Anywhere else it reports, as `report` does.
- `split=loops` and `split=all` are kept for the next steps and rejected today: "'split=loops' is designed but not built yet; split=report says what it would do".
- The canonical spelling drops defaults: `"3,split=off"` is `"3"`, and `splitRounds=3` is never written out.

### 2.2. TensileLite

```yaml
GlobalParameters:
  StinkyTofuEnableRemarks: True        # print the allocation and split remarks
BenchmarkProblems:
  ...
      ForkParameters:
        - StinkyTofuRegisterAllocation: ["3,classes=vs,split=report"]
```

1. Start with `split=report`. It edits nothing and says whether `split=merges` could help.
2. Then try `split=merges`, raising the bounds if needed: `"3,classes=vs,split=merges,splitRounds=4,splitCopies=128"`.
3. Compare settings with one Tensile run each. A kernel name records only the mode, so configurations that differ only in `split=` are one kernel to Tensile, and the first one wins.

### 2.3. stinkytofu-opt

```bash
stinkytofu-opt --arch gfx1250 kernel.stir \
    --LiftAsmRegistersToSSAPass=classes=v \
    --RegisterAllocationPass=allocator=greedy-compact,classes=v,split=merges,apply,report \
    --remarks --print-output
```

The tool's mode defaults to `shadow`, so `split=merges` needs `apply` or `force` to edit. `report` prints the allocation report with its `split[...]` field.

### 2.4. Reading the output

**`split=report` on a refusal that a merge split reaches** (`tests/filecheck/allocation_split_report_test.stir`):

```text
missed: RegisterAllocation: @allocation_split_report: no v register at or below index 255 is free for %N, which its operands cannot address past (...)
analysis: RegisterAllocation: @allocation_split_report: split advice for %N (1 unit, capped at v255): merge split of v254 at the end of ^entry, 1 copy, cost 1
analysis: RegisterAllocation: @allocation_split_report: split advice: merge 1 (1 ready), region 0, local 0, use 0, none 0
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

**A real kernel that splitting cannot rescue yet.** The gfx1250 `f8_tn_maf.yaml` kernel, under `2,classes=v,noRule=ProducerPinMatrix,allocator=greedy-compact,split=report`, prints the following. A TensileLite kernel prints an empty function name, `@:`.

```text
missed: RegisterAllocation: @: no v register is free for %704 and the 7 register(s) tied to it (509 legal base(s) before occupancy); splitting is up to split=, and spilling is not implemented; ...
analysis: RegisterAllocation: @: split advice for %704 (8 units): local split in ^label_InitCIterWmma_target_0, about 4 copies, cost 40; local splits are not built yet; a merge split of v40:47 at the end of ^label_skipCBPreSignal_<id> is refused: ^label_skipCBPreSignal_<id> is in a loop, so the copies would run on every trip
analysis: RegisterAllocation: @: split advice: merge 0 (0 ready), region 0, local 1, use 0, none 0; 1 with a merge split a rule refuses
```

What each line says:

| Line | Meaning | Next step |
| --- | --- | --- |
| `split advice for <subject>: merge split of <registers> at the end of ^<block>, <n> copies, cost <c>` | a merge split reaches this refusal, and every rule allows it ("ready") | try `split=merges` |
| the same, followed by `; <reason>` | only a merge split reaches it, and a rule refuses it (section 3.4) | out of reach today |
| `<subject>: <kind> split in ^<block>, about <n> copies, cost <c>; <kind> splits are not built yet` | a region, local or use split would reach it; a cost of 10 or more per copy means its copies would run in a loop | see section 4; change the configuration meanwhile |
| the same, followed by `; a merge split of ... is refused: <reason>` | a merge split reaches it too, but a rule refuses it | as above |
| `<subject>: no split, because <reason>` | no kind of split reaches it | change the configuration |
| `split advice: merge M (R ready), region .., local .., use .., none ..` | the count by kind over the refusals, ending with `; <n> with a merge split a rule refuses` when any are | add it up over a corpus |
| `split in round <r>: <plan>; kept <k>` | a split the colouring kept | validate and time the kernel |
| `split: tried <r> round(s) and <n> copies, then <why>; the copies are removed` | splitting ran and nothing coloured; the program is as it was given | change the configuration |
| `did not split <plan>; <why>` | a plan was not made (section 3.6) | read the reason |

The subject names the refused block by its first value and its size, `%704 (8 units)`, with `, capped at v255` when its ceiling refused it.

### 2.5. When a kernel refuses

```mermaid
flowchart TD
    Refused["no allocator colours the kernel"] --> Report["run with split=report"]
    Report --> Ready{"is a merge split ready?"}
    Ready -->|"yes"| Merges["run with split=merges"]
    Merges --> Coloured{"coloured after splitting?"}
    Coloured -->|"yes"| Check["validate and time it"]
    Coloured -->|"no"| Other
    Ready -->|"no"| Other["splitting cannot rescue it yet"]
    Other --> Config["change the configuration: matrix=shape<br/>or the default allocator chain"]
```

On the gfx1250 `maf` kernels measured so far, the refusals ask for local splits, most of them with copies in the main loop (section 3.10), so a refused kernel usually ends at the last box today.

## 3. Current implementation

> Keep this section current. When a step of section 4 lands, move its design here, and update the status, the flows, the planner, the remarks, the code map, the tests and the measurements.

### 3.1. Status

| Step | What | State | Key |
| --- | --- | --- | --- |
| 1 | advice and planning, report only | built | `split=report` |
| 2 | merge splits from cold predecessors, at a refusal | built | `split=merges` |
| 3 | region splits around loops; the near-miss trigger | designed (4.2, 4.3) | `split=loops`, rejected |
| 4 | local and use splits | designed (4.4, 4.5) | `split=all`, rejected |
| 5 | LDS as the complement | idea (4.6) | none |

### 3.2. The rounds

`colourFunction` in `RegisterAllocationPass.cpp` drives the rounds. It is the one driver behind `RegisterAllocationPass` and `allocateRegisters`, so a kernel and `stinkytofu-opt` behave alike.

```mermaid
flowchart TD
    First["colourOnce: each placement and allocator of the chain"] --> Ok{"coloured?"}
    Ok -->|"yes"| Done["apply the colouring"]
    Ok -->|"no"| Edits{"split=merges, an applied run,<br/>and no regionEnd?"}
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
```

1. **Colour once.** `colourOnce` runs the chain as it would without splitting: each placement (`matrix=auto`, `unbankable=auto`) and each allocator in turn. Under `split=report` or `merges`, every refusing greedy attempt writes `SplitAdvice`, and `colourWith` turns it into a `SplitPlan` with `planSplit`. Plans are kept once per subject, and a colouring clears them. Under `split=off` no allocator is asked what stopped it.
2. **Decide whether to edit.** Only `split=merges` in an applied run without `regionEnd` edits. Otherwise the plans become `SplitAdvice` remarks and the refusal stands.
3. **Edit.** A round takes every ready plan whose copies fit `splitCopies`, clears the attached SSA, inserts the copies (`insertSplitCopies`), and lifts again with the classes the SSA was lifted with.
4. **Colour again.** While split copies exist, `resolveRules` adds `SplitCopyCoalesce`, a pairing row that asks each copy's destination for its source's register, so a copy the colouring does not need ends as `v_mov vR, vR`.
5. **Keep or undo.** A round that colours is applied like any colouring, and after the symbol sync `eraseIdentitySplitCopies` removes the copies left as moves to themselves. When no round colours, `eraseSplitCopies` removes every copy, which gives back the program the pass was handed, and the function is lifted again.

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
        LiveSegment overlap;  // where the two first meet
        bool pinned;          // pinned or held, so no split moves it
    };
    struct Base {
        uint32_t base;
        std::vector<Blocker> blockers;
    };
    RegType regClass;
    std::vector<std::pair<SSAValueID, uint32_t>> members;  // the refused block, each at its offset
    uint32_t width = 0;
    std::optional<uint32_t> ceiling;  // the tightest index a member may occupy
    bool capped = false;              // refused under its ceiling, before the queue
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
    Merge -->|"yes"| MergePlan["merge split, ready"]
    Merge -->|"no"| Capped{"refused under its ceiling?"}
    Capped -->|"yes"| Use["use split: named, not built"]
    Capped -->|"no"| Scan["each base, closest first, until one<br/>a pinned value holds part of"]
    Scan -->|"its blockers all live through<br/>a loop they are defined outside of"| RegionPlan["region split: named, not built"]
    Scan -->|"its blockers all meet the<br/>refused block in one block"| LocalPlan["local split: named, not built"]
    Scan -->|"no base qualifies"| Refused{"was a merge split refused by a rule?"}
    Refused -->|"yes"| RefusedMerge["merge split, with the rule's reason"]
    Refused -->|"no"| None2["none: held by a value that cannot move,<br/>or no kind of split reaches it"]
```

A merge split moves the refused block's own input, so it is tried against every base. The other kinds move what is in the way, so the first base whose blockers all move one way decides among them. When a rule refuses the merge split, the other kinds are still tried: a plan of another kind carries the refused merge split after it, `; a merge split of v40:47 at the end of ^B is refused: <reason>`, and `mergeRefused` counts it for the tally. A named kind records where its copies would go (`SplitPlan::where`): the block a local split meets its blockers in, the header of the loop a region split goes around, or the block of a use split's deepest read. It is priced as a merge split is, so its cost shows whether the copies would run in a loop.

**How a merge split is found**

1. **Rebuild the web** from the SSA: the refused block's merges and their inputs, joined with its tuple runs and affinity sets.
2. **List the candidates:** each pair of an input's definition and the predecessor it comes from. Inputs defined by a merge split copy are skipped, so a split copy is never split again by a merge split. Inputs that are merges or live-ins are skipped too.
3. **Keep a candidate** only when both hold:
   - cutting its edge separates the inputs from the merge, since an input tied to it another way, by a rule's tie or another edge, stays in the web;
   - some base is freed: every blocker there meets only members that leave the web with the copied inputs, and none is live where the copies go.
4. **Price it:** `cost = copies × 10^depth(predecessor)`, the bank model's weight per enclosing loop (`kBankCostLoopWeight`).
5. **Choose:** one that no rule refuses first, then the cheapest, then the lowest value ID, then the earliest definition.

**The rules a merge split must pass**

| Rule | The message when it fails |
| --- | --- |
| the class is VGPR or SGPR | `only VGPRs and SGPRs are split` |
| the predecessor is in no loop body | `^B is in a loop, so the copies would run on every trip` |
| no block of the function ends with EXEC narrowed | `^B ends with EXEC narrowed, so no copy can tell which lanes to move` |
| the copy point is not inside an exec-masked span | `the end of ^B is under a narrowed EXEC` |
| the copy point is not inside an `s_clause` | `the end of ^B is inside an s_clause` |
| every unit has the producer's register recorded | `%N has no register recorded` |
| every unit has arrived: its definition is not a memory read that completes later (`isDSAccess`, `isGlobalMemLoad`, `isGlobalMemAtomic`, `isReturningAtomic`, `isVmemTex`), unless a read of it comes first in the block or in a block that dominates it | `%N may still be arriving from memory (ds_load_b32) at the end of ^B` |

Waits were placed before allocation, for the program's own reads, so nothing would wait for a copy. A copy of a value still arriving would copy whatever the register held. The test `allocation_split_merge_refused_test.stir` shows this rule refusing a copy of a `ds_load_b32`.

When no merge split exists, the reason gets a note:

- `; it is a web, but no copy of an input frees a base`
- `; the inputs of its merges are split copies already`
- `; the inputs of its merges are merges or live-ins themselves`

### 3.5. The copies

| What | How |
| --- | --- |
| instruction | one `v_mov_b32` (VGPR) or `s_mov_b32` (SGPR) per DWORD unit; all units of a tuple at one point, in register order |
| place | at the end of the predecessor, before its trailing branch, or last when it falls through |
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
| the ready plans would pass `splitCopies` | `the splits left would take more than <n> copies` |
| `splitRounds` rounds did not colour | `no round coloured it` |
| the edited program does not lift | `the split program does not lift: <error>` |

- **Giving up.** Every copy is erased and the function lifted again. The first refusal is returned with a line of its own, `split: tried <r> round(s) and <n> copies, then <why>; the copies are removed`, or `split: <why>` when no round ran.
- **A plan not made** is a `did not split <plan>` remark, with the rule's reason, `its copies would take the total past <n> copies`, or `no round is left to make it`.
- **Termination.** Rounds and copies are bounded, and a value a merge split copy defines is never split again by a merge split.
- **Determinism.** Candidates are ordered by a total key (section 3.4) and plans are kept once per subject, so the same input gives the same copies.

### 3.7. Remarks and the report

| Remark | Kind | Text | When |
| --- | --- | --- | --- |
| `SplitAdvice` | analysis | `split advice for <plan>` | `split=report`, or `merges` where it may not edit |
| `SplitAdvice` | analysis | `split advice: merge M (R ready), region .., local .., use .., none ..`, then `; <n> with a merge split a rule refuses` when any are | after the advice |
| `SplitAdvice` | analysis | `split advice: no refusal named a block it could not place, so no split is planned` | a refusal that wrote no advice |
| `Split` | passed | `split in round <r>: <plan>; kept <k>` | a split the colouring kept |
| `SplitNotKept` | missed | `split in round <r>: <plan>; the colouring needed none of its copies, so they were erased` | a split the colouring did not need |
| `SplitNotKept` | missed | `split in round <r>: <plan>; undone, since no round coloured the function` | after giving up |
| `SplitNotKept` | missed | `did not split <plan>; <why>` | a plan not made |

`<plan>` is `describeSplitPlan`. A merge split names its registers and predecessor, a named kind where its copies would go, and a plan with no kind why:

```text
%N (1 unit, capped at v255): merge split of v254 at the end of ^entry, 1 copy, cost 1
%N (1 unit): local split in ^label_ClusterAIDBand, about 2 copies, cost 2; local splits are not built yet
%N (1 unit, capped at v255): use split with its deepest read in ^loop, about 1 copy, cost 10; use splits are not built yet; a merge split of v254 at the end of ^entry is refused: %N may still be arriving from memory (ds_load_b32) at the end of ^entry
%2778 (1 unit): no split, because no kind of split reaches it; it is a web, but no copy of an input frees a base
```

When a round colours, the summary remark ends with `, after <r> round(s) of splitting`, and the report gains `split[rounds=<r> copies=<n> kept=<k> merge=<m>]` with a `round <r>: <plan>; kept <k>` line per split made.

### 3.8. Code map

| Piece | File | Entry points |
| --- | --- | --- |
| advice | `include/stinkytofu/transforms/asm/ra/RegisterAllocator.hpp`, `src/transforms/asm/ra/allocators/GreedyAllocator.cpp` | `SplitAdvice`, `AllocationContext::splitAdvice`, `adviseSplit` |
| planner and copies | `include/stinkytofu/transforms/asm/ra/LiveRangeSplit.hpp`, `src/transforms/asm/ra/LiveRangeSplit.cpp` | `planSplit`, `describeSplitPlan`, `insertSplitCopies`, `eraseSplitCopies`, `eraseIdentitySplitCopies`, `hasSplitCopies`, `splitCopiesByPlan`, `splitCopyCoalesceRule` |
| rounds and remarks | `src/transforms/asm/ra/RegisterAllocationPass.cpp` | `colourFunction`, `colourOnce`, `colourWith`, `SplitRecord`, `emitSplits`, `emitSplitAdvice` |
| marker | `include/stinkytofu/ir/asm/StinkyModifiers.hpp` | `SplitCopyData` |
| configuration | `include/stinkytofu/transforms/asm/ra/RegisterAllocationPass.hpp`, `src/transforms/asm/ra/RegisterAllocationConfig.cpp` | `RegisterAllocationOptions::split`, `splitRounds`, `splitCopies`; `splitName` |
| shared helpers | `include/stinkytofu/analysis/controlflow/Dominance.hpp`, `AllocationConstraints.hpp` | `dominates`, `wavefrontSizeOf` |

### 3.9. Tests

| Test | What it checks |
| --- | --- |
| `tests/unit/ra/LiveRangeSplitTest.cpp` | the planner: merge splits, the legality rules (loop, EXEC, readiness, ties), the advice order, the kinds it only names; copies in and out; rounds through `allocateRegisters`, the copy budget, giving up, and a shadow run |
| `tests/unit/ra/GreedyAllocatorTest.cpp` | advice at the pressure and capped refusals, and none after a colouring |
| `tests/unit/ra/RegisterAllocationPassTest.cpp` | the remarks under `report` and `merges`, a shadow run, and no advice when the chain colours |
| `tests/unit/ra/RegisterAllocationConfigTest.cpp` | the keys, their bounds, and the canonical spelling |
| `tests/filecheck/allocation_split_report_test.stir` | `split=report` advises a merge split and edits nothing |
| `tests/filecheck/allocation_split_merge_test.stir` | one copy colours a refused tie (section 3.5) |
| `tests/filecheck/allocation_split_merge_refused_test.stir` | the readiness rule refuses a copy of a load |

### 3.10. Measurements

**`stinkytofu-opt` on the two MXF8 256×256×256 kernels**, with and without the first iteration's InitC WMMAs: every compacting chain refuses before placing anything. A tie spans 266 registers under a bank-0 ceiling that caps it at 256, so no refusal names a block and nothing is planned.

**The gfx1250 `maf` perf YAMLs through TensileLite** (`bbs`, `f8`, `mxf4`, `mxf8`, `nvf4`), with mode 3, `classes=vs` and `split=merges`. Each kernel was built under each greedy policy alone, with `matrix=pin`, `shape`, `accumulators` and `auto`, and with `noRule=ProducerPinMatrix`:

| | Count |
| --- | --- |
| configurations | 125 |
| colour without splitting | 110 |
| refuse | 15 |
| colour after splitting | 0 |
| plans for the 15 refusals | 18 |
| of which local splits | 15 |
| of which local splits with their copies in the main loop | 10 |
| of which local splits with their copies outside every loop | 5 |
| of which no kind reaches | 3 |
| of which region, use or ready merge splits | 0 |
| with a merge split a rule refuses | 1 |

- **The refused merge split** is for `f8` under `noRule=ProducerPinMatrix,allocator=greedy-compact`. It would copy eight registers at the end of a block in the main loop, which the cold-predecessor rule refuses, so the plan names a local split of about four copies in the main loop instead. Allowed there in an experiment, the merge split took two rounds and 16 copies, and the third refusal was a web no copy of an input frees, so the copies were removed.
- **The local splits outside every loop** are the five for one-register values of `mxf8` under `allocator=greedy`, two copies each, in `^label_ClusterAIDBand`, before the main loop.
- **The local splits in the main loop** are the other ten, for blocks of 8 or 16 registers, with 2 to 48 copies that would run on every trip.
- **The three no kind reaches** are one-register webs: no copy of an input frees a base, and no base's blockers all move one way.
- **No change to a kernel that colours.** The kernels that colour are the same with `split=merges` as with `split=off`.

## 4. Proposals and next steps

### 4.1. Priorities from the measurements

- **Local splits are what the refusals ask for**: 15 of the 18 plans. No measured refusal asks for a region split, the next step in the original order (section 3.1).
- **Most of them would run in the main loop.** Ten of the fifteen put their copies in a main-loop block, on every trip. Only the five for `mxf8` under plain `allocator=greedy`, a policy no shipped configuration uses, sit outside every loop.
- **So build local splits outside loops first, and measure before allowing them in a loop.** Outside loops they reach those five refusals for four copies or fewer. In the main loop a split has to buy more than its copies cost, which only a GPU A/B of the kernel can say.
- **Merge splits inside loops are not enough.** The one merge split found is in a loop, and even allowed there it did not colour the kernel.
- **Three refusals are out of reach of every kind**, all one-register webs.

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

- The planner takes the block that sets `highest` and asks what stops it lower, as for a refusal.
- A split is kept only if the count then reaches the step.
- It comes with region splits, under `split=loops`.

### 4.4. Local split: make room for a wide tuple

An aligned tuple can fail with registers to spare: at its best base, a few units are held by values that overlap it only near its life. The smallest case is an aligned pair in a file of four registers:

```text
r0  r1  r2  r3        the pair needs r0:r1 or r2:r3; a and b block both
 .   a   b   .
split b around the pair's life:   b' = v_mov b  (b' in r3)   ...   b = v_mov b'
```

- **The copies:** each blocker is split around the window where it overlaps the tuple, with one copy before the window and, if it lives on, one after. A blocker that dies inside the window needs only the first.
- **Where:** outside loop bodies by default. Inside one, both copies run on every iteration.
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

These rules hold for every kind. Merge splits enforce the ones marked "today"; the rest are for the kinds not built yet.

| Rule | Why | Today |
| --- | --- | --- |
| only where EXEC is known to be full: not inside an exec-masked span, not in a function with a span that does not close in its block, and at a block's top after anything that restores EXEC there | a `v_mov` moves only the active lanes, and the tie pass has already run | yes, at block ends |
| at a block's end: before the terminator, and before any trailing instruction that narrows EXEC | the same rule at the other end | yes |
| only of a value that has arrived (section 3.4) | nothing waits for the copy | yes |
| at a block's top: after labels and pseudo instructions | a label stays first | not used yet |
| never inside the instructions an `s_clause` covers | a VALU in a clause changes what the clause covers | yes |
| never on a loop backedge; inside a loop body only for a kind that allows it, and only on request | the copy would run on every iteration | yes: no loop bodies at all |
| at a block's end only in a block outside every loop body | it runs once each time that block runs, whichever edge follows, so a critical edge costs no more than any other | yes |
| all of a tuple's units at one point, one `v_mov_b32` per unit for now | a later use reads the run as consecutive registers; `AsmMovePropagationPass` matches only 32-bit moves | yes |
| no copy of a value nothing defines (an undefined live-in) | there is nothing to move | yes |
| SGPR copies (`s_mov_b32`) wherever an instruction may go | scalar copies do not depend on EXEC, and `s_mov` writes no SCC | not yet: they follow the VGPR rules |

### 4.8. Cost and acceptance

The full cost the design calls for:

```text
cost(plan) = Σ over its copies:  units × 10^depth(block) × (1 + msb(copy))
```

- `10^depth` is `kBankCostLoopWeight` per enclosing loop, the weight the bank model gives a block inside loops. This part is built.
- `msb(copy)` is 1 when the copy reads and writes different 256-register banks, so it may need an `s_set_vgpr_msb` of its own. `BankCostModel` can predict it. Not built.
- A copy right before the instruction that reads it adds a VALU dependency the passes after allocation may wait on. Between two equally cheap points, the planner should take the one farther from the reader. Not built: merge splits have one point.

A plan should be kept only when both hold:

- it makes a refused kernel colour, or lowers the declared count across an occupancy step (section 4.3);
- its copies fit the budget: `splitCopies`, and none in a loop body unless asked for.

A split that colours a kernel but buys no wave is not worth its VALU slots under the near-miss trigger.

### 4.9. Planner improvements

| Proposal | Why |
| --- | --- |
| price bank crossings (`msb(copy)`) | a copy between banks can cost an `s_set_vgpr_msb` |
| keep the near-miss and the refusal tallies apart | the two triggers answer different questions |
| a plan for a base that needs two kinds, a region split of some blockers and a local split of others | a base qualifies today only when all its blockers move one way |

The keys for the next steps are reserved: `split=loops` would add region splits and the near-miss trigger, and `split=all` local and use splits.

### 4.10. What splitting cannot do

- **Lower the peak.** Splitting reaches `peak`, never below it. On the MXF8 kernel, whose main loop peaks at 990 against the 512 that two waves allow, no split buys a wave.
- **Move a pin.** A pinned or held register stays where it is. A function live-in can be split after its first read, but the register it arrives in is still taken at entry.
- **Relax a rule.** Every piece still meets alignment, ceilings and ties where it is used.
- **Change the schedule.** Copies go into the final order. A split that would need another order is the scheduler's job; on the gfx1250 perf YAMLs the scheduled order never raises a block's VGPR peak above the order as written.

### 4.11. Testing a new kind

- **The kind itself.** A small function the greedy refuses, or colours above a step, colours after one round, and is verified and destroyed with its copies where the plan put them.
- **Cleanup.** A split the colouring does not need leaves no copy behind.
- **Safety.** No copy lands inside an exec-masked span, in a function with an open span, inside an `s_clause`, or on a backedge, and none reads a value a load is still filling.
- **Termination.** A kernel splitting cannot help stops after `splitRounds`, with the input restored and the first refusal.
- **Determinism.** The same input gives the same copies, also with the tests shuffled.
- **Off by default.** The asm is identical on the A/B corpus, and every kernel that colours is unchanged.
- **Measurement.** Repeat the scan of section 3.10 and update the tally.

## 5. References

- LLVM: [`SplitKit.h`](https://github.com/llvm/llvm-project/blob/main/llvm/lib/CodeGen/SplitKit.h) (`SplitAnalysis`, `SplitEditor`, `ComplementSpillMode`); [`RegAllocGreedy.cpp`](https://github.com/llvm/llvm-project/blob/main/llvm/lib/CodeGen/RegAllocGreedy.cpp) (`trySplit`, `tryRegionSplit`, `tryBlockSplit`, `tryLocalSplit`, `tryInstructionSplit`); [`RegAllocEvictionAdvisor.h`](https://github.com/llvm/llvm-project/blob/main/llvm/include/llvm/CodeGen/RegAllocEvictionAdvisor.h) (`LiveRangeStage`); [`SpillPlacement.h`](https://github.com/llvm/llvm-project/blob/main/llvm/include/llvm/CodeGen/SpillPlacement.h).
- AMDGPU: [`SILowerWWMCopies.cpp`](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AMDGPU/SILowerWWMCopies.cpp); [#117543](https://github.com/llvm/llvm-project/pull/117543), the `LRSplit` flag; [#117544](https://github.com/llvm/llvm-project/pull/117544), split copies in the block prologue.
- Jakob Stoklund Olesen, [Greedy Register Allocation in LLVM 3.0](https://blog.llvm.org/2011/09/greedy-register-allocation-in-llvm-30.html), LLVM blog, 2011.
- B. Boissinot et al., "Revisiting Out-of-SSA Translation for Correctness, Code Quality, and Efficiency", CGO 2009.
- StinkyTofu: [register allocation](register-allocation.md), [the greedy allocator](register-allocation-GreedyAllocator.md), and [Lift Asm registers to SSA](lift-asm-registers-to-ssa-pass.md).
