# StinkyTofu Configuration via GlobalParameters

Control StinkyTofu behavior through TensileLite's `GlobalParameters` system -- either via `--global-parameters` on the CLI or in the YAML configuration file.

## Quick Reference

| Parameter | Values | Default | Purpose |
|---|---|---|---|
| `StinkyTofuOptLevel` | `0`, `1`, `2`, `3` | `0` | Pipeline optimization level |
| `StinkyTofuDebugLevel` | `0`, `1`, `2` | `0` | Diagnostic output verbosity |
| `StinkyTofuPrintBeforePass` | comma-separated pass names | `""` | Print IR before specific passes |
| `StinkyTofuPrintAfterPass` | comma-separated pass names | `""` | Print IR after specific passes |
| `StinkyTofuDebugPass` | comma-separated pass names | `""` | PASS_DEBUG logging |
| `StinkyTofuVerifyEach` | `0`, `1` | `0` | Verify StinkyTofu ASM IR after every pass |
| `StinkyTofuEnableRemarks` | `0`, `1` | `0` | Emit optimization remarks to stderr |
| `StinkyTofuTimePasses` | `0`, `1` | `0` | Report per-pass wall time to stderr |
| `StinkyTofuModuleOptions` | a dict of module options | `{}` | Set any `ModuleOptions` field, such as `VgprMsbUnusedSlotsDontCare` |

---

## `StinkyTofuOptLevel`

Maps directly to the pipeline's `OptLevel` enum (`O0`--`O3`). Set to `None` in YAML to disable the StinkyTofu feature entirely.

---

## `StinkyTofuDebugLevel`

Debug output is **per-PM** -- the outer PassManager and each ScopeAdaptor's inner PassManager are configured independently.

| Level | Output | Destination |
|---|---|---|
| `0` (default) | Silent | -- |
| `1` | Pass names in execution order | stdout |
| `2` | Initial IR before passes + IR after each pass | per-PM files (see below) |

### DebugLevel 2 file naming

Each PM writes to its own file, named by scope:

| Scope | File prefix |
|---|---|
| Outer PM | `kernel-OuterPM` |
| Single-region adapter | `<groupName>` (e.g. `loopWithPrefetch`) |
| Multi-region adapter | `<group1>+<group2>` (e.g. `loopWithPrefetch+noLoadLoopBody`) |
| Whole-kernel adapter | `wholeKernel` |

Example files for a gfx1250 kernel:

```
kernel-OuterPM-before_passes.txt
kernel-OuterPM-after_passes.txt
loopWithPrefetch-before_passes.txt
loopWithPrefetch-after_passes.txt
noLoadLoopBody-before_passes.txt
noLoadLoopBody-after_passes.txt
loopWithPrefetch+noLoadLoopBody-before_passes.txt
loopWithPrefetch+noLoadLoopBody-after_passes.txt
```

---

## `StinkyTofuPrintBeforePass` / `StinkyTofuPrintAfterPass`

Comma-separated list of pass names (case-sensitive) to selectively dump IR before or after. Output goes to per-PM files using the same naming convention as DebugLevel 2.

These work independently of `StinkyTofuDebugLevel`. When both are set, they compose without duplication. Unmatched pass names are silently ignored.

Pass names target the actual pass (e.g. `CFGBuilderPass`, `StinkyDAGSchedulerPass`), not the `ScopeAdaptor` wrapper. The pass runs inside an inner PM, so the IR dump shows the extracted region, not the full kernel.

---

## `StinkyTofuDebugPass`

Comma-separated list of pass names (case-sensitive). Enables **PASS_DEBUG logging** --
prints pass-internal debug information (e.g. DAG graphs, scheduling decisions) to stderr
for the listed passes.

Unmatched pass names are silently ignored.

**Global scope**: `DebugPass` is a global setting that applies to all PMs regardless of nesting. No per-PM configuration needed.

---

## `StinkyTofuEnableRemarks`

Enables LLVM-style optimization remarks on stderr. Unlike `PASS_DEBUG` (which targets compiler developers), remarks are designed for **kernel developers** who want to understand the quality of generated code without reading raw IR.

Currently the only remark-emitting pass is `LoopRegionRemarkPass`, which reports per-loop:

| Metric | What it means |
|--------|---------------|
| **Region count** | Number of contiguous instruction stretches separated by non-movable side effects. Fewer regions = more scheduling freedom = better performance. |
| **Boundary causes** | What splits each region: `[wait]` (s_waitcnt), `[store]` (global memory store), `[barrier]`, `[branch]`, or `[untokenized_mem]` (ds_read/ds_write/tensor_load without MemTokenData -- these could potentially be made movable by adding token support). |
| **s_nop count** | `s_nop` instructions inserted by InsertDelayAluPass, indicating scheduling couldn't hide latency. Reports count and total wasted cycles. |
| **Branch count** | Branches in the loop body. Too many branches hurt the hardware instruction prefetcher. |

Example output:

```
analysis: LoopRegionRemark: loop 'loopWithPrefetch' summary: 142 insts, 4 regions, 2 s_nop (5 wasted cycles), 3 branches
analysis: LoopRegionRemark:   BB 'loopWithPrefetch_body': 4 regions, 3 boundaries:
analysis: LoopRegionRemark:     [wait] s_waitcnt_vscnt (inst #12)
analysis: LoopRegionRemark:     [barrier] s_barrier (inst #25)
analysis: LoopRegionRemark:     [wait] s_waitcnt_lgkmcnt (inst #38)
analysis: LoopRegionRemark:   BB 'loopWithPrefetch_body': 2 s_nop instructions (5 wasted cycles)
```

**What to do with the output:**

- **High region count**: Look at the `[untokenized_mem]` boundaries -- these are memory operations that lack MemTokenData tokens. Adding token support for these operations would allow the DAG scheduler to move them freely, merging regions.
- **s_nop waste**: Indicates the scheduler couldn't hide instruction latency. Consider reordering independent work to fill the gaps.
- **Many branches**: Consider loop restructuring to reduce branch pressure on the instruction prefetcher.

---

## `StinkyTofuTimePasses`

Prints one report per kernel to stderr after its pipeline finishes, so slow kernel generation can be attributed to individual passes. `stinkytofu-opt --time-passes` produces the same report.

| Column | What it means |
|--------|---------------|
| **self** | Seconds spent in the pass itself, excluding nested passes. Sums to the pipeline wall time. |
| **total** | Seconds including nested passes. For an adaptor (`ScopeAdaptor(...)`, `MainOnlyAdaptor`) this is the whole bucket it wraps. |
| **self%** | Share of the pipeline wall time, by self. |
| **runs** | How many times the pass ran. Passes such as `CFG Builder` run once per scope. |

Rows are ordered by descending self time, so the pass to look at is the first one:

```
===== StinkyTofu pass timing: Cijk_Alik_Bljk_HHS_BH_MT128x128 =====
   self(s)   total(s)   self%   runs  pass
    9.8021     9.8021    62.1      1  StinkyDAGSchedulerPass
    3.1044     3.1044    19.7      1  StinkyWaitCntInsertionPass
    0.9130    14.2140     5.8      3  MainOnlyAdaptor
   15.7902  total
```

A pass that only appears as an adaptor name (e.g. `InsertVgprMsbPass`, wrapped by `createFunctionToModuleAdaptor`) is timed through its adaptor entry, so its self time is the pass's own cost.

---

## `StinkyTofuModuleOptions`

A dict merged into the module options KernelWriter passes to StinkyTofu, applied last, so it sets any `ModuleOptions` field (`bindings/python/Module.hpp`) whether or not it has a parameter of its own.

### `VgprMsbUnusedSlotsDontCare`

On gfx1250, `InsertVgprMsbPass` emits an `s_set_vgpr_msb` before an instruction whose operands need another VGPR bank word. Comparing the whole word, it would write 0 into the slots an instruction does not use, so a `ds_load`, which uses only src0 and dst, would switch away from a WMMA's word even when the slots it reads already hold its banks. With `VgprMsbUnusedSlotsDontCare` on, which is the default, the slots an instruction does not use are don't-care:

- An instruction needs a setter only when a slot it uses holds another bank.
- When it does, and nothing since the last setter has read the slots that must change, that setter is rewritten to give them the new banks instead of a second setter following it. An `s_set_vgpr_msb` that was in the input is never rewritten.
- A new setter keeps the slots it does not set. With no word known, at the start of a block, after a label and after a call, they are written as 0, as before.

The setters then split each block into the longest stretches whose instructions agree on every slot they use, which is as few as that order of instructions allows. So for the same instructions in the same order, it never emits more setters than comparing whole words does.

- An instruction with an operand whose field selects no slot (the WMMA scale operands) still depends on the whole word.
- The scheduler's bank tiebreak and the register allocator's `msb[...]` prediction follow the same rule: a rewritten setter costs nothing. The bank planner (`quadrant=plan`) still prices by the whole word, and so does `EpilogueStoreSinkPass` where it stops an epilogue store before a change of bank word. So it can stop a store where no setter is emitted, and let a store cross a setter emitted between two instructions whose whole words agree.

It is on by default. To give every instruction its whole word, turn it off:

```yaml
GlobalParameters:
  StinkyTofuModuleOptions: {VgprMsbUnusedSlotsDontCare: False}
```

or on the command line, `'StinkyTofuModuleOptions={"VgprMsbUnusedSlotsDontCare": False}'`. It can also be set for one kernel through `StinkyTofuParameters`. `stinkytofu-opt --no-vgpr-msb-unused-slots-dont-care` is the same switch.

Whether the hardware ignores every slot an instruction does not use has not been confirmed for every format. A kernel that fails validation with it on is worth rebuilding with it off.

---

## Usage

### Via CLI

String values require both outer single quotes and inner double quotes (`'Key="value"'`) so that Python's `eval()` parses them correctly. This applies even for a single pass name.

```bash
Tensile.sh config.yaml output/ --global-parameters StinkyTofuOptLevel=3 StinkyTofuDebugLevel=2
Tensile.sh config.yaml output/ --global-parameters StinkyTofuOptLevel=3 'StinkyTofuPrintAfterPass="CFG Builder, StinkyDAGSchedulerPass"'
Tensile.sh config.yaml output/ --global-parameters StinkyTofuOptLevel=3 'StinkyTofuDebugPass="StinkyDAGSchedulerPass"'
Tensile.sh config.yaml output/ --global-parameters StinkyTofuOptLevel=3 StinkyTofuEnableRemarks=1
Tensile.sh config.yaml output/ --global-parameters StinkyTofuOptLevel=3 StinkyTofuTimePasses=1
```

### Via YAML

```yaml
GlobalParameters:
  StinkyTofuOptLevel: 3
  StinkyTofuDebugLevel: 2
  StinkyTofuPrintAfterPass: "CFG Builder, StinkyDAGSchedulerPass"
  StinkyTofuDebugPass: "StinkyDAGSchedulerPass"
  StinkyTofuEnableRemarks: 1
```

---

## Scope

These parameters apply to the **TensileLite/KernelWriter integration path**. For `stinkytofu-opt`, use the equivalent CLI flags (e.g. `--remarks`). See [stinkytofu-opt README](../../tools/stinkytofu-opt/README.md).
