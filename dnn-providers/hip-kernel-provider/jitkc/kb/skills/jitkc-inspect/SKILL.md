---
name: jitkc-inspect
description: Read what jitkc built for a kernel - BIR, optimized LLVM IR, gfx ISA, the resource block (VGPR, SGPR, spills, LDS, scratch, occupancy) and the jkl source line of each instruction (--debug-lines) - and answer codegen questions without a GPU. Use for "why is this slow/spilling", "what did the compiler emit", "is the loop pipelined", "which line made this instruction", mapping thread-trace stalls to source, comparing two variants, or checking a hypothesis before timing.
---

# Inspect a jitkc kernel

`B` = jitkc root, `BUILD` = build dir. No GPU needed.

## 1. Build all views

```
$BUILD/jitkc compile B/kernels/<family>/<algorithm>/<k>.jitkcd.json --target gfx1151 [--knob k=v ...] [--fusion req.json] \
    --emit bir,llvm,isa -o /tmp/jitkc-<you>-<k>
```

Outputs: `.bir` (what the jkl generator built), `.ll` (after LLVM -O3), `.s` (the code object's code: LLVM's listing
checked against it, or its disassembly when they differ; the first line says which),
`.json` (artifact metadata: `resources`, kernarg offsets, launch, key), `.co`.

## 2. Read in this order

1. **Resources** (stdout JSON or `.json`): `vgpr`, `sgpr`, `vgpr_spill`, `sgpr_spill`, `scratch_bytes` (any
   non-zero spill or scratch is the first problem), `lds_bytes`, `wavefront_size`. Then `; Occupancy:` in the
   `.s` (waves per SIMD; the gfx1151 table is in `kb/gpu/gfx1151.md`). A disassembled `.s` computes the same line
   from the code object's register counts, LDS and workgroup size and the target's register-file facts.
2. **Instruction summary**: `python3 B/kb/tools/isa_stats.py /tmp/jitkc-<you>-<k>.s --text`. Per inner loop:
   - matrix ops vs everything else (VALU per WMMA matters on gfx11: they share the SIMD);
   - global loads/stores by width (b128 for streamed operands; b16/b32 stores mean scattered epilogues);
   - LDS loads/stores by width, and count per WMMA;
   - `s_waitcnt.vmcnt(0)` inside the loop = no overlap of global loads with math;
   - barriers per iteration and `cache_invalidate` (a default-scope barrier on gfx11);
   - `s_delay_alu` density = dependent VALU chains.
3. **The loop itself** in the `.s`: find the label `isa_stats` reports and read the body. Check the order of
   global loads, WMMAs, LDS stores, waits and the barrier against the intended pipeline.
4. **BIR** when the ISA surprises you: it shows exactly which ops the generator emitted (an extra load, an
   unexpected cast, a value recomputed per iteration). jkl control flow does not appear in BIR; only `if`/`for`.
5. **LLVM IR** to see what LLVM simplified or failed to: vectorized loads/stores, hoisting, `select` vs branches,
   alignment on loads (`align 16`).

## 3. Compare two variants

```
python3 B/kb/tools/isa_stats.py --diff base.s cand.s --text
```

Only counters that changed are printed (resources, totals, per-loop counts). Loops are the blocks llc marks
`Loop Header`; `--diff` pairs them by order (`loop0`, `loop1`, ...), so when the candidate changes the loop structure
(e.g. a loop fully unrolled) compare the totals and read each file's `--text` output instead. The key in the compile output
changes with any source edit; same key means same bytes.

## 4. Which jkl line built an instruction

Compile with line tables (`--debug-lines`; the code is byte-identical to the default build, only `.debug_*`
sections are added, and the key differs):

```
$BUILD/jitkc compile <k>.jitkcd.json --target gfx942 --debug-lines -o /tmp/jitkc-<you>-<k>-lines
llvm-objdump -d --line-numbers /tmp/jitkc-<you>-<k>-lines.co        # instructions under "; <file>:<line>"
llvm-dwarfdump --debug-info /tmp/jitkc-<you>-<k>-lines.co            # inline frames: module code -> kernel call line
```

(`llvm-*` from the SDK: `$ROCM_PATH/lib/llvm/bin`.) An instruction built inside a module shows the module line
(`std/mma.lua:120`); its `DW_TAG_inlined_subroutine` gives the kernel line that called the module
(`DW_AT_call_line`), and `llvm-symbolizer --obj=<co> --inlining 0x<addr>` prints both. A `jitkc.func` is its own
function (inline frames at each call with `inline = true`). Line 0 is an instruction LLVM merged from two lines.
`--emit isa` with `--debug-lines` adds `.loc` lines to the `.s`. Line rows come from `jitkc bir --locations`.

## 5. Source lines in a profile

Thread trace and PC sampling attribute to instructions; with line tables the decoder can also name the source.

1. Compile the variant with line tables: `jitkc compile ... --debug-lines -o $W/k-lines` (or set
   `JITKC_DEBUG_LINES=1` where the kernel is compiled, e.g. a hipDNN host: no code change).
2. Run it under `rocprofv3 --att` (thread trace; CDNA, gfx12) or PC sampling from a process that loads the code
   object (`jitkc-tools run` hangs at exit under rocprofv3 because of its compile worker:
   `docs/wip/profiling-design.md` §2.3). Run from the kernel's directory: the file names are relative
   (`gemm.jitkc`, `std/...`) under the compilation directory `.`.
3. Join stalls to lines: the decoder's per-instruction source in `code.json` reads `<module line> -> <kernel
   line>` for module code (`std/math.lua:97 -> ...debug_lines.jitkc:19`, VERIFIED(hw, gfx950)) and the kernel
   line otherwise. `llvm-symbolizer --inlining` gives the same frames for an address.

The addresses match the default build's (same code), so a trace of either build can also be joined to lines
with `llvm-objdump --line-numbers` on the line-table object.

## 6. Questions and where the answer is

| Question | Look at |
|---|---|
| Is it spilling? | `vgpr_spill`, `scratch_bytes`, `scratch.*` ops in isa_stats |
| Are MFMA accumulators in AGPRs, and copied in the loop? | `matrix.dst.agpr` / `.vgpr`, `matrix.srcc.*`, `accvgpr_read` / `accvgpr_write` per loop in isa_stats |
| Will a property stay true? | write it as an ISA rule in `<kernel>.test.json` (`kb/policy/testing.md`): `golden.py check` fails when it breaks |
| Why is occupancy N? | `; Occupancy:`, `vgpr` rounded to the 24-register granule, `lds_bytes` vs 128 KB per WGP |
| Are loads vectorized? | `global.load.b128` / `lds.load.b128` counts; `align` on loads in `.ll` |
| Are LDS reads conflict-free? | compute the byte stride between consecutive lanes; compare with the 128-byte period (`kb/gpu/gfx1151.md`) |
| Does the pipeline overlap? | waits inside the loop and their position relative to WMMAs |
| Did a hook fuse? | `.json` `fusion`; extra ops near the stores; unfused builds must equal the hookless ISA |
| Did a `sched.barrier` work? | instruction order around it (it usually leaves no instruction) |
| Which jkl line built this instruction? | `--debug-lines`, then `llvm-objdump -d --line-numbers` (§4) |

## Stop condition

Answer with evidence: quote the counters and the few ISA lines that decide the question, labeled as
compiler evidence. Do not claim a performance effect from the ISA alone; that needs a timed run.
