# Scheduling levers by target

Which instruction-scheduling lever to reach for, on which GPU, and what each one has measured. Read it before you
add scheduling hints, a scheduler strategy or inline assembly to a main loop. The derivation of `std.block.gemm`'s
hot-loop schedule and its per-target A/B are in [gemm-wmma.md](gemm-wmma.md) §Derived hot-loop schedule.

## The levers

| Lever | How to ask for it | What it controls |
|---|---|---|
| Class-based hot-loop schedule | `std.block.gemm` `mainloop{sched = "auto" \| "hotloop"}`; by hand `std.sched.region` / `pattern` / `group` | `sched_group_barrier` sync groups: "n instructions of a class (MFMA/WMMA, DS read, DS write, VMEM read) here". It cannot name which instruction of a class fills a slot |
| Scheduling fence | `std.sched.fence(mask)` (`llvm.amdgcn.sched.barrier`) | stops the machine scheduler moving the classes in `mask` across a point (instruction selection can still sink pure instructions: `language/pitfalls.md` row 32) |
| Machine-scheduler strategy | `jitkc.fn_attr("amdgpu-sched-strategy", s)`: `max-ilp`, `max-memory-clause`, `iterative-ilp`, `iterative-minreg`, `iterative-maxocc` (`coexec` gfx950 / gfx1250 only), or `max-occupancy` (LLVM's default); it also reaches the kernel's device functions. No target sets one | LLVM's whole-function scheduling objective; no per-instruction control |
| IGLP strategy | `std.sched.iglp(n)` (`llvm.amdgcn.iglp.opt`) | LLVM's built-in interleave strategies, designed for MFMA loops |
| Priority | `std.sched.prio(n)` (`s_setprio`) | wave issue priority around a region |
| Inline assembly | `jitkc.asm(text, constraints, {T...}, args...)` | exact instruction order inside the block; LLVM's wait-count and hazard passes do not see into it |

## What to use where

| Target | Default | Try first when the loop is latency-bound | Do not |
|---|---|---|---|
| CDNA (gfx908, gfx90a, gfx942, gfx950) | `sched = "auto"` (the hot-loop schedule from 1024 MMA issue cycles per wave and K tile) | the hot-loop schedule on hand-written MFMA loops (`std.sched.region` with `std.sched.hotloop` counts); fences between k steps | use a class schedule below 1024 issue cycles (0.76-0.94 minima) |
| RDNA (gfx11, gfx12) | no class schedule (`auto` = never); LLVM's default strategy | a scheduler strategy on that one kernel (`jitkc.fn_attr`), timed on its real shapes against the default; keep it only where its tiles do not spill | use the class-based hot-loop schedule; use `iglp(1)`; use `iterative-minreg`; set a strategy for a whole target; hand-schedule a whole loop in `jitkc.asm` |

Whatever the lever, check the code object (`--emit isa`, `tools/isa_stats.py`): spills, occupancy and the loop's
wait counts decide the result more often than the order. Record a win as an ISA rule in the kernel's
`<kernel>.test.json` (`policy/testing.md`) so a compiler update cannot lose it silently.

## Measurements

Test kernel `tests/kernels/gemm_sched/gemm_sched_wmma.jitkc`, f16, 2048 / 4096 / 8192 cubes, five WMMA tiles; every
candidate's output bit-identical to the reference variant; speedup = reference time / candidate time; interleaved
medians. Synthetic shapes: confirm on the engine's real shapes before changing a default.

### Scheduler strategy and IGLP on RDNA (reference: no hints, LLVM's default strategy)

Geometric mean over tiles and sizes, and the worst single case. Variants that spilled more than the reference, or
compiled to an identical object, were not timed. VERIFIED(timing; gfx1151, gfx1101 (V710), gfx1201 (RX 9070 XT)).

| Variant | gfx1151 | gfx1101 | gfx1201 | Worst |
|---|---|---|---|---|
| `max-ilp` | 1.07 | 1.09 | 1.10 | 0.997 |
| `iterative-maxocc` | 1.09 | 1.08 | 1.08 | 0.99 |
| `iglp(0)` | 1.08 | 1.10 | 1.00 | 0.95 |
| `iglp(2)`, `iglp(3)` | 1.03-1.07 | 1.05-1.10 | 1.03-1.18 | 0.85 |
| `max-memory-clause` | 0.99 | 1.01 | 1.05 | 0.97 |
| `iglp(1)` | 1.00 | 1.00 | 0.95 | 0.64 |
| `iterative-minreg` | 0.97 | 0.96 | 0.89 | 0.70 |
| class hot-loop schedule, with any strategy | 0.97-0.99 | 0.98-1.00 | 0.92-0.95 | 0.65 |

- On gfx11 every non-default strategy and `iglp(0)` / `iglp(1)` spilled at 128x64x64 and 128x128x32, and
  `iglp(2)` / `iglp(3)` at 128x64x64, where the reference does not (28-556 VGPRs): those were not timed, so the
  gfx11 columns cover the three smaller tiles (and `iglp(2)` at 128x128x32). On gfx12 the
  reference itself spills there (8-22 VGPRs) and `max-ilp` cuts that to 1-6. VERIFIED(compiler).
- `max-ilp` gave the largest single gain (1.52x, gfx1201 128x128x32 at 8192^3) and never lost beyond noise.
- `iglp(2)` and `max-ilp` move the LDS stores ahead of the global loads in the first k step, behind `loadcnt`
  waits: the order that cost the class schedule 0.63x on gfx1201 (gemm-wmma.md). `max-ilp` still wins overall;
  check the store order when a variant loses on gfx12.

### Scheduler strategy on real engines (RDNA)

The test kernel's gains do not carry over to a target default. Speedup against LLVM's default strategy on
real-model shapes, gfx1101 / gfx1151 / gfx1201: the range of per-GPU geometric means of each engine's best
configuration per shape (what autotune serves), and in brackets the worst single configuration timed against itself;
outputs bit-identical. VERIFIED(timing).

| Engine | `max-ilp` | `iterative-maxocc` |
|---|---|---|
| implicit-GEMM conv, WMMA (forward and backward) | 0.83-0.98 (0.37) | 0.96-1.00 (0.95) |
| weight-gradient conv | 0.88-0.97 (0.28) | 0.90-0.97 (0.30) |
| direct conv, NHWC | 0.97-1.00 (0.81) | 0.96-1.00 (0.68) |
| depthwise | 0.90-1.01 (0.70) | 0.93-1.02 (0.80) |
| grouped conv, WMMA, small groups | 1.06-1.11 on gfx11, 0.95 on gfx1201 | 1.00-1.02 |
| grouped conv, general | 0.93-1.02 (0.80) | 0.95 on gfx1101 (0.88), neutral elsewhere |
| explicit-GEMM conv, 16-bit WMMA tiles | 1.00-1.10 (0.92; 1.29 best, backward on gfx1151) | 0.99-1.02 |
| Winograd forward | 0.97-1.02 (1.26 best, gfx1101) | 1.09 on gfx1101 (1.27 best), neutral elsewhere |
| rmsnorm | 0.98-1.00 | 0.99-1.01 |

- `max-ilp` raises register pressure: at default knobs it spilled grouped conv on gfx11 (8 VGPRs, occupancy 8 -> 5),
  Winograd weight gradient (27 VGPRs) and a narrow weight-gradient kernel (SGPR spills 3-5 -> 65-83), and lowered
  occupancy on several others; those are the large losses. VERIFIED(compiler).
- `iterative-maxocc` keeps occupancy but reorders memory: one weight-gradient configuration ran 18.7 ms by default
  and 56.9 ms under it (gfx1101), consistently across rounds.
- Neither strategy is a target default. A kernel may set one where its own A/B on real shapes wins and none of its
  tiles spill (candidates above: the explicit-GEMM 16-bit WMMA tiles on gfx1151, grouped WMMA conv on gfx11).

### Inline-assembly hot loop on RDNA (reference: no hints)

One `jitkc.asm` block a K tile: the next step's `ds_load_b128` fragment reads spread between the current step's
WMMAs, `lgkmcnt` / `dscnt` waits derived from the issue order, the next tile's LDS stores after the block, at its
front or behind the last step. The loop order in the code object was exactly as written, with no copies or waits
added around the block. VERIFIED(ISA, timing).

| Tile | gfx1151 | gfx1101 | gfx1201 |
|---|---|---|---|
| 128x64x32 | 0.91-1.04 | 0.93-0.99 | 0.90-1.07 |
| 64x64x32 | 0.92-1.05 | 0.95-0.99 | 0.91-0.95 |
| 64x64x64 | 0.99-1.08 | 1.02-1.17 | 0.92-1.00 |

- It wins only where `max-ilp` already wins about as much, and loses on gfx1201 almost everywhere.
- Costs: gfx11 fragments are 8 VGPRs filled by two loads, and AMDGPU inline assembly has no sub-register operand,
  so the fragments must live in a fixed register block declared as clobbers; that block spills 128x64x64 and
  128x128x32. The text and constraint limits of `jitkc.asm` (`language/reference.md`) bound the tile. Wait counts
  and hazards move into the generator: with LDS stores inside the block LLVM dropped its own `lgkmcnt(0)` before
  `s_barrier`, so the block must end with its own wait.
- Use `jitkc.asm` for single instructions LLVM cannot emit and for pinning values, not to schedule a loop.

### Another code generator's class schedule on RDNA

rocKE's WMMA GEMM has the same class-based mechanism (its `wmma_v1` pipeline: `sched_group_barrier` groups, WMMA
in the MFMA class, against its unscheduled `mem` pipeline). Same tile and dtype, f16 and bf16, outputs bit-equal:
128x64x64 1.00-1.06; 128x128x32 0.77-0.89 on gfx1151 and gfx1101 (the schedule spills 3 VGPRs, 7 -> 5 waves) and
0.85-1.00 on gfx1201 (no spill); 64x64x32 0.78 on gfx1201 at 4096^3. VERIFIED(timing). The limit is the mechanism
on RDNA, not one implementation of it.

## Why class schedules fail on RDNA

`sched_group_barrier` fills a group with any instruction of its class, so a pattern cannot say which LDS read
precedes which WMMA; on RDNA the solver put a next-step read into the head group and a WMMA waited on `dscnt 0`.
Forcing an order also keeps two k steps of fragments live: on gfx11 a fragment is 8 VGPRs per lane (16 values
replicated across the half-waves), so the 256-VGPR wave32 file spills first. The scheduler strategies change the
whole function's objective instead, and the register allocator still sees the result.
