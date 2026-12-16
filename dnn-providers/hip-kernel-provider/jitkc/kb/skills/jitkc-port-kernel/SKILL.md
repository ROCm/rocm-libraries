---
name: jitkc-port-kernel
description: Port an existing GPU kernel (HIP C++, a FlyDSL kernel, another DSL's kernel) to a jitkc descriptor + jkl kernel file, keeping its numerics and matching or beating its speed. Use when asked to port, translate, re-implement or bring over a kernel into jitkc.
---

# Port a kernel to jitkc

The original is the oracle: it defines correctness and the performance target. Read `kb/language/descriptor.md`,
`kb/language/pitfalls.md`, and `kb/gpu/<target>.md`; use `jitkc-author-kernel` for the file and test mechanics.
Start with the family's `B/kernels/<family>/NOTES.md` (`kb/policy/notes.md`). When the port is done, add the
kernel to the family's members and its technique row, with the origin cited as repository, path and commit, and
journal any finding the port produced (for example where it beat or lost to the original, and why).

## 1. Extract the contract from the original (no code yet)

| Item | Where it hides |
|---|---|
| params and kernarg order, pointer layouts, strides | HIP: kernel signature; FlyDSL or another DSL: the jit function signature or builder params |
| what is baked vs runtime | template args / constexpr (HIP), `Constexpr` args or spec fields (FlyDSL, other DSLs) → jitkc knobs (`bucket`/`semantic`/`tuning`); runtime ints → params |
| validity rules | `is_valid_spec`, static_asserts, host checks → constraints (knob/target-only) and applicability (per problem) |
| launch geometry | host launch code → `launch.workgroup` (knobs only) and `launch.grid` (workgroups) |
| host-side problem rewrites: a pointwise problem viewed as one long row, folded widths, channels-last operands staged through a transpose | the original's launch and plan path (the functions that build the launch problem from the caller's problem). Each rewrite is a port item, with a host test that checks the extents the kernel is bound with |
| compile-time forms with no config field: variants chosen by arch, dtype or tile shape | `if constexpr` and template selection in the original's kernel entry and its host config resolver; search for functions that return a form or a count from (arch, tile). Each form is a port item even though no config string names it |
| planner-derived counts: split count, blocks per unit, reduce lane groups, register sets | the original's planner functions. Port the function, not the value one measurement chose; a constant where the original derives a count is a gap until measured |
| numerics | accumulation type, conversion points, rounding, fast-math, special values → keep identical |
| fusion points | epilogue functors / prologue transforms → descriptor hooks |

## 2. Build and pin the oracle

- Build both sides for the device's full target ID, as `rocminfo` reports it (`gfx942:sramecc+:xnack-`; on
  gfx1151 the processor alone): HIP `hipcc -O3 --offload-arch=gfx942:sramecc+:xnack- --genco -save-temps orig.hip`
  (single kernel only; never build a large library), jitkc `--target gfx942:sramecc+:xnack-`. A bare processor is
  xnack "any", which changes the code (`gpu/cdna-common.md`, Target ID). FlyDSL or another DSL: use its compile entry point to produce the code object, or a frozen artifact.
- Record the oracle's ISA summary: `python3 B/kb/tools/isa_stats.py orig-*.s --text`.
- Time the oracle on the target shapes under `flock /tmp/jitkc-gpu.lock`; record with `perf_record.py`.
- Capture reference outputs (or keep a CPU reference) for the correctness test.

## 3. Translate structure, not syntax

| Original construct | jitkc |
|---|---|
| `threadIdx/blockIdx/blockDim` | `jitkc.thread_id`, `jitkc.block_id`, `jitkc.block_size` (jkl integer) |
| `if (cond)` on device values | `jitkc.if_(cond, fn)`; values used after it go through `jitkc.var` |
| runtime loops | `jitkc.for_(lo, hi, step, fn)`; loop-carried values as `jitkc.var` |
| `while (cond)`, `break`, `continue` on device values | `jitkc.while_(cond_fn, body_fn)`, `jitkc.break_()`, `jitkc.continue_()` (carried values: `reference.md`); exits that differ between waves must not cross a barrier or an MFMA / WMMA (`pitfalls.md` rows 36-38) |
| C signed `int` index arithmetic (clang emits `add nsw`); C `unsigned` arithmetic that wraps (hashes, RNG, magic division, float bit tricks) | i32 / i64 `+ - *` carry `nsw` by default, as in C, so index math folds constants into `offset:` and pairs LDS accesses as the original does. Code the original computes in `unsigned` and lets wrap goes in `jitkc.ir_flags("wrap", fn)` (or `"nuw"` for an unsigned sum that never passes 2^32); a port of an original compiled without no-wrap flags (MLIR-based DSLs) that must keep its ISA builds the kernel in a wrap scope (`pitfalls.md` row 39) |
| `#pragma unroll` / constexpr loops / static_for | jkl `for` (compile-time unrolled) |
| `#pragma unroll n`, `#pragma unroll 1` / `nounroll` on a runtime or constant-count loop the original keeps a device loop | `jitkc.for_(lo, hi, step, fn, {unroll = n})`, `{unroll = 1}` (the trip count stays visible; an opaque bound also keeps a loop rolled but hides the count, which changes more than unrolling: compare both, `pitfalls.md` row 42) |
| `__shared__ T s[N]` | `local s = jitkc.lds("T", N)` at the top level |
| `__syncthreads()` | `jitkc.barrier()`; use `jitkc.barrier("lds")` when only LDS is ordered |
| vector types (`half8`, `float4`) | `p:load(i, "vec<f16,8>")`, `v:extract`, `jitkc.vec`, `jitkc.splat` |
| builtins / intrinsics (`__builtin_amdgcn_wmma_*`, `__shfl_xor`, `readfirstlane`, `sched_barrier`) | `jitkc.intrinsic("llvm.amdgcn....", T, args...)`; DPP/permlane by their LLVM names |
| atomics | `jitkc.atomic_add(p:at(i), v)` (relaxed, agent scope) |
| templates over dtype | `semantic` knob `dtype` + `${dtype}` in param types |
| DSL helper abstractions (tiles, atoms, swizzles) | small jkl helper functions in the kernel file; keep index math explicit and commented |
| FlyDSL layout algebra | write the resulting index expressions; comment the layout they implement |

Unsupported today (work around or stop): unsigned integer ops, pointer reinterpretation, dynamic LDS, values
escaping bodies without `jitkc.var`, `//` on device values. See pitfalls.md.

## 4. Verify in this order

0. The original's selection log for the target shapes: per shape, the form, the problem view and the planner
   counts it chose. Pin the same choices on the jitkc side; a comparison that does not pin them on both sides is
   not a same-config comparison.
1. Correctness against the oracle on every dtype and shape class (tails, padding, smallest shape).
2. ISA parity on the inner loop: same matrix-op count per iteration, same load widths, comparable waits and
   barriers, no spills where the original has none: `isa_stats.py --diff orig.s port.s --text` (names differ;
   compare the loop counters). Both sides must be built for the full target ID: check the `.amdgcn_target` line
   of each `.s` (or `llvm-readelf -h` of each object). An ISA comparison with a bare target on either side
   compares code the device does not run.
3. Time both interleaved under the lock. A gap with matching ISA points at launch geometry, traversal or
   data placement; a gap with different ISA points at the translation.

## 5. Report

Side-by-side: source size (lines) and structure of the original vs the `.jitkc`, numerics parity, ISA parity
table, times and speedup (oracle time / jitkc time), and every language gap hit (fixed / worked around / open).

## Stop conditions

- Done: correct, ISA parity on the loop, time within noise of the oracle or better.
- Stop: a needed construct is missing from the language and is not a small additive change (write it up as a
  gap with a minimal reproducer); or the original depends on hardware the target lacks (e.g. CDNA-only
  instructions on gfx1151) and needs a redesign rather than a port.
