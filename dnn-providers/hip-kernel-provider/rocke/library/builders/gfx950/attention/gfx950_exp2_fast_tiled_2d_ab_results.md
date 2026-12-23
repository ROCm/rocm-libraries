# gfx950 tiled 2D `use_exp2_fast`: paired A/B results

Measured scope: forward attention through the rocKE tiled 2D kernel on one gfx950 node
(256 CUs, `gfx950:sramecc+:xnack-`), bf16 and fp16, head sizes 64, 128 and 256, paged K/V
cache, causal masks, single-sequence and multi-sequence prefill, sliding window, sinks and
one-token register-P decode. The only difference between the two arms is the spec field `use_exp2_fast`:
the baseline arm takes P and alpha of the online softmax through the guarded `exp2`, the
treatment arm through the single-instruction `exp2_fast`. Both arms passed an on-silicon
numeric gate against an fp32 reference in every measured run. This file records how the
selection layer's default for the knob was decided; it is a result record for these
measured configurations, not a general performance statement.

## Method

- **Arms.** Baseline: `_tiled_spec_from_problem(problem, "gfx950")` with the knob off.
  Treatment: the same call with `overrides={"use_exp2_fast": True}`. The harness asserted at
  export and again at run time that the two specs differ in that one field, and that the
  kernel names and code objects differ. A third arm, the baseline code object loaded a second
  time, was the noise control (its bias to the baseline stayed below the smallest cohort effect).
- **Launch.** The production helpers: `_tiled_cache_key`, `_get_2d_launch_meta`, `_attn_values`
  and the kernel launcher, on a paged K/V cache in random page order, with the node's CU count
  set on the problem so that routing matches the device.
- **Compiler.** LLVM flavor llvm22 through COMGR for the LLVM-direct route, and hipcc for the
  specs the selector compiles through the HIP C++ route. The HIP lowering of `math.exp2_fast`
  is `__builtin_amdgcn_exp2f`, one `v_exp_f32`; knob-on code objects built with the library's
  own lowering match the ones measured, instruction for instruction.
- **Numeric gate.** Relative L2 error and the repo's element-wise attention tolerance against
  an fp32 reference on sampled rows of up to three sequences (first, middle, last), finite
  output checked on the whole tensor, before and after timing, for every arm. No arm failed it.
- **Timing.** A fresh process per attempt (13 attempts for the prefill cohorts, 5 for decode),
  a discarded cold run, then three rounds of the mirrored orders `A B A'` and `A' B A`. Clocks
  were not pinned. One paired value per mirrored half: the log of the geometric mean of the two
  baseline loads minus the log of the treatment time. Per shape: median ratio with a
  distribution-free 95% confidence interval from order statistics. Per cohort: the median of
  the shape medians with a 10,000-resample bootstrap interval over shapes.
- **Decision rule.** A cohort's default flips only if its median-ratio interval lies above 1.0
  and no shape in it has an interval wholly below 1.0. The default is turned on for the
  resolved kernel bodies the cohort's shapes resolved to, and for no other body. Two
  properties of a body are not part of its identity here: the group size of the head size
  128 interleave body (measured at group sizes 1, 4, 5, 7, 8 and 16, ahead at every one),
  and the 64-bit K/V addressing flag, which no measured body used and which the selector
  keeps off. The sliding-window body and the register-P decode bodies are on at the group
  size they were measured at only. Both arms ran every body with the selector's own wave
  hint and compile route, so a problem that pins `waves_per_eu` or `compile_backend` gets
  the knob off. The selector's list of measured bodies is held by a grid
  test (`test_knob_on_resolves_only_measured_bodies`).
- **Cohorts.** The 2026-09-02 Solera export and the epic's bench-set list were not reachable;
  the shapes are an in-tree substitute: model-shaped single-sequence and multi-sequence prefill
  groups, the gpt-oss sink prefill rows, the unified-attention prefill bench rows (bf16 and
  fp16 at head size 128, bf16 at head size 64), the head size 256 prefill rows, a head size 128
  sliding-window pair and one-token decode at head sizes 64, 128 and 256. Comparisons with the
  epic's tables are limited accordingly.

## Result per dispatcher cohort

The selector can only act on the resolved spec body, so the measurement cohorts are regrouped
by body. Ratio is baseline time over treatment time (above 1.0: the knob is faster).

| Dispatcher cohort (resolved body) | Shapes | Median ratio | 95% interval | Shapes win / neutral / loss | Default |
|---|---|---|---|---|---|
| Head size 128, single-sequence prefill, softmax-MFMA interleave body at block size 16 and 64, no sinks, bf16 and fp16 (fp16 at block size 64 only); the 100 shapes are 98 without a window (20 bf16 at block size 16, 40 bf16 and 38 fp16 at block size 64) plus the two-shape bf16 sliding-window pair, which this row pools | 100 | 1.051 | 1.047 to 1.055 | 100 / 0 / 0 | on |
| Head size 128, same body, fp16 only (all measured at block size 64) | 38 | 1.044 | 1.041 to 1.056 | 38 / 0 / 0 | on |
| Head size 64 prefill, bf16, group size 8: block size 32 combo (with and without the fast K/V descriptor), single-sequence block size 16 sink combo with and without a window; LLVM-direct and hipcc routes | 36 | 1.178 | 1.138 to 1.225 | 36 / 0 / 0 | on |
| Head size 64, hipcc route only | 13 | 1.299 | 1.281 to 1.342 | 13 / 0 / 0 | on |
| Register-P body, bf16, one-token decode: head size 64 at block size 16 and group size 8, head size 128 at block size 64 and group size 4, head size 256 at block size 64 and group size 8 | 15 | 1.042 | 1.031 to 1.061 | 12 / 3 / 0 | on |
| Head size 128, multi-sequence prefill (transposed body, no interleave) | 18 | 1.005 | 0.984 to 1.010 | 11 / 0 / 7 | off |
| Head size 256 prefill (mask phase split, hipcc) | 3 | 1.097 | 1.073 to 1.109 | 3 / 0 / 0 | off |

- **Head size 128 multi-sequence prefill** stays off. The interval contains 1.0 and seven
  shapes are slower: winners and losers share one kernel, so no predicate on the resolved spec
  separates them (the selector never reads the sequence length). On the hipcc route the
  treatment kernel uses more vector registers.
- **Head size 256 prefill** stays off although its timing is ahead: the treatment output was
  not bitwise equal to the baseline on ordinary random inputs (one bf16 ulp on a handful of
  elements, identical in every attempt), which fails the contract below.
- **Head size 128 sliding window** is a two-shape bf16 measurement (block size 16,
  window 4096, group size 4) that met the rule on its own and is also pooled into the first
  row above, so the sliding-window case of the
  interleave body is on for bf16 at block size 16 and group size 4 only. fp16 with a window,
  and a window at block size 64 or another group size, were not measured and stay off. fp16
  at block size 16 was not measured either.
- **Bodies the knob stays off for because they were not measured.** The head size 64 block
  size 16 prefill bodies that are not the single-sequence sink combo (multi-sequence
  prefill, the 16x16 P-through-LDS sink and window body, group size 1), the sink combo at a
  tile size other than the measured one (64 without a window, 128 with one), the head size
  64 block size 32 combo with sinks or a window, register-P prefill at any head size,
  one-token decode at block sizes or group sizes other than the measured ones, head size 128
  interleave with sinks, 64-bit K/V addressing, and non-default masks (top-left alignment, a
  right bound).
- **Specs the knob stays off for.** ALiBi, softcap, QQ bias, additive bias, FP8 K/V storage
  and LSE output: their numerics with the knob were checked (see below) but their timing was
  not measured, and a default flips only for a measured cohort.

## Correctness

- **Contract.** `exp2_fast` equals `exp2` bit for bit for every argument at or above -126, and
  returns zero where `exp2` would return a value below 2^-126. The online softmax only ever
  gives `exp2_fast` arguments that are `<= 0` or `-inf`.
- **bf16 V bound.** The flush drops terms `p * V` with `p < 2^-126`, so knob-on `O` differs from
  knob-off by at most `(keys seen) * 2^-126 * max|V|` per element, below 2^-42 for `|V|` up
  to 2^64 and 2^20 keys; an fp16 V (at most 65504) cannot move an output at all. The bf16
  bodies rely on that bound as a precondition, not as a property of every bf16 input: with
  `|V|` near 2^127 and a key 127 log2 units below the row max, the guarded `exp2` keeps an
  O(1) term and the knob drops it, at the P sites and at the alpha site alike. The numeric
  test file checks the bound on silicon for a head size 64 combo, a head size 128 interleave
  and a one-token decode body, at `|V|` = 2^64 and 2^127.
- **Bitwise.** With the knob on, the output matched the knob-off output bit for bit on every
  measured shape except the three head size 256 prefill shapes.
- **Stress.** Inputs that drive exponent arguments below -126 (ALiBi over a long range,
  logits scaled by a power of two with and without softcap, sinks with a window that leaves
  leading tiles masked) stay within one ULP of the output dtype.
- **Wider sweep.** The repo's other gfx950 tiled 2D numeric test files, run with the knob
  forced on for every spec they build (additive bias, FP8 K/V, LSE, window, sinks), met their
  tolerances, including the LSE tolerance;
  the failures in that run were the same ones the knob-off run has (no HIP headers on the node
  for the hipcc additive-bias cases).

## Static artifact

Per iteration of the KV loop the guard disappears: every exponential loses its `v_ldexp_f32`
and two of its `v_cndmask_f32`, and `v_exp_f32`, `v_mfma`, `s_waitcnt` and `ds_read` counts
are unchanged. Vector register use drops on the LLVM-direct route in most measured bodies;
one head size 64 combo shape at the 128-register cap gains two spills and is still faster, and
the head size 128 multi-sequence hipcc kernel uses more vector registers. Counters on six
representative prefill shapes show vector-ALU instructions falling while MFMA instruction
counts stay equal, so the kernels are not MFMA-bound at these shapes. The ISA diff covers
prefill shapes of each prefill cohort; the counters cover only those six shapes (no fp16
head size 128, head size 64 AITER-row, sliding-window or head size 256 shape), and no
register-P decode shape was profiled.

## Limits and caveats

- Clocks were not pinned; the paired, mirrored design and the noise control are the mitigation.
- The cohort list is a substitute for the epic's (above).
- The sibling knobs (permlane32 swap, lazy rescale, boundary-tile masking) were absent in both
  arms; whichever lands next re-runs its A/B on top of this default.
- FP8 K/V, ALiBi, softcap, QQ-bias, additive-bias and LSE timing, fp16 outside the head size
  128 interleave body, and fp16 decode were not measured.
- Raw per-attempt data and the harness are kept in an approved internal record, not in this
  repository. This file carries the cohort table and the ISA and counter summaries as a
  result record; the ticket asked for sweep tables and ISA diffs on the ticket instead, and
  the repository copy is a recorded deviation (the harness is not in the repository either).
- No comparison against another attention implementation is recorded here.
