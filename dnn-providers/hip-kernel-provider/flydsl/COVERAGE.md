<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier:  MIT
-->

# What the FlyDSL packs cover

Built once for each of two LLVM generic targets -- `gfx11-generic` (RDNA3 /
RDNA3.5: gfx1100–gfx1103, gfx1150–gfx1153) and `gfx12-generic` (RDNA4: gfx1200,
gfx1201) -- and shipped to every member, and once for each of the CDNA targets
gfx90a, gfx942 and gfx950: **RMSNorm forward**, inference and training (90 kernel
objects per target, §1–§2), and **RMSNorm backward** (63 per target, §2a); and on the two
RDNA families **SDPA forward**, prefill and decode engines (428 objects on `gfx11-generic`,
308 on `gfx12-generic`, §5); on `gfx12-generic` also **AOTriton's gfx1201 kernel** as an
engine of its own (256, §5.6). Every target also ships the keep-mask writer and the head-dim
padding copy (one object each); §6.2 has the per-target ledger.
**SDPA forward on CDNA** (§7) is three engines -- the generic kernel's prefill, gfx950's
dual-wave kernel and the split-KV decode -- built per arch for gfx950, gfx942 and gfx90a
from FlyDSL's own CDNA kernels, and on gfx950 **SDPA backward** (§9, 2,699 object files; the split engine also on gfx942 and gfx90a, 509 each, on gfx11-generic, 533, and on gfx12-generic, 674). Every graph a pack accepts is
computed by one of its objects; everything else is **declined**, so another
engine gets the plan.

Concrete **gfx1250 forward attention** is covered separately in [§10](#10-sdpa-forward-on-gfx1250):
the general engine, the AITER-derived prefill engine and their two helpers.

That last point is the design rule this whole file exists to document. The
kernels are pre-built HSACO — [`FlydslRmsNormNative.cpp`](../src/engines/kernel_ingestor_engine/packs/FlydslRmsNormNative.cpp)
cannot change what they compute, only decide whether they are the right thing to
run. So every condition below is enforced by *refusing*, never by adapting. A
matcher that stretched to accept a near-miss would compute the wrong answer
silently; one that declines it costs a fallback.

---

## 1. The 90 forward instances

Generated from [`generators/_instances.py`](generators/_instances.py), which is
the single source of truth — the compiler, the packer and the descriptor emitter
all read it, so adding an instance is a row there rather than an edit in three
places that can disagree. The rows are the product of four axes:

| Axis | Values | Knob |
|---|---|---|
| x/y dtype | bf16, f16, f32 | `dtype` |
| gamma | x's dtype, or f32 beside bf16/f16 | `scale_f32` 0 / 1 |
| phase | inference, or training that also writes inv_rms | `store_rstd` 0 / 1 |
| width | generic (`N` read at run time), or baked at 2560, 3072, 3584, 4096, 5120, 6144, 7168, 8192, 12288, 16384 | `N` |

Per phase: 3 + 2 generic objects (one per dtype and gamma form) and 2 dtypes × 2 gamma
forms × 10 baked widths, so 45; doubled for training, 90. Names gain `_f32scale1` and
`_rstd1` only when those knobs are set, so the inference objects keep their names. The
f32-gamma form reads gamma as f32 beside bf16/f16 x and y (the kernel's
`weight_dtype_str="f32"`): the mixed form cuDNN and PyTorch commonly send. f32 has no
baked tier because baking was measured for bf16 only (below) and an f32 baked tier
never was. An f32 object with `N` baked in would not take the 128-bit fast path (16-bit
elements only), but it would run the unrolled compile-time-`N` loop rather than the
generic one, which is where five of the ten 16-bit baked widths get their gain.
`block_threads` is single-valued
today: it is launch geometry, not correctness, so a second value only earns its
6 extra objects once benchmarking says it wins somewhere. It stays in the knob
dict so the descriptors and the matcher already carry the axis when it grows.

### Why these widths

By measurement. Each candidate width was timed baked against the generic tier (kernel
time from the profiler, bf16, M = 4096 and 16384) on gfx90a, gfx942, gfx950, gfx1201 and
gfx1100, and kept where baking gained at least 15% on at least two of them. Every baked
width gained on all five, by 1.2–4.2×. 3584 (Qwen2-7B) predates the measurement.

**Widening it is cheap, and is not a coverage fix** — every other `N` is already
served, by the generic tier. Adding a width buys speed on that width, nothing
else.

### Why the two tiers exist

FlyDSL's vectorized 128-bit path caches tiles in a Python list of registers,
which only exists while the tile loop is unrolled, and unrolling needs a
compile-time count. So the fast path **genuinely cannot take a runtime `N`** —
the tier split is forced by the kernel, not chosen for convenience. The fast path
only runs when `N` is a multiple of its 2048-element tile, though, so of the baked
widths only 4096, 6144, 8192, 12288 and 16384 use it; 2560, 3072, 3584, 5120 and 7168
run the scalar loop unrolled at their compile-time `N`, and were still measured
≥ 1.2× faster than the generic tier. The baked list is chosen by that measurement,
not by which widths reach the fast path.

The generic tier is the vendored runtime-`N` variant (modification 1 in
[`kernels_src/kernels/norm/rmsnorm_kernel.py`](kernels_src/kernels/norm/rmsnorm_kernel.py)):
it reads `N` from the input tensor descriptor and predicates the tail, so one
binary covers every width at the cost of the fast path.

Both tiers stay in the candidate set when both apply — the matcher admits both
for a baked width, and the tie is broken by ranking, not by refusal.

Which one wins is expressed purely as **data**. `IKernelHeuristic::rank` orders
`score desc → priority desc → kernelId asc`, and `flydslRmsNormScore` returns
`kernel.priority` unchanged rather than inventing a second opinion — so each row's
`priority` in `_instances.py` (`PRIORITY_SPECIALIZED` 100, `PRIORITY_GENERIC` 10,
carried into each object's descriptor) *is* the ranking, decided at the first
comparison (100 > 10, baked before generic). The later tiebreaks never come into play here,
which is the point: selection is authored in the descriptors and refined by the
autotuner, not computed from the shape. A score derived from the shape would
also make the winner cache's key insufficient.

### The gap that is deliberate: N ≤ 2048

`RMSNORM_SMALL_N_THRESHOLD = 2048`, and 2048 is **absent** from the specialized
list on purpose. At or below that width `build_rmsnorm_module` does not
specialize the kernel above — it returns `_build_rmsnorm_large_m_small_n_module`,
a *different* kernel with a different ABI (an extra `m_in` kernarg) and a
different launch geometry (grid divided by `BLOCK_M` rather than one block per
row). Asking for `N=2048` here would not produce a specialization of this kernel
at all.

That path is worth having — it is upstream's large-M/small-N specialization —
but it is a second launch record, so it lands as its own instance family rather
than hiding inside this one. **Until then small `N` is served by the generic
tier**, correctly but without the specialization. The generator asserts the
Python threshold and the table's constant still agree, because drift there is
the kind that produces a correct-looking object dispatched with the wrong grid.

---

## 2. What a graph must be

Two matchers run, in this order.

### Graph-scoped — `flydslRmsNormGraphMatches`

Evaluated once per graph. Every one of these is a hard refusal.

| Condition | Why |
|---|---|
| Exactly **one node**, and its attributes are `RMSNormAttributes` | Each kernel serves one complete graph. `RMSNormAttributes` is its own union arm, so matching it is the whole node-type test — there is no mode enum to disambiguate it from layer norm. |
| No `bias_tensor_uid` | Every instance was compiled with no bias term and adds nothing after scaling. |
| `inv_rms_tensor_uid` present exactly when `forward_phase == TRAINING`; otherwise NOT_SET or INFERENCE | A training graph wants the statistic even when it forgot to name the tensor, and one that names it outside training asks for an output cuDNN's semantics do not produce: both decline. inv_rms must be FLOAT, x's rank, x's extent on every row axis and 1 on every normalised one, packed, 4-byte aligned: the `store_rstd` objects write one f32 per row. The kernel matcher pairs `store_rstd` with it. |
| Node compute type `UNSET`, `FLOAT`, `HALF` or `BFLOAT16` | The kernels accumulate in f32, which is at least the precision any of these asks for; any other (e.g. `DOUBLE`, `INT32`) asks for one they do not provide. |
| x, scale, y all present and all **device operands** | Not virtual, not pass-by-value, not ragged (no `ragged_offset_tensor_uid`): the kernel reads each through a pointer as a dense tensor. |
| x, scale, y each declare an alignment that is a multiple of 16 bytes (the schema default) | The fast path copies 128-bit vectors from each operand's base, and the backend enforces only the alignment a graph declares. |
| x and y one dtype, in {`BFLOAT16`, `HALF`, `FLOAT`}; gamma in that dtype, or `FLOAT` beside `BFLOAT16`/`HALF` | Each object reads x and writes y in one element type, and reads gamma in that type or, for the `scale_f32` objects, as f32. |
| x, y rank ≥ 2; scale rank ≥ 1; `dims` and `strides` both present and equal length | Rank ≥ 2 so there is a row to reduce over. The matcher runs on an *unvalidated* graph, so it must be total against null or mismatched dims. |
| `sameShape(x, y)` | |
| x, y, scale all **packed row-major**, ignoring the stride of any axis of extent 1 | The innermost stride is a compile-time literal 1 in the kernel and has no descriptor slot, and the launch passes the width as the row stride. The check is stronger than the descriptor strictly needs — it could carry a padded row stride — but it is what makes collapsing rank > 2 to (M, N) sound, since one row stride has to describe all the leading axes at once. An axis of extent 1 is never stepped along, so its stride is not checked: hipdnn_torch describes an `F.rms_norm` weight with stride 0 on its unit axes, and the data SDK's packed test exempts them the same way. |
| rows > 0 and columns > 0, and every element of x, y and gamma within 2³¹ − 1 bytes, and in training inv_rms's 4 bytes per row too | Each operand is one buffer view with 32-bit byte offsets; the bound counts bytes, so f32 reaches it at half the elements. Gamma is bounded on its own columns times its own element size, inv_rms on its row count times 4: at width 1 and 16-bit x, inv_rms reaches the bound before x does. |
| gamma **encodes the normalised shape** as the frontend reads it: the normalised axes are the longest trailing run where gamma's extent equals x's (never axis 0), and gamma is 1 on every axis before it | Any other shape would be a broadcast the kernel does not perform. The rule of `validateScaleNormalizedShape` in the frontend, but for rank: a gamma of lower rank than x, which the frontend rejects, is aligned at the innermost axis with its missing leading axes read as 1, so the matcher stays total. |
| epsilon is one scalar: present, with dims, and extent 1 on every axis | The kernel takes one f32; a tensor of more elements would be read as its first. |
| epsilon is runtime-user-supplied, **or** a finite, non-negative f32 | See below. |
| The graph is not override-shape | Rows and width are bound from the graph's shapes at prepare, which an override-shape graph may replace at execute. |

Rank > 2 is accepted, not rejected: the axes before the normalised run collapse to
a row count and the run itself to the width, both sound because x is packed. So a
rank-4 graph with a `(1,1,1,N)` scale is a match, with packed strides or with stride
0 on its unit axes; so is cuDNN's layout, `x {B*S, D, 1, 1}` with
`scale {1, D, 1, 1}` (D rows wide, not 1), and a multi-axis normalised shape such
as `x [8, 4, 1024]` with `scale [1, 4, 1024]` (8 rows of 4096, served by the
baked N = 4096 instance).

Before the matcher runs, the ingestor compares the graph's schema floor with the
engine's: the UED declares `sdk_version` 1.2.0, so a runtime pass-by-value
epsilon reaches the matcher. A graph that declares a non-default tensor
alignment needs 1.3.0 and is declined there.

On success it binds `flydsl_rmsnorm.{x,scale,epsilon,y}.uid`, a training graph's
`flydsl_rmsnorm.inv_rms.uid`, plus `.rows` and `.columns`, so nothing downstream
re-derives them from the graph.

### Kernel-scoped — `flydslRmsNormKernelMatches`

Evaluated once per candidate kernel, against the KMD metadata:

- `scale_f32` must be 1 exactly when gamma's dtype differs from x's (f32 beside
  bf16/f16), so an object reads gamma in the type it has.
- `dtype` metadata must equal the graph dtype's kernel spelling. This function
  is the one place the two vocabularies meet — descriptors say `bf16`/`f16`/`f32`,
  the flatbuffer enum says `BFLOAT16`/`HALF`/`FLOAT`.
- The baked `N`: `GENERIC_N_SENTINEL = 0` admits any width; any other value is
  admitted only when it equals the bound `columns`. A real graph never has a
  zero-width normalised axis, so the value is free to carry the sentinel.

### Epsilon, a kernel argument

Epsilon is the kernel's last argument, an f32 (vendored modification 4), so one
object serves every value: PyTorch's 1e-5, vLLM's and HF's 1e-6, and `eps=None`
(f32's machine epsilon) alike.

- A graph that **bakes** its epsilon into the op-graph is matched for any finite,
  non-negative f32, and declined otherwise (negative, NaN, infinite) — falling
  through to another engine rather than failing the plan build.
- A graph that **defers** epsilon to execute cannot be inspected then, so
  `launch()` checks the resolved value the same way and throws
  `HIPDNN_PLUGIN_STATUS_INVALID_VALUE` on one that is not usable.

---

## 2a. The backward pack — `hipkernel:flydsl_rmsnorm_bwd`

[`FlydslRmsNormBwdNative.cpp`](../src/engines/kernel_ingestor_engine/packs/FlydslRmsNormBwdNative.cpp),
63 objects per target from the vendored two-stage builder
([`kernels_src/kernels/norm/rmsnorm_bwd_kernel.py`](kernels_src/kernels/norm/rmsnorm_bwd_kernel.py),
two recorded modifications). Each object holds two kernels: the partial kernel walks
the rows with `programs` blocks of 512 threads, writes dx, and leaves one f32 dgamma row
per program in the workspace; the reduce kernel, named by `reduce_symbol`, sums those
rows into dgamma in gamma's dtype. **dgamma is deterministic**: no atomics, and the same
program count and row order on every launch of a plan.

| Axis | Values |
|---|---|
| x/dy/dx dtype; gamma | as the forward: bf16, f16, f32; gamma in x's dtype or f32 beside bf16/f16 |
| width | baked at 1536, 2048, 2560, 3072, 3584, 4096, 5120, 6144, 7168, 8192, 12288, 16384 (16-bit), or a **bounded** generic tier: `n_max` 1024, 8192, 16384 |

The generic tiers bound the width instead of taking any: the partial kernel holds each
thread's dgamma columns in registers across rows, so `n_max` sizes them. 1024 → ~22
VGPRs, 8192 → ~115, 16384 → ~240, none spilling VGPRs; 32768 spills, so wider graphs
are declined. (No shipped object spills VGPRs or uses scratch; the `n_max` 16384 partial
kernels on the CDNA targets spill a few SGPRs — 15–16 on gfx90a, 3 on gfx942/gfx950 —
into VGPR lanes.) The narrower tier ranks first. Baked widths were chosen by the same
measurement as the forward's and gained 1.2–8.4× on all five archs; 128, 512 and 1024
stay generic (within ~25%).

**Program count** follows upstream's selector: one per CU below 2048 rows on the vec8
path (1024 otherwise), 1.5 per CU above it on the vec8 path, 2 per CU otherwise, never
more than the rows. The workspace is programs × N × 4 bytes. Measured against a flat 2
per CU on gfx90a/gfx942/gfx950: within 2% almost everywhere, up to 10% faster at
4096 × 8192. An **atomic** dgamma (upstream's other builder) was measured and not
shipped: 2.6–90× slower at large M from contention, and its small-M edge was inside
host launch overhead.

**The graph matcher** takes one RMSNormBackward node: no dbias; compute type `UNSET`,
`FLOAT`, `HALF` or `BFLOAT16` (as the forward); every operand a device operand (not
virtual, pass-by-value or ragged); x, dy, dx one dtype; gamma and dgamma one dtype, x's
or f32 beside 16-bit x; dx shaped as x and dgamma as gamma; inv_rms one f32 per row (the
forward's rule); every row operand and gamma/dgamma packed and 16-byte aligned; gamma
encoding the normalised shape; every element of x, dy and dx within 2³¹ − 1 bytes (the
forward's row-operand bound), and inv_rms's 4 bytes per row within it too (the backward
matcher does not bound gamma or dgamma bytes);
not override-shape. **The kernel matcher** pairs dtype and gamma
form, and serves a baked width exactly or a generic one up to its `n_max`.

---

## 3. Out of scope

Not gaps to be filled before this ships — each is something the shipped objects
do not compute, declined rather than approximated.

| | Why, and what handles it |
|---|---|
| **Bias, dbias** | No instance has the term; neither upstream backward builder computes dbias. |
| **Backward wider than 16384** | The bounded generic tiers stop there (§2a). |
| **dtypes other than bf16 / f16 / f32** | fp8 and the rest are not built. Declined on dtype in both matchers. |
| **Other mixed dtypes** (y unlike x; a 16-bit gamma unlike x; a 16-bit gamma beside f32 x) | Only an f32 gamma beside bf16/f16 x and y has objects. |
| **Non-packed / padded / transposed operands** | Innermost stride is a literal 1 with no descriptor slot, and the launch passes the width as the row stride. Unit axes are exempt (§2). |
| **Rank < 2 on x or y** | No row to reduce over. |
| **Gamma that does not encode a normalised shape** (e.g. `[1,2,1,3]` against `[1,2,3,3]`) | Not a broadcast the kernel performs; the frontend rejects it too. |
| **Multi-node graphs, fused add+RMSNorm** | One node per kernel. Fusion would be its own pack. |
| **Architectures outside gfx11-generic, gfx12-generic, gfx90a, gfx942 and gfx950** | Objects ship for the gfx11 generic family (gfx1100–gfx1103, gfx1150–gfx1153), the gfx12 one (gfx1200, gfx1201), and the CDNA targets gfx90a, gfx942 and gfx950. gfx1170/gfx1171 belong to `gfx11-7-generic`. With `GPU_TARGETS` naming no arch we ship kernels for, the integration reports dormant at configure time and stages nothing — it does not fail, and it does not silently produce an empty shard. Adding a family is a regeneration ([REGEN.md](REGEN.md) §3), not a code change. |
| **Ops other than RMSNorm** | Not these packs': `OPS` in `_instances.py` holds RMSNorm forward and backward, the SDPA forward families (§5, §7) and the SDPA backward ops (§9), each engine its own. |

---

## 4. Where each claim is checked

| Claim | Checked by |
|---|---|
| The 153 objects per target (90 forward, 63 backward) are what the pinned toolchain produces | [REGEN.md](REGEN.md) §2 — SHA256 against `manifest.json` |
| Descriptors agree with the objects they describe | `gen_descriptors.py --check`, run by the build before staging |
| Each object is built for the target its directory names | `gen_descriptors.py --check` reads `amdhsa.target` and, for a generic target, the ELF machine |
| Every member arch's shard holds exactly the checked-in objects | `tools/check_shards.py`, run by the build after the product pack |
| The vendored sources match upstream but for recorded modifications | `tools/diff_upstream.py` ([REGEN.md](REGEN.md) §5) |
| The pack ships the generic tier for every dtype and gamma form and the specialized tier for the 16-bit ones, every kernel declares the 9-slot signature (epsilon last), and the engine's schema admits runtime epsilons | `TestFlydslRmsNormPacks` — and the shard census that runs it, which fails when the suite is green against an empty shard |
| The pack ships the backward tiers per form, each object names its reduce kernel, and every kernel declares the 15-slot partial signature | `TestFlydslRmsNormBwdPacks` and its shard census |
| The accept/refuse rules above hold | The matcher suites in `TestFlydslRmsNormEngine.cpp` and `TestFlydslRmsNormBwdEngine.cpp`. `TestFlydslRmsNormGraphMatcherRefusal` and `TestFlydslRmsNormBwdGraphMatcherRefusal` hold one host refusal case per gated field — forward: y dtype, shape and strides, pass-by-value operands, a second node, an alignment that is not a multiple of 16, strides of the wrong length, an inv_rms alignment that is not a multiple of 4; backward: dy and dgamma shape, per-operand packing, alignment and virtual-ness, two nodes. `TestFlydslRmsNormKernelMatcher` and `TestFlydslRmsNormBwdKernelMatcher` test each width rule in both directions (served and refused). The GPU suites there check y, inv_rms, dx and dgamma against host references and dgamma's determinism |
| Every staged object computes what its name says | `TestGpuFlydslRmsNormObjects` (`TestFlydslRmsNormObjects.cpp`): launches each object by name through its pack's dispatch handler against an f64 host reference, into NaN-prefilled outputs, with a different scale per row, the backward twice and compared bit for bit. `Standard/...OnePerForm` runs one object per (dtype, gamma form, inv_rms, tier), the case every PR runs; `Full/...Every` runs all 153 objects of the device's target, in the full tier only |
| The baked tier is faster than the generic one where both apply | `Full/TestGpuFlydslRmsNormTiers` (wall-clock comparison), full tier only |
| A device case cannot pass by skipping on an arch FlyDSL ships for | Each GPU case that finds its objects unstaged **fails** on an arch the build ships FlyDSL for, and skips only on other arches |
| `gen_descriptors.py --check` and `tools/check_shards.py` still refuse a tampered tree | CTest `hip-kernel-provider-flydsl-drift-guards-quick` and `hip-kernel-provider-flydsl-drift-guards` (pytest, `flydsl/tests/test_drift_guards.py` and the rest of `flydsl/tests`): copies the content tree and one packed shard, breaks one thing at a time, and requires each check to refuse it. Host-only; the row/pin checks run in quick, the content-backed checks in standard |

Tiers (`HIP_KERNEL_PROVIDER_test_categories.yaml`, matched on the GTest full name
`Suite.Case` or `Prefix/Suite.Case/Param`):

| Tier | Runs |
|---|---|
| quick | Host unit tests only. Excludes every FlyDSL device suite (`TestGpuFlydsl*` and `IntegrationGpuFlydsl*`, bare or behind any instantiation prefix), every `Standard*`, `Comprehensive*` and `Full*` instantiation, and four host checks that read the staged shard: `TestFlydslSdpaBwdPhiloxForward*`, gfx1200/gfx1201 `TestFlydslSdpaBwd*` and `TestShippedEnginePredictors` run from standard, and the `TestFlydslSdpa*KnobTuples` census entries run from comprehensive (`HKP_PACK_test_categories_external.yaml`) |
| standard | Quick plus the FlyDSL device suites: `Standard*` instantiations and the unprefixed `TestGpuFlydsl*` / `IntegrationGpuFlydsl*` cases, plus the standard-tier external host suites above. Excludes `Comprehensive*`, `Full*` and the `TestFlydslSdpa*KnobTuples` census entries |
| comprehensive (nightly) | Standard plus the `Comprehensive*` instantiations and the `TestFlydslSdpa*KnobTuples` census entries. Excludes `Full*` |
| full | Everything not disabled |

A FlyDSL device suite that is parameterized takes its tier from the instantiation prefix, one
of `Standard`, `Comprehensive` or `Full`, so no FlyDSL device test runs in quick. The five
FlyDSL external integration lanes (`hipkernel_flydsl_*_test_categories_integration.yaml`)
register standard, comprehensive and full only: they have no `quick` or `ffm-quick` category.
The standard tier is the pre-merge one. Its device cases run small shapes that give one
signal per feature (about 1.5 s per case or less, except the per-object suites
`TestGpuFlydslSdpaObjects` and `TestGpuFlydslSdpaBwdObjects`, whose docblocks state the cost
of one launch per form or per representative object); the comprehensive tier holds the rest
of each sweep and the large shapes, with these exceptions. Standard CDNA cases built on
`cdnaStandardSpec()` run 8 query and 2 KV heads, not the model shape's 32/8.
Sixteen of them have no comprehensive twin and so run only that shape in every tier:
`NonCausalMatchesTheReference`, `CausalMatchesTheReference`, `AppliesAScaleValue`,
`ReadsARuntimeScaleAtExecute`, `ServesAnOddGroupSizeAtARaggedLength`,
`WritesTheLogSumExpOfEachRow`, `ServesCrossAttentionWithBottomRightCausal`,
`ServesTheDeprecatedCausalBooleansAlone`, `ServesMoreQueriesThanKeysWithRowsNoKeyReaches`,
`ServesSlidingWindowsAtHeadDim64And256`, `ServesHalfAtHeadDim128`, `ReadsVThroughItsOwnLayout`,
`WritesTheLseThroughItsOwnStrides`, `ServesBhsdLayout`, `AddsABiasPerHead` and
`ServesADiagonalThatShowsEveryKeyOnTheNonCausalObjects`. In 11 cases with a comprehensive
twin the twin runs the complementary points, so 21 standard points are not repeated at the
model shape (`ServesSlidingWindows`, `ServesHeadDimsBetweenTheBuiltOnes`,
`AddsABiasAtEveryHeadDim`, `AddsABiasThatMasksWholeTilesWithNegativeInfinity`,
`AddsABiasInsideASlidingWindow`, `DecodesPaddedBatchesWithSplitKeys`,
`DecodesWithSplitKeysAndPackedGroups`, `ServesAWidthInsideABucketThatIsNotAPowerOfTwo`,
`ServesHeadDim256WhereShipped`, `ServesPackedQkvViews`,
`AddsAPaddingMaskWithBottomRightCausalCrossAttention`). The frontend `EncoderWindowPacked`
runs 96 x 96 with window 24/23 only.

Which GPUs run which tier in CI (`.github/workflows/therock-multi-arch-ci.yml` and
`therock-multi-arch-ci-nightly.yml`):

| Tier | Linux | Windows |
|---|---|---|
| standard (every PR) | gfx94X | gfx110X |
| comprehensive (nightly) | gfx94X | gfx1151 |

Both workflows build gfx950, but its hip-kernel-provider test jobs do not run in this
repository's CI: at the pinned TheRock family matrix gfx950 tests only on submodule bumps (a
pull request touching `projects/hipblaslt/` adds a hipBLASLt-only gfx950 presubmit job), so
the pre-merge gfx950 jobs run none of these suites and the nightly has no gfx950 test
shards. No CI tier tests gfx90a, gfx120X (gfx1200, gfx1201) or gfx950 either, and no Linux
gfx110X lane runs the
nightly. A case demoted from standard to comprehensive therefore no longer runs on gfx90a,
gfx120X or Linux gfx110X in CI (an accepted gap), and gfx950's CDNA objects (the dual-wave
kernel among them) are covered only by device runs outside CI, in either tier: the cases
that are the only coverage of a feature stay in standard, and the CDNA objects on gfx90a
and gfx950 and the gfx12 RDNA prefill, decode and aiw objects are otherwise covered by device
runs outside CI. An RDNA comprehensive case runs nightly on gfx1151 and not on gfx110X; both
are `gfx11-generic` and load the same objects (REGEN.md, "Why `gfx11-generic`"), so the
nightly runs the moved RDNA cases on the objects gfx110X ships, on another member of the
family. A runner that fails to stage the provider's content loads no FlyDSL descriptor set,
so a shard that lands there fails its RDNA cases instead of running them.

The FlyDSL SDPA forward cases in standard and in comprehensive:

- `Standard/TestGpuFlydslSdpaObjects.*/OnePerForm` launches one object per form. On the RDNA
  prefill and decode engines and the CDNA generic one it runs the bf16 non-causal forms, minus
  the forms `isNightlyForm` names; the dual-wave, CDNA decode and aiw engines run every form.
  `Comprehensive/TestGpuFlydslSdpaObjects.*/OnePerNightlyForm` runs one object of each form
  `isNightlyForm` names: every f16, f32 and causal form of those three engines; of the bf16
  non-causal ones, on RDNA the V-mask pairs, a bias with a sink, a generic tier or a V head dim
  of its own, a split V on prefill, and the generic decode tiers that split four ways; on CDNA
  a split V beside a bias, a bucket or a V mask (`isNightlyCdnaForm`). `Full/...Every` runs all
  objects.
- Each feature keeps one standard dispatch case per family, and the frontend lanes keep
  theirs (`IntegrationGpuFlydslSdpaFrontendFeatures` / `IntegrationGpuFlydslSdpaFrontendParity`:
  left-only windows, V heads of their own, the parity extras, head dims off 8, dropout under
  padding and over packed sequences, ragged origins). Standard on both families: ragged
  per-batch origins (`PacksSequencesAtOriginsInAnyOrder`, `MirrorsSequsedKAtKeyOriginsInAnyOrder`),
  packed dropout (`DropsPackedSequencesWithTheDenseMask`: on CDNA the unmasked bit-for-bit mask
  and the bottom-right GQA case with the undropped LSE; on RDNA prefill and aiw every case but
  the one-signed values), P rounding (`KeepsOUnbiasedOverOneSignedValues` at bf16 with no mask,
  the shape a truncated P fails; RDNA decode's `DecodesOUnbiasedOverOneSignedValues` runs every
  shape), the sharp softmax (`HoldsAotritonsBoundAtScale1Point2` at bf16: CDNA head dims 64 and
  256, RDNA head dim 64 without a mask and top-left causal and head dim 256 without a mask, which
  a truncated P still passes, §5.7), large logits (`KeepsLargeBf16ScoresFinite`) and determinism
  (`GivesTheSameBitsOnEveryLaunch`, its dual-wave shapes small and gated on the build shipping a
  dual-wave kernel for the device), at `cdnaStandardSpec()` or the other small shapes of the
  suite.
- `Comprehensive/TestGpuFlydslSdpaCdnaComprehensiveTier`,
  `Comprehensive/TestGpuFlydslSdpaRdnaComprehensiveTier`,
  `Comprehensive/TestGpuFlydslSdpaAiwComprehensiveTier` and
  `Comprehensive/TestGpuFlydslSdpaAiwClassesComprehensiveTier` (the `TEST_P` cases of those
  suites in `src/tests/engines/kernel_ingestor_engine/packs/` are the list; the aiw class suite
  is in `TestFlydslSdpaAiwClasses.cpp`, the others in `TestFlydslSdpaCdnaEngine.cpp` and
  `TestFlydslSdpaRdnaEngine.cpp`): a feature's other dispatch cases and the rest of
  a sweep whose standard case runs a few points of it (where a case's name appears in both the
  dispatch and the comprehensive suite, the comprehensive one runs the shapes, head dims, dtypes
  or values the standard one leaves out: for `HoldsAotritonsBoundAtScale1Point2` f16, head
  dim 512 and causal at 256; for `KeepsValuesAtKeysNoRowSeesOutOfO` the infinities beside the
  NaN; for packed dropout the one-signed values and the f32 cases). The large dual-wave shapes
  of `GivesTheSameBitsOnEveryLaunch` and `ServesHeadDim256OnTheDualwaveKernel` run here on
  every device whose build ships a dual-wave kernel.
- `ComprehensiveThd/IntegrationGpuAsmSdpaForwardRagged`: the ASM group-mode kernels over
  packed sequences without a mask (the bottom-right causal cases run in every tier).
- Frontend lane groups with a `Comprehensive*` counterpart: `StandardPaddedDropout` /
  `ComprehensivePaddedDropout`, `StandardPackedDropout` / `ComprehensivePackedDropout` (the
  top-left cases with a keyless batch or sequence), `StandardOddHeadDims` /
  `ComprehensiveOddHeadDims` (head dim 23 packed, head dim 37 in f32, Q/K 64 with V 37),
  `StandardBackfill` / `ComprehensiveBackfill` (f32 with lengths). The
  `StandardDualwaveHeadDim256` cases run small shapes on gfx950, the arch they are pinned to;
  `ComprehensiveDualwaveHeadDim256` runs the large shapes on every arch (gfx950 on the dual-wave
  kernel, the others on their first-ranked engine). `StandardAotriton` runs the large-value cases
  everywhere and `AotritonScale1Point2HeadDim512` on gfx9; `ComprehensiveAotriton` runs the
  latter on the other arches, and `ComprehensiveAotritonCausal` runs
  `AotritonScale1Point2HeadDim512Causal` on every arch.

---

## 5. SDPA forward — `hipkernel:flydsl_sdpa_rdna` and `hipkernel:flydsl_sdpa_rdna_decode`

Two engines, one kernel family each: the prefill kernel below, and the split-KV decode
kernel (`flash_attn_decode_rdna.py`; the GQA group packed into 16-row tiles, the keys
split across workgroups, a merge kernel in the same object), with its own argument list,
launch and workspace. Both apply the same graph matcher (`FlydslSdpaRdnaCommon.hpp`), so
they accept the same graphs; each kernel matcher declines only what its kernel cannot
compute. Which engine runs a graph both serve is the engine-level heuristic's (UHD) to
decide, or autotune's — no rule here prefers one.

The prefill kernel is FlyDSL's RDNA4 flash-attention forward from AITER, ported to the
gfx11 WMMA ABI and widened so a handful of objects cover many shapes
([`kernels_src/kernels/attention_rdna/flash_attn_func_rdna.py`](kernels_src/kernels/attention_rdna/flash_attn_func_rdna.py),
whose header lists every modification). The native halves are
[`FlydslSdpaRdnaNative.cpp`](../src/engines/kernel_ingestor_engine/packs/FlydslSdpaRdnaNative.cpp)
and
[`FlydslSdpaRdnaDecodeNative.cpp`](../src/engines/kernel_ingestor_engine/packs/FlydslSdpaRdnaDecodeNative.cpp).

### 5.1 What is baked, and what is not

| Baked per object | Runtime kernel argument |
|---|---|
| dtype (`bf16`, `f16`) | batch |
| `head_dim` | `seq_len_q`, `seq_len_kv` — independently, any value |
| causal variant: a right bound is applied, or not | query heads, and the GQA/MQA group size |
| schedule: tile (`block_m` 64 or 128, `block_n` 32), output-column split (`dv_split`), head-dim pairs (`hd_pair`) | every operand's (batch, sequence, head) stride |
| whether an additive bias is applied (`has_bias`) | the bias's (batch, head, query, key) strides — 0 on a broadcast axis |
| whether an attention sink is added (`has_sink`) | the sink's head stride, and its dtype (bit 32 of the stride argument set for a FLOAT sink, kernel modification 31, clear for a 16-bit sink in the query's dtype, modification 33; hipDNN passes either) |
| | softmax scale |
| | `right_bound`, `left_bound`, diagonal alignment |
| | whether to write the LSE output, and its strides |

So the instance key is `dtype × head_dim × causal × has_bias × bias_q`, and every axis
it enumerates is **model-determined**, never request-determined. That is what
keeps the specialized table at 48 rows — each cell below is one object without a bias,
one with an f32 bias and one with a bias in the query's dtype (the MLA, sink and generic
objects below are beside it):

| | `head_dim` 64 | `head_dim` 96 | `head_dim` 128 | `head_dim` 256 |
|---|---|---|---|---|
| bf16 | causal, non-causal | causal, non-causal | causal, non-causal | causal, non-causal |
| f16 | causal, non-causal | causal, non-causal | causal, non-causal | causal, non-causal |

The schedule is launch geometry, chosen per class by measurement; the dispatcher
reads it from the metadata. Each schedule below was measured against the one it
replaced on the same inputs, correct to the same error, and kept only where it
won:

| Class | `block_m` | `dv_split` | `hd_pair` | Why |
|---|---|---|---|---|
| `head_dim` 64, no bias | 64 | 1 | 0 | twice the workgroups of a 128-row tile, with Q still in registers |
| `head_dim` 128, non-causal, no bias | 64 | 1 | 0 | the same; most visible on short and BHSD-layout prefill |
| `head_dim` 96; 128 causal or with a bias; 64 with a bias | 128 | 1 | 0 | a 64-row object here has to re-read Q per K-step to fit, which costs more than the tile saves |
| `head_dim` 256 | 64 | 1 | 1 | head-dim pairs, below |

`head_dim` 256 is a schedule of its own (kernel modifications 13 and 18). Up to
128 each wave holds its Q rows and every O accumulator in registers; at 256 those
two alone would fill the 256-VGPR file. So two waves share each 16 query rows:
each computes QK^T over half of the head dimension, re-reading its half of Q one
K-step ahead, the two halves are summed through LDS, and each accumulates half of
O's columns. QK^T is computed once per row, at 256 threads per workgroup. (The
earlier schedule split the output columns across two workgroups that each
recomputed the whole of QK^T.)

**Every other head_dim** that is a multiple of 8, up to 256, is served by a
generic tier (kernel modification 15): seventy-two more objects, bf16 and f16 ×
causal × largest head (64, 96, 128, 160, 224 or 256) × without a bias, with an f32
one and with one in the query's dtype. The actual
head_dim is a runtime argument; Q and K columns past it are zeroed as they load
and O columns past it are not stored, so the tensors are read exactly as wide as
they are. A generic object computes at its largest width, so the tiers are cut
where the odd head dims models use fall: 40, 48 and 56 run at 64; 72, 80 and 88
at 96; 136 to 160 at 160 and 168 to 224 at 224. The tier up to 64 uses a 64-row
tile, as the specialized `head_dim` 64 does (at 96 and 128 a 64-row tile measured
slower or mixed, so those keep 128); the tiers above 128 use head-dim pairs, as
the 256 object does; the 256 tier also splits its columns across two
workgroups (`dv_split` 2), because its masked loads on top of the pair schedule do
not fit the register file in one. They rank below the specialized objects, each
narrower tier above the wider (`priority` 40, 30, 20, 15, 12, 10), so under the static
order 64/96/128/256 run their own object and the narrowest generic tier takes the rest
(autotune, timing every candidate, may find otherwise). A bias
on such a head runs on its tier's bias objects, so every head_dim the generic tiers
serve takes a bias as the specialized ones do, with the same results (§5.7). Each bias
object keeps its plain twin's schedule, but for the tier up to 64, which takes the
128-row tile the specialized `head_dim` 64 bias object was measured to need.

**A V head dim apart from Q/K's** (PyTorch's memory-efficient SDPA admits any pair; MiniCPM3's
96/64, say) runs on twelve **pair tiers** (`v_mask`, kernel modification 32): bf16 and f16 ×
causal × largest head 64, 128 or 256, on those generic tiers' schedules, no bias or sink. Their
runtime head_dim argument carries Q/K's width in its low 16 bits and V's in its high 16, each a
multiple of 8 up to the tier: Q and K are zeroed past Q/K's, V past V's, and O is stored to V's.
They serve only pairs whose widths differ (V narrower or wider), so no equal-width graph gains a
candidate, and they rank below every generic tier, the narrower first (`priority` 8, 7, 6); the
exact MLA 192/128 objects outrank them at their own pair. Their registers equal their generic
tiers' (no spill). Past 256 on gfx11 nothing serves a pair (AOTriton's gfx11 cap); on gfx12 §5.6's
padded tiers serve every pair to 512. The plain generic tiers are byte-identical with the switch
in the source.

The causal variant is the one that applies a right bound — top-left or
bottom-right causal, and any band to the right of the diagonal. It is two
objects rather than a runtime flag because it changes the loop: it bounds the
KV loop at the diagonal and skips fully masked tiles, and the non-causal one
carries a V prefetch across iterations that the causal one drops for register
pressure. Everything else about the mask is a runtime argument, served by both.

**Decode** has its own 116 objects per target (`hipkernel:flydsl_sdpa_rdna_decode`; bf16 and f16 × causal ×
`head_dim` 64, 96, 128, 256, two generic tiers and a generic tier up to 512, each without a
bias, with an f32 one and with one in the query's dtype, plus the wide 576/512 and 512/512
objects and the sink objects at 64 and 128, with either bias too), from a kernel
written for it
([`flash_attn_decode_rdna.py`](kernels_src/kernels/attention_rdna/flash_attn_decode_rdna.py)).
The prefill objects give a decode step 128 query rows of which one is used, and read
each KV head once per query head. The decode kernel packs the query heads of one KV
head (the GQA group) and the query positions into 16-row tiles, one workgroup per tile,
so a graph reads each KV head once per tile rather than once per query head. Its objects
without a bias take as many 16-row tiles as the grid's second dimension holds (65,535),
so they also claim graphs with far more than a decode step's `(Hq / Hk) × Sq` rows, where
the prefill objects, which share each K/V tile across 128 rows, are usually faster; which
engine runs such a graph is autotune's (UHD's) to decide. The bias objects take one tile
(16 rows): at `head_dim` 128 and up they already fill the register file, and a tiled
launch's row index spills. It splits the keys a row can see --
from the window's edge to the diagonal -- across workgroups, which the dispatcher
sizes to the device: two workgroups per unit the device reports, because RDNA reports
workgroup processors of two CUs each; and merges the splits by their LSEs with a
second kernel compiled into the same object. Their `priority` (150) ranks them only
within the decode engine; it does not compare them with the prefill objects, which are
another engine's. At `head_dim` 256 two workgroups share
each split's rows, one per half of the output columns (`dv_split` 2), to fit the
register file. The bias objects read the same broadcast bias
as the prefill ones, each lane its own (head, position) row of the GQA group's slice.
Every other head_dim that is a multiple of 8 runs on a generic decode object -- up to
96, above it up to 256 with the column split, and past 256 up to 512 with the columns split
four ways (kernel modification 30; no bias, no sink) -- that reads it at runtime and never
fetches the K and V columns past it, so a step moves only the bytes its head has (an
up-to-128 tier does not fit the register file), with or without a bias (a bias object
taking one tile, as at a specialized head_dim). Within the decode engine they rank
below the exact objects, the narrower tier above the wider (`priority` 145, 140, 135).
The tier up to 512 is the only RDNA object for 264-504 on gfx11 (on gfx12 §5.6's padded tiers
serve them too); it serves any query length at decode-tile speed. A K or V column past the
runtime head_dim reads at its slice's own end, past the buffer's range, so the hardware
returns zeros with no select after the load (modification 30): with the selects the tiers
below use, the gfx11 build spilled 5 VGPRs. It is slower than the exact 512/512 objects at
the same width (§5.8, deferred item 9).
On gfx11 the f16 objects still spill 1 VGPR, accepted for that class only
(`_SPILL_ALLOWANCE` in `gen_sdpa_rdna_decode.py`); the bf16 ones and gfx12's spill none.
K and V with different head counts stay on the prefill objects. A split launch takes
workspace (a partial O, the row max and the row sum per split, so the merge weighs each
split by its key count even when a bias near the dtype's lowest value puts every max far
below zero); one split writes O directly.

### 5.2 What a graph must be

One SDPA-forward node, and:

| Condition | Why |
|---|---|
| Q, K, V, O present, rank 4, device operands, **not ragged** but in compact THD on §5.6's objects (§5.9), each declaring 16-byte alignment; no two elements of O at one address | The RDNA kernels read each through a pointer as a dense batch; a ragged (THD) operand would be read as one. Rows move as 16-byte vectors from each base, and many workgroups write O at once. |
| One dtype for all four: `BFLOAT16` or `HALF`, or `FLOAT` on the prefill engine (§5.11) | One element type throughout. RDNA has no f32 WMMA operand form, so f32 runs as exact f32 FMAs on the prefill engine's f32 objects (kernel modification 34), with `mma_core_mode` unset or `FLOAT`, no sink, and Q's slice under 2 GiB as well as K's and V's (counted in 4-byte elements); the decode and aiw engines decline it. |
| Head-dim stride 1 on all four; other strides positive | A head dim that is not a multiple of 8 runs on padded copies on the prefill and aiw engines (§7.12). Each lane reads a row's head-dim values as one contiguous vector. Every other stride is a kernel argument, so BSHD, BHSD and packed-QKV views are all served, at any row pitch: rows that start 4- or 8-byte rather than 16-byte aligned (a pitch that is not a multiple of 8 elements, which §5.6's and §7's objects decline) read and write right on gfx11 (`TestGpuFlydslSdpaRdnaDispatch.ReadsAndWritesRowsAtAPitchNotAMultipleOf8`, against hipDNN's CPU reference). |
| K and V share batch and sequence; K has Q's head dim; O is Q's shape with V's head dim; V's head dim one an object bakes: equal to Q/K's, 128 with Q/K 192 (MLA prefill), or 512 with Q/K 576 (absorbed-MLA decode); or, on a pair tier, any multiple of 8 up to it apart from Q/K's | No broadcast. The graph matcher admits any V head dim, narrower or wider than Q/K's (§5.6's padded tiers take both at runtime); each RDNA object's kernel matcher then requires its baked `head_dim_v`, a generic tier's V is its runtime `head_dim`, and a pair tier's (`v_mask`, kernel modification 32) is a runtime width of its own, which differs from Q/K's. The MLA objects bake both head dims (kernel modification 20). |
| `Hq % Hk == 0` and `Hq % Hv == 0`; K and V may differ in head count | The K head and the V head are each the query head divided by its own group size. |
| Any `right_bound` ≥ −1 and `left_bound` ≥ 1 or −1 at either named `diagonal_alignment`, or the deprecated causal booleans (not both) | The kernel applies the reference's two-sided rule (`CpuFpReferenceSdpa` `isMasked`) directly. `left_bound` follows cuDNN: `L` keeps the `L` keys ending at the diagonal, so the kernel is handed `L − 1`; `left_bound` 0 keeps none and declines. A boolean sets `right_bound` 0 unless the graph sets one: `causal_mask` at the stored `diagonal_alignment` (bottom-right when it says so), `causal_mask_bottom_right` always bottom-right. An alignment the schema does not name declines, boolean or not. |
| Scale: `attn_scale_value` (finite, \|scale\| ≤ 2²⁰: zero and negative included), a pass-by-value scalar tensor, or absent | Absent is 1.0, cuDNN's default, which hipDNN's references apply too. Every FlyDSL SDPA family serves the same range (`FlydslSdpaShared.hpp` `isServableScale`, `MAX_SOFTMAX_SCALE`), as PyTorch and AOTriton take any scale: at most 2²⁰ in magnitude, beyond which each family overflows f32 at a different point, so all decline alike; NaN and ±inf decline. The RDNA prefill and decode objects without a bias keep their running max over unscaled scores and fold the scale into the exponent, which holds only for a positive, normal scale (`rawScoresServe`): a negative one reverses the order and turns a masked score's −inf into +inf, and zero (or a subnormal one, which flushes to it) turns it into NaN. Their bias objects scale first and mask after, so a graph without a bias whose scale -- a value or a constant tensor -- is zero, negative or subnormal runs on the query-dtype bias objects, reading a zero bias the engine writes into its workspace on the launch stream, at stride 0 on every axis (`runsOnAZeroBias`; packed sequences too). No object changed: such a graph pays what a bias object costs over its plain twin (§6.2), where scaling before the max in the plain objects would have cost every positive-scale graph a multiply per score. Where no bias twin serves the graph (the 576/512 and 512/512 decode objects; and on gfx11 a `head_dim` of 264-504 past one 16-row tile, since the bias objects of the decode tier up to 512 take one tile, §5.4) such a graph declines. The aiw objects scale every score before the max (correction (b)) and take any such scale on their plain objects. A pass-by-value scale is read from host memory at launch, after the object was chosen: one outside the range is refused there, and so is a zero, negative or subnormal one on a plain RDNA object (a bias object or an aiw object takes it). |
| Stats, if requested: a named f32 `[B, H, Sq, 1]` device tensor, 4-byte aligned, positive strides on its axes longer than 1, no two elements at one address | The kernel writes the natural-log LSE of the scaled scores there, through its strides. |
| Bias (`attn_mask`), if present: an f32 device tensor, or one in the query's dtype, declaring 16-byte alignment, of rank 1–4 whose dims, right-aligned to `[B, H, Sq, Skv]`, are each that extent or 1; positive strides on real axes; one (batch, head) slice under 2³⁰ elements | Added to the scaled scores before the mask, as the reference does; a size-1 or absent axis broadcasts. The kernel reads it through a 32-bit buffer descriptor with 32-bit offsets. A declined bias is logged by the graph match the RDNA prefill, decode and aiw engines share: `flydsl_sdpa_rdna declined the graph [bias]`, naming the slice's elements against the 2³⁰ − 1 limit when that check failed, and the bias operand when another bias check did. Pinned by `TestFlydslSdpaRdnaBiasDeclineLog`. |
| `Sq`, `Skv` < 2²⁹; one (batch, kv head) slice of K or V under 2 GiB (and of Q, for f32); grid under 2³¹ workgroups, and under 2³² work-items on each axis (workgroups times workgroup size) | int32 mask arithmetic, and 32-bit bounds-checked buffer descriptors. HIP rejects a launch whose work-items on an axis pass the dispatch packet's 32-bit grid size. |

Any sequence length is correct: K and V reads past `seq_len_kv` return zero and
every such score is masked, so nothing is padded and nothing pads the softmax.
A row no key reaches — a narrow window, or bottom-right causal with more
queries than keys — gets O = 0 and LSE = −inf, as the reference defines it.

**Graph schema.** Before a matcher runs, the ingestor declines a graph whose schema floor
(hipDNN's `computeMinimumEnginePluginApiVersion`) is above the engine's UED `sdk_version`.
Every FlyDSL SDPA forward engine (RDNA, aiw and CDNA alike) declares **1.6.0**
(`K_CU_SEQ_LEN_MIN_API_VERSION`). The matchers handle the graph properties through that floor:

| Schema | Field | Gate |
|---|---|---|
| 1.1.0 | graph `is_override_shape_enabled` | declined (`usesUnreadSchemaFields`): no matcher sees the execute-time shapes |
| 1.2.0 | tensor `is_runtime_pass_by_value` | the scale tensor must be one (`isServableScaleTensor`); a Philox seed or offset may be (`isServablePhiloxTensor`); every other tensor declines one where it is read (operands, LSE, bias, sink, lengths, offset tables, RNG dump) |
| 1.3.0 | tensor `ragged_offset_tensor_uid` | Q/K/V/O: compact THD or cuDNN's packed form, else declined (§5.9, §7.10); the LSE: packed through Q's table or dense; every other tensor declines it |
| 1.3.0 | tensor `alignment` | `declaresAlignment` wherever a device tensor is read: Q/K/V/O and the bias 16 bytes, LSE, lengths, offset tables, RNG dump and the (FLOAT) sink 4 (a 16-bit sink 2), seed and offset on the device 8 |
| 1.4.0 | tensor `ragged_offset_multiplier` | a ragged tensor's must be its own sequence stride (`isPackedThrough`); on a tensor that is not ragged anything but 1 declines (`usesUnreadSchemaFields`) |
| 1.6.0 | SDPA `cu_seq_len_q` / `cu_seq_len_kv` | declined in the CDNA and RDNA matchers before the varlen rules read the graph: the kernels read per-batch lengths (`seq_len_*`), not cumulative ones |

`TestFlydslSdpaGraphSchema` pins the forward declarations to 1.6.0. RMSNorm declares 1.2.0 (§2).
The two backward engines declare 1.7.0: both handle a deterministic request and decline an RNG dump;
only the split engine with the gfx950 sink twin serves a sink gradient.
**Through hipDNN's backend:** the provider declares engine plugin API 1.7.0
(`src/core/PluginPublic.cpp`), so the backend routes it ragged graphs; its schema guard
(`src/core/GraphSchema.hpp`) declines a graph for every engine whose declared schema is below
the graph's floor: built-in engines declare theirs in `Container.cpp`, ingestor engines their
UED's `sdk_version` (the rocKE gfx942/gfx950 attention engines 1.0.0, gfx1151 1.2.0);
`TestContainer.PinsEveryEnginesDeclaredGraphSchema` lists every engine above the 1.2.0
baseline, the FlyDSL SDPA engines among them.
The reference branch's four BSHD ragged bundles pass end to end on these engines against
their golden tensors.

A bias's slice limit follows its byte size: 2³⁰ − 1 elements for a 16-bit bias, 2²⁹ − 1 for an
f32 one, so the 32-bit byte count of its buffer view never wraps (`biasSliceElementLimit`,
`TestFlydslSdpaRdnaF32BiasLimit`). The decode engine's own graph match
(`flydslSdpaRdnaDecodeGraphMatches`) holds the GQA group's span, the group's heads plus a
slice's rows and keys, to the same limit and logs `flydsl_sdpa_rdna declined the graph [bias]`
with the span, once per graph
(`TestFlydslSdpaRdnaDecodeBiasDeclineLog`). A bias over packed sequences declines on every RDNA
engine with the same head and "packed sequences do not support an additive bias"
(`TestFlydslSdpaRdnaPackedBiasDeclineLog`). A graph whose output uids (`o`, the LSE, the RNG
dump) share one with an input, a ragged table or one another declines on every forward engine
(`hasAliasedOutputUid`, `TestFlydslSdpaRdnaOutputUids`); K and V may share one, as both are
only read.

### 5.3 Against common SDPA feature requirements

| # | Requirement | Status |
|---|---|---|
| 1 | fp16, bf16; fp32 accumulate | **served**; fp32 I/O too, as exact f32 on the prefill engine (§5.11) |
| 2 | BSHD, BHSD, general B/S/H strides, packed QKV | **served**; packed QKV checked on the GPU as strided views into one buffer |
| 3 | MHA, MQA, GQA (`Hq % Hk == 0 && Hq % Hv == 0`) | **served**, including K and V with different head counts |
| 4 | attention scale | **served**: any finite one up to 2²⁰ in magnitude, zero and negative included (§5.2) |
| 5 | causal, top-left | **served** |
| 6 | causal, bottom-right, `Sq ≠ Skv` | **served** |
| 7 | softmax stats / LSE | **served** |
| 8 | arbitrary sequence lengths | **served** |
| 9 | head dims 64, 128, 256; `d % 8 == 0` | **served**: 64/96/128/256 specialized, every other multiple of 8 up to 256 by the generic tier, with or without a bias; multiples of 8 from 264 to 512 by the decode engine's generic tier up to 512 at any query length (kernel modification 30), with a bias (f32 or the query's dtype) on one 16-row tile of query rows times the GQA group (the tier's bias objects; on gfx11 they spill 31-32 VGPRs, §5.8), and on gfx12 by §5.6's padded tiers up to 384 and 512, with or without a mask |
| 10 | padding mask via `SEQ_LEN_Q`/`SEQ_LEN_KV` | **served** (§5.9) by every RDNA prefill and decode object (kernel modifications 26 and 28) and every object of §5.6, at every mask; padded rows O = 0 and LSE = −inf, lengths clamped to [0, S], both lengths without `padding_mask` read as padding (hipDNN's SEM-008) |
| 11 | sliding window (`left_bound`) | **served** (and right-side bands) |
| 12 | varlen / THD | **served** (§5.9): compact THD, ragged Q/O and K/V through cumulative token tables, the LSE packed alike, by §5.6's objects (gfx12) and the prefill objects (gfx11 and gfx12, kernel modification 29); packed with both lengths (cuDNN's form) by the prefill objects; packed with `seq_len_kv` alone (PyTorch's `seqused_k`, SEM-028) by both; the decode objects decline all of them |
| 13 | decode (`Sq == 1`) | **served by a decode path**: GQA-packed rows in 16-row tiles (one tile, 16 rows, on the bias objects) and split-KV, K and V with one head count (MQA, speculative steps) at `head_dim` 64/96/128/256 and every other multiple of 8 up to 512 (past 256 without a bias) |
| — | `Dv ≠ Dqk` | **served**: **any pair** of multiples of 8 up to 256, V narrower or wider, on the prefill engine's pair tiers (kernel modification 32; every mask, the LSE, padding and packed sequences, no sink), on gfx11 and gfx12, with a bias (f32 or the query's dtype) on gfx11's pair-tier bias objects (on gfx12 §5.6's padded tiers serve a pair with a mask); un-absorbed MLA prefill (Q/K 192, V 128) on its exact objects, with a bias too; absorbed MLA (Q/K 576, V 512) on the decode objects, which tile any number of rows, so absorbed chunked prefill runs there too (no bias). The 576/512 objects are built for absorbed MLA's one KV head, but the matcher only requires K's and V's head counts to match. On gfx12, any pair up to 512 on §5.6's padded tiers too, with or without a mask |
| 14 | additive bias | **served**: f32 or the query's dtype, broadcast over any of B, H, Sq, Skv; with every mask, the LSE output and every head dim the plain objects serve (specialized and generic tiers), on the prefill and the decode objects; with a sink at `head_dim` 64 and 128 (prefill and decode, both bias dtypes); on the MLA 192/128 prefill objects and the pair tiers (gfx11); on the generic decode tier up to 512 for one 16-row tile; not on the exact wide decode objects (576/512, 512/512) |
| — | dropout | **served** (§5.10): on gfx11 by the RDNA prefill objects' dropout twins (`head_dim` 64/96/128/256) and the generic tiers' dropout builds (every multiple of 8 up to 256), on gfx12 by §5.6's objects (`head_dim` 64/128/256, and on the padded 96, 160 and 224 tiers every multiple of 8 up to 224, Q/K and V widths of their own up to the tier, MLA 192/128 included); bf16/f16, causal or not (and f32 on both targets, every multiple of 8 up to 256, by §5.11's objects), with or without an additive bias (f32 or the query's dtype, its keys contiguous or strided), padded or not, packed or not (packed without a bias, §5.10 "Packed"), no sink; the decode objects decline it; on gfx12, padded with a bottom-right window or band declines (§5.10) |
| — | attention sink | **served** at `head_dim` 64 and 128 (gpt-oss), prefill and decode, with every mask and the LSE output, with or without an additive bias (f32 or the query's dtype): one logit per query head, FLOAT (cuDNN's and hipDNN's usual dtype) or BFLOAT16 or HALF equal to the query's dtype (SEM-022; kernel modifications 31 and 33, aiw README modifications 11 and 12), rank 1 `[Hq]` or rank 4 `[1, Hq, 1, 1]`, a key with no value in each row's softmax (kernel modification 21); bit 32 of the sink stride argument is set for a FLOAT sink, which is read as f32, and clear for a 16-bit sink, read in the query's dtype and widened exactly. A 16-bit sink in the dtype the query is not, and a sink in any other dtype, declines (§5.4). A row no key reaches gets O = 0 and LSE = the sink (its f32 bits); with a bias, the sink and the bias share the natural-log domain, so a sink far above a row the bias holds at its lowest finite value takes the whole softmax. On gfx12, §5.6's sink objects also take either additive mask. The GPU tests check every sink case against their own reference and hipDNN's CPU reference (`CpuFpReferenceSdpa`), and `IntegrationGpuFlydslSdpaFrontend` serves a FLOAT sink with a bf16 and an fp16 query end to end through the frontend `Graph` API against the CPU reference graph executor |

### 5.4 What is still missing, and what closing it takes

Each is declined today, so the graph plans on another engine or fails cleanly
at `check_support()`, never at `execute()`.

| | Effort | What it takes |
|---|---|---|
| THD on the decode objects; packed with lengths on aiw | medium (decode); aiw engine-only | Decode: the merge kernel indexes O by batch, so the row-offset table would join its arguments (a decode ABI change, every decode object rebuilt and A/B'd); a packed decode step runs on the prefill objects meanwhile. aiw packed with lengths (which is also PyTorch's `seqused_k`, §5.9): the kernel already reads the form (`varlen_bits` 0x1515; a length clamped to `Max_seqlen_q`, and no fill launch for a packed graph), so no aiw object changes. What is missing is the engine's side: binding its query lengths, and device cases, the Q side's `INDIVIDUAL`/`ARRAY` mode among them (one AOTriton never tested). The `seqused_k`-only form, `seq_len_kv` without `seq_len_q` (SEM-028: Q compact, no fill), is served (§5.9). The RDNA prefill objects serve the form on gfx12 meanwhile, and they are the faster ones on decode-shaped graphs (§5.6). |
| Dropout under padding with a bottom-right window or band, on gfx12 | medium | The aiw objects resolve only bottom-right causal per sequence (§5.9), and on gfx12 only they drop (§5.10). Either the aiw kernel takes each sequence's bottom-right bounds (a kernel change, every aiw object rebuilt and A/B'd), or gfx12-generic builds of the RDNA dropout twins ship (+16 objects or more, and gfx12 would no longer drop on the aiw objects alone). gfx11 and CDNA serve the graph; gfx12 serves it dense or undropped. Kept as a documented decline until a model needs it. |
| Bias on the wide decode (576/512, 512/512) objects | small per class | A `has_bias` variant of each class, built and checked against the reference as the generic tiers' were; not built until a model needs them. |
| A prefill schedule for absorbed MLA; a pair with a sink, or past 256, on gfx11 | medium; small per class; **large** past 256 | 192/128 prefill (modification 20), the pair tiers to 256 (modification 32), their bias objects and the 576/512 and 512/512 decode objects ship; on gfx12 §5.6's padded tiers serve any pair to 512, with a mask too. Chunked prefill at 576/512 runs on the decode objects' 16-row tiles; a prefill schedule at that width would share each K/V tile across more rows. A sink on the pair tiers is a `has_sink` row each, not built until a model needs it. A pair past 256 on gfx11 (E5b) is a kernel change, not a row: the prefill kernel's K and V tiles at 512 need 66 KB of LDS, past the 64 KiB a workgroup has, its key tile cannot shrink below 32, and the decode kernel's generic path takes no V width of its own. Kept a decline until a model needs it. A pair on the decode engine runs on the prefill pair tiers meanwhile. |
| A head dim 264-504 with a bias (or a zero, negative or subnormal scale) past one 16-row tile, on gfx11 | **large** | The generic decode tier up to 512 serves these at any query length without a bias, but its bias objects take one 16-row tile of query rows times the GQA group: row tiles on a bias object hold a row index through the KV loop, which spills at 128 and up, and the tier's bias objects already spill 31-32 VGPRs on gfx11. A prefill tier past 256 is the same LDS limit as the pairs above. gfx12 (§5.6's padded tiers) and CDNA (the 512 bucket's bias objects) serve these graphs. |
| A 16-bit sink in the dtype the query is not (SEM-022 extension) | small, future | The sink objects read it (bit 33 of the RDNA stride argument, kernel modifications 33 and 12; CDNA `sink_on` 3, modification 41), but hipDNN's sink is FLOAT or the query's dtype, so every matcher declines it. A BFLOAT16 or HALF sink equal to the query's dtype is served on every family that serves a FLOAT sink (§5.4, §7.5). |
| FP8, paged KV, block masks, ALiBi, softcap | out of scope | Not planned for these engines (fp32 I/O is served, §5.11). The references define ALiBi in cuDNN's form (top-left causal, SEM-021) and softcap's math (SEM-020, which no graph can express yet). |
| **Backward** | out of scope here | These engines are inference-only. LSE is emitted so a backward can be added without an ABI break. |
| **Other architectures** | see below | The objects are `gfx11-generic` and `gfx12-generic` builds, so every RDNA3 / RDNA3.5 / RDNA4 part is served. |

**Every gfx11 generic member** (gfx1100–gfx1103, gfx1150–gfx1153) is served by
the one object set; the GPU suites (`TestGpuFlydsl*`) pass on gfx1100, gfx1101
and gfx1151, and the other five members rest on the loader's generic-target rule,
the ELF machine check and the shard check.
FlyDSL 0.6.0 needs the `_generic_targets.py` shim to lower for a generic target
(REGEN.md §3); on `gfx11-generic`, `gen_sdpa_rdna` uses
`amdgpu-sched-strategy=iterative-ilp` on `head_dim == 128` non-causal
`block_m == 64` rows, default LLVM options on `bf16` `head_dim_max == 128`
`has_bias` rows, and `amdgpu-use-amdgpu-trackers=True` on the remaining rows so
all 312 objects compile with 0 VGPR spills despite the generic ISA lacking
gfx115x's scalar-float instructions. **gfx1170/gfx1171** need `gfx11-7-generic`
objects.
**gfx12** (gfx1200, gfx1201) has its own `gfx12-generic` object set from the same
sources: its WMMA operand layout differs, so one object cannot span both families,
but each kernel branches on the layout at the few sites that depend on it
(modification 17). The gfx12 set compiles with no spill, its argument layouts and
ELF target are checked, and the GPU suites pass on gfx1201; gfx1200 runs the same
objects.

### 5.5 Where each claim is checked

| Claim | Checked by |
|---|---|
| The objects are what the pinned toolchain produces | [REGEN.md](REGEN.md) §2 — every object byte-identical, per target |
| Each decode object carries its merge kernel, with both argument layouts as declared | `gen_sdpa_rdna_decode.py`, before the object is written; the 44-slot main layout by `TestFlydslSdpaRdnaDecodePacks` |
| Each prefill object has the declared 47-argument layout and spills no registers | `gen_sdpa_rdna.py`, before the object is written; the layout again by `TestFlydslSdpaRdnaPacks` |
| The vendored kernel matches AITER but for its recorded modifications | `tools/diff_upstream.py --aiter` ([REGEN.md](REGEN.md) §5) |
| Each engine's shard ships exactly one object per `dtype × head_dim × causal × has_bias × bias_q × head_dim_max × has_sink × has_dropout × v_mask` class, each with its engine's one signature, and the pair tiers rank below every generic tier | `TestFlydslSdpaRdnaPacks` and `TestFlydslSdpaRdnaDecodePacks`, and the shard census that runs them |
| The accept/decline rules above, the bindings, and candidate selection | `TestFlydslSdpaRdnaGraphAccepts`, `TestFlydslSdpaRdnaGraphDeclines`, `TestFlydslSdpaRdnaBinding`, `TestFlydslSdpaRdnaKernelMatch`; padding (§5.9) `TestFlydslSdpaVarlen*` and `Padding/TestFlydslSdpaRdnaFieldDeclines` |
| Which shipped aiw object a graph selects for the classes added after the engine landed (head dims 264-512 on the tiers up to 384 and 512; a sink with either mask at 64 and 128; a V head dim of its own on the tier of the wider), and that the top-ranked one matches the reference on gfx12 (§5.7's mask and sink rows included), beside §5's decode objects at 512/512 | `TestFlydslSdpaAiwClasses`, `TestGpuFlydslSdpaAiwClasses` |
| Every served feature reaches an engine through the frontend's rules (`Graph::validate`, the backend's lowering and ranking) and matches hipDNN's CPU reference graph executor on the same graph: the FLOAT sinks (with a bias, packed), padding with and without `padding_mask`, packed THD with and without per-batch lengths and with `seq_len_kv` alone (SEM-028), vLLM's windows through their mapping (SEM-027, padded and packed), keys no row sees holding NaN or infinity (in K, and NaN in V before a decoder window, SEM-027), a zero and a negative scale, an f32 bias, Q/K and V head dims that differ (MLA 192/128 packed with the LSE), V heads of their own, dropout through the RNG dump and at probability 0 (SEM-015), top-left causal with more queries than keys, f32 I/O (CDNA and RDNA prefill; with an f32 bias and with per-batch lengths, at f32's own tolerance); and vLLM's paged call in cuDNN 1.24's form (ragged Q, paged K/V, both lengths) passes the frontend and is declined. Every new feature adds a case here | `IntegrationGpuFlydslSdpaFrontend`, `IntegrationGpuFlydslSdpaFrontendParity`, `IntegrationGpuFlydslSdpaFrontendFeatures`, `IntegrationGpuFlydslSdpaFrontendDeclines` (the frontend-built lane, `FlydslSdpaFrontendGraphs.hpp`), on every family |
| The staged objects compute attention and LSE — GQA, ragged lengths, cross-attention, both causal corners, windows, bands, keyless rows, decode, `head_dim` 96, runtime and default scale, Q/K and V head dims that differ on the pair tiers (every tier's edges, padded and packed, in `Full/TestGpuFlydslSdpaRdnaFullTier`), a bias at every generic tier, bias rows and tiles at −inf and at the lowest finite value (§5.7), zero and negative scales on every engine (causal, a band, a bias, a sink, padding, packed sequences, dropout, decode across splits; against hipDNN's CPU reference too), NaN and infinity in V at every key no row sees on the prefill (and f32), decode and aiw objects (SEM-027, §5.7) — against a double-precision reference | `TestGpuFlydslSdpaRdnaDispatch`, `TestGpuFlydslSdpaAiwDispatch`, and every staged object by `TestGpuFlydslSdpaObjects` |

---

### 5.6 AOTriton's gfx1201 kernel — `hipkernel:flydsl_sdpa_aiw`

AOTriton's FlyDSL forward for gfx12 (the kernel PyTorch's flash path runs there), vendored
under [`kernels_src/kernels/attention_rdna4/`](kernels_src/kernels/attention_rdna4/README.md)
with modifications for hipDNN's feature surface, as an engine of its own: its argument
list (50 slots), its 3-D grid (query heads, query tiles, batch) and its tuning knobs share
nothing with §5's kernels. `gfx12-generic` only; the native half is
[`FlydslSdpaAiwNative.cpp`](../src/engines/kernel_ingestor_engine/packs/FlydslSdpaAiwNative.cpp),
which applies §5's graph matcher and declines only what this kernel cannot compute.

- **Served:** bf16 and f16; `head_dim` 64, 128 and 256 exactly, any multiple of 8 up to
  a padded tier's width (64, 96, 128, 160, 224, 256, 384, 512), Q/K 192 with V 128 exactly;
  on a padded tier, any pair of Q/K and V head dims, V narrower or wider, each a multiple of 8
  and the wider within the tile (the kernel bounds Q/K's columns by `hdim_qk` and V/O's by
  `hdim_vo`, two runtime arguments; no object change); causal at
  either alignment, sliding windows and two-sided bands (hipDNN's bottom-right window is
  the kernel's shifted by `Skv - Sq`); an additive mask in Q's dtype or f32, broadcast
  over B, H and Sq, its key axis contiguous, on the exact head dims and every padded tier
  alike; attention sinks at 64 and 128, alone or with either mask (one natural-log domain,
  README modification 9; the sink joins the row's max, so a sink far above a row the mask
  holds at its lowest finite value takes the whole softmax, as PyTorch's does); a V head
  count of its own; the LSE through its own strides; a scale baked or read at launch;
  padding (per-batch lengths, §5.9) and packed (THD) sequences (§5.9) on every object, read
  at runtime; dropout (§5.10) on its `has_dropout` objects, at the exact head dims and on the
  padded 96 tier, with a mask whose keys are contiguous or strided.
- **Edge cases, as §5's prefill:** a mask at the lowest finite value (bf16 or f32
  `finfo.min`, the HF padding convention) on every key of a row gives O = mean(V) and an
  LSE near the mask, as PyTorch does; a mask or sink above 2.36e38 no longer overflows
  (README modification 9: the scores, max and sink live in the natural-log domain, the
  RDNA kernel's modification 22). The LSE of a row whose softmax sum is NaN is NaN.
- **Declined:** a mask whose key axis is strided, but on the dropout objects that read it one
  element at a time (`bias_kstrided`: ranked below their contiguous twins, and free of the
  next two rules); Q, K, V or O, or a mask, with a batch, head or sequence (query) stride that
  is not a multiple of 8 elements; an f32 mask whose declared alignment is under 32 bytes; more than 65,535 query tiles or batches (the
  grid's y and z); a sink on a padded tier or at 256 (with or without a mask); head dims that are
  not multiples of 8, or past 512, on either side (absorbed MLA's 576/512 runs on §5's decode
  objects); anything past 32-bit offsets; padded or packed,
  a bottom-right mask other than plain causal (§5.9; with dropout this is a gfx12 decline,
  §5.10); packed with a mask, or with a dense LSE (§5.9); dropout with a sink, at 232-248,
  or a pair wider than 224 (§5.10).
- **Which engine runs a graph** both this and §5's prefill engine serve is autotune's
  (UHD's) to decide: measured on gfx1201, this one is faster on MLA prefill and long
  sequences, §5's on decode and sinks.
- **Head dims past 256** (264-512, AOTriton's gfx1201 FlyDSL build ships 384 and 512) run on
  the padded tiers up to 384 and 512, the tuning table's own 384 and 512 schedules, plain or
  with either mask. They are the only RDNA objects for 264-504 at any tile; at 512/512 with one
  KV head §5's decode objects serve too, and autotune picks. Both tiers spill heavily (as an
  exact 384 or 512 build of this kernel does; allowances per class in `gen_sdpa_aiw.py`, §5.8).

### 5.7 Edge cases: the same answer from every family

Every FlyDSL SDPA engine -- RDNA prefill and decode, AOTriton's gfx1201 kernel, and the
CDNA generic, dual-wave and decode kernels (§7) -- gives the same result for the same
graph, matching PyTorch's `scaled_dot_product_attention` and hipDNN's CPU reference, so
swapping one family for another changes nothing. The GPU suites check these cases against
the reference on the families that serve them (a decode bias, for instance, exists only on
RDNA).

| Case | Result |
|---|---|
| A row whose every key a bias masks with −inf | O = 0, LSE = −inf |
| A row whose every key a bias masks with the dtype's lowest finite value (a padding mask) | Uniform over the keys the causal or window mask leaves: O = their mean of V |
| Some keys masked with either value | Softmax over the rest |
| A row no key reaches (causal with more queries than keys, a window) | O = 0, LSE = −inf; with a sink, LSE = the sink |
| A sink far above every score | Folded into the running max: LSE = the sink, O ≈ 0 |
| A split-KV decode | Splits weighed by their key counts, whatever the bias |
| A NaN score in a row | O and LSE NaN for that row |
| Scores far from zero (Q = K = V = 133,120 in bf16: raw scores near 3e11; AOTriton's `test_large_bf16_nan_values`) | Finite and the reference's: in every family the max key's probability is exactly 1. The CDNA generic and decode objects keep the fused `fma(s, c, −M)` with M = c·m rounded down and clamp each probability to [0, 1] (modification 44); the CDNA dual-wave objects (modification 44) and the RDNA ones (kernel modification 35) take (s − m) · scale · log2(e); the aiw objects s · scale − m with the max over the same products (README modification 13). The fused `fma(s, c, −c·m)` the CDNA and RDNA plain objects took kept the rounding error of c·m, about 2,000 there, and so did the aiw objects, where LLVM had contracted the scale's multiply into the subtraction: exp2 overflowed and O was NaN (`KeepsLargeBf16ScoresFinite`, `DecodesLargeBf16ScoresFinite`) |
| Padding: a row past its batch's query length | O = 0, LSE = −inf, with or without a sink or dropout (§5.9, §7.8) |
| Padding: a batch whose key length is 0 | Every row keyless: O = 0, LSE = −inf |
| V with a head count of its own (Hk ≠ Hv, each dividing Hq) | Each query head reads V's head `h / (Hq / Hv)`, as K's `h / (Hq / Hk)`; every family, padded and packed too (`ServesValueHeadsOfTheirOwnAsTheCpuReferenceDoes` runs one case list on each; on CDNA the bucket, pair and MLA objects serve it, §7.2) |
| A left-only window (`left_bound` with no `right_bound`), either corner | Every key from the window's edge to the last one; a row the window leaves keyless (top-left, more queries than keys) O = 0, LSE = −inf. Every family, padded and packed too (`AppliesALeftOnlyWindowAsTheCpuReferenceDoes` runs one case list on each) |
| Scale | Any finite one up to 2²⁰ in magnitude in every family (§5.2, §7): at zero every kept key weighs the same (O the mean of V over them, the LSE the log of their count; with a bias, softmax of the bias); a negative scale reverses the scores' order |
| Stats | the f32 `[B, H, Sq, 1]` stats tensor through its actual strides, padded dense strides included (SS-1; beyond AOTriton's dense stats); ragged stats packed (H, T) or (T, H) with its own offset when Q is ragged (SS-4, SS-5) | alignment below 16 bytes, stricter than the forward's f32 check, so a graph the forward serves with a 4 or 8 byte stats alignment declines (SS-3) [operand]; a negative stride or overlapping elements, or a head's rows beyond 32-bit byte offsets (SS-1) [layout]; ragged stats beside a dense Q or the reverse (SS-4) [varlen]; ragged strides that are neither packed form (SS-5) [layout] |

What differs, and why:

- **The LSE of a row no key reaches is −inf**, hipDNN's definition (its CPU reference and
  every kernel). PyTorch's own backends disagree (its CPU flash path writes 0), and cuDNN
  documents none, so there is no industry value to match.
- **NaN propagation is the hardware's, not a guarantee.** The CDNA kernels and AOTriton's
  softmax compile with no-NaN fast math; their "no key" tests are bit tests that keep a NaN
  row NaN (CDNA modification 29), and the CDNA generic and decode objects without a bias
  clear MODE.DX10_CLAMP so the clamp on their probabilities passes NaN rather than mapping
  it to 0 (modification 44), but a NaN in the inputs is outside the contract, as it
  is for every engine. hipDNN's references never read V at a key the band removes for a row
  (SEM-027), and neither does any FlyDSL kernel at a key no row of its query block sees
  (SEM-027): the RDNA prefill and decode objects' V descriptor spans only the block's keys (RDNA
  kernel modification 36), the aiw causal objects zero V there in their masked tiles (aiw
  README modification 14), and the CDNA causal objects read V clamped into them (CDNA
  modification 45). So NaN or infinity in V at a key no row sees -- vLLM's nulled cache
  blocks once they leave the window, keys past a batch's key length, a band's far side --
  reaches no row on any family, as in the references (`KeepsValuesAtKeysNoRowSeesOutOfO`
  and `DecodesWithoutValuesAtKeysNoRowSees` on every family, the lane's `UnseenKeys`); NaN
  or infinity in K at any masked key, or finite garbage in K and V, reaches no row either.
  What remains is the matrix product's: a non-finite V at a key some row of a query tile
  sees meets every row of that tile, P = 0 included, so it reaches the tile's other rows
  too (which ones depends on each kernel's tile size), where the references keep it to the
  rows that see it. Matching that would cost a select per P·V element; such a V is outside
  the contract, as a NaN anywhere in the inputs is. Paged caches are not served yet; paging
  must keep reading no key no row sees.
  On gfx950 a NaN in the bias propagates to dK and dV: the 16-bit-bias dK/dV kernels' exponent
  clamp is NaN-propagating (`minimum`); the f32-bias kernel has no clamp. The `*NanBias*`
  device cases hold dK and dV non-finite where the reference is. A NaN in K or LSE is not
  tested. A NaN input is still outside the contract.
- **P in 16 bits.** Each family rounds P to the input dtype before the P·V product, as
  AOTriton does, and every family rounds bf16 P to nearest. gfx950's CDNA objects use
  `v_cvt_pk_bf16_f32` (ties to even). gfx942's and gfx90a's CDNA generic and decode objects
  add 0x8000 and keep the high halves with `v_perm` (ties away from zero), and the aiw
  objects do the same in `bf16_round_nonan_pack_v8`. The RDNA and dual-wave objects round to
  nearest as well. With the max key's P exactly 1 (modification 44) the rest carry at most
  half a bf16 step of error and a bias of at most about 2⁻²⁵ (ties away): at AOTriton's
  `test_sm_scale_magnitude` (normal inputs, scale 1.2, `head_dim` 512) O measured
  0.012-0.015 off an f64 reference with P truncated, against its bound of 0.03 and AOTriton's
  own 0.0139 and 0.0120 (`HoldsAotritonsBoundAtScale1Point2`); emulating the kernel's
  arithmetic, rounding P to nearest moves that by under 0.003. The fused exponent with the
  max rounded to nearest left that P at 1 − 2⁻⁸ half the time, and O a whole bf16 step off
  (0.03125).
- **RMSNorm** (§1, §2a): y and inv_rms differ by about 1 ulp between wave32 (RDNA) and
  wave64 (CDNA) parts, from the reduction tree's shape. dgamma is bitwise repeatable on a
  device, but its summation grouping follows the device's compute-unit count, so its last
  bits can differ between GPUs. Both are hardware differences.
- **Determinism (SDPA forward).** The FlyDSL SDPA forward kernels are deterministic by
  construction: no atomics; a split-KV launch combines its splits in a fixed split order, in a
  separate pass; LDS reductions go through explicit per-wave partials. The split count is a
  pure function of the problem and the device's reported compute-unit count, so one graph
  gives the same bits on every run on a device, while two SKUs of one arch with different CU
  counts may differ in the last bits. `GivesTheSameBitsOnEveryLaunch` checks it on every family
  (repeat launches with the outputs and workspace refilled between them, compared bit for bit);
  the follow-ups are an ISA scan for atomics and a run under a perturbed CU mask.

### 5.8 Measured costs, and deferred performance work (RDNA, aiw)

The RDNA counterpart of §7.5. Measured on gfx1201 against the tree before the change: 7
interleaved rounds per shape, bf16, 32 query and 8 KV heads, median of the round medians.
The measurements are kept outside the repository.

| Change | Result | Decision |
|---|---|---|
| A bias on the generic prefill and decode tiers, a mask on the aiw padded tiers (new objects only; §6.2) | every object shipped before regenerates byte-identical and times as before (63 object × shape rows: median +0.06%, all within ±0.6% but one decode row, faster by 3.7%) | shipped |
| What the new bias objects cost over their plain twins | prefill, the tier up to 96 at 4096 tokens: +11–13%, as the specialized `head_dim` 128 bias objects (+10–13%); the tier up to 224: +4–7%; the tier up to 128 at `head_dim` 120: +22–29%, 4–7% slower than the specialized `head_dim` 128 bias objects running their full width. Decode: see the next row | kept, for coverage -- **deferred** (item 1) |
| Decode bias loads issued ahead of the QK product (modification 25) | the bias objects below `head_dim` 128 issued their sixteen per-tile bias loads after the QK product and waited on them at once; ahead, they overlap it, as at 128 and up already. Measured in steady state (5 rounds of 6,000 launches per timing, against the objects before it): `head_dim` 64 at B4, 8192 keys −20% (the bias cost over the plain object falls from +32% to +6%), short caches −1 to −4%; the generic tier up to 96 at `head_dim` 80 on long caches −2 to −5% (bias cost +5–6% → about +1%), short caches within noise (+0.1–0.7%, sign not repeating). Timed in 300-launch batches instead, on gfx1201 and gfx1200 alike, `head_dim` 64 gains 4–13% on long caches and the generic tier's short-cache rows read +0.7–1.9% (the accepted cost). The specialized `head_dim` 96 objects measured +0.8–1.0% on short caches and −0.2% on long ones with it, so keep the late loads. Objects without a bias and every bias object that already loaded early are byte-identical | shipped, `head_dim` 64 and the generic tier up to 96 |
| Per-batch lengths in every RDNA prefill and decode object (modification 26; all 440 objects change) | 6 interleaved rounds against the objects before it, 63 object × shape rows, dense graphs: gfx1201 median +0.06% (all rows within ±1.6% but one), gfx1101 median +0.17% (max +2.6%, a node shared with other jobs). The exception: the `head_dim` 64 causal sink prefill object on gfx1201, +6.5% on its shortest launch and +1.3% on one 13× longer, with identical registers and the length path not taken (−1.1% on gfx1101): the object's code layout. Two earlier forms cost every short launch 2–8% and were replaced: a branch on the length pointers (it waited on them before the other argument loads) and a branchless read (a cold line every dense launch) | shipped -- **deferred** (item 5) |
| Padding's own cost on the RDNA prefill objects (gfx1201, top-left causal) | padded at full lengths against the same graph dense: 1.000–1.016×; at half lengths 0.27–0.43× the dense time | -- |
| The aiw padded mask objects | faster than the RDNA generic bias objects at `head_dim` 120 (by about 20%), 200 (about 40%) and at 80 on 1024 tokens; at 80 on 4096 tokens the bf16 mask is faster, the f32 one 50% slower than its plain twin and slower than the RDNA object. VGPR spills at 128, 224 and 256 (up to 86, allowed per class in `gen_sdpa_aiw.py`) | shipped; which engine runs a graph is autotune's (UHD's) choice |
| The aiw padded tiers up to 384 and 512 (new objects only; 5 rounds, bf16, two gfx1201 nodes within 3%) | as a share of the gfx1201 parts' published dense bf16 matrix peak (an RX 9070 XT's): the tier up to 384 runs at 24–26% of peak at `head_dim` 384 and 21–22% at 320 (B1, H8, 4096 tokens; 20–23% at B2, H16, 1024), either mask within ±8% of plain. The tier up to 512: 17–22% plain at 512 and 17–18% at 448; a mask costs 1.3–2.1× (bf16 13–17%, f32 10–14% of peak). Against §5's decode objects at 512/512 with one KV head: 1.8–2.0× faster non-causal and 2.0–3.9× faster bottom-right causal (the more the diagonal masks, the more) from 64 query rows up (4096 and 16384 keys); at one query row the decode objects are 8× faster (B4 H8, 4096 keys). Against the rates AOTriton's tuning notes give its exact 384 and 512 builds (f16, upstream), the tiers reach 0.77–0.94× (384) and 0.62–0.81× (512, plain) | shipped; autotune picks between the aiw and decode objects at 512/512 -- **deferred** (item 6) |
| An aiw sink with a mask (new objects only) | the sink adds nothing measurable to a mask object: within −1.6% to +0.9% of the same mask without a sink at `head_dim` 64 and 128 (1024 and 4096 tokens, both masks, causal and not). Over a sink alone the mask costs what it costs without a sink (bf16 +4–28%, f32 +6–26%) | shipped |
| A FLOAT sink on the sink objects (SEM-022: kernel modification 31, aiw README modification 11; the 48 RDNA and 24 aiw sink objects change, every other object byte-identical) | 7 interleaved rounds against the objects before it, timed with query-dtype sinks (the arguments those objects had), bf16. gfx1201: 38 sink object × shape rows (RDNA prefill and decode, aiw; with and without a bias; launches spanning about 260× in duration) median +0.13%, geomean +0.19%, range −0.38% to +0.87%, none past 2% with a repeating sign; the byte-identical plain objects, the control, median +0.06% (−0.25% to +0.55%). gfx1101: 23 sink rows (RDNA prefill and decode; launches spanning about 480× in duration) median −0.11%, geomean −0.59%, range −5.2% to +1.1%; the three past 2% with a repeating sign are faster (decode sink objects, where the byte-identical plain decode objects moved −1.2% to −1.4% too), the control median −0.11%. A FLOAT sink against a query-dtype one on the same object: median +0.01% (−3.1% to +1.4%, the extremes on the shortest launches) | shipped |
| A 16-bit sink in the other dtype on the sink objects (the attention-sink contract, SEM-022: kernel modification 33, aiw README modification 12; the 48 RDNA and 24 aiw sink objects change, every other object byte-identical; VGPRs, LDS and scratch unchanged) | 7 interleaved rounds against the objects before it, bf16, same objects and shapes as the FLOAT-sink row. gfx1201: with the query-dtype sink (the gate) 38 rows median −0.04%, geomean +0.02%, range −0.22% to +0.82%, none past 2% with a repeating sign; with a FLOAT sink 28 rows median −0.01%; the byte-identical plain objects (control) median −0.02%. gfx1100: gate 23 rows median +0.02%, geomean −0.13%, range −0.91% to +0.64%; FLOAT −0.04%; control −0.01%. An fp16 sink with a bf16 query against the bf16 sink on the same object: median −0.01% (gfx1201) and −0.07% (gfx1100), none slower than +0.8% | shipped |
| The RDNA gfx11 dropout twins against their plain twins (kernel modification 27; gfx1101, bf16, p = 0.1, 5 rounds, new objects only, the plain ones byte-identical) | 1.29–2.04×, median 1.51×: `head_dim` 64 1.48–1.61×, 96 1.38–1.53×, 128 1.29–1.41× (the 128 twins re-read Q per K-step, their plain twins hold it), 256 1.78–2.04× before the next row's change (the twin split its columns two ways, so each half repeated the QK product and the Philox draw) | shipped, for coverage |
| The RDNA gfx11 `head_dim` 256 dropout twins without the column split (head-dim pairs, bf16 64 rows, f16 32 rows where 64 spill 3 VGPRs; the 4 twins renamed, every other object byte-identical, the keep masks unchanged) | gfx1101, bf16 and f16, p = 0.1, 5 interleaved rounds against the split twins: 1.5–1.9× faster (1×16×2048: bf16 1.61×, f16 1.38×; 4×8×512: 1.65× and 1.46×; causal alike); against the plain twin now 1.15–1.22× (bf16) and 1.22–1.35× (f16). AOTriton 0.12 (PyTorch 2.13) on the same node: its dropout costs 1.27–1.60× its plain at these shapes, and ours runs in 0.41–0.85× its dropout time. At 64, 96 and 128 our dropout runs in 0.48–1.09× AOTriton's dropout time, and its ratio to our plain twin is within 10% of AOTriton's or better, except `head_dim` 96 causal (1.40–1.55× against 1.28–1.32×), where our plain object is 2.1–2.3× faster than AOTriton's | shipped |
| The aiw dropout twins against their plain twins and AOTriton (no object changed; gfx1201, bf16, p = 0.1) | against the plain twin 1.93–2.27× at `head_dim` 64, 1.48–1.71× at 128, 1.21–1.42× at 256. AOTriton 0.12 (PyTorch 2.13) on a gfx1201 node of the same kind: its dropout costs 1.22–1.75× its plain, but its plain is 1.4–2.4× slower than ours, and our dropout runs in 0.48–0.88× its dropout time. The extra cost is the Philox VALU work itself (the same 10-round Philox4x32 as AOTriton's; the twins' VGPRs are within 9 of their plain twins', no occupancy step) | shipped; no change: no cheap lever (overlapping the draws with the WMMA would be a scheduling change in AOTriton's kernel) |
| Packed (THD) sequences on the aiw objects (no object changed; gfx1201, bf16, top-left causal, the LSE packed, 5 rounds) | packed at full lengths against the same problem dense: 0.998–1.003× (padded: 0.998–1.020×); at half the lengths 0.25–0.64× the dense time | -- |
| Padded rows filled and lengths clamped on every RDNA prefill and decode object (modification 28; all 456 change, registers unchanged but one decode object's +1 SGPR) | 5 interleaved rounds (alternating order) against the objects before it: dense graphs on gfx1201 prefill median +0.15%, decode +0.27%; on gfx1101 +0.35% and +0.12%, within noise but for a single short-launch row. Padded graphs at half lengths write the padded rows they used to skip: up to +12% on a short launch, the feature's own cost | shipped |
| Packed (THD) sequences on every RDNA prefill object (modification 29; all 360 change, VGPRs unchanged but +1 on eight gfx11 generic-tier bias objects, within the same allocation granule; the decode objects byte-identical) | 7 interleaved rounds (alternating order) against the objects before it, 51 object × shape rows, dense graphs: gfx1201 median +0.04%, every row within −1.5% to +0.7% (a 5-round chunk round had flagged the bf16 `head_dim` 96 causal object at +6.7% on a short launch; it did not repeat); gfx1101 median −0.05% (a node shared with other jobs, where byte-identical decode objects swung by up to 13%). The packed path itself: packed at full lengths against the same problem dense 0.995–1.011× on gfx1201 (0.98–1.06× on gfx1101), at half the lengths 0.24–0.43×, and packed slots at full length with per-batch lengths at half 0.25–0.45× | shipped |
| Packed sequences at per-batch origins for their own lengths (modification 37; all 504 prefill objects change: a few scalar selects in the prologue; VGPRs unchanged on gfx12, at most +2 on 20 gfx11 objects; the decode objects byte-identical) | 5 interleaved rounds against the objects before it on gfx1201, dense graphs: RDNA prefill geomean +0.6%, at most +1.7%; the byte-identical aiw and RDNA decode objects +0.7% and +0.9% on the same rounds (the node's drift), so the change is within noise. No row of a changed object past 2% | shipped |
| The RDNA generic decode tier up to 512 (kernel modification 30; new objects only, the 568 others byte-identical) against the exact 512/512 objects at nearly the same width (bf16, bottom-right causal, one or two KV heads, 1 and 16 query rows, 4096 and 16384 keys; 5 rounds) | at `head_dim` 504: gfx1201 1.23–1.29×, gfx1101 2.6–3.2×; at 384: gfx1201 0.95–1.02×, gfx1101 1.24–1.73×. The first build (a select after each K and V load) spilled 5 VGPRs on gfx11 and took 3.0–3.6× there; reading out-of-range columns at the slice's end removed the spill and a tenth of the cost, so the spill was not the main cost. On gfx11 nothing else serves 264–504 | shipped, for coverage -- **deferred** (item 9) |
| Padded rows filled on the aiw objects (modification 10: a fill kernel beside each main kernel, which keeps its registers; the length clamp) | 5 interleaved rounds on gfx1201 against the objects before it: dense graphs median +0.01% (37 rows, −2.7% to +0.5%). A padded graph launches the fill kernel too: +2.8% to +4% at full lengths (the mid-length launches timed), and at half lengths, which now write their padded rows, up to +24% on a short launch. The first form, the same stores inside the main kernel, cost one VGPR and on six objects a wave of occupancy (`head_dim` 128 non-causal 7–19% slower dense) and was replaced | shipped -- **deferred** (item 8) |
| The RDNA pair tiers (kernel modification 32; new objects only, the 466 others byte-identical; bf16, B2 H32/8, 2048 tokens, 3 rounds) | each runs at its tier width's cost, so a pair pays for the wider head and the tier's rounding: on gfx1201 128/64 on the tier up to 128 takes 0.98× the exact `head_dim` 128 object's time, 96/64 1.33× the exact 96's, 200/136 on the tier up to 256 1.86× the generic tier up to 224 at 200/200 and 0.97× the 256 tier at 248/248; gfx1100 the same pattern (96/64 1.30× the exact 96, 200/136 1.67× the 224 tier). Causal halves each | shipped, for coverage -- **deferred** (item 10) |
| Exact f32 on the RDNA prefill objects (kernel modification 34; new objects only, every 16-bit object byte-identical; 3 rounds, B1 H16/4 at 1024 and 4096 tokens and B2 H8 at 512, `head_dim` 64, 72, 128 and 256, plain, causal, an f32 bias, dropout p 0.2) | against the 16-bit object the same graph runs on (bf16; dropout on gfx12 runs on the aiw objects): gfx1100 4.0–8.0× at `head_dim` 64–128 and 10–12.4× at 256, median 7.0×; gfx1201 6.3–13× at 64–128 and 12.7–16× at 256, median 10.9×. Reading Q 16 columns a group ahead in a loop of its own (rather than 4 at a time, each read's address hoisted out of the KV loop and its latency exposed) took gfx1201 from a 19× median and 52× worst to these; gfx1100 within 2% but at 256 (12–13% faster) | shipped (coverage first); deferred item 14 |

| The difference-first exponent on every plain RDNA prefill and decode object (kernel modification 35; 272 objects change by a subtract and a multiply for the fma per score, the 464 bias objects byte-identical; no spill) | 5 interleaved rounds against the objects before it, bf16 and f16, 26 object × shape rows (prefill 64-256, decode 64-512, causal and not): gfx1201 prefill median +0.10%, geomean +0.03%, at most +0.6%; decode geomean +0.2%, at most +2.1%. gfx1100 prefill median +0.3%, geomean +0.6%, at most +3.8% (`head_dim` 128, B4 H16 2048 tokens); decode geomean +0.8%, at most +6.2% (one `head_dim` 64 causal row) | shipped |
| The aiw exponent kept apart from the scale's multiply (aiw README modification 13; the 80 plain aiw objects change, the 176 mask objects byte-identical; spills: `head_dim` 256 +1, the padded 256 and 512 tiers +2 to +10, MLA 192/128 0 to 12, the padded 384 tier 7-13 fewer) | 5 interleaved rounds on gfx1201 against the objects before it, bf16 and f16, causal and not. `head_dim` 64-256 (18 rows): geomean −0.4%, at most +0.3%. MLA 192/128 and the padded tiers (32 rows): geomean −3.9%, median −1.6%; MLA 192/128 −10% to +0.9% despite its spills; the padded 248 causal objects +2.3-3.7%, 504 causal bf16 +2.4%; the padded 384 tier 16-23% faster | shipped |
| V read only at keys some row of the block sees (SEM-027, §5.7). RDNA kernel modification 36: all 736 prefill and decode objects change (the window is a runtime argument), scalar prologue work only, VGPRs mostly +1, no spill. aiw README modification 14: the 128 causal objects change, the 128 non-causal ones byte-identical; the causal spill counts moved both ways (`gen_sdpa_aiw.py`) | 5 interleaved rounds against the objects before it, bf16 and f16, §5's shapes plus a bottom-right window of 256 keys. RDNA prefill: gfx1201 27 rows geomean +0.4%, max +1.7%; gfx1100 geomean −0.2%, max +1.0%. RDNA decode: gfx1201 +0.4% (max +1.4%), gfx1100 −0.2% (max +0.1%). aiw (gfx1201), causal without a window, 24 rows: geomean −0.7%, median +0.5%; past 2%: MLA 192/128 +5.7–6.0% (its causal objects now spill 13 VGPRs) and `head_dim` 128 bf16 at B2 1024 tokens +3.1%. With a window, 24 rows: median +3.9%, at most +9.1% (`head_dim` 128 at 2048–4096 tokens), the 256 objects up to 37% faster (their spills fell). The byte-identical non-causal objects (control): geomean −0.01% | shipped -- the aiw MLA 192/128 causal cost **deferred** (item 15) |
| bf16 P rounded to nearest on aiw (aiw README modification 15: AOTriton's `bf16_round_nonan_pack_v8`, 0x8000 added before the byte permute; the 128 bf16 aiw objects change, the f16 ones and every RDNA prefill and decode object byte-identical; spills moved both ways, the bf16 `head_dim` 256 causal f32-mask dropout object 30 → 64, the padded 256 tier without a mask 63 → 74, allowances updated in `gen_sdpa_aiw.py`) | 5 interleaved rounds against the objects before it on gfx1201, every staged candidate of the prefill set and the aiw padded, MLA and 256 shapes, bf16 and f16 (74 rows): aiw 48 rows geomean −0.5%, median +0.1%, at most +2.5% (the padded 384 tier at `head_dim` 320); the byte-identical RDNA prefill (18 rows) and decode (8) objects, the control, within ±1% | shipped |

**Deferred performance work** -- costs accepted for coverage, to revisit:

1. *The generic prefill tier up to 128 with a bias.* Like the specialized `head_dim` 128 bias
   object it re-reads Q per K-step (kernel modification 14), and it also masks the columns
   past the runtime head_dim. A 64-row tile or head-dim pairs for this one tier are the
   candidates.
2. *The decode bias objects' per-element bias loads.* Each lane loads its sixteen bias values
   one element at a time, a full tile's worth of address arithmetic and sixteen loads per KV
   step; issued ahead (modification 25) their latency is hidden, but the bias still costs
   about 6% at `head_dim` 64 on long caches. Vector loads of a lane's contiguous keys (the
   gfx12 layout reads eight adjacent keys per lane) are the candidate. An earlier note here
   put the generic tier's cost at 12–14% on a short cache: that was its plain twin timed in
   a warmer GPU state than its bias objects; measured alike, the gap is about 2%.
3. *The bias schedule of the generic tier up to 64.* It takes the specialized `head_dim` 64
   bias object's 128-row tile; the 64-row tile its plain twin uses was not measured with a
   bias.
4. *The aiw f32-mask padded objects.* The f32 mask's v8 loads on top of the column masks
   spill at 128, 224 and 256 and cost most at 96; the kernel's tuning table plans these
   tiers as it plans the plain ones. A plan of their own (fewer row sub-tiles, a shallower
   prefetch) is the candidate.
5. *The `head_dim` 64 causal sink prefill object on gfx12-generic* is 6.5% slower on a
   its shortest timed launch since modification 26 (1.3% on one 13× longer), with the same registers and the new
   path not taken: a code-layout effect on that one object. Candidates: an alignment hint on
   its KV loop, or a schedule of its own.
6. *The aiw tiers up to 384 and 512.* They run the tuning table's own 384 and 512 schedules,
   which spill at any build of this kernel (an exact 384 or 512 object spills 40-129); the
   padded column masks add about 40 spills at 384 and 20 at 512, and a mask at 512 another
   30-80, which is where the 1.3-2.1x mask cost comes from. Candidates: exact 384 and 512
   objects beside the tiers (16, AOTriton's own set; their speed against the tiers is
   unmeasured), and a 512 mask schedule of its own (fewer QK shards or a shallower V
   prefetch).
7. ~~*The RDNA `head_dim` 256 dropout twins*~~ Done: the twins run the head-dim pairs
   without the column split (f16 on 32-row tiles), 1.15–1.35× their plain twins on gfx1101 (from
   1.8–2.0×), below AOTriton's own 1.27–1.60×.
8. *The aiw fill kernel's launch on padded graphs.* A padded graph pays a second launch
   (+3-4% on the mid-length launches timed when no row is padded), since the host cannot see the device
   lengths. Candidates: fold the fill back into the main kernel once a form leaves its
   registers alone (an occupancy floor the allocator honours), or skip the launch where the
   caller states the lengths are full.
9. *The RDNA generic decode tier up to 512 on gfx11* takes 2.6–3.2× the exact 512/512
   objects at `head_dim` 504 (gfx12 1.2–1.3×), with no spill in its bf16 build: every K and V
   load computes its own offset (a select between the column and the slice's end), where
   the exact objects fold the column into the load's immediate offset and keep more loads in
   flight at the same register count. Candidates: branch once per 16-column K-step and per
   8-column V chunk on the runtime head_dim (uniform), loading with immediate offsets inside
   and skipping whole steps past it, which also stops a narrower head paying the tier's
   full width; or tiers at 384 and 448.
10. *The RDNA pair tiers past 128.* A pair whose wider head is 136-224 runs on the pair tier up
    to 256 (head-dim pairs and two column workgroups) at the 256 tier's cost, 1.7-1.9× the
    generic tier up to 224 at the same width. Pair tiers at 160 and 224 (the generic tiers'
    own schedules, +8 per target) would close it; not built until a model needs such a pair.
11. *The gfx11 wide decode tier's bias objects* spill 31-32 VGPRs: the
    plain tier sits at the register file's edge already (1 spill at f16), and neither splitting
    O's columns eight ways nor issuing the bias loads after the QK product held the bias (30
    each). They are the only gfx11 objects for 264-504 with a bias, shipped for coverage and not
    timed. Candidates: the uniform per-K-step branch item 9 proposes (it frees the column
    offsets), or a 384 tier.
12. *The aiw dropout objects that read the mask one key at a time* spill
    45-70 VGPRs at 256, 8-18 more than their contiguous twins, which spill 35-52 already; 64 and
    128 spill nothing. They rank below the twins and serve only masks the twins cannot read. Not
    timed.
13. *Dropout at 168-248 on gfx11* (AOTriton's dropout widths) runs on the generic tier up to 256,
    whose extra columns cost about 14% at 224 and 33% at 192 over a tier sized for the width; a
    224 tier of its own does not fit (its plain objects already take 243-256 VGPRs, and a column
    split is not legal at 224). The gfx12 padded 224 dropout builds spill 23-29 VGPRs (allowed per
    class, as their plain twins' 16-26). Neither timed yet; a bm32 224 tier or a split only if
    autotune shows the 256 tier losing badly.
14. *Exact f32 on RDNA* (kernel modification 34) runs at 4-16× the 16-bit objects' time (the
    row above): each lane computes its WMMA accumulator's scores, one query row by 16 keys, so
    each 16-byte K or V read from LDS feeds only 4 FMAs, and the products run at a fraction of
    the VALU's f32 rate. Register tiles of several query rows per lane would raise that, but
    change the score layout the softmax, masks and dropout read (a kernel of its own). Also:
    the tier up to 256 computes every column at narrower widths (136-248), and its unpadded LDS
    rows take 2-way bank conflicts. AOTriton's own f32 rate on RDNA is not measured here.
15. *The aiw causal objects' pass over V at keys no row sees* (SEM-027, aiw README modification
    14). The pass itself runs only in a masked tile that holds such a key, but its branch moved
    the register allocation of every causal object: MLA 192/128 now spills 13 VGPRs and runs
    5.7-6.0% slower on causal graphs without a window, the 128 tier with a mask spills 5-12
    more. A select on the staged vectors spilled more (up to 60 VGPRs on the 256 objects);
    other levers: per-class placement of the pass, or zeroing in the GEMM2 B operand of the
    masked tiles only. With a window the boundary tiles pay the pass and a barrier (median
    +3.9%, at most +9.1%).

### 5.9 Varlen and padding

hipDNN states padding cuDNN's way: `padding_mask` with `seq_len_q` and `seq_len_kv`, one
length per batch, over dense Q/K/V/O whose sequence extent is the longest sequence
(`FlydslSdpaVarlen.hpp`, shared by every family's graph matcher). Packed sequences are RFC
0014's ragged tensors: each operand's sequences stored end to end, located through an offset
table, the sequence extent still the longest sequence.

| | aiw (gfx12) | RDNA prefill, decode | CDNA |
|---|---|---|---|
| Padding (both lengths, with or without `padding_mask`) | **served**, every object (the kernel's runtime varlen path, `varlen_bits` 0x0404; padded rows filled by modification 10) | **served**, every object (kernel modifications 26 and 28) | **served**, §7.8 |
| Packed THD, compact (ragged Q/O and K/V, no lengths) | **served**, every object (the kernel's stacked varlen path, `varlen_bits` 0x0B0B) | **served** on the prefill objects (kernel modification 29); the decode objects decline | **served** on the generic prefill objects, §7.10 |
| Packed with both lengths (cuDNN's form: each sequence its length's tokens from its table entry, origins in any order) | declined (below) | **served** on the prefill objects (modifications 29, 37) | **served** on the generic prefill objects (modification 47, §7.10) |
| Packed with `seq_len_kv` alone (PyTorch's `seqused_k`, SEM-028) | **served**, every object (`varlen_bits` 0x150B, below) | **served** on the prefill objects (the path packed with both lengths takes, the query lengths Q's own) | **served** on the generic prefill objects (§7.10) |

- **The lengths:** INT32 `[B, 1, 1, 1]`, batch stride 1, a device tensor declaring 4-byte
  alignment; not virtual, not ragged, not pass-by-value. INT64 lengths, either length alone
  over dense operands, and `padding_mask` without both lengths decline (`seq_len_kv` alone over
  packed operands is served, below).
- **Both lengths without `padding_mask` are padding too** (`servableVarlenAsReferenceReads`):
  hipDNN's references read them so (their SEM-008, which keeps hipDNN's golden bundles
  valid); cuDNN would refuse such a graph.
- **Lengths outside `[0, S]` are clamped to it** in the kernels, as hipDNN's GPU reference
  clamps them (RDNA kernel modification 28, aiw modification 10): a length past `S` would
  otherwise read past the batch's slice.
- **Padded rows -- past a batch's query length, inside `S` -- are written as O = 0 and LSE =
  −inf**, hipDNN's reference contract (cuDNN ≥ 9.14), sink objects included: a padded row
  is not a keyless row. RDNA (kernel modification 28): a store of constants beside the live
  rows' store, under bit 2 of `flags`; on the decode objects with several splits the merge
  kernel fills them. aiw (modification 10): a second kernel in each object,
  `flash_attn_aiw_padfill_kernel`, launched by the native beside the main kernel for padded
  graphs only -- inside the main kernel the same stores cost a VGPR in every form tried, and
  at `head_dim` 128 that cut occupancy (19% slower); the main kernels keep their VGPR and
  spill counts. Rows can instead be left as the buffer held them (AOTriton's behaviour, and
  free); the RDNA and aiw natives choose with one switch, `FILL_PADDED_ROWS`
  (`FlydslSdpaRdnaCommon.hpp`), on for every padded graph. CDNA has no such switch: a padded
  launch always fills (§7.8). Whole tiles past the length still run no KV iteration.
- **Keys past a batch's key length are masked** with the dense tail's own compare, so a
  batch with no key gives every row O = 0 and LSE = −inf.
- **A bias under padding** is laid out over the launch's extents (`[.., Sq, Skv]`, the longest
  sequence), and every family adds only each batch's real keys of it, whatever the bias holds past
  them (NaN included). The RDNA prefill and decode objects read it one key at a time within a view
  of the launch's extents; the aiw objects read 8-key vectors only on KV tiles wholly inside a
  batch's keys and the tail tile one clamped key at a time; CDNA's vectorized bias objects read
  4-key runs, with each batch's last real row viewed to the launch's key width (modification 37,
  §7.8), so they serve a padded bias as they do a dense one. Tested at every key length mod 8
  with NaN past each batch's keys and rows at the lowest finite value, −inf and NaN
  (`TestGpuFlydslSdpa{Rdna,Aiw,Cdna}Dispatch.PadsWithABiasAtEveryKeyLength*`,
  `TestGpuFlydslSdpaRdnaDispatch.DecodesPaddedBatchesWithABiasAtEveryKeyLength`).
- **The mask, per batch:** top-left masks and windows are the same literal bounds for every
  batch. A bottom-right diagonal sits at each batch's own `Skv_b − Sq_b`. The RDNA kernels
  compute that offset in the kernel for every bound. The aiw kernel resolves bottom-right
  causal per sequence (its `WINDOW_BOTRIGHT` sentinel) but takes any other bound as one
  literal per launch, so the aiw objects decline a bottom-right window or band under padding
  and the RDNA objects serve it.
- **What a dense launch pays** (kernel modification 26): the RDNA kernels read the lengths
  only when bit 1 of their `flags` argument (the LSE switch's word) says they are passed, so a
  dense launch loads nothing more. Measured against the objects before it (§5.8): within
  noise on gfx1101 and, but for one object, on gfx1201.
- **Tested** against a test-local per-batch reference (`TestGpuFlydslSdpaAiwDispatch.Pads*`,
  `TestGpuFlydslSdpaRdnaDispatch.Pads*`, `...PutsEachBatchsBottomRightMaskAtItsOwnCorner`,
  `...DecodesEachBatchAgainstItsOwnCache`, until hipDNN's reference serves padding): lengths 0,
  1, odd and full, keyless batches, bottom-right with more queries than keys, a bottom-right
  window (RDNA), GQA, a window, a mask, a sink, generic and padded head-dim tiers, batched
  decode with caches of 0, 1, short and full length, split several ways, lengths below 0 and
  past `S`, both lengths without `padding_mask`; O and the LSE filled with NaN beforehand and
  padded rows required to read exactly O = 0 and LSE = −inf. Each RDNA kernel change was
  mutation-checked against these on gfx1151 (modification 28: every step killed but the
  lower clamp, an equivalent mutant -- a negative length already acts as 0), and the
  natives' fill switches on gfx1151 and gfx1201.
- **Packed (THD), compact** (`servablePackedVarlen`), the form hipDNN's ragged reference runs:
  Q and O ragged through one INT32 `[B + 1, 1, 1, 1]` device table, K and V through one (the
  same one for self-attention, or another), each tensor's `ragged_offset_multiplier` its own
  sequence stride, so the stored offsets count tokens (AOTriton's and AITER's `cu_seqlens`),
  and token-major or head-major (`sequenceStride >= headDim`) Q/K/V/O layouts. The kernel reads sequence b's rows from `offset[b]` to `offset[b + 1]` and
  ignores the batch stride, which no matcher reads on a packed operand: a zero, negative or
  unaligned one is served, and its batch extent is still checked against the graph's. The
  offsets are the caller's to keep non-decreasing from 0 with no sequence past the extent, as
  the reference requires; for head-major packed Q/K/V/O, the caller must also keep
  `head_stride >= total_tokens * seq_stride` (since total tokens live on device, the full bound
  is not validated on the host; when `B > 1` and `S == 1`, the host overlap check steps
  `SEQ_AXIS` as extent 2, so `H > 1` operands still require `head_stride >= D + seq_stride`, or
  `head_stride >= 1 + seq_stride` for packed LSE, even if runtime `total_tokens <= 1`).
- **The LSE under packing** must be packed through Q's table too, token-major `[T, H]` or
  head-major `(H, T)` (a head's tokens one run apart, the sequence stride 1, any positive
  sequence stride accepted, one query row included; `isPackedStatsThrough`). Heads whose runs
  overlap decline (`LseHeadSeqOverlap`), and so does a separate table for the LSE
  (`LseThroughTheKeyTable`). A dense `[B, H, S, 1]` LSE needs each sequence's batch base,
  which the stacked launch does not have, so it declines. No LSE is fine.
- **Not served packed:** a mask (laid out by batch), on every family. Dropout is served packed
  wherever the family drops (§5.10, "Packed"). On aiw, a
  bottom-right mask other than plain causal (resolved per sequence only for causal, as under
  padding); the RDNA prefill objects move every bottom-right bound with each sequence's own
  lengths and serve them all. A sink is served. The RDNA decode objects decline packed graphs
  (their merge kernel indexes O by batch), so a packed one-query-row graph runs on the prefill
  objects. CDNA serves compact packing on its generic prefill objects under the same rules,
  and packing with both lengths too (§7.10).
- **RDNA prefill, packed (kernel modification 29):** bit 3 of `flags` makes the kernel read
  sequence b's token range from the two tables (the `ROW_OFF_Q` / `ROW_OFF_KV` pointers
  modification 26 appended, unread until then, so no argument moved). A batch's base is its
  first token's row times the batch stride, which the native passes as each operand's
  sequence stride (the LSE's too); its query and key counts are the tables' differences,
  clamped to `[0, S]`. Q's loads stop at the rows the sequence owns, so none reaches the next
  sequence or past the last; the K/V slices already stop at its key count. The read sits in
  the lengths' one branch on the flags word, so a dense launch still loads nothing.
- **Packed with both lengths (`servablePackedVarlenWithLengths`), cuDNN's form**: ragged
  operands as above plus both length tensors, with or without `padding_mask` (as over dense
  operands). Sequence b is then `seq_len[b]` tokens (clamped to `[0, S]`) from its table entry
  `offset[b]`, wherever `offset[b + 1]` lies: cuDNN's per-batch origins and lengths, hipDNN's
  ragged tensors under RFC 0014's per-batch rules (SEM-026). The tables may list the origins
  in any order and leave gaps, and their last entry need not bound the last sequence. A
  sequence owns its length's rows only: no store, padded-row fill included, reaches a token
  outside it, and its keys past the length are never read. Served on the RDNA prefill objects
  (both bits 1 and 3; modification 37). `seq_len_q` alone, `padding_mask` without
  `seq_len_kv`, or a length tensor the kernels cannot read declines, and so does every packing the
  compact form declines. **aiw declines it:** its kernel could read the form (`varlen_bits`
  STACKED, LENGTH INDIVIDUAL, POSITION ARRAY: `0x1515`; a length clamped to `Max_seqlen_q`,
  and no fill launch for a packed graph), but the engine does not take the form yet: serving
  it needs its query lengths bound and device cases (§5.4). On gfx12 the RDNA prefill objects
  serve it.
- **PyTorch's `seqused_k` is packed with both lengths** (`torch.nn.attention.varlen.varlen_attn(..., seqused_k=)`,
  AOTriton's `varlen_bits` 0x150B): Q packed through `cu_seqlens_q` with `seq_len_q[b]` its own
  token count (`cu_seqlens_q[b + 1] − cu_seqlens_q[b]`), K and V packed through `cu_seqlens_k`
  slots with `seq_len_kv[b] = seqused_k[b]`, at most the slot. That gives AOTriton's and
  FlashAttention's semantics exactly: sequence b attends to the first `seqused_k[b]` keys of its
  slot and never reads the rest, a bottom-right diagonal sits at `seqused_k[b] − Sq_b` (top-left
  does not depend on the length), and `seqused_k[b] = 0` leaves every row keyless (O = 0). One
  difference is a convention, not a result: a row no key reaches gets LSE = −inf here (hipDNN's
  and cuDNN's), where FlashAttention writes +inf and AOTriton +inf or about −2.4e38;
  `seqused_k` is inference-only, so no backward reads it, and an adapter maps it if a caller
  does. The decode objects decline packed graphs, so a `max_q = 1` KV-cache step runs on the
  prefill objects (no split-KV); paged K/V (`block_table`, which needs `seqused_k`) declines
  on every family. A `seqused_k` past its slot, which PyTorch forbids, would reach the next
  sequence's keys; the caller keeps each length within its region, as hipDNN's references
  require of a layout (no two sequences share a token).
- **`seqused_k` without `seq_len_q`** (SEM-028, PyTorch's own call: it has no `seqused_q`):
  `seq_len_kv` alone beside the packing above, with or without `padding_mask`. Each sequence's
  query rows are its slot. The graph matcher binds Q's table as the query lengths
  (`queryLengthsFromOffsets`), and the RDNA prefill and CDNA generic launches set their
  query-from-table flag (RDNA modification 37, CDNA modification 47): the kernel takes Q's
  counts from Q's table, K's from `seq_len_kv` at K's origins in any order. On
  aiw it runs AOTriton's own `seqused_k` bits, 0x150B (Q compact; K STACKED, LENGTH INDIVIDUAL
  from `seq_len_kv`, POSITION ARRAY from K's table), with no fill launch, since no row is
  padded; aiw clamps a key length to `Max_seqlen_k`, not to the slot, so a length past its slot
  (an error in PyTorch and the reference) reads past it there, as AOTriton does. A dense K/V
  beside the ragged Q declines (hipDNN's references serve it). Tested by
  `TestFlydslSdpaSequsedK*` (the binding, the objects that run it, a decline per field) and on
  the device by `MirrorsSequsedKWithoutSeqLenQ` (RDNA prefill, aiw, CDNA: the `seqused_k` cases
  above without `seq_len_q`, against the per-sequence and CPU references; the CDNA case in the
  comprehensive tier),
  `MirrorsSequsedKAtKeyOriginsInAnyOrder` (the same with K's origins out of order) and the
  frontend lane's `PackedWithSeqLenKvAlone` and `StandardRaggedOrigins/*`.
- **Per-batch origins in any order** (SEM-026's ragged layout rules; RDNA modification 37,
  CDNA modification 47): `TestGpuFlydslSdpaRdnaDispatch.PacksSequencesAtOriginsInAnyOrder` and
  `TestGpuFlydslSdpaCdnaDispatch.PacksSequencesAtOriginsInAnyOrder` (RDNA prefill, CDNA) and
  `MirrorsSequsedKAtKeyOriginsInAnyOrder` (the `TestGpuFlydslSdpa{Rdna,Aiw,Cdna}Dispatch`
  cases) put
  Q's and K's sequences out of order with gaps between them and a last table entry of 0; the
  harnesses check every token no sequence owns keeps its fill. The `...AtAHeadDimOffEight`
  variants (RDNA prefill and CDNA both forms, aiw the `seqused_k` one; the CDNA ones in
  `TestGpuFlydslSdpaCdnaComprehensiveTier`) run them at head dim 53,
  over the head-dim padding copies (§7.12), which copy each sequence's own length from its
  table entry in and back; the copies before they took the lengths, which sized a sequence by
  `offset[b + 1] − offset[b]`, fail them. The frontend lane's
  `StandardRaggedOrigins/*` cases run the same forms through `Graph::sdpa` against hipDNN's CPU
  reference graph executor, which addresses each batch at its origin for its length. The
  objects before modifications 37 and 47, which clamped a length to `offset[b + 1] −
  offset[b]`, fail these cases. What stays declined, each with a decline case
  (`Packed/...FieldDeclines`): INT64 tables (`Int64Offsets`), a table or length batch stride
  other than 1 (`OffsetsAtAStrideOfTwo`, `LengthsAtAStrideOfTwo`), offsets that count
  elements rather than tokens (`*CountingElements`), packed Q/K/V/O with `sequenceStride < headDim` (`OverlappingQuerySequenceStride`),
  an LSE through another table than Q's or whose heads overlap
  (`LseThroughTheKeyTable`, `LseHeadSeqOverlap`): the kernels read int32 token offsets at
  consecutive entries (head-major packed Q/K/V/O with `sequenceStride >= headDim` is accepted
  alongside token-major). All of this holds for a valid table: the caller
  must keep each origin plus its length inside the allocation, with no two sequences
  overlapping. The engines never read the table values on the host, so this is not checked.
- **Tested** on gfx1201 (`TestGpuFlydslSdpaAiwDispatch.Packs*`, `...PutsEachPacked*`): the
  harness packs the dense values token-major and unpacks O and the LSE, so the per-sequence
  reference above applies unchanged; lengths 0, 1, odd and full, keyless sequences,
  bottom-right with more queries than keys, GQA, a window, a sink, a padded tier, one table
  for every operand. Every matcher gate has a decline case (`Packed/...FieldDeclines`) and was
  mutated; so were the native's packed paths (the VarlenBits, K's table, the per-sequence
  window, the bound K table), each failing these device cases on gfx1201.
- **Tested, RDNA prefill** (`TestGpuFlydslSdpaRdnaDispatch.Packs*`, `...PutsEachPacked*`,
  on gfx1151, gfx1101 and gfx1201): the same harness and reference; lengths 0, 1, odd and
  full, keyless sequences, bottom-right causal and a bottom-right window with GQA, a generic
  tier, a sink, one table for every operand; packed with lengths: lengths 0, below and past
  the slot, keys cut short, with and without `padding_mask`, a sink; a slot's rows past its
  length stay unwritten. The packed buffers hold exactly the sequences' tokens, so a load past the last
  sequence would leave the allocation. An empty sequence reads at token 0, not at its table entry
  (modification 38), so a trailing empty one (`cu_seqlens [0, 5, 9, 9]`) reads nothing past the
  tensor whatever the compiler does with the prologue's loads. Before it, the 48 gfx11 16-bit
  dropout objects at head dim 64 or 96 (their specialized and generic tiers) issued their Q
  loads ahead of the empty KV loop's branch and so read one row past Q; every other RDNA
  prefill object loads Q behind that branch, which an empty sequence takes.
  `ReadsNothingPastExactBuffersForATrailingEmptySequence` (RDNA prefill, aiw, CDNA; the last
  sequence empty on the query side, the key side or both; on gfx11 the RDNA prefill case also
  drops, bf16 and f16 at head dim 64) puts every packed operand in a buffer whose next page is
  unmapped, so a kernel that reads or writes past the tensor faults (a read one element past
  such a buffer is a memory-access fault on gfx942 and gfx1201). On gfx1100 the gfx11 objects
  from before modification 38 fault on its first dropping case (an illegal memory access).
  `seqused_k` itself
  (`TestGpuFlydslSdpaRdnaDispatch.MirrorsSequsedKOnPackedKeySlots`): slots longer than
  `seqused_k` with NaN in every K and V element past it, so a read of the tail turns rows NaN;
  no mask, top-left and bottom-right; one query row; more queries than used keys;
  `seqused_k = 0`; GQA; bf16 and f16. Checked against the per-sequence reference and against
  hipDNN's CPU reference: a graph packed with both lengths, every length inside its slot is the form hipDNN's
  executors run as the dense padded graph (`RaggedSdpaDensify.hpp`), so both harnesses pass it
  the dense values they packed from, slot tails included. Passing the slot as the device
  length (the kernel then reads the tail) fails it, and so does an offset in O seen only by the
  CPU-reference check.
- **What packing costs:** nothing measurable on gfx1201 -- packed at full lengths times as the
  same problem dense (0.998–1.003×, §5.8).

### 5.10 Dropout

hipDNN states dropout cuDNN's way: `dropout_probability` with a seed and an offset tensor
(`FlydslSdpaDropout.hpp`, shared by every family's graph matcher).

| | aiw (gfx12) | RDNA prefill, decode | CDNA |
|---|---|---|---|
| Probability in (0, 1) with seed and offset | **served** by 96 `has_dropout` objects: bf16/f16 × causal × `head_dim` 64, 128, 256 × {no mask, a mask in the query's dtype, an f32 mask, either mask read one key at a time} (60), and the padded 96, 160 and 224 tiers × {no mask, either mask} (36: any multiple of 8 up to 224), no sink, dense, padded or packed (but padded with a bottom-right window or band, below) | prefill on gfx11: **served** by 108 `has_dropout` objects: the dropout twins (kernel modification 27; 48: bf16/f16 × causal × `head_dim` 64, 96, 128, 256 × {no bias, an f32 bias, one in the query's dtype}), the generic tiers' dropout builds (48: every multiple of 8 up to 256, the same three bias choices) and 12 exact-f32 objects (§5.11), no sink, dense, padded or packed; prefill on gfx12: f32 on its 12 exact-f32 dropout objects (§5.11), 16-bit on the aiw objects; decode: declined | **served** by `has_dropout` objects on the generic prefill tiers, 82 on gfx942, 76 on gfx950 and 72 on gfx90a: the exact dropout objects and the buckets' dropout builds (with no bias, a vectorized bias or one read one key at a time), 16-bit, and 12 f32 (§7.11), §7.9 |
| Probability 0 | the plain objects (the undropped result) | the plain objects | the plain objects |
| RNG dump (`rng_dump`) of a dropping graph | **served**: the mask writer after the attention launch | prefill on gfx11: **served** the same way; elsewhere the graph's dropout is declined | **served** the same way, padded and packed graphs included (§7.9) |

- **The mask is AOTriton's**, bit for bit from AOTriton 0.14.1 (PyTorch 2.16) on: Philox4x32-10
  keyed by the seed, one counter per 4 keys of a (batch, query head, row) at
  `offset1 + offset2 + ((b·Hq + h)·Sq + i)·cdiv(Skv, 4) + j/4`, key `j` taking word `j % 4`,
  kept iff that word as int32 exceeds `int32(f32(p − 0.5)·2³²)`. Checked against AOTriton
  b5e8cfb's `fast_dropout_mask` and the host oracle the tests use. **PyTorch 2.10 bundles
  AOTriton 0.11.1, whose words 1 and 2 sit the other way round** (columns `4g + {0, 2, 1, 3}`),
  so its masks differ from these; AOTriton 0.14.1 (checked through PyTorch 2.16's flash path,
  dense and packed) and b5e8cfb draw the same bits. Releases between 0.11.1 and 0.14.1 are
  not checked. cuDNN's mapping is undocumented: the promise there is the same semantics (keep with probability `1 − p`, kept
  probabilities scaled by `1/(1 − p)`, the softmax normaliser and the LSE undropped), not the
  same bits.
- **The threshold is computed in f32**, as AOTriton's kernel does it; PyTorch-ROCm applies
  exactly that one (measured at probabilities where the f32 and double forms disagree on an
  element). `philox.py`'s host helper computes it in double and is not used.
- **One graph, one mask:** the mask depends only on the seed, the offset, B, Hq, Sq, Skv and
  each element's position, not on the tile schedule; each query head of a GQA group draws its
  own.
- **Seed and offset:** `[1, 1, 1, 1]`, INT64 on the device (8-byte aligned; the kernel reads
  it there, as PyTorch passes it), or INT64/INT32 by value (widened on the host; a seed given by
  value is written to 8 bytes of workspace with two memsets on the launch stream, so the
  launch stays capturable). By value still needs rank-4 dims and strides: `set_value()` resets
  them to `{1}`, so call `set_dim({1, 1, 1, 1}).set_stride({1, 1, 1, 1})` after it. INT32 on
  the device, a seed or offset without a probability, a
  probability outside [0, 1), and the mask-and-scale form decline.
- **The RNG dump** (`rng_dump`, `FlydslSdpaRngDump.hpp`): the keep mask the launch applied,
  FLOAT `[B, Hq, Sq, Skv]`, 1 kept and 0 dropped, which hipDNN's references apply as the
  explicit mask (scaled by `1/(1 − p)`) and keep-rate check. It is written by its own small
  kernel, the `sdpa_dropout_mask` op: one object per target (gfx11-generic, gfx12-generic,
  gfx90a, gfx942, gfx950), drawing the same counters through the same `philox.py`, one thread
  per counter. The dropping engines' natives launch it on the attention launch's stream, after
  it, only for a graph that names a dump, so no attention object changed (byte-identical, their
  digests untouched). It holds the raw keep bit at every element, masked keys, padded rows and
  keys past a batch's length included: those are draws the attention kernel makes and discards,
  and the references' keep-rate check counts the whole buffer. Its objects ship under an engine
  of their own, `hipkernel:flydsl_sdpa_dropout_mask`, which serves no graph; a native finds the
  object beside its own (`sdpa_dropout_mask/<target>/` in the same arch shard), and an object
  whose shard lacks it declines a dump at kernel match. Served: FLOAT, the graph's extents,
  packed row-major strides (any stride on an axis of one element), a plain device tensor at a
  4-byte-aligned base, under 2³¹ draws (the writer's grid), with a probability above 0.
  Declined: any other dtype, extent, rank or layout, virtual, pass-by-value or ragged dumps, a
  dump with probability 0 (the plain objects apply no mask) or without dropout, a dump that is
  another of the node's tensors. Over packed operands the dump is still the dense FLOAT
  `[B, Hq, Sq, Skv]` above (below, "Packed"). Tested: every gate, over dense and packed operands
  (`{,Packed}RngDump/TestFlydslSdpa{Rdna,Cdna}FieldDeclines`, `TestFlydslSdpaRngDump*`,
  `TestFlydslSdpaCdnaKernelMatch.RunsADumpOnlyBesideTheWriter`), and on the device the dump
  equal to the oracle's mask bit for bit at every element with hipDNN's keep-rate check, O
  equal to hipDNN's CPU reference run with the dump as its mask, and the undropped LSE
  (`TestGpuFlydslSdpa{Rdna,Aiw,Cdna}Dispatch.WritesTheRngDumpItApplied`).
- **Under padding** (as on CDNA, §7.9): each batch draws its mask at the launch's extents
  (`Sq`, `Skv` the padded maxima, `i`, `j` positions within the sequence), AOTriton's own varlen
  scheme (its `max_seqlen_q/k`), so a padded batch's real rows keep the dense graph's bits; padded
  rows are filled O = 0, LSE = −inf as without dropout, and keys past a batch's length are masked
  before the draw is applied. The gfx11 twins pass the launch's lengths to the Philox plane and
  replace only their local extents with the batch's (kernel modification 27); the aiw native
  passes the graph's extents as the maxima. With or without `padding_mask`, a bias in either
  dtype, GQA and either corner. The
  dump of a padded graph holds the raw bit at padded rows and past each batch's keys, the
  dense graph's. **One gfx12 decline remains (backlog):** padded with a bottom-right window or
  band, since the aiw kernel resolves only bottom-right causal per sequence (§5.9) and on gfx12
  only the aiw objects drop; gfx11 and CDNA serve that graph, and gfx12 serves it
  dense or undropped. Closing it is an aiw kernel change (per-sequence bounds) or gfx12 RDNA
  dropout twins. Tested: the mask read off O bit for bit under padding, the undropped LSE with
  keyless and query-less batches, the dump against the oracle at every element and O against
  the CPU reference with the dump and the lengths, and a bias under padding
  (`TestGpuFlydslSdpa{Rdna,Aiw}Dispatch.*UnderPadding`); one padded graph runs under the same
  name on every family (`TestGpuFlydslSdpa{Rdna,Aiw,Cdna}Dispatch.WritesTheCrossFamilyPaddedRngDump`),
  so the gfx11, gfx12 and CDNA dumps of it equal one oracle's.
- **Packed (THD, §5.9, §7.10):** served on the same dropout objects, compact or with per-batch
  lengths (the aiw objects take compact only, and `seq_len_kv` alone, as without dropout).
  Each sequence draws as under padding: `b` is the sequence's index in the offset tables, `i`
  and `j` are positions within the sequence (not token indices in the packed buffer), and `Sq`,
  `Skv` are the graph's declared extents (the maxima, `dims[2]`). This is AOTriton's varlen
  scheme (`off_z` the sequence, `Max_seqlen_q/k`), and what PyTorch's varlen path passes it
  (`max_seqlen_q/k`). So dense, padded and packed storage of one problem draw one mask. No
  object changed: every family's dropout objects already drew at the launch's extents and at
  positions within the sequence, and read the row-offset tables at runtime (RDNA kernel
  modification 29, CDNA vendored-kernel modification 34, aiw's own varlen). Only the matchers'
  decline went. The dump of a packed graph is the dense graph's: FLOAT `[B, Hq, Sq, Skv]`,
  dense, with the raw bit past each sequence's lengths. A ragged dump declines. hipDNN's
  references run the packed graph as the dense padded one (`RaggedSdpaDensify.hpp`) with the
  dump as its mask. A bias over packed sequences still declines, as without dropout. Matches
  PyTorch 2.16's bundled AOTriton 0.14.1 for the same seed, offset and maxima. Tested: every
  dropout, packing and dump gate over packed operands
  (`{PackedDropout,PackedAndDropping,PackedRngDump}/TestFlydslSdpa{Rdna,Cdna}FieldDeclines`,
  `Dropout/TestFlydslSdpa{Rdna,Cdna}GraphAccepts.Packed*`,
  `TestFlydslSdpa{Rdna,Cdna}F32Graph*` `PackedAndDropping`,
  `TestFlydslSdpaPackedKernelMatch.DropsOnTheAiwAndRdnaPrefillDropoutObjectsOnly`,
  `TestFlydslSdpaCdnaKernelMatch.DropsPackedSequencesOnTheGenericPrefillDropoutObjectsOnly`).
  On the device, one case list on every family (`packedDropoutSpecs`,
  `TestGpuFlydslSdpa{Rdna,Aiw,Cdna}Dispatch.DropsPackedSequencesWithTheDenseMask`) covers: the mask
  read off O bit for bit; mixed lengths with a query-less and a keyless sequence; GQA; no mask
  and both causal corners; the undropped LSE; the dump against the oracle at every element with
  hipDNN's keep-rate check and O against the CPU reference with the dump; a seed and offset by
  value; one table for every operand; slots with per-batch lengths; and one-signed U[0, 1)
  values in both 16-bit dtypes with O's mean signed error bounded (a P truncated to bf16 fails
  it). The standard tier runs the CDNA case at the unmasked bit-for-bit mask and the
  bottom-right GQA case with the undropped LSE, the RDNA prefill and aiw ones at every case but
  the one-signed values (`TestGpuFlydslSdpaRdnaComprehensiveTier.DropsPackedSequencesOverOneSignedValues`);
  `TestGpuFlydslSdpaCdnaComprehensiveTier.DropsPackedSequencesWithTheDenseMask` runs the whole
  list. The same cases but the one-signed ones run in f32 on the f32 dropout objects
  (`packedF32DropoutSpecs`, `TestGpuFlydslSdpaRdnaDispatch.DropsF32PackedSequencesWithTheDenseMask`
  and `TestGpuFlydslSdpaCdnaComprehensiveTier.DropsF32PackedSequencesWithTheDenseMask`;
  on gfx12 the only RDNA prefill dropout objects). The references also run
  `TestRaggedSdpaDensify.PhiloxDropoutThroughTheRewriteAppliesTheDenseDump` and
  `TestGpuRaggedSdpaDensifyDevice.PhiloxDropoutWithItsDumpMatchesCpu`, and the frontend-built lane
  `StandardPackedDropout/IntegrationGpuFlydslSdpaFrontendParity`.
- **Dropout with a strided mask and at `head_dim` 96 on gfx12:** the gfx12 dropout objects gained builds that read a mask one
  key at a time (24, so a mask broadcast along the keys or at any key stride drops on gfx12 as on
  gfx11) and the padded 96 tier's dropout builds (12, `head_dim` 96 and the multiples of 8 below
  it, as gfx11's d96 twins); CDNA's buckets gained dropout builds (§7.9). Tested against hipDNN's
  CPU reference through the dump, with the bias where there is one, under one case list on every
  family (`TestGpuFlydslSdpa{Rdna,Cdna}Dispatch.ServesTheParityExtrasAsTheCpuReferenceDoes`), and
  through the frontend-built lane.
- **AOTriton's dropout widths** (its in-contract suite: every multiple of 8 to 96, then 128,
  160, 192, 224, 256): gfx11's generic tiers up to 64, 96, 160 and 256 gained dropout builds
  (48: no bias, an f32 one and one in the query's dtype, each tier's plain schedule, no spill;
  every multiple of 8 to 256 now drops on gfx11, 104-120 on the 160 tier, 168-248 on the 256
  tier, whose extra columns cost 14-33% at 192-224, deferred in §5.8),
  and gfx12's padded 160 and 224 tiers (24: no mask, one in the query's dtype and an f32 one;
  the 224 builds spill 23-29 VGPRs, allowed per class with the measured counts, as their plain
  twins spill 16-26): every multiple of 8 to 224 drops on gfx12. The padded tiers' dropout
  builds read Q/K's and V's widths apart, so they drop on a pair up to the tier, MLA 192/128 on
  the 224 tier included (`DropsWithQueryKeyAndValueHeadDimsThatDiffer` up to 96/96, gfx1201).
  Tested: the mask bit for bit and O against the reference at 48, 80, 160, 192 and 224 on gfx11
  (`DropsAtTheGenericTiersWidths`, in the comprehensive tier's
  `Comprehensive/TestGpuFlydslSdpaRdnaComprehensiveTier`) and at 136, 160, 192 and 224 on gfx12
  (`DropsAtThePaddedTiersWidths`), with and without a bias in either dtype, causal and not.
- **Declined**, each a row of objects when a model needs it: dropout with a
  sink, at 232-248 and a pair wider than 224 on gfx12, past 256, with a pair on gfx11 (no pair
  tier drops), on the RDNA gfx12 prefill objects in 16 bits (the aiw objects serve gfx12; f32 drops
  there, §5.11), and on the decode objects
  (CDNA's own dropout objects and its declines: §7.9). Decode objects never serve dropout
  (inference); a dropping graph with one query row runs on the prefill objects.
- **Tested:** the oracle against AOTriton's own masks (`TestFlydslSdpaPhiloxOracle`), every
  matcher gate (`Dropout/TestFlydslSdpaRdnaFieldDeclines`, `TestFlydslSdpaDropout*`), and on
  gfx1201 the mask read off O bit for bit (Q zero, V the identity), the full output and the
  undropped LSE against the reference with the oracle's mask, a seed and offset by value, and
  probability 0 (`TestGpuFlydslSdpaAiwDispatch.Drops*`); on gfx1151 the same for the RDNA
  twins: the mask bit for bit at `head_dim` 64, 96 (causal), 128 and 256 (causal), the
  undropped LSE with GQA and a bottom-right mask, seed and offset by value
  (`TestGpuFlydslSdpaRdnaDispatch.Drops*`). Each of the RDNA kernel's dropout steps (the peer
  bit trade, the signed compare, offset1, the scale, the query-head plane, the bit order) was
  mutated and the mutant failed these tests.
- **The RDNA twins (kernel modification 27)** draw the mask after the row sum, so `l` and the
  LSE stay undropped, and fold `1/(1 − p)` into `1/l`. gfx11's WMMA layout gives a lane the
  even or the odd keys of 16; each lane draws the 8 consecutive keys of its half (two Philox
  counters) and trades the packed keep bits with its xor-16 peer, one shuffle per 16 keys. At
  `head_dim` 128 a twin re-reads Q per K-step and at 256 splits its columns two ways, where
  its plain twin does not: with the Philox state the plain schedules spill (29 and 2 VGPRs).
  The twins take 169–244 VGPRs, no spill.

### 5.11 Exact f32 (RDNA prefill)

AOTriton runs fp32 on gfx11 and gfx12 as exact IEEE fp32 (`TRITON_F32_DEFAULT=ieee`; with no f32
WMMA, Triton lowers the dot to FMAs). The prefill kernel does too (kernel modification 34): an
f32 build computes both products as f32 FMAs on the VALU, P stays f32, and every other part of
the kernel (the masks, the bias, the softmax, the LSE, dropout, padding and packed sequences)
runs unchanged, because each lane computes exactly the scores its WMMA accumulator would hold.
gfx11-generic and gfx12-generic each ship 24 objects:

| | |
|---|---|
| tiers | generic, Q/K/V width read at runtime: every multiple of 8 up to 64, 128 and 256 |
| per tier | causal or not × {no bias, an f32 bias} × {no dropout, dropout} |
| schedule | 128-row tiles, BLOCK_N 32; the 256 tier splits O's columns across two workgroups (`dv_split` 2) and leaves its LDS rows unpadded (two f32 tiles of 32 rows by 256 fill the 64 KiB) |
| registers | 151-241 VGPRs, no spill; Q is read through a bounds-checked buffer descriptor 16 columns at a time, one group ahead, in a loop over the groups, so a group is one register plus immediate offsets (with an address per read, the KV loop hoisted and held all of them) |

- **The graph:** `FLOAT` Q, K, V and O, with `mma_core_mode` unset or `FLOAT` (`HALF` or
  `BFLOAT16` would ask for a reduced-precision MMA these objects do not run), any mask, the LSE, an
  f32 bias (the query's dtype), dropout, padding and packed sequences, any scale (a zero, negative
  or subnormal one runs on the f32 bias objects with an f32 zero bias, as a 16-bit graph does on
  its `bias_q` objects), GQA and V heads of their own. Q's slice must fit the 32-bit range, as K's
  and V's do, all counted in 4-byte elements.
- **Declined in f32:** a sink, a V head dim of its own (no pair tier), widths past 256 or not a
  multiple of 8, and the decode and aiw engines (a short f32 query runs on these prefill objects).
- **Precision:** within 1e-5 of the double reference on operands with full 24-bit mantissas (a
  16-bit narrowing of an operand or of P misses that by orders of magnitude), the LSE within 1e-3.
- **Speed:** 4-8× the 16-bit objects' time on gfx1100 at `head_dim` 64-128 (10-12× at 256), 6-13×
  on gfx1201 (13-16× at 256); §5.8, deferred item 14.
- **Tested:** `TestFlydslSdpaRdnaF32Graph`, `TestFlydslSdpaRdnaF32GraphAccepts`,
  `TestFlydslSdpaRdnaF32Declines` (every new gate, mutation-checked), `TestFlydslSdpaRdnaF32KernelMatch`
  (the f32 objects only, the f32 zero bias, the shipped classes on both families), on the GPU
  `TestGpuFlydslSdpaRdnaDispatch.ComputesF32ExactlyOnEveryTier`,
  `ComputesF32WithABiasDropoutAndAZeroScale` (the keep mask against the oracle, the bias against
  hipDNN's CPU reference too) and `ComputesF32PaddedAndPackedSequences`, the per-object suite, the
  census (`ShipsEverySpecializedAndGenericVariantOnce`) and the frontend-built lane (`F32Io`,
  `F32WithABias`, `F32WithLengths`).

## 6. The instance budget: what is baked, what is runtime, and why

Every feature is either a **runtime argument** (one object serves it, at whatever
cost it adds when unused) or a **compile-time axis** (more objects, each paying
only for what it computes). The count of objects is a cost too — every one is
built, reviewed, packed into every member shard and verified — so neither side
wins by default. The rule this provider follows:

1. **Default classification.** A per-launch scalar that changes only loop
   bounds, addresses or the epilogue is a runtime argument: lengths, head
   counts, strides, scale, mask offsets and bounds, `lse_on`. Anything that adds
   work per score in the inner loop or keeps extra state live in registers (an
   additive bias tile, softcap, ALiBi), or that changes the schedule (a
   `head_dim` 256 layout, a decode tile), is a compile-time axis.
2. **The gate.** A runtime feature stays runtime only if, with the feature
   unused, the shipped object matches a build with the feature compiled out: no
   spill, no lost occupancy, and time within the measurement noise on a fixed
   shape set (repeated, interleaved runs; a difference counts only when its sign
   repeats). One that fails becomes a compile-time axis or is restructured.
3. **Axes are model-determined, never request-determined.** `dtype`,
   `head_dim`, `causal`, a future `has_bias` — properties of the model a graph
   comes from. Never a sequence length, head count or window width: those stay
   runtime, so the count does not grow with the shapes a model is run at. Nor a
   feature's value -- epsilon, softmax scale, a bias, a sink, a mask bound or a
   dropout probability: a feature's presence may be an axis (`has_bias`,
   `has_sink`, `causal`), its value is always a runtime argument. The one
   request-determined exception is a fast path beside a generic object that
   serves every request, admitted by the kernel matcher only where it applies
   (CDNA `kv_align` 64, `any_diagonal` 0, §7.1); removing it changes speed,
   never coverage.
4. **An axis splits only what needs it.** A bias variant adds bias objects; it
   does not double the table. Specialized fast objects are added beside a
   generic one only where they measurably win, ranked by `priority` (the RMSNorm
   pattern, §1).

The measurements behind each decision are kept outside the repository; what is
recorded here is the decision and the gate it passed.

Trained UHD models are installed for the FlyDSL SDPA engines on these architectures
(under each op's `heuristics/`, bound per arch by `gen_descriptors.py`, see the
[README](README.md)):

| Engine | Engine estimate (`predict_engine`) | Kernel ranker (`sort_kernel_catalog`) |
|---|---|---|
| `sdpa_aiw` | gfx1201 | gfx1201 |
| `sdpa_cdna` | gfx90a, gfx942, gfx950 | gfx942 |
| `sdpa_cdna_decode` | gfx90a, gfx942, gfx950 | -- |
| `sdpa_cdna_dualwave` | gfx950 | -- |
| `sdpa_rdna` | gfx1100, gfx1101, gfx1151, gfx1201 | -- |
| `sdpa_rdna_decode` | gfx1100, gfx1101, gfx1151, gfx1201 | -- |

Elsewhere an SDPA engine orders its kernels by descriptor `priority` (the native ranker),
its engine estimate is the `default` slot the loader disables, and autotune measures the
order. Each installed model records the selector revision it was trained against, which
digests the engine's kernel catalog and ranker: a change to an SDPA catalog, its kernel
fields or a ranker makes those models refused at run time, so such a change retrains or
re-stamps them in the same pull request (`python -m uhd_gen restamp`, which the failure
names, or by hand when the tool refuses and its steps say so). `TestShippedEnginePredictors`
(the engine-predictor census) fails the build on a stale L1 stamp, and
`TestFlydslModelBinding` on a ranker the loader refuses.
The RMSNorm engines (`rmsnorm`, `rmsnorm_bwd`) keep their trained
models; their catalog is unchanged.

### 6.1 Runtime features audited against compiled-out builds

| Feature (SDPA) | Where its cost would be | Result | Decision |
|---|---|---|---|
| Bottom-right alignment, right-side bands, sliding windows | scalar setup, the KV loop's start; the per-score compare exists without them | ≤ 9 VGPRs, ~10 SGPRs; time within noise on every shape | runtime |
| Keyless-row guard (O = 0, LSE = −inf) | one select per KV step, one in the epilogue | 0 VGPRs; time within noise | runtime |
| LSE output (`lse_on`) | epilogue only | 0 VGPRs; time within noise | runtime |
| Separate V head group (`Hk ≠ Hv`) | one scalar divide for V's slice | 0 VGPRs, up to ~15 SGPRs; time within noise on every shape | runtime |
| Runtime head_dim | masked loads and stores in every K step | compile-time by the rule (a generic tier beside the specialized objects); the specialized objects' instructions are unchanged | baked axis, +8 |
| Additive bias | per-score loads and an add in the inner loop | compile-time by the rule (`has_bias`); its arguments are appended to every object's list, and the plain objects' instructions are unchanged | baked axis, +16 |
| Additive bias on the decode objects | per-score loads and an add in the inner loop | tried as a runtime argument (a uniform branch skipped with no bias bound): `head_dim` 64 slower with no bias, beyond noise with a repeating sign; testing it once and running one of two copies of the KV loop instead spills at 128 and 256, the register allocation being the larger copy's | baked axis, +16 |
| Row tiles on the decode objects (groups over 16 rows) | the row tile as the grid's second dimension; no work per score | 0 VGPRs; time within noise on every decode shape (computing the tile from the block index instead cost a few percent on short d64 decode, sign repeating). The bias objects are left one tile: theirs spill 2 VGPRs at `head_dim` 128 and up with it | runtime, not on the bias objects |
| Head-dim pairs (`hd_pair`) | a schedule, not a feature: the partial-score exchange through LDS, behind the barrier that already publishes V | compile-time by the rule; objects without it compile to identical code | baked, replaces `dv_split` above 128 |
| Per-batch lengths (padding, modification 26) | a flag test and two scalar loads per workgroup, under the flag only | tried as a branch on the length pointers and as a branchless read: both cost short launches 2–8%; behind a bit of the LSE flag word, within noise but for one object (§5.8) | runtime |
| Idle-wave skip (rows past `seq_len_q`) | one branch per KV tile | removing it gains a few percent on small f16 non-causal prefill (`head_dim` 64) and nothing elsewhere, and roughly doubles every partly empty tile the decode objects do not take — K and V with different head counts, chunked prefill of fewer than 128 rows, a bias on a generic head_dim | kept, re-measured with the decode family in place |
| Sink dtype (FLOAT, the query's, or the other 16-bit one, the last unused by hipDNN; SEM-022 and kernel modification 33), sink objects only | two 16-bit loads and a select where the sink's logit is read, once per row or workgroup in the epilogue (or the decode merge), in arguments the objects already had | VGPRs and LDS unchanged on 215 of the 216 sink objects (a gfx950 bias-and-sink object uses one fewer VGPR); against the objects before it, within noise on every shape, sign not repeating (§5.8, §7.5); objects without a sink byte-identical | runtime |

### 6.2 Instance ledger

Objects per generic family; each family's set is packed into every member arch's
shard, so the shipped count per arch is the same as the authored count.

| Op | Axes (compile-time) | Objects | Status |
|---|---|---|---|
| RMSNorm forward | phase (2) × [gamma form (2) × dtype (2) × {generic N, ten baked widths}, plus generic-N f32] (§1) | 90 | shipped, `gfx11-generic` (and gfx90a, gfx942, gfx950) |
| RMSNorm backward | gamma form (2) × dtype × {three bounded generic tiers, twelve baked widths for 16-bit} (§2a) | 63 | shipped, `gfx11-generic` (and gfx90a, gfx942, gfx950) |
| SDPA forward | dtype (2) × head_dim {64, 96, 128} × causal (2) | 12 | shipped, `gfx11-generic` |
| SDPA forward, `head_dim` 256 | dtype (2) × causal (2); own schedule (Q re-read, `dv_split` 2) | 4 | shipped, `gfx11-generic`; the 12 above rebuilt byte-identical with it in the source |
| SDPA forward, additive f32 bias | one bias object beside each of the 16 above (`has_bias`) | 16 | shipped, `gfx11-generic`; the 16 plain objects compile to identical code with the bias arguments appended |
| SDPA forward, generic head_dim | dtype (2) × causal (2) × largest head {128, 256}; head_dim a runtime argument; no bias | 8 | shipped, `gfx11-generic`; the 32 above compile to identical code with the head_dim argument appended |
| SDPA forward, narrower generic tiers | dtype (2) × causal (2) × largest head {64, 96, 160}, for the odd head dims models use; exact 160/192 objects measured within a few percent of these tiers and not added | 12 | shipped, `gfx11-generic`; the 72 above rebuilt byte-identical with kernel modification 16 in the source |
| SDPA forward, generic tier up to 224 | dtype (2) × causal (2); two output-column tiles, where the 256 tier needs four; a separate up-to-192 tier measured only a few percent faster and was not added | 4 | shipped, `gfx11-generic`; the 84 above unchanged |
| SDPA decode | dtype (2) × head_dim {64, 96, 128} × causal (2); its own kernel plus merge kernel per object | 12 | shipped, `gfx11-generic`; the 40 prefill objects unchanged |
| SDPA decode, `head_dim` 256 | dtype (2) × causal (2); output columns split across two workgroups (`dv_split` 2) | 4 | shipped, `gfx11-generic`; the 52 above rebuilt byte-identical with it in the source |
| SDPA decode, additive f32 bias | one bias object beside each of the 16 above (`has_bias`) | 16 | shipped, `gfx11-generic`; the 16 plain decode objects compile to identical code with the bias arguments appended, the 40 prefill objects are unchanged |
| SDPA decode, generic head_dim | dtype (2) × causal (2) × largest head {96, 256}; head_dim a runtime argument (appended to both kernels), K/V columns past it never fetched; no bias | 8 | shipped, `gfx11-generic`; the 32 decode objects above compile to identical code with the head_dim argument appended, the prefill objects are unchanged |
| SDPA forward and decode, bias in the query's dtype | one object beside each of the 32 f32-bias objects above (`bias_q`), the bias read as bf16/f16 and widened to f32 (kernel modification 19) | 32 | shipped, `gfx11-generic`; the 108 above rebuilt byte-identical |
| SDPA forward, MLA (V narrower) | dtype (2) × causal (2); Q/K 192, V 128 (`head_dim_v`, kernel modification 20); the 192 schedule (head-dim pairs); no bias | 4 | shipped, `gfx11-generic`; the 140 above rebuilt byte-identical |
| SDPA decode, wide heads with one KV head | dtype (2) × causal (2) × {Q/K 576 with V 512 (absorbed MLA), 512/512}; the output columns split four ways (`dv_split` 4, 128 each, the d256 objects' register footprint); Q re-read per K-step; no bias | 8 | shipped, `gfx11-generic`; the 144 above rebuilt byte-identical |
| SDPA forward and decode, attention sink | dtype (2) × `head_dim` {64, 128} × causal (2) × {prefill, decode}; a per-head logit in the query's dtype (`has_sink`, kernel modification 21 and the decode kernel's own); no bias | 16 | shipped, `gfx11-generic`; the 152 above compile to identical instructions with the sink arguments appended |
| SDPA forward and decode, a bias on the generic tiers | an f32-bias and a query-dtype-bias object (`has_bias`, `bias_q`) beside each of the 24 generic prefill and 8 generic decode objects; each keeps its plain twin's schedule, but the prefill tier up to 64 takes the 128-row tile of the specialized `head_dim` 64 bias object | 64 | shipped, `gfx11-generic`; the 309 above byte-identical |
| SDPA forward, dropout (§5.10) | a dropout twin (`has_dropout`, kernel modification 27, Philox per score) of dtype (2) × causal (2) × `head_dim` {64, 96, 128, 256}, no bias, no sink; Q re-read at 128, head-dim pairs without a column split at 256 (f16 on 32-row tiles) | 16 | shipped, `gfx11-generic` only (gfx12 takes dropout from the aiw objects); the 373 above byte-identical |
| SDPA forward and decode, a bias with a sink | an f32-bias and a query-dtype-bias object beside each of the 16 sink objects (`has_sink` with `has_bias`, `bias_q`), each on its bias schedule; the kernels compose the two (the sink takes the bias's natural-log domain), no spill | 32 | shipped, both RDNA targets; the 389 above byte-identical |
| SDPA forward, MLA with a bias | an f32-bias and a query-dtype-bias object beside each of the 4 MLA objects (`has_bias`, `bias_q`), on the 192 schedule; no spill | 8 | shipped, both RDNA targets; the 421 above byte-identical |
| SDPA forward, dropout with a bias | an f32-bias and a query-dtype-bias object beside each of the 16 dropout twins (`has_dropout` with `has_bias`, `bias_q`), on the bias schedule (at 256 a two-way column split); no spill | 32 | shipped, `gfx11-generic` only; the 429 above byte-identical |
| SDPA decode, a generic tier up to 512 | dtype (2) × causal (2); every multiple of 8 up to 512 (kernel modification 30 lifts the generic decode cap from 256), the output columns split four ways (`dv_split` 4), K and V columns past the runtime head_dim read as zeros past the slice; no bias, no sink; the gfx11 f16 objects spill 1 VGPR, allowed for this class (§5.1) | 4 | shipped, both RDNA targets; the 461 above byte-identical |
| SDPA dropout keep-mask writer (§5.10) | the RNG dump's writer (`sdpa_dropout_mask`, its own op and engine, which serves no graph): one object, every value at runtime | 1 | shipped, `gfx11-generic` and `gfx12-generic`; every attention object byte-identical (no attention digest moved) |
| SDPA forward and decode, a FLOAT sink or one in the query's dtype (SEM-022; hipDNN passes both) | not an axis: the sink objects read a FLOAT sink or one in the query's dtype, named by bit 32 of their sink stride argument (kernel modification 31), the logit widened to f32 exactly | ±0 | shipped, both RDNA targets; the 24 prefill and 24 decode sink objects change, every other object byte-identical (§5.8) |
| SDPA forward and decode, a 16-bit sink in the other dtype (not passed by hipDNN: its sink is FLOAT or the query's dtype, so the matchers decline it, §5.4) | not an axis: bit 33 of the sink stride argument names a 16-bit sink in the dtype the query is not (kernel modification 33), the same element reinterpreted and widened exactly | ±0 | shipped, both RDNA targets; the sink objects change, every other object byte-identical (§5.8) |
| SDPA forward, pair tiers (any Q/K and V head dims that differ) | dtype (2) × causal (2) × largest head {64, 128, 256}, `v_mask` (kernel modification 32): V's width a runtime width of its own, carried in the head_dim argument's high 16 bits; the generic tiers' schedules; no bias, sink or dropout; no spill (the generic tiers' registers) | 12 | shipped, both RDNA targets; the 466 above byte-identical (every RDNA prefill and decode object) |
| SDPA forward, pair tiers with a bias | an f32-bias and a query-dtype-bias object beside each of the 12 pair tiers (`v_mask` with `has_bias`, `bias_q`), on the generic tiers' bias schedules; no spill | 24 | shipped, `gfx11-generic` only (on gfx12 §5.6's padded tiers serve a pair with a mask); every existing object byte-identical |
| SDPA decode, the generic tier up to 512 with a bias | an f32-bias and a query-dtype-bias object beside each of its 4 objects (`has_bias`, `bias_q`), one 16-row tile; gfx11 spills 31-32 VGPRs, allowed per class (`gen_sdpa_rdna_decode.py`), gfx12 none | 8 | shipped, both RDNA targets; every existing object byte-identical |
| SDPA forward, dropout on the generic tiers (AOTriton's dropout widths) | dtype (2) × causal (2) × tier {64, 96, 160, 256} × {no bias, an f32 one, one in the query's dtype}, `has_dropout` on the generic tiers (`head_dim` 0), each tier's plain schedule; no spill (156-244 VGPRs) | 48 | shipped, `gfx11-generic` only; every existing object byte-identical |
| SDPA forward, exact f32 (§5.11) | tier {64, 128, 256} × causal (2) × {no bias, an f32 one} × {no dropout, dropout}, `dtype` f32 on the generic tiers (kernel modification 34); no spill (151-241 VGPRs) | 24 | shipped, both RDNA targets; every existing object byte-identical |
| SDPA head-dim padding copy (§7.12) | the copy a head dim off 8 runs through (`sdpa_head_pad`, its own op and engine, which serves no graph): one object, every value at runtime | 1 | shipped, `gfx90a`, `gfx942`, `gfx950`, `gfx11-generic` and `gfx12-generic`; no attention object changes |
| **Total, gfx11-generic** | | **583** | |
| SDPA prefill schedules (§5.1) | not an axis: `block_m` 64 for `head_dim` 64, non-causal 128 without a bias and the generic tier up to 64, and head-dim pairs (`hd_pair`) for 256 and the generic tiers above 128, replace the schedules of the same classes | ±0 | shipped; the 66 objects whose schedule did not change rebuilt byte-identical with kernel modification 18 in the source |
| **gfx12-generic** | the same table but its 16-bit dropout objects and the pair tiers' bias objects, built from the same sources for RDNA4 | **461** | shipped; GPU suites pass on gfx1201 |
| SDPA forward, AOTriton's gfx1201 kernel (§5.6) | dtype (2) × causal (2) × {64, 128, 256 each plain, with a mask in Q's dtype, with an f32 mask; sinks at 64 and 128; MLA 192/128; padded tiers 64, 96, 128, 160, 224, 256} | 72 | shipped, `gfx12-generic` only; GPU suites pass on gfx1201 |
| SDPA forward, AOTriton's kernel, a mask on the padded tiers | a mask in Q's dtype and an f32 one beside each of the 24 padded-tier objects (`has_bias`, `bias_f32`); their VGPR spills are allowed per class and recorded (§5.8) | 48 | shipped, `gfx12-generic` only; the 72 above byte-identical |
| SDPA forward, AOTriton's kernel, dropout (§5.10) | a dropout twin (`has_dropout`, AOTriton's `ENABLE_DROPOUT`, Philox per score) of dtype (2) × causal (2) × `head_dim` {64, 128, 256}, no mask, no sink; 256 spills 4–6 VGPRs over its plain twin, allowed per class | 12 | shipped, `gfx12-generic` only; the 120 above byte-identical (the kernel's argument list already carried dropout) |
| SDPA forward, AOTriton's kernel, head dims past 256 (§5.6) | padded tiers up to 384 and 512 (the tuning table's 384 and 512 schedules) × dtype (2) × causal (2) × {plain, a mask in Q's dtype, an f32 one}; they spill 62-141 VGPRs, allowed per class (§5.8) | 24 | shipped, `gfx12-generic` only; the 132 above byte-identical |
| SDPA forward, AOTriton's kernel, a sink with a mask (§5.6) | a mask in Q's dtype and an f32 one beside each of the 8 sink objects (`has_sink` with `has_bias`, `bias_f32`); `head_dim` 128 spills 2-4 VGPRs, within the mask objects' allowances | 16 | shipped, `gfx12-generic` only; the 156 above byte-identical |
| SDPA forward, AOTriton's kernel, a FLOAT sink or one in the query's dtype (SEM-022; hipDNN passes both) | not an axis: the sink objects read a FLOAT sink or one in the query's dtype, named by bit 32 of their sink stride argument (README modification 11) | ±0 | shipped, `gfx12-generic` only; the 24 sink objects change, the other 172 byte-identical (§5.8) |
| SDPA forward, AOTriton's kernel, a 16-bit sink in the other dtype (not passed by hipDNN: its sink is FLOAT or the query's dtype, so the matchers decline it, §5.4) | not an axis: bit 33 of the sink stride argument (README modification 12) | ±0 | shipped, `gfx12-generic` only; the sink objects change, every other object byte-identical (§5.8) |
| SDPA forward, AOTriton's kernel, dropout with a mask | a mask in Q's dtype and an f32 one beside each of the 12 dropout twins (`has_dropout` with `has_bias`, `bias_f32`); 256 spills 34-52 VGPRs, allowed per class (`_DROPOUT_BIAS_SPILL_ALLOWANCE`), 64 and 128 none | 24 | shipped, `gfx12-generic` only; the 172 above byte-identical |
| SDPA forward, AOTriton's kernel, dropout with a strided mask and at `head_dim` 96 | a build reading the mask one key at a time (`bias_kstrided`) beside each of the 24 dropout-with-mask objects, ranked below it (256 spills 45-70 VGPRs, allowed per class, `_DROPOUT_BIAS_KSTRIDED_SPILL_ALLOWANCE`); and the padded 96 tier's dropout builds, plain and with either mask (no spill) | 36 | shipped, `gfx12-generic` only; every existing object byte-identical |
| SDPA forward, AOTriton's kernel, dropout at 136-224 | the padded 160 and 224 tiers' dropout builds × dtype (2) × causal (2) × {no mask, a mask in Q's dtype, an f32 one}; 224 spills 23-29 VGPRs, allowed per class (`_DROPOUT_PADDED_SPILL_ALLOWANCE`, now keyed by tier with the measured counts), 160 none | 24 | shipped, `gfx12-generic` only; every existing object byte-identical |
| **Total, gfx12-generic** | the RDNA table (461, without its 16-bit dropout objects), AOTriton's kernel (256), the keep-mask writer (1) and the head-dim padding copy (1) | **719** | |
| **Total, both families** | | **1302** | |
| SDPA forward, CDNA (§7) | per arch: dtype (2) × `head_dim` × causal (2), the kernel family fixed by arch and `head_dim`; the generic non-causal class also by `kv_align`, the dual-wave causal class by `any_diagonal`, the dual-wave classes by `has_bias`; companion tiers (§7.6); the MLA objects by `head_dim_v` and `qk_mask` | 100 on gfx950, 102 on gfx942, 102 on gfx90a | shipped; GPU suites pass on all three |
| SDPA forward, CDNA, a bias on the bucket objects | one bias object beside each bucket class's default tier (`has_bias`) | 12 on gfx950, 12 on gfx942, 28 on gfx90a | shipped; the objects without it compile to identical instructions, but the generic kernel's causal prefill ones (modification 30, below) |
| SDPA forward, CDNA, a bias read one key at a time | dtype (2) × bucket {64, 128, 256} × causal (2), `bias_kstrided` (modification 31; f32 or the query's dtype at runtime) | 12 per arch | shipped; the generic kernel takes two more arguments, appended to every object's list, and the objects without it compile to identical instructions |
| SDPA forward, CDNA, a sink with a bias | one bias object beside each prefill sink object (`has_bias` × `has_sink`) | 8 per arch | shipped |
| SDPA forward, CDNA, diagonals past the keys | not an axis: the generic kernel's causal prefill objects clamp each row's diagonal (modification 30) | ±0 | shipped; every generic causal prefill object changes by the clamp (§7.5); the decode objects compile to identical instructions |
| SDPA forward and decode, CDNA, padding (§7.8) | not an axis: the generic kernel reads per-batch lengths behind a flag (modification 32), and its argument list grows once for packed sequences and dropout | ±0 | shipped; every generic prefill and decode object changes (§7.5); the dual-wave objects byte-identical |
| SDPA forward, CDNA, dropout (§7.9) | dtype (2) × causal (2) × `head_dim` {64, 128, 256}, `has_dropout` (modification 33), no bias, no sink, a generic prefill tier | 12 per arch | shipped; the objects without it byte-identical (modification 32 already carried the arguments) |
| SDPA forward, CDNA, dropout on faster tiles (§7.9) | dtype (2) × the non-causal dropout objects' key-aligned builds (`kv_align` 64: `head_dim` 64, 128, 256 on gfx942, 64 and 256 on gfx950), gfx942's 256-row companion at 128 without the KV global prefetch (and its key-aligned build, preferred from 49152 rows), gfx950's 64 moved from the 64-row to the 128-row tile | 10 on gfx942, 4 on gfx950 | shipped; every other object byte-identical, gfx950's two 64-row `head_dim` 64 dropout objects replaced |
| SDPA forward, CDNA, exact f32 (§7.11) | `f32` × {buckets 64 and 128; 256 exact, or a bucket on gfx950} × causal (2), generic prefill objects (modification 35), no bias, sink or dropout | 6 per arch | shipped; every 16-bit object byte-identical |
| SDPA forward, CDNA, packed THD (§7.10) | not an axis: the generic prefill kernel reads the row-offset tables behind a flag (modification 34), through arguments modification 32 appended | ±0 | shipped; every generic prefill and decode object changes (§7.5; the decode ones only by the keyless-view fix, modification 34); the dual-wave objects byte-identical |
| SDPA forward, CDNA, a sink with a strided bias | dtype (2) × `head_dim` {64, 128} × causal (2): a strided build (`bias_kstrided`) of each prefill sink-and-bias tier, ranked below it | 8 per arch | shipped; every existing object byte-identical |
| SDPA forward, CDNA, dropout with a bias (§7.9) | dtype (2) × causal (2) × `head_dim` {64, 128, 256}, `has_dropout` × `has_bias` (vectorized), each dropout object's tier | 12 per arch | shipped; every existing object byte-identical |
| SDPA forward, CDNA, exact 512/512 prefill | dtype (2) × causal (2), `head_dim` = `head_dim_v` 512, O split four ways (`dv_split` 4, modification 16), Q streamed past 256; K chunked by 256 on gfx942 and gfx90a (modification 18) | 4 per arch | shipped; every existing object byte-identical; the decode engine's wide objects serve 512/512 too (both candidates, autotune picks) |
| SDPA dropout keep-mask writer (§7.9, §5.10) | the RNG dump's writer, one object per arch | 1 per arch | shipped; every attention object byte-identical |
| SDPA forward and decode, CDNA, a FLOAT sink or one in the query's dtype (SEM-022; hipDNN passes both) | not an axis: the runtime `sink_on` names the sink's dtype, FLOAT or the query's (modification 36), the logit widened to f32 exactly | ±0 | shipped; the 24 prefill and 8 decode sink objects per arch change, every other object (the dual-wave ones included) byte-identical (§7.5) |
| SDPA forward and decode, CDNA, a 16-bit sink in the other dtype (not passed by hipDNN: its sink is FLOAT or the query's dtype, so the matchers decline it, §5.4) | not an axis: `sink_on` 3 (`SINK_OTHER_16BIT`, modification 41) names a 16-bit sink in the dtype the query is not | ±0 | shipped; the sink objects change, every other object byte-identical (§7.5) |
| SDPA forward, CDNA, head dims 264-504 | dtype (2) × causal (2): a 512 bucket (`qk_mask`) whose V follows Q/K's runtime width while O splits four ways (modification 39), on the exact 512/512 objects' tiles; only the column slices that hold the graph's width launch; no spill | 4 per arch | shipped; every existing object byte-identical |
| SDPA forward, CDNA, pair buckets (any Q/K and V head dims that differ) | dtype (2) × causal (2) × bucket {64, 128, 256, 512}, `v_mask` (modification 40): V's width a runtime width of its own, carried in the head-dim argument's high 16 bits; each bucket's default tier (gfx942 and gfx90a's 64 without three waves per SIMD); no bias, sink, dropout or f32; no spill | 16 per arch | shipped; every existing object byte-identical |
| SDPA forward, CDNA, dropout on the buckets (with a bias, at `head_dim` 96 and with V heads of their own, §7.9) | dtype (2) × bucket {64, 128, 256} × causal (2) × {plain, a vectorized bias, a bias read one key at a time}, `has_dropout` on the bucket objects (`qk_mask`), ranked as the bucket (the strided build below it), so the exact dropout objects stay first where they apply; no spill (gfx942's and gfx90a's 64, gfx90a's 128 and gfx950's causal 128 on the exact dropout objects' tiles) | 36 per arch | shipped; every existing object byte-identical |
| SDPA forward, CDNA, a bias on the 512 bucket and the pair buckets | dtype (2) × causal (2) × {the 512 bucket, the pair buckets 64, 128, 256, 512} × {a vectorized bias, one read one key at a time}; the 256 pair bucket's bias builds serve un-absorbed MLA 192/128 with a bias; no spill (gfx950's strided pair 128 on 128 rows, one wave per SIMD) | 40 per arch | shipped; every existing object byte-identical |
| SDPA forward, CDNA, f32 with dropout, a bias and both; f32 at 136-248 (AOTriton's fp32 suite, §7.11) | `f32` × bucket {64, 128, 256} × causal (2) × {dropout, a bias read one key at a time, both}; and on gfx942 and gfx90a the exact 256 tile built as a 256 bucket (O split two ways) × causal (2); no spill (the non-causal 256 bucket's bias builds on 128 rows on gfx942 and gfx90a; gfx950's 128 bucket one wave per SIMD) | 18 on gfx950, 20 on gfx942, 20 on gfx90a | shipped; every existing object byte-identical |
| SDPA forward, CDNA, `head_dim` 256 with K in chunks (gfx942, gfx90a) | the plain 256 classes' tiers re-staged: K in 128-column chunks (`k_chunk` 128, modification 18) without the KV global prefetch, the K and transposed-V tiles padded (they fit 64 KiB once K is chunked); gfx942 keeps its 64-row companion, gfx90a gains the non-causal key-aligned build its other classes have | ±0 on gfx942 (12 replaced), +2 on gfx90a (4 replaced by 6) | shipped; every other object byte-identical (the 256 dropout objects keep the whole-K tile), §7.5 item 6 |
| SDPA forward, CDNA, `head_dim` 256 on the dual-wave kernel (gfx950) | dtype (2) × causal (2), the dual-wave kernel on 4 waves (`block_m` 128, one wave per SIMD; modification 43), the causal class with its offset-0 build; no bias | +6 on gfx950 | shipped; every existing object byte-identical, §7.5 item 24 |
| SDPA head-dim padding copy (§7.12) | the copy a head dim off 8 runs through, one object per arch | 1 per arch | shipped; no attention object changes |
| **Total, CDNA** | | **300 on gfx950, 304 on gfx942, 312 on gfx90a** | |

Adding a row here, with its gate result in §6.1 where it introduces a runtime
feature, is part of adding the feature.

---

## 7. SDPA forward on CDNA — `hipkernel:flydsl_sdpa_cdna`, `..._cdna_dualwave`, `..._cdna_decode`

Three engines, separate from §5's, one kernel family each: the generic MFMA kernel's
prefill objects (`hipkernel:flydsl_sdpa_cdna`, gfx90a, gfx942 and gfx950), gfx950's dual-wave
kernel (`hipkernel:flydsl_sdpa_cdna_dualwave`), and the generic kernel in its split-KV
mode with a merge kernel (`hipkernel:flydsl_sdpa_cdna_decode`). They share the graph
matcher, the checks and the dispatch (`FlydslSdpaCdnaCommon.hpp`), each for its own
family; an object's metadata carries only its family's knobs. Where this section speaks of
a class's "default" and "companions", ranking applies within one engine: the generic
kernel's tiles against each other, by descriptor `priority` plus a bonus where a tier's
measured rule prefers it (the engine's interim native ranker). That static order is
provisional: autotune times every object the engine admits for a graph and caches the
measured order, and a trained UHD ranker replaces the static one where one is installed
(`sdpa_cdna` on gfx942, §6). Which engine runs a
graph several serve is the engine-level heuristic's (UHD), or autotune's; `priority`
never compares objects of different engines. The kernels are FlyDSL's own MFMA flash-attention forwards,
vendored whole under
[`kernels_src/kernels/attention_cdna/`](kernels_src/kernels/attention_cdna/README.md),
whose README lists the modifications (an import path, a runtime row guard in
the cooperative K/V loads that FlyDSL cannot trace in a helper, a runtime
softmax scale, runtime head counts and token strides, a runtime LSE switch, a
runtime causal diagonal, runtime operand strides, and a per-(batch, head) bias view).
The native halves are
[`FlydslSdpaCdnaNative.cpp`](../src/engines/kernel_ingestor_engine/packs/FlydslSdpaCdnaNative.cpp),
[`FlydslSdpaCdnaDualwaveNative.cpp`](../src/engines/kernel_ingestor_engine/packs/FlydslSdpaCdnaDualwaveNative.cpp)
and
[`FlydslSdpaCdnaDecodeNative.cpp`](../src/engines/kernel_ingestor_engine/packs/FlydslSdpaCdnaDecodeNative.cpp).

The objects are built **per arch**, not per generic family: CDNA has no generic
target that spans gfx942 and gfx950, and the two get different kernels. gfx90a (CDNA2)
takes the generic kernel's gfx942 path -- the same 64 KiB of LDS, DMA of at most four
bytes and the 32x32x8 MFMA (vendored-kernel modification 24) -- with tiles of its own
(§7.7).

| Kernel (`kernel`) | Workgroup | Grid |
|---|---|---|
| `dualwave` — `flash_attn_gfx950.py`, software-pipelined, one wave of 64 per 32 query rows, gfx950 only | `block_m` × 2 threads: 512 on `block_m` 256 (`head_dim` 64, 128), 256 on `block_m` 128 (`head_dim` 256, modification 43) | (query heads, query blocks, batch) |
| `generic` — `flash_attn_generic.py` | `block_m` × 2 threads (`block_m` 64, 128 or 256) | batch × query tiles × query heads, flattened |

Which objects serve each class was chosen by measurement (§7.6). Per arch, in bf16
and f16, the default tier first:

| Arch | `head_dim` | Non-causal | Causal |
|---|---|---|---|
| gfx950 | 64 | `dualwave` (setprio off); `generic` 64 | `dualwave`; `generic` 64, preferred for small batch × heads × query rows |
| gfx950 | 128 | `dualwave` (setprio off); `generic` 64 | `dualwave` (+ offset-0 build); `generic` 64, preferred below 256 query rows |
| gfx950 | 256 | `dualwave` on 4 waves (`block_m` 128, setprio off), one wave per SIMD; `generic` 128; `generic` 64 (each + `kv_align` 64), one wave per SIMD | `dualwave` on 4 waves (+ offset-0 build), one wave per SIMD; `generic` 128; `generic` 64, preferred below 256 query rows |
| gfx942 | 64 | `generic` 128 (three waves per EU); `generic` 64, preferred for small problems (each + `kv_align` 64) | the same, without `kv_align` |
| gfx942 | 128 | `generic` 128; `generic` 64 for small problems, 256 for large ones (each + `kv_align` 64) | the same, the 128 tile without KV global prefetch |
| gfx942 | 256 | `generic` 128; `generic` 64 for small problems (each + `kv_align` 64), K staged in 128-column chunks without the KV global prefetch, LDS tiles padded | the same, without `kv_align` |
| gfx90a | 64 | `generic` 128 (+ `kv_align` 64); `generic` 128, one wave per SIMD | `generic` 128, one wave per SIMD |
| gfx90a | 128 | `generic` 256, three waves per SIMD (+ `kv_align` 64) | `generic` 256, three waves per SIMD, without KV global prefetch; `generic` 128, one wave per SIMD |
| gfx90a | 256 | `generic` 128 (+ `kv_align` 64), K staged in 128-column chunks without the KV global prefetch, LDS tiles padded | the same, without `kv_align` |
| gfx950 bias | 64, 128 | `dualwave`; `generic` 64 for what it declines (a window, a strided LSE) | `dualwave` (+ offset-0 build at 128); `generic` 64 (128 at 128, one wave per SIMD) for what it declines |
| gfx950 bias | 256 | `generic` 128, one wave per SIMD | the same |
| gfx942, gfx90a bias | 64, 128, 256 | `generic` 128 | the same (at 128 without KV global prefetch) |
| gfx950 MLA | Q/K up to 256 (multiples of 8), V 128 | `generic` 128 with a Q/K mask (`qk_mask`, `head_dim_v` 128), one wave per SIMD | the same |
| gfx942, gfx90a MLA | Q/K up to 256 (multiples of 8), V 128 | `generic` 128 with a Q/K mask | the same |
| gfx950 absorbed MLA, decode | Q/K up to 1024 (576 in practice; multiples of 8), V 512; built for absorbed MLA's one KV head, but any GQA group is admitted | `generic` 64 with a Q/K mask, O split into four column slices, the keys split and the group packed | the same |
| gfx942, gfx90a absorbed MLA, decode | Q/K up to 768 (multiples of 8), V 512, as above | the same, K staged in three 256-column chunks per KV tile (`k_chunk`), without the KV global prefetch | the same |
| every arch, any other multiple of 8 | up to 64, 128, 256 (Q, K and V the graph's width) | `generic` with Q/K and V masked to the runtime width (`qk_mask`, `head_dim_v` = the bucket), `priority` below every exact tier (76, 74, 70), the narrower bucket above the wider | the same |
| every arch, 264-504 | up to 512 (Q, K and V the graph's width) | `generic` 128 with a Q/K mask, V following Q/K while O's columns split four ways (modification 39), on the exact 512/512 objects' tiles (gfx950 one wave per SIMD; gfx942 and gfx90a K in 256-column chunks without the KV global prefetch), `priority` 69; only the column slices that hold the graph's width launch | the same |
| every arch, any Q/K and V head dims that differ | each a multiple of 8 up to 64, 128, 256 or 512, the bucket that holds the wider | the bucket's default tier with V a runtime width of its own (`v_mask`, modification 40; on gfx942 and gfx90a the 64 bucket without three waves per SIMD, which spill with it), `priority` 56, 55, 54, 53; the MLA objects outrank them at 192/128 | the same |
| gfx90a, the widths that are not powers of two | up to 96, 160, 192, 224 (modification 26) | `generic` buckets at those widths, tiles from an MI210 sweep (96: 256 rows; 160: 256 rows; 192, 224: 128 rows, the 256-row tiles spilling 22-46 VGPRs); causal 96 and 160 with measured companions | the same |
| every arch, a bias at any other multiple of 8 | up to each bucket's width | the bucket's default tier with the bias (`has_bias`); on gfx942 and gfx90a at 64 without three waves per SIMD, which spill with it | the same |
| every arch, a bias the vectorized objects do not read (f32, broadcast along the keys, rows off the 16-byte vectors) | up to 64, 128, 256 (Q, K and V the graph's width) | the bucket's bias tier reading the bias one key at a time (`bias_kstrided`; gfx950 128 at 128 rows, one wave per SIMD), `priority` 20 below the bucket's; it serves every bias, ranked below the vectorized objects | the same |
| every arch, attention sink | 64, 128 | `generic` (gfx950 64 rows; gfx942 and gfx90a gfx942's default 128-row tier) with the sink (`has_sink`), and the split, packed decode tier with it | the same |
| every arch, attention sink with a bias | 64, 128 | the prefill sink tier with the bias (gfx942 and gfx90a at 64 without three waves per SIMD; gfx950 causal 128 at 128 rows, one wave per SIMD) | the same |
| every arch, decode | 64, 128, 256 | `generic` 64 (128 at 256) with the keys split across workgroups and the GQA group packed into its rows (`split_kv`, `pack_gqa`), an engine of its own (`hipkernel:flydsl_sdpa_cdna_decode`) that serves any query length; which engine runs a graph is autotune's (UHD's) | the same |

The dual-wave kernel takes `head_dim` 64 and 128 on 8 waves (`block_m` 256) and 256 on 4
(`block_m` 128, vendored-kernel modification 43, AOTriton's geometry for that width): one
wave per SIMD holds the 133 KiB of K and V tiles and the whole register file per wave, with no
spill. Without a bias: its staging tile does not fit beside them, so gfx950's 256 bias
objects stay on the generic kernel, which at that width also holds its tile without
spilling only with the whole register file per wave. The generic kernel's exact objects take powers of two; its bucket objects serve the other head dims. At 256 its
padded K and transposed-V tiles need 67,072 bytes of LDS, past gfx942's 64 KiB, so gfx942's
objects are built with both unpadded -- exactly 64 KiB (vendored-kernel modification 9);
K keeps its XOR swizzle against bank conflicts.

The un-absorbed MLA objects (a 256 bucket with `head_dim_v` 128, `priority` 100) admit
any Q/K up to 256 with V 128, a plain `head_dim` 128 graph included. Under the static
order they tie the exact `head_dim` 128 default tiers (100, the tie falling to the kernel
id) and outrank the companions (80), so on gfx950, whose generic d128 tiers are all
companions, they come first in `hipkernel:flydsl_sdpa_cdna` for most d128 graphs without
a bias or sink (those outside the 64-row companion's preferred range). They
compute those graphs correctly, at the 256 bucket's cost (§7.5, item 10); the measured
order autotune caches, and UHD after it, is what picks among the candidates.

### 7.1 What is baked, and what is not

The set started as the kernels exactly as upstream builds them, and widens one
baked field at a time (§7.3).

| Baked per object | Runtime kernel argument |
|---|---|
| dtype (`bf16`, `f16`; `f32` on the generic prefill objects, §7.11) | batch |
| `head_dim` (64, 128, 256, 512), or a bucket (64, 128, 256, 512; on gfx90a also 96, 160, 192, 224; 1024 or 768 for absorbed MLA) whose Q/K width is runtime (`qk_mask`) | query and key lengths, independently; the Q/K head dim under `qk_mask` |
| V's head dim (`head_dim_v`: `head_dim`'s, 128 or 512 on the MLA objects, or following Q/K's on a bucket object); whether it is a runtime width of its own (`v_mask`, the pair buckets) | V's strides, apart from K's (read through them on the `qk_mask` and MLA objects); V's head dim on a pair bucket (modification 40) |
| causal, or none | the causal diagonal: top-left, bottom-right, a band to its right; a sliding window's lower edge (generic kernel) |
| | query and KV head counts (MHA, GQA, MQA) |
| | each batch's own query and key lengths under padding (generic kernel, §7.8) |
| | every operand's (batch, sequence, head) strides: BSHD, BHSD, packed QKV |
| | softmax scale |
| | whether to write the LSE output, and its (batch, head, query) strides (generic kernel) |
| the schedule: kernel, `block_m`, waves per EU, setprio, KV global prefetch -- a class's tiers (§7.6) | which tier serves a graph, by its size (the score) or by autotune |
| generic non-causal: whether the KV tail is masked (`kv_align`) | |
| gfx950 d128 causal: whether any diagonal is served (`any_diagonal`) | |
| whether an additive bias is added (`has_bias`) | the bias's (batch, head, query) strides |
| whether the bias is read one key at a time (`bias_kstrided`, generic bucket objects) | its key stride, and whether it is f32 or in the query's dtype |
| whether an attention sink is added (`has_sink`) | the sink's head stride, and its dtype (`sink_on` 2 for a FLOAT sink and 1 for a 16-bit sink in the query's dtype, both of which hipDNN passes, modifications 36 and 41; `sink_on` 3, the other 16-bit dtype, is unused) |
| whether attention probabilities are dropped (`has_dropout`, generic prefill objects) | the probability (as the keep threshold and the scale), the Philox seed and offset |
| decode: keys split, the GQA group packed into rows (`split_kv`, `pack_gqa`); O's columns split (`dv_split`); K staged in column chunks (`k_chunk`) | how many splits |

299 SDPA objects on gfx950 (248 generic, 26 dual-wave, 24 decode and the dropout keep-mask
writer), 303 on gfx942 (278 generic, 24 decode, the mask writer) and 311 on gfx90a (286
generic, 24 decode, the mask writer). A class -- (dtype, `head_dim`, causal,
bias) -- ships a default tier that serves every shape of it, and measured companions
for the shapes where another schedule wins (§7.6). Two variants specialise a tier
further and rank above it where they apply. The generic kernel can skip masking the
last KV tile when the key length is a multiple of its 64-row KV tile, which is
measurably faster; so a non-causal generic tier may ship twice -- `kv_align` 0,
masked, for any length, and `kv_align` 64, unmasked, admitted by the kernel matcher
only for such lengths. On gfx950 the dual-wave causal kernel serves an arbitrary
diagonal only when built with upstream's `cross_seqlen`, which at `head_dim` 128
costs a few percent; so that tier ships twice too -- `any_diagonal` 1 for every
diagonal, and `any_diagonal` 0, the plain build, admitted only at offset 0: causal
self-attention, and top-left causal with fewer queries than keys. At `head_dim` 64
the two measured the same, and only `any_diagonal` 1 ships.

Several kernels of one engine can serve the same graph (a wider tile beside the exact one, a
key-aligned object beside the any-length one, a vectorized bias beside a key-strided one), so
the runtime needs each candidate to have a distinct knob tuple. The forward engines whose
kernels collide enrol the graph-determined fields that tell those kernels apart as knobs, in the
generator's `FORWARD_ALTERNATIVE_KNOBS`:

| Engine | Added knobs |
|---|---|
| `sdpa_cdna` | `head_dim`, `head_dim_v`, `qk_mask`, `kv_align`, `bias_kstrided` |
| `sdpa_cdna_dualwave` | `any_diagonal` |
| `sdpa_aiw` | `head_dim`, `head_dim_max`, `bias_kstrided` |
| `sdpa_rdna` | `head_dim`, `head_dim_max` |
| `sdpa_rdna_decode` | `head_dim` |

Each set is the smallest that separates every pair on every shipped arch; no feature field
(`has_dropout`, `v_mask`) is needed. On `sdpa_aiw`, `sdpa_rdna` and `sdpa_rdna_decode`
`head_dim_v` separates the same pairs as `head_dim` (every kernel's kdp carries both, the exact
objects at their baked widths and the generic ones at 0/0), and `head_dim` is the one enrolled.
`sdpa_cdna_decode` has no entry: its tuning knobs already tell apart the candidates of every graph
of the census, which `TestFlydslSdpaCdnaDecodeKnobTuples` checks. The fields stay in the kernel
matchers, and the unique ids, bindings and objects do not change. Tested: the
`Test<Engine>KnobTuples` suites (`TestFlydslSdpaCdnaKnobTuples`,
`TestFlydslSdpaCdnaDualwaveKnobTuples`,
`TestFlydslSdpaCdnaDecodeKnobTuples`, `TestFlydslSdpaAiwKnobTuples`,
`TestFlydslSdpaRdnaKnobTuples`, `TestFlydslSdpaRdnaDecodeKnobTuples`), each with
`EveryGraphsCandidatesHaveDistinctKnobTuples` (every graph class of the census, per arch; their
census entries run in the comprehensive tier and full, the other census entries in quick), and
`flydsl/tests/test_sdpa_fwd_enumeration.py`, which also sweeps a grid of graphs over the shipped
instance tables of all six forward ops (the aiw schedule from `fmha_tuning_gfx1201.plan`; no DVC
content) and asserts that no graph enumerates two kernels with one enrolled tuple and that every
instance serves some graph. The CDNA census covers head dims up to 1024, so the 768/512 objects
(gfx90a, gfx942) and the 1024/512 ones (gfx950) are in it.

Each tensor is passed as FlyDSL's
`fx.Tensor`: an 8-byte pointer followed by a 40-byte by-value layout (four i32
extents, then the i64 strides of the three non-unit-stride dimensions);
`gen_sdpa_cdna.py` asserts every object's argument list against its family's
before writing it, and the dispatcher marshals by that position list.

### 7.2 What a graph must be

One SDPA-forward node, and:

| Condition | Why |
|---|---|
| Q, K, V, O rank 4, device operands, dense or packed THD (§7.10), each declaring 16-byte alignment; head-dim stride 1; every other stride on an axis longer than 1 positive and a multiple of 8 elements; one (batch, head) slice of each within 32-bit addressing | The batch, sequence and head strides are kernel arguments, so BSHD, BHSD and packed-QKV views are served; each lane moves 16-byte vectors (`buffer_load_dwordx4` / `buffer_store_dwordx4`, and on gfx950 16-byte global-to-LDS copies), and each per-(batch, head) view keeps the base's declared 16-byte alignment, which a pitch off 8 elements would break. That is the kernels' design, not a proven hardware limit (the RDNA kernels, built the same way, run such pitches right on gfx11, §5.2); serving it would take a narrower-alignment load path (views that claim 2 bytes, no 16-byte DMA) and its own objects, a new kernel path not taken until a model needs it (backlog). | V with strides other than K's is served by the `qk_mask` and MLA objects, whose masked load path reads V through its own; the generic kernel's direct-to-LDS path and the dual-wave kernel read V through K's descriptor, so those objects decline it. |
| One dtype for all four, `bf16` or `f16`, or `f32` (§7.11) | One object per dtype. f32 runs on the generic prefill objects only, with `mma_core_mode` unset or `FLOAT`, and without a sink; a bias (f32, read by the strided builds) and dropout run on the f32 buckets' builds (§7.11); a 16-bit graph asking for a `FLOAT` MMA declines. |
| `Hq % Hk == 0` and `Hq % Hv == 0`; V shaped as K but for its head dim, narrower or wider, and its head count; O as Q with V's head dim | The kernels do not broadcast; V's head dim is its own on the MLA objects (baked, modification 13) and the pair buckets (runtime, modification 40). V with a head count of its own (Hk ≠ Hv) runs on the generic prefill objects that read V through its own strides -- the buckets, pair buckets and MLA objects, which take V's group (Hq / Hv) as an argument (modification 42) -- so at every head dim a bucket covers. The exact objects and the dual-wave kernel read V through K's descriptor, and a split decode tile's rows span V heads, so they decline it (a one-row step runs on the prefill buckets); with one batch in BHSD, K's and V's strides compare equal whatever their head counts, so Hk ≠ Hv always binds V's own strides. Dropout with Hk ≠ Hv runs on the buckets' dropout builds (`*_qkm1_dropout1`, §7.9) when V's head dim equals Q/K's; it declines with a head-dim pair, past 256, and on the dual-wave and decode objects. |
| `head_dim` equal to an object's baked value, or, on a `qk_mask` object, a multiple of 8 up to its bucket (any other head dim runs on padded copies, §7.12); V's head dim equal to the object's `head_dim_v`, or Q/K's on a bucket object, or on a pair bucket (`v_mask`) any multiple of 8 up to it that differs from Q/K's | Checked by the kernel matcher against each candidate's metadata. A masked K or V load zeroes whole 8-column halves. A pair bucket serves only differing widths, so no equal-width graph gains a candidate. |
| No mask, or `right_bound` ≥ 0 at either named `diagonal_alignment` (or one of the deprecated causal booleans: right 0 unless the graph sets one, `causal_mask` at the stored alignment, `causal_mask_bottom_right` always bottom-right; an unnamed alignment declines either way); a `left_bound` (−1, or L ≥ 1), with or without a right one | The kernels apply the reference's rule, key `j` visible from query row `i` iff `i + align − L < j ≤ i + offset`, with `align` 0 top-left and `Skv − Sq` bottom-right (a `left_bound` L keeps L keys up to and including the diagonal, cuDNN and SEM-001, so the kernel's window edge is `align − (L − 1)`, and 0 declines), so both alignments are served at any lengths and a band of any width. A row whose diagonal passes the last key -- top-left with more queries than keys, a band wider than `Skv − Sq` -- sees every key: the generic kernel's prefill objects clamp each row's diagonal to the last key, so the last KV tile's padding stays masked (modification 30); an offset past `Skv − 1` is stored as `Skv − 1`, which shows every row every key. The dual-wave kernel and the split decode objects mask that padding with their diagonal compare alone, so they serve only diagonals inside the keys (offset at most `Skv − Sq`), and the generic prefill tiers take the rest, at any query length. A diagonal at `Skv − 1` or past it with no window shows every row every key, so it binds as no mask. With more than one query row, every engine's non-causal objects then serve it, dual-wave and decode included; at one query row such a bottom-right diagonal is inside the keys and stays causal. Under padding or packing this holds per batch. A sliding window (`left_bound`) runs on the generic kernel only (modification 11) -- on gfx950 its causal tiers beside the dual-wave objects; a window no row reaches is no window. A left bound alone is a window whose diagonal passes the last key: bound as offset `Skv − 1` on the causal objects, whose clamp shows each row every key to its right; at one query row bottom-right that diagonal is inside the keys, so the split decode objects serve it too, and a window no row reaches binds as no mask. |
| Scale: `attn_scale_value` (finite, \|scale\| ≤ 2²⁰: zero and negative included), a pass-by-value scalar tensor, or absent | Absent is 1.0, cuDNN's default, which hipDNN's references apply too. The same range as the RDNA engines (`FlydslSdpaShared.hpp` `isServableScale`, `MAX_SOFTMAX_SCALE`): at most 2²⁰ in magnitude, below where the causal objects' running-max floor overflows f32; NaN and ±inf decline. The objects without a bias keep their running max over unscaled scores (modification 21 on the dual-wave kernel), which holds only for a positive, normal scale (`rawScoresServe`); the bias objects scale first and mask after (modification 28), so a graph without a bias whose scale -- a value or a constant tensor -- is zero, negative or subnormal runs on them, reading a zero `[1, 1, 1, Skv]` bias in the query's dtype the engine writes into its workspace on the launch stream (`runsOnAZeroBias`): on the vectorized objects at a key length that is a multiple of 4, on the strided ones (at stride 0) at any. It declines where a graph's own bias does: packed graphs, and the split decode objects, which have no bias twins (the generic prefill objects serve those graphs), nor do the exact 512/512 objects (the 512 bucket's bias objects and the pair buckets' serve 264-504 and the pairs, MLA 192/128 included). A pass-by-value scale is read from host memory at launch, after the object was chosen: one outside the range is refused there, and so is a zero, negative or subnormal one on an object without a bias. |
| Key length a multiple of 64, for a `kv_align` 64 object | That object does not mask the last KV tile. |
| Stats, if requested: a named f32 `[B, H, Sq, 1]` device tensor, each axis longer than 1 at a positive stride, every element within 32-bit offsets | The kernels write the natural-log LSE of the scaled scores. The generic kernel and its merge take its strides (modification 20); the dual-wave kernel writes one packed `[B, H, Sq]`, so a strided LSE runs on gfx950's generic companions. A row no key reaches gets −inf (or the sink); a row whose softmax sum is NaN (a NaN or +inf score) gets NaN, as PyTorch's does, and a decode split left NaN carries NaN into the merged O and LSE rather than being skipped (modification 29). |
| Bias (`attn_mask`), if present: in the query's dtype or f32, declaring 16-byte alignment, rank 1–4 right-aligned to `[B, H, Sq, Skv]`, any axis broadcast (extent 1, absent, or stride 0), every stride a non-negative int32; one (batch, head) slice, `(Sq − 1) · stride_q + (Skv − 1) · stride_k + 1` elements, within 32-bit byte offsets | Added to the scaled scores, as PyTorch adds a float `attn_mask`. The vectorized bias objects -- both kernels' (the generic one's by modification 12) -- read a bias in the query's dtype whose keys are contiguous, every stride a multiple of 8 elements, the query stride at least `Skv` (or 0) and the key length a multiple of 4: rows move as 16-byte vectors and keys in runs of 4, and a run straddling the view's end could read as zero. Every other bias -- f32, broadcast along the keys, a key length or row pitch off those vectors, rows that overlap -- runs on the generic kernel's strided bias objects (`bias_kstrided`, modification 31), bucket objects at 64, 128 and 256 that read it one key at a time at a runtime key stride and element type; they read the others too, ranked below. A bias build softmaxes over `q·k · scale + bias`, as PyTorch, hipDNN's CPU reference and the RDNA kernels do (modification 28): a bias that masks whole KV tiles with −inf is served, a row it masks with −inf on every key gets O = 0 and LSE −inf, and a row masked on every key with the dtype's lowest *finite* value (f32's −FLT_MAX included: the strided objects keep their scores halved, modification 31) averages V uniformly over the keys the causal mask leaves. |
| Attention sink, if present: one logit per query head, FLOAT or BFLOAT16 or HALF equal to the query's dtype (SEM-022; any other dtype declines), rank 1 `[Hq]` or rank 4 `[1, Hq, 1, 1]`, a device operand aligned to its element, its head stride positive (unless one head) with `(Hq − 1) × stride` 16-bit halves (two per FLOAT element, one per 16-bit element) within int32, at `head_dim` 64 or 128; with any bias | Served by the generic kernel's `has_sink` objects (modification 19), with a bias by their bias builds (prefill tiers only: the decode tier packs the GQA group into rows, which addresses no per-head bias); the dual-wave kernel builds none. A sink with a bias only the strided objects read (f32, broadcast along the keys, off the 16-byte rows) runs on strided builds of those sink-and-bias tiers (`bias_kstrided`, modification 31), ranked below the vectorized ones. The sink joins against the max over the row's scores and itself, prefill and decode merge alike, so a sink far above the scores gives O ≈ 0 and LSE = the sink, as PyTorch and the RDNA kernels do (modification 29). The native passes a FLOAT sink with `sink_on` 2 (modification 36) and a 16-bit sink in the query's dtype with `sink_on` 1 (modification 41); the objects' `sink_on` 3, a 16-bit sink in the other dtype, is never passed (§5.4). |
| Padding, if present: both per-batch lengths, with or without `padding_mask` (§7.8) | Served on the generic prefill and decode objects (modification 32); the dual-wave and `kv_align` 64 objects decline it, and so do the decode objects under a top-left causal mask. |
| Dropout, if present: a probability in [0, 1) with an INT64 device or INT64/INT32 by-value seed and offset (§7.9); above 0 without a sink, padded or not, packed or not (packed without a bias), with or without a bias the vectorized objects read | Above 0, served by the generic `has_dropout` objects (modification 33) at `head_dim` 64, 128, 256, packed too, and their bias builds; 0 is the undropped result every object computes. |
| Packed THD, if present: compact, Q/O and K/V ragged through INT32 `[B + 1, 1, 1, 1]` token tables, the LSE packed through Q's, optionally with both per-batch lengths or `seq_len_kv` alone; without a bias, with or without dropout (§7.10) | Served on the generic prefill objects (modification 34), with dropout on their `has_dropout` objects; the dual-wave, decode and `kv_align` 64 objects decline it. |
| A bias view past 32-bit byte offsets: one (batch, head) slice over 2147483647 bytes (an f32 bias over 2 GiB) | Declined, with the reason logged: `flydsl_sdpa declined the graph [bias]`, naming the view's bytes against the 32-bit limit when this check failed, and the bias operand when another bias check did. Serving such a bias takes 64-bit offsets and is deferred. Pinned by `TestFlydslSdpaCdnaBiasDeclineLog.NamesTheViewBytesWhereThe32BitSizeCheckFailed`, `GivesAGenericReasonForABiasThatFailsAnotherCheck` and `LogsNoBiasDeclineForAViewWithinThe32BitLimit`. |
| Declined outright: the dropout mask-and-scale form (the RNG dump of a dropping graph is served, §7.9), paged KV, block masks, FP8 descales, ALiBi, the split max / sum-exp stats, a non-`AUTO` implementation | The objects are built without them. |
| Batch pitch and grid within int32; under 2³² work-items on each launch axis (workgroups times workgroup size) | 32-bit addressing; HIP rejects a launch whose work-items on an axis pass the dispatch packet's 32-bit grid size. |
| A bias over packed sequences; output uids that alias an input, a ragged table or one another | Declined, the bias with the reason logged (`flydsl_sdpa declined the graph [bias]`: packed sequences do not support an additive bias; `TestFlydslSdpaCdnaPackedBiasDeclineLog`); the uids by `hasAliasedOutputUid`, shared with the RDNA engines (`TestFlydslSdpaCdnaOutputUids`). K and V may share a uid. |

### 7.3 What comes next, and the rule it follows

Each feature that widens this set is measured by §6's gate against the object it
replaces. While the set is being widened, coverage comes first: a small measured
cost may be accepted to serve a feature, but it is recorded in §7.5 as deferred
performance work rather than passed silently, and a significant one is weighed
against the coverage it buys. In order:

| | What it takes |
|---|---|
| ~~Runtime scale~~ | Done: a trailing f32 argument on both kernels (modification 2). |
| ~~Runtime head counts~~ | Done: trailing i32 arguments on both kernels, and the generic kernel's token pitches with them (modification 3). |
| ~~Full strides: BHSD, packed QKV~~ | Done: per-(batch, head) buffer views, the head's offset in each view's base (modification 6). V with its own strides runs on the `qk_mask` and MLA objects (§7.2). |
| ~~LSE output~~ | Done: compiled in, switched at launch (modification 4); any strides on the generic kernel (modification 20). |
| ~~`Sq ≠ Skv`, both causal alignments, right-side bands~~ | Done: the diagonal offset is a kernel argument (modification 5). Top-left with more queries than keys and bands of any width: the generic prefill objects clamp each row's diagonal to the last key (modification 30); the dual-wave kernel's pipeline and the split decode objects mask their padding with the diagonal, so the generic prefill tiers serve those. |
| ~~Sliding windows~~ | Done on the generic kernel: a runtime lower edge in the mask and the KV loop's start (modification 11). The dual-wave kernel's pipeline starts at a fixed tile; gfx950 windows run on its generic tiers. |
| ~~`head_dim` 64 and 256, f16~~ | Done: rows in the instance table. Other head dims need the generic kernel's row loads generalised past powers of two. 256 on gfx942 followed with unpadded LDS tiles (modification 9). |
| ~~Padding~~ | Done on the generic kernel (modification 32, §7.8): per-batch lengths in upstream's cu_seqlens slots, read behind a flag; padded rows O = 0, LSE = −inf. |
| ~~Packed THD~~ | Done on the generic prefill objects (modification 34, §7.10): the row-offset tables behind a flag bit, each sequence's views from its first token. The decode objects and the merge kernel follow when a packed decode graph needs them. |
| ~~fp32 I/O~~ | Done on the generic prefill objects (modification 35, §7.11): exact f32 MFMA on every arch, the 64, 128 and 256 buckets (and the exact 256 on gfx942 and gfx90a), with dropout, a bias (the strided builds) and both, and a zero or negative scale on the zero bias: every case AOTriton's fp32 forward suite runs on CDNA. A sink and split decode in f32 follow when a model needs them. |
| Paged KV | The generic kernel takes a block table, passed unused today. |
| ~~Additive bias~~ | Done: the dual-wave kernel's at `head_dim` 64 and 128 on gfx950 (modification 8), and the generic kernel's (modification 12) at 64, 128 and 256 on gfx90a, gfx942 and gfx950; a bias that masks whole tiles or rows gives what PyTorch gives (modification 28); on the bucket objects, so at every multiple of 8 up to 256; and an f32 bias, one broadcast along the keys and rows off the 16-byte vectors on strided bucket objects at 64, 128 and 256 that read it one key at a time (modification 31). |
| ~~Attention sinks~~ | Done on the generic kernel at head dims 64 and 128 (modification 19), a baked axis like the bias: a per-query-head logit, FLOAT or 16-bit in the query's dtype (modifications 36 and 41, `sink_on` 2 or 1 at runtime; the other 16-bit dtype is not passed), rank 1 `[Hq]` or rank 4 `[1, Hq, 1, 1]`, in the softmax's denominator and the LSE, taken against the max over the scores and the sink (modification 29); with a bias the vectorized objects read, on the sink tiers' bias builds, and with one only the strided objects read, on their strided builds. The GPU tests check every sink case against their own reference and hipDNN's CPU reference. |
| ~~Other head dims~~ | Done for every multiple of 8 up to 256, as on RDNA (modification 17): bucket objects at 64, 128 and 256 (and on gfx90a also 96, 160, 192 and 224, modification 26) whose Q, K and V follow the graph's head dim, the K and V loads bounded in 8-column halves. |
| ~~Decode: KV split and GQA packing~~ | Done on the generic kernel (modifications 14, 15): one workgroup per (batch, row tile, KV head) with the group's query heads as rows, the keys split over the grid's y by a count the engine picks from the shape and the device's compute units, and a merge kernel in the same object. Without a bias. |
| ~~V head dim ≠ Q/K (MLA prefill)~~ | Done on the generic kernel (modification 13): V's own strides, a baked `head_dim_v`, and a runtime Q/K width masked to zero past it within a 256 bucket. Absorbed MLA (576/512, one KV head) and 512/512 ship on gfx950 (modification 16: O split by columns, Q streamed). gfx942 takes them with K staged in 256-column chunks, three passes per KV tile (modification 18). |
| ~~Any V head dim ≠ Q/K~~ | Done on the generic prefill kernel (modification 40): pair buckets 64, 128, 256 and 512 whose V width is a runtime width of its own, the head-dim argument carrying both. A bias on every pair bucket (vectorized and read one key at a time, which also serves un-absorbed MLA 192/128 with a bias on the 256 pair bucket) ships; a sink, dropout or f32 with a pair, and pairs on the decode objects, follow when a model needs them (the prefill pair buckets serve any query length meanwhile). |
| ~~Head dims 264-504~~ | Done on the generic prefill kernel (modification 39): a 512 bucket whose V follows Q/K while O splits four ways. A 384 bucket (AOTriton's FlyDSL rung) would do a quarter less QK^T work at 264-384; a perf option (§7.5). |

The instance set is then chosen by the provider's AOT selection process (build
every candidate, tune, cover, prune) rather than by hand -- done for the features
above (§7.6), and repeated as features land.

### 7.4 Where each claim is checked

| Claim | Checked by |
|---|---|
| The objects are what the pinned toolchain produces | [REGEN.md](REGEN.md) §2 |
| Each object has its family's argument layout, workgroup size and arch, fits the arch's LDS, and spills no registers but where a class's spill is explicitly allowed and recorded (`vgpr_spills`) | `_sdpa_cdna_build.py` (all three generators), before the object is written |
| The vendored kernels match FlyDSL but for their recorded modifications | `tools/diff_upstream.py` ([REGEN.md](REGEN.md) §5) |
| Each engine's shard ships no two objects of one build, one top-ranked serve-all object per graph class, and each object with its family's signature | `TestFlydslSdpaCdnaPacks`, `TestFlydslSdpaCdnaDualwavePacks`, `TestFlydslSdpaCdnaDecodePacks`, the knob-tuple suites of §7.1, and the shard census that runs them |
| A generic-kernel companion outranks its class's default exactly where its rule prefers it | `TestFlydslSdpaCdnaKernelMatch` |
| The accept/decline rules above, the causal and scale bindings, and candidate selection, including `kv_align`, the 512 bucket, the pair buckets and the column slices a launch runs | `TestFlydslSdpaCdnaGraphAccepts`, `TestFlydslSdpaCdnaGraphDeclines`, `TestFlydslSdpaCdnaBinding`, `TestFlydslSdpaCdnaKernelMatch` |
| Each arch's shard ships the 512 bucket and the four pair buckets per dtype and causal flag, plain, the pair buckets narrower first | `TestFlydslSdpaCdnaPacks.ShipsTheWideAndPairBuckets` |
| The frontend-built lane (§5.5): every served feature through `Graph::validate` and the backend, against hipDNN's CPU reference graph executor on the same graph; vLLM's paged call declined | `IntegrationGpuFlydslSdpaFrontend*` |
| Every staged object the matcher admits computes attention — non-causal and causal, ragged tails, a longer sequence, a scale value, a runtime scale tensor, MHA, MQA and an odd group size, cross-attention, chunked prefill, decode, rows no key reaches, a top-left band, diagonals that pass the keys, `head_dim` 64 and 256, f16, BHSD and packed QKV, a per-head bias and a padding mask, a bias at the bucket head dims, an f32 bias, one broadcast along the keys or laid out off the 16-byte rows, a bias with a sink, padding (§7.8), dropout (§7.9), packed THD (§7.10), exact f32 (§7.11), zero and negative scales (on the bias objects, against hipDNN's CPU reference too), head dims 264-504, Q/K and V head dims that differ (V narrower and wider, at every pair bucket, padded and packed), NaN and infinity in V at every key no row sees (SEM-027: windows, the right side, vLLM's mapping, padded and packed, f32; the dual-wave and decode objects among those run) — and the LSE output, against a reference | `TestGpuFlydslSdpaCdnaDispatch` (and `Full/TestGpuFlydslSdpaCdnaFullTier`, below), on gfx950, gfx942 and gfx90a |

Every candidate a shape admits runs against one set of inputs and one f64 reference, computed
once per case. The sweeps and large shapes are `Full/TestGpuFlydslSdpaCdnaFullTier`, full tier
only (§4's tier note): every width inside the non-power-of-two buckets, DeepSeek-V4's head dim
512 at prefill lengths, the lowest-finite bias rows in every combination, the combinations no
other case reaches, and the 1024-long sequence; and, of the parity cases, the strided-bias
shapes at every head dim, a bias with a sink (both bias dtypes) in every combination, the
diagonals that pass the keys at every head dim, the bucket bias head dims, the f32 lowest-finite
bias rows, the FLOAT sink's other cases, the VAE mid-block at head dim 512, dropout with a bias
at every head dim, and the padded bias at every key length, head dim and edge row; and the head
dims 264-504 and the head-dim pairs at every bucket edge, both dtypes and masks. The standard
tier keeps one configuration of each behavior in `TestGpuFlydslSdpaCdnaDispatch` at
`cdnaStandardSpec()` (a quarter of the model's heads, the GQA group kept), and the comprehensive
tier the rest in `TestGpuFlydslSdpaCdnaComprehensiveTier` (§4's tier note); no CDNA device case
runs in quick.

### 7.5 Measured costs, and deferred performance work

Each change measured against the object it replaced on the same inputs: 15 to 21
interleaved rounds per shape (bf16, 32/8 heads, `head_dim` 128, batch 1 to 8,
lengths 1024 to 8192), with an identical copy of the baseline as a control for
the harness's own bias. The measurements are kept outside the repository.

| Change | Result | Decision |
|---|---|---|
| gfx942 non-causal: mask the KV tail (a correctness fix) | the masked object is measurably slower at lengths a multiple of 64, on every shape | kept, plus the unmasked object beside it for those lengths (`kv_align` 64) |
| Runtime softmax scale, gfx950 | same registers and instruction count; slower by a fraction of a percent at mid-size shapes, sign repeating | runtime, for coverage — **deferred** |
| Runtime softmax scale, gfx942 | 2–4 more registers (the scale is splatted into a VGPR pair for packed multiplies; the `kv_align` 64 object moves 4 values into AGPRs), a few more instructions; slower by a fraction of a percent, sign repeating on the long shapes | runtime, for coverage — **deferred** |
| Runtime head counts, both kernels (and the generic kernel's token pitches) | same VGPRs; a 32-bit divide or two per workgroup and, on gfx942, runtime token pitches in the KV loads. Slower by under a percent on most shapes and up to a couple of percent on the shortest; the gfx950 causal object also pays on long shapes, so part of the cost is in how the loop is scheduled, not only the divides. Done in 64-bit arithmetic it cost more | runtime, for coverage — **deferred** |
| LSE output, switched at runtime | 2–4 more VGPRs, no occupancy step; with LSE off, no measurable cost but on the gfx942 causal object, which is slower by a fraction of a percent on every shape | runtime, for coverage — **deferred** (gfx942 causal) |
| Causal diagonal as an argument, and `cross_seqlen` on gfx950 | neutral on gfx942. On gfx950 the `cross_seqlen` build is a few percent slower on every causal shape; the plain build at offset 0 (`any_diagonal` 0) recovers most of it, still slower by under a percent than computing the offset in-kernel | two gfx950 causal objects; the residual cost **deferred** |
| Runtime operand strides (per-(batch, head) views) | neutral on the gfx950 dual-wave objects. On gfx942 the d64 objects grew past the three-waves-per-SIMD register step, measurably slower; LLVM's register-pressure trackers bring them back under it and recover the time, but on the d128 objects the same option schedules the loop much worse, so it applies at d64 only. The remaining cost -- gfx942 d128, gfx950 d256 -- is under a few percent | runtime, for coverage; trackers at gfx942 d64; the rest **deferred** |
| Sliding window on the generic kernel (`window_lo`, modification 11) | gfx942, against the objects without it, no window bound: a few more VGPRs on d64; the causal d128 object slower by about half a percent with a repeating sign (two compares on each diagonal tile's mask), d64 within noise. With a window, time scales with the window | runtime, for coverage -- **deferred** (gfx942 causal d128) |
| Additive bias (`has_bias`, a compile-time axis) | the plain dual-wave objects carry two unused bias-stride arguments, neutral but for a fraction of a percent on two d64 shapes. A bias object costs what reading its bias costs -- a full `[B, H, S, S]` bias is as many bytes as the scores. At `head_dim` 128 the bias objects spill a few VGPRs (upstream's own bias addressing spills too), with no cost visible beyond the bias's own | two objects per class on gfx950; the d128 spill allowed and recorded |
| LSE strides on the generic kernel and its merge (modification 20) | against the objects before it, LSE on and off: within noise on gfx942 and on gfx950 at `head_dim` 64 and 128, prefill and decode; the merge's strided LSE write costs the split decode objects a fraction of a percent with LSE on; the gfx950 `head_dim` 256 non-causal object is slower by about half a percent on every shape, LSE on or off, from how the changed prologue reschedules its loop | runtime, for coverage -- **deferred** (gfx950 d256 non-causal) |
| Scaled-domain bias and NaN-safe row handling (modifications 28 and 29; the same edge-case results as the RDNA kernels, §5.7) | objects without a bias within about a percent. Bias objects: the causal ones on gfx950 and gfx942 slower by 2.5-5%, the gfx950 `head_dim` 128 non-causal one by about 2% (its exponent no longer fuses), the gfx90a `head_dim` 64 causal 128-row object by 9-13% on three of four shapes; on gfx950 the `head_dim` 64 bias objects by up to about 6% (generic causal at a decode shape, dual-wave causal), 3% (dual-wave non-causal); the gfx950 dual-wave `head_dim` 128 causal bias objects got faster (8-17%). The aiw `head_dim` 128 float-mask objects (aiw modification 9) slower by 3-4% | kept, for cross-family parity -- **deferred** |
| Exact f32 objects (modification 35, new objects only; 5 rounds, every 16-bit object byte-identical so no A/B) | against the fastest 16-bit object on the same shape (B1 H32/8 at 4096 and B4 H16/4 at 1024 tokens; `head_dim` 64, 96, 128, 256; causal and not): gfx942 (an MI325X) 2.2-6.1x the time, f32 at 22-68% of the published dense f32 matrix peak by the useful FLOPs (at 256 the split objects run the QK product twice); gfx950 (an MI355X) 6.0-9.0x, 27-72% of its f32 matrix peak, against its dual-wave bf16 objects. The f32 MFMA's peak is an eighth (gfx942) and a sixteenth (gfx950) of bf16's, so the f32 objects run nearer their peak than the 16-bit ones do. gfx950's tiles from timing the alternatives that hold: causal 64 and 128 on 128 rows (+14-21%), the unsplit 256 bucket against `dv_split` 2 (+12-19%) | shipped; f32 tile selection **deferred** (item 19) |
| Diagonals that pass the keys (modification 30): a key cap in the masked tiles of every generic causal prefill object | against the objects before it, 13 interleaved rounds per shape (116 shape rows on gfx950 and gfx942, 156 on gfx90a): gfx950 median 0.0%, none slower by more than 1.5%, the `head_dim` 128 causal 64-row tile 7-8% faster at one query row; gfx942 median 0.0%, every row within 1.2%; gfx90a median 0.0%, the 160 and 64 buckets' causal tiles 2-3% slower, the 224 bucket's 2-3% faster, the `head_dim` 64 causal bias tile 5% slower at the long prefill shape and 5-11% faster at the decode shapes (158 to 192 VGPRs). gfx950's `head_dim` 128 causal 64-row tile spills 4 VGPRs where it spilled 2. The decode objects keep the plain compare and compile to the same instructions | kept, for cross-family parity -- the gfx90a costs **deferred** |
| A bias on the bucket objects | new objects; a full bias at `head_dim` 128 runs 11-15% slower on the 128 bucket than on the exact bias objects (B1 H32 S4096: gfx950 +13%, gfx942 +15%, gfx90a +11%) -- the bucket's masked loads | shipped |
| V read only at keys some row of the block sees (SEM-027, modification 45; the 442 causal generic, decode and dual-wave objects change, the 468 non-causal ones byte-identical; spills only fell: gfx950's `head_dim` 128 causal 64-row objects 4 → 0) | 5 interleaved rounds against the objects before it, the shapes above plus a bottom-right window of 256 keys, causal and windowed launches on the changed objects, the byte-identical non-causal ones as the control. gfx942: generic 124 rows geomean +0.04%, max +2.4% (one `head_dim` 512 windowed row), decode +0.2% (max +1.0%). gfx950: generic 96 rows geomean −0.2% (max +1.4%), dual-wave +0.3% (max +1.0%), decode +0.6%, its `head_dim` 128 causal objects +2.3–3.3% (11.5 → 11.9 µs at one query row; +2.3–2.6% at B4, 2048 tokens): a min and a max per row on gfx950's DMA V path, which now reads V through a descriptor spanning the block's keys instead (no per-row work; 4 decode and 14 generic gfx950 `head_dim` 128 causal objects change, at most 254 VGPRs, no spill). Against the objects before this modification (with the decode fix of the row below), 5 rounds of the decode regime below plus a bottom-right window of 1024 keys (216 rows): the causal decode objects geomean +0.2–0.3%, at most +1.2%; windowed −0.8%, at most +1.4% (rows that run at two speeds in every object set); 4 rounds on the shapes above: +0.6–0.7% at one query row, +1.1–1.4% at B4, 2048 tokens (+2.3% before), the generic `head_dim` 128 causal objects 0.7–1.1% faster than with the per-row clamp. gfx90a: generic 182 rows geomean −0.1% (max +0.8%), decode −0.2%. Controls within ±0.3% geomean | shipped |
| The strided bias objects (`bias_kstrided`, modification 31) | new objects. An f32 full bias at B1 H32 S4096 against the vectorized objects' bf16 one at the same head dim: `head_dim` 128 1.7x on gfx950, 1.9x on gfx942 and gfx90a; `head_dim` 64 2.5x, 2.6x and 4.4x -- one load per score. The two arguments every generic object takes leave the others' instructions unchanged | shipped, for coverage -- **deferred** |
| A bias with a sink | new objects, the sink tiers' bias builds | shipped |
| Padding, dropout and packed THD (modifications 32-34), dense graphs | 9 interleaved rounds per arch, the objects before modification 32 against these. gfx942, 249 dense rows (prefill, decode, bias, sink): median +0.3%, geomean +0.5%, range −1.1% to +3.6%. gfx950, 248 rows: median +0.3%, geomean +0.6%, range −1.9% to +7.0%. gfx90a, 362 rows: median +0.2%, geomean +0.4%, range −4.7% to +4.8%. Every KV loop is instruction-identical between modifications 32 and 34; the outliers are scheduling and prologue. gfx942's `head_dim` 128 non-causal 128-row bias object is +3.2-3.6% on its three shapes: its KV loop now packs 22 bias adds and multiplies into `v_pk_*`, with 33 more hazard-wait cycles per iteration. The old object spilled 4 SGPRs inside that loop and the new one does not. gfx950's `head_dim` 128 causal 64-row tiles are +6.7% at one query row (item 14's objects; the decode objects serve that shape several times faster). gfx950's `head_dim` 128 non-causal 64-row bias object is +3.7% at S4096; its loop has the same size and waits as before, but with registers reassigned. Split decode objects at the shortest launches are +2-4% on every arch. The dual-wave objects are byte-identical and moved −2% to +3%, which is the noise floor on short launches | runtime, for coverage -- **deferred** (item 18) |
| A FLOAT sink on the generic sink objects (SEM-022, modification 36; the 24 prefill and 8 decode sink objects per arch change, every other object byte-identical) | 7 interleaved rounds against the objects before it, timed with query-dtype sinks (the arguments those objects had), bf16. gfx942: 46 sink object × shape rows (prefill and split decode, with and without a bias; launches spanning about 120× in duration) median +0.03%, geomean +0.05%, range −0.69% to +0.98%, none past 2% with a repeating sign; the byte-identical plain objects, the control, median −0.03% (−0.88% to +0.78%). A FLOAT sink against a query-dtype one on the same object: median +0.00% (−1.3% to +0.55%). gfx950 and gfx90a run the same generic-kernel sink code (the dual-wave kernel builds no sink) and were not timed | shipped |
| V with a head count of its own (modification 42; the bucket, pair and MLA builds take one scalar divide per workgroup and change code, gfx90a 102, gfx942 64, gfx950 66 objects; every other generic and decode object keeps its `.text`, only its kernarg segment grows; the dual-wave objects byte-identical; no spill, VGPRs unchanged but on six objects) | interleaved rounds against the objects before it, bf16, Hk = Hv (the graphs those objects served before), every staged candidate timed at head dims 64-384 and the 128/64 and 192/128 pairs. gfx942 (5 rounds): 54 changed object × shape rows median +0.05%, geomean +0.00%, range −0.98% to +0.72%; the unchanged-code control (19 rows) median −0.02%. gfx950 (5 rounds): 54 rows median +0.14%, geomean +0.15%, range −1.33% to +1.15%; control (13 rows) within ±0.6%. gfx90a (3 rounds): 107 rows median +0.09%, geomean +0.11%, range −1.18% to +0.99%; control (12 rows) −0.01%. None past 2% | shipped |
| Dropout on the buckets (new objects only, every other object byte-identical) | the fastest bucket dropout object against the fastest exact dropout object on the same shape, bf16, p = 0.1, 3 rounds (`head_dim` 64, 128, 256; no mask and bottom-right causal; no bias and a bias in the query's dtype): gfx942 20 shapes median 1.05× (0.83× to 1.24×: at 256 the bucket is the faster, 0.83-0.88×; non-causal 64 and 128 take 1.12-1.24×), gfx950 median 1.06× (0.88× to 1.17×). The exact objects rank first where both serve, so no graph moves; autotune times both. What only a bucket serves (`head_dim` 96, an f32 or key-strided bias, V's own heads) has nothing to compare | shipped, for coverage -- **deferred**: the ranking at 256 (item 22) |
| A 16-bit sink in the other dtype on the generic sink objects (the attention-sink contract, SEM-022, modification 41; the 24 prefill and 8 decode sink objects per arch change, every other object byte-identical; VGPRs, LDS and scratch unchanged, 12 objects move SGPRs by 2-4) | 3 interleaved rounds against the objects before it, bf16, every staged candidate timed. gfx942: with the query-dtype sink (the gate) 46 sink object × shape rows median +0.01%, geomean −0.01%, range −0.43% to +0.57%, none past 2% with a repeating sign; with a FLOAT sink 36 rows median +0.00%; the byte-identical plain objects (control, 67 rows) median +0.00%. An fp16 sink with a bf16 query against the bf16 sink on the same object: median −0.02% (−0.22% to +0.23%) | shipped |
| Padding, packed THD, dropout: the feature's own cost (the same rounds) | Padded at full lengths against the same object dense: median +0.4% (gfx90a), +0.5% (gfx942), +1.2% (gfx950); at most +5.6-8.9%, on the shortest decode launches (two length loads per workgroup). Packed at full lengths against dense: median +0.3%, +0.4%, +1.0%; at most +3.4-7.2%, on B1 S256 launches, the shortest timed. Dropout objects at p = 0.1 against the fastest plain object at the same shape: gfx942 1.43-2.11x (median 1.75x), gfx90a 1.20-1.96x (1.57x), gfx950 1.62-3.54x (2.76x; there the fastest plain object is the dual-wave kernel's). The cost is one Philox4x32-10 per 4 scores | shipped |
| Dropout on faster tiles (the non-causal dropout objects' key-aligned builds on gfx942 and gfx950, gfx942's 256-row companion at `head_dim` 128, gfx950's `head_dim` 64 on the 128-row tile; 16 new and 2 replaced objects, every other object byte-identical, the keep masks unchanged) | 7 interleaved rounds against the objects before it, bf16, p = 0.1, the dropout shapes of the row above plus two at `head_dim` 256. gfx942: `head_dim` 128 non-causal 1×32×4096 −21% (the 256-row companion), 2×32×1024 −18%, 2×16×512 −5% (the key-aligned 128-row build; the 256-row one takes 1.57× its time there, and ranks below it under 49152 rows); `head_dim` 64 −3% to −5%, 256 −2.5% to −3% (key-aligned builds). gfx950: `head_dim` 64 non-causal 1×16×4096 −19%, 4×16×1024 −18%, 1×8×256 −7%; 256 −5% to −6%. The unchanged dropout objects and the plain ones within ±1%. Against AOTriton 0.12's dropout on the same nodes: gfx942 0.54–0.93×, gfx950 0.60–1.04× at `head_dim` 64 and 128 (§7.9) | shipped |
| A padded batch's bias viewed to the launch's key width (modification 37; per arch the 44 (gfx950, gfx942) or 60 (gfx90a) vectorized bias objects change outside their KV loops, every other object byte-identical) | 7 interleaved rounds against the objects before it, bf16, `head_dim` 64, 96 and 128, S512 to S4096 and batched decode. Dense graphs on the same object: gfx942, 57 object × shape rows, median +0.21%, geomean +0.29%, range −0.51% to +1.53% (the `head_dim` 64 causal 128-row bucket object +1.4% at B16 S512, a short launch, its loop instruction-identical); the byte-identical objects, the control, median +0.03% (−1.94% to +0.92%). gfx950, 57 rows, median −0.05%, range −0.80% to +0.66%; control 88 rows +0.01% (−2.37% to +1.14%). gfx90a, 108 rows, median +0.01%, range −0.34% to +1.25% (the 160 bucket's non-causal 256-row object +1.1-1.3% at S512); control 105 rows −0.01% (−0.20% to +0.20%). Padded graphs with a bias, the fastest object before (a strided one) against after (a vectorized one): gfx942, 19 graphs, median 1.61x faster (1.11x to 2.76x): a per-head bias at `head_dim` 64 and S2048 2.5-2.8x; BERT's key-padding mask `[B, 1, 1, S]` at S512 1.2-1.4x (1.1x with a sink); `head_dim` 96 (a bucket) 1.5-1.6x; 128 1.6-1.8x; batched decode 1.3-1.6x. gfx950, 19 graphs, median 1.70x (1.00x to 2.80x): `head_dim` 64 at S2048 2.4-2.8x, 96 1.7-2.1x, 128 1.6-2.4x, batched decode 1.1-1.2x, BERT's mask at S512 1.0-1.1x (short launches; with a sink the strided object stays the faster there). gfx90a, 19 graphs, median 1.68x (1.02x to 2.60x): `head_dim` 64 at S2048 2.2-2.5x, 96 2.5-2.6x, 128 1.6-2.1x, batched decode 1.1-1.4x, BERT's mask at S512 1.0-1.2x. Dropout with a bias under padding, declined before, runs on the dropout objects' bias builds | shipped |
| One Philox source (modification 38: the CDNA kernel imports `philox.py` instead of restating the round; every dropout object is rebuilt, 24 on gfx90a, 34 on gfx942, 28 on gfx950: 79 reordered with the same instructions and registers, 7 with small instruction or register changes, no VGPR spill; every other object byte-identical) | 7 interleaved rounds against the objects before it, bf16, p = 0.1, the dropout shapes of the row above (every staged candidate, mask none and causal). gfx942 (MI300X), 30 object × shape rows: median +0.07%, geomean +0.12%, range −0.34% to +0.59%. gfx950, 21 rows: median +0.07%, geomean +0.15%, range −0.62% to +1.18% (the `head_dim` 64 non-causal key-aligned 128-row object at B4 S1024 +1.2%, rounds of either sign; the `head_dim` 128 non-causal 64-row object at B1 H32/8 S4096 +1.1%, its ISA a reorder of the same instructions and registers). gfx90a, 16 rows: median +0.02%, range −0.05% to +0.53%. The byte-identical objects, the control: median +0.02%, −0.01%, −0.01%. The dropout objects with a bias were not timed (gfx942's `head_dim` 256 causal one goes from 418 to 422 VGPRs, one wave per SIMD either way). The keep mask is unchanged: `DropsTheOraclesMaskBitForBit`, `WritesTheRngDumpItApplied` and the reference's RNG-dump bundles pass on all three arches | shipped |
| The 512 bucket for head dims 264-504 (modification 39; new objects only, every other object byte-identical; bf16, every candidate timed; median of 2-3 rounds) | at 504 within a few percent of the exact 512/512 objects at 512 (the VAE mid-block, B1 H1 S4096: gfx950 1.11×, gfx942 1.01×, gfx90a 0.93× their time), and at 512 itself within 3-7% of them. At the narrow end the tier's QK^T still runs 512 wide, and its four column slices each recompute it (three launch at 264-384): at 264, B2 H16 S2048, 5.6× (gfx950), 2.7× (gfx942) and 3.9× (gfx90a) the exact `head_dim` 256 object's time | shipped, for coverage -- **deferred** (item 20) |
| The pair buckets (modification 40; new objects only) | the same cost as the bucket whose V follows Q/K at the same width: the second width adds nothing measurable (gfx950 96/64 on the 128 pair bucket 0.99× the time of 96/96 on the 128 bucket; gfx942 0.95× at 128/64 against 128/128; gfx90a 0.98×). On gfx942 and gfx90a the 256 pair bucket inherits the 256 bucket's tile (64 rows, no KV global prefetch, unpadded LDS) and is slower than the 512 pair bucket: at 192/128 (B2 H32/8 S2048) gfx942 1.58× the 512 pair bucket's time (2.92× the exact MLA object's), gfx90a 1.77× (2.82×); gfx950's 256 pair bucket 1.24× the MLA object's | shipped, for coverage -- **deferred** (item 21) |
| `head_dim` 256 with K in 128-column chunks and padded LDS tiles on gfx942 and gfx90a (the plain classes' objects replaced: 12 on gfx942, 4 by 6 on gfx90a; every other object byte-identical) | 5 interleaved rounds against the objects before it, bf16 and f16, no mask and causal, the d256 graphs of the AOTriton-suite PERF set plus four smaller ones (B1-B8, 256 to 8192 tokens, MHA and GQA), every plain 256 object timed. The fastest object after over the fastest before, per shape: gfx942 (MI300X) median 0.50x (0.46x to 0.70x; 36 shapes), gfx90a (MI210) 0.62x (0.57x to 0.75x); each replacement against the object it replaces (same rows, same key alignment) 0.59x and 0.64x median. Against AOTriton 0.14.1 on the same node (its Triton forward on both), the fastest plain object went from 1.83x to 0.92x of its time non-causal and from 1.50x to 0.85x causal on gfx942 (medians), and from 1.73x to 1.06x and 1.38x to 0.91x on gfx90a. Below about 24k rows the 64-row companion is the faster on gfx942, as before; on gfx90a the 128-row tile wins at every size measured. Tiles also measured and not shipped: O's columns split two ways (padded, the QK product twice) 0.6-0.7x of the whole-K tile's time but 1.15-1.4x the chunked one's; K in 64-column chunks within 1-3% of 128; 256 rows with the columns split (causal, gfx942) level with the chunked tile on long sequences and 10-20% slower on short ones; the rest spill. The split decode objects at 256 still stage K whole and win only tiny prefill grids (B1 x 8 heads x 1024 on gfx942) | shipped; the other 256 objects on these arches (item 23) |
| An exponent exact at the max key in every plain generic, decode and dual-wave object (modification 44; 464 objects change, the 456 bias objects byte-identical, no VGPR spill added). Generic and decode: the fused exponent with the max rounded down (one FMA per row and KV tile), P clamped to [0, 1] in `v_exp_f32`'s clamp bit, MODE.DX10_CLAMP cleared once per workgroup so the clamp keeps NaN. Dual-wave: (s − m)·c, one more VALU instruction per score | 5 interleaved rounds against the objects before it, every candidate, bf16 and f16, B1-8, 289-4096 tokens, `head_dim` 64-512, causal and not (143 object × shape rows on gfx950, 170 on gfx942). gfx942: generic geomean −0.2% (median −0.3%), decode −0.3%; slower by more than 2% on 3 rows only, the `head_dim` 256 causal K-chunked objects by 4.5-6.4% on one shape. gfx950: generic geomean −1.8% (median −0.1%; the `head_dim` 256 causal MLA objects 42-44% faster, 256 VGPRs where they had 260), decode +0.2% (median +0.1%; these objects keep the max rounded to nearest and round bf16 P to nearest instead, see the decode row below); dual-wave geomean +3.7% (median +3.2%, every row slower by 1.9-7.4%). Measured before settling: the difference-first form on the generic and decode objects cost +2.0% (gfx942) and +2.6-3.2% (gfx950); the clamp without DX10_CLAMP cleared lost NaN rows; the mode write at kernel entry, before the prologue's loads, turned two scalar loads into vector ones (+6-11% on two objects) | shipped; dual-wave cost and the two single-object outliers **deferred** (items 25, 26) |
| gfx950's decode objects under modification 44 in the decode regime (`hipkernel:flydsl_sdpa_cdna_decode`; 24 objects; P rounded to nearest by `v_cvt_pk_bf16_f32`, the max rounded to nearest, the clamp and the DX10_CLAMP write as elsewhere) | 5 interleaved rounds of three object sets on gfx950, every decode candidate, `head_dim` 128, bf16 and f16, non-causal and bottom-right causal, 1, 4 and 16 query rows, 32/8 (B8, B32), 8/1 and 32/32 heads, 2k, 8k and 32k keys (144 object × shape rows). The rounded-down max first shipped there: bf16 non-causal geomean +14%, up to +22% (Llama decode, B32 × 32/8 heads, 32k keys: 870 µs before), every other decode object within 1%; its extra FMA per row made LLVM serialize the K loads (`vmcnt(0)` after each of the four row batches). The difference-first form: +1.2-1.4% non-causal, +4.0-4.5% causal. This form: geomean +0.1% and 0.0% in two runs (against the rounded-down max and against the difference-first form), at most +1.7%. The gfx950 prefill objects keep the rounded-down max: on the prefill set both forms measure the same but on the `head_dim` 256 MLA objects, 40% faster with the rounded-down max. gfx942's decode objects (rounded-down max) in the same regime: geomean −0.1%, at most +1.2% | shipped; superseded by the row below |
| bf16 P rounded to nearest in every generic and decode object, and the max rounded down on gfx950's decode objects too (modification 46; bias and dropout objects included: every bf16 generic object changes, 130 on gfx90a, 126 on gfx942, 112 on gfx950, the bf16 decode objects on gfx90a and gfx942, all 24 on gfx950; f16, f32 and dual-wave objects byte-identical; no spill added) | 5 interleaved rounds against the objects before it, every candidate, the prefill set above (170 rows on gfx942, 143 on gfx950) and the decode regime (216 rows). gfx942: generic geomean +0.9% (median +0.6%), 30 rows past 2%, at most +7.0% (`head_dim` 64 128-row tile at B2 1024 tokens, a 45 µs launch); the bf16 `head_dim` 128 non-causal 128-row object 3% faster (the trackers, item 27), its 256- and 64-row siblings +1.4-2.9%; decode +1.0% on the prefill set, +0.5% in the decode regime (at most +3.1%). gfx950: generic +0.2% (at most +3.5%), decode −0.2%, the byte-identical dual-wave objects −0.04% (control); decode regime −0.25%, at most +0.6% (the rounded-down max no longer serializes the K loads: 2 `vmcnt(0)` in the bf16 `head_dim` 128 non-causal loop, as before, at 225 VGPRs instead of 223). gfx90a was not timed | shipped; the gfx942 cost **deferred** (item 27) |
| Packed sequences at per-batch origins for their own lengths (modification 47; every generic prefill object changes, 286 on gfx90a, 278 on gfx942, 248 on gfx950: a few scalar selects in the prologue, KV loop unchanged; decode and dual-wave objects byte-identical; VGPRs unchanged on most, at most +4 on gfx942 and gfx950, +35 on one gfx90a bf16 `head_dim` 64 bias-dropout object) | 5 interleaved rounds against the objects before it, every candidate on the prefill set (dense graphs, 170 rows on gfx942, 143 on gfx950): gfx942 generic geomean +0.05%, at most +1.1%, decode −0.01% (byte-identical control); gfx950 generic +0.1%, at most +1.3%, decode +0.06% and dual-wave −0.15% (byte-identical controls). No row past 2%. gfx90a was not timed | shipped |

**Deferred performance work** -- costs accepted for coverage, to revisit:

1. *Runtime scale, both kernels.* Options: a baked-`1/√head_dim` object beside
   each runtime-scale one (the common scale at full speed), or a formulation that
   keeps the scale out of the packed multiplies on gfx942.
2. *Runtime head counts.* Divide by the head counts with host-computed
   multiply-and-shift constants instead of a divide sequence; find what moves
   in the gfx950 causal object's loop; or ship baked-head objects for the most
   common head configurations beside the runtime ones.
3. *LSE on the gfx942 causal object.* A second, LSE-free causal object, or
   moving the LSE math under the store's own predicate.
4. *The diagonal argument on the gfx950 offset-0 object.* It reads an offset the
   kernel used to derive; an offset-0 build could fold it to a constant.
5. *Runtime strides on the generic kernel.* gfx942 d128 and gfx950 d256 pay a
   little for per-head addressing; a contiguous-BSHD build beside the strided one,
   or a schedule that recovers it.
6. ~~*gfx942 `head_dim` 256.*~~ Done for the plain classes on gfx942 and gfx90a (the
   row above, measured costs). The whole-K tile ran one wave per SIMD with all 64 KiB of
   LDS and unpadded K/V rows, and the unpadded transposed-V tile was most of the cost (bank
   conflicts on the V^T reads). Staging K in 128-column chunks (modification 18, without
   the KV global prefetch) brings the tile to about 50 KiB with both pads, and halves the
   time. The other gfx942 and gfx90a objects at 256 still stage K whole, unpadded: the
   dropout objects (pinned to the whole-K tile: the chunked one was not measured with the
   Philox draws), the bias, MLA and bucket objects at 256, the 256 pair bucket (item 21) and
   the split decode objects at 256. Each is a rows-only change with its own A/B; item 23.
7. *The generic kernel's bias loads.* They are issued in the score path with no
   prefetch, so their latency is exposed: a bias object pays well beyond the bias's own
   bytes, even for a broadcast padding mask. Prefetching the next tile's bias with its
   K tile, or staging it through LDS as the dual-wave kernel does, would hide it.
8. *The window compares on the generic causal objects.* Every diagonal tile's mask does
   a lower-edge compare too, and `window_lo` is read whether or not a window is bound;
   a window-free causal build beside the windowed one would remove it. Also: gfx950
   windows run on the generic kernel at about half the dual-wave kernel's speed --
   a window start in the dual-wave pipeline would recover it.
9. *V's own strides on the generic objects* (modification 13). Every generic object
   now addresses V through its own batch, head and token strides. Measured against the
   objects before it: neutral on the gfx942 tiers but the `head_dim` 128 causal one
   without KV global prefetch (a fraction of a percent slower, consistently); on gfx950
   the `head_dim` 256 non-causal default got slightly faster and the 64-row companions
   slightly slower (up to about a percent). A shared-stride build for the graphs whose
   K and V match (all but MLA) would remove it.
10. *The MLA objects stage V at the Q/K bucket's width.* V is loaded and transposed
    256 columns wide where 128 are used, and Q/K at 192 run a 256-wide QK product. A
    V-width load mapping and a 192-wide build (a new K swizzle and row mapping, since
    192 is not a power of two) would recover both, once a model's prefill time
    justifies it.
11. *The absorbed-MLA objects (gfx950).* Built for a 1024-wide Q/K bucket where 576 is
    used: the bucket is the narrowest the cooperative K load maps onto the workgroup, so
    the QK product and the K tile's LDS traffic run 1024 wide. Q is re-read from global
    at each K-step with no prefetch. A 576-exact load mapping (rows that do not divide
    the threads, as the RDNA kernel's modification 16) and a one-step Q prefetch would
    recover both. gfx942's objects (modification 18) run a 768 bucket in three K passes, the third mostly masked.
12. *The softmax scale on the dual-wave kernel's f32 scores* (modification 21). Upstream
    rounded `Q * sm_scale * log2e` to bf16/f16 before the QK product, which put the LSE
    off by up to about 5e-3 and O off by a few ulps at larger scales. Applying the scale
    inside the softmax's max-subtraction FMA instead fixes both, but the backend packs
    only about half those FMAs into `v_pk_fma_f32` and needs 4 to 16 more VGPRs. Measured
    against upstream's objects: `head_dim` 128 within 0-2%, 64 within 1-4% (5.8% at
    one long non-causal shape); with a bias, `head_dim` 128 non-causal within 1% and
    causal 7-62% slower, its spill growing from 4 to 13 VGPRs. The generic kernel's bias
    objects are slower still on every one of those shapes, so the dual-wave ones stay.
    Getting every FMA packed, and the causal bias build back under the register file,
    would recover it.
13. *The scaled-domain bias* (modifications 28 and 29). Adding the bias after the scale,
    and masking with the lowest finite value so fast math cannot fold the mask away, costs
    the generic bias objects an unfused exponent and a few register moves per tile: a few
    percent on the causal objects, most on gfx90a `head_dim` 64 causal (9-13%). A form that
    keeps the bias inside one FMA without changing the results, or a gfx90a tile retuned
    for the bias build, are the candidates.
14. *gfx950 `head_dim` 128 causal prefill objects at a single query row.* The plain and sink
    64-row objects are about 12% slower at one query row against 2048 keys than when the
    RDNA and CDNA matchers each resolved the mask themselves, before `FlydslSdpaShared.hpp`;
    the same objects run that much slower under the current host code, so the cause is in
    the arguments or launch the host gives them, and is not yet found.
    The split decode object serves that shape several times faster, so it is not the one
    autotune picks there. With modification 30's key cap in place they measure 7-8% faster
    at that shape than before it, so about half of it is back; the cause is still not
    found.
15. *The strided bias objects* (modification 31). Each score loads its own bias element,
    so an f32 bias, or one broadcast along the keys, runs well below the vectorized
    objects' speed. Measured against the vectorized bucket bias objects at the same
    shapes (13 interleaved rounds, bf16, prefill S1024-S4096 and decode): gfx950 about
    1.2-1.5x slower at `head_dim` 96/128; gfx942 1.5-2.6x at `head_dim` 56/64 and 4-5.4x at
    96/128; gfx90a 1.8-3.5x at 56/64 and 2.8-3.9x at 96/128. Decode shapes cost least
    (1.1-2x, except gfx942 `head_dim` 128 at about 4x). An f32 bias costs more than a
    query-dtype one at `head_dim` 64 on every arch. An f32 bias with contiguous keys could take 16-byte loads as the
    bf16 objects do (an f32 vectorized bias object, or a unit-stride fast path inside the
    strided one for rows that stay aligned); a bias broadcast along the keys needs one load
    per row, not per score; and the bias could be staged through LDS with its K tile
    (item 7). A padded graph's query-dtype bias no longer pays this: since modification 37
    it runs on the vectorized objects as a dense one does (1.0-2.8x faster than on the
    strided ones, median 1.6-1.7x per arch; the row above), so the strided objects serve only the biases the
    vectorized ones cannot read.
16. ~~*A sink with a bias the vectorized objects do not read*~~ Done: a strided build of
    each prefill sink-and-bias tier, 8 objects per arch (§6.2). Under padding a
    query-dtype bias with a sink is back on the vectorized sink-and-bias objects
    (modification 37).
17. *gfx90a under modification 30.* The 160 and 64 buckets' causal tiles are 2-3% slower,
    and the `head_dim` 64 causal bias tile went from 158 to 192 VGPRs (5% slower at the long
    prefill shape, faster at decode shapes): a gfx90a tile retuned for the key cap, or a
    cheaper cap, are the candidates.
18. *Modifications 32-34 on dense graphs.* Two things to look at. First, gfx942's
    `head_dim` 128 non-causal 128-row bias object (+3.2-3.6%): the packed bias arithmetic's
    hazard waits are new in its loop. A schedule that keeps the scalar form would fix it, or
    a different SLP decision for that loop. gfx950's `head_dim` 128 non-causal 64-row bias
    object (+3.7%) has its loop's registers reassigned the same way. Second, the split decode
    objects' prologue on the shortest launches (+2-4%): the per-batch length flag and the
    keyless-view test, read behind uniform branches. Folding the flag tests into one branch, or a varlen-free decode build for
    dense graphs, would remove most of it. Dropout's own cost (1.2-3.5x at p = 0.1) is the
    Philox draws; amortising them over the 4 scores each draw covers is already done, and per
    score it costs what AOTriton's does (§7.9). The rest is the tile under the draws: the dropout tile tuning moved
    the long non-causal classes to faster tiles (§7.5). What remains on gfx950 is the dual-wave
    kernel, 1.6-2.5x faster than the generic one when plain, with no dropout build: the Philox
    draws would go into its skewed pipeline (six insertion sites, a tight VGPR budget), a
    contained but not small kernel change. A cheaper generator (fewer rounds) would break bit
    parity with AOTriton.
    Modification 37 (a padded batch's bias view) changes only the vectorized bias objects'
    prologues and costs dense graphs nothing measurable (the row above).
19. *Exact f32 (modification 35).* The plain f32 objects' tiles were picked by occupancy and a
    short timing (gfx942 and gfx950, a few tiles each), not the full AOT selection the 16-bit
    set went through (§7.6). On gfx942 and gfx90a the 256 objects split O's columns, so each
    half recomputes the QK product: gfx950's unsplit 256 measured 12-19% faster than its split
    one, and a gfx942 tile that holds 256 whole would need a smaller K/V staging than 64 KiB
    allows today. The f32 kernel reuses the 16-bit K-step's pack layout (four 32x32x2 MFMAs
    per 4-element pack); a layout built for f32 (fewer, wider LDS reads) and the bank-conflict
    padding for 4-byte elements were not explored.
20. *The 512 bucket at 264-384* (modification 39). It computes QK^T 512 wide whatever the
    runtime width, and each of its four column slices recomputes it (the slices past the width
    are not launched). Candidates: a 384 bucket (AOTriton's FlyDSL rung; `dv_split` 3, K in
    128-column chunks on 64 KiB parts) for 264-384, a runtime skip of whole K chunks past the
    width (a uniform branch per chunk, gfx942/gfx90a), and on gfx950 a two-way column split
    that keeps more of the product per workgroup. The exact 512/512 objects share the slices'
    recomputation.
21. *The 256 pair bucket on gfx942 and gfx90a* (modification 40) takes the 256 bucket's tile,
    which is 1.6-1.9× the exact `head_dim` 256 object at 256 (item 6's LDS limits), and slower
    than the 512 pair bucket for pairs at 136-256; the static order puts the narrower bucket
    first, and autotune measures both. A 256 pair tile with `dv_split` 2 and K chunks (the 512
    tier's shape at half the width, modification 39 lets a split bucket's V follow a runtime
    width) is the candidate, for the 256 V-following bucket too.
22. *The bucket dropout objects at 256 on gfx942* time 0.83-0.88× the exact dropout objects,
    which rank above them; elsewhere the exact objects are the faster or level (up to 1.24× at
    non-causal 64 and 128). Autotune measures both; a UHD ranker, or ranking the 256 bucket's
    dropout builds first on gfx942, would take the faster without timing.
23. *The rest of gfx942's and gfx90a's `head_dim` 256 objects* (item 6): the K-chunked,
    padded tile for the dropout, bias, MLA, bucket and pair objects at 256 and the decode
    objects at 256 (which win only tiny prefill grids, B1 × 8 heads × 1024, where they split
    the keys; elsewhere the chunked prefill tile is the faster).
24. *gfx950 `head_dim` 256* -- **done** (modification 43). The generic kernel's 128-row
    tile, one wave per SIMD, took 1.3-1.5× AOTriton 0.14.1's time non-causal and 1.15-1.3×
    causal (PERF set graphs, B1-B8, 1k-8k tokens), and no tile closed it. AOTriton runs
    FlyDSL's own gfx950 forward there: the dual-wave pipeline on four waves (128 rows, one
    wave per SIMD), each wave issuing two KV DMAs per band, with the V transpose read as the
    ROCDL op. That port now serves 256 on the dual-wave kernel (bf16, f16, causal and not, no
    bias). Measured on gfx950 (an MI355X), 5 rounds interleaved with AOTriton's kernel on the
    same GPU, 9 shapes (B1-B8, 256-8192 tokens) × 2 dtypes: the fastest new object against
    the fastest object before it takes 0.66× the time non-causal (0.59-0.83×) and 0.72×
    causal (0.67-0.80×), and against AOTriton's kernel 0.88× non-causal (0.85-0.97×) and
    0.86× causal (0.83-0.93×). The exception is the tiny grid (B1 × 8 heads × 1024), where the
    decode objects, which split the keys, stay 1-3% faster. Non-causal setprio off was 0.5%
    faster; the causal offset-0 build 1-5% faster than the any-diagonal one, which it ranks
    above. 0 spills, 449-464 VGPRs (AGPRs included), 133 KiB of LDS.
25. *The dual-wave objects' exponent (modification 44)* costs 1.9-7.4% (geomean 3.7%) on
    gfx950: (s - m)·c, one more VALU instruction per score. The generic kernel's cheaper exact
    form (the max rounded down, P clamped to [0, 1] at no cost) does not carry over: the
    dual-wave software pipeline takes P against a stale max (by up to 2⁸ under the lazy
    rescale, by any amount before a rescale) and corrects it afterwards, so a probability may
    exceed 1 before the correction. A prototype biasing the exponent by −8 (the stores and
    the sink taking the 8 back) clamped exactly those, spilled 2-6 VGPRs at `head_dim` 128
    causal and ran 5.7% slower. A form that clamps only after the correction, or that keeps
    the residual of the rounded-down max bounded for this pipeline, is the open work.
26. *gfx942's `head_dim` 256 causal K-chunked objects after modification 44* (`block_m`
    128 and 64): +4.5-6.4% on one shape, where LLVM unpacked the O-rescale multiplies; the
    non-causal twins run 1-2% faster. Autotune measures the alternatives; the open work is
    per-object ISA tuning. (gfx950's bf16 `head_dim` 128 non-causal decode object, listed
    here before at +3.5-11.6%, was the same defect as the long-cache decode regression, 14-22%,
    and is fixed: the decode row above.)
27. *bf16 P rounded to nearest on gfx942 and gfx90a (modification 46)* costs one VALU add
    per probability (0x8000 before the byte permute; gfx950 rounds in the convert it already
    issued): the gfx942 bf16 generic objects +0.6% to +3.2% per object (geomean +0.9%), the
    VALU-bound `head_dim` 64 tiles +2-5% at their shortest shapes, the bf16 decode objects
    +1.0-1.9%, in the decode regime +0.5% (at most +3.1%). Tried and not shipped: the shift
    and `and_or` form, and adding the carries after the permute (the same allocation flip on
    the `head_dim` 128 non-causal 128-row object, 1-3 SGPRs spilled); the backend's own
    round to nearest even (five VALU instructions per value with its NaN select: 13% slower
    on the `head_dim` 128 objects); `amdgpu-use-amdgpu-trackers` on every `head_dim` 128
    object (the 128-row non-causal one 3% faster than before the change, the 64-row ones
    28-30% slower, the masked and 256-row ones 4-8% slower). Shipped: the trackers on that one
    object and its sink twin only (`_GENERIC_TRACKER_OBJECTS` in
    `generators/_sdpa_cdna_build.py`, keyed by arch, dtype, head dim, rows, causal, mask, bias,
    dropout and key alignment). The open work: a per-object schedule for the rest, or a
    rounding folded into an instruction the softmax already issues.
28. *One shared null-safe Philox loader for the forward.* Three loaders read the Philox
    seed and offset pointers, and all three skip the load for a null pointer (a branch, not
    a select) and read an 8-byte-aligned i64: `_load_u64_or_zero` of
    `attention_rdna4/fmha_common_gfx1201.py` (the RDNA4 forward and, through
    `attention_bwd_cdna/fmha_common_gfx1201.py`, both backward packages), and the forward's
    own copies in `attention_rdna/flash_attn_func_rdna.py` and `dropout_mask/sdpa_dropout_mask.py`.
    They differ in form only: the copies import `scf` inside the function and build the
    pointer type inline, where the shared one uses the module's `_scf` and
    `_i64_global_ptr_ty()`. Sharing one loader belongs with the next forward object
    regeneration (it changes forward sources).

### 7.6 How the instance set was chosen

By the provider's AOT selection process, with the measurements kept outside the
repository:

1. **Reduce the knobs.** Everything the graph fixes is runtime (§7.1). What is
   left is the schedule: the kernel; the generic kernel's `block_m` (64, 128, 256),
   path (N32 / N128), waves per EU and its build-time switches (DMA, three-buffer
   prefetch, KV global prefetch, QK prefetch depth, K padding, 16-byte LDS vectors,
   the reduction); the dual-wave kernel's lazy rescale, setprio, stagger and waves
   per EU.
2. **Build every candidate** through `gen_sdpa_cdna.py`'s own build and checks,
   one factor at a time around each class's previous default, bf16.
3. **Time every candidate on every shape** of its class, on gfx950 (MI355X) and
   gfx942 (MI325X): the forward SDPA graphs of the dnn-benchmarking workloads
   (model configurations from its attention, cuDNN-attention, PyTorch, rocKE and
   HipKittens sets; AITER's and AOTriton's sweeps weighted down as synthetic) that
   the matcher admits -- about nine hundred distinct shapes on gfx950 and eight
   hundred on gfx942 -- each output checked against a reference.
4. **Cover and prune.** The knobs that won anywhere were crossed and timed again,
   with the `kv_align` and `any_diagonal` variants; per class, a greedy cover
   counting "best" within noise, then sets of one to three tiers compared by how
   far their best object, and the object a one-feature size rule picks, fall
   behind the best candidate on each shape.
5. **Ship the set**, its rules as descriptor metadata (`prefer_feature`,
   `prefer_min`, `prefer_max`), read by the score.

What came out of it:

- The dual-wave kernel's 256-row tile is mostly idle on short queries -- decode,
  small prefill -- where the generic kernel's 64-row tile is several times
  faster at the extreme. It is each gfx950 class's companion; a size rule picks
  it for causal graphs, and autotune finds it for non-causal decode, where no
  one-feature rule separated the two well.
- On gfx942 the 128-row tile alone left large problems well behind the 256-row
  one (upstream's launcher switches between them by size) and small ones behind
  the 64-row one: the head_dim 128 classes ship all three.
- Small, free gains kept: setprio off on the non-causal dual-wave objects, three
  waves per EU at gfx942 head_dim 64, and KV global prefetch off on gfx942's causal
  head_dim 128 tile.
- Kept specialisations: `kv_align` 64 is worth a separate object wherever the
  generic kernel serves non-causal graphs at a 128-row tile or larger; the
  `any_diagonal` 0 build only at gfx950 `head_dim` 128.
- Rejected: the generic kernel's `ds_bpermute` reduction and, on gfx942 at
  `head_dim` 64, KV global prefetch off (neither builds); three-buffer prefetch
  (over the LDS limit at the larger head dims, slower elsewhere); and its DMA paths
  -- N128 on gfx950, which turns DMA on, and gfx942's DMA switch -- which produce
  wrong results, so no object is built with either.
- Accepted spills, each the winner on the shapes its tier is for: the generic
  64-row tile at gfx950 `head_dim` 128 (causal) and the 256-row tile at gfx942
  `head_dim` 128; recorded per object and allowed by name in `gen_sdpa_cdna.py`.

The rules were fitted on bf16 and the f16 objects share them. Bias classes are
rare in the corpus and ship their default tier only. The process is repeated as
features land; the rules are coarse by design, and a trained ranker replaces them
where one is installed (gfx942, §6).

### 7.7 gfx90a (MI210, MI250)

gfx90a runs the generic kernel on gfx942's code path (vendored-kernel modification 24)
and ships what gfx942 ships but the dual-wave engine: `hipkernel:flydsl_sdpa_cdna` (138
objects, with the 96/160/192/224 buckets below) and `hipkernel:flydsl_sdpa_cdna_decode` (24).

- **The plain prefill classes** (bf16 and f16; `head_dim` 64, 128, 256; causal or not)
  were chosen by a sweep on an MI210 (104 CUs): `block_m` 64/128/256 × waves per SIMD
  1/2/3 × KV global prefetch on/off, plus `kv_align` 64 and K padding off, each checked
  against an fp32 reference at a ragged length and timed on six shapes from 16 × 512 to
  32/8-head GQA at 8192. Per class, a greedy cover over both dtypes' shapes keeps the
  fewest tiles within 3% of the best measured on each -- one, or two at `head_dim` 64
  non-causal and 128 causal. No tier carries a `prefer` rule: until UHD's ranker exists,
  autotune picks among them.
- **Bias, sink, MLA, decode and absorbed-MLA classes, and the 64/128/256 buckets** take
  gfx942's tiers, which fit the same LDS, unmeasured on gfx90a beyond the GPU suites.
- **The 96, 160, 192 and 224 buckets** (vendored-kernel modification 26) were chosen by the
  same sweep at their own widths (0 wrong of 336 configs), over tiles that spill no VGPR
  in either dtype. Against PyTorch's flash path on MHA shapes: 96 0.64-0.77x, 160
  0.70-0.81x, 192 0.60-0.75x, 224 0.82-0.85x, up from 0.4-0.5x (7-10% of the MI210's
  181 TFLOP/s dense bf16 peak) on the 256 bucket; 192 and 224 reach 35-39% of peak on long
  sequences. The 256-row tiles there were ~20% faster still but spill 22-46 VGPRs, past every spill allowance shipped.
- **Measured** (fp16/bf16, long MHA 2 × 16 heads × 8192): `head_dim` 128 non-causal
  at 63% of the peak, 86% of the best bf16 GEMM measured on the same GPU (itself 73%
  of peak) and 1.10x PyTorch's flash path (AOTriton); `head_dim` 64 at 56% of peak
  (1.10x); causal 45-53% of peak (0.92-1.08x).
- **Through hipDNN, autotuned** (the dnn-benchmarking attention graphs FlyDSL serves on
  gfx942, on an MI210): of the 2,243 measured, 2,242 served and none wrong (the rest
  were the largest decode graphs, past the test node's memory); against
  PyTorch's flash path on equal-head graphs 1.02x overall and fastest on 62%, `head_dim`
  64 1.38x, 128 1.15x, Q/K 192 with V 128 2.11x; on the large prefill graphs `head_dim`
  128 runs at 65% of peak median (69% best, 94% of the measured GEMM).
- **Behind AOTriton, deferred performance work:** `head_dim` 256 before K was staged in
  chunks (22-24% of peak, about 0.6x; §7.5 item 6 since); the odd head dims, now on
  buckets of their own width at 0.6-0.85x (above); and short or narrow problems (16 × 512, 16 heads × 1024: 0.35-0.6x, the
  128- and 256-row tiles leave CUs idle).
- **Found on the way:** without the KV global prefetch, bf16 at `head_dim` 64 with 128
  rows and 128 with 256 rows did not trace (an upstream loader mismatch, fixed by
  vendored-kernel modification 25, on gfx942 too).

### 7.8 Varlen and padding (CDNA)

Padding as §5.9 states it (`padding_mask` with `seq_len_q` and `seq_len_kv`, INT32 `[B, 1, 1, 1]`,
one length per batch, over dense Q/K/V/O sized by the longest sequence) is served on the generic
kernel's prefill and decode objects, which read each batch's lengths at runtime (vendored-kernel
modification 32): 0 new objects.

| | Generic prefill | Split decode | Dual-wave (gfx950) |
|---|---|---|---|
| Padding, any mask | **served**: causal at either corner, bands, windows, bias (vectorized or strided), sink, LSE, every head-dim tier | **served**: no mask, or bottom-right causal (its diagonal stays inside every batch's keys); top-left causal declines | declines (reads no lengths); gfx950's generic tiers serve it |
| `kv_align` 64 objects | decline (no KV tail mask); the class's masked default tier serves | | |
| Packed THD (ragged offsets) | **served** (§7.10) | declined | declined |

- **Rows past a batch's query length: O = 0 and LSE = −inf**, hipDNN's reference contract (cuDNN ≥
  9.14), on sink objects too: a padded row is padding, not a row no key reached. The fill is
  what a padded launch does; there is no "skip" switch on CDNA.
- **Keys past a batch's key length are never read**, and masked by the dense tail's own compare;
  a batch with no key gives every row O = 0 and LSE = −inf (or the sink).
- **The mask, per batch:** a bottom-right diagonal (and a window's edge) sits at each batch's
  own `Skv_b − Sq_b`; top-left bounds are the same literal for every batch.
- **Lengths** are clamped in the kernel to `[0, S]`, as hipDNN's GPU reference clamps them.
  **Lengths without `padding_mask`** (both of them) are padding too, as hipDNN's references read
  them (their SEM-008); one alone declines. INT64, a batch stride other than 1, pass-by-value,
  virtual or ragged lengths, and a base not declared 4-byte aligned decline.
- **With dropout** (§7.9): served; each batch draws its mask at the graph's declared extents, so a
  padded batch's real rows get the dense graph's bits.
- **A bias under padding runs on the vectorized objects** wherever it does dense, sink and dropout
  included, and on the strided ones (`bias_kstrided`, modification 31) as before. A batch's key
  length need not be a multiple of the vectorized objects' 4-key runs: each batch's bias view keeps
  its last real row at the launch's key width (modification 37), which ends on a whole run and lies
  inside the bias, since the vectorized objects serve only a bias dense over `[.., Sq, Skv]` with
  `Skv` a multiple of 4. Before it, that row's final run straddled the batch's view and read as
  zero (found on the device at `Skv_b` 63), so padded graphs' biases ran on the strided objects
  and dropout with a bias under padding declined. Keys from `Skv_b` on are masked by the batch's
  key compare whatever the bias holds there (NaN included).
- **Cost:** a padded launch loads two lengths per workgroup behind a flag; a dense launch loads
  nothing. Measured in §7.5.
- **Tested** against a test-local per-batch reference until hipDNN's serves padding
  (`TestGpuFlydslSdpaCdnaDispatch.Pads*`, `DecodesPaddedBatchesWithSplitKeys`,
  `ClampsLengthsOutsideTheSequence`, `GivesABatchWithNoKeysRowsNoKeyReaches`): lengths 0, 1, odd,
  full, past `S` and negative; batches with more queries than keys; both corners, a band and a
  window; GQA, BHSD, f16, a bucket head dim, a bias in the query's dtype and f32, a sink; decode
  over caches of different lengths with splits and the merge; O and the LSE filled with NaN
  beforehand. A bias at key lengths of every residue mod 4 and mod 8, NaN past each batch's keys,
  rows at the lowest finite value, −inf and NaN, on every vectorized and strided object the
  matcher admits, against hipDNN's CPU reference too
  (`PadsWithABiasAtEveryKeyLengthModuloTheVectorRuns`: the standard tier runs the length set with
  the 63-key batch, `Full/TestGpuFlydslSdpaCdnaFullTier` all of it); with the objects before
  modification 37 it fails on the last real row of the 63-key batch. Every gate:
  `Padding/TestFlydslSdpaCdnaFieldDeclines`,
  `TestFlydslSdpaCdnaKernelMatch.RunsPaddingOnlyOnObjectsThatReadEachBatchsLengths`,
  `RanksAPaddedGraphOnTheMaskedDefaultTier`, `RunsAPaddedGraphsBiasOnTheVectorizedObjects`.

### 7.9 Dropout (CDNA)

Dropout as §5.10 states it (`dropout_probability` with a seed and an offset tensor) is served on
`has_dropout` objects (vendored-kernel modification 33): bf16/f16 × causal or not × `head_dim` 64,
128, 256, no bias, no sink, generic prefill tiers; 22 on gfx942, 16 on gfx950 and 12 on gfx90a.
Beyond one object per class, the non-causal ones on gfx942 and gfx950 ship the key-aligned build
their plain class has, gfx942 adds a 256-row companion at 128 (preferred from 49152 rows), and
gfx950's 64 runs on the 128-row tile (tuned against AOTriton's own dropout cost below).

| | Generic prefill | Split decode | Dual-wave (gfx950) |
|---|---|---|---|
| Probability in (0, 1) with seed and offset | **served** by the `has_dropout` objects: either causal corner, bands and windows, GQA, the LSE | declines (inference; a dropping graph with one query row runs on the prefill objects) | declines; gfx950's generic dropout objects serve it |
| Probability 0 | the plain objects (the undropped result) | the plain objects | the plain objects |

- **The same mask as the aiw objects and AOTriton (0.14.1 on), bit for bit:** Philox4x32-10 (the aiw
  kernel's `philox.py`, which the CDNA kernel imports as the RDNA one does: one source,
  vendored-kernel modification 38), the
  same counter layout, word order and f32 threshold (§5.10). The provider's tests run the aiw
  objects' own mask cases on the CDNA objects (`DropsTheOraclesMaskBitForBit`, the same graphs, seed
  and offset), both against one host oracle.
- **Applied after the softmax's row sum**, so `l` and the LSE are undropped; `1 / (1 − p)` folds into
  O's normaliser.
- **Seed and offset:** as §5.10. The CDNA kernel reads both through pointers, so a seed given by
  value is written to the engine's workspace (two memsets on the launch stream) and an offset given
  by value rides `offset2` beside 8 zeroed workspace bytes read as `offset1`: 16 bytes of
  workspace when either is a host value.
- **Under padding** (§7.8) the dropout objects draw each batch's mask at the graph's declared
  extents (`Sq`, `Skv` the padded maxima, `i`, `j` positions within the sequence), as AOTriton's
  varlen does: a padded batch's real rows get the dense graph's bits, and its padded rows O = 0,
  LSE = −inf.
- **Packed** (§7.10, compact or with per-batch lengths): the same draw per sequence (its index,
  positions within it, the declared extents), so its mask and dump are the dense graph's
  (§5.10, "Packed"). The dropout objects read the row-offset tables as every generic prefill
  object does (modification 34), so no object changed. A dropout object built with `kv_align`
  declines packed graphs, as plain ones do.
- **The RNG dump** as §5.10 states it: the mask writer after the generic launch (a dropout object
  is never a split one), on padded graphs too, where it writes the raw bit at padded rows and
  at keys past a batch's length (the draws the kernel discards). Tested with the RDNA and aiw
  cases' graphs, seed and offset, and under padding with a seed and offset by value
  (`TestGpuFlydslSdpaCdnaDispatch.WritesTheRngDumpItApplied`).
- **With a bias:** a bias build of each dropout object, 12 per arch. The bias is
  in the query's dtype, read as the vectorized objects read it. It is added to the scores, and the
  mask is drawn after the softmax's sum, as AOTriton composes them. Every dropout tier holds the
  bias without a spill.
- **On the buckets** (with a bias, at `head_dim` 96 and with V heads of their own): a dropout build of each bucket at
  64, 128 and 256, plain, with a vectorized bias and with a bias read one key at a time, 36 per
  arch. A bucket takes Q, K and V at the graph's runtime head dim, so these serve dropout at every
  multiple of 8 up to 256 (`head_dim` 96 among them, which gfx11's d96 twins and gfx12's padded 96
  tier serve), with a bias only the strided objects read (f32, broadcast along the keys, off the
  16-byte rows), and with V's own head count (modification 42), which the exact dropout objects
  cannot read. They rank as their bucket does, so the exact dropout objects stay first wherever
  they apply. What a bucket costs against an exact object on the same shape is §7.5's.
- **Declined**, each a row of objects when a model needs it: dropout with a sink, past 256, with a
  V head dim of its own (MLA, a pair), on the dual-wave and decode objects. Dropout with a
  bias under padding is served (§7.8, modification 37). Dropout at a head dim between 96 and 128
  that is not 128 (104-120) runs on every family now (gfx11's 160 tier and gfx12's padded 160 tier
  drop too).
- **Cost:** measured in §7.5. Against AOTriton 0.12 (PyTorch 2.13, the same nodes, p = 0.1, bf16):
  our dropout objects take 0.54–0.93× AOTriton's dropout time at `head_dim` 64 and 128 on gfx942
  and 0.60–1.04× on gfx950. Their cost over our fastest plain object is often higher than
  AOTriton's over its own plain (up to 1.9× AOTriton's ratio, gfx950 `head_dim` 64 causal)
  because our plain objects are faster: on gfx950 the dual-wave kernel, which has no dropout
  build (item 18). The per-score cost, one
  Philox4x32-10 per 4 scores, is the same as AOTriton's. At `head_dim` 256 on gfx942 the dropout
  objects cost 1.05–1.6× our plain ones (AOTriton 1.15–1.41×), but our plain 256 objects are about
  2× slower than AOTriton's there (a plain-tier gap, not a dropout one).
- **Tested** against the test-local oracle until hipDNN's reference serves dropout
  (`TestGpuFlydslSdpaCdnaDispatch.Drops*`, `ComputesTheUndroppedResultAtProbabilityZero`): the mask
  read off O bit for bit (Q zero, V the identity) on the aiw cases' graphs, the full output and the
  undropped LSE with GQA, BHSD, both dtypes, a key length no multiple of 4 or of the KV tile, a seed
  and offset by value (INT64 and INT32) and on the device; under padding, the dense mask bit for bit
  and the full output with a batch of no keys and one of no queries, and with a bias (key lengths
  no multiple of 4, NaN past each batch's keys) the full output, the mask bit for bit and the RNG
  dump. Every gate:
  `Dropout/TestFlydslSdpaCdnaFieldDeclines`, `TestFlydslSdpaCdnaKernelMatch.RunsADroppingGraphOnlyOnTheDropoutObjects`,
  `RunsAPaddedDroppingGraphOnTheDropoutObjects`.

### 7.10 Packed THD (CDNA)

Compact THD is served on the generic prefill objects, which read the row-offset tables at runtime
(vendored-kernel modification 34). This is hipDNN's ragged reference's form and the one the aiw
objects serve (§5.9, `servablePackedVarlen`): 0 new objects. Q and O are ragged through one INT32
`[B + 1, 1, 1, 1]` device table, and K and V through one (the same one or another). Each table holds
cumulative token counts from 0. Each multiplier is the tensor's own sequence stride, so the offsets
count tokens. The layout is token-major or head-major (`sequenceStride >= headDim`).

| | Generic prefill | Split decode | Dual-wave (gfx950) |
|---|---|---|---|
| Packed THD | **served**: any mask (a bottom-right diagonal per sequence), GQA, a sink, the LSE packed through Q's table, every head-dim tier, `bf16`/`f16` | declines (indexes by batch; a packed graph with one query row runs on the prefill objects) | declines; gfx950's generic tiers serve it |
| `kv_align` 64 objects | decline (no KV tail mask) | | |

- **Each sequence is its own problem:** its views start at its first token and span its own token
  count, clamped in the kernel to `[0, S]`. Nothing is read or written past the sequence's last
  token, because the next sequence's tokens begin there. A bottom-right diagonal sits at each
  sequence's own `Skv_b − Sq_b`, as under padding.
- **The LSE** must be packed through Q's own table, `[T, H]` or head-major `(H, T)` (a positive
  sequence stride, the heads' runs not overlapping), in any stride. A separate table for the LSE
  declines. A dense LSE would need each sequence's batch base, which a packed launch does not
  index, so it declines. So does a ragged LSE beside dense operands.
- **Declined, as on the aiw objects:** an operand left dense beside ragged ones; Q and O, or K and
  V, through different tables; offsets that do not count tokens; `sequenceStride < headDim`; INT64,
  virtual, by-value or misaligned tables; `seq_len_q` alone, or `padding_mask` alone, with
  packing; packing with a bias. Packing with dropout is served on the generic prefill dropout
  objects (§7.9).
- **With per-batch lengths (cuDNN's ragged operands with `seq_len`;
  `servablePackedVarlenWithLengths`, shared with the RDNA engines):** served. Both INT32
  `[B, 1, 1, 1]` lengths, with or without `padding_mask`, beside the same packing. Each table
  gives a sequence's first token, in any order. The length gives its rows and keys from there,
  clamped to `[0, S]` (`_load_varlen`, modification 47), wherever the table's next entry lies;
  the sequence owns those rows only, so no store reaches another token. Its keys past the
  length are never read (each K/V view and its buffer
  records end at the length, and the raw-pointer prefetch clamps rows to the last real key),
  and a bottom-right diagonal sits at the lengths.
  This is PyTorch's `seqused_k` (§5.9). The RDNA prefill objects serve the form too; the aiw
  objects decline it. `seq_len_kv` alone (SEM-028) is served too, through the same rules
  (`servablePackedVarlenWithLengths`): the launch sets `VARLEN_QUERY_FROM_TABLE`, and the
  kernel takes each sequence's query rows from Q's table (`MirrorsSequsedKWithoutSeqLenQ`).
- **Cost:** a dense launch takes one more scalar branch in the prologue and loads nothing. The KV
  loop is instruction-identical to modification 33's. Measured in §7.5.
- **A fix with it:** a keyless view at the tensor's start (padded batch 0, head 0; the first packed
  sequence) no longer has the gfx942 objects' pre-loop K prefetch read the row before K's base
  (modification 34). This is on the decode objects too.
- **Tested** against the test-local per-sequence reference (`TestGpuFlydslSdpaCdnaDispatch.Packs*`).
  The harness packs the dense values token-major, unpacks O and the LSE, and checks that a guard of
  `S` rows past the last sequence stays unwritten. Cases: lengths 0, 1, odd and full; a sequence
  with no keys (with and without a sink); more queries than keys and fewer, at both corners, with a
  window and a band; GQA; f16; one table for every operand; no LSE; a bucket head dim; and
  single-token sequences. Every gate: `Packed/TestFlydslSdpaCdnaFieldDeclines`,
  `TestFlydslSdpaCdnaPackedGraph`,
  `TestFlydslSdpaCdnaKernelMatch.RunsPackedSequencesOnlyOnTheGenericPrefillObjects`. With lengths on the device:
  `PacksPaddedSequencesInTheirSlots` (lengths 0, short and full; with and without
  `padding_mask`; both corners; a sink), `PacksSequencesAtOriginsInAnyOrder` and
  `MirrorsSequsedKAtKeyOriginsInAnyOrder` (origins out of order, §5.9), and
  `MirrorsSequsedKOnPackedKeySlots` (PyTorch's
  `seqused_k`: NaN in every slot past its length, no mask and both corners, one query row,
  `seqused_k = 0`, GQA, bf16 and f16; against the per-sequence reference and hipDNN's CPU
  reference, as §5.9 describes).

### 7.11 Exact f32 (CDNA)

AOTriton serves fp32 attention on every arch it ships, as exact fp32 (`TRITON_F32_DEFAULT=ieee`).
The generic CDNA kernel does too (vendored-kernel modification 35): f32 products and f32
accumulation through `v_mfma_f32_32x32x2f32`, four per 16-bit K-step, with P kept in f32 and f32
denormals kept (no DAZ). It runs the gfx942-class path on every arch: the hardware transpose, K16
MFMA, permlane O store and DMA are 16-bit only. The plain objects, 6 per arch:

| | gfx942, gfx90a | gfx950 |
|---|---|---|
| bucket to 64 (`qk_mask`) | non-causal 256 rows, causal 128 | non-causal 256 rows, causal 128 |
| bucket to 128 | K in 64-column chunks, 128 rows (256 rows spill 37-38 VGPRs with the bucket's masks) | non-causal: K chunked, 256 rows; causal: unchunked, 128 rows |
| 256: Q re-read | exact 256, K chunked, O's columns split in two (`dv_split` 2), 256 rows | a bucket to 256, unsplit, 128 rows, one wave per SIMD |

- **Occupancy decides the tiles.** On gfx942 and gfx90a every f32 tile fills 34-51 KiB of the 64
  KiB LDS, one workgroup per CU, so a 128-row tile puts one wave on each SIMD and a 256-row tile
  two; registers are not the limit there. On gfx950 the 160 KiB holds two to four workgroups,
  or one whole 256 tile, and the tiles were timed against the others that hold. No object
  spills.
- **AOTriton's fp32 suite beyond the plain objects** (20 objects on gfx942 and
  gfx90a, 18 on gfx950; every other object byte-identical):
  - **Head dims 136-248 on gfx942 and gfx90a:** the exact 256 tile (256 rows, K chunked, O's
    columns split two ways) built as a 256 bucket, causal and not: modification 39 lets a bucket
    split O's columns, so every multiple of 8 to 256 has an f32 object on every arch.
  - **Dropout, a bias, both:** builds of every f32 bucket (64, 128, 256), causal and not:
    dropout (AOTriton's Philox mask, as in 16 bits, §7.9), a bias read one key at a time (f32,
    the query's dtype, at any key length and row pitch; the vectorized bias objects read 2-byte
    elements, so an f32 graph's bias runs on the strided builds), and both (AOTriton's
    matrix-bias test drops at p 0.5). Where a tile spills with them it takes the next that holds:
    the non-causal 256 bucket on gfx942 and gfx90a 128 rows with the bias; gfx950's 128 bucket
    one wave per SIMD (its non-causal bias builds on 128 K-chunked rows). No object spills.
  - **A zero, negative or subnormal scale** runs on the strided bias builds with the zero bias,
    read as one f32 at stride 0 (`runsOnAZeroBias`; `servableVectorZeroBias` declines f32), as
    a 16-bit graph does on its bias twins.
- **Precision:** within 1e-5 of the double reference on unit-scale inputs, the LSE within 2e-3
  (the suites' bound; measured about 1e-6). f32 denormal inputs give denormal outputs
  (`KeepsF32DenormalInputs`).
- **The other engines:** the dual-wave kernel and the split decode objects take no f32 (the kernel
  matcher declines it on their tiles). On RDNA the prefill engine serves f32 as exact f32 FMAs
  (§5.11); the RDNA decode and aiw engines decline it at graph scope.
- **Declined in f32 until objects serve them:** a sink, a `HALF` or `BFLOAT16` `mma_core_mode` (a
  reduced-precision MMA these objects do not run), and a bias in a 16-bit dtype (neither f32 nor
  the query's). Padding, packed THD, packed
  slots with per-batch lengths and a diagonal past the keys bound as no mask (§7.2) are
  served (the generic kernel reads them in f32 as in 16 bits).
- **Speed:** §7.5.
- **Tested:** `TestFlydslSdpaCdnaF32Graph` (accepts and declines), `TestFlydslSdpaCdnaF32KernelMatch`,
  `TestGpuFlydslSdpaCdnaDispatch.ComputesF32*` (`ComputesF32InPaddedSlotsAndAtAnEveryKeyDiagonal`
  for packed slots with lengths and the rebound diagonal; `ComputesF32WithABiasDropoutAndAZeroScale` for the second
  wave: an f32 bias at a key length off 4 and AOTriton's row pitch, the keep mask bit for bit
  through the RNG dump, both, and a zero and a negative scale with and without dropout, at
  `head_dim` 64, 96, 128 and 192) and `KeepsF32DenormalInputs`, the per-object suite and the
  census (`ShipsTheF32Objects`); every new gate mutation-checked.


### 7.12 Head dims that are not a multiple of 8 (RDNA, aiw and CDNA)

Every FlyDSL SDPA object serves Q/K and V head dims that are multiples of 8. A graph whose Q/K
head dim D or V head dim Dv is not -- AOTriton's prime head dims (7, 23, ... 241), allocated at their
own width, so each row pitch is odd and no row is 16-byte aligned -- runs on those same objects
over padded copies (`FlydslSdpaHeadPad.hpp`). The RDNA prefill engine (gfx11 and gfx12), the aiw
engine (gfx12) and the CDNA generic engine (gfx90a, gfx942, gfx950) take it. No attention object
changed.

- **Copies.** Q, K and V are copied into the workspace, each a contiguous BSHD tensor
  `ceil8(D)` wide (V `ceil8(Dv)`; 225-255 pad to 256 instead, where every family's 232-248 runs on
  the 256 tier anyway and gfx12's aiw drops in 16 bits only at exactly 256), the columns past the
  head dim zeroed, so the padding adds exactly 0 to every score and nothing past a row reaches
  one. The engine's object runs on the copies; O's first Dv columns are copied back. The copy is
  the `sdpa_head_pad` op's object (`kernels_src/kernels/head_pad/`, one per target), launched
  by the natives on the attention launch's stream, three times before it (Q, K, V) and once or twice after (O,
  and a rebased Q's LSE); it
  moves 16-bit units, so f32 is two per element. All ops including `sdpa_head_pad`
  build under the single pinned FlyDSL 0.6.0 / ROCm 10.3.0 toolchain.
- **Packed origins.** A packed operand is copied from its own token table, as the attention
  kernels read it: each sequence from its table entry, for its per-batch length when the graph
  gives one (`seq_len_q` for Q and O, `seq_len_kv` for K and V), else for the table's difference.
  Origins in any order and with gaps, past the token count included, are served by rebasing:
  the copy-in packs the sequences densely, sequence `b` at token `b * S`, and writes the compact
  table `[0, S, ..., B * S]` to the workspace, and the engine's graph reads that table in place of
  the graph's. Only the sides whose lengths the graph gives are rebased (K and V with
  `seq_len_kv` alone; Q, O and the LSE too with `seq_len_q`); a side with no length keeps its
  table, sizes its workspace for `B * S` tokens, and copies for the table's difference, so the
  caller must keep `ragged_offset[b] + len[b] <= B * S` (in tokens) for every batch `b`
  (out-of-range origins are undefined behavior). When Q is rebased, the engine writes the LSE to
  token-major scratch, ragged through Q's compact table, and a copy writes it back through the
  graph's own Q table. Only a sequence's own tokens are read or written; a tensor bound as both
  a query-side and a key-side operand with different lengths declines. A packed graph whose
  Q/K/V/O strides fail the engines' `sequenceStride >= headDim` rule is declined at a head dim
  off 8, as it is at multiples of 8, because the length binding is read from the graph's own
  operands; head-major packed Q/K/V/O with `sequenceStride >= headDim` and a head-major `(H, T)`
  LSE are copied as token-major ones are.
  Tested: `TestFlydslSdpaHeadPad.RebasesExactlyTheSidesWhoseLengthsTheGraphGives`,
  `GivesQAndKSharingATableTablesOfTheirOwnWhenTheirSequencesDiffer`,
  `TheRebasedFormTwoGraphStillMatchesTheEngines` (LSE at 1, 2 and 4 heads),
  `FormTwoWithOriginsPastTheTokenCountLaunchesInsideItsWorkspace`,
  `FormThreeWithKeyOriginsPastTheTokenCountLaunchesInsideItsWorkspace`,
  `ServesAHeadMajorPackedGraph`; on CDNA devices
  `TestGpuFlydslSdpaCdnaDispatch.PacksGappedOriginsPastTheTokenCountAtAHeadDimOffEight`,
  `PacksGappedOriginsPastTheTokenCountWithLengthsOnBothSides`,
  `PacksGappedKeyOriginsPastTheTokenCountAtAHeadDimOffEight`,
  `PacksGappedOriginsInF32AtAHeadDimFourModEight` and
  `PacksGappedOriginsWithTwoAndFourHeadsAndTheLse`.
- **Matching.** The engine's graph match, kernel match, score, workspace and prepare see a padded
  graph: Q/K/V/O at the padded width, in the padded layout, declaring 16-byte alignment, a packed
  operand's multiplier its new sequence stride; every other field is the graph's own. The scale
  is the graph's (a value, a tensor or cuDNN's default of 1), never recomputed from a width. The
  bias, sink, lengths, dropout bits and RNG dump do not depend on the head dim, so they are
  served as at the padded width; the LSE does too, held as a scratch tensor where Q is rebased and
  the LSE is copyable (otherwise the engines decline the graph). So every feature the padded width has on a family is served at
  the odd width, and CDNA's pitch rule (§7.2) holds for the copies, not the graph's operands.
  The operands must be copyable: device tensors, head-dim stride 1, other strides positive (a
  packed operand's batch stride is never read), O's elements distinct, a packed operand's offsets
  counting tokens, at most 65535 batches and 65535 heads, each its own axis of the copy's
  grid (`(x, heads, batch)`; gfx1201 does not launch rows past 65535, so a larger graph is
  declined with the reason logged), and match-time bounds on each `(batch, head)` plane's
  copy threads (`<= INT32_LIMIT`) and workspace element count (`<= INT64_MAX / (2 * units)`).
  A shard without the copy's object serves no such graph.
- **Workspace.** The four copies, each 256-byte aligned, then the LSE scratch and the compact
  tables where a side is rebased, then the engine's own workspace, last, where it is alone (its
  zero bias stays at the end) (`TestFlydslSdpaHeadPad.LaysOutTheWorkspaceWithTheLseScratchAndTheCompactTables`).
- **Unchanged for every other graph.** With both head dims multiples of 8 the wrappers call the
  engine's own functions with the graph's own context, and its handler's workspace, prepared
  dispatch and launch are the engine's (`TestFlydslSdpaHeadPad.AGraphOnMultiplesOfEightReachesTheEngineUntouched`).
- **Not padded:** the decode, dual-wave and RDNA decode engines decline these graphs; the prefill
  objects serve every query length.
- **Cost:** the four operand copies (the padded width's bytes of Q, K, V and O moved twice), the
  LSE copy-out where Q is rebased, and their
  launches, against the same graph at the next multiple of 8 on the same GPU (the fastest object
  each, bf16, with and without a causal mask, D 7, 23, 53, 113 and 241 against 8, 24, 56, 120 and
  256). At B1 H16/4 S2048 the odd width takes 1.05-1.17x the time on gfx1100, 1.06-1.38x on
  gfx1201, 1.22-1.79x on gfx942 and 1.25-1.54x on gfx950. On a launch-bound B1 H4 S256 graph it
  takes 1.5-3.3x, the extra launches dominating. Medians over four shapes: 1.31x (gfx1100), 1.54x
  (gfx1201), 1.84x (gfx942) and 1.97x (gfx950). A graph whose head dims are multiples of 8 pays
  nothing: it never reaches the copies.
- **Tested:** `TestFlydslSdpaHeadPad` (the routing, the padded graph, the plan, the declines),
  `TestGpuFlydslSdpaRdnaDispatch.*OffEight*` and `PaddedCopiesReadAndWriteOnlyTheHeadDims` (NaN in
  every row gap of Q, K and V, O's gaps checked unwritten), `TestGpuFlydslSdpaAiwDispatch.DropsAtHeadDimsOffEight`,
  `TestGpuFlydslSdpaCdnaDispatch.*OffEight*` (the `TestGpuFlydslSdpa{Rdna,Cdna}ComprehensiveTier`
  `*OffEight*` cases hold the rest): D 7, 23, 53, 113, 241 at a compact (odd) pitch, plain,
  causal, AOTriton's bias, a zero scale, dropout through the RNG dump, f32, padded, packed and a V
  head dim of its own, against the references; the frontend lane's `StandardOddHeadDims` and
  `ComprehensiveOddHeadDims` cases on every
  family; every gate mutation-checked.

---

## 8. Known deviations from the descriptor RFCs

Approved for this integration.

| Deviation | What FlyDSL does instead | Status |
|---|---|---|
| **Two-launch objects name their second kernel in metadata, not in RFC 0017 §15.1 `sources`.** RMSNorm backward (partial, then reduce) and both split-KV decode engines (split, then merge) launch two kernels compiled into one `.hsaco`. | Each UKD's `kernel_source` names the first kernel; the KMD field `reduce_symbol` (§2a) or `merge_symbol` (§5, §7) names the second, in the same packed object. The native `prepare()` loads both and `launch()` runs them in order on the plan stream. The generators verify both symbols exist in the object, with their recorded argument layouts, before writing it; the packer and the state manager's launch-set check see only the first symbol. | This is the form RFC 0021 §3 (kernel slots, draft) names as an accepted alternative to `sources` for dependent kernels: one UKD whose code object holds them, launched by its native handler through symbol names its KMD records, with a split-KV kernel and its reduction as the example. Optional later move: `hsaco` entries in `sources`, once the packer accepts them (proposed in #14215), which would bring both kernels under the packer's and loader's launch-set checks. The objects would not change. |

---

## 9. SDPA backward — `hipkernel:flydsl_sdpa_bwd_merged` and `hipkernel:flydsl_sdpa_bwd_split`

Split and merged ship for gfx950; split alone also ships for gfx942, gfx90a, gfx11-generic and
gfx12-generic, with a locally generated cohort for concrete gfx1250. Both engines share one graph matcher
([`FlydslSdpaBwdCommon.hpp`](../src/engines/kernel_ingestor_engine/packs/FlydslSdpaBwdCommon.hpp)),
a pure function of the graph that either computes the problem or says why it declines; what
belongs to one engine (tile routing, bias staging, workspace bounds) is that engine's.

| Engine | Launches | Ops (rows) |
|---|---|---|
| `hipkernel:flydsl_sdpa_bwd_merged` | one: dK, dV, dQ and, on a bias graph, dBias in one grid, with no prep kernel | `sdpa_bwd_merged` (325) |
| `hipkernel:flydsl_sdpa_bwd_split` | three, in order, one per slot: prep (Delta and the statistics), dK/dV, dQ (and dBias) | `sdpa_bwd_prep` (86), `sdpa_bwd_dkdv` (1,329), `sdpa_bwd_dq` (954); `sdpa_bwd_split` carries the descriptors only |

The table's split columns cover gfx950 and gfx11-generic; gfx12-generic's envelope is in §9.4,
and the concrete gfx1250 training cases are in [§10.8](#108-forwardbackward-pairs-on-gfx1250).
On gfx942 and gfx90a the split engine serves head dims up to 512, as on gfx950. Rule IDs and
decline causes are in §9.1 and §9.2. In the last column, AOTriton's entry is `yes` where its
backward test suite parametrizes the feature and `untested` where it does not; `?` marks a cell
this document does not establish.

| Variant | Split gfx950 | Split gfx11 | Merged gfx950 | Also served by: FlyDSL forward / cuDNN / AOTriton |
|---|---|---|---|---|
| bf16, f16 | yes | yes | yes | yes / yes / yes |
| f32 | yes | yes | no (DT-2) | yes / no / yes |
| Head dims, Dqk = Dv | up to 512 | up to 256 | 64 to 256 in steps of 32 (no f16 160), or both up to 32 | up to 512 / up to 256 on SM9x / up to 512 |
| Dqk != Dv | yes (DT-5) | yes, up to 256 | only both up to 32 | yes / ? / yes |
| Head dim not a multiple of 8 (4 for f32) | padded pitch only (DT-8, LY-3); 16-bit outputs element-exact | padded pitch only | padded pitch, up to 32; 16-bit outputs element-exact | yes, at any pitch / no / padded pitch only |
| GQA, any group size | yes | yes | yes | yes / yes / yes |
| `Hk != Hv` (no bias, not f32, not ragged) | head dims 64, 128 | head dims 1 to 128 | no | yes / ? / untested |
| Causal, top-left or bottom-right; window (not a `left_bound` of 0, MW-9; not with bottom-right alignment under `padding_mask`, MW-13) | yes | yes | yes | yes / yes (not `Sq > Skv` with bottom-right or a window and no `padding_mask`) / causal and a top-left window |
| ALiBi | no (MW-12) | no | no | no / yes / untested |
| Bias of rank 1 to 4 broadcast over batch or head, with or without dBias (BI-1, BI-3) | yes | yes | yes, staged bias in Q's dtype only; no dBias at bf16 160 or on the padded 32 tile | yes / yes / a full-matrix bias, with and without dBias |
| Bias broadcast over query rows, without dBias | yes | yes | yes, except one bias object | yes / yes / untested |
| dBias with a bias broadcast over query rows (BI-4) | no | no | no | ? / ? / untested |
| f32 bias beside 16-bit Q/K/V (BI-2) | head dims 64, 128 | head dims 1 to 128 | no | yes / ? / untested |
| 16-bit bias with an unaligned row pitch | 1 to 512 | 1 to 256 | no | ? / ? / untested |
| Bias with a causal or window mask (MW-10) | no | no | no | yes / yes (top-left) / untested |
| Bias or dBias with `padding_mask`, or a ragged bias or dBias (PV-8, PV-10) | no | no | no | yes (padding) / yes / untested |
| Dropout, probability in [0, 1) | yes | yes | yes | yes / yes, other random stream / yes |
| Dropout with a bottom-right causal mask (MW-11) | yes | yes | yes | ? / no / untested |
| Dropout mask tensor (DR-7) | no | no | no | no / yes / untested |
| `padding_mask` with both `seq_len` tensors; ragged offsets | yes | yes | yes | yes / yes / yes |
| `seq_len` tensors without `padding_mask`; `seq_len_kv` alone over ragged Q (PV-2) | no | no | no | yes / no / untested |
| Attention sink without dSink (SK-0) | yes, f16, bf16 or f32 | yes, f16, bf16 or f32 | yes, f16 or bf16: the merged kernel reads the caller's sink-inclusive LSE, which already holds the sink | sink at head dims 64, 128 / ? / untested |
| dSink with its sink (SK-0, SK-5) | yes, f16 or bf16, gfx950 sink twin | no | no (SK-0) | ? / ? / untested |

Plans of both engines can be saved and loaded (RFC 0009), a gfx950 split plan of a dSink graph
included: its prep stage saves the sink twin as `prep` and the dSink reduce kernel as
`dsink_reduce`, under a contract of its own that also holds the sink and dSink tensor uids. A
broadcast dBias is summed by the dBias reduce kernel, launched as the `dbias_reduce` entry of
the row's `sources` (RFC 0017 §15.1). On gfx950 (and for the fp32 combined bias rows of gfx942 and gfx90a) that entry names the row's own object and the
reduce symbol, a second kernel of the same code object; on gfx11-generic (and for the 16-bit rows of gfx942 and gfx90a) it names a standalone object
(the generator op `sdpa_bwd_dbias_reduce` builds 3 standalone pins, the
fp32 family has its own). The dSink reduce is the generator op `sdpa_bwd_dsink_reduce` (2
pins, bf16 and f16); it ships as a companion of the prep op and is the second launch of the prep sink pack. The 16-bit families cover bf16 and f16;
fp32 is a native f32 MFMA family. A graph none of the shipped rows can compute is
declined with a named cause (data type, operand layout, mask, workspace overflow), so
another engine gets the plan where one exists (on gfx11 the split engine is the only SDPA
backward engine). The kernels and how the shipped objects are pinned are in
[`kernels_src/kernels/attention_bwd_cdna/`](kernels_src/kernels/attention_bwd_cdna/README.md);
the split ops also carry a 509-object-file set on each of gfx942 and gfx90a (prep 33, dK/dV 238, dQ 230 and 8 companions of the dQ op: 3 standalone dBias reduce objects and 5 tail-zero objects); gfx11-generic carries a 533-object-file set (prep 33, dK/dV 250, dQ 242 and the same 8 companions), built from [`kernels_src/kernels/attention_bwd_rdna/`](kernels_src/kernels/attention_bwd_rdna/README.md). gfx12-generic ships the split set of 666 rows and the same 8 companions (§9.4).

**Regeneration needs only this tree.** The backward objects regenerate from the tree and the pulled content alone
([REGEN.md](REGEN.md) §2-§3): each pin is a row of `tests/data/sdpa_bwd_reference.csv` (gfx11-generic: `sdpa_bwd_gfx11_reference.csv`; gfx12-generic: `sdpa_bwd_gfx12_reference.csv`),
the shipped object is the pin of every row except the main kernels of the combined (dB-storing bias) objects and gfx950's standalone reduce
kernels, and `tests/data/sdpa_bwd_pin_functions.csv` holds those pins' function digests. A rebuild is byte-identical to the shipped
object (both `tests/data/sdpa_bwd_nondeterministic.csv` and `tests/data/sdpa_bwd_pinned_exceptions.csv` are empty under FlyDSL 0.6.0).
Composing a new catalogue from the sweep is the maintainers' step and is not needed to reproduce what ships.

### 9.1 What the matcher accepts and declines

The rule IDs below are the ones in the doc comments of the check functions of
[`FlydslSdpaBwdCommon.hpp`](../src/engines/kernel_ingestor_engine/packs/FlydslSdpaBwdCommon.hpp);
the decline cause in brackets is the one a refused graph reports.

| Feature | Accepted | Declined |
|---|---|---|
| Data type | f16 or bf16 on every tensor (DT-1); f32 on the split engine only (DT-2) | FP8 and mixed types, and f32 on the merged engine (DT-2, DT-3) [data_type] |
| Heads | unequal Dqk and Dv (DT-5); any GQA group size (DT-6); head dims that are not a multiple of 8 (4 for f32) when the smallest stride is at least the rounded-up dim (DT-8), the fp32 slab bound being `ceil4(D)` on every arch; on the split engine, V with a head count of its own, `Hk != Hv` (SH-1, see 9.2) | max(Dqk, Dv) above 512 (DT-4) [head_size]; a query head count that is not a multiple of the key or value heads (DT-6, SH-1) [gqa]; `Hk != Hv` on the merged engine, or with a bias, fp32 data or a ragged tensor (SH-1) [shape] |
| Layout | packed Q/K/V views and shared dQ/dK/dV buffers (LY-4) | alignment below 16 bytes (LY-1) [operand]; overlapping outputs (LY-5), strides that are not multiples of 8 elements (4 for f32) on any operand, outputs included (LY-3; the inputs need the pitch for their 16-byte loads, and 16-bit gfx950 dQ/dK/dV stores touch no byte in the pitch gap or past the last element), a per-head slab of any data tensor reaching 2^32 bytes (unsigned 32-bit byte offsets), or of bias, dBias or the stats reaching 2^31 bytes (DT-9: the rows the kernels address past the sequence count: `Sq` rounded up to 64 plus 192 on the query axis, the larger of 256 and `Skv` rounded up to 128 on the key axis, and the key-axis store-suppression sentinel `Skv * stride_seq * element_bytes` reaching 2^32 bytes) [layout] |
| Mask | causal flags (MW-2); windows in cuDNN's convention (MW-5 to MW-8); top-left and bottom-right alignment (MW-4) | both deprecated causal flags (MW-1); a bound below -1 (MW-3); any `left_bound` of 0 (MW-9) [mask]; a window with bottom-right alignment under `padding_mask` (MW-13); ALiBi (MW-12) [alibi_mask] |
| Padding and ragged | `padding_mask` with both `seq_len` tensors (PV-1; rows past the lengths are zeroed, see 9.3); ragged offsets on Q, K, V, O, dO, dQ, dK, dV and stats, each with an INT32 `[B + 1, 1, 1, 1]` device offset tensor and a `ragged_offset_multiplier` of at least 1 (1 and 3 included), with `padding_mask` and both `seq_len` tensors (PV-3, SS-4, SS-5; gap rows are neither iterated nor written, see 9.3). Precondition: batch b of a ragged tensor starts at `offset[b] * ragged_offset_multiplier` elements; the caller must provide aligned sequence starts, so that start keeps the tensor's declared alignment (16 bytes by default). The offset values are device data, so neither graph build nor execute validates them; a violation is undefined: wrong results without an error, or a fault (cuDNN's requirement too, in `cudnn-frontend` develop, `docs/operations/Attention.md`, after v1.33.0: "the caller must still provide aligned sequence starts through the ragged offsets") | a `ragged_offset_multiplier` below 1, or other than 1 on a tensor with no offset tensor (PV-3) [varlen]; a ragged data tensor (Q, K, V, O, dO, dQ, dK, dV; stats exempt) whose sequence-axis stride is not a positive multiple of the vector width, 8 for 16-bit and 4 for f32, whatever the sequence extent, a one-row sequence included (PV-3) [layout]; the flag without the tensors or the reverse (PV-2); ragged offsets without `padding_mask` (PV-3); ragged offsets on the bias or dBias (PV-8) [varlen] |
| Bias | bias of rank 1 to 4 (BI-1); a bias broadcast over batch or head with dBias (BI-3); a bias in Q's dtype, and on the split engine an f32 bias beside f16 or bf16 Q/K/V with an f32 dBias (BI-2); a bias row pitch that is not a multiple of 16 bytes (split engine, 9.2) | dBias without a bias (BI-6) or with a row-broadcast bias (BI-4) [dbias]; a dBias stride that is not a multiple of 16 bytes (BI-9) [layout]; bias with a causal or window mask (MW-10) [mask]; bias with `padding_mask` (PV-10) [varlen]; on the merged engine, an f32 bias [attn_mask] and a bias layout outside the LDS staging contract, which includes an unaligned pitch (BI-8) [bias] |
| Dropout | probability in [0, 1) with an INT64 seed and offset on the device or an INT32 or INT64 one pass-by-value, an INT32 one sign-extended to 64 bits (DR-1 to DR-6); probability 0 is no dropout, both engines serve it with the plain rows and the CPU and GPU references compute it as no dropout, and a seed or offset it names is gated as above and not read (DR-9); padded and packed (ragged) graphs, where the mask follows SEM-015's counter layout (GQA-packed dK/dV objects are dense only); with a bottom-right causal mask (MW-11) | probability outside [0, 1) (DR-2); a device INT32 seed or offset, which the kernels would read 8 bytes of, as the forward engine declines it (DR-4); a dropout mask, scale or inverse-scale tensor (DR-7) [dropout] |
| Stats | the f32 `[B, H, Sq, 1]` stats tensor through its actual strides; padded dense strides are served (SS-1), which AOTriton's dense stats are not; ragged stats packed (H, T) or (T, H) with its own offset when Q is ragged (SS-4, SS-5) | alignment below 16 bytes (SS-3), stricter than the forward's f32 check, so a graph the forward serves with a 4 or 8 byte stats alignment declines [operand]; a negative stride or overlapping elements, or a head's rows beyond 32-bit byte offsets (SS-1) [layout]; ragged stats beside a dense Q or the reverse (SS-4) [varlen]; ragged strides that are neither packed form (SS-5) [layout] |
| Scale | `attn_scale_value` or a pass-by-value scale tensor, zero and negative included (SC-1, SC-4) | a device scale tensor (SC-2); both forms (SC-3); a non-finite value or one above 2^20 (SC-5) [scale] |
| Sink and dSink | on either engine: a sink in the I/O dtype (f16 or bf16 with a dSink), rank 1 `[Hq]` or rank 4 `[1, Hq, 1, 1]`, a device operand with unit head stride and 16-byte alignment (SK-1, SK-2). A sink alone, of any dtype the frontend allows (FLOAT, or the I/O dtype), on an f32 graph too, needs no kernel: the caller's LSE already holds it (dQ, dK and dV depend on the sink only through that LSE), so the merged kernel, which reads the caller's LSE and recomputes Delta from O and dO, and the split engine's plain prep rows serve the graph unchanged, the sink tensor never read. With a dSink of the sink's shape and dtype (SK-3), on the split engine only, the prep sink twin and the `dsink_reduce` kernel run, a second launch of the prep sink pack | a dSink on the merged engine (SK-0); a sink of neither FLOAT nor the I/O dtype, a FLOAT sink or any sink on an f32 graph with a dSink (SK-1); a sink or dSink that is virtual, pass-by-value, ragged, of another shape, strided or under-aligned (SK-2); a dSink of another dtype or dims than the sink (SK-3); a dSink without a sink (SK-4); a dSink with `head_dim_v` in (192, 224], where the twin has no row (SK-5) [sink] |
| rng_dump | none | a `rng_dump` tensor on either engine (RN-1): the kernels regenerate the Philox mask and write no dump [rng_dump] |
| Deterministic algorithm | `is_deterministic_algorithm` true or false on either engine (DE-1): every output has one writer and `dsink_reduce` sums in a fixed order, so the kernels are bitwise run-to-run | none |
| `max_total_seq_len_q` and `_kv` | accepted and ignored on either engine (MT-1): the packed buffers' token span, which the kernels do not need | none |
| Launch grid | x under 2^31 workgroups and under 2^32 work-items (workgroups times workgroup size, with batch folded onto x on the merged engine); y at most 65535 (including dBias reduce-planes and tail-zero planes); z (batch on the split engine) at most 65536 | an x extent past either bound; y above 65535 (including dBias reduce-planes and tail-zero planes); z above 65536 on the split engine |

Six accepted forms are ones cuDNN's backward node rejects: dropout with a bottom-right
causal mask (MW-11); bottom-right causal alignment or a window with `Sq > Skv` and no
`padding_mask` (the matcher has no rule against it); head dims that are not a multiple of
8 (DT-8); head dims above 256 up to 512 (cuDNN v1.24.0 rejects above 256 on SM9x);
`s_q = s_kv = 1` (the matcher has no rule against it); f32
data (DT-2, split engine; cuDNN documents its SDPA backward for FP16 and BF16 only, see
[KNOWN_DIVERGENCES.md](../../../projects/hipdnn/docs/KNOWN_DIVERGENCES.md#hipdnn-extensions)). The declines of ALiBi, a bias with a top-left causal or window
mask, bias or dBias with `padding_mask`, ragged bias or dBias, a dropout mask tensor, a
device scale tensor (SC-2) and a window with bottom-right alignment under `padding_mask`
(MW-13) are graphs cuDNN serves. cuDNN rejects a bottom-right causal mask with a bias, so
that decline is no gap. No other hipDNN engine serves SDPA backward on gfx950, gfx11 or gfx12
(asm_sdpa's backward builder is gfx942 only).

The engines differ on those head dims. The gfx950 split engine serves every head dim up to 512 (a dim that is not a multiple of 8 (4 for f32) only with a padded pitch, LY-3, DT-8). The merged engine serves Dqk = Dv at 64 to 256 in steps of 32, or both dims up to 32, and nothing above 256. The gfx11 split engine serves up to 256; at head dims 1 to 16 (Dqk and Dv each within 16) in 16-bit its small-Sq rows (`block_m=16` dQ, `block_q=16` dK/dV) are selected for `Sq <= 128`, where they run a backward graph faster than the policy-tile rows (time relative to the policy-tile rows, gfx1101 at 16 CUs: 0.16x up to Sq 16, 0.80x at 128, 1.09x at 256). The gfx12 split engine serves up to 512 (§9.4).

Dropout follows hipDNN's SDPA dropout contract, not cuDNN's random stream: the kernel
regenerates the mask with Philox from seed and offset, and the gradient is correct only when
the forward drew its mask under the same contract
([SEM-015](../../../projects/hipdnn/docs/SdpaSemanticsRegister.md#sem-015-dropout),
[KNOWN_DIVERGENCES.md](../../../projects/hipdnn/docs/KNOWN_DIVERGENCES.md#sdpa-dropout-random-stream)).
The host oracle checks the plane product's 64-bit arithmetic above 2^31 and 2^32; the kernels
are not exercised at that size.

### 9.2 f32 bias, unaligned bias pitch, separate V heads and row-broadcast bias

The split engine serves five graph families the merged engine declines, so a graph that
PyTorch's forward serves also trains. Each has its own rows; no input is converted.

| Graph | Split engine | Merged engine |
|---|---|---|
| f32 bias beside f16 or bf16 Q/K/V, f32 dBias (BI-2) | served, rows below | declines [attn_mask] |
| 16-bit bias whose row pitch is not a multiple of 16 bytes | served by dQ rows that read the bias directly | declines [bias] (BI-8) |
| `Hk != Hv`, `Hq` a multiple of both (SH-1), no bias, not fp32, not ragged | served by dK-only and dV-only dK/dV rows and a V-head dQ row | declines [shape] |
| Row-broadcast bias with a `Sq` that is not a multiple of the query tile, bf16 head dim 64 with dropout | served | the one bias object that keeps its pre-clamp bytes declines it; every other merged bias object serves it |
| A bias with dBias, with or without baked dropout, at head dim 160 (bf16, f16) or on the padded 32 tile (below head dim 32) | served | declines: merged holds no dB-storing row for these cells (merged has no f16 tile-160 row of any class, so f16 160 graphs go to split; bf16 160 and the padded 32 tile hold only `store_db=0` bias rows), so a graph that asks for dBias finds none |
| dBias whose stride is not a multiple of 16 bytes (BI-9) | declines [layout] | declines [layout] |

A graph the forward engines serve can still decline in the backward, deliberately and as cuDNN does:

- a head dim that is not a multiple of 8 at a compact pitch (LY-3; the forward pads it through `FlydslSdpaHeadPad.hpp`);
- `seq_len_q` and `seq_len_kv` without `padding_mask` (PV-2, SEM-008);
- `seq_len_kv` alone over a ragged Q (PV-2, SEM-028);
- a stats tensor that declares 4 or 8 bytes of alignment, which the forward accepts and the backward requires 16 (SS-3).

On gfx12-generic the forward runs and the split backward engine serves the graphs within the envelope of §9.4.

The gfx950 16-bit element-exact tail stores (`store_o_chunk_exact` and `store_run_exact` in `fmha_dualwave_gfx950.py`, emitted inline as MLIR) have no host model; the device Tail suite (`TestFlydslSdpaBwdTail.cpp`) verifies them.

**Rows and head dims.** The new rows are exact tiles on gfx950 and padded `g1` tiles on
gfx11-generic, for f16 and bf16, with and without baked dropout.

| | gfx950 | gfx11-generic |
|---|---|---|
| f32 bias and `Hk != Hv` (plain and causal) | head dims 64 and 128 only | head dims 1 to 128 |
| 16-bit bias, unaligned pitch | exact tiles at 64 and 128, otherwise the padded 256 and 512 tile rows, which do more work than an exact tile: 1 to 512 | every row reads the bias directly: 1 to 256 |

New table rows: gfx950 79 (dQ 16-bit direct 7, dQ f32 bias 16, dK/dV f32 bias 8, dK-only 16, dV-only 16, dQ V-head 16),
gfx11-generic 72 (the same without the 16-bit direct rows), and one V-head tail-zero object per arch
(`tailzero_hv`; its f16 and bf16 entries name the same bytes). The gfx950 tables hold 2,694 rows and ship 2,699 object files (5 tail-zero companions); the gfx11-generic tables hold 525 rows and ship 533 (8 companions).

A graph at other head dims is declined by the ingestor, with a coverage line in the engine's log. Head dims
outside the rows above, with an f32 bias or `Hk != Hv`, are graphs the forward serves and the backward does not
(gfx950 outside 64 and 128; gfx11-generic and gfx12-generic above 128).

**Bias staging rule.** A dQ row's `bias_stage_resolved` is `lds` (the bias is staged through LDS), `direct` (the bias is
read from memory and a staged row serves the same graphs), `direct_only` (read directly, no staged row exists) or `na`.
A bias inside the staging contract (16-byte base, strides multiples of 16 bytes, last row padded to a whole 16-byte
chunk) goes to an `lds` row; a bias outside it goes to a `direct` row. Where no staged row exists (the 256 and 512 tiles,
an f32 bias, fp32 data) the `direct_only` row serves any bias. An aligned bias thus never lands on a direct row
that has a staged alternative.

**Own symbols and packs.** Rows with separate V heads take `num_head_v`, so they are separate kernels
(`fmha_bwd_dq_u2_gfx950_kernel`, `fmha_bwd_dkdv_u2_gfx950_kernel`; gfx11 likewise) in their own packs: the dK-only/dV-only
dK/dV pair launches through `<arch>.u2.kdp.json` (dispatch `dkdv_u2`), and the V-head dQ row with the V-head tail-zero
object through `<arch>.dq_u2.kdp.json` (dispatch `dq_u2`). f32-bias rows keep the existing kernel signatures and packs.

**Merged versus split.** Split outranks merged by default. The backend orders applicable engines by engine id, and the
split engine's id sorts first. Merged admits a subset of split's graphs, so it runs by default only when split declines
(workspace or tail-zero proof) and otherwise only when selected explicitly. The order rests on the id hash; renaming an
engine reopens it.

**Known costs.** The new rows are inside the nondeterminism policy (REGEN.md): the gfx950 V-head rows in its list are `dual_object` and
ship their pins. Some regenerated gfx950 rows have lower occupancy or more spills than before the tail-store and complexity-budget changes; the cost is accepted and has no correctness effect. Residual resource cells, none with a correctness effect:

| Arch | Rows | Cost |
|---|---|---|
| gfx950 | dQ f32 bias, dropout, dB stored (f16 d64) | 7 SGPR spills against 6 for its twin |
| gfx950 | dK/dV f32 bias, bf16 d64, dropout | 4 more VGPRs than its twin |
| gfx11-generic | dK-only and dV-only rows | SGPR spills to VGPR lanes (48 to 134) against none for the shared-head twin; no scratch; highest on baked-dropout rows |
| gfx11-generic | dK/dV f32 bias, f16 d128 and bf16 d128 | 6 and 2 VGPR spills (twin 4 and 0) |
| gfx11-generic | dQ f32 bias, bf16 d128, dropout | 1 more SGPR spill than its twin |

### 9.3 Known issues

- **gfx11-generic is verified on device on gfx1101 (V710) and gfx1100.** On gfx1100 the
  provider's device tests, the split engine's reference integration entry and its quick external
  entry ran, the last two with inputs filled on the host. The other members it ships to (gfx1102,
  gfx1103, gfx1150 to gfx1153) run the same object and have no device run of their own.
- **Padded graphs.** With `padding_mask`, a launch after the gradient launches zeroes the
  dense dQ rows at or past `seq_len_q` and the dense dK/dV rows at or past `seq_len_kv`, on
  gfx950, gfx942, gfx90a, gfx11-generic and gfx12-generic, as the references and cuDNN define them. A ragged output is not
  written past a length: that storage belongs to a gap or to the next sequence, and gap rows
  are not iterated. The `*_padneq_*` bundles run in both engine lanes; `padneq_nomask`,
  `padneq_causal_tl` and `padneq_causal_br` carry claims, and `padneq_dbias_batch` and
  `padneq_window_br` decline by rule (PV-10, MW-13).
- **gfx90a f16 subnormal operands.** The gfx90a MFMA flushes fp16 subnormal operands (below 2^-14).
  Where the softmax probabilities fall below that (the plain `x06` bundle case, Sq 64 x Skv 65536,
  P about 1.5e-5) dV is 0 against a reference of about 4e-2, as in AOTriton. The in-tree device
  harness compares f16 graphs on gfx90a against a flush-aware reference (`usesFlushAwareReference`);
  the bundle lane has none, so that one case is skipped on gfx90a by the split engine's static test
  config and carries no claim there. Scaling P into the normal range for the dV GEMM would remove it.
- **Support claims on CDNA.** The split engine carries gfx942 and gfx90a claims over the SdpaBackward bundle graphs; the merged engine
  has no CDNA content and no CDNA claims.

### 9.4 gfx12-generic

The split engine ships for gfx12-generic (RDNA4: gfx1200, gfx1201) from the same RDNA kernels and table grammar as gfx11-generic. The 669 pins are 666 rows (prep 42, dK/dV 328, dQ 296) and 3 standalone dBias reduce objects; the dQ manifest also lists 5 unpinned tail-zero entries (3 `tailzero`, 2 `tailzero_hv` naming one object), 8 companions in all. 72 of the rows are exact (`padded=0`) twins of the 16-bit, no-dropout dK/dV and dQ base rows at head dims 48, 64, 80, 96, 128 and 256: a graph with `hd == rung` takes the exact row, which ranks above the padded rows of its rung. The schedules are tuned on gfx1201 (`POLICY_GFX12` in `fmha_tuning_bwd_dkdv_gfx11.py` and `fmha_tuning_bwd_dq_gfx11.py`, and the spelled knobs of the reference keys). The verdict table is `tests/data/sdpa_bwd_gfx12_verdicts.csv`.

| | gfx11-generic | gfx12-generic |
|---|---|---|
| 16-bit head dims | up to 256 | up to 512: prep and dK/dV rungs 320, 384, 448 and 512 beyond 256; dQ rungs 384 and 512 only |
| fp32 head dims | up to 256 | up to 512: one 512 rung beyond 256 |
| Split K/V head rows (U6) | head dims 1 to 128 | head dims 1 to 128; no variants above 128 |
| f32 bias beside 16-bit Q/K/V (BI-2) | head dims 1 to 128 | head dims 1 to 128; none above 128 |

A graph takes the smallest rung each kernel has, so head dim 300 runs dK/dV at 320 and dQ at 384, and head dim 448 runs dK/dV at 448 and dQ at 512. Above 512 the matcher declines (DT-4). The bias, dropout, `padding_mask`, ragged and tail-zero behaviour is gfx11-generic's. The tail-zero objects are scan-only, as on gfx11-generic.

Both members are verified on device. The split engine carries support claims for gfx1201 over every SdpaBackward bundle tier (4,786 cases) and for gfx1200 over the quick, standard and comprehensive tiers and part of the full tier (2,166 cases); the in-tree device suites, every shipped object (`Full/`) and the integration lane pass on both. AOTriton runs gfx1200 as experimental, so gfx1200 is verified for correctness only; the performance tuning is measured on gfx1201.

## 10. SDPA forward on gfx1250

The AOTriton-derived dense engine uses Triton 3.9.0 to generate prebuilt
objects. The concrete gfx1250 FlyDSL payloads use the pinned FlyDSL 0.6.0
distribution. They are not `gfx12-generic` payloads and are not used on
`gfx1250-strict`.

| Engine | Objects | Algorithm |
|---|---:|---|
| `hipkernel:aotriton_sdpa_gfx1250` | 241 | Vendored AOTriton gfx1250 Triton forward, retaining the upstream tile LUT and causal persistence |
| `hipkernel:flydsl_sdpa_gfx1250` | 244 | gfx1250 16x16x32 BF16/FP16 WMMA, online softmax; FLOAT VALU and exact FP32 WMMA routes |
| `hipkernel:flydsl_sdpa_gfx1250_prefill` | 76 | AITER m32x8 TDM/WMMA, eight wave32 waves per workgroup |
| `hipkernel:flydsl_sdpa_rdna_decode` | 2 | Concrete split-KV for dense, unmasked BF16 Q1 with equal D128/D256, baked scale and no Stats |
| Head-padding helper | 1 | 16-bit-unit copies, also preserving FLOAT bit patterns |
| RNG-dump helper | 1 | Philox4x32-10 keep-mask writer |

### 10.1 General engine

- BF16 and FP16 have runtime Q/K and V head-width buckets at 64, 128, 256
  and 512. Each pair of positive multiples of eight through 512 is served,
  including equal widths and V wider than Q/K. The shared head-pad wrapper
  serves original widths off eight. An absorbed-MLA tier supports runtime
  Q/K widths from 520 through 1024 (multiples of eight), with V/O fixed at
  512. Exact 576/512 and 1024/512 variants remain.
- FLOAT has independent runtime Q/K and V/O widths through 512. The 512
  bucket serves unmasked and banded attention without additive bias or
  dropout; bias and dropout remain limited to 256. FLOAT sinks are not covered.
- Query heads must divide into each of K's and V's head groups independently.
  GQA ratios need not tile a power of two; the AITER packing restrictions do
  not apply to this engine.
- Dense operands have logical `[B,H,S,D]` shape with independent physical
  batch/head/sequence strides and unit D stride. Padded sequences use the
  existing per-batch length contract; packed sequences use the shared ragged
  offset and used-length contract. Packed LSE follows the query offsets.
- Unmasked, top-left and bottom-right causal, and two-sided bands use the
  existing SDPA bound semantics. Additive bias is in FLOAT or the query dtype,
  with broadcasting, including expanded zero-stride axes, and independent
  key stride. Sink logits use the existing dtype and head-stride contract.
- The scale defaults to 1 and may be a baked value or host pass-by-value
  scalar, including zero, negative and subnormal values in the shared accepted
  range. Scores are scaled before the online maximum.
- LSE is natural-log FLOAT with its declared strides. Fully masked and padded
  rows produce O=0 and LSE=-inf. Dropout leaves LSE undropped and uses the
  existing Philox counter/word/threshold convention; the optional RNG dump
  contains the same keep bits.

Dropout objects cover widths through 256 without sinks. Packed+bias,
dropout+sinks and the other combinations the shared FlyDSL graph matcher
declines are not widened merely because individual features exist.
Schema-only caller paging, cumulative SDPA attributes, FP8, ALiBi, block
sparsity, custom dropout masks/scales, Max/Sum_exp and non-AUTO implementation
remain declined.

Buffer-relative K/V and FLOAT-Q offsets must fit signed 32-bit byte spans.
The gfx1250 query-tile bias objects advance the bias base in 64-bit
arithmetic and require only the tile-relative span to fit signed 32-bit
bytes. Older whole-plane bias objects retain their per-head span guard.
Descriptor span, alias and alignment checks do not validate the caller's
actual allocation size: the device-buffer API carries a pointer and UID,
not an allocation extent.

Device-backed Philox seed and offset pointers participate in alignment and
exact-base output-alias checks. Host pass-by-value storage is not treated as
device memory.

### 10.2 AITER-derived performance engine

The source is pinned to AITER
`88f8a553860199ee1194e6d92a5fb547417ab861`. The cohort has BF16/FP16
head pairs 64/64, 128/128, 192/128 and 256/256, GQA ratios 1/4/8, and plain
or masked variants. FLOAT-sink variants are catalogued at masked 128/128.
The Q tile is 256 packed rows, or 128 for V=256; every workgroup has 256
threads and reserves 320 KiB LDS.

The dense BHSD route for BF16/FP16 B=1, Hq=16, Hkv=4, D=256 and
equal Q/KV lengths 768–1024 in steps of 32 uses the same grid and TDM
pipeline. With a top-left causal mask, 16-byte tensor alignment, baked
scale 1/16, and no sink, each CTA has 32 query positions and shares a
64-key tile across the four query heads. Stats can be requested or omitted.
The complete prefix skips V masking; the diagonal uses one visibility
predicate per eight-row V fragment. Other graphs retain the generic
prefill variants.

It serves dense and compact packed sequences, unequal sequence lengths,
either diagonal and two-sided bounds. Q/K/V/O rows must preserve 16-byte
alignment; their core strides and sequence-local byte spans fit signed32.
LSE uses element-aligned declared strides, and a null LSE pointer suppresses
stores. Reverse Q-tile ordering is derived from explicit maximum length and
GQA arguments, not hidden GPU launch arguments.

V fragments outside the keys visible to this workgroup's valid queries are
zeroed before PV for both transports: P=0 alone cannot suppress NaN or
infinity. Geometrically keyless rows select O=0 explicitly, including
sink-denominator rows beside another query's visible non-finite values.

Bias, dropout, padded/used-length sequences, independent K/V head groups and
non-FLOAT sinks are declined by this engine. The general engine serves the
corresponding existing forward contract. The two algorithms are separate
engines, so selection and benchmarking compare real implementations rather
than a hidden algorithm switch.

The gfx1250 split backward FlyDSL pack, source-built FP32 backward, and
[AOTriton-derived dense backward engine](../README.md#aotriton-gfx1250-attention)
consume saved forward O and natural-log LSE on their applicable graphs.

### 10.3 Reproduction and publication

The manifests record the concrete target, compiler distribution hashes,
source pins and observed ROCm SDK version; [REGEN.md §6](REGEN.md#6-gfx1250-forward-and-its-helpers)
contains the FlyDSL commands. Descriptor and shard checks validate each
shipped concrete payload and its ordered argument layouts. The separate
AOTriton catalog's source note records its generation and `--check`
commands. Both use the `ingestor` remote. Until these artifact sets are
published there, regenerate them or use the local DVC cache; a remote
pull cannot obtain unpublished objects.

### 10.4 Initial bring-up verification

These results describe the earlier forward bring-up, not an inventory or
qualification count for the current 0.6.0 package. Native checks used the
staged build tree; production-catalog and engine-pinned bundle checks also
exercised the installed prefix:

- The 15 focused native cases cover graph/variant boundaries, both actual
  argument lists, padding/ragged/head-pad behavior, FLOAT and dropout,
  rejected device-state aliases, removed non-finite V values and keyless
  rows. Captured dropout replays exercise pass-by-value seed/offset staging,
  head-padding and the RNG-dump helper.
- The production-catalog census passes three cases over the installed
  objects. All 260 objects pass descriptor, ordered ABI, ELF target and
  packed-shard checks.
- The engine-pinned quick bundle run verifies 38 general-engine tests and
  28 prefill tests against the GPU reference, replaying each through a HIP
  graph with zero mismatches. The respective 22 and 32 skips are schema-only
  features or the performance engine's documented subset, not verified
  device executions.
- The generator suite passes 1,521 tests, with seven skipped; the two new
  production translation units pass scoped clang-tidy 20 checks. Existing
  gfx950 manifests validate 3,139 descriptors without regenerating those
  artifacts; no gfx950 GPU run is implied.
- The functional provider unit run passes 3,357 cases, with 562 skipped for
  unavailable devices or unshipped operations. The four gfx1250 standard and
  graph-capture CTest lanes pass. The provider-wide standard selection is
  not green in this single-arch build: other-architecture engine lanes fail
  startup because their engines are absent. Those failures are not disabled
  or counted as gfx1250 coverage.

The removed-value GPU reproduction failed before its repair (an invisible
NaN key produced 256 non-finite output elements) and returns the expected
finite output afterward. The device-state alias regression likewise fails
before the launch-input check and passes afterward.

Existing bundle support sidecars are intentionally not widened for this
local-only artifact set. The native/census cases assert the new contract,
and the engine-pinned bundle runner reports verified but unclaimed support.
Publication and claim promotion remain separate from local implementation.

### 10.5 Initial performance characterization

One installed FP16 BSHD causal case, B=1, Hq=Hkv=8, Sq=Skv=8192 and
D=128, was timed with 30 warmups and 20 device-only samples, without tuning:

| Engine | Robust time |
|---|---:|
| General gfx1250 | 0.3204 ms |
| AITER-derived prefill | 0.7605 ms |

The general engine is faster on this case. This is not a multi-shape tuning
result and does not justify globally preferring either algorithm. Keep the
engines separate and measure the relevant workload when selecting one.

### 10.6 Hosted AOTriton comparison

The hosted engine takes the dense, no-bias, no-dropout functional from
AOTriton revision `a363e56bfbb1`, independently of the FlyDSL variants. It
accepts dense strided operands with contiguous D, independent Q/K and V
widths through 256, and natural-log FP32 LSE with independent strides.
K and V share a head mapping. Noncausal, top-left causal and bottom-right
causal are supported; wider band/bias, padding/ragged forms and dropout
remain the FlyDSL companion's cases. The baseline causal schedule clears its
persistent tile counter on the caller's stream; the static schedule has no
counter. Both scratch pointers have zero allocation requirements and bind
null. The native launch supplies each Triton object's dynamic LDS allocation.

Before the four-wave tuning, the aligned BF16/FP16 objects were compared with the
published [AOTriton 0.15b](https://github.com/ROCm/aotriton/releases/tag/0.15b)
gfx1250 images. The reference was forced to its Triton backend. Sixteen
shape/dtype cases covered short and long self-attention, rectangular
top-left causal attention, grouped heads (including ratio three), and
single-query MQA. Inputs and scale matched, outputs and LSE were compared
with an FP32 oracle, and both sides used preallocated outputs. Same-stream
HIP graph replay times were interleaved over seven samples of 100 executions,
with a duplicate reference control.

The hosted/reference time ratio ranged from 0.940 to 1.003, geometric mean
0.973. The duplicate reference control varied by as much as 1.06% across the
cases. For example, FP16 BSHD causal `[B=1,H=8,S=8192,D=128]` measured
907.7 µs hosted versus 924.1 µs reference. This establishes device performance
parity or better for this measured aligned cohort, not arbitrary shapes,
FP32, unaligned layouts, host overhead or whole-model performance.

The companion's additional device cases cover runtime absorbed MLA at
Q/K 520/640/1016 with V 512, expanded zero-stride bias in both precisions,
and unequal FLOAT widths with masks, bias and dropout. The hosted frontend
cases exercise both causal diagonals with unequal lengths, strided LSE,
head-width asymmetry and keys outside the visible window.

With the four-wave variants installed, 25 focused native tests and seven
engine-pinned frontend cases passed. The hosted AOTriton quick bundle lane
verified 32 cases against the GPU reference and replayed all 32 without
mismatch; the remaining 28 cases skipped.

### 10.7 Four-wave schedules for dense forward

The CDNA5 ISA manual (§7.12) documents the native FP16/BF16
`16×16×32` WMMA. Disassembly confirmed the eight-wave objects were already
using it. The tuned objects keep that instruction, use four wave32 waves and
64-key tiles to reduce K/V loop trips, and remove causal queue atomics and
the counter clear by using a static grid. The larger tiles trade iterations
for registers: the FP16 D=128 top-left object went from 256 to 440 VGPRs
per wave with the same 16 KiB LDS. All ten new objects have zero spills.

The four-wave objects take precedence only for vector-aligned exact
FP16/BF16 heads: 32×64 tiles for either causal diagonal at D=64 with both
lengths at most 256, and 64×64 tiles for D=128 with both lengths in
[1024, 8192] (unmasked or either causal diagonal). All 241 previous objects
are byte-identical and remain available. A frontend trace confirmed the
128-thread static dispatch for exact D=128 and the 256-thread persistent
dispatches for the padded-width fallback cases.

On gfx1250, seven interleaved samples of 32 HIP graph executions compared
each tuned object with the previous hosted object and a duplicate baseline.
Persistent baseline timing includes its counter clear. Across 42 measured
shape/dtype pairs in the selected windows (30 from a second shape set), the
tuned/baseline time ratio was 0.324–0.862, geometric mean 0.569. Duplicate
baseline medians differed by at most 0.73%, and the largest IQR/median was
2.8%. Representative FP16 BSHD results:

| B, Hq/Hkv, Sq/Sk, D, mask | Baseline (µs) | Four-wave (µs) |
|---|---:|---:|
| 1, 8/8, 128/128, 64, top-left | 9.90 | 5.30 |
| 1, 8/8, 2048/2048, 128, none | 152.77 | 52.80 |
| 1, 8/8, 8192/8192, 128, top-left | 907.38 | 504.03 |

The timing compares device work, not model throughput or the FlyDSL
engines. Timing candidates matched baseline O/LSE over the full outputs
after the baseline was spot-checked against an FP32 reference.

### 10.8 Forward/backward pairs on gfx1250

Forward acceptance alone is not a training support claim. A training case
requires a backward plan for the same dtype, dimensions, head mapping, bias,
mask, and saved forward state.

The concrete split catalog has 36 prep, 302 dK/dV and 284 dQ rows. Its
base padded ladder serves widths through 256 and resumes at widths above 384
through 512, subject to layout and feature checks. The 512 bucket has no
bias or dropout; widths 257–384 are not a complete split plan. The
gfx12-generic 320/384/448 rungs are not fallbacks for this engine on gfx1250.
Some guarded schedules specialize unequal widths or exact geometries within
those bounds. Check other enabled backward engines separately rather than
inferring their coverage from this catalog.

| Graph family | Forward | Backward and paired status |
|---|---|---|
| Dense FP16/BF16 with shared K/V head mapping, no bias | General FlyDSL or hosted AOTriton, within their forward limits | Split FlyDSL or hosted AOTriton where the backward matcher also accepts the graph. Hosted backward requires FP32 natural-log Stats and declines dropout, varlen, and finite windows. |
| FP16/BF16 with independent K/V head counts | General FlyDSL | Concrete gfx1250 split rows cover dense, bias-free graphs when Hq is divisible by both Hk and Hv and both head widths fit the 64/128 tile bands. Separate dK and dV launches use their own head counts. Ragged or biased independent K/V graphs and widths outside the catalog remain declined; hosted backward requires shared mapping. |
| FP16/BF16 with FP32 additive bias | General FlyDSL | Concrete gfx1250 split rows cover dense unmasked graphs with shared K/V mapping and head widths in the 64/128 tile bands. They load FP32 bias directly and can reduce broadcast FP32 dBias when the output stride and scratch fit. Masked, padded, ragged, or independent-K/V combinations are not covered. Hosted backward declines bias. |
| FP32 backward with independent K/V grouping or supported bias | Use a matching FP32 forward plan and save Stats | The source-built grouped backward engine covers compatible FP32 graphs; it is not a fallback for FP16/BF16 operands. |
| Native paged forward | BF16/FP16, equal Q/K/V widths of 64, 128 or 256, at most 64 queries; requires both INT32 K/V page tables and both device length tensors | Forward-only in the native split-KV engine; larger query tiles, other head widths and paged training remain unsupported. |
