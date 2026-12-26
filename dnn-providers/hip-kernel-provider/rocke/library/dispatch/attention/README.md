# Attention dispatch

Registration procedure and shared registry mechanics live in
[`../AGENTS.md`](../AGENTS.md). This page only covers what is attention-specific:
route versus execution, how the tuning knob space is built, capability versus
support, and the production boundary.

This package selects attention implementations and exposes a uniform execution
contract for benchmarks and graph integrations. It deliberately separates:

1. **Routing** — choose the production attention path or specialized family.
2. **Execution** — enumerate concrete kernels that can be built and launched.

Keeping those concerns separate lets production retain its established 2D/3D
path policy while tuning and benchmarking use fully specified kernels.

## Request flow

All entry points consume `AttentionRequest` from `common.py`.

```text
AttentionRequest
    │
    ├─ candidate.admits(request)
    │    ├─ Capability.check(request)
    │    │    declarative arch, dtype, shape and feature coverage
    │    └─ residual support callback
    │         cohort, selector and cross-field checks
    │
    ├─ candidate.select_spec(request)
    │    routing label or concrete executable spec
    │
    └─ DispatchResult
         build()
         bind_torch(tensors)
         grid / block / signature / kernel_id
```

Call `candidate.admits(request)`, not the private `_supports` callback.
`admits` always applies both the declared `Capability` and the residual support
predicate.

## Two registries

### `ATTENTION_ROUTE_REGISTRY`

Used by `dispatch_attention`. It contains:

- generic `attention_unified_2d` and `attention_unified_3d` path labels;
- specialized production routing records;
- explicit opt-in candidates so exact `algorithm` / `spec_id` pins remain
  replayable.

The generic unified candidates are intentionally **routing-only**. Their specs
identify a path, head size, and block size, but do not own concrete CTA
geometry. They therefore do not provide build or Torch-binding callbacks.

`ATTENTION_REGISTRY` remains a compatibility alias for this registry.

### `ATTENTION_EXECUTION_REGISTRY`

Used by `registered_attention_combos` and `dispatch_attention_all`. Registration
requires every candidate to provide:

- concrete `select_spec`;
- `build`;
- `signature`;
- `grid`;
- `block`;
- `bind_torch`.

Routing-only path labels are absent. Dense gfx942/gfx950, RDNA (gfx11/gfx12)
and gfx1250 WMMA, and explicit unified-tuning candidates are executable.

```python
from dispatch.attention import AttentionRequest, dispatch_attention_all

request = AttentionRequest(
    batch=1,
    nhead_q=32,
    nhead_k=8,
    seqlen_q=1024,
    seqlen_k=1024,
    hdim_q=128,
    hdim_v=128,
    arch="gfx950",
    dtype="bf16",
    mask_type=1,
)

for result in dispatch_attention_all(request):
    kernel_ir = result.build()
    binding = result.bind_torch(
        {"q": q, "k": k, "v": v, "out": out, **paged_metadata}
    )
    binding.launch(stream=stream)
```

Each executable candidate expands into many concrete specs through its
`sweep_space` / `sample_space`; how that space is built is the next section.
Production `algorithm="auto"` selection never sees the opt-in candidates, with
one exception: on gfx942 and gfx950 an unpinned request that declares
dense tensors (`layout="dense"`) and has more than one query row is
pinned to the arch's dense kernel at its default spec (the gfx950 body --
grid, persistent, or persistent with wide DMA -- comes from
`gfx950_dense.dense_auto_order`). A single-row `layout="dense"` request goes
to `attention_strided_decode`, which reads K/V as a strided view
and takes the dense tensor ABI (`q`/`k`/`v`/`out`, BSHD or BHSD). A `layout="paged"`
request with more than one query row takes the first dense body of the same
order that admits it (on gfx950 the grid: the persistent bodies have no varlen
path, and every dispatched paged spec is varlen), else the unified route,
as does an unspecified layout. The unified candidates refuse a paged request
whose mask their kernels would compute differently from the one requested
(`unified_band_refusal`), on every arch and when pinned too, so such a request
raises `ValueError` instead of falling back.

A `layout="ragged"` request for one packed sequence (`batch=1`) is routed the
same way, with the same selection a `layout="dense"` request of that shape gets.
Its tensors are the packed ones: `q`/`out` `[seqlen_q, Hq, D]`, `k`/`v`
`[seqlen_k, Hkv, D]`, and int32 `cu_seqlens_q` / `cu_seqlens_k` of `[0, seqlen]`.
`bind_torch` checks them (once, at bind time, so a launch in a captured graph
reads no host values), drops the `cu_seqlens`, and gives the kernel the
`[1, S, H, D]` views of the same storage, so `out` is written in place. The
dense candidates refuse the other ragged requests with the reason in the
request's own terms, on a pinned request and on an unpinned one (the unpinned
`dispatch_attention` raises with the candidates' reasons): several sequences
(`batch > 1`), an LSE output, an additive bias and fp8 K/V, tagged
`NOT_YET_IMPLEMENTED` because they are gaps in this binding's wiring, not
kernel limits (gfx950's dense kernel has a varlen body and gfx942's has none
yet, and the request wires neither; wiring them belongs with the dense varlen
work); a single query row, also `NOT_YET_IMPLEMENTED` (the strided decode
kernel reads K/V as a strided view, which the packed row view would be, but the
binding does not route a packed row to it; decode routing above is for
`layout="dense"` only); and `seqused_q`. The unpinned `dispatch_attention`
raises the dense reasons only after the registry has found no candidate for the
request either, so a non-dense candidate that serves a ragged request is never
shadowed.

The dense kernels take the Q/K/V/O strides at launch
([launch-time strides](../../../platform/dsl_docs/instances/attention.md#launch-time-strides)
owns the contract and the admission rules). The request carries no stride field and
the pinned spec does not change. The binding (`bind_dense_attention_torch`) hands the
tensor views, in logical `[B, S, H, D]` order, to `run_attention_dense_torch`, which
launches the layouts `admit_dense_launch_strides` accepts and raises `ValueError` with
the decline reason for any other. A request with `use_attn_bias=True` needs packed
Q, K, V and O, and so does one with `use_fp8=True`.

On the dense kernels `use_fp8=True` selects an e4m3 K/V cache, not FP8 Q/O, in
the target's own dialect: OCP E4M3FN on gfx950, E4M3FNUZ on the gfx9_mfma
family (gfx942), because the `cvt_pk_f32_fp8` family decodes its operand per
the target's native encoding. `fp8_fnuz` declares which one the caller
quantised to, so a gfx942 fp8 caller must pass `fp8_fnuz=True` and a gfx950 one
must leave it false. A declaration that disagrees with the target is refused
rather than decoded with the wrong exponent bias. The refusal set the fp8 dense
bodies share is listed once in
[SUPPORT_MATRIX.md](../../../platform/python/rocke/instances/SUPPORT_MATRIX.md).
RDNA WMMA is OCP-only and is covered in its own section below.

## Tuning knob space

A swept configuration is built in four layers. A registered candidate fixes a
coarse geometry, `select_spec` fills in the problem, a walk over the arch's
knob axes varies the tuning fields, and a `waves_per_eu` loop runs inside each
knob set. That loop is the shared `KnobSpace` outer-knob hook: both attention
spaces derive from the shared `rocke.dispatch.tuning.WavesPerEuSpace`, which
names `waves_per_eu` as the outer knob and puts it in the id stem, and each
supplies its own WPE values (`waves.py`):

```text
candidate            one geometry variant, fixed at registration
 └─ base spec        select_spec(request): problem semantics + variant geometry
     └─ knob set     one walk step over the arch's KnobAxis list
         └─ WPE      waves_per_eu loop
             = one concrete spec: validated, never a duplicate, stable identity
```

The axes and production stacks are data in `axes.py`; `dense_rules.py` and
`unified_rules.py` state attention's legality rules as `KnobSpace`
subclasses (through `WavesPerEuSpace`); `candidate.py` turns a variant into a
registered candidate. The RDNA WMMA kernels have no occupancy loop:
`wmma_rules.py`'s `WmmaSpace` is a plain `KnobSpace`.
Walking, sampling, canonicalizing and naming are the shared
`rocke.dispatch.tuning` (platform `ARCHITECTURE.md` section 14). Geometry
catalogs live in the arch modules.

### Variants: what a candidate fixes

| Family | Registered candidates | Module | Fixed per candidate |
|---|---|---|---|
| Unified tiled tuning | `AttentionGeometryVariant` catalog: 109 on gfx950, 75 on gfx942 | `gfx{942,950}_unified.py` | path, codepath, builder, tile policy, warps, rows per warp, segments, compile backend |
| gfx950 dense | four `Gfx950DenseVariant`s under two algorithms: `attention_dense_grid` (grid, qbminor) and `attention_dense_persist` (persist, persist + wide DMA) | `gfx950_dense.py` | `persistent`, `wide_lds_dma`, and on qbminor `nonpersist_decode=qb_minor`; the tile is a knob |
| gfx942 dense | five candidates under `attention_dense`: `gfx942_dense`, `gfx942_dense_qbminor`, and the `*_aot` grids `gfx942_dense_persist_aot`, `gfx942_dense_btminor_aot`, `gfx942_dense_hqswz_aot` | `gfx942_dense.py` | `gfx942_dense`: nothing, persistence and the tile are knobs. The others each fix one grid the hipDNN kernel ingestor launches, with `kv_segments=1`, scoped out of its knob space. `gfx942_dense_qbminor`: non-persistent, `nonpersist_decode=qb_minor`; the tile is a knob. `gfx942_dense_persist_aot`: D128 persistent at 304 CTAs, an explicit (never `auto`) `persist_decode`; the other knobs are swept. `gfx942_dense_btminor_aot` / `gfx942_dense_hqswz_aot`: non-persistent at `bt_hkv_minor` / `hq_minor_swz`; default spec only |
| RDNA WMMA prefill / decode | two per RDNA arch, `attention_{arch}_wmma_prefill` under `wmma_fmha_fwd_v2` and `attention_{arch}_wmma_decode` under `wmma_fmha_decode` (see [RDNA WMMA](#rdna-wmma-inference-gfx11-and-gfx12)) | `gfx1151.py` | the kernel; every policy choice is a knob |

The gfx950 grid and persistent bodies are separate algorithms because they
serve different requests (only the grid body runs a moving bottom-right causal
diagonal), and wide DMA exists only on the persistent body. Wide DMA has no
ragged path, so where the 256×64 tile would be ragged its default starts at
128×64; it records `block_m` in every id so one id names one tile on every
problem.

A `layout="paged"` request reaches the non-persistent dense body on both arches
(`layout_paged`: the gfx950 grid variants and the gfx942 candidate) and builds a
varlen spec, one sequence included: the request's lengths are maxima, and only
the varlen body bounds each sequence by its runtime key count (`kv_lens`,
hipDNN's `seqused_k`). The persistent bodies have no varlen form, so a pinned
persistent candidate (`gfx950_dense_persist`, `gfx950_dense_persist_widedma`, the
gfx942 `persistent` knob) refuses paged requests. The single-sequence paged
bodies (grid and persistent) remain for an explicit kernel spec
(`run_attention_dense_torch`); they visit all `seqlen_kv` keys. A paged spec takes the same tile as a contiguous request where
its pages fit that tile (whole pages per KV tile, each wave's rows in one page),
else the default 256×64 tile. Binding sets `num_kv_blocks` (the cache extent, a
kernarg on the runtime-shape path) from `k.shape[0]`; `block_tables` and `kv_lens` come
in with the tensors. A cache past the i32 K/V buffer range (the unified
threshold, `kv_cache_needs_i64_addr`) also switches the spec to
`use_i64_kv_addr` there, keeping `tuning_id`. That lifts only the cache-pool
limit: a paged K/V is bounded by its cache, not by its logical extent, but the
request's Q extent must still stay below 2 GiB (below).

`q`/`out` may be packed `[total_q, Hq, D]` with `cu_seqlens_q`, as for the
unified path. Top-left takes any per-sequence query and KV lengths (each
sequence's diagonal starts at its first key). Plain causal at bottom-right
alignment (`mask_type` 2, or `diagonal_alignment` 1) needs `q_len <= kv_len`
(prefix caching, chunked prefill) on both arches, whose varlen bodies shift each
sequence's diagonal by its own `kv_len - q_len`;
dispatch keeps the shift even at equal maxima, since a sequence's own lengths
may still differ. That body anchors a window or lookahead top-left, so
bottom-right with either is declined even at equal maxima, one sequence
included. gfx942 serves bottom-right only
through `mask_type` 2 (its dense candidate refuses cross-length `mask_type` 0
requests). For one sequence `cu_seqlens_q` is optional, and `[1, Sq, Hq, D]` is
accepted as well; the binding then builds `cu_seqlens_q`. Selection checks the Q extent from the spec maxima (`batch` × the longest
length), since the request carries no packed size, so a batch with one long
sequence can be refused although its packed Q is small.

As for the unified path, the structural checks always run, and
`unsafe_skip_paged_value_validation=True` skips only the runner's synchronized
value checks. It is only for trusted callers that guarantee the dense kernel's
contract themselves: block ids in `[0, num_kv_blocks)` over each sequence's
first `ceil(kv_len / block_size)` table columns, and `cu_seqlens_q` spanning the
packed Q in order with `q_len <= seqlen_q` and `kv_len <= seqlen_kv` per sequence
(bottom-right also `q_len <= kv_len`). An explicit single-sequence spec needs
`kv_lens[0] == seqlen_kv` instead (that body does not mask keys past `kv_lens`). The cohort is the kernel's own
`supports_attention_dense`.

Unified variant names are `attention_{arch}_u{path}_{variant_id}`, for example
`attention_gfx950_u2d_narrow_nw1_mw16_t1xb_llvm` (the `spec_id` drops the
`attention_` prefix). A codepath also fixes base knobs through
`_CODEPATH_KNOBS`; `transposed32`, for instance, always sets `use_mfma_32x32`
and `use_transposed_qk_32x32`. The gfx942 `gfx942_4warp_gqa` builder reads no
tuning knobs, so its variant has no axes.

The base spec is what the candidate would launch unswept, and what
`tuning_id="auto"` selects. Unified tuning candidates build it with
`tuning_specs.py` from the request and the variant. Dense candidates build it
in the arch module's base-spec factory from the request and the variant's geometry;
`candidate.make_dense_candidate` wraps it in an `AttentionTuningSpec` with
`path="dense"`, so dense and unified specs carry the same `tuning_id`, build,
cache key and launch methods.

### Axes: the knob space as data

`KnobAxis(name, choices, enabler)` is one tuning decision. Each choice is a
tuple of `(field, value)` pairs, and `choices[0]` is always `()`, meaning
"leave the base value". Axes are built with a few helpers:

- `_flag(name)`: off or on.
- `_values(name, default, values)`: every value except the default.
- `_gated(gate, {sub: values})`: gate off, or on with every sub-knob
  combination. Sub-knobs are read only while the gate is on, so they never
  vary while it is off.
- `_choices_axis(name, values)`: every value, the base's included, for axes
  whose base comes from the request or a policy (dense geometry).

Every knob is its own axis, on dense as on unified. Knobs the kernel refuses
to combine (for example gfx950 IGLP with the manual PV fence) are separate
axes, and the kernel's validator prunes the illegal combinations.

`_AXES[(arch, path)]` holds the list for `2d`, `3d` and `dense` on each CDNA
arch, and for `wmma` (prefill) and `wmma_decode` on each RDNA arch.
The unified test `test_every_kernel_tuning_field_is_swept` and the dense
field-classification tests fail when a kernel spec gains a field that no axis
or exemption covers.

Order matters. Axes run prerequisites-first, so any "X requires Y" relation
points at an earlier axis. **Enabler** axes lead the list: they are knobs that
can turn an otherwise illegal setting legal. Examples are the gfx950 2D
LDS-saving knobs, gfx942 direct-Q plus conflict-free V store (needed by
`num_warps=8, block_m_per_warp=32`), and the gfx942 dense conflict-free V and
K pads (which let an over-budget tile fit).

Some knobs are held out:

- `KNOWN_WRONG_KNOBS` produced wrong output in a reference sweep and are never
  offered.
- `DEAD_END_KNOBS` are correct but documented as slower. The unified
  production stacks leave them off; the full level still samples them.
- `DENSE_UNTUNABLE_KNOBS` accept a single value (`lds_num_buffers`) or are
  never read by that arch's body (gfx942 `lazy_rescale`).

### Validity and pruning

A walk asks `is_valid(knobs)` for each prefix, with undecided axes at their
base values. The checks run in this order:

- **Unified:** `_policy_conflict` rejects knobs that only exist on another
  codepath (softmax interleave off the transposed body, `sched_barrier` off
  the 16x16 loop), because they would re-emit the same IR under a new name.
  Then `tuning_specs.py` builds the kernel spec, so the spec's `__post_init__`
  and the kernel's `supports_tiled_*` run. On gfx950 2D, `UnifiedSpace.validate`
  then checks what that validator does not model: the LDS footprint
  (`_gfx950_2d_lds_bytes`, the pool the LLVM lowering packs) against the
  arch's LDS capacity. Over-budget specs fail codegen on gfx950. A padded K
  slot that holds Q is not this check's: the kernel spec's `__post_init__`
  refuses it (such specs mismatched the reference on gfx950).
- **Dense:** `DenseSpace` (through `KnobSpace.canonicalize`) applies the
  knobs to the base spec, so the dataclass validators run. It drops any
  setting that would compile to the same IR as another under a new symbol:
  - a choice equal to the base value;
  - a changed `num_persistent` on a non-persistent spec;
  - an explicit value equal to what its `resolved_*` policy picks;
  - the persistent-only knobs on a non-persistent spec, and `interleave` off
    the causal `qb_major` decode;
  - the arch's own rules in `_DENSE_ARCH[arch].inert`, such as a gfx950 fence
    mask while the fence is off or a gfx942 V pad without the conflict-free V
    store.

  Finally the kernel's `supports_attention_dense` runs.

Because every relation points at an earlier axis, a failing prefix cannot be
repaired later and its whole subtree is skipped. The one exception: while
enabler axes are undecided, an invalid prefix is kept.

### Canonicalization: one kernel, one id

The walk prunes; canonicalization normalizes. Every spec a candidate hands out
-- swept, sampled, pinned by knobs, or found by id -- is made by one function
`KnobSpace.canonicalize` (through `DenseSpace` or `UnifiedSpace`), from the
knob dict (`waves_per_eu` included):

- **converted** first to the type the knob's axis declares (the WPE to the
  type of its values): `True` and `1`, or `2` and `2.0`, hash alike, so they
  must name one configuration; a value with no lossless conversion is refused;
- **dropped**, because the result compiles to the kernel without them: values
  equal to the default spec (or to the codepath's fixed value); on dense,
  restated policies and the inert rules above; on unified, knobs only another
  codepath emits, gated sub-knobs whose gate is off, and on gfx950 2D a KQ LDS
  pad the kernel lays out as no pad (native-FP8 K, misaligned slabs, zero
  width, or more than one K buffer);
- **refused**, with the reason: `KNOWN_WRONG_KNOBS`, fields no axis of that
  variant sets (problem fields, variant geometry, untunable knobs, knobs out
  of scope for the problem), changing a knob the codepath fixes, whatever the
  kernel spec or validator rejects (a gfx950 padded K slot that holds Q among
  them), and on gfx950 2D a spec over the LDS budget.

What remains is the canonical knob dict the spec carries as `knobs`, and the
input to its `tuning_id`.

One more filter applies to dense before walking. `_DENSE_ARCH[arch].scope`
drops axes the base spec's problem or variant never reads, such as K/V row pads
at head size 64.

### Walks: production, full, sample

| Level | Unified tuning | Dense |
|---|---|---|
| `production` | Hand-curated `_PRODUCTION_STACKS` per (arch, codepath), on top of the codepath base knobs, plus two gfx950 micro-axes (padded K on the `ksb_qdreg` stack, softmax interleave on three transposed stacks). WPE {policy, 2, 4} for 2D, {policy, 1–4} for 3D. | The base spec, then each applicable axis choice on its own (`_one_knob_at_a_time`). WPE {policy, 2, 4}. |
| `full` | `_iter_knob_sets`: depth-first product of every axis. WPE {policy, 1–4}. | The same depth-first walk. WPE {policy, 1–4}. |
| `full` + `tuning_sample=n` | `_random_knob_set`: one random walk down the pruned tree per draw, uniform at each axis, seeded by `"{seed}:{candidate}"`; `n` distinct specs, stopping after `20n` draws. | The same sampler. |

The full product runs to millions of specs per shape on the transposed unified
paths and on dense, which is why `full` is normally sampled. The streams are
lazy, so a walk is never materialized unless the caller asks for it.

The level reaches the candidates through `configure_sweep(level,
tuning_sample)`. It sets a context variable that `sweep_space` reads, and
returns the sample count, which is always 0 at `production`; a negative
`tuning_sample` is refused.
`CandidateRegistry.iter_combos` calls `sample_space(req, n, seed)` when that
count is positive and `sweep_space(req)` otherwise.

Selection pins a spec the same way for dense and unified:

- `algorithm` (`attention_dense` on gfx942, `attention_dense_grid` or
  `attention_dense_persist` on gfx950, `unified_tuning`) plus `spec_id` pin a
  candidate. An opt-in candidate admits a request only when both name it (its
  refusal names both), so an unpinned request always routes to the unified
  path.
- `tuning_knobs`, when set, is canonicalized directly into the spec:
  constant time, no walk. With a non-`auto` `tuning_id` it must
  reproduce that id, or the candidate refuses the request.
- A bare `tuning_id` is looked up in the production set only; a full-space
  (sampled) id must be pinned with its knobs. Ids match on `config_key`, not
  the display stem. A pin that no longer resolves raises `PinRefused` with the
  reason; nothing falls back. An id from
  another variant is rejected before the search.
- `tuning_id="auto"` selects the candidate's base spec.
- `emit_lse=True` asks for the optional FP32 LSE output (natural-log softmax
  normalizer). It is the `lse` request feature. These declare it:
  - the dense candidates;
  - the RDNA WMMA candidates;
  - `attention_unified_2d` and `attention_unified_3d`;
  - every unified tuning candidate (`*_u2d_*`, `*_u3d_*`) except the gfx942
    4-warp GQA one (`gfx942_u2d_gfx942_4warp_nw1_mw32_t64_llvm`).

  The d256 decode, strided decode and route-only `attention_gfx942_dense_pipe`
  / `attention_gfx950_d256` candidates do not. Each path's own support check
  (split-KV or tiled 2D) refuses LSE on arches other than gfx942/gfx950 and with
  sinks. The scalar fallback writes no LSE, so it refuses it. When the tiled 2D
  check declines an LSE request that `select_path()` sends to tiled 2D (gfx942
  D256 prefill at block size 32 exceeds its LDS budget),
  `attention_unified_3d` serves it with split-KV, as the runner's `auto` backend
  does (`select_auto_path`). An LSE request that cannot be served is refused
  instead of reaching a kernel without the output.

  To launch unified LSE through `bind_torch`, pin a tuning spec
  (`algorithm="unified_tuning"`, `spec_id="<arch>_u2d_..."` or `"<arch>_u3d_..."`).
  Like any unpinned unified request, the `attention_unified_2d` / `_3d` result
  routes but cannot be bound.

  `emit_lse` is a dense output field (`DENSE_OUTPUT_FIELDS`) and a unified
  semantic field (`_SEMANTIC_FIELDS`), so sweeps never vary it. It is kept out
  of the config defaults fingerprint, so a pin's `tuning_id` is the same with
  LSE on or off. With it off, every spec hash and tuning id is the one stored
  before the field existed.

  The caller passes the buffer to `bind_torch` as `tensors["lse"]`; the runner
  validates its shape, dtype, device and overlap. The unified layout is
  `[total_q, Hq, 1]`.
- `use_attn_bias=True` (fp32 `attn_bias_dtype` only) is served on gfx950 dense by
  the grid candidates alone (`gfx950_dense_grid` and `gfx950_dense_qbminor`, the
  one the hipDNN ingestor pins); the persistent ones do not
  declare `attn_bias`. It is a problem field (`DENSE_ARCH_PROBLEM_FIELDS`), so
  sweeps never vary it. gfx942 dense serves it through the tuned candidate
  (`gfx942_dense`) and the grid candidate the hipDNN ingestor pins
  (`gfx942_dense_qbminor`); the persistent `*_aot` grids do not declare
  `attn_bias`. The tuned candidate serves it on the default and the persistent
  grid alike: the factory never turns on the KV-segment split for a bias request, and the kernel refuses the K
  double-buffer / V register-prefetch pipeline. A bias request over equal lengths with
  a full or causal band, no sliding window and no sinks is built on a measured
  geometry (128-row query blocks on the non-persistent grid, a 32-key tile at D128 and
  a 64-key tile at D64), except fp16 at D64 under a causal band; the other bias
  requests keep the default one. gfx942's bias load width (`use_bias_x4`) is a
  problem field too: the kernel's policy resolves it (4-wide for every bias body), and
  no tuning id names it. The caller passes the `[B|1, Hq|1, Sq|1, Skv]` bias to
  `bind_torch` as `tensors["attn_bias"]`; the dense runner derives its strides
  (0 on a broadcast axis) and refuses a malformed one. One concept, one name per
  layer: hipDNN's `attn_mask` tensor is the request's `use_attn_bias` /
  `attn_bias_dtype` and the binding's `tensors["attn_bias"]` (also the candidate
  feature `attn_bias`), the runner's `additive_bias` argument and kernel params
  `additive_bias_*`, and the spec field `use_additive_bias`.

A candidate resolves a request once: `support` and `select_spec` share a
per-candidate cache, so a pin is not resolved twice.

The request carries no individual tuning fields: tile, persistence, wide DMA,
`interleave`, `num_persistent` and `waves_per_eu` are all spec fields, reached
through the knob dict. Callers use `attention_tuning_spec(req, spec_id,
tuning_id, knobs)` to replay a recorded configuration, or
`tuning_spec_with_knobs(req, spec_id, knobs)` to set knob values on the base
spec. Both go through dispatch.

### Identity and deduplication

Every tuning spec carries `variant_id`, its canonical `knobs`, and

```text
tuning_id  = "{variant_id}_wpe{N}@{config_key}"
config_key = hash(TUNING_ID_VERSION, ABI, arch, path, variant_id, knobs,
                  fingerprint(the variant's defaults))
```

`config_key` hashes that explicit list rather than the spec's dataclass
fields, so it is the same on every problem the variant admits. The defaults
fingerprint covers every declared default of the kernel spec, so adding a
defaulted field or changing a default changes every id of that variant: a
stored pin is then refused instead of silently building a different kernel,
and has to be re-swept. This broad invalidation is intentional, including for
a newly added behavior-neutral default: validate the replacement ids before
publishing them and remove the old ids from the external tuning store. The
refusal reports the stored id and the newly canonicalized id; it never adopts
the replacement silently. A change to the payload or the canonicalization
rules bumps `TUNING_ID_VERSION` in `rocke.dispatch.tuning.identity`. gfx942 dense
resolves `persistent` and `waves_per_eu` per problem, so those two are always
recorded with their effective value. Pins match on `config_key`; the
`{variant_id}_wpe{N}` stem (`tuning.WavesPerEuSpace`: `waves_per_eu` is the
attention spaces' outer knob) is only read to skip variants a bare id cannot name
(`KnobSpace.stem_prefix`). Knob values take the type their axis declares, so
`True` and `1` name the same configuration. The compiled binary has a separate
identity: `AttentionTuningSpec.identity()` (the kernel cache key), which
`KernelId.spec_hash` hashes.

Dense kernel specs are also named by `kernel_name()`, which tags every knob
away from its default: gfx950 folds the codegen knobs into one `cg<hash>`
token, and gfx942 appends a tag per knob. Every stream -- production, full
walk, and sampler -- yields each `tuning_id` once, since two walk points can
canonicalize to the same knobs. The benchmark lanes add a backstop: the combo sweep and dense
table sweep hash the lowered IR with the kernel name blanked, and record a
match as `duplicate` instead of running it. Their rows carry `knobs` next to
`tuning_id`, which is what replays the row (`--run-knobs` for the isolated
child, `tuning_knobs` for any caller).

Dispatch results carry the configuration too: `KernelId.tuning_id`, and a
stored request pinned to the spec's id and knobs, so `request_hash` differs per
configuration and `dispatch_attention(result.request)` reselects what ran.

### From the knob space to the benchmarks

```text
candidate.sweep_space / sample_space
 └─ CandidateRegistry.iter_combos            (probes opt-in candidates)
     ├─ iter_registered_attention_combos / dispatch_attention_all
     │    └─ attention_combo_sweep.py, dense_prefill_table_sweep.py,
     │       decode_table_sweep.py           (dense + unified tuning)
     └─ attention_sweep_space                (unified 2D/3D specs only)
          └─ attention_sweep.run_sweep       (--variants sweep in the live
                                              prefill benchmarks)
```

### Extending the space

- **New unified knob:** add a defaulted field to the tiled kernel spec. Add
  its `KnobAxis` to the arch's 2D or 3D list after its prerequisites; make it
  an enabler only if it can make a geometry legal. Add it to
  `_TRANSPOSED_ONLY_KNOBS` / `_NARROW_ONLY_KNOBS` if it is inert on some
  codepath, and add it to a production stack if it should be timed by
  default.
- **New dense knob:** add a defaulted, name-tagged field to the dense spec.
  Add its axis to `_GFX9xx_DENSE_AXES`. If it only applies to some problems,
  add a scope rule in `_DENSE_ARCH`; if it depends on another knob, add an
  inert rule there (it names the knob, so canonicalization can drop it). List
  it in `DENSE_UNTUNABLE_KNOBS` instead if it has nothing to sweep.
- **New geometry:** add an `AttentionGeometryVariant` to the arch's unified
  catalog. Dense tile values are knobs: `_GFX950_BLOCK_M` / `_GFX950_BLOCK_N`
  and `_GFX942_BLOCK_M` / `_GFX942_BLOCK_N`. A new gfx950 dense body is a
  `Gfx950DenseVariant` with its own algorithm.

In every case the coverage tests in
`tests/dispatch/attention/test_tuning_space.py` fail until the new field sits
on an axis or in an exemption.

## RDNA WMMA inference (gfx11 and gfx12)

Two kernels serve every `gfx11-generic`, `gfx1151`, `gfx12-generic` and
`gfx1201` request, and every request for a processor whose catalog row points at
one of those generics (gfx1100-gfx1154, gfx1200): such a request runs its
generic's route and tuning space under its own name. Requests for a generic
target compile one code object set that loads on every device of the
generation (gfx1100-gfx1154, or gfx1200/gfx1201); map a device name with
`rocke.core.arch.generic_arch_from_target_id`. Other architecture defaults are
unchanged.

| Route | Kernel | Selectors | Serves |
|---|---|---|---|
| `attention_rdna_wmma_decode` (priority 4) | split-KV, GQA-packed decode (`kernels.gfx1151.wmma_fmha_decode`) plus its merge kernel | `algorithm="wmma_fmha_decode"`, `spec_id="rdna_wmma_fmha_decode"` | unpinned requests the decode/prefill rule assigns to it |
| `attention_rdna_wmma_prefill` (priority 5) | multi-wave prefill (`kernels.gfx1151.wmma_fmha_fwd_v2`) | `algorithm="wmma_fmha_fwd_v2"`, `spec_id="rdna_wmma_fmha_fwd_v2"` | every other request |

The decode/prefill rule is `gfx1151.rdna_attention_use_decode`, a pure function
of the problem, the WMMA family and the CU count, which the hipDNN native
mirrors; its docstring describes the crossover points it encodes. A decode bucket
(64/128/256) serves Q/K widths only from its own minimum up
(`wmma_fmha_decode_bucket`), so widths no bucket serves (Q64/V128, for
instance) and `runtime_head_dims` requests run the prefill. Pinning either
algorithm runs that kernel on any request it can serve, whatever the rule says.

The request describes layout (`dense`, `ragged`, or `paged`, power-of-two
pages) and score features (`use_softcap`, `use_sinks`, `use_alibi`,
`use_qq_bias`, legacy `sliding_window`, optional `window_right`, or explicit
`window_left`) before selection; both kernels serve all of them, in any
combination. `use_fp8=True` selects OCP E4M3FN K/V storage, not FP8 Q/O, and
these kernels serve that dialect only: a request that also sets `fp8_fnuz` is
refused, because FNUZ is not representable here (`_wmma_request_refusal`). The
gfx9 dense rule is different and is stated under
[Two registries](#two-registries) rather than here.
FP16/BF16 Q/O and head widths that are multiples of 8 up to 256 (Q/K and V/O
widths may differ) are supported. Legacy `sliding_window` remains the left
width; `window_right` supplies an optional runtime right bound, while
`window_bottom_right=True` bottom-right-aligns a `SLIDING_WINDOW` request.
Masks are runtime arguments: one prefill object per mask class (`none`, or
`causal` for every causal/window request) and one decode object serve every
bound. `use_attn_bias=True` adds the `attn_bias` feature and requires an
`attn_bias` tensor `[B|1, H|1, Sq|1, Sk]` with a unit-stride key dimension;
`attn_bias_dtype` is `"f32"` (default) or `"q"` (the Q dtype); any other
spelling, or a flag that is not a real bool, raises `ValueError` when the
request is built. Broadcast, expanded, permuted, and row-padded views are
accepted without copies; invalid dtype, rank, extent, or key stride raises
`ValueError`. (This contract is the RDNA WMMA candidates'; the gfx950 unified
2D/3D path also takes a bias, f32 only: unpinned, the generic unified 2D/3D
candidates serve it and the runner (`run_unified_attention_torch`) takes it as
`additive_bias`; a pinned tuning spec that declares `attn_bias` binds it from
`tensors["attn_bias"]` -- see `AttentionRequest.use_attn_bias`'s comment in
`common.py`.) `emit_lse=True`
requires a caller-owned FP32 `lse` tensor; direct dispatch accepts
`[B,Hq,Sq]`, `[Hq,total_q]`, and layout-shaped forms, while the hipDNN graph
contract uses rank-4 stats. Fully masked rows store `-inf` (the sink with
sinks). Explicit layout or feature requirements reject candidates that do not
declare them; `layout="auto"` retains legacy layout conventions and resolves to
dense on these candidates.

Every object takes its head widths at launch: the prefill buckets Q/K into
64/96/128/192/256 (192 only beside a V/O bucket of at most 128) and V/O into
64/96/128/256 (`gfx1151.prefill_head_buckets`), the decode into 64/128/256.
`runtime_head_dims=True` (the `runtime_head_dims` feature, which only the RDNA
candidates declare) makes `hdim_q`/`hdim_v` the bucket maxima and also takes
the V head count from the `v` tensor (any count dividing `nhead_q`; the decode
kernel also needs one of the K/V head counts to divide the other).

The bindings (`bindings.bind_rdna_prefill_torch` /
`bind_rdna_decode_torch`) accept BSHD or BHSD dense shapes (`tensor_layout`
disambiguates equal sequence/head extents) with independently padded,
non-overlapping batch/token/head strides, and packed ragged/paged inputs with
their prefix sums or paged metadata. Rows load as 16-byte vectors (8-byte for
FP8 K/V), so data pointers and every outer stride must keep that alignment.
Paged launches pass the caches' page count as `num_blocks`; the kernels treat a
`block_table` entry outside `[0, num_blocks)` as a page of zeros (no read
outside the caches, no host-side value check). The binding rejects a `seqlen_k`
past the table's capacity (its width times the page size), since the kernels
clamp each `seqused_k` to `seqlen_k`, and a prefill cache with no pages.
The prefill kernel takes a K
table (`block_table`) and a V table (`block_table_v`) that share one row
stride; the binding passes its one `block_table` as both. The prefill kernel
steps to a K / V head and page in 64 bits, so a paged cache may pass 2 GiB as
long as one page of one head is I32-addressable in bytes (the decode kernel
still needs the whole cache I32-addressable). A paged prefill spec with
`dense_q` takes a batch-strided `[B, Sq, Hq, D]` Q / O and no `cu_seqlens_q`;
one with `seqused_q` takes an INT32 `[B]` `seqused_q` of live query rows. With
`dense_q` it writes the rows past it as O = 0, LSE = `-inf`; with `cu_seqlens_q`
those rows belong to no sequence and are neither read nor written, and
`cu_seqlens_q[B]` is not read, so origins may come in any order. The request's
`dense_q` / `seqused_q` fields select these options (the `dense_q` / `seqused_q`
features; the decode refuses them, so such a request always runs the prefill).
Runtime kwargs are `softmax_scale`, positive `softcap` when selected, and
explicit FP32 `k_scale`/`v_scale` for FP8 storage. The decode binding takes
its split count from the shape, the visible key range and the CU count
(`gfx1151.request_decode_plan`), and with more than one split allocates and
owns the split workspace (`launch.workspace`, plan in `launch.plan`): up to 4
splits merge in the last split to finish (its arrival counters are zeroed
once at bind; the kernel re-arms them), more launch the merge kernel after the
decode kernel. One binding's launches share that workspace, so issue them on
one stream. Compiled identity excludes sequence lengths, head counts, head
widths within a bucket, window bounds and strides. Modules are cached and
stream handles are forwarded. Use `fence=False` for asynchronous or
graph-captured launches, then release retained owners after the appropriate
synchronization and graph-destruction boundary.

The shipped catalog packages the same two kernels per RDNA family (generic
targets) as two hipDNN engines: `hipkernel:Gfx1151WmmaAttention` is the prefill
in the causal class (runtime no-mask/causal/window bounds) for Q/V buckets
64/64, 96/96, 128/128, 192/128, 256/128 and 256/256 x bias none/f32/q, plus
paged prefill objects for the cuDNN paged-K/V graph (buckets 64/96/128/256 x
page size 16/32/64 x query form): without attention sinks per bias kind
(none/f32/q), and with attention sinks (`use_sinks`, catalog field `sinks`)
without a bias, so no paged object has both
([catalog gaps](#rdna-hipdnn-catalog-gaps)), and
`hipkernel:Gfx1151WmmaAttentionDecode` is the split-KV decode (buckets
64/128/256 x bias), a two-launch kernel whose `merge` launch is a companion
kernel of the same code object (RFC 0017 §15.1 `sources`). On dense graphs
both native matchers apply `rdna_attention_use_decode`, so exactly one serves
a problem (paged graphs always go to the prefill engine), and the decode
engine uses the split count of `decode_launch_plan`, with one
difference: more than one split always merges in the `merge` launch, never in
the kernel's fused merge (whose arrival counters hipDNN's stateless workspace
would need zeroed every launch), so the hipDNN workspace holds only the split
partials. Kernel design, ABI and
generic-target requirements are in the
[RDNA WMMA SDPA guide](../../builders/gfx1151/attention/README.md). The
dispatch ABI string is `gfx1151.ATTENTION_GFX1151_ABI`
(`rocke-attention-gfx1151/v8`): v7 retired the single-wave forward kernel from
dispatch, gave the prefill a `batch` argument and a flat 1-D grid, and routed
decode-shaped requests to the split-KV decode with its workspace and merge
kernel; v8 adds the paged prefill's separate V page table (`block_table_v`)
after `block_table`, which moves every later paged argument. Callers built
against an earlier header must be rebuilt.

### RDNA hipDNN catalog gaps

Two gaps are in the catalog (`IngestorGenerator/configs/gfx1151_wmma_attention.yaml`),
not in the kernels:

- **Paged sinks with a bias.** The kernels compose attention sinks with an additive
  bias, but no paged object with both ships (it would add another 96 objects per
  shard), so `hipkernel:Gfx1151WmmaAttention` declines such a graph with its cause
  logged (`attn_mask`). Shipping them is a catalog-size decision.
- **gfx11 FP32-bias spills.** The gfx11 paged FP32-bias objects of head 256 at pages
  32 and 64 (8 per gfx11 shard) reach the 256-VGPR limit and spill 8 bytes of scratch
  (llvm-readelf `.private_segment_fixed_size`); their no-bias and Q-dtype-bias
  siblings, and every gfx12 object, do not. `block_n` 16 compiles them without
  scratch; switching needs a timing comparison on gfx11 first. Spills at the VGPR
  limit depend on the compile target and compiler: the shipped objects are built for
  `gfx11-generic` / `gfx12-generic`. Built for `gfx1151` instead, two more paged
  objects spill, neither of them as shipped: head 96 page 16 FP32-bias (24 bytes;
  255 VGPRs as shipped) and head 128 page 16 no-bias (12 bytes, on develop too;
  253 VGPRs as shipped).

### Tuned RDNA WMMA candidates

Each RDNA arch also registers two opt-in tuned candidates built with
`make_tuned_candidate`: `attention_{arch}_wmma_prefill` (path `wmma`) and
`attention_{arch}_wmma_decode` (path `wmma_decode`), `-` spelled `_`, pinned
by the kernel's `algorithm` and `spec_id` without the `attention_` prefix.
`tuning_id="auto"` returns the auto route's spec wrapped in an
`AttentionTuningSpec`; the decode spec's `build` returns the `(decode, merge)`
kernel pair. A tuned base never reads the live device, so a pin or a catalog
enumeration is host-independent; the decode grid, like the binding that
launches it, splits for the live device's CU count. The RDNA candidates own
their grids: `AttentionTuningSpec.launch_grid` does not serve RDNA specs.

`WmmaSpace` (`wmma_rules.py`) walks `tuning_axes(arch, "wmma")` (`block_m`,
`wave_pair`, `block_n`, `waves_per_eu`, `scheduler_strategy`,
`lazy_rescale`, `k_pad`, `v_pad`, `cta_order`) or
`tuning_axes(arch, "wmma_decode")` (`num_waves`, `dv_split`, `q_mode`,
`v_store_early`, `prefetch`, `lockstep`, `scheduler_strategy`,
`waves_per_eu`, plus `fp8_cvt` for gfx12 FP8 K/V and `tanh_fast` under
softcap). The policy spells every knob out (the prefill's derived tile and
wave pair, the decode's per-family resolution), so each in-scope knob is
recorded in `tuning_id`. Illegal settings are refused with the kernel's
reason. Each auto candidate's `sweep_space` is the same space's production
stream, unwrapped.

## Capability versus support

`Capability` is declarative and queryable without constructing a kernel spec.
It owns independent request constraints:

- supported architectures;
- dtypes;
- allowed dimension values/ranges;
- supported features such as causal masking, sliding-window attention, sinks,
  and FP8.

The residual support callback owns constraints that require relationships
between fields or candidate-specific policy:

- opt-in selector checks;
- request structural validation;
- shape cohorts and 2D/3D path compatibility;
- whether a geometry candidate produces any valid concrete tuning spec.

Per tuning spec, legality is the kernel's own validators plus, on the gfx950
2D path, `UnifiedSpace.validate`: the tiled 2D validator does not model LDS,
so a static LDS budget rejects specs codegen would refuse. A padded K slot
that holds Q is refused by the kernel spec itself (it computes wrong output).
A pad the kernel lays out as no pad (double-buffered K, native-FP8 K,
misaligned slabs, zero width) is inert and dropped, so it does not mint a
second id. Points they reject are omitted before they enter `sweep_space`;
kernel builders are not responsible for repairing dispatcher tuning points.

## Concrete tuning specs

`tuning_specs.py` constructs policy-free kernel specs shared by gfx942 and
gfx950 candidates. It accepts explicit geometry and codegen knobs and derives
only problem semantics such as dtype, masks, heads, and cache addressing.

It does **not** call production selection heuristics or silently resize an
invalid point. Concrete kernel validators remain the structural gate.

For the unified and dense paths the resulting `AttentionTuningSpec` is also the
runtime's launch contract: `run_unified_attention_torch(tuning_spec=...)`
compiles `spec.build()` under `spec.cache_key()` and launches with
`spec.launch_grid(problem)` / `spec.launch_block()`. The runtime never decodes
`builder_kind`. For those paths the spec is the one owner of grid and block:
the dispatcher's `grid` / `block` and the Torch bindings call these methods.
RDNA specs are the exception described under *Tuned RDNA WMMA candidates*.

## Torch bindings

`bindings.py` is the shared dispatcher adapter for:

- gfx942/gfx950 dense attention;
- explicit unified 2D/3D tuning kernels;
- gfx1250 WMMA attention;
- RDNA prefill (`bind_rdna_prefill_torch`) and split-KV decode
  (`bind_rdna_decode_torch`), which share one tensor, layout and scalar
  contract.

Bindings close over caller-owned tensors and return `TorchBinding(launch, grid,
block)`. Torch is never imported at dispatch module load time; it remains a
runtime dependency supplied by the ROCm environment.

The binding layer translates tensors and optional metadata to each runner's
actual ABI. Callers do not branch on spec classes.

For explicit paged attention, binding validates tensor shapes, dtypes, layouts,
sequence metadata, and every used physical block ID before creating the launch
closure. Metadata is a one-time snapshot; callers must rebind after mutation.
The narrowly scoped `unsafe_skip_paged_value_validation=True` option is only for
trusted callers that enforce immutable, bounds-checked metadata externally.

Physical K/V cache size is not known during request-only dispatch. Once binding
sees `k.shape[0]`, it refreshes the explicit kernel spec's i32/i64 addressing
mode before compilation/cache lookup. That is a runtime specialization: it
changes the kernel identity and cache key, never `tuning_id`, so an id recorded
after binding still replays from the request. FP8 OCP versus
FNUZ is a property of the architecture: the tuning wrapper records the request
encoding so a mismatch is rejected, and the kernel name derives the FNUZ suffix
from the gfx942 spec rather than from a free field.

## Package layout

- `__init__.py` — registry assembly and public entry points.
- `common.py` — arch-neutral request/spec types and shared gates.
- `generic.py` — candidates that cover more than one architecture.
- `gfx1250.py` — architecture-owned candidates.
- `gfx1151.py` — RDNA WMMA candidates: the decode and prefill auto routes
  (`attention_rdna_wmma_decode` / `attention_rdna_wmma_prefill`), the
  decode/prefill rule, the decode launch plan, and one tuned
  `attention_{arch}_wmma_prefill` / `_decode` pair per RDNA arch.
- `gfx942_dense.py` — the gfx942 dense-kernel candidates: `gfx942_dense`
  (geometry and persistence swept by its knob space), `gfx942_dense_qbminor`
  (the hipDNN kernel ingestor's grid fixed, the tile a knob), and the
  `gfx942_dense_{persist,btminor,hqswz}_aot` candidates for its other grids.
- `gfx942_unified.py` — gfx942 unified-kernel candidates: the fp16 `dense_pipe`
  flash path and the finite tuning geometry catalog.
- `gfx950_dense.py` — gfx950 dense-kernel candidates (the grid body, the grid
  body at the `qb_minor` order, the persistent body, and the persistent body with
  wide DMA; the tile is a knob).
- `gfx950_unified.py` — gfx950 unified-kernel candidates: the D256 prefill fast
  path and the finite tuning geometry catalog.
- `axes.py` — the tuning space as data: knob axes, codepath knobs,
  production stacks, and the held-out knob sets.
- `dense_rules.py` — dense scope, policy and inert-knob rules, stated as
  the `DenseSpace` hooks.
- `unified_rules.py` — unified geometry variants, codepath rules, and the
  gfx950 2D LDS / KQ-pad legality, stated as the `UnifiedSpace` hooks.
- `wmma_rules.py` — RDNA WMMA knob scope and launch legality for both kernels,
  stated as the `WmmaSpace` hooks.
- `waves.py` — the WPE values each sweep level tries for `waves_per_eu`, the
  attention spaces' outer knob; the shared `rocke.dispatch.tuning.WavesPerEuSpace`
  sets the outer knob and the `{variant_id}_wpe{N}` id stem for both spaces.
- `candidate.py` — `make_tuning_candidate` and `make_dense_candidate`, both
  over `rocke.dispatch.tuning.make_tuned_candidate`.
- `tuning_specs.py` — shared explicit kernel-spec/build construction.
- `bindings.py` — shared Torch execution adapters.

Benchmark-only concerns remain outside dispatch. For example, theoretical FLOP
accounting lives in `benchmarks/common/attention_flops.py`.

## Adding a candidate

Follow [`../AGENTS.md`](../AGENTS.md). Each module exports
`register(route, execution)`: routing labels go on `ATTENTION_ROUTE_REGISTRY`,
and anything with `build` and `bind_torch` also goes on
`ATTENTION_EXECUTION_REGISTRY`. Set `opt_in=True` on
sweep-only candidates so `algorithm="auto"` cannot select them.

## Current production boundary

The generic unified runtime still resolves final architecture-tuned geometry in
`kernels/common/attention_unified.py`. The route registry mirrors the 2D/3D
decision and is exercised by dispatch and benchmark paths, but production
unified launch has not yet moved all geometry ownership into candidates.

Dense, WMMA, and explicit tuning candidates already use the complete executable
contract described above.
