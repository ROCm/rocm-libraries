# Attention dispatcher — agent guide

This folder owns the **path-level dispatch** for unified attention: which kernel
family (2D tiled prefill vs 3D split-KV decode) and which specialized candidate
handles a given `AttentionRequest`.

## What the dispatcher decides (and what it does NOT)

**Decides:** kernel path (`"2d"` or `"3d"`), candidate name, algorithm tag,
and spec identity `(path, head_size, block_size)`.

**Does NOT decide, on the unified path:** CTA geometry (`num_warps`, `tile_size`),
`num_segments`, `waves_per_eu`, or any other performance knob. Those live in
`builders/common/attention_spec_builder.py` and
`kernels/common/attention_unified.py`. The parity identity with C++ is
`(path, head_size, block_size)` only — C++ reads `num_segments` as a parameter
passed from Python, it does not recompute it.

**Standalone candidates are a bounded exception.** A candidate that owns its own
kernel module builds that kernel's own spec here, tuning included:
`gfx950_dense.py::_base_spec` resolves the default tile plus the candidate's persist /
wide-DMA, and `gfx942_dense.py::tuned_base_spec` resolves those plus `waves_per_eu`.
Those specs are consumed only by their own builder and never enter the C++ parity
identity. One rule governs the exception: **any value the kernel bakes into its
`kernel_name` must be resolved into the concrete spec before build**. The default must
come from the kernel's policy function; a swept knob value may replace it only when the
body, symbol, and cache all read that same spec field. `gfx942_dense.py` calls
`kernels.gfx942.attention_dense._tuned_waves_per_eu` for the default, and the
sweep's WPE loop varies it from there. The gfx942 symbol always carries WPE;
gfx950 appends it when non-default. This keeps the emitted attribute and identity
in lockstep for runtime caches and AOT packaging.

The launcher cache itself is keyed by `attention_dense_cache_key`, not by the symbol
name, so the name is not a backstop for this — on the gfx950 runtime-shape path the
symbol carries no `sq`/`sk` tokens at all (batch and the seqlens are runtime kernel
params). Correctness rests entirely on the key.

## Candidate registry — priority table

| priority | candidate | declared arches | module | scope |
|---|---|---|---|---|
| 3 | `attention_gfx942_dense` | gfx942 | `gfx942_dense.py` | bf16/fp16 D64/D128 dense prefill; grid and persistence are knobs (`spec_id=gfx942_dense`, opt-in) |
| 3 | `attention_gfx942_dense_qbminor` | gfx942 | `gfx942_dense.py` | same body on the hipDNN ingestor's grid: non-persistent, `qb_minor` order, one KV segment, all fixed (`spec_id=gfx942_dense_qbminor`, opt-in) |
| 3 | `attention_gfx942_dense_persist_aot` | gfx942 | `gfx942_dense.py` | same body on the ingestor's D128 persistent grid: 304 CTAs, an explicit (never `auto`) `persist_decode`, one KV segment; the other knobs swept (`spec_id=gfx942_dense_persist_aot`, opt-in) |
| 3 | `attention_gfx942_dense_btminor_aot` | gfx942 | `gfx942_dense.py` | same body on the ingestor's non-persistent `bt_hkv_minor` grid, one KV segment; default spec only (`spec_id=gfx942_dense_btminor_aot`, opt-in) |
| 3 | `attention_gfx942_dense_hqswz_aot` | gfx942 | `gfx942_dense.py` | same body on the ingestor's non-persistent `hq_minor_swz` grid, one KV segment; default spec only (`spec_id=gfx942_dense_hqswz_aot`, opt-in) |
| 3 | `attention_gfx950_dense_grid` | gfx950 | `gfx950_dense.py` | dense grid body (`algorithm=attention_dense_grid`, `spec_id=gfx950_dense_grid`, opt-in) |
| 3 | `attention_gfx950_dense_qbminor` | gfx950 | `gfx950_dense.py` | dense grid body at the `qb_minor` order the hipDNN ingestor launches (`algorithm=attention_dense_grid`, `spec_id=gfx950_dense_qbminor`, opt-in) |
| 3 | `attention_gfx950_dense_persist` | gfx950 | `gfx950_dense.py` | dense persistent body (`algorithm=attention_dense_persist`, opt-in) |
| 3 | `attention_gfx950_dense_persist_widedma` | gfx950 | `gfx950_dense.py` | persistent body + wide DMA, D128 (`algorithm=attention_dense_persist`, opt-in) |
| 4 | `attention_rdna_wmma_decode` | gfx11-generic, gfx1151, gfx12-generic, gfx1201 | `gfx1151.py` | FP16/BF16 split-KV GQA-packed decode (+ merge kernel); unpinned only when `rdna_attention_use_decode` picks it (`algorithm=wmma_fmha_decode`) |
| 5 | `attention_gfx942_dense_pipe` | gfx942 | `gfx942_unified.py` | fp16 2D prefill flash |
| 5 | `attention_gfx950_d256` | gfx950 | `gfx950_unified.py` | bf16 D256 2D prefill |
| 5 | `attention_rdna_wmma_prefill` | gfx11-generic, gfx1151, gfx12-generic, gfx1201 | `gfx1151.py` | FP16/BF16 multi-wave prefill: dense/ragged/paged, score features, bias and OCP FP8 KV (`algorithm=wmma_fmha_fwd_v2`) |
| 5 | `attention_{arch}_wmma_{prefill,decode}` | one RDNA arch each | `gfx1151.py` | tuned RDNA WMMA knob spaces (`wmma` / `wmma_decode` paths); opt-in |
| 5 | `attention_gfx1250_wmma` | gfx1250 | `gfx1250.py` | fp16 WMMA FMHA forward (opt-in only) |
| 5 | `attention_d256_decode` | gfx942, gfx950 | `generic.py` | bf16 D256 3D decode |
| 10 | `attention_unified_2d` | all | `generic.py` | generic 2D prefill fallback |
| 10 | `attention_unified_3d` | all | `generic.py` | generic 3D decode fallback |
| 30 | `attention_gfx{942,950}_u{2d,3d}_*` | one arch each | `gfx942_unified.py`, `gfx950_unified.py` | explicit geometry/codepath candidates; sweep/opt-in only |

Lower priority number = higher precedence. Generic candidates (10) remain the
fallback for everything a specialized candidate does not claim.

The priority-30 tuning candidates are generated from
`GFX942_TUNING_VARIANTS` and `GFX950_TUNING_VARIANTS` (geometry: codepath,
tile, warps, rows per warp, segments, compile backend). Every other tuning
field on the tiled kernel specs is a declared `KnobAxis` in `axes.py`
(`_GFX950_2D_AXES`, `_GFX942_2D_AXES`, `_3D_AXES`); `test_tuning_space.py`
fails if a kernel field is on no axis. Axes are ordered prerequisites-first,
and the space is walked depth-first with the kernel's own spec validator
pruning illegal prefixes (on gfx950 2D it refuses a padded K slot that holds
Q), plus `UnifiedSpace.validate` on gfx950 2D (the LDS budget, which the tiled
2D validator does not model). There is no size cap: the full space is millions
of specs per shape on the transposed paths, so `sweep_space` is a lazy stream
and `sample_space(req, n, seed)` draws `n` random legal specs per candidate.
Held out on purpose: `KNOWN_WRONG_KNOBS` (gfx942 `use_k_hbm_direct`). They
reject any request that does not pin both `algorithm="unified_tuning"` and
their own `spec_id` before constructing a spec, so normal dispatch does not pay
the enumeration cost and the historical winner is unchanged. Sweeps probe them
through `opt_in_probe` and execute the returned `AttentionTuningSpec`, which
also owns its build, cache key, and launch grid.

Production `dispatch_attention` uses `ATTENTION_ROUTE_REGISTRY` (path labels
plus pin-able specialized candidates). `registered_attention_combos` /
`dispatch_attention_all` use `ATTENTION_EXECUTION_REGISTRY`, which requires
`build` and `bind_torch` on every candidate.

Policy-free spec construction lives next to its consumers in
`dispatch/attention/tuning_specs.py`. It is shared by the gfx942/gfx950 tuning
candidates and never calls `_select_*`,
`_enable_*`, `_num_segments`, or `_resolve_lds_budget`; problem semantics are
derived from `UnifiedAttentionProblem`, while explicit geometry/codegen points
are accepted or rejected by the concrete spec and `supports_tiled_*` validators
(and, on gfx950 2D, by `UnifiedSpace.validate` above them). It never resizes
an invalid point. This is deliberately separate from the heuristic production
builders.

Four candidate families are **opt-in only** and never win under `algorithm="auto"`:
`attention_gfx942_dense`, `attention_gfx942_dense_qbminor` and the three
`attention_gfx942_dense_*_aot` candidates, the four `attention_gfx950_dense_*` candidates, and
`attention_gfx1250_wmma`, plus every priority-30 unified tuning candidate.
Registering a kernel makes it reachable; making it an
arch's default is a separate decision that wants benchmark evidence, so none
of them silently displaces the unified path its arch routes to today.

### Dense and unified share one selection model

A dense or unified tuning spec is an `AttentionTuningSpec` (path `dense`, `2d`
or `3d`): a registered variant plus a canonical knob dict, named by
`tuning_id = {variant_id}_wpe{N}@{config_key}`. `config_key` hashes an explicit,
versioned payload (arch, path, variant, knobs) and is the same on every problem;
the platform `ARCHITECTURE.md` section 11.1 has the full contract. Selection
pins a spec on `AttentionRequest`:

1. `algorithm` + `spec_id` name the candidate; an opt-in candidate admits a
   request only when **both** match. The algorithm values name the kernel
   body: `attention_dense` for gfx942 dense (persistence is a knob of
   `gfx942_dense`; `gfx942_dense_qbminor` and the `*_aot` candidates each fix
   one hipDNN ingestor grid),
   `attention_dense_grid` and `attention_dense_persist` for the two gfx950
   dense bodies (wide DMA is a candidate of the persistent one),
   `unified_tuning` for every unified tuning geometry, `wmma_attention_fwd`
   for the gfx1250 WMMA kernel.
2. `tuning_knobs` (the knob dict recorded next to the id) rebuilds
   the configuration directly; it must reproduce `tuning_id` unless
   that is `auto`.
3. Otherwise `tuning_id`: `auto` is the variant's default spec; any
   other id is looked up in the production set only (a full-space id needs
   its knobs). Ids are matched on their `config_key`, never the display stem.

A pin that no longer resolves raises `rocke.dispatch.core.PinRefused` with the
candidate's reason and never falls back to another kernel.

There is no auto policy for dense: an unpinned request routes to the unified
path, and nothing picks a tile, persistence or wide DMA on the caller's
behalf. `attention_tuning_spec(req, spec_id, tuning_id, knobs)` and
`tuning_spec_with_knobs(req, spec_id, knobs)` in `dispatch.attention` are the
two helpers callers use; both go through dispatch, so they return exactly what
a pinned request selects.

Every spec a tuning candidate hands out comes from one canonicalize step,
the shared `rocke.dispatch.tuning.KnobSpace.canonicalize` (attention's
subclasses are `DenseSpace` in `dense_rules.py` and `UnifiedSpace` in
`unified_rules.py`, both through the shared `tuning.WavesPerEuSpace`), whether
it was swept, sampled, pinned by knobs, or found by id. Knob values are first
converted to the type their axis declares (`True` / `1` name one
configuration). Knobs that compile to the default are dropped (default
values, restated policies, knobs the body does not read, a gfx950 KQ pad the
kernel lays out as none); illegal ones are refused with the reason
(`KNOWN_WRONG_KNOBS`, fields on no axis, codepath-fixed knobs,
kernel-validator rejections such as a padded K slot holding Q, and on gfx950
2D the LDS budget). So one kernel has one id, and a knob pin cannot reach a
configuration a sweep would not.

gfx950 dense is two algorithms, one per kernel body: `attention_dense_grid`
(`gfx950_dense_grid`, and `gfx950_dense_qbminor`, the grid body at the `qb_minor`
block order the hipDNN kernel ingestor launches) and `attention_dense_persist`
(`gfx950_dense_persist` and `gfx950_dense_persist_widedma`). The grid and
persistent bodies serve different requests (only the grid body runs a moving
bottom-right diagonal or takes the additive bias), wide DMA needs the persistent
body, and the ingestor needs a fixed block order, so those four are the only
frozen choices. The tile is a knob. The gate is the kernel's own
`supports_attention_dense`: dispatch adds no eligibility rule of its own (except
refusing a non-fp32 `attn_bias_dtype`, which the spec cannot express), so
wide DMA is offered on every shape the kernel accepts, including non-causal,
sinks and sliding-window masks; `TestWideDmaFeatures` in
`test_attention_dense_gfx950_numeric.py` checks those numerically. Wide DMA
has no ragged path, so where the 256×64 tile is ragged its default is the
128×64 tile, and it records `block_m` in every id.

Each gfx950 dense candidate's `sweep_space` / `sample_space` walks the dense
knob space declared as `_GFX950_DENSE_AXES` in `axes.py` (registered as
`("gfx950", "dense")`): K/V LDS pads, lazy rescale and its threshold, the PV
scheduling knobs (`iglp_mode`, the fence and its mask, the sched_group
template and its DS-read count, each on its own axis), exp2 and PV-loop
codegen, the tile (`block_m` 128/256, `block_n` 32/64/128; `ragged` follows
it), the O store width, `num_persistent` (symbolic policies such as
`gqa_pair` and CU multiples, resolved per problem and per `block_m`),
`persist_decode`, `interleave`, and `nonpersist_decode` (the grid body's
block order; both decode axes take their values from the decode registries in
`kernels/common/attention_dense_decode.py`). `production` sets every
applicable knob to each legal value one at a time from the default spec,
pairing a value with its prerequisite when it is illegal alone, and repeats
that pass at each `block_m` (the query tile changes what every other knob
does); `full` walks
or samples the pruned product. The kernel's
spec validator is the only legality gate. An explicit value equal to its
policy, or a knob the body does not read for that spec, re-emits the same IR
under a new symbol, so `_dense_redundant_knob` prunes it. The field-coverage
test in `test_tuning_space.py` classifies every `Gfx950AttentionDenseSpec`
field as problem, candidate (`persistent`, `wide_lds_dma`), WPE loop,
untunable (`lds_num_buffers`), or swept.

gfx942 dense uses the same walk over `_GFX942_DENSE_AXES`
(`("gfx942", "dense")`). On its tuned candidate, `gfx942_dense`, `persistent`
is a knob alongside `block_m` and `block_n`, and the persistent-only knobs
are pruned per spec. `gfx942_dense_qbminor` scopes `persistent`,
`nonpersist_decode` and `kv_segments` out, so every spec it offers keeps the
grid kind the hipDNN kernel ingestor launches. The `*_aot` candidates do the same
for the ingestor's other grids: `gfx942_dense_persist_aot` also scopes
`num_persistent` out, and the two non-persistent ones offer only their default
spec. The gfx942 dense knobs include the K and V row pads, the D64 K group
pad, conflict-free V store (`use_cfvst`) and its swizzle, K LDS buffering
(`lds_num_buffers`), V register prefetch (`v_reg_prefetch`), the persistent
and non-persistent block orders, exp2, `iglp` / `iglp_mode`, the PV fence
mask, `pv_priority`, `pv_loop_order`, the bf16 O store width,
`causal_diag_split`, and `qk_lookahead`. LDS-saving and
prerequisite axes lead as enablers so
an otherwise invalid configuration can become valid before later knobs
are considered. Only `lazy_rescale` is untunable on gfx942, because the
kernel body does not read it.

gfx942 dense also takes the additive bias (`use_attn_bias`, fp32 only) on both
grids. The two spec fields it adds, `use_additive_bias` and `use_bias_x4` (the
bias load width, which the kernel's policy resolves), are
`DENSE_ARCH_PROBLEM_FIELDS`: sweeps never vary them and they stay out of the
defaults fingerprint, so every `gfx942_dense` `tuning_id` is the one stored before
they existed. Dispatch adds no eligibility rule beyond the fp32 refusal; the
factory keeps the KV-segment split off a bias request's bottom-right chunk
(the kernel refuses the combination), and the walk reaches only specs the kernel
accepts, so a bias request is never offered the K double-buffer or V
register-prefetch pipeline. It also gives a bias request over equal lengths (full or
causal band, no sliding window, no sinks; not fp16 at D64 under a causal band, which
keeps the default geometry) its own geometry
(`gfx942_dense._bias_geometry_spec`): 128-row blocks on the non-persistent grid, a
32-key tile at D128 and a 64-key tile at D64, a decode order that follows the mask
and, at bf16 D64, the waves-per-eu of the other configs. That choice reads request
fields only. The decode order is a recorded knob (`DenseSpace.recorded`) for those
requests, so their tuning ids carry it; every other request's ids are unchanged.

Two performance levers are **independent opt-ins** for supported BF16 D128
causal attention (`sliding_window=0`, no sinks), with or without
`causal_diag_split`: `lds_num_buffers=2` enables **K LDS double buffering
only**, and `v_reg_prefetch=True` enables **V register prefetch only**. Both
run on the CFVST body, which is already the D128 default
(`use_cfvst=None` resolves on via `default_use_cfvst`; `use_cfvst=False` opts out
on either grid). KDB and VPF also require `persistent=True` and
`block_n=64`, as enforced by the kernel's validator; turning on either one
does not implicitly enable the other.

The production tuning space remains **one knob at a time** on the default
CFVST body. It offers CFVST off, CFVST + KDB, and CFVST + VPF without
requiring the triple combination. The triple
CFVST + KDB + VPF combination remains reachable through an explicit knob
pin or the full tuning space. The BF16 D128 default remains
`use_cfvst=None` (policy resolves to on at D128), `lds_num_buffers=1`, and
`v_reg_prefetch=False`; these tuning choices do not alter the shipped
default or make the opt-in dense candidate an automatic dispatch winner.
Bare `tuning_id` replay searches production points only; replay a
full-space-only combination with its recorded knob dictionary.

`qk_lookahead=True` and `persist_decode="xcd_local"` are opt-in gfx942 levers
with no candidate of their own and unchanged `gfx942_dense` defaults. The kernel
gate list and `xcd_local` decode semantics are owned by
[`builders/gfx942/attention/prefill/gfx942_dense_qk_lookahead_case_study.md`](../builders/gfx942/attention/prefill/gfx942_dense_qk_lookahead_case_study.md#architecture-and-configuration-gating)
(and the hardware XCD dispatch model by
[`attention_thread_block_mapping_case_study.md`](../../platform/dsl_docs/architecture/attention_thread_block_mapping_case_study.md)).
Dispatch-specific rules:

- **One-way pairing:** the kernel accepts `qk_lookahead` on any persistent
  decode, while dispatch (`_gfx942_dense_pairing` in `dense_rules.py`, applied
  in `DenseSpace.validate`) offers `qk_lookahead` only with
  `persist_decode="xcd_local"` (the measured configuration); `xcd_local` is
  legal on its own.
- **Reachability:** setting `qk_lookahead` does not turn its prerequisites on,
  so the one-knob-at-a-time production sweep does not reach it; reach it via the
  seven-knob pin on `gfx942_dense` (see
  [`gfx942_dense_qk_lookahead_case_study.md#how-to-reach-it`](../builders/gfx942/attention/prefill/gfx942_dense_qk_lookahead_case_study.md#how-to-reach-it))
  or the full tuning space. `use_exp2_fast` and `pv_loop_order` remain free
  under it.
- **Golden / parity coverage:** `xcd_local` is in `PERSIST_DECODES` and the C++
  spec port (excluded by gfx950); its IR (with and without `qk_lookahead`) is
  pinned in the gfx942 dense golden and `tests/test_attention_ir_cpp_parity.py`.

**Tuning-id migration for `gfx942_dense`.** Adding the defaulted field
`v_reg_prefetch` changes the defaults fingerprint in `config_key`, so every
`gfx942_dense` `tuning_id` recorded before it is rekeyed: replaying one raises
`PinRefused` instead of rebuilding a different kernel. No such id is stored in
this tree. A downstream tuning store must drop its old `gfx942_dense` ids and
re-sweep. `TUNING_ID_VERSION` is not bumped: the defaults fingerprint already
separates the old and new ids, and no stored id can name a knob that was
untunable (`lds_num_buffers`) when it was recorded. `qk_lookahead` does not
rekey anything: it is in `DEFAULT_OFF_DENSE_OPTIONS`, so it stays out of the
spec hash and the defaults fingerprint while it is off, and ids recorded before
the field existed still replay.

**gfx942 and gfx950 2D `use_exp2_fast`.** The default-off flag is left out of the
defaults fingerprint and the explicit cache key while False (the arch's entry of
`DEFAULT_OFF_KERNEL_OPTIONS` in `common.py`), so no stored gfx942 or gfx950 2D
`tuning_id` or `spec_hash` changes. Do not add another defaulted kernel field to an
arch's entry without the same reason. The spec-selection layer
(`_enable_2d_exp2_fast`) turns the flag on for the measured kernel bodies only (a
grid test holds every knob-on resolution to the list of measured bodies, so a
change to the tile, combo or register-P selectors it reads cannot move the flag
onto an unmeasured body), so a launch for those bodies resolves a different kernel
and a different `_tiled_cache_key` than before. Explicit tuning variants are
knob-off unless the knob axis sets it, and no production stack does: a tuned pin or
an explicit spec of a body the selector turns on keeps the guarded exponential and
its id.

**gfx942 and gfx950 2D `use_boundary_tile_mask`.** The same default-off treatment as
`use_exp2_fast` above: the flag is in `DEFAULT_OFF_KERNEL_OPTIONS`, so no stored id
changes while it is False. The spec-selection layer (`_enable_2d_boundary_tile_mask`)
owns the on/off decision per measured kernel body, and its result is part of
`_tiled_cache_key`. Only gfx942 has adopted bodies (the table
`_GFX942_2D_BOUNDARY_TILE_MASK_BODIES`, with a window-width rule for the windowed
body, held to the spec the factory builds by a grid test); every gfx950 launch resolves
it off. A launch of an adopted body therefore resolves a different kernel name and
`_tiled_cache_key` than before. Explicit tuning variants are knob-off unless the knob
axis sets it, and no production stack does.

**Tuning-id migration for gfx950 2D fp8 K and the zero-width KQ pad.** Two
gfx950 2D changes touch stored ids; no such id is stored in this tree.

- fp8 K in LDS (`kv_storage_dtype="fp8e4m3"`, `use_fp8_mfma_qk`) on the 32x32
  QK paths: ids hash the knobs, not the emitted kernel, so these ids keep
  their value. The kernels behind them changed: the non-transposed path (both
  engines) and the transposed path (C++ engine only) read the fp8 K bytes as
  bf16 without `k_scale` and computed wrong scores, and now read fp8 and scale
  it. A stored measurement of such a kernel is of the broken one: revalidate
  and re-measure it.
- A pin that sets `use_kq_lds_pad` with `kq_lds_pad_halves=0` has both knobs
  dropped as inert: a zero-width pad builds the unpadded kernel, so it takes
  that kernel's id. An id recorded with the two knobs kept is no longer
  produced; replaying it raises `PinRefused` (its knobs canonicalize to the
  unpadded id) instead of building anything. Replace it with the unpadded id.

`TUNING_ID_VERSION` is not bumped: a bump re-keys every family's ids, while
here the only kernels that changed under an unchanged id are ones that
computed wrong output, and the dropped zero-width ids are refused already.

`registered_attention_combos(req)` is the multi-engine bench
entry: it probes `ATTENTION_EXECUTION_REGISTRY` for `req.arch` and flattens each
candidate's `sweep_space` (dense, WMMA, and unified tuning). Routing-only
unified path labels are omitted.

**Tier 3 is reserved for opt-in candidates.** Because they outrank every other
tier, that opt-in check is the only thing keeping them off the default path — a
tier-3 candidate whose `support()` forgets it would silently claim all traffic
for its arch. `Capability` cannot express the check (it constrains the request's
**selector**, not its shape), so it stays in the predicate and every tier-3
candidate has to carry it.

## Layout

One module per architecture, each owning its candidates and exporting
`register(route, execution)`: routing labels go on the route registry, anything
with `build` and `bind_torch` on the execution registry too. `__init__.py`
holds the registry assembly (one loop over the modules) and the entry points. gfx942 and gfx950 are split by kernel family:
`gfx{942,950}_dense.py` own the standalone dense kernel's candidates, and
`gfx{942,950}_unified.py` own every candidate that runs the unified tiled
kernels (gfx942 `dense_pipe`, the gfx950 D256 fast path, and each arch's
priority-30 tuning catalog). Both dense modules build their candidates with
`candidate.make_dense_candidate`, and both unified catalogs with
`candidate.make_tuning_candidate`; an arch module supplies only its base spec,
validator, variants and features. The family-neutral machinery (axis
helpers, the walk and sampler, `config_key` / `tuning_id`, `KnobSpace`,
`WavesPerEuSpace` -- `waves_per_eu` as an outer knob and its `_wpe{N}` id
stem, the one kernel field it names --, `make_tuned_candidate`, the
conformance kit) is `rocke.dispatch.tuning` in the platform; attention keeps
only its data and rules: `axes.py` (knob axes, production stacks, held-out
knobs), `dense_rules.py` / `unified_rules.py` (the `KnobSpace` subclasses),
`waves.py` (the WPE values each sweep level tries), and `candidate.py` (the
two factories).
`tests/dispatch/attention/test_tuning_contract.py` runs the conformance kit.

**Adding a tuned family** (any operator, not only attention): follow the
template in the platform `ARCHITECTURE.md` section 14 -- request and tuned
spec in `common.py`, axes as data, a `KnobSpace` subclass with the kernel's
rules, one `make_tuned_candidate` per variant, grid and block owned by the
spec, and a test that calls `assert_tuning_contract`. `common.py` holds what every candidate
shares (request, spec, gates) and imports none of the arch modules, so assembly
order does not matter. `generic.py` is for candidates declaring more than one arch --
the two unified paths and `d256_decode` -- which is not the same as portable:
`d256_decode` lists its arches explicitly, because there is no family wildcard.
Naming a generic target (`gfx11-generic`) is not a wildcard: `listed_arch_for`
admits only the processors whose rows point at it and so share its facts; a
target with facts of its own is covered only when it is named.

The two generic candidates cover every known arch on purpose. They declare every
target with facts of its own (`arches_with_own_facts()`), and `listed_arch_for`
admits each other processor through the generic target its row points at. They
select a **path**, and `attention_unified` picks the concrete backend downstream from the
running device (wave64 MFMA on gfx942/gfx950, wave32 WMMA on gfx1250, the
arch-neutral scalar kernel elsewhere). They are an explicit, tested exception to
the wave-size consistency invariant.

## How to add a new specialized candidate

Follow the `_make_d256_decode_candidate()` pattern in `generic.py`:

1. **Add a cohort predicate** in `kernels/common/attention_unified.py` —
   a pure function of `UnifiedAttentionProblem` that returns `True` for the
   target shape family. This is the single source of truth for membership;
   import it lazily inside the factory to keep `dispatch/` arch-neutral.

2. **Declare a `Capability`** on the candidate: the explicit `arches` it serves,
   its `dtypes`, any head-size or block-size bounds as `ShapeRange`, and the
   `supports_features` it can handle (`causal`, `sliding_window`, `sinks`).
   This is required — `register()` rejects a candidate without one. Anything the
   capability declares must not be re-checked in `support()`.

3. **Add a factory function** `_make_<name>_candidate()` in the module for the
   arch it serves (`generic.py` if it declares more than one).
   The `support()` closure carries only what is left, in order: request errors →
   `_selector_matches` → `supports_native_unified_attention` → cohort predicate →
   path check (`select_path() == "2d"` or `"3d"`).

4. **Register** it from that module's `register(route, execution)`. A new arch module
   also needs one line in `__init__.py` to join the assembly loop.

   Attention has two registries; see
   [Two registries](attention/README.md#two-registries) for which one a
   candidate goes on. Route-only registration hides a candidate from the
   sweeps (`registered_attention_combos` / `attention_sweep_space` /
   `dispatch_attention_all`); `dispatch_attention` and the live benches still
   see it. Give a sweep-only candidate `opt_in=True` and a `sweep_space` that
   returns every variant.

   A new operator family (not a new attention candidate) also exposes the three
   sweep entry points over its registry: `registered_<family>_combos`,
   `<family>_sweep_space`, and `dispatch_<family>_all`, each short-circuiting on
   request errors before delegating to `CandidateRegistry.combos` /
   `sweep_space` / `dispatch_all`. Copy
   `platform/python/rocke/dispatch/families/norm.py`. This is a
   [Definition of Done](../../KERNEL_AUTHORING.md#a-new-kernel-family) item.

   Point `build` at the real builder if the candidate has one. The unified
   paths do not: they return an `AttentionSpec` naming a **path**, and no builder
   consumes that. A standalone kernel like `attention_gfx1250_wmma` returns its
   builder's own spec instead, which is why it can declare `build`, a real
   grid, and a real signature where the unified candidates declare none.

5. **Add CPU-only dispatch tests** in
   `tests/dispatch/attention/test_<name>_wiring.py`. Cover: registration,
   spec_id, algorithm, priority ordering, rejection gates (wrong arch/dtype/
   cohort/path), routing for each target arch, and sweep visibility — an
   opt-in candidate shows up in `registered_attention_combos(req)` but not in
   `dispatch_attention(req)` under `algorithm="auto"`. Use `_PinnedArch` context
   manager to avoid GPU dependency. Call `candidate.admits(req)`, not
   `candidate._supports(req)` — the latter skips the capability prefilter and is
   no longer a complete verdict, which is what the underscore is there to say.
   The coverage invariants in
   `test_declared_coverage.py` apply to the new candidate automatically.

6. **No C++ changes needed.** The dispatcher is Python-only.

## Engine-level selection: the ranker seam

`dispatch_attention(req, *, ranker=None)` chooses among the candidates that
support `req` in two stages:

1. `CandidateRegistry.supported(req)` filters to eligible candidates, already
   sorted ascending by `(priority, name)`.
2. A **ranker** — `Callable[(request, supported) -> reordered]` — reorders them
   best-first; `dispatch_attention` takes `ranked[0]`.

When no ranker is supplied, `priority_ranker` (the identity pass) keeps
registered `(priority, name)` order. A heuristic ranker is a **drop-in replacement** that
scores candidates against problem metadata (or offline benchmark data) and sorts
by score — no change to the registry or candidates. Safety invariant enforced by
the registry: a ranker may reorder or drop candidates but **cannot introduce one
the request does not support** (raises `ValueError`).

This is the **engine-level** half of the intended hierarchical design. The
**per-engine** half is each candidate's `select_spec` (today thin: it records
`(path, head_size, block_size, …)` and defers geometry). A future phase can move
the `_select_*` / `_enable_*` heuristics from
`builders/common/attention_spec_builder.py` into per-engine `select_spec`s so an
engine owns both "am I eligible?" and "how do I tune myself."

Coverage: `tests/dispatch/attention/test_ranker.py`.

## Additive registration (open/closed)

Adding a candidate must not change any existing candidate's `supports()` verdict
or `select_spec()` output. This is an executable invariant in
`tests/dispatch/attention/test_additive_registration.py`: it seeds a **fresh**
`CandidateRegistry` from `attention_candidates()`, registers a throwaway example
engine into that copy (never the shipped singleton), and asserts every
pre-existing candidate's behavior is byte-identical with and without it.

## Per-engine spec_fn (geometry ownership)

The long-run goal is the GEMM shape: each engine builds its own kernel spec
(`platform/python/rocke/dispatch/gemm/bf16_rcr.py` — one `_spec_*` per candidate),
instead of one shared `_tiled_spec_from_problem` cascade of `if` branches.

Migration is incremental — one cohort at a time.

1. **Extract** the cohort's branch from `_tiled_spec_from_problem`
   (`builders/common/attention_spec_builder.py`) into a named
   `_spec_<cohort>(problem)` — a self-contained builder (resolves its own arch /
   spec class). Pure move: byte-identical, no value change.
2. The cascade branch **delegates** to it (`return _spec_<cohort>(problem)`), so
   the shared function shrinks by one branch.
3. If the cohort has a matching dispatch candidate, that candidate **documents
   ownership** of the `spec_fn` (a docstring linkage). Some cohorts have no
   candidate yet (they ride the generic `unified_2d`) — those spec_fns are
   ORPHANS awaiting a future engine; note that in the spec_fn docstring. Either
   way, geometry stays in the **builder layer** — do NOT move it into a candidate.
   The dispatcher still decides only `(path, head_size, block_size)`, and the C++
   parity identity is unchanged (see the top of this doc).
4. **Test** byte-identity + non-interference (see the
   `library/tests/test_per_engine_spec_fns.py` -- table-driven, one entry per
   cohort), then
   GPU-verify the cohort's arch (kernel name / built spec unchanged vs pre-change).

Migrated so far (all builder-layer spec_fns in
`builders/common/attention_spec_builder.py`; `_tiled_spec_from_problem` and
`_tiled_3d_spec_from_problem` are now clean arch dispatchers):
- `_spec_gfx942_fp16_flash` — owned by `attention_gfx942_dense_pipe`.
- `_spec_gfx942_bf16_flash` — ORPHAN (no dispatch candidate yet; routed via the
  generic `unified_2d`). Needs a future `gfx942_bf16` engine.
- `_spec_generic_2d_non_gfx950` — the non-flash 2D residual for EVERY non-gfx950
  arch (gfx942, gfx1201, gfx1151, ...), built from the shared
  `_base_2d_generic_fields` only. ORPHAN.
- `_spec_gfx950_generic` — the shared `_base_2d_generic_fields` plus the
  gfx950-only schedule tail + the D256 gfx950 fast-route override folded in (kept
  behind the `_kau.` module handle for test-steering). The 2D `_spec_field_names`
  guards are gone -- the per-arch split replaced them.
- `_spec_generic_3d` — the shared gfx942/gfx950 3D split-KV fallthrough (one
  function; the `_gfx942_3d_*` helpers self-gate, so no arch split).

Remaining: gfx1250 (2D + 3D) -- still inline early-returns in both cascades,
DEFERRED (no gfx1250 hardware to GPU-verify this pass). The `_kau.` D256
indirection must be preserved by any code that touches the gfx950 override.

## Multi-engine benchmarking: `attention_sweep_space`

The probe that walks opt-in candidates and expands `sweep_space` now lives on
`CandidateRegistry` (`combos` / `sweep_space` / `dispatch_all`). Every operator
family wraps those methods (`registered_*_combos`, `*_sweep_space`,
`dispatch_*_all`). Attention keeps a thin wrapper that yields executable
`AttentionTuningSpec`s (dense and unified alike) rather than the routing-only
unified path labels.

`attention_sweep_space(req)` is the unified 2D/3D slice of that primitive: the
deduped spec of every candidate that supports `req` and carries a `path`. The
prefill benches
(`benchmarks/gfx{942,950}/attention/prefill/benchmark_prefill2d_live.py`) consume
it via the opt-in `--variants sweep` lane — a shared helper
(`benchmarks/common/attention_sweep.py:run_sweep`) that times each launched path
the registry offers and records which engine names mapped to it. Contract tests:
`tests/dispatch/attention/test_sweep_space.py`. The same enumeration for GEMM,
KDA, grouped conv, MoE, and norm is the family `*_sweep_space` /
`dispatch_*_all` wrappers.

**Two sweep levels.** `production` (the default) walks the curated named stacks
exhaustively. Those stacks leave off the knobs the kernels label as dead ends
(`use_q_reread` on gfx950, `use_conflict_free_v` on gfx942). Dead ends are not
`KNOWN_WRONG_KNOBS`; that set is only gfx942 `use_k_hbm_direct`, which stays
out of both levels. `full` is the sampled non-production space: every other
kernel knob, dead ends included. A single gfx942 transposed-x8 geometry has
roughly 16M legal knob settings, so `full` is consumed by sampling:
`tuning_sample` / `seed` (default 256, 0 walks the full stream, a negative
value is refused). Sampling is a
random walk uniform at each knob decision, not uniform over the whole legal
set. `production` ignores `tuning_sample`.

Dense candidates share the level context and have a full knob space
(`dense_rules.py`): production walks the shipped spec plus each declared knob
on its own, full walks the pruned product of every knob. WPE is swept on top
of either level and is part of the `tuning_id`, so an id replays one value.

Every consumer takes `sweep_level` plus `candidate_prefix` / `tuning_id_prefix`:
`run_sweep` (exposed as `--sweep-level` / `--sweep-tuning-sample` /
`--sweep-seed` / `--sweep-candidate-prefix` / `--sweep-tuning-id-prefix` /
`--sweep-limit` on both prefill benches) and the table sweeps under
`benchmarks/gfx950/attention/{decode,prefill}/`.

`benchmarks/common/attention_combo_sweep.py` is the arch-parameterized HW lane:
it walks `registered_attention_combos` for an arbitrary shape grid on gfx942 or
gfx950, launches dense and unified specs through their respective runners,
checks each against an SDPA reference, and streams one JSONL row per config so a
fault loses only the config that caused it. It names no candidate — the set
comes from the registry, so registering a candidate is enough to have it swept.
Host validation (build + verify + lower) runs on `--jobs` worker processes;
isolated GPU runs are spread across `--gpus`; a config whose lowered code
matches one already validated for the shape is a `duplicate` and is not run.
`--list-only` runs on a CPU host; `--limit`/`--offset` make a full run
resumable.

Framework-phase caveat: because geometry is deferred (see below), engines that
route to the same launched path collapse to one timed entry. The decode benches
(`benchmark_decode_live.py`) do **not** yet have a sweep lane — they lack a
variant-loop; adding one is a mechanical follow-up reusing the same shared
`run_sweep` helper.

## DEFERRED — production wiring + heuristic selection

The registry is currently **not load-bearing for GPU execution**. Production runs
through `run_unified_attention_torch` (`kernels/common/attention_unified.py`),
which calls `problem.select_path()` + `_tiled_spec_from_problem()` **directly**,
bypassing `dispatch_attention` / `ATTENTION_REGISTRY`. The dispatcher is exercised
only by these CPU tests and the benches' `prod` / `sweep` lanes.

Two later increments make it load-bearing:

- **Thin routing (low risk):** route `run_unified_attention_torch`'s path choice
  through the registry. The 2d-vs-3d decision is already the same pure
  `select_path()` both sides use, so this is byte-identical by construction;
  geometry still comes from `_tiled_spec_from_problem`.
- **Full engine-owned geometry (larger):** each engine's `select_spec` produces the
  tuned spec, absorbing the relevant `_select_*` branches. If C++ selection parity
  is required, geometry parity is the "separate, larger effort" noted in the
  `attention.py` module docstring ("DEFERRED — arch-tuned block geometry").

Heuristic-driven selection (a real scoring ranker) is independent of the above and
is a drop-in via the ranker seam once a scoring signal exists.

## How to tune `num_segments` for a new cohort

For gfx942 and gfx950 decode, start from the split rule:
[gfx950 §6.1](../builders/gfx950/attention/ALGORITHM.md#61-how-many-segments-the-decode-split-rule)
and [gfx942 §8.3](../builders/gfx942/attention/ALGORITHM.md#83-the-decode-split-rule)
describe it, and the
[3D decode case study](../builders/common/attention_3d_decode/CASE_STUDY.md) has the
replay recipe. Tuning candidate `0` takes the count `_num_segments` picks (the rule's,
where it applies; elsewhere the prefill-derived count, except for the two decode
refinements the ALGORITHM sections list), at the request's `num_cus` or,
without one, the architecture's full-part CU count.

## Attention backward: registry, routing and tuning

`attention_bwd/` is the dispatcher of the SDPA backward families (general,
dense, unified; design doc `platform/dsl_docs/instances/attention_bwd.md`,
sections 8 and 9). It is Python-only. The C++ engine has twins of the backward
kernel builders, but not of this registry, routing, tuning or the recorded
refusal tables (design doc 0.3).

* **Knob registry** (`tuning_common.py`). Every `AttnBwdSpec` tuning field,
  every plan runtime value (`RUNTIME_KNOBS`), every prep / convert tuning
  value (`AUX_KNOBS`) and every split-dQ kernel value (`DQ_KNOBS`) is one
  `KnobAxis` with `choices[0]` the default, its lever family, the funnel stage
  that owns it, its kind (`compile` / `runtime`), its sweep level and its
  numerics class. Values the kernel's emission check (`_not_built`) or the
  plan refuses are registered as `not_built`; values a device probe has not
  cleared are `gated`; neither is ever emitted. `backward_tuning_axes(arch,
  level)` lists the axes and `backward_spec_legality(spec, arch)` is the
  legality (the family validator, the known-wrong values, then the emission
  check). Spec fields the plan derives from a runtime value (`static_scale`
  from `scale_placement`, `lb_interleave` and `lb_mirror` from `lb_order`,
  `xcd_remap` from `xcd_chunk` with the request's `num_xcds`) are plan-owned
  family-7 axes and are never enumerated on their own; the sweep's candidate
  spec mirrors the plan's derivation. `asm_tail_nop` starts at the per-target
  ISA floor (`ASM_TAIL_NOP_FLOOR`). A new backward knob is a defaulted spec
  field (or a plan value) plus one axis here;
  `tests/dispatch/attention_bwd/test_tuning_registry.py` fails if a field has
  no axis.
* **Known-wrong values** (`BWD_KNOWN_WRONG_KNOBS`, the analogue of the
  forward's `KNOWN_WRONG_KNOBS`): per target, knob values that build but are
  known to be wrong, held out of every sweep level, the legality verdicts,
  the tuned tables and the candidates. Empty today (no backward value is
  known wrong); `test_known_wrong_knobs.py` checks that every level excludes
  an entry.
* **Dense and unified registries.** `dense_tuning.py` (one `KnobAxis` per
  dense-only spec field, the shared body's knobs reused from the general
  registry through `body_knobs`, the tuned dense table `DENSE_BWD_TUNED`) and
  `unified_tuning.py` (the unified family's axes, `unified_spec_legality`, the
  tuned page-tile table `UNIFIED_TUNED_PAGE_TILES`, checked at import).
* **Tuned tables** (`gfx942_tuning.py`, `gfx950_tuning.py`; checks in
  `tuned_tables.py`). `GENERAL_TUNED_TABLE` and `DENSE_TUNED` hold measured
  winners (a key enters only when one configuration passed the bench's
  confirm stage on every measured cell of the key); every entry is checked
  when the routing is imported (registered values, plannable on
  representative requests of its key). `GENERAL_PERF_STATUS` /
  `DENSE_PERF_STATUS` are **empty by policy**: a per-class label derived from
  a comparison with another backend is a performance claim and stays out of
  the repository, so every class reads `unverified` and the status is
  information only (it never declines, routes or tunes). The derivation of
  the entries is in the design doc, 9.3.
* **Routing** (`routing.py`). `plan_attention_bwd`: an accepted request goes
  to the dense family when it is dense-eligible and its key is in the tuned
  dense table, else to the general family; `route=` forces one for gate runs.
  `routed_policy()` is the shipped policy plus the tuned tables and the dense
  pack; it serves every request the predicate accepts and the plan builds.
  `plan_attention_bwd_unified` is the separate rocKE paged-KV entry.
* **Candidates and ranker** (`registry.py`, the forward dispatcher's shape on
  `rocke.dispatch.core`). One `KernelCandidate` per (family, arch) in
  `ATTENTION_BWD_REGISTRY` (`general` on every declared target, `dense` on
  gfx942 / gfx950, `unified` on the validated targets), each with a
  `Capability` and the family's exact predicate; `attention_bwd_ranker` puts
  a candidate with a tuned entry for the request first (so the dense family
  wins exactly where `routing.attention_bwd_route` sends the request), then
  the registered order. Entry points: `dispatch_attention_bwd`,
  `dispatch_attention_bwd_all`, `launch_attention_bwd`, `run_attention_bwd`.

* **hipDNN lowering** (`hipdnn.py`, `hipdnn_catalog.py`). The reference of
  the native hipDNN engine `hipkernel:AttentionGeneralBwd`: `from_hipdnn_graph`
  lowers an `SdpaBackward` graph (band, THD tables with per-tensor
  multipliers, stats forms, smallest declared alignment; a graph it cannot
  read raises `HipdnnLoweringError`, the engine's `LOWERING` code),
  `engine_verdict` plans it under `engine_policy()` (the per-arch tuned
  tables, no padding group, no dense pack), and `plan_record` is the engine's
  expected tokens, workspace and launches. `hipdnn_catalog.catalog_rows` lists
  every kernel the engine ships per arch. Its C++ port must apply the same
  rules in the same order. Tests: `tests/test_attention_bwd_hipdnn*.py`.

**Production status: dormant.** Like the forward registry, the backward
dispatcher is not load-bearing for production yet: no provider calls it (the
hip-kernel-provider serves rocKE kernels through the C++ engine, which has the
backward kernel builders but not this dispatcher), so hipDNN backward requests
go to the provider's other engines.
Its callers are the CPU tests (`tests/dispatch/attention_bwd/test_registry.py`,
`test_serving_policy.py`, which plans every accepted case with the shipped
policy and no override). Follow-up: a provider backward
engine that calls `run_attention_bwd` (a C++ port of this routing on top of the
kernel builder twins, or a Python-serving path).

`tests/test_attention_bwd_dispatch.py` checks that every accepted case-table
request gets exactly one family and never the dense one when ineligible.

## Testing (CPU-only, no GPU)

```bash
python -m unittest discover \
    -s library/tests/dispatch/attention -p "test_*.py" -v
```

Dispatch tests are CPU-only. Cardinality checks walk the reduced tuning space
and take longer than the wiring tests.
