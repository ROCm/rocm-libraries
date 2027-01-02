# rocKE Dispatch

`rocke.dispatch` owns operator-to-kernel selection: routing one request to one
kernel, enumerating every eligible kernel and configuration for a sweep, and
naming each selection with a stable identity. It does not benchmark or collect
performance evidence; benchmark harnesses live under `rocke.benchmark` and
`library/benchmarks`. The design is in [ARCHITECTURE.md](ARCHITECTURE.md).

## Layout

```text
rocke/dispatch/
  core.py          # request / candidate / registry / result / identity contracts
  __init__.py      # public dispatch exports
  tuning/          # shared machinery for tuned (sweepable) candidates
    axes.py        #   KnobAxis and the helpers that declare a knob space
    walk.py        #   sweep levels, pruned depth-first walk, sampler
    identity.py    #   config_key / tuning_id
    space.py       #   KnobSpace: canonicalize, default, stream, sample, find
    waves.py       #   WavesPerEuSpace: waves_per_eu as the outer knob
    candidate.py   #   make_tuned_candidate and pin resolution
    spec.py        #   TunedSpec / TunableRequest protocols
    testing.py     #   assert_tuning_contract, the conformance kit
  gemm/
    common.py      # GEMM request / selector helpers
    support.py     # GEMM config and shape support predicates
    binding.py     # GEMM launch bindings
    fp16_rcr.py    # UniversalGemm FP16 RCR
    bf16_rcr.py    # UniversalGemm BF16 RCR
  families/
    moe.py  norm.py
```

Tests live under `platform/tests/dispatch/dispatch_tests/` (`core/`, `gemm/`,
`moe/`, `norm/`, `tuning/`).

Families whose predicates import arch-specific kernel modules live in the
library tree and use the same `core.py` contracts and coverage invariants:

- `library/dispatch/attention/` — SDPA. Per-arch modules (`generic.py`,
  `gfx942_dense.py`, `gfx942_unified.py`, `gfx950_dense.py`,
  `gfx950_unified.py`, `gfx1250.py`), the attention knob space (`axes.py`,
  `dense_rules.py`, `unified_rules.py`, `waves.py`, `candidate.py`), `bindings.py`, and
  `__init__.py` with the registries and entry points. It keeps two registries:
  a route registry that production selects from (it includes path labels with
  no builder) and an execution registry that sweeps enumerate. See
  `library/dispatch/AGENTS.md` and `library/dispatch/attention/README.md`.
- `library/dispatch/kda/` and `library/dispatch/gdn/` — chunkwise KDA and GDN,
  separate families (gated delta-rule recurrences, no code shared with SDPA).
  See `dsl_docs/instances/kda.md`.
- `library/dispatch/grouped_convolution.py` — grouped convolution.

## Current Scope

The two UniversalGemm cases (FP16 and BF16 RCR) and the moe / norm families
are implemented over the portable instance builders; each defines its
normalized request, registry, and declared per-candidate coverage.

```python
from rocke.dispatch import GemmRequest, dispatch_gemm_fp16, dispatch_gemm_bf16

result = dispatch_gemm_fp16(GemmRequest(M=4096, N=4096, K=4096, arch="gfx950"))
result_bf16 = dispatch_gemm_bf16(
    GemmRequest(M=4096, N=4096, K=4096, arch="gfx950", dtype="bf16")
)

print(result.kernel_id.selection_key)
print(result.candidate.name)
print(result.grid, result.block)
```

Most candidates offer one configuration per request. Attention's dense and
unified tuning candidates are the first **tuned** candidates: each is one
geometry variant whose configuration is a point in a knob space
(see [Tuned candidates](#tuned-candidates)).

### gfx1201 FP16 RCR selection

Automatic FP16 selection on **gfx1201 only** tries the `direct_a` palette
first and falls back to the declared `compv4` palette, both in
`gemm/fp16_rcr.py`. `GemmRequest.dims()` exposes `output_elements = M * N`
alongside `M`, `N`, and `K`, so coverage manifests carry the output-area bounds.
Selection is a pure function of the request; it never probes a GPU or timings.

A request is in the direct-A domain when K is a multiple of 16 and long
enough for its output band, and the A, B and C byte spans (M and N rounded up
to whole tiles) are each below 2 GiB. M and N need not divide the tile, and K
need not be whole tiles: partial tiles are part of the pipeline. A packed
request whose K is a multiple of 8192 is classed by the second table first.
The classes are exclusive and are read top to bottom:

| Class | Tile M×N×K / waves | Constraint |
|---|---|---|
| Split 4 | 16×16×128 / 1×1, 4 split-K groups | 2¹⁰ ≤ output ≤ 3·2¹², M and N ≥ 16, M ≤ 896, no 16 KiB stride, and K ≥ 2048 (K ≥ 768 up to 2¹³ outputs) |
| Split 4 wide | 32×32×64 / 1×1, 4 split-K groups | the same with K ≥ 4096 and 3·2¹² < output ≤ 2¹⁵; from K 2048 where M and N ≥ 64 and output ≥ 2¹⁴ |
| Split 2 wide | 32×32×64 / 1×1, 2 split-K groups | the same with K ≥ 4096 and 2¹⁵ < output ≤ 2¹⁶ |
| Split 2 | 32×32×128 / 2×1, 2 split-K groups | the same with K ≥ 4096 and 2¹⁶ < output ≤ 2¹⁷; 2048 ≤ K < 4096 with M and N ≥ 64 and 2¹⁵ < output ≤ 2¹⁶; or 897 ≤ M ≤ 1500 with N in 48..64, K ≥ 4096 and output ≤ 2¹⁷ |
| Split 4, 48 wide | 48×48×32 / 1×1, 4 split-K groups | 897 ≤ M ≤ 1500 with N in 33..47, K ≥ 4096, output ≤ 2¹⁷, no 16 KiB stride |
| Deep 16 | 64×16×256 / 4×1, grouped-M 8 | K ≥ 2048, 2¹⁴ ≤ output ≤ 2¹⁶, M and N ≥ 64, no 16 KiB stride, outside the Split classes (M > 896) |
| Deep 32, many rows | 64×32×128 / 4×1, grouped-M 16 | M > 1500, N in 33..64, K ≥ 4096, output ≤ 2¹⁷, no 16 KiB stride |
| Deep 32 | 64×32×128 / 4×1, grouped-M 16 | K ≥ 2048, 2¹⁶ < output ≤ 2¹⁸, M and N ≥ 64, M not in 65..85, no 16 KiB stride |
| Micro | 16×16×128 / 1×1, stagger 4×1 | output ≤ 2¹⁶, K ≥ 64 |
| Tiny | 32×32×128 / 2×1 | output ≤ 2¹⁷ and K ≥ 64, or the Deep 32 band with M in 65..85 |
| Small, short K | 64×64×64 / 4×1 | output ≤ 2¹⁹, 48 ≤ K < 128 |
| Narrow 48 | 128×48×64 / 4×1, grouped-M 8 | K ≥ 128, output > 2¹⁸, M ≥ 8·N, N > 64 and N rounded up to 64 at least 15% above N rounded up to 48 (N in 65..96 or 129..144) |
| Small | 64×64×64 / 4×1, grouped-M 8 when M ≥ 8·N | K ≥ 128 and `ceil(M/128)·ceil(N/64)` in 1..48 or 65..80 |
| Tall | 128×64×64 / 4×1, grouped-M 8 | M ≥ 8·N, below the tall Wide 96 sizes |
| Low 192 | 192×48×64 / 4×1, grouped-M 8 | output > 2¹⁸, M in 129..192 |
| Wide 96 | 128×96×64 / 4×1 | M ≥ 8·N with K ≥ 9200 and output ≥ 2²², or K ≥ 10240 and output ≥ 3·2¹⁹, or N a multiple of 96 and output ≥ 2²⁰ |
| Wide 128 | 128×128×32 / 4×1 | K ≤ 1024 and output ≥ 2²² |
| Default | 128×64×64 / 4×1 | everything else with K ≥ 128 |

All use LDS swizzle, grouped-M 4 unless noted, and stagger 8×1 unless noted.
The stagger and the raster interact: on the one-wave 16-wide tile, eight
phases with grouped-M 4 run far behind on some outputs of many rows whose
columns leave a partial second column tile (N in 17..31), and changing either
one removes it. Micro therefore runs four phases, which is level or ahead on
every other output measured; dropping the raster instead costs outputs of
many columns. The class
edges are measured. Short K loops do not amortise the prologue. The 64×64 and
128×64 tiles trade places with the number of 128×64 workgroups the output
makes against the 64 compute units, not with the output size. From a long K
on, the 128×64 tile falls behind on some row strides and the 96-wide one does
not. A large tall output takes the 96-wide tile from a shorter K: on every N
measured the tall 128×64 tile fell well behind there, by more the larger the
output.

The Deep, Narrow 48, Low 192 and Wide 128 classes come from timing every tile
the pipeline admits (327 of them) on 120 random and framework-sized shapes,
and each held on shapes drawn after its rule was fixed. A long K loop over a
small output wants more workgroups than the square tiles make and fewer K
trips: a narrow B tile with a 256- or 128-element K step. A partial tile is
worth a tile of its own where it is a large share of the work: an M that
leaves the second row of 128-row tiles mostly empty, and a tall output whose
few columns pad a third more on 64-wide tiles. A short K loop over a very
large output takes the widest B tile at half the K step. Each stops where it
was measured to stop helping: Deep on a 16 KiB stride and below 64 rows or
columns, Deep 32 where M leaves the second row of its 64-row tiles at most a
third full (the 32-row Tiny tile is ahead there), Wide 128 on a tall output,
and Low 192 inside the workgroup bands of the 64×64 tile, which has no mostly
empty row there.

The Split classes are the `split_k` trait of the pipeline: several groups of
waves in one block, each over its own part of K, summed through LDS before C
is stored. A long K loop over an output of a few thousand elements launches
too few waves to fill the 64 compute units, and no unsplit tile changes that;
splitting K multiplies the waves in the same launch, with the same arguments
and grid. A one-wave tile shares its B tile with no other wave, so it reads B
straight into registers as it reads A, and its K loop has no LDS traffic and
no barrier; four groups of the 16-row tile, then of the 32-row tile, are
ahead up to 2¹⁵ outputs and two groups of the 32-row tile up to 2¹⁶. Above
that the two-wave tile, which shares B through LDS, is ahead to 2¹⁷, where
the machine is full without splitting. Below K = 4096 the unsplit kernel is
within a launch's fixed cost on most outputs. The exceptions are measured:
the smallest outputs gain from K = 768, the 16-row tile's outputs from
K = 2048, and so do the outputs the Deep 16 tile used to take with both
sides from 64, where four groups of the 32-row tile (to 2¹⁵ outputs) and two
groups of the two-wave tile (above) were ahead of it on every shape. Many
rows of A under a few columns do not gain from the one-wave split tiles: by
1024 rows they were level with the unsplit tile on average and some shapes
ran half as fast again, so those classes stop at 896 rows; the same shape on
its side (N long) does gain. With more rows, under 33 to 64 columns, the
four-wave 64×32 tile is ahead beyond 1500 rows. Up to 1500 rows two groups
of the two-wave tile are ahead from 48 columns, and below 48 four groups of
a 48-wide one-wave tile, which covers the columns with a single tile; below
33 columns no tile was consistently ahead of the one-wave 16-wide one. The
bands come from timing
42 kernels on 130 random shapes, the K and row extensions from 420 more;
each was checked on shapes drawn afterwards. A split kernel's C can differ
from the unsplit kernel's in the last bit (the partial sums are added in
another order).

A row stride that is a multiple of 8192 elements (16 KiB) makes the 16 rows
of one A fragment load alias in the caches. The split kernels lose far less
to it than the unsplit ones, so a request with such a stride, with at least
2¹⁰ outputs, takes a class by its output, read left to right, where one was
measured ahead. The rows are those of the stride: K for a packed request,
and the larger multiple when the two strides differ:

| Rows (K) | Class by output |
|---|---|
| 16 KiB (8192) | Split 4 to 3·2¹²; Split 4 wide to 2¹⁸ |
| other odd multiples (24576, 40960, …) | Split 4 to 3·2¹²; Split 4 wide to 2¹⁶; Split 2 to 2¹⁸. With M > 896, Split 2 throughout |
| multiples of 32 KiB (16384, 32768, …) | Split 4 to 3·2¹²; Split 4 wide to 3·2¹³; Split 2 to 2¹⁶. With M > 896, Split 2 throughout. Deep 32 for 2¹⁷ < output ≤ 3·2¹⁶ with M and N ≥ 160 and not both multiples of 64 |

The output each multiple stops at is measured: on rows of a 32 KiB multiple
every split kernel is far behind above 2¹⁶ outputs, and the one-wave tiles
fall behind on some shapes from 3·2¹³; on the other odd multiples the
two-wave split tile is behind from 2¹⁸. The table comes from 570 shapes
drawn in five rounds, K from 8192 to 65536, each round checking the rules of
the one before, and held on 120 shapes drawn after it was fixed. The shapes
it can lose on have one side of 33 to 47 on rows of a 32 KiB multiple, or
many rows over that few columns; no stagger or raster setting of a split
tile recovers them, and neighbouring shapes gain.

Two more cases follow the same table. An output with one side of 7 to 15
takes Split 4 up to 2¹⁷ outputs, whatever the multiple. A request whose
stride is such a multiple but not its K follows the table from K 2048 and up
to 2¹⁷ outputs; above that the unsplit tiles are level or ahead. Both held
on shapes drawn after they were fixed, the second with both strides and with
only one of them on such a multiple.

Above those outputs such a request takes the unsplit Small tile up to 2¹⁹
outputs and the Wide 96 tile above, but with a K stagger made for the
aliasing. The usual eight phases one K tile apart keep the workgroups within
512 elements of each other, so they all read the columns that alias. Above
2¹⁷ outputs they are instead spread over the whole 16 KiB period: four
phases 2048 elements apart where the output has at most 16 column tiles, and
32 phases 256 apart where it has more. Either setting is behind on the other
kind of output, and the eight adjacent phases are behind on both. The
two-wave Tiny tile takes the same stagger from 2¹⁶ outputs; the 64×32 tile
gains nothing from it. Both strides have to be on such a multiple: with only
one, the long stagger gains nothing and loses on some shapes. The phase
follows the launch index. Taken from the tile's row and column instead, in
any combination measured, it is behind on most shapes. With the long
stagger the unsplit tiles are ahead of every split kernel above 2¹⁸ outputs
on rows of exactly 16 KiB, and ahead of the K-64 LDS tiles on the outputs
those divide between 2¹⁸ and 2²¹. The rule held on 88 shapes above 2¹⁷
outputs drawn after it was fixed, 18 of them outputs the LDS tiles divide.

A packed request whose M and N are multiples of 64 goes to the long-stride
compv4 band below up to 2¹⁸ outputs and above 2²¹. A request with such a
stride that none of the above takes (a K under 2048 on a stride that is not
K, a side under 7) keeps the unsplit tiles with the usual stagger, and is
slower than the same request at a stride that does not alias.

`GemmRequest(lda=..., ldb=...)` gives the row strides of A and B in elements
(0, the default, is packed). A request with a stride other than K is served
only by direct-A, with the same tile and `row_strides` set; its kernel takes
`(lda, ldb)` after K and the binding passes them. Padding a 16 KiB stride
this way puts the request back in the measured classes.

When no class and no other candidate's tile takes the request, the
last-resort direct-A candidate (64×64×64) serves it. It is correct for any M
and N with K a multiple of 16 and is not tuned.

Outside that domain the ordered compv4 bands are:

| Band | Tile M×N×K / wave grid | Additional constraints |
|---|---|---|
| Short K=32 | 128×128×32 / 2×4 | `K <= 32`; stores before WMMA |
| Long contiguous-row stride | 128×128×64 / 2×4: grouped-M 8 without stagger from 2²¹ outputs, grouped-M 4 with stagger above 2¹⁸; then 64×64×64 / 2×2, grouped-M 8 without stagger above 2¹⁸ outputs | K a multiple of 8192 (a 16 KiB row stride): rows alias in the caches, so the K-32 tiles and direct A reads are the slow choices there |
| Small output | 64×64×64 / 2×2 | output area ≤ 3·2¹⁸ |
| Medium output | 128×128×64 / 2×4 | 3·2¹⁸ < area ≤ 2²⁰ |
| Large output, long K | 256×128×32 / 4×2 | 2²² < area < 2²⁴; 4096 ≤ K < 8192 |
| Large wide output | 128×256×32 / 2×4 | same area band; M ≤ 2048, N ≥ 4096; 2048 ≤ K < 4096 |
| General aligned output | 128×128×32 / 2×2 | exact tile divisibility |
| Alignment alternatives | 64×64×64, 128×128×16, then 32-wide tiles | first exactly dividing tile |

The compv4 palette starts at K ≥ 32; K=16 retains the legacy `mem` selection.
All bands require exact M/N/K tile divisibility and keep padding disabled.
The larger double-buffer tiles explicitly enable `lds_db_allow_1wg`; both
buffers, including every padded row, must fit the 64 KiB device budget.
The common traits are LDS swizzle, stores after WMMA, grouped-M 4 and stagger
8×4. Medium reductions with 1024 ≤ K < 2048 and the large-wide band instead
use grouped-M 8 without stagger. The longer-K medium band retains stagger.
Compv4 candidates set `global_addressing="auto"`, whether selected
automatically or pinned, except the K16-tile and short-K32 candidates: the
two-path kernel measured slower there, so they keep `"legacy"`. The legacy
`mem` pins are unaffected.

The existing explicit `rdna_wmma_default` and `rdna_wmma_32x32` pins keep their
original `mem` specs. Other architectures are unchanged. BF16 on gfx1201 takes
the same direct-A classes and last-resort candidates (`gemm/direct_a.py` is
shared by both families; the kernel differs only in the matrix atom) and keeps
its `mem` candidates outside them: there is no BF16 compv4 palette.
Candidates outside a declared band are rejected even when pinned;
the registry's normal priority and divisibility checks choose the next candidate.

### Declared coverage and the arch gate

Every candidate declares a `Capability`: the exact `gfx` targets it was built
for, its dtype and layout, and any shape bounds expressible as data. This is
mandatory — `register()` rejects a candidate whose capability is `None`, since
an undeclared candidate is invisible to `for_arch()` and `coverage()` and would
make both answer by omission.

That declaration is the arch gate. Without one, an RDNA/WMMA candidate would report
support on a CDNA arch (its spec rebuilds wave64 and a 16x16x16 MFMA atom that
also exists on CDNA), wrongly out-ranking the intended CDNA candidate. The
regression is pinned by `dispatch_tests/gemm/test_arch_family_gate.py`, the GEMM
family-wide invariants by `dispatch_tests/gemm/test_capability.py`, and the same
invariants for moe / norm by `dispatch_tests/core/test_declared_coverage.py`.

The gate is an explicit arch list rather than a `cdna`/`rdna` label, for two
reasons. Family does not imply wave size — gfx1250 is CDNA at wave32 — so a
family gate would admit a wave32 target into wave64 MFMA kernels. And the right
list is per candidate, not per family: bf16's cshuffle path runs on gfx90a where
fp16's does not, and the bf16 decode candidate needs a deep-K atom that exists
only on gfx950.

A candidate's declared arches must agree on wave size, with two named
exceptions: the 30 `norm2d` candidates and attention's two `unified_*` path
candidates, neither of which bakes a wave size into its geometry. See
ARCHITECTURE.md section 10.

Capability is a prefilter, not the whole answer. Ask `candidate.admits(req)` for
the complete verdict:

```python
ok, why = candidate.admits(req)   # capability, then the residual predicate
```

`_supports()` is the residual predicate alone. Since it no longer re-checks arch
or dtype, it is not a complete gate; the underscore marks it as private so that
calling it directly reads as the violation it is.

### Identity

`KernelId` is the stable identity used by compile caches, manifests, logs, and
benchmark records. It includes the operation family, candidate, algorithm,
`spec_id`, target arch, ABI version, request hash, spec hash, and — for a tuned
spec — its `tuning_id`. It exposes two keys because they answer different
questions:

- `compile_key` — `arch:abi_version:spec_hash`. Identifies the compiled binary.
  Problem-independent, so every request that selects the same spec shares one
  compile. This is what an HSACO cache should key on.
- `selection_key` — every field, including the request hash. Identifies the
  routing decision, which is what tuning records and dispatch logs index by.

`spec_hash` hashes the spec's explicit `identity()` payload when it defines one
(so wrapper metadata such as a debug switch stays out), and every dataclass
field otherwise. `cache_key` is a deprecated alias for `selection_key`.

### Lookup without dispatching

`CandidateRegistry` answers three questions that need no request:

```python
registry.get("universal_gemm_fp16_cdna_mem")   # by name
registry.resolve(kernel_id)                    # by persisted id, ABI-checked
registry.coverage()                            # JSON manifest of what is registered
```

`resolve` is the replay path for the candidate: it rejects a `KernelId` whose
`abi_version` no longer matches the registry, so a tuning record from an older
build fails loudly instead of binding to a kernel whose kernarg layout has
since changed. For a tuned spec, the configuration replays from its
`tuning_id` and knobs (below).

### Every kernel and configuration: sweeps

```python
from rocke.dispatch.tuning import configure_sweep

configure_sweep("production")            # curated set; "full" = whole knob space
for result in registry.iter_dispatch_all(req, kernel_id=kernel_id_fn, sample=0):
    kernel = result.build()
    ...
```

`iter_combos` / `sweep_space` / `iter_dispatch_all` walk the whole registry,
probe opt-in candidates by pinning their own `algorithm` / `spec_id`, and expand
each candidate's `sweep_space` — or, with `sample > 0`, draw that many specs per
candidate from its full space (a negative `sample` is refused). Production
`dispatch_*` never sees an opt-in candidate; one refuses an unpinned request
with a reason that names both selectors it needs. Each result's stored request
is pinned to its spec (`core.pin_to_spec`), so `request_hash` differs per
configuration and the stored request reselects exactly what ran; a spec with
no `tuning_id` resets the request's `tuning_id` / `tuning_knobs` to
`"auto"` / `()`, so a stale pin is never carried along. Attention wraps these
as `iter_dispatch_attention_all(req, sweep_level=..., tuning_sample=...)`.

## Tuned candidates

A tuned candidate is one registered **variant** (a geometry) plus a **knob
space** its configurations are drawn from. Its specs carry:

```text
tuning_id  = "{stem}@{config_key}"   # stem: the family's display name
config_key = hash(TUNING_ID_VERSION, ABI, arch, path, variant_id, knobs,
                  fingerprint(the variant's defaults))
knobs      = the canonical knob dict: fields set away from the default spec
```

The stem defaults to the variant id; attention shows the occupancy hint too
(`{variant_id}_wpe{N}`). Pins match on `config_key` only.

`config_key` covers that explicit list, not the spec's fields, so it is the
same on every problem the variant admits; `identity()` / `spec_hash` name the
problem-bound binary. Requests pin a configuration with two fields:

```python
from dataclasses import replace

pinned = replace(req, algorithm=cand.algorithm, spec_id=cand.spec_id,
                 tuning_id=row["tuning_id"], tuning_knobs=row["knobs"])
spec = cand.select_spec(pinned)      # rebuilt from the knobs, checked against the id
```

`tuning_knobs` is validated when the request is built. Pins are matched on the
`config_key` suffix, not the display stem. A bare `tuning_id` resolves only
within the production set (dispatch never searches the full space); `"auto"` is
the variant's default spec. A pin that no longer resolves -- removed variant,
unknown id, knobs that no longer reproduce the key -- raises
`rocke.dispatch.PinRefused` with the reason and never falls back to another
kernel. Because the key includes a fingerprint of the defaults the knobs are
relative to, a changed default refuses old pins instead of silently building a
different kernel. Adding a declared default intentionally has the same effect:
validate the replacement tuning ids and remove the old ids from the external
tuning store. The refusal reports the stored and newly canonicalized ids; it
never adopts the replacement. A long-lived cache should also store `spec_hash` and treat a
mismatch on replay as a miss (ARCHITECTURE.md section 11.1). Knobs that compile to the default are dropped and
illegal ones are refused with a reason, so one kernel has one id however it was
reached (sweep, sample, knob pin, or id). Knob values are converted to the type
their axis declares: `True` and `1`, or `2` and `2.0`, compare and hash equal,
so they name one configuration, and a value with no lossless conversion is
refused.

Everything above comes from `rocke.dispatch.tuning`, which names no kernel
field. What a family needs beyond its axes is a `KnobSpace` hook:

- `validate(base, kernel)` is the legality gate for anything the kernel's own
  validator does not model; it also prunes the walk. Attention's gfx950 2D
  space uses it for the LDS budget (a padded K slot that holds Q is refused
  earlier, by the kernel spec itself).
- `outer_knob` with `outer_values(base, level)` and `outer_default(base)`
  names one field that is cheap to sweep on top of every knob set: the walk
  checks a knob set once and only rebuilds it per outer value, so the drop
  rules must not read it, except for the knobs a space names in
  `outer_dependent_knobs` (GDN decode's `row_loads` restates auto's order at
  some `waves_per_eu` values only): a knob set holding one is canonicalized
  again at every outer value. A space whose outer knob is `waves_per_eu`
  (attention, GDN decode) subclasses `WavesPerEuSpace` (`waves.py`); a space
  without one sweeps nothing extra.
- `stem(kernel)` / `stem_prefix()` give the display part of the id
  (`variant_id` by default) and the prefix a bare id must carry to be looked
  up.

A family writes its axes as data, a `KnobSpace` subclass with its kernel's
rules, and one
`make_tuned_candidate(...)` per variant, then checks it with
`assert_tuning_contract`. ARCHITECTURE.md section 14 is the step-by-step
template; `platform/tests/dispatch/dispatch_tests/tuning/test_tuning_template.py`
is a complete toy family in one file.

## Run Tests

No-GPU dispatch tests (platform, then library):

```bash
cd dnn-providers/hip-kernel-provider/rocke
PYTHONPATH=platform/python python -m pytest platform/tests/dispatch -q
cd library && PYTHONPATH=../platform/python:. python -m pytest tests/dispatch -q
```

Runtime tests in `dispatch_tests/gemm` are GPU-gated and skip when no ROCm GPU
is visible.

Broader no-GPU regression checks:

```bash
cd dnn-providers/hip-kernel-provider/rocke/platform
PYTHONPATH=python python tests/test_rocke.py
PYTHONPATH=python python -m pytest tests/instances/test_rocke_multiarch.py -k TestGfx950ByteIdentical
PYTHONPATH=python:tests/instances python -m rocke_ir_parity_harness \
  --check tests/golden/rocke_representative_ir_sha256/
```

## Onboard A New Operator Family

1. Add an operator package, for example `rocke/dispatch/<family>/` (or
   `library/dispatch/<family>/` when its kernels live in the library).
2. Keep shared request and selector helpers in `<family>/common.py`, and
   support predicates in `<family>/support.py`, split into config support
   (arch, dtype, tile, wave shape, MMA/WMMA availability, LDS, pipeline) and
   request support (runtime shape, layout, fusion).
3. Add one case module per stable dispatch surface (`gemm/bf16_rcr.py`) or per
   architecture lane (`gfx950.py`) once the family has earned one
   (ARCHITECTURE.md section 8).
4. Register candidates with `name`, `family`, `algorithm`, `spec_id`,
   `abi_version`, `priority`, a `Capability`, and the
   support / select / build / signature / grid / block / sweep hooks.
5. If the kernel has knobs worth sweeping, build its candidates on
   `rocke.dispatch.tuning` instead of writing those hooks
   (ARCHITECTURE.md section 14).
6. Return a `DispatchResult` with a `KernelId` from `core.make_kernel_id`.
7. Add operator-local tests under `platform/tests/dispatch/dispatch_tests/<family>/`
   (or `library/tests/dispatch/<family>/`), including `assert_tuning_contract`
   for tuned candidates.

## Onboard A New GEMM Case

For a new GEMM case, such as BF16 RCR, add `gemm/bf16_rcr.py` and
`dispatch_tests/gemm/test_bf16_rcr.py`, and reuse:

- `GemmRequest` from `gemm/common.py` if the request shape is compatible;
- `selector_matches` from `dispatch/core.py` for `algorithm` / `spec_id` filtering;
- `GemmSupportQuery`, `gemm_config_supported`, and `request_shape_supported`
  from `gemm/support.py` when the support model matches UniversalGemm.

Add a case-local ABI version, for example:

```python
GEMM_BF16_RCR_ABI_VERSION = "hipkg-gemm-bf16-rcr/v1"
```

Do not put case-specific ABI constants or request fields in `dispatch/core.py`.
