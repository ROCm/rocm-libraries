# Small Ops, Reductions, Norms, Transpose, Quantization, And MoE Infra

This page covers every kernel that lives outside the GEMM / attention /
convolution paths -- the "small-op" surface that grew through
of the CK Tile parity roadmap.

The instance modules live under `instances/common/` (cross-arch builders);
arch-specialized matrix-core bodies live in the per-arch dirs
(`instances/gfx942/`, `instances/gfx950/`, `instances/gfx1151/`,
`instances/gfx1201/`). The `instances/<name>.py` paths below are basenames
under `instances/common/`; public symbols are re-exported from
`rocke.instances`.

Pre-roadmap kernels:

- `instances/elementwise.py`
- `instances/reduce.py`
- `instances/layernorm2d.py`
- `instances/rmsnorm2d.py`
- `instances/transpose.py`

composition of existing primitives:
- `instances/img2col.py` -- CK Tile `04_img2col`
- `instances/pooling.py` -- CK Tile `36_pooling`
- `instances/permute_nd.py` -- CK Tile `06_permute`
- `instances/batched_transpose.py` -- CK Tile `35_batched_transpose`
- `instances/gemm_multi_d.py` -- CK Tile `19_gemm_multi_d`
- `instances/gemm_multi_abd.py` -- CK Tile `22_gemm_multi_abd`
- `instances/elementwise.py` (ext) -- silu / swish / tanh / sigmoid /
 quick_gelu unary + swiglu / geglu binary
- `instances/reduce.py` (ext) -- min / prod combiners

quantisation:
- `instances/smoothquant.py` -- CK Tile `12_smoothquant`
- `instances/moe_smoothquant.py` -- CK Tile `14_moe_smoothquant`
- `instances/add_rmsnorm2d_rdquant.py` -- CK Tile `11_add_rmsnorm2d_rdquant`
- `instances/topk_softmax.py` -- CK Tile `09_topk_softmax`

MoE infrastructure:
- `instances/moe_sorting.py` -- CK Tile `13_moe_sorting`

StreamK + flat / contraction GEMM variants:
- `instances/streamk_gemm.py` -- CK Tile `40_streamk_gemm`
- `instances/flatmm.py` -- CK Tile `18_flatmm`
- `instances/batched_contraction.py` -- CK Tile `41_batched_contraction`

FP8 / BF8 / i4 / MX quantised GEMM:
- `instances/block_scale_gemm.py` -- CK Tile `38_block_scale_gemm`
- `instances/mx_gemm.py` -- CK Tile `42_mx_gemm`

 also extends `helpers/atoms.py` with four FP8 / BF8 MFMA atoms
(``fp8_16x16x32``, ``fp8_32x32x16``, and their bf8 siblings); see
``primitives/intrinsics_and_primitives.md`` for the lane layouts.

fused MoE forward:
- `instances/fused_moe.py` -- CK Tile `15_fused_moe`
 - `build_moe_gather` -- pre-sort -> per-bucket gather
 - `build_moe_silu_mul` -- SwiGLU activation fusion
 - `build_moe_topk_weighted_reduce` -- atomic-accumulate scatter
 - `FusedMoeLauncher` -- call-graph descriptor for the
 full moe-sort -> gather ->
 per-expert GEMMs -> reduce
 pipeline (per-expert GEMMs
 compose with the existing
 ``block_scale_gemm`` /
 ``universal_gemm`` builders).

FMHA expansion -- see ``instances/attention.md`` for
the full per-variant breakdown:
- `instances/_fmha_common.py` -- shared scaffolding
- `instances/fmha_varlen.py` -- CK Tile `01_fmha` varlen
- `instances/fmha_appendkv.py` -- CK Tile `01_fmha` appendkv
- `instances/fmha_paged_prefill.py` -- CK Tile `01_fmha` pagedkv_prefill
- `instances/fmha_splitkv_decode.py` -- CK Tile `01_fmha` splitkv
- `instances/fmha_head_grouping.py` -- CK Tile `01_fmha` head_grouping
- `instances/fmha_bwd.py` -- CK Tile `01_fmha` bwd
- `instances/fmha_fwd_fp8.py` -- CK Tile `01_fmha` fp8

Helpers:

- `helpers/rotary.py` -- RoPE primitives (interleaved + half)
- `helpers/rng.py` -- Philox4x32-10 RNG for dropout
- `helpers/attention.py` (ext) -- alibi-bias-log2, alibi-bias-matrix,
 custom-mask helpers

Sage attention quant variants + sparse attention --
see ``instances/attention.md`` for the full per-variant breakdown:
- `instances/sage_attention.py` -- CK Tile ``49_sageattention``
 (fp16_bf16 / fp8_bf16 / i8_fp8_bf16 / i4_fp8_bf16 quant variants)
- `instances/sparse_attention.py` -- CK Tile ``50_sparse_attn``
 (jenga block-sparse + VSA variable-size sparse)

Helpers:

- `helpers/qk_scale.py` -- per-head / per-block Q+K scale loaders
- `helpers/codebook.py` -- i8 / i4 -> fp8 codebook dequant chains
- `helpers/sparse_iter.py` -- block-sparse bitmap + VSA LUT K-iterators

These kernels use the "small-op" helper layer more than the GEMM-shape layer.

Common helpers:

- `helpers/spec.py`
- `helpers/io.py`
- `helpers/sweep.py`
- `helpers/reduction.py`
- `helpers/tensor_view.py`
- `helpers/distribution.py`
- `helpers/quant.py` -- : f32 <-> {i8, fp8e4m3, bf8e5m2}
- `helpers/scan.py` -- : block histogram + exclusive scan
- `helpers/persistent.py` -- : persistent-grid pattern
- `helpers/streamk.py` -- : StreamK tile partitioner
- `helpers/i4_dequant.py` -- : packed-i4 unpack + dequant
- `helpers/mx_scale.py` -- : OCP MX E8M0 shared exponent
- `helpers/preshuffle.py` -- : preshuffled-B tile-major layout
- `helpers/gather_scatter.py` -- : per-token indirect address
 calculation (gather-by-bucket-row +
 scatter-by-token + ``SortedTokenIds``
 / ``SortedWeights`` load helpers)
- `helpers/rotary.py` -- : rotary position embedding
 (interleaved + LLaMA-half layouts)
- `helpers/rng.py` -- : Philox4x32-10 RNG for dropout
- `helpers/qk_scale.py` -- : per-head / per-block Q+K scale
 loaders for Sage attention
- `helpers/codebook.py` -- : i8 / i4 -> fp8 codebook dequant
 chains for the Sage int variants
- `helpers/sparse_iter.py` -- : block-sparse bitmap + VSA LUT
 K-iterators for sparse attention

## Common Pattern

Most small ops follow:

```text
1. Define a compact spec dataclass.
2. Validate dtype, op, vector width, block size, and row size via IOSpecRule.
3. Build a simple ABI with pointers and shape args (SignatureBuilder).
4. Use one CTA per row or one CTA per contiguous element tile.
5. Use vector loads where fully in bounds (load_vec_as_f32).
6. Promote to f32 for math.
7. Reduce through LDS if needed (block_lds_reduce).
8. Pack back to output dtype (pack_f32_to / store_scalar_from_f32).
9. Vector or scalar store with tail masks.
```

`IOSpecRule` (from `helpers/spec.py`) provides the shared validation surface across this family:

```text
allowed_dtypes = ("f16", "fp16", "bf16")
allowed_block_sizes = (64, 128, 256, 512, 1024)
allowed_vecs = (2, 4, 8)
n_per_block % (block_size * vec) == 0
optional max_elems_per_thread cap
```

These kernels are usually memory-bound. Vector width, coalescing, launch overhead, and dtype dispatch matter more than exotic scheduling hints.

## Elementwise

File:

```text
instances/elementwise.py
```

Main symbols:

- `ElementwiseSpec`
- `build_elementwise`
- `elementwise_grid`
- `elementwise_signature`

Supported shapes:

```text
1D contiguous tensor
N elements
```

Unary ABI:

```text
A, C, N
```

Binary ABI:

```text
A, B, C, N
```

Algorithm:

```text
1. Compute global vector base:
 base = (block_id_x * block_size + tid) * vec

2. If base + vec <= N:
 - vector-load A, and B for binary ops;
 - promote lanes to f32 where needed;
 - apply op;
 - pack to output dtype;
 - vector-store C.

3. Else tail path:
 - for i in 0..vec:
 idx = base + i
 if idx < N:
 scalar-load
 apply op
 scalar-store
```

Example ops:

Unary (+ extensions):

- copy, neg, abs, relu, exp2;
- gelu_tanh, quick_gelu (ext);
- silu / swish (aliases, ext);
- tanh, sigmoid (ext).

Binary:

- add, sub, mul, max, min;
- swiglu (`silu(a) * c`, ext);
- geglu (`gelu_tanh(a) * c`, ext).

Optimization levers:

- vector width;
- block size;
- avoiding scalar tail overhead for aligned production shapes;
- fusing multiple elementwise passes into one future fused kernel.

## Reduce2D

File:

```text
instances/reduce.py
```

Main symbols:

- `Reduce2DSpec`
- `ReduceOp`
- `build_reduce2d`
- `reduce2d_grid`
- `reduce2d_signature`

Contract:

```text
X: [M, N]
Y: [M]
```

One CTA reduces one row.

Algorithm:

```text
1. block_id_x selects row m.
2. tid sweeps columns in chunks:
 for col = tid*vec; col < N; col += block_size*vec
3. Vector-load X[m, col:col+vec] where in bounds.
4. Promote to f32.
5. Accumulate local partial:
 - sum: partial += values
 - max: partial = max(partial, values)
6. Reduce partials across block with block_lds_reduce.
7. For mean, divide sum by N.
8. Thread 0 stores Y[m].
```

 extension: the op set is now `sum / max / min / mean / prod`. The
helper `block_lds_reduce` was extended in lock-step to accept `min` and
`prod` combiners (`helpers/reduction.py`).

Correctness details:

- `max` identity is negative infinity (or lowest representable f32);
- `min` identity is positive infinity (analogous);
- `prod` identity is `1.0f`;
- `sum / mean` accumulation is f32;
- tails must not contribute garbage;
- mean denominator should match the contract exactly.

## LayerNorm2D

File:

```text
instances/layernorm2d.py
```

Main symbols:

- `LayerNorm2DSpec`
- `build_layernorm2d`
- `layernorm2d_grid`
- `layernorm2d_signature`

Contract:

```text
X: [M, N]
gamma: [N]
beta: [N]
Y: [M, N]
optional mean: [M]
optional invstd: [M]
```

One CTA handles one row.

Algorithm:

```text
Pass 1:
1. Each thread sweeps row chunks.
2. Vector-load X.
3. Promote values to f32.
4. Accumulate sum and sumsq.
5. block_lds_reduce sum.
6. block_lds_reduce sumsq.
7. Compute:
 mean = sum / N
 variance = sumsq / N - mean*mean
 inv_std = rsqrt(variance + epsilon)
8. Optionally store mean and invstd.

Pass 2:
9. Each thread sweeps row chunks again.
10. Load X, gamma, beta.
11. y = (x - mean) * inv_std * gamma + beta
12. Pack to output dtype.
13. Store Y.
```

The two-pass shape avoids caching an entire row in registers or LDS for large N.

Optimization levers:

- vector width;
- block size;
- using f32 reductions;
- reducing redundant loads where N is small enough to cache;
- writeback of mean/invstd only when requested.

## RMSNorm2D

File:

```text
instances/rmsnorm2d.py
```

Main symbols:

- `RMSNorm2DSpec`
- `build_rmsnorm2d`
- `rmsnorm2d_grid`
- `rmsnorm2d_signature`

Contract:

```text
Y = X * rsqrt(mean(X^2) + epsilon) * gamma
```

One CTA handles one row.

Algorithm:

```text
Pass 1:
1. Sweep X row.
2. Accumulate sumsq in f32.
3. block_lds_reduce sumsq.
4. inv_rms = rsqrt(sumsq / N + epsilon)
5. Optionally store inv_rms.

Pass 2:
6. Sweep X and gamma.
7. y = x * inv_rms * gamma
8. Pack and store.
```

RMSNorm removes the mean and beta path from LayerNorm, so it has less arithmetic and less metadata.

## BatchNorm2D

File:

```text
instances/common/batchnorm2d.py
```

Main symbols:

- `BatchNorm2DSpec`
- `build_batchnorm2d`
- `batchnorm2d_grid`
- `batchnorm2d_signature`

Contract:

```text
X: [N, C, H, W]   (NCHW)
gamma: [C]        (f32)
beta: [C]         (f32)
Y: [N, C, H, W]   (X dtype, or f32 with `out_dtype`)
inference: mean [C] and var_or_inv_var [C] (variance, or inverse standard deviation when the runtime `inv_var` argument is non-zero), all f32, read only
training:  running_mean_in / running_var_in [C] (f32, read), running_mean_out / running_var_out [C]
           (f32, written, may alias the inputs; null skips the update)
           optional saved mean [C] and inv_std [C] (f32; null skips the stores)
```

Own dispatch family (`dispatch/families/batchnorm.py`), not a third `kind` in
`dispatch/families/norm.py`: LayerNorm2D/RMSNorm2D reduce *within one row*
(one CTA per row, grid `(rows, 1, 1)`). BatchNorm2D reduces *across* `N*H*W`
*per channel* — one CTA per channel, grid `(C, 1, 1)`. Grafting that onto
`norm.py` would mean diverging its row-shaped `dims()`/`_grid()` for one kind,
which is sharing the file, not the abstraction.

**Layout: NCHW, not NHWC** (conv/pooling's convention elsewhere in this repo).
With one CTA per channel sweeping all of that channel's `N*H*W` elements,
NCHW puts each `(n, c)` slice's `H*W` elements contiguously in memory —
exactly what the row-sweep helper wants for coalesced vector-wide loads. In
NHWC those elements are strided by `C`, which would force scalar/gather loads
for a single-channel CTA. This is a deliberate deviation, called out here so
it isn't mistaken for an oversight.

Algorithm (`training=True`):

```text
Pass 1 (N-loop of per-sample row sweeps):
1. For each n in range(N): sweep the (n, c) row's H*W elements into the
   SAME per-thread sum / sumsq accumulators every other n also feeds.
2. block_lds_reduce (Welford merge) across the workgroup once, after the
   N-loop, with count = N*H*W / block_size:
   mean = sum / (N*H*W)
   variance = Welford-combined M2 / (N*H*W)
   inv_std = rsqrt(variance + epsilon)
3. Update running stats (EMA): running = (1 - momentum) * running_in + momentum * batch_stat,
   where RunningVar takes the unbiased batch variance var * M / (M - 1), M = N*H*W
   (PyTorch's and MIOpen's convention; training refuses M == 1); skipped when
   RunningMeanOut is null.
4. Optionally store mean and invstd (skipped when SavedMean is null).

Pass 2 (N-loop of per-sample row writes):
5. For each n in range(N): y = (x - mean) * inv_std * gamma + beta
6. Pack to output dtype, store Y.
```

`training=False` (inference) skips the reduction entirely: no LDS, no sync —
`mean` / `var_or_inv_var` are read directly from the supplied statistics, and the
kernel degenerates to the elementwise pass-2 affine transform only. Gamma and
Beta are per-channel scalars (constant for the whole CTA in both modes), so
they're loaded once per kernel invocation rather than once per swept chunk
(contrast LayerNorm2D's per-column Gamma/Beta, which vary along the row).

No new reduction or sweep helper was needed for this single-kernel path: at
the time it was designed, there was no cross-CTA reduction primitive in this
codebase (every existing block reduction was intra-CTA), so "one CTA owns
all of a channel's data" sidestepped ever needing one — the per-sample sweep
is just the existing row-sweep helper, called once per `n` into shared
accumulators. A genuine cross-CTA reduction now exists as a separate,
opt-in, standalone two-kernel path (`BatchNorm2DSplitSpec` /
`build_batchnorm2d_reduce_partial` / `build_batchnorm2d_combine_apply`, see
below) for shapes where the single-kernel grid leaves too much of the device
idle; it is not wired into the default dispatcher and callers that want it
build and launch both kernels directly.

**`channels_per_block` (default-off grid lever).** `BatchNorm2DSpec.channels_per_block`
(default `1`, byte-identical emission when `1`) groups `channels_per_block`
channels into one CTA, processed sequentially with the full block of threads
on each in turn (not a thread-split): the per-channel Welford LDS buffers are
reused across channels, with an explicit barrier between a channel's final
LDS read and the next channel's first LDS write (training mode only — there
is no LDS at all in inference mode). Grid becomes `(C // channels_per_block,
1, 1)`. This exists to amortize launch overhead for shapes whose grid is
otherwise very small; measured against the two shapes it targeted
(`n16c256h16w16`, `n16c256h32w32`) on gfx950, every `channels_per_block>1`
value measured *slower* than `1`, so the dispatcher's `auto` selection never
picks it (lowest priority of the axis; reachable by pinning `spec_id`, e.g.
`batchnorm_b64_v4_cpb4`). Correct and GPU-numeric-verified infrastructure
that did not pan out for its target shapes — left registered as a lever in
case a different shape regime benefits.

**`n_groups` (default-off thread-decomposition lever, training and
inference).**
`BatchNorm2DSpec.n_groups` (default `1`, byte-identical emission when `1`)
splits one CTA's `block_size` threads into `n_groups` sub-groups of
`block_size // n_groups` threads each, where each sub-group sweeps a
*different* `N` sample's `H*W` row concurrently instead of every thread
sweeping the same row one sample at a time:

```text
hw_threads = block_size // n_groups
lidihw = tid / hw_threads            (which sub-group / which sample slot)
tid_within_row = tid % hw_threads     (lane's position within its sub-group's row)

for og in range(N // n_groups):
    n = og * n_groups + lidihw       (runtime value -- depends on lidihw)
    y[n, c, :, :] = (x[n, c, :, :] - mean) * inv_std * gamma + beta
    # swept by `hw_threads` lanes (tid_within_row), not the full `block_size`
```

This mirrors MIOpen's spatial-batchnorm thread mapping (`chwid`/`lidihw`/`nid`
in `forward_spatial.cpp`), where threads are split across both the spatial
and batch dimensions simultaneously, instead of this family's original
Python-unrolled `for n in range(N)` N-loop that runs the full `block_size`
against one row at a time — the fix for shapes whose `H*W` is small enough
that it structurally caps `block_size` well below what the hardware can
usefully run.

Supports both `training=False` (same no-LDS, no-sync pass-2-only code shape
as `training=False` with `n_groups=1`, just a different thread
decomposition) and `training=True`: each thread accumulates its own Welford
partial over its assigned `(og, tid_within_row)` slice, then merges via the
same `welford_block_reduce_stable`/`_wave_prologue` call the `n_groups=1`
path uses over the full `block_size` -- that merge only needs each thread to
hand in a partial, not how it was computed. The `training=True` path never
register-caches `X` across its two passes (always reloads from HBM), unlike
`n_groups=1`'s cached fast path -- a deliberate scope cut since the shapes
this lever targets have little enough data that a second HBM pass is cheap.
A masked scalar tail (the same idiom as the `n_groups=1` HW tail below,
scoped to `hw_threads = block_size // n_groups` instead of `block_size`)
means `H*W` no longer needs to divide `hw_threads * vec` exactly, reaching
shapes (e.g. `7x7=49`) no power-of-two `hw_threads` can tile exactly.
Composes with `channels_per_block`: each of the CPB channels a CTA owns runs the full
`n_groups` decomposition in turn. Dispatch-wired the same way as
`channels_per_block` (new candidate axis, `n_groups=1` kept as the
default/auto-selected priority, `>1` reachable by pinning `spec_id`, e.g.
`batchnorm_b256_v4_ng4`). Byte-identity- and GPU-numeric-verified. Staged
GPU measurement on gfx950 found no win on the shape it was built to target
(`n16c256h16w16`, inference) — every candidate lands at the measurement
floor — but a real, measurable win once `N` is large enough to give each thread
sub-group multiple outer-loop iterations to amortize over (`n64c256h16w16`).
See `platform/python/rocke/instances/SUPPORT_MATRIX.md` for the full table.

**`fast_reduce` (default-off, training-only reduction-shape lever).**
`BatchNorm2DSpec.fast_reduce` (default `False`, byte-identical emission when
`False`) replaces the training-path block reduction
(`welford_block_reduce_stable`: a flat `block_size`-wide LDS halving tree
over the `(mean, M2, count)` triple -- 9 barriers / 3 LDS buffers for
`block_size=256`) with a wave-shuffle-first reduction
(`welford_block_reduce_stable_wave_prologue`, `helpers/reduction.py`):

```text
# stage 1: butterfly-shuffle merge inside each wavefront -- no LDS, no sync
for k in range(log2(wave_size)):
    (mean, m2, count) = welford_merge((mean, m2, count), warp_shuffle_xor(..., 1<<k))

# stage 2 (only when block_size > wave_size): small cross-warp LDS merge
lane0_of_each_warp writes (mean, m2, count) -> lds[warp]   (one sync)
every lane redundantly folds the num_warps lds slots in registers
```

This mirrors MIOpen's `shfl_interleaved_reduction_welford` +
`lds_reduce2_welford` spatial-batchnorm reduction shape, and reuses the same
butterfly-shuffle trick `block_lds_reduce_with_wave_prologue` already applies
to a single combine value, generalised to the Welford triple's non-additive
pairwise merge (`_welford_merge_pair`, shared by both the shuffle stage and
the small cross-warp LDS tree). Rejected for `training=False` by
`is_valid_spec`: inference does no reduction at all, so there is nothing for
this lever to speed up. Dispatch-wired the same way as `channels_per_block`/
`n_groups` (new candidate axis, `fast_reduce=False` kept as the
default/auto-selected priority, `True` reachable by pinning `spec_id`, e.g.
`batchnorm_b128_v2_fr`). Byte-identity- and GPU-numeric-verified. Staged GPU
measurement on gfx950 found a reproducible win on every training shape
tested -- unlike `channels_per_block`/`n_groups`, this is not a
shape-specific lever: it never regressed on any shape tried. See
`platform/python/rocke/instances/SUPPORT_MATRIX.md` for the full table.

**`reg_chunks` (register-cached single-pass training forward, dynamic only, `build_batchnorm2d_train_cached`).**
`BatchNorm2DSpec.reg_chunks > 0` (default `0`, other kernels unchanged) builds a one-CTA-per-channel
training kernel whose threads load their `reg_chunks` vector chunks of the channel's `X` up front (every
load in flight at once, clamped in bounds), reduce two shifted sums in ONE round (`sum(x - s)`,
`sum((x - s)^2)`, `s` = the channel's first sample, the shift of every training kernel, so the
variance keeps the large-mean stability of the Welford kernels; `fast_reduce` = wave butterflies + one
barrier, else one paired LDS tree) and write `Y` from the same registers. The channel is read from memory
once and the load latency is paid once, where the streaming dynamic kernel re-reads `X` in a second
runtime loop and pays a dependent load wait per loop trip and masked scalar tails. In a block of up to 512
threads the running statistics are read (by the thread that writes them) next to the chunk loads, so their
latency overlaps the reduction, and `Y` is stored before the statistics epilogue (a 1024-thread block has
128 VGPRs per thread; the extra live values spill the deep caches, so it keeps the epilogue first). Admission (`train_cached_admits`):
`H*W % vec == 0` and `N*H*W <= reg_chunks * block_size * vec`; one channel per CTA and one group; `vec` 1
is a cached-only width. `ragged=True` lifts the `H*W % vec` condition (`H*W >= vec`, `vec > 1`,
`N * ceil(H*W / vec) <= reg_chunks * block_size`): a row is covered by `ceil(H*W / vec)` chunks, the last of a
row is loaded end-aligned (it overlaps the previous chunk and stays inside the row), its overlapped lanes
are masked out of the sums, and its stores rewrite the previous chunk's values; vector accesses then carry
element alignment only (the backend still emits `global_load_dwordx4`). Same kernel arguments and ABI as the
dynamic training kernel (null `Y` = statistics-only launch, optional running / saved outputs); candidates
`batchnorm_dyn_b{bs}_v{vec}_k{reg_chunks}[_rg][_fr]` (opt-in, shipped subset in
`dynamic_batchnorm_train_cached_candidates`, every geometry with `all_geometries=True`). On gfx950 it
replaces the best streaming kernel on about half of the 452 corpus training rows (N >= 4, 4k..51k
elements per channel: 0.6-0.8x of MIOpen -> 1.0-1.3x; odd `H*W` such as 17x17 / 35x35 / 65x65: up to 6x).
The same `ragged` option exists on the register-cached backward (`BatchNorm2DBwdSpec.ragged`); only its
fused-statistics (no saved statistics) form ships a subset, the saved-statistics form gained under 1 %.

**HW scalar tail (`n_groups=1` row sweep, always on -- not a spec flag).**
Every registered candidate used to require `H*W % (block_size * vec) == 0`,
with `block_size * vec` always a power of two (minimum 128) -- real conv
feature maps (`56x56`, `24x24`, `14x14`, ...) have no such divisor, so
`is_valid_spec` rejected every candidate for them and the op was unusable on
these common shapes. The row sweep now splits each thread's per-row work
into the existing vectorized main loop (`chunks_main = H*W // (block_size *
vec)`, unchanged otherwise) plus a scalar tail over the remaining `< block_size
* vec` elements:

```text
tail_per_row = H*W - chunks_main * block_size * vec   # 0 <= tail_per_row < block_size * vec
tail_chunks  = ceil(tail_per_row / block_size)         # scalar (vec=1) passes

# pass 1 (reduction): branch-free, masked via select -- an out-of-range
# lane's zeroed contribution is harmless to a sum/sumsq/count accumulator
for tc in range(tail_chunks):
    idx    = main_elems_per_row + tc * block_size + tid
    valid  = idx < H*W
    x      = load(clamp(idx, H*W - 1))    # clamped so the load always stays in-row
    sum   += select(valid, x, 0)
    sumsq += select(valid, x*x, 0)
    count += select(valid, 1, 0)          # runtime per-thread count

# pass 2 (write-back): a real scf_if guard, not a clamp+mask -- clamping
# would let every out-of-range lane in a tail chunk race to store into the
# SAME clamped element
for tc in range(tail_chunks):
    idx = main_elems_per_row + tc * block_size + tid
    if idx < H*W:
        y[idx] = (x[idx] - mean) * inv_std * gamma + beta
```

The count fed into `welford_block_reduce_stable` / `_wave_prologue` becomes a
runtime value (`chunks_main*vec*N + tail count`) instead of a compile-time
constant whenever a tail exists -- those helpers already accept a per-thread
`count` operand (see `helpers/reduction.py`), so no reduction-helper change
was needed. When `H*W % (block_size * vec) == 0`, `tail_chunks == 0` and
every code path collapses back to the original byte-identical emission
(verified: the pre-existing 22 parity configs, none of which have a tail,
stayed byte-identical in both engines after this change). `n_groups > 1`
(the lever above) now shares this same masked-tail support, scoped to
`hw_threads = block_size // n_groups` instead of `block_size`.

Dispatch impact: relaxing `is_valid_spec`'s divisibility check means every
`vec` in the candidate axis is now "valid" for any `H*W` (via the tail, if
nothing else), which would otherwise let a wider but tail-heavy `vec` outrank
a narrower exact-fit one just because both are "valid" -- the auto dispatcher
now also ranks by whether a `(block_size, vec)` needs a tail for the
request's actual `H*W`, inside the same `(channels_per_block, n_groups,
fast_reduce)` priority tier, so an exact-fit candidate still wins when one
exists. Byte-identity-verified in both engines (7 new parity configs
spanning training/inference, `N>1`, `channels_per_block>1`, and
`fast_reduce`, all 4 LLVM flavors, see `batchnorm2d_emit.py`/`.c` configs
22-28) and dispatch-tested (`combos()`/`batchnorm_sweep_space` non-empty for
`14x14`/`24x24`/`56x56`).

**Cross-CTA spatial-split reduction (new, standalone -- not wired into the
dispatcher).** The single-kernel path above grids one CTA per
`channels_per_block` channels; for a large-`H*W`/small-`C` shape (e.g.
`N=1,C=16,H=640,W=640`) that leaves most of gfx950's 256 CUs idle, and there
is no axis to split one channel's spatial reduction across more CTAs. Unlike
GEMM split-K (plain float accumulation composes under one atomic add), a
Welford `(mean, M2, count)` triple does not, so this is a genuine two-kernel
design:

```text
build_batchnorm2d_reduce_partial(spec):   # kernel A
  grid = (C // channels_per_block, split_hw, 1)
  block_id_y selects this channel's spatial chunk (ceil(H*W / split_hw))
  every read masked via select/smin (chunk size and the last split's
    shorter remainder are both handled by masking, not a fast/tail split)
  -> one (mean, M2, count) triple per (channel, split) into Workspace

build_batchnorm2d_combine_apply(spec):    # kernel B
  grid = (C // channels_per_block, 1, 1)          # same grid as the single-kernel path
  thread tid < split_hw reads one Workspace slot (else the Welford
    identity, same select-masking idiom as the HW tail above)
  merged via the SAME welford_block_reduce_stable / _wave_prologue the
    single-kernel path's own reduction uses -- that merge math does not
    care whether a thread's partial came from a row sweep or a workspace
    read, so no new reduction primitive was needed
  -> running-stat update, then the normal pass-2 normalize+write (reusing
     the HW scalar tail above, always in "reload" mode)
```

Deliberately **not** wired into `rocke.dispatch.families.batchnorm`'s
`KernelCandidate`/`dispatch_batchnorm`: that abstraction is one candidate =
one kernel launch with no inter-kernel workspace contract, and extending it
to a multi-kernel candidate is a bigger, cross-family change than this
feature's scope. Callers build and launch the two kernels directly, in
order, sharing one `Workspace` buffer sized by
`batchnorm2d_split_workspace_floats` (`C * split_hw * 3` f32 elements).
Training-only; the running-statistics update and the saved-statistics store are optional at run time (null pointers).

Byte-identity-verified in both engines (18 new parity configs across both
kernels -- training, `N>1`, `channels_per_block>1`, `fast_reduce`, and a
`H*W` not divisible by `split_hw` -- all 4 LLVM flavors, see
`batchnorm2d_split_emit.py`/`.c`). The split-Welford merge math was also
independently cross-checked against a direct batch mean/variance computation
in plain numpy (not GPU execution) and found numerically identical to
float64 precision. **Not GPU-verified, not dispatch-wired, not
benchmark-measured** -- this round's deliverable is infrastructure proven
correct by construction; a GPU-available follow-up should add GPU-numeric
coverage, an example two-launch orchestration, and measure against the
single-kernel path on the shapes it targets.

### BatchNorm2D: modes, layouts, dtypes, backward and dispatch

Beyond the single-kernel NCHW forward above, the family has these kernel kinds. All
of them are AOT-generic: `N`, `C`, `H`, `W` (and the launch geometry of the multi-CTA
kinds) are runtime kernel arguments, so one compiled binary serves any shape that
its runtime admission check accepts.

Dtypes: `f16`, `bf16` and `f32` for every kind. `f32` uses vector widths 2 and 4
(the NHWC kinds, flat inference and the register-cached backward also 1); 16-bit
data uses 2 to 8 (the same kinds also 1). Only `X` / `Y` / `dY` / `dX` use a data dtype (see mixed output dtype
below): `Gamma`, `Beta`, `Scale`
and every statistic (inference `Mean` / `VarOrInvVar`, running statistics, saved
mean / inverse standard deviation of a training forward and those a backward reads)
are always `f32`, the MIOpen / hipDNN contract. A tensor of `N*C*H*W >= 2**31`
elements is refused by every kind (flat `i32` element indexes); this is a documented
limit, not a gap.

ABI of the forward kinds (`hipkg-batchnorm2d/v5`). Training: `X, Gamma, Beta, Y,
RunningMeanIn, RunningVarIn, RunningMeanOut, RunningVarOut, SavedMean, SavedInvStd,
N, C, H, W, eps, momentum` (the multi-launch kinds add their workspace / geometry).
The In and Out running buffers may alias (every channel is read, then written, by the
same thread). A null `RunningMeanOut` skips the running update, a null `SavedMean`
skips both saved-statistic stores; the pointers are tested at run time, so one binary
serves all four combinations. Inference kernels take `Mean`, one `VarOrInvVar`
statistic, and always `eps` followed by a uniform runtime `inv_var` (`i32`) argument:
`inv_var == 0` computes `rsqrt(VarOrInvVar + eps)` (no `fabs`), non-zero reads
`VarOrInvVar` as the inverse standard deviation. The choice is a per-channel select,
so one kernel serves both statistic forms and the form is not part of any spec or
kernel name (a request still carries `stat_form` and passes the flag at launch).
Inference kernels have no `momentum` argument. Every ABI choice that changes the code
(mode, output dtype) is part of the kernel name.

| Kind | Spec | Direction | Launches |
|---|---|---|---|
| Dynamic single kernel (`channels_per_block`, `n_groups`, `fast_reduce`) | `BatchNorm2DSpec(dynamic=True)` | infer, train | 1 |
| Flat elementwise inference | `BatchNorm2DFlatInferSpec` | infer | 1 |
| Dynamic split reduction | `BatchNorm2DSplitDynSpec` | train | 2 (reduce, apply) |
| Single-launch backward | `BatchNorm2DBwdSpec` | backward | 1 |
| Fused-statistics backward (no saved statistics) | `BatchNorm2DBwdSpec(recompute_stats=True)` | backward | 1 |
| Register-cached single-pass backward | `BatchNorm2DBwdSpec(reg_chunks=k)` | backward | 1 |
| Split backward | `BatchNorm2DBwdSplitSpec` | backward | 2 |
| Channels-last (NHWC) | `BatchNorm2DNhwcSpec` | infer, train, backward | 1 or 2 |
| Multi-channel-per-wave | `BatchNorm2DMcwSpec` | train, backward | 1 |
| Read-once persistent grid | `BatchNorm2DRoSpec` | train, backward | 1 |

Semantics shared by the training kinds: `Y` and the saved inverse standard
deviation use the biased variance; the running variance is updated with the
unbiased variance (every kind), `var * M / max(M - 1, 1)` for `M = N*H*W` samples
per channel, and the running mean with the batch mean. Every forward kind can save
`Mean` / `InvStd` in `f32` and every backward kind reads them as `f32`, so the saved buffers of a forward launch feed backward directly. A thread that owns no elements
contributes an empty Welford partial (not NaN). Backward takes the saved `Mean` / `InvStd` and
produces `dX`, `dScale`, `dBias`.

Stable batch variance: no training kind computes the variance as
`E[x^2] - E[x]^2` of raw values, which loses every significant bit when the mean dwarfs
the spread. The sums are taken of `x - s`, where `s` is the first sample of the channel
(sample 0, pixel 0; one broadcast load, identical in every thread and block of the channel).
The per-thread `(mean, M2, count)` triples are merged in the shifted frame (Welford /
Chan merge), and the true mean is `s` plus the merged shifted mean. Split kinds store the
true mean of each partial in the workspace, so the combine kernel is unchanged. The NHWC,
multi-channel-per-wave and read-once kinds use the same shift. The backward kinds read
the saved statistics; without them they run the training twin, or the fused-statistics
kernels compute them in the backward CTA with the same shift.
The remaining error at a large mean is the `f32` rounding of the mean itself.

Backward:

```text
xhat   = (x - mean) * invstd
dbias  = sum(dy)               dscale = sum(dy * xhat)
dx     = scale * invstd / M * (M * dy - dbias - xhat * dscale)
```

Both reductions are plain sums, so the partials of any split merge by addition.

**Mixed output dtype.** For an `f16` / `bf16` `X` the activation-sized output stream
may be `f32`: `Y` of every forward kind (training, both inference statistic forms) and
`dY`, the gradient the backward kinds read (`dX` keeps the `X` dtype). The spec field
`out_dtype` (empty = same as `dtype`) and `BatchNormRequest.out_dtype` select it for
every kind (one-block dynamic and static, flat inference, dynamic split, single-launch
and split backward, NHWC, multi-channel-per-wave, read-once); an `f32` `X` with a
narrower stream, and `f16` with `bf16`, are refused. Only the pointer element type
of `Y` / `dY` changes, so a mixed kernel is the same-dtype kernel with that stream
widened: every thread handles the same number of elements of both streams, so the
`f32` stream moves twice the bytes per access (`vec` stays the number of elements per
thread, e.g. 8 x `f32` = two 16-byte accesses). A mixed kernel carries `_of32` in its
name; same-dtype kernels keep their names and code, and the forward statistics-reduce
kernels (no `Y`) are shared with the same-dtype spec. The statistics pass of a
backward without saved statistics reads no `dY`, so it is always the same-dtype
training kernel. `BatchNormRequest.normalized()` omits `out_dtype` when it equals
`dtype`, so same-dtype cache keys are unchanged.

**Backward without saved statistics.** The backward kernels always read `f32`
`Mean` / `InvStd`. When either saved tensor is absent, both are recomputed from `x`:
a statistics pass runs in front of the backward launch(es) and writes
`mean` and `invstd = rsqrt(var + eps)` (biased variance, caller-supplied `eps`,
default `1e-5`) into a workspace the backward kernels then read. The pass is the
training twin of the backward candidate (same block / vec / tile geometry and the same
launch plan) launched with a null `Y`, null running statistics and `SavedMean` /
`SavedInvStd` pointing into the workspace; the training kernels that serve as twins
(one-block dynamic, dynamic split, NHWC, multi-channel-per-wave, read-once) skip their
write pass when `Y` is null (ABI `v3`; `Gamma` / `Beta` are still loaded and must be
valid pointers). `bwd_recompute_plan` returns the extra launches and the workspace:
`bwd_stats_floats(C)` words (`Mean` then `InvStd`) followed by the split partials both
phases share (the larger of the training and backward partials); read-once kinds need
two zeroed barrier regions (`sync_ints`). Launch count is that of the backward
candidate plus that of its twin (single launch 2, split 4, NHWC split 4, multi-channel
2, read-once 2). `BatchNormRequest(backward=True, saved=False, eps=...)` selects this
path; the backward candidate lists and plans are the same as with saved statistics.
`norm_split_launch.bwd_recompute_run` composes the passes for the benchmark and the
validators.

Two kernels serve a backward without saved statistics in ONE launch, with no
workspace and no statistics pass (`bwd_recompute_plan` returns zero extra launches):

- **Fused statistics** (`recompute_stats=True`, spec ids `batchnorm_bwd_rs_dyn_*`):
  the single-launch backward that first reduces its channel's shifted sums
  (the dynamic training kernel's Welford merge) to `mean` / `invstd`, then runs the
  backward. The kernel has no `Mean` / `InvStd` arguments and takes `eps` after `W`:
  `X, dY, Scale, dX, dScale, dBias, N, C, H, W, eps`. It reads `X` once more than the
  saved-statistics kernel and serves only `saved=False` requests.
- **Register-cached single pass** (`reg_chunks = k`, `k` in 1/2/3/4/6/8/12/16): one
  CTA per channel (`channels_per_block = n_groups = 1`); every thread issues the
  loads of its `k` chunks of `X` and `dY` up front and keeps them in registers, so
  the channel is read from memory once. One block reduction round: four sums of the
  shifted values (`sum(d)`, `sum(d^2)`, `sum(dy)`, `sum(dy * d)`, `d = x - s`) with
  `recompute_stats`, or the two backward sums with saved statistics (then it takes
  the saved-statistics ABI). Admitted at run time when `H*W % vec == 0` and
  `N*H*W <= k * block_size * vec` (`bwd_cached_admits`); `vec = 1` is allowed.

- **Flat inference.** A pure elementwise stream over the whole tensor (grid sized
  from the element count), `unroll` vectors per thread. `aligned=True` needs
  `H*W % vec == 0`; `aligned=False` is for `H*W % vec != 0` rows. `f32` uses
  vectors 1 / 2 / 4 (16-byte accesses). Never trains.
- **Dynamic split.** Reduce kernel: one CTA per `(channel, split)`, `Workspace`
  receives one `(mean, M2, count)` per split. Apply kernel: merges the splits of its
  channel, updates the running statistics, writes `Y`. The split geometry
  (`NChunk`, `HwChunk`, `SplitN`, `SplitHw`) is a runtime plan from
  `batchnorm2d_split_plan` (spatial chunk a multiple of `block_size * vec`, at
  least two and at most `block_size` splits); the grid is `(C, SplitN, SplitHw)` and
  the workspace is `batchnorm2d_split_dyn_workspace_floats`. The backward pair
  shares the geometry; its workspace holds the two sums per split.
- **NHWC.** Memory order `(N, H, W, C)`; a CTA owns a channel tile and a range of
  rows. Infer is one streaming kernel; train / backward are a reduce + apply pair
  around an `f32` workspace of `2 * C * splits`; a fused single launch (one CTA per
  channel tile owns every row) serves tensors with at least four tiles or at most
  4096 rows. `f16`, `bf16` and `f32` `X` (`f32` vectors 1 / 2 / 4, 16-bit 1 / 2 / 4 / 8).
  Runtime admission: `C % vec == 0` and the channel tile no more than twice `C`.
  An odd or small `C` (1, 3, 5, 17, ...) is served by the `vec = 1` geometries, whose
  channel tile is `tx` channels wide (`tx = 1` serves `C = 1`); tiny `N * H * W` by
  the fused plans. When few channel tiles cannot reach the split CTA floor (e.g. `C = 3`
  with a large `N * H * W`) the plan list falls back to the finest split.
- **Tiny tensors.** A training forward with `N * spatial == 1` (one sample per
  channel, no batch variance) is refused at the dispatch entry points
  (`batchnorm_request_errors`, `bn_train_rows_error`), as the hipDNN / MIOpen contract
  requires `N * spatial > 1` there; the kernels and candidates themselves accept it.
  Inference and backward (with or without saved statistics) have no such limit; the
  Bessel factor of the running variance is `M / max(M - 1, 1)`. Candidates that
  cannot hold the shape (split plans needing at least two row splits and enough
  CTAs, read-once residency, `waves > n` for multi-channel-per-wave) are not
  admitted, and the one-block dynamic, NHWC fused or multi-channel kinds serve it.
- **Multi-channel-per-wave.** Small tensors: a wave covers `cpw` channels, the whole
  channel group is held in registers, one launch. Geometry (`waves`, `npw` samples
  per wave, `slots`, `vec`) is part of the candidate, and a candidate admits only the
  shapes it was sized for (`mcw_admits`). The default candidate set is a fixed
  greedy cover per `(dtype, mode)`; the full space stays reachable for sweeps.
- **Read-once.** A persistent grid: every channel's data is read from memory once and
  held in registers, partial sums are exchanged through a global barrier built from
  `global_atomic_add` (with a sync `scope`) and `global_flag_wait_ge_bounded`. The
  grid is a whole number of channel groups that must all be co-resident, so the plan
  takes the device's co-resident CTA capacity (`max_resident`) and a launch with a
  larger grid is refused. Every wait is bounded; a barrier that gives up increments
  `Err[0]` instead of hanging. Barrier words are `batchnorm2d_ro_sync_ints(C)` int32
  and are zeroed once, or the `Epoch` argument grows per launch.

Dispatch. The auto-selected default stays the single-kernel NCHW forward; every
other kind is an opt-in candidate set, never auto-selected, enumerated per row by its
runtime admission:

- dynamic single-kernel and flat inference: any shape whose channel / sample counts
  divide `channels_per_block` / `n_groups` (flat: the alignment rules above);
- split: a plan whose CTA count `C * splits` lies in `[256, 16384]`;
- backward (request flag `backward=True`): single-launch candidates by the same
  divisibility rules, split pairs by plan;
- NHWC: per mode, a fixed set of tile geometries (16-bit, `vec = 1`, f32-only infer
  and fused) crossed with the runtime plans;
- multi-channel-per-wave: the shipped candidates that admit the shape;
- read-once (NCHW / NCDHW, `f16`, `bf16` and `f32`): only where the x tensor is at least
  8,000,000 bytes and the per-channel split satisfies `2 <= SplitN * SplitHw <= 16`
  (`BatchNormRoCandidate.plans(rule=True)`); `rule=False` gives the full sweep space.

NCDHW tensors are handled as NCHW with the depth folded into the height.

Verification: byte identity and parity in both engines
(`platform/tests/instances/parity/batchnorm2d_*_emit.py` / `.c`), host tests of the
specs, plans and candidate sets
(`platform/tests/dispatch/dispatch_tests/batchnorm/test_batchnorm_coverage.py`), and
GPU numeric tests of every kernel kind against an fp64 numpy reference, no torch
(`platform/tests/numeric/test_batchnorm_numeric.py`; reference in
`rocke.numeric.batchnorm_reference`).

## Transpose2D

File:

```text
instances/transpose.py
```

Main symbols:

- `Transpose2DSpec`
- `build_transpose2d`
- `transpose2d_grid`
- `transpose2d_signature`

Contract:

```text
Y[n, m] = X[m, n]
```

Algorithm:

```text
1. Each CTA owns a tile_m x tile_n input tile.
2. Phase 1:
 - threads load contiguous vectors from X;
 - store into LDS tile [tile_m][tile_n + lds_pad].
3. Barrier.
4. Phase 2:
 - threads read transposed positions from LDS;
 - pack contiguous vectors for Y;
 - store coalesced output vectors.
```

LDS padding avoids bank conflicts when reading columns.

Optional grid order:

- row-major default;
- Morton order exists for experimentation but row-major is the documented preferred default unless measurements show otherwise.

## Distribution-Driven Examples

The helper docs mention examples:

- `examples/distribution_reduce_demo.py`
- `examples/distribution_2d_add_demo.py`

These show the `TileDistributionEncoding` path. Production small ops currently mostly use the simpler sweep helpers because the row-wise patterns are straightforward.

## Small-Op Performance Levers

For memory-bound ops:

- maximize coalesced vector loads/stores;
- keep tail handling cheap;
- avoid unnecessary barriers;
- minimize extra passes over memory;
- use f32 math only where needed by numerics;
- benchmark enough iterations that launch overhead is understood.

For reductions/norms:

- tune block size for row length;
- tune vector width;
- inspect LDS bank conflicts;
- ensure reduction identity values are correct;
- consider multiple rows per CTA only if occupancy or row size demands it.

For transpose:

- LDS padding;
- tile shape;
- vector load/store width;
- grid ordering and cache behavior.

## Img2Col File: `instances/img2col.py`. Matches CK Tile `04_img2col`.

Materialises the implicit-GEMM `A` operand for a convolution as a real
`[M, K]` matrix where `M = N * Ho * Wo` and `K = R * S * C`. Out-of-image
positions are zero (pad).

Implementation: reuses
`conv_implicit_gemm.make_a_descriptor(problem)` from the implicit-GEMM
conv path; each thread takes one output element, runs the descriptor
to get a `(global_offset, valid)` pair, and uses the buffer-rsrc OOB
sentinel trick to silently zero-fill the padded zone. One thread per
output element (block-size capped at 1024).

## Pooling2D File: `instances/pooling.py`. Matches CK Tile `36_pooling` (2D subset of
the upstream 3D example; the 3D extension is a single descriptor axis
addition and is a v2 follow-on).

`max / avg / sum` over NHWC inputs with optional dilation + padding. The
input address goes through a coordinate-transform descriptor (two
`embed` transforms for the conv-style `hi = ho*sH - pH + y*dH`); the
descriptor's `valid` predicate masks padded cells with the reduction's
neutral element (`-inf` for max, `0` for sum / avg). One thread per
output element.

Source: `instances/common/pooling.py`.

```python
PoolOp = Literal["max", "avg", "sum"]   # Pooling2DSpec.op takes the string


@dataclass(frozen=True)
class PoolingProblem:
    N: int; H: int; W: int; C: int   # NHWC input
    Y: int; X: int        # pool window
    sH: int = 1; sW: int = 1
    pH: int = 0; pW: int = 0
    dH: int = 1; dW: int = 1
    # Ho / Wo / total_out are derived properties.
```

Algorithm:

```text
1. One thread per NHWC output element.
2. Decompose flat output index into (n, ho, wo, c).
3. Loop over pooling window (y, x).
4. Compute input (hi, wi) via embed-style formulas.
5. Mask out invalid (hi, wi).
6. Reduce in f32: max / sum (for avg, divide by selected count or window count).
7. Cast back to output dtype and store.
```

Grid: `ceil_div(total_output_elements, block_size)`.

## Permute (rank-N)

File: `instances/permute_nd.py`. Matches CK Tile `06_permute`.

`Y[i_0, ..., i_{n-1}] = X[i_{pi(0)}, ..., i_{pi(n-1)}]`. Rank up to 8
with arbitrary permutations, `f16` / `bf16` (fp8 / fp32 in v2). Shape +
permutation are compile-time in the spec; the per-thread decompose +
recompose is a handful of div/mod ops that fold cleanly at IR
construction.

## BatchedTranspose2D File: `instances/batched_transpose.py`. Matches CK Tile `35_batched_transpose`.

Same per-batch algorithm as `instances/transpose.py` (LDS-staged tile +
bank-pad), with a `block_id_z` batch dim and runtime per-batch element
strides (`batch_stride_x` / `batch_stride_y`). Square tiles in
`{16, 32, 64}`, `vec in {2, 4, 8}`, `f16` / `bf16`.

## GEMM multi-D and multi-A/B/D Files: `instances/gemm_multi_d.py`, `instances/gemm_multi_abd.py`.
Matches CK Tile `19_gemm_multi_d` and `22_gemm_multi_abd`.

Thin wrappers around `build_universal_gemm` that thread N D operands
through the existing fused `cshuffle` epilogue. Each D operand becomes
an extra pointer parameter; per-D ops are `add` / `mul` (composed via
`helpers/fuse.py`'s `ResidualAdd` / `ResidualMul`).

In v1 `multi_abd` only supports `num_a == num_b == 1` (delegates to
`multi_d` with future-proofed spec surface); the load-time
`AElementWise` / `BElementWise` combine is a v2 follow-on.

## SmoothQuant File: `instances/smoothquant.py`. Matches CK Tile `12_smoothquant`.

Per-row dynamic quantisation:

```text
y[m, n] = x[m, n] * smscale[n]
amax[m] = max_n(|y[m, n]|)
yscale[m] = max(amax, eps) / quant_max
qy[m, n] = quantise(y[m, n], inv_scale=1/yscale[m])
```

`out_dtype in {i8, fp8e4m3, bf8e5m2}` -- the only difference between
the three is the `quant_max` clamp (`127`, or the largest value of the
target's fp8 / bf8 encoding: `240` / `448` / `57344`) and the
trailing cast (`cvt_f32_to_i8_sat` / `cvt_f32_to_fp8` /
`cvt_f32_to_bf8`). Two-pass row kernel: pass 1 streams `x`, computes
the amax over `y = x * smscale`; pass 2 re-loads `smscale` and emits
the quantised output. The f32 x-cache from pass 1 is reused so HBM is
hit exactly twice (once for `x`, once for `smscale`).

## MoeSmoothQuant File: `instances/moe_smoothquant.py`. Matches CK Tile `14_moe_smoothquant`.

Extension of SmoothQuant where `smscale` is a `(experts, N)` per-expert
table and the kernel produces `topk * tokens` output rows: each input
token is quantised once per selected expert with that expert's
`smscale`. The per-token expert id is looked up from `TopkIds` and
promoted to an SGPR via `b.to_sgpr_u32(...)` so the SmScale row stride
multiply stays scalar.

Grid is `(topk * tokens, 1, 1)`; out-row layout matches CK Tile's
`i_topk * tokens + i_token`.

## AddRmsnorm2dRdquant File: `instances/add_rmsnorm2d_rdquant.py`. Matches CK Tile
`11_add_rmsnorm2d_rdquant`.

Fused `(a + b)` -> RMSNorm -> quantise pipeline. Pass 1 computes
`x = a + b`, the per-thread `sum(x^2)` and `max(|x * gamma|)`, and
optionally writes `x` back as the residual stream output for the next
layer. Two block-LDS reductions feed
`inv_rms = 1 / sqrt(sum_sq/N + eps_rms)` and
`amax_y = inv_rms * max(|x * gamma|)`. Pass 2 re-reads `gamma`, fuses
the `x * inv_rms * gamma` multiply with the quant cast, and stores
`qy`. Same `out_dtype in {i8, fp8e4m3, bf8e5m2}` set as SmoothQuant.

## TopkSoftmax File: `instances/topk_softmax.py`. Matches CK Tile `09_topk_softmax`.

MoE router primitive: for each row of `X[M, N]`, find the K largest
values + their indices and apply softmax over those K. v1 uses a
simple tournament:

```text
for pick_k in 0..K:
 local_max + local_arg = per-thread scan of cached row slice
 global_max = block_lds_reduce(local_max, "max")
 matching threads = race-write local_arg into LDS slot 0
 sync; winner_idx = LDS[0]
 record (global_max, winner_idx) as pick_k
 mask: lanes that own winner_idx in their cache set it to -inf

softmax: vmax = picks[0]; exps[k] = exp(picks[k] - vmax)
 y[m, k] = exps[k] / sum(exps)
```

K up to 32, N up to `block_size * 64`, `dtype / out_dtype in {f16, bf16, f32}`.
The full row is cached in per-thread f32 registers (`ceil(N / block_size)`
slots per lane) so HBM is hit exactly once per row.

## MoE Sorting File: `instances/moe_sorting.py`. Matches CK Tile `13_moe_sorting`.

Three-launch pipeline that rearranges `(tokens, topk)` routing into
expert-major contiguous runs:

1. `build_moe_sort_histogram` -- one global `atomic_add` per
 `(t, k)` pair into `Hist[expert_id]`.
2. `build_moe_sort_scan` -- single-block exclusive prefix sum over
 `Hist`; outputs both `Offsets` (exclusive scan) and `Counts`
 (unchanged source copy). Uses
 `helpers.scan.block_exclusive_scan_i32` (Hillis-Steele).
3. `build_moe_sort_scatter` -- per `(t, k)` pair: claim the next free
 slot in `expert_id`'s bucket via `atomic_add(Counter[expert_id], 1)`,
 then write `(t, k, weight)` into
 `(SortedTokenIds, SortedTopkIds, SortedWeights)[bucket_idx]`.

Workspace is `4 * experts` bytes (a single i32 counter array that
phase 1 writes, phase 2 reads, phase 3 reuses as the per-expert
"next free" counter after the host re-clears it). `experts <= block_size`
in v1 (the single-block scan); multi-pass scan lifts this cap.

## infra helpers

The MoE-sort kernels rely on three reusable helpers shared with the
 StreamK path and the FMHA-backward path:

- `helpers/scan.py`
 - `lds_zero_i32(b, lds, *, tid, block_size, length)` -- cooperative
 LDS clear + sync.
 - `block_histogram_i32(b, lds, keys, *, tid, block_size, num_bins)` --
 zero + per-key `lds_atomic_add(1)` + sync.
 - `block_exclusive_scan_i32(b, lds, *, tid, block_size, length)` --
 in-place Hillis-Steele scan with a final inclusive-to-exclusive
 right-shift. Single-block; requires `length <= block_size`.
- `helpers/persistent.py`
 - `persistent_tile_for_each(b, *, counter, num_tiles, max_iters, body)`
 -- wraps the persistent-grid pattern: each CTA atomic-fetches its
 first tile id, then the loop body fetches subsequent tile ids
 until the counter exhausts `num_tiles`.
 - `persistent_tile_loop(...)` (context-manager form) -- for callers
 that need to interleave non-tile work inside the iteration.
- Underlying IR primitives:
 - `IRBuilder.global_atomic_add(ptr, idx, value, *, ordering)` -- LLVM
 `atomicrmw add / fadd` on `addrspace(1)`; emits
 `global_atomic_add` / `global_atomic_add_f32` on AMDGPU.
 - `IRBuilder.lds_atomic_add(smem, indices, value, *, ordering)` --
 LLVM `atomicrmw add / fadd` on `addrspace(3)`; emits
 `ds_add_u32` / `ds_pk_add_f32` on AMDGPU.

## Small-Op Failure Modes

- Tail path loads out-of-bounds before masking.
- Reduction identity is wrong for max or empty tails.
- Mean/variance uses integer or low-precision accumulation by accident.
- `N` is runtime but a helper assumes compile-time chunk count.
- Vector store crosses row boundary.
- Transpose LDS padding is removed and bank conflicts dominate.
- Benchmark compares one launch of tiny elementwise op against a fused library path.

Quantisation-specific failure modes :

- `eps` clamp on `amax` is missing: an all-zero row produces `+inf`
 for `1/yscale`, and the `cvt_f32_to_<q>` of the scaled zero
 (NaN) is NaN: the fp8 / bf8 conversions do not saturate.
- `quant_max` constant divergence from the target's encoding (`127.0f`
 for i8; for fp8e4m3 `240.0f` on gfx942 (FNUZ) and `448.0f` on OCP
 targets; `57344.0f` for bf8e5m2). A bound above the encoding's largest
 value turns the largest outputs into NaN. Use
 `helpers.quant.quant_max_abs(qdtype, arch=arch)` to stay aligned.
- Integer round mode: i8 quant uses `llvm.rint.f32` (round-to-
 nearest-even). Truncation (`fptosi`) differs at `.5` boundaries.

MoE-sort-specific failure modes :

- Workspace counter not cleared between phase 2 and phase 3 -- the
 scatter step reuses the histogram slot as a per-expert "next free"
 counter and expects it to start at zero.
- `experts > block_size` -- the single-block scan silently truncates.
 v1 rejects this at spec validation.
- An out-of-range expert id in `TopkIds` is silently dropped (the
 histogram and scatter passes both guard with `cmp_lt(eid, num_experts)`)
 rather than corrupting an unrelated counter.

## StreamK GEMM File: `instances/streamk_gemm.py`. Matches CK Tile `40_streamk_gemm`.

The capstone: a persistent kernel that uses
`helpers.persistent.persistent_tile_for_each` to pull macro tiles
``(m_tile, n_tile, k_iter)`` from a global counter via
`global_atomic_add(Counter, 1)`. Each macro tile is one ``tile_k``
slice of the GEMM K loop; the partial K-iter contributions to a
shared ``(m_tile, n_tile)`` output position land via:

* **Atomic strategy** (v1): every CTA atomic-adds its f32 partial
 into a shared workspace ``Cf32[M, N]``. Simple, requires a
 separate finalisation pass to convert f32 -> output dtype.
 Implemented end-to-end in v1.
* **Reduction strategy** (v2): cooperative reduction through a
 per-tile flag table; the last contributor performs the conversion
 in-kernel. More complex but avoids the second launch. Spec accepts
 it today, builder rejects it until the helper lands.

v1's *inner* GEMM is a scalar per-thread inner-product
(no MFMA). This is intentional -- it keeps the StreamK
*infrastructure* (partitioner + persistent + atomic) exercised
end-to-end in a reviewable kernel (~150 LOC). The MFMA upgrade
follows; the partitioner + atomic surface stay stable.

Workspace required: ``4 * M * N + 4`` bytes (Cf32 + Counter; both
must be zero-cleared by the caller before launch).

The persistent grid + StreamK partitioner pair (`helpers/persistent.py`
+ `helpers/streamk.py`) is the durable deliverable; this kernel
is the smallest end-to-end consumer that proves they compose.

## FlatMM File: `instances/flatmm.py`. Matches CK Tile `18_flatmm`.

CK Tile's "FlatMM" is a *batched* matmul with preshuffled B; it's
shipped in the upstream library as an alternative configuration to
the standard ``03_gemm`` Preshuffle pipeline. In v1 we re-use the
``build_batched_gemm`` body verbatim, tag the kernel symbol with a
``rocke_flatmm`` prefix so a sweep / dispatcher can distinguish the
two configurations, and expose ``preshuffle_b`` on the spec surface
(rejected at build time today, wired with the preshuffle-B
helper).

## BatchedContraction File: `instances/batched_contraction.py`. Matches CK Tile
`41_batched_contraction`.

Generalises ``batched_gemm`` to *arbitrary* leading-batch ranks:
``(B_0, B_1, ..., B_{r-1}, M, K) x (B_0, ..., B_{r-1}, K, N) ->
(B_0, ..., B_{r-1}, M, N)``. v1 flattens the leading batches into a
single ``batch = product(batch_shape)`` axis on the host side and
delegates to ``build_batched_gemm`` with the standard
``(stride_a, stride_b, stride_c)`` arg trio. The helper
``flatten_batch_strides(batch_shape, inner_size)`` computes the
contiguous per-batch element stride for the launcher.

StreamK-specific failure modes :

- ``Counter`` / ``Cf32`` workspace not pre-cleared -- the first CTAs
 inherit garbage and corrupt every output.
- ``M / N / K`` not divisible by their tile sizes -- the v1 scalar
 inner doesn't handle partial tiles; spec validation rejects this.
- Picking too small a ``max_iters`` for the persistent loop -- some
 macro tiles never get processed. ``compute_streamk_grid_size``
 + ``StreamKPartition.num_macro_tiles`` give a safe upper bound.
- Calling the scalar v1 kernel against a perf reference -- the v1
 is a correctness oracle, not a perf target. The MFMA upgrade
 lives in ``build_streamk_gemm`` follow-on commits.

## Block-scaled GEMM File: `instances/block_scale_gemm.py`. Matches CK Tile
``38_block_scale_gemm``. The kernel computes::

 C[m, n] = sum_k_block(
 a_scale[m // gm, k // gk] * b_scale[k // gk, n // gn]
 * sum_inner_k(A[m, k] * B[k, n])
 )

where A and B carry quantised mantissa values (``fp8e4m3`` or
``bf8e5m2`` in v1; ``i4_fp8`` / ``i4_bf8`` are spec-recognised but
require the v2 MFMA body). The variant matrix from CK Tile's
example (29 distinct preconfigured kernels) collapses to one builder
parameterised by:

* ``quant_mode`` -- ``"aquant"`` / ``"bquant"`` / ``"abquant"``.
* ``mantissa_dtype`` -- ``"fp8e4m3"`` / ``"bf8e5m2"`` /
 ``"i4_fp8"`` / ``"i4_bf8"``.
* ``preshuffle_b`` -- spec field, rejected at build time in v1
 (v2 unlocks).
* ``group_size_mnk`` -- ``(group_m, group_n, group_k)`` matching
 CK Tile's ``--group_size 1x1x128`` default.

v1 ships scalar-inner kernels for the
``{aquant, bquant, abquant} x {fp8e4m3, bf8e5m2}`` matrix
(6 configurations); each writes f32 to ``C``. The MFMA path
(v2) replaces the per-element loop with one
``mfma_f32_16x16x32_fp8(...)`` call per MX block plus the block-scale
multiply post-MFMA, against the same spec surface.

## MX GEMM File: `instances/mx_gemm.py`. Matches CK Tile ``42_mx_gemm``. Uses the
OCP MX-spec shared-exponent format: each 32-element mantissa block
carries one 8-bit biased E8M0 scale (bias 127).

Per-element math::

 A_real[m, k] = A[m, k] * 2^(AScale[k // 32, m] - 127)

Both scale tensors are K-major (``AScale`` is ``(K / 32, M)``, ``BScale``
``(K / 32, N)``). gfx950 applies the scales in its scaled MFMA; gfx942 scales
each group's MFMA result with :func:`rocke.helpers.add_mx_scaled_dot`. See the
MX GEMM section of ``instances/gemm.md`` for the numerical contract and the
structure.

It reads fp8 and bf8 mantissas with ``group_k=32`` (the MX spec default); fp4
and fp6 mantissas are not supported yet.

 failure modes:

- ``preshuffle_b=True`` requires the MFMA-based v2 body; v1 rejects
 this loudly at spec validation.
- Group sizes that don't divide K cleanly silently truncate the last
 partial block; v1 rejects ``K % group_k != 0``.
- ``i4`` mantissa requires the v2 dequant path; v1 rejects.
- For MX GEMM, ``group_k`` must be exactly 32 -- the OCP MX spec
 pins the shared-exponent block size.

## Fused MoE Forward File: `instances/fused_moe.py`. Matches CK Tile ``15_fused_moe``.

The capstone: the full fused-MoE forward pipeline. CK Tile's
reference is six logical stages stitched together by a small handful of
kernel launches; this module implements the three *MoE-specific*
kernels plus a launcher class that documents the orchestration.

End-to-end pipeline (token=T, expert=E, topk=K, hidden=H,
intermediate=I)::

 (0) router -> TopkIds[T, K], TopkWeights[T, K] (caller-provided)
 (1) moe_sorting -> Offsets[E], Counts[E], (, 3 launches)
 SortedTokenIds[T*K], SortedTopkIds[T*K],
 SortedWeights[T*K]
 (2) moe_gather -> GroupedInput[T*K, H] (, 1 launch)
 (2b) moe_smoothq -> QGroupedInput, QScale (, 1 launch)
 (3) gate gemm -> GateOut[T*K, I] ( block_scale_gemm)
 (3b) up gemm -> UpOut[T*K, I] ( block_scale_gemm)
 (4) moe_silu_mul -> Hidden[T*K, I] (, 1 launch)
 (4b) moe_smoothq -> QHidden, HScale (, 1 launch)
 (5) down gemm -> DownOut[T*K, H] ( block_scale_gemm)
 (6) moe_reduce -> Y[T, H] (atomic, f32) (, 1 launch)

 ships three kernels:

1. ``build_moe_gather`` -- for each bucket ``b in [0, T*K)``: read
 ``token_id = SortedTokenIds[b]``, then stream
 ``X[token_id, :]`` into ``GroupedInput[b, :]``. The CTA per bucket
 loads the wave-uniform ``token_id`` once and derives every lane's
 column offset via :func:`rocke.helpers.gather_row_offset`.

2. ``build_moe_silu_mul`` -- SwiGLU activation fusion across the gate
 / up MLP output: ``Hidden[b, i] = silu(GateOut[b, i]) * UpOut[b,
 i]`` with ``silu(x) = x * sigmoid(x)``. Compute is in f32; the
 sigmoid uses ``exp2(-x * log2(e))`` so the AMDGPU backend lowers it
 to one ``v_exp_f32`` + ``v_rcp_f32`` per element.

3. ``build_moe_topk_weighted_reduce`` -- the final atomic-accumulate.
 For each bucket ``b``: load ``token_id`` and ``weight = SortedWeights[b]``,
 then per hidden column ``h``: ``atomic_add(Y[token_id, h], weight *
 DownOut[b, h])``. The accumulator is f32 (``Y`` must be pre-cleared);
 the caller's follow-on kernel does the f32->dtype cast if needed.

The :class:`FusedMoeLauncher` class is a documentation-grade
descriptor of the call graph. It returns
``[(phase_name, kernel_def, grid, signature), ...]`` for the MoE
stages and exposes ``expert_gemm_shape(stage, expert_count)`` so the
caller can size per-expert ``block_scale_gemm`` launches. The
per-expert GEMM dispatch loop (which depends on the runtime
``Counts[e]``) is left to the caller's runtime driver -- v1 keeps the
launcher pure-Python and import-time-safe; the production runtime
launcher (with per-expert workspace reuse) is a v2 follow-on.

 helpers:

- ``helpers/gather_scatter.py``
 - ``gather_row_offset(b, sorted_token_ids, bucket_idx, *, hidden,
 col)`` -- one SSA chain for ``sorted_token_ids[bucket_idx] *
 hidden + col``, the canonical per-token indirect address.
 - ``scatter_token_offset(b, token_id, *, hidden, col)`` -- the
 write-side counterpart, for parity / readability.
 - ``load_sorted_token_id(b, sorted_token_ids, bucket_idx)`` --
 one ``i32`` global load with the alignment tightened to 4
 bytes.
 - ``load_sorted_topk_weight(b, sorted_weights, bucket_idx)`` --
 one ``f32`` global load, alignment 4.

 failure modes:

- ``hidden % block_size != 0`` or ``intermediate % block_size != 0``
 -- v1 requires one CTA per bucket row to cover the full vector in
 one ``elems_per_thread`` loop. The launcher rejects this at spec
 validation; multi-tile dispatch is a v2 follow-on.
- Topk ids out of range -- the gather and reduce kernels both guard
 with ``cmp_ge(token_id, 0)`` and silently drop the contribution,
 matching CK Tile's behaviour for unused bucket slots (router emits
 sentinel ``-1`` ids for inactive experts).
- ``Y`` accumulator not pre-cleared -- the topk-weighted reduce uses
 atomic-add; non-zero initial contents poison every output row.
- Per-expert GEMM ``M=0`` -- when ``Counts[e] == 0`` the caller must
 *skip* the per-expert launch entirely. The launcher's
 ``expert_gemm_shape`` returns ``(0, I, H)`` faithfully so the
 caller's runtime can guard.

The MoE-sort-specific failure modes from still apply to the
``(0)``->``(1)`` step in the pipeline (workspace counter must be
zero-cleared between phases 2 and 3 of the sort).
