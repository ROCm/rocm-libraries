# Shape sampling

Kintsugi selects the kernels of a zero-shot library and checks the result on problem sizes that it
samples from the library's size domain. Each size specifies M, N, K, and the batch count of a packed
GEMM. Kintsugi builds four fixed splits and draws a separate worst-case sample in each search round.
Both the search and the selection check group sizes by regime.

[`shapes.py`](../../advisor/zeroshot/shapes.py) implements the sampler. Once the freeze is verified,
[`challenge.py`](../../advisor/zeroshot/challenge.py) draws a separate set of sizes for GPU
evaluation. The [API reference](../api-reference.md) documents the functions of both modules.

## Size domain

The size domain of a library is the set of sizes that the library is expected to serve, and Kintsugi
draws every sample inside it. `shapes.domain(arch, label)` returns a library's domain, which the job
stores under `sizes` and `selection_check.domain` in that library's frozen record.

A size in the domain satisfies the index limits of both the hipBLASLt API and the kernels, and its
operands fit the memory budget. The [size-domain floor](size-domain-floor.md) also excludes the
sizes that no kernel derived for the library can serve.

`sizes.box` contains one interval for each of the four axes. Each interval ends at the largest value
allowed for that axis when the other three are set to one. The limits apply jointly, so a size
inside all four intervals can still be outside the domain. To check a complete problem, call
`shapes.outside_reason(problem, sizes)` with a live or recorded domain. It returns `None` if the
problem fits and the reason for the exclusion if it does not.

## Index limits and empty dimensions

A hipBLASLt matrix layout accepts 64-bit dimensions (see
[`hipblasLtMatrixLayoutAttribute_t`](../../../../library/include/hipblaslt/hipblaslt.h)), but a
kernel receives M, N, K, and the leading dimensions as unsigned 32-bit values. The batch count is a
signed 32-bit integer. For a batch count above one, each of the packed strides `M * K`, `K * N`, and
`M * N` must also fit an unsigned 32-bit index. When the batch count is one, the kernel never uses
these strides. Large sizes and batch counts also run into the launch-grid limits that
[Dispatch replay](dispatch-replay.md) describes.

Log-uniform sampling uses only positive values for M, N, K, and the batch count. Of the empty cases,
only K = 0 belongs to the domain.

- Kintsugi includes K = 0 in the domain as the `epilogue_only` stratum and records it in
  `sizes.epilogue_only`. The argument checks in `rocblaslt_mat_utils.hpp` do not trigger a quick
  return for K = 0, so the runtime still selects a kernel to apply beta, bias, and activation.
- When M = 0 or batch = 0, the runtime returns before selecting a kernel, so the domain excludes
  both cases.
- The same checks leave N = 0 to grouped GEMM. A plain GEMM with N = 0 has an empty output, so the
  sampler skips that case.

## Device memory

For packed A, B, and D with C aliasing D, the following sum must not exceed
`sizes.memory.budget_bytes`.

```
ceil(batch * M * K * bits_A / 8)
+ ceil(batch * K * N * bits_B / 8)
+ ceil(batch * M * N * bits_D / 8)
```

The bit widths come from the storage types of the problem. Each allocation is rounded up to a whole
byte, so the sum also covers packed 4-bit and 6-bit operands.

The budget is the value of `KINTSUGI_OPERAND_BUDGET_BYTES` if you set that variable before
synthesis. The value must be a positive byte count. If the scorer's profile reports the device's
memory capacity, the value cannot exceed that capacity. If you leave the variable unset, Kintsugi
uses `totalGlobalMem` from the scorer's profile as the budget. The profile includes this value only
when the device record supplies it, and the scorer's reference records omit it.

Kintsugi has no fallback budget. If the profile omits `totalGlobalMem` and you leave
`KINTSUGI_OPERAND_BUDGET_BYTES` unset, `shapes.domain` raises an error that names both missing
inputs, and every library in the job fails with that error. If you build from a reference record,
you must therefore set `KINTSUGI_OPERAND_BUDGET_BYTES` before synthesis, as the
[build runbook](runbook.md) does.

The domain record contains the budget and its source along with the operand bit widths and the
allocation rule. Neither `totalGlobalMem` nor the configured budget measures free memory on the
target GPU.

## Sobol draws

The sampler draws M, N, K, and the batch count together from a scrambled, seeded Sobol sequence. It
maps each coordinate `u` in the unit interval to a value of M, N, or K with this expression. The
batch count follows the [batch marginal](#batch-marginal) instead.

```
round(exp(log(lo) + u * (log(hi) - log(lo))))
```

The mapping is log-uniform, so each octave of an axis has equal weight before rounding. `lo` and
`hi` are the lower and upper bounds of the axis in `sizes.box`. With a
[size-domain floor](size-domain-floor.md#effect-on-the-size-domain), `hi` is the largest value
allowed for that axis when the other three are at their minimum values.

If a proposal violates a joint limit, the sampler rejects it and draws again. It never clamps a
proposal to the limit. Rejection and the later removal of duplicates change the marginal
distribution of M, N, and K, so the accepted sizes are not exactly log-uniform.

## Batch counts

The API accepts a batch count up to `2^31 - 1`, but applications use a small part of that range. A
log-uniform draw over the whole range would give most sizes a batch count that no application uses
and would make a single GEMM a rare draw, so the batch count has rules of its own.

### Batch buckets

`shapes.batch_bucket(batch)` returns the bucket of a batch count, which is `1`, `2-8`, `9-64`,
`65-1024`, or `above 1024`. The regimes, the batch strata, the library record, and the evaluation
manifest all group batch counts by these five buckets.

### Batch marginal

Every Sobol sample divides its draws among the parts that `shapes.batch_parts` returns.

- Half the draws are single GEMMs, because a single GEMM is the most common call.
- One draw in 32 has a batch count above 131,072, up to the limit of the domain. These draws keep
  the batch limit of the API, the launch-grid limits, and the memory budget exercised.
- The other draws are log-uniform from 2 to 131,072, which is the first power of two above the
  batch counts that product problem sets use. They form one part for each batched bucket, and each
  part receives the share of its octaves.

Each part receives a whole number of draws in proportion to its share. A sample of 512 draws
contains 256 single GEMMs, 37, 43, 58, and 102 batched sizes from the smallest bucket up, and 16
sizes beyond 131,072. The sampler spreads each part evenly over the sample, so the first sizes of a
sample follow the marginal too.

Within a part, the sampler proposes M, N, and K up to the largest value that fits beside the
smallest batch count of the part, so a batched part proposes matrices that its batch counts can
hold. If the domain does not reach a part, the other parts share its draws. If a part holds too few
sizes, the part with the next smaller batch counts receives its draws.

## Boundary strata

Sobol sampling rarely produces shapes that stress a kernel, such as those with a dimension of 1,
prime dimensions, or K much larger than M and N. To cover these cases, the sampler adds up to 32
draws from each boundary stratum to the training split. It takes these draws from Halton sequences,
which are also scrambled and seeded. The table lists the proposal ranges of each stratum before the
sampler applies the joint limits. `N_CU` is Origami's compute-unit count, taken from the scorer's
profile.

| Stratum | Proposed sizes |
|---|---|
| `tiny_m`, `tiny_n` | The named dimension takes each of the values 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, and 33 in turn. The other two dimensions range from 64 to 32,768, and the batch count is at most `N_CU`. |
| `prime` | The sampler uses a seeded random number generator to choose M, N, and K from the primes below 16,384. The batch count is one by design, and `batch_prime` is the batched counterpart. |
| `unaligned` | All three dimensions are odd and range from 65 to 16,383, and the batch count is at most `N_CU`. |
| `long_k` | M and N are at most 1,024, K ranges from 8,192 to 65,536, and the batch count is at most `N_CU`. |
| `short_k` | M and N range from 1,024 to 32,768, K is at most 128, and the batch count is at most `N_CU`. |
| `skinny_m`, `skinny_n` | One output dimension is at most 64, and the other ranges from 2,048 to 32,768. K ranges from 256 to 16,384, and the batch count is at most `N_CU`. |
| `large_square` | M and N have the same value `s` between 2,048 and 16,384. K ranges from `floor(s / 2)` to `floor(3 * s / 2)`. The batch count is one by design, and `batch_large_square` is the batched counterpart. |
| `large_<axes>` | There is one stratum for every non-empty set of large axes, from `large_m` to `large_m_n_k_batch`. An axis is large if its value exceeds 32,768 for M or N, 65,536 for K, or 1,024 for batch. Each named axis ranges up to its limit. Any unnamed dimension is at most 128, and the batch count is at most 8 unless batch is a named axis. |
| `batch_saturation` | The batch count ranges from `N_CU - 1` to `N_CU + 1`. M and N are at most 128, and K varies. |
| `batch_tile_saturation` | M and N are at least 129, so the matrix has several tiles of 128 and at most half of `N_CU`. The batch count is the one at which the tiles fill the compute units, one below it, or one above it, in turn. |
| `batch_2_8`, `batch_9_64`, `batch_65_1024`, `batch_above_1024` | There is one stratum for every batched bucket, and its batch counts stay in that bucket. `batch_above_1024` ends at 131,072. Each stratum shares its draws in turn among the six size classes listed below the table. |
| `batch_power_of_two` | The batch count is a power of two from 2 to 131,072. M, N, and K range from 16 to 8,192. |
| `batch_prime` | The batch count is a prime from 2 to 131,071. M, N, and K are primes from 17 to 8,209. |
| `batch_large_square` | The sizes are those of `large_square`, with a batch count from 2 to 64. |
| `epilogue_only` | K is 0, M and N are at most 32,768, and the batch count is at most `N_CU`. |

`shapes.py` derives the 15 `large_<axes>` strata from the list of four axes. A test independently
enumerates all non-empty subsets to catch a missing combination. `large_batch` covers the extreme
batch counts, from 1,025 up to the limit of the domain. A stratum that combines a large batch with
two large matrix axes needs more memory than a device has, so a domain with a device's memory
records it as excluded.

Each of the four bucket strata shares its draws in turn among six size classes. With fewer draws
than classes, the first classes receive them. In the `tiny` and `skinny` classes, the short side
alternates between M and N.

- In the `general` class, each dimension ranges from 16 to 8,192.
- In the `cube` class, M, N, and K have the same value between 16 and 8,192.
- In the `unaligned` class, all three dimensions are odd and range from 65 to 8,191.
- In the `tiny` class, one output dimension ranges from 1 to 33, and the other and K range from 64
  to 8,192.
- In the `skinny` class, one output dimension is at most 64, the other ranges from 2,048 to 32,768,
  and K ranges from 256 to 16,384.
- In the `long_k` class, M and N are at most 1,024, and K ranges from 8,192 to 65,536.

In the `prime` stratum, M, N, and K share an upper bound when the domain has no floor or when every
axis has a minimum of 2 or less. That bound is the smaller of 16,383 and the side of the largest
cube that fits the memory budget, `floor(sqrt(8 * budget / (bits_A + bits_B + bits_D)))`. If the
[floor](size-domain-floor.md#effect-on-the-boundary-strata) raises any minimum above 2, the sampler
draws the primes one dimension at a time.

Kintsugi records the reason for every stratum that the domain excludes. A stratum whose lower bounds
already exceed a limit appears in `sizes.excluded_strata` with that reason. When only some of the
values of `tiny_m` or `tiny_n` fit, the domain record identifies the first excluded value. When a
bucket stratum cannot hold a size class, the record names the stratum and the class, as in
`batch_65_1024 skinny`. A floor
adds [rules of its own](size-domain-floor.md#effect-on-the-boundary-strata) for strata that start
below the smallest size that a kernel reads.

## Splits

One builder produces four fixed splits from the search seed and the domain. After rounding, the
builder removes duplicate (M, N, K, batch) tuples within each split and skips any size already
assigned to an earlier split. In each round, the worst-case search draws a fifth sample that
excludes the unseen, routing, and final test sizes but can include training sizes. The proposal
counts in the table are taken before duplicates and excluded sizes are removed.

| Sample | Proposals | Seed | Use |
|---|---|---|---|
| train | 512 Sobol points and the boundary strata | `seed` | The search uses these sizes to select kernels and adds failing sizes to the training split after each round. |
| unseen | 1,024 Sobol points | `seed + 7919` | The search uses these sizes to assess each round and decide when to stop. It never uses them to select kernels. |
| routing | 512 Sobol points | `seed + 31337` | For a library of MAC kernels, Kintsugi uses these sizes to choose the route and the number of bands. |
| final test | 1,024 Sobol points | `seed + 1000003` | Kintsugi evaluates the library on these sizes once, after the rounds stop. |
| worst-case | 4,096 Sobol points and local refinements on all four axes | `seed + 104729 + len(train)` | In each round, the worst-case search checks these sizes for throughput loss above the limit, a missing kernel, or a missing model score. |

Because the round loop reuses the unseen sample to decide when to stop, the last round's unseen
results are not an independent test. Kintsugi never feeds the final test results back into the
search. [Selection check](selection-check.md) describes how the round loop uses the unseen,
worst-case, and final test samples.

The library record keeps every size that the search passed to its scorer.

- `sizes.splits` contains the four fixed splits as tuples, in the axis order of `sizes.axes`.
- `sizes.batch_buckets` counts the sizes of each fixed split by [batch bucket](#batch-buckets).
- Each round stores the dense and local points of its worst-case search in `worst_case_sizes` and
  the sizes that it added to the training split in `feedback_sizes`.
- `sizes.probes` contains the sizes scored outside the splits and rounds, including the
  [mode probe](legality.md) with M = N = K = 1,024.
- If an error stops the search, the failed library record lists all sizes scored so far in
  `sizes.observed`.

Kintsugi excludes all recorded sizes from the [fresh evaluation sample](#evaluation-sizes) and uses
recorded failures for the diagnostic sample. To identify the sizes that a search scored, Kintsugi
reads the record and never rebuilds a split from its seed.

The unseen statistics cover only sampled sizes that the shortlist can serve and do not estimate how
often those sizes occur in deployment.

## Regimes

A regime label has four fields separated by slashes, as in `balanced/compute/1/saturated` for a
single GEMM or `balanced/memory/9-64/starved` for a batched one.
Kintsugi uses the regime label for the MAP-Elites niches and selection groups that
[Selection](selection.md) describes. The selection check reports a separate row for each regime.

- The aspect is `tall` when `log2(M / N)` is above 2, `wide` when it is below -2, and `balanced`
  otherwise.
- Kintsugi compares arithmetic intensity (`2 * M * N * K * batch` divided by the total operand
  bytes) with the device ridge (peak throughput divided by memory bandwidth). The intensity is
  `memory` below one quarter of the ridge, `compute` at or above the ridge, and `mixed` in between.
- The batch field is the [batch bucket](#batch-buckets) of the size.
- The grid is `saturated` if `ceil(M / 128) * ceil(N / 128) * batch` is at least `N_CU`, the
  compute-unit count of the scorer's profile, and `starved` otherwise.

A library has one niche for each batch bucket of each aspect, intensity, and grid class that its
training sizes reach, so a kernel that is best at a batch count of 4 and one that is best at 4,000
stay apart.

### Regime statistics

A 95th percentile needs about 20 sizes to differ from the largest value, and the buckets split the
batched sizes of a sample four ways. For the statistics of a sample, `shapes.pooled` therefore
merges batched regimes until each has 20 sizes.

- The batched regimes that share an aspect, an intensity, and a grid class differ only in their
  bucket. The merge takes them in order of their number of sizes, smallest first.
- The merge stops when the merged regime has 20 sizes or contains every batched size of the class.
  The merged regime has `batched` in place of a bucket, as in `tall/memory/batched/saturated`.
- A regime that the merge does not need keeps its bucket, and a regime of single GEMMs is never
  merged.

A regime of batched sizes then has fewer than 20 sizes only when all the batched sizes of its
aspect, intensity, and grid class are fewer than 20. The merge depends on the sample, so a regime
can keep its bucket on the training sizes and be merged on the unseen sizes. The niches are not
merged. The per-regime rows of a round carry the names that the statistics used.

## Evaluation sizes

Once the freeze is verified, Kintsugi draws two samples for GPU evaluation of the frozen job.
Interpret them separately because only the fresh sample is independent of the job's searches. The
diagnostic sample contains sizes that a search scored and recorded as failures in its last round.
The [evaluation runbook](runbook-evaluation.md) contains the command that draws both samples, and
[Evaluation after the freeze](evaluation.md) describes how the sizes become a plan of timing cases.

For each library, Kintsugi draws a fresh sample from the recorded domain subject to two caps.
`max_mnk` bounds `batch * M * N * K`, and `max_elements` bounds `batch * (M * K + K * N + M * N)`.
The samplers apply both caps as they draw Sobol points and sample the boundary strata, so they
never discard a draw later for exceeding a cap. The Sobol points follow the
[batch marginal](#batch-marginal), so half of them are single GEMMs.

To build the fresh sample, Kintsugi reads the [recorded sizes](#splits) of every search in the job
and excludes any size that a search sent to its scorer. If the freeze lacks a library record or the
record omits its sizes, Kintsugi refuses to draw any evaluation sizes. Without that history, it
cannot establish that any size is independent of the library's search.

The stored set, `sizes.json`, contains both samples and tags each case with its sample.

- A `fresh` case is independent of the job's searches because none of them scored it.
- A `known_failing` case is a size that the search did not train on and that the library's final
  round flagged for a throughput loss above the limit, a missing kernel, or a missing model score.
  Kintsugi includes it in the evaluation set only if it meets both caps. Each round records at most
  eight sizes per failure category. The final round's worst-case search already scored these cases,
  so they help diagnose failures but tell you nothing about sizes that the search never saw.

A known failing size is never a fresh case, and the evaluation summarizes the two samples
separately.

The manifest stored with `sizes.json` uses schema `kintsugi.challenge-manifest/4` and lists the
number of cases in each sample, both per library and across the job. It counts the cases of each
sample by [batch bucket](#batch-buckets) under `batch_buckets`, and
`evaluation.speedup_by_batch_bucket` summarizes the measured cases of each bucket. It also reports
how many `known_failing` sizes each library recorded and how many Kintsugi kept for evaluation. For
each library and stratum, the manifest counts the fresh draws that were requested, made, dropped as
duplicates, dropped because a search had already scored the size, and kept. If the domain or a cap
rules out a stratum, the manifest records why.

With the default caps, `large_m_n`, `large_m_k`, and `large_n_k` are infeasible because each
requires more than 2^30 elements for a single operand. Raise `max_elements` to sample these strata.
If any library is left without a fresh case, Kintsugi refuses to draw.

The manifest includes `unverified_floors` only if at least one library has an
[unverified floor](selection-check.md#floor-checks). The entry lists each such library with the
reasons why its floor is unverified. For such a library, every stratum reason that comes from the
floor starts with `unverified: `. The sampler still skips the sizes that the floor excludes, even
though a kernel might serve them.

Kintsugi publishes the set once with a single directory rename. On each later call, it recomputes
the manifest and the ordered list of sizes from the freeze and returns the stored set only if both
match exactly. An edited subset fails this check even if its counts and digest match. Concurrent
calls return the first published set.

## Reproducibility

All builds share the defaults from `synth.synthesize` for the search seed, the number of
generations, and the number of offspring per generation. The default search budget is 40 generations
of 48 offspring each. You can override these settings from Python but not through the MCP server.
Kintsugi records the search settings under `search` in each library record and under
`provenance.search` in the job record.

Kintsugi reproduces the ordered parameter sets and kernel selections when the search settings,
profile, memory budget, TensileLite, Origami build, and Python dependencies stay the same.
`tests/test_identity.py` compares builds of the same request with different worker and helper counts
to verify that neither count affects the results.

### Sources of variation

The derived state of a kernel includes a cycle count, `MathClocksUnrolledLoop`, which TensileLite
computes with Origami. For kernels with more than 16 waves, the count is reproducible only if the
Origami build includes the fix for its local-read queue. Without the fix, the count can vary between
derivations, which changes the kernel's derived state, record, and logic file.

After kernel selection, Kintsugi runs a time-limited minimum-cover solve for each library. If the
solve times out, its result depends on system load.

Each Solution UID contains the time in milliseconds and 24 random bits, so rebuilding the same
request produces files with different contents and hashes. The seed for sampling evaluation sizes
also changes because Kintsugi derives it from those hashes. A byte comparison cannot tell you
whether two frozen jobs are the same build, so use the [job comparison tool](job-identity.md).

## Related pages

- [Size-domain floor](size-domain-floor.md)
- [Comparing two frozen jobs](job-identity.md)
- [Selection](selection.md)
- [Selection check](selection-check.md)
- [Dispatch replay](dispatch-replay.md)
- [Evaluation after the freeze](evaluation.md)
- [Build runbook](runbook.md)
- [Evaluation runbook](runbook-evaluation.md)
- [API reference](../api-reference.md)
