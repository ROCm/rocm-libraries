# GPU evaluation of the gfx1201 libraries

Two GPU evaluations timed the frozen libraries of the [gfx1201 case study](case-study-gfx1201.md).
The first compared them with the shipped libraries on sizes drawn for the first frozen build. Over
the cases that passed strict verification on both sides, the geometric mean throughput ratio
(zero-shot over shipped) was 1.111, or 0.999 without fp64. The second ran the product team's
out-of-box test set with a newer develop tree as the baseline. Its ratio was 0.896 over all timed
fp32, fp16, and bf16 rows, regardless of verification.

Both evaluations ran as scripts outside Kintsugi, before its evaluation tools existed. The
[evaluation runbook](runbook-evaluation.md) describes the procedure that replaced these scripts.
All GPU work followed the freeze, and each evaluation checked the frozen logic files against
`libraries.sha256` before it built libraries from them. The scripts copied the libraries but never
edited them, and neither evaluation fed results back into the build that produced the libraries.

The scripts also ran the bench's strict verification. Kintsugi treats a configuration as valid once
TensileLite accepts it, so the evaluation procedure in the runbook calls for no correctness test.
When a kernel computes a wrong result, the bug is in TensileLite's code generation or validation,
and the fix belongs there.

Both evaluations timed the libraries from the case study's final build. Some comparisons also
include two of its earlier builds, the first frozen build and the last development build.

## Evaluation against the shipped libraries

### Sizes

The sizes came from a generator script that refused to run unless the job's `FROZEN` marker existed
or it was given `--allow-unfrozen`. To derive its seed, the script hashed a domain name together
with the digest of the frozen library list. It generated a set of sizes for each combination of
type and layout, and each size could have several tags.

| Tag | Sizes |
|---|---|
| Sealed | 16 log-uniform draws and 4 draws from boundary strata, with `M * N * K` capped at 2^37 and the fp64 footprint capped at 14 GiB |
| Above the limit | Up to 4 worst-case sizes above the limit, taken from the synthesis records |
| Continuity | Sizes from an earlier evaluation of count-minimizing libraries (one layout per type) |
| Extra | Two sizes adjacent to one that produced a rounding difference in the output, plus four fresh int8 cases |

Together, the sets contain 1,302 cases. Both sides passed strict verification on 1,268 of them, and
these cases form the primary population. Membership in the primary population therefore depends on
observed results.

The final build was evaluated on the same sizes as the first frozen build. The two size manifests
are byte-for-byte identical and record the first frozen build's domain, list digest, and seed.
Evaluating the first frozen build on these sizes had exposed the defect in vector kernels.

All 144 measured cases at sizes above the limit came from the first frozen build. The final build's
lists, capped at eight sizes above the limit per library, include 123 of those cases (112 for MI
libraries, 8 for fp32, and 3 for fp64).

The evaluation of the final build was therefore a paired follow-up to a generator fix. Reusing the
sizes ruled out an independent blind test. When you follow the runbook, Kintsugi draws evaluation
sizes from the current job's frozen libraries.

### Measurement and analysis

The evaluation compared two trees that came from the same source and differed only in the gfx1201
logic for the problem types in the build. The script that replaces the logic files must visit every
CU directory and every chip-ID directory for the architecture. The base tree predates the develop
tree used in the second evaluation.

The scripts ran `--verify_strict` on every case, and three times on the cases marked for a repeat.
For every case, including those that failed verification, they interleaved five `--adaptive`
timing repetitions per side and alternated which side ran first. The throughput ratio of a case is
the median zero-shot throughput divided by the median shipped throughput.

A fixed count, `-i 48 -j 4`, had produced bimodal timings with a spread of up to 29 %, so timing
noise determined the ranking of the fast kernels. For the sensitivity analysis, the scripts applied
the spread test `(max - min) / median <= 0.05` to each side. They kept all primary cases, including
the 60 that exceeded the threshold.

The analysis checked that each case was complete, with one or three verifications and five numbered
timings per side, and that both sides had identical options and the same problem. For every timed
launch, it checked that the kernel came from the right library and that its UID matched the one
recorded during verification. Fallbacks and cases without a solution are reported separately.

The analysis computed the geometric mean, `exp(mean(log ratio))`, for each type and across all
types, weighting each combination of type, layout, M, N, and K equally. Comparisons between builds
include only cases common to both.

### Hardware

The evaluation ran on gfx1201 nodes of a cluster and was not restricted to one GPU model. Across the
36 combinations of type and layout, the device names reported in the first repetition were R9700 (3
combinations), RX 9070 XT (3), and the generic name "AMD Radeon Graphics" (30). The GPU build
staged its trees on node-local storage, and the digests of the staged libraries were logged.

The job script recorded the exit status and did not retry. Signals terminate about 4 % of bench
processes on a local workstation. On the cluster, one node hung during its first verification until
the 900 s timeout. For later runs, consider retrying a launch only when a signal has terminated the
bench process.

### Results

Each throughput ratio compares the zero-shot library with the shipped library of the base tree. The
analysis checked the UID of each launched kernel, and the geometric means were recomputed from the
per-size records. The scripts reused the first frozen build's [sealed draws](#sizes) to evaluate
the final build.

| Population | Cases | Distinct sizes | Throughput ratio (zero-shot/shipped) |
|---|---:|---:|---:|
| All timed | 1,302 | 840 | 1.104619 |
| Primary (both sides pass strict verification) | 1,268 | 829 | 1.111353 |
| Primary without fp64 | 1,124 | 742 | 0.998589 |
| Primary with a spread of at most 0.05 on each side | 1,208 | 813 | 1.118242 |
| Sealed draws, primary | 710 of 720 | 710 | 1.183687 |
| Sizes above the limit | 144 of 144 | 66 | 1.046792 |
| Continuity subset | 409 of 432 | 48 | 1.019727 |
| MI types only | 980 | | 1.066863 |
| fp32, fp16, and bf16 only | 432 | | 0.929910 |

The per-type ratios include only primary cases.

| Type | Throughput ratio (zero-shot/shipped) |
|---|---:|
| fp32 | 0.637 |
| fp64 | 2.562 |
| fp16 | 1.104 |
| bf16 | 1.144 |
| int8 | 1.063 |
| fp8 | 1.068 |
| bf8 | 1.012 |
| fp8 with bf8 | 1.030 |
| bf8 with fp8 | 1.045 |

The fp64 ratio does not mean that the zero-shot fp64 library is uniformly fast. The base tree
shipped only one or two Equality solutions per layout for gfx1201 fp64, and it lacked the
replacement logic from the upstream pull request #18329. On the fp64 cases at sizes above the
limit, the ratio was 0.417, and it was 0.10 in one NT case.

In each comparison between builds, the two ratios are geometric means over the same matched cases.

| Comparison | Matched cases | Earlier ratio | Final build ratio |
|---|---:|---:|---:|
| Count-minimizing libraries to the final build | 364 | 0.706098 | 1.029595 |
| Count-minimizing libraries to the final build, fp32 only | 48 | 0.629 | 0.669 |
| Count-minimizing libraries to the final build, int8 only | 4 | 0.872081 | 0.769186 |
| Last development build to the final build | 409 | 1.037501 | 1.019727 |

For the 8-bit types among the 364 matched cases, the ratios ranged from 0.55 to 0.58 with the
count-minimizing libraries and from 0.95 to 0.97 with the final build. The four matched int8 cases
are too few for a conclusion. The count-minimizing libraries had a geometric mean ratio of 0.707388
over their 366 eligible cases. With the final build, 45 more cases became eligible and 2 lost
eligibility.

### Kernel match

The [dispatch replay](dispatch-replay.md) reproduces the runtime's kernel selection on the CPU. A
case matches when the UID of the selected kernel equals the UID recorded for the GPU launch.

| Build | Cases matched |
|---|---|
| Last development build, replayed with the corrected scorer | 468 of 468 |
| First frozen build | 1,291 of 1,302 |
| Final build | 1,299 of 1,302 |

The final build had 3 mismatches, all at TN 128x4096x4096 for fp8, bf8, and bf8 with fp8. In a
diagnostic run at the same size on the first frozen build, Origami ranked the launched kernel
second, 0.44 % behind its first choice. That is consistent with a near tie, but it does not prove
the cause of the mismatches.

Of the 4,532 generated kernels, only 731 distinct zero-shot kernels ran on a GPU during the
evaluation, including 718 in primary cases.

### Strict verification

Of the 1,302 cases, 24 failed strict verification on both sides, 6 failed only with the zero-shot
libraries, and 4 failed only with the shipped ones. The zero-shot libraries therefore failed 30
cases (4 for fp8), compared with 28 (1 for fp8) for the shipped libraries. After the vector kernels
were fixed in TensileLite, fp32 passed 144 of 144. The bench counts failed checks in
`validation.failures`, regardless of how many elements differ.

In each of the 6 cases that failed only with the zero-shot libraries, one bf8 output element was
off by one step of the 8-bit format. Tests on earlier builds pointed to data-dependent rounding of
the output as the cause.

In a repeat on the first frozen build, six cases passed with exact `rand_int` data, while the
shipped library failed at some of the same sizes with `trig_float` data. The repeat included fp8
with bf8 at NT 3671x127x11197, where both sides failed in the final build. It left out fp8 TN
4096x11008x4096, which a diagnostic on the last development build covered. The diagnosis carries
over because the MI kernels are identical in the first frozen build and the final build.

Not all six cases that failed only with the zero-shot libraries in the final build were run again.
The accumulator values before the conversion were never reconstructed. The failures stay outside
the primary population, and the diagnosis has not been signed off.

### Interpretation

The libraries built on the CPU without existing logic delivered about the same throughput on MI
types as the tuned libraries shipped in the older base tree (ratio 1.067). The ratio was 0.930 for
fp32, fp16, and bf16 combined. Excluding fp64 lowered the overall ratio from 1.111 to 0.999. For
fp32 alone, zero-shot throughput was 0.637 times the shipped library's throughput. The
[roofline](scoring.md) is the leading explanation for that gap, but the model has not been
validated.

The evaluation gives no bound on throughput loss. The selection checks apply only to the model, and
none of them recorded a passing round. With the first frozen build's sizes, the evaluation covered
9 of the 32 supported gfx1201 types and 36 of the 138 required combinations of type and layout.

## Evaluation on the product out-of-box test set

The second evaluation timed the final build on the product dashboard's own out-of-box test set,
using a reconstruction of the product team's timing method.

### Setup

The evaluation compared zs with two baselines from the same develop tree.

| Variant | Library |
|---|---|
| dev | A develop tree newer than the base tree of the first evaluation |
| devpr | dev with the gfx1201 logic changes from four pull requests (#16616, #17104, #18438, and #18446) |
| zs | dev with its 60 gfx1201 logic files for the built problem types replaced by the 36 frozen files |

A fifth pull request, #14975, was tested separately. The zs variant was timed with the same binary
as dev, so the two differ only in `HIPBLASLT_TENSILE_LIBPATH`.

### Method

The product team's tools were unavailable, so the evaluation used a timing method adapted from the
workbook, the dashboard pages, and the stored runs for each row.

| Setting | Value |
|---|---|
| Solution selection | `--algo_method heuristic --requested_solution 1` |
| Scalars | Alpha 1 and beta 0 |
| Data cache | `--rotating 512` |
| Initialization | `--initialization trig_float` (specified by the owner and absent from the database) |
| Iterations | `--cold_iters J --iters J`, with J calculated separately for each row |
| Instruction-cache flush | Off |
| Timer | Host timer |
| Workspace | 128 MiB |
| Clocks | Not pinned |

The count J follows an inferred rule, in which times are in seconds, `b` is the batch count, and
each `s` is an element size in bytes.

```
J         = max(1, ceil(100 ms / (max(T_compute, T_memory) + 6 us)))
T_compute = 2 * m * n * k * b / (ops_per_clock_per_CU * 2.35e9 * 64)
T_memory  = b * (m * k * s_A + n * k * s_B + m * n * s_D) / 644.6e9
```

The inferred R9700 values of `ops_per_clock_per_CU` are 256 for f32, 1024 for f16, and 2048 for f8.
With the constants of an MI355X, the rule reproduces only 21 of the 3,650 stored iteration counts.

### Measurement and metrics

All runs used R9700 nodes with 32 GB. For each row, the scripts ran the variants back to back on the
same GPU in rotating order, with one process per variant. Each job had to prove which library it
loaded, using `HIPBLASLT_LOG_LEVEL=4` and digests of the library directory. As in the first
evaluation, the analysis checked the UID of the launched kernel. Starting with the third stage of
the evaluation, the scripts unset the `TENSILE_*` and `HIPBLASLT_*` selector variables and logged
them explicitly.

The analysis divides zs throughput by baseline throughput for each row, then reports the geometric
mean and the 10th, 50th, and 90th percentiles of those ratios. Ratios within 2 % of 1 count as
ties, with wins above that band and losses below it. A row flips when zs is more than 5 % faster
than the baseline in one pass and more than 5 % slower in the other.

### Results

The evaluation measured 3,520 of 4,910 rows. The geometric mean for the built types includes all
2,300 timed fp32, fp16, and bf16 rows (575 per transpose), regardless of verification.

| Scope | Rows | Throughput ratio (zs/dev) | Throughput ratio (zs/devpr) | Throughput ratio (devpr/dev) |
|---|---:|---:|---:|---:|
| Built types (fp32, fp16, and bf16), all timed | 2,300 | 0.895846 | 0.894208 | 1.001832 |
| fp32 | 700 | 0.753 | 0.753 | 1.000 |
| fp16 | 800 | 0.969 | 0.967 | 1.003 |
| bf16 | 800 | 0.963 | 0.961 | 1.002 |
| TF32X3, which uses the same fp32 logic | 700 | 0.760 | 0.760 | 1.000 |
| F8, a control | 520 | 1.000 | 0.881 | 1.135 |

The F8 rows are a control and do not measure a zero-shot library. For these rows, zs used develop's
logic, because they write bf16 and the final build's f8 library writes bf8. With the same logic on
both sides, 514 of the 520 ratios against dev fell within 2 % of 1, which supports the 2 % tie
band.

Across the 2,300 rows, zs recorded 382 wins, 314 ties, and 1,604 losses against dev. The 10th,
50th, and 90th percentiles of the ratio were 0.700, 0.917, and 1.088.

For large K, zs won against dev on fp16 and bf16. In the category "large K, very small M and N",
the ratio was 1.288 with fp32 included, 1.489 for fp16, and 1.480 for bf16. Individual rows
reached ratios of 3 to 5. On large square shapes and on batched shapes, zs ran 5 to 15 % slower
than dev. The ratio for small and skinny fp32 rows ranged from 0.18 to 0.31. The final build has 4
to 7 fp32 solutions per transpose, compared with 78 to 83 in develop.

The scripts could not measure 100 fp32 rows and 100 TF32X3 rows because the device ran out of
memory. Representative probes found no solution for TF32X1 or the MX types on develop.

Three variations of the method changed the ratio little, and the selections were identical across
the passes.

| Variation | Rows | Throughput ratio (zs/dev) |
|---|---:|---:|
| Primary pass, all timed | 2,300 | 0.895846 |
| `--flush` on | 2,300 | 0.903404 |
| Warm-up of `ceil(J / 5)` | 2,268 | 0.896558 |
| Rows where both sides pass strict verification | 1,455 | 0.922026 |

Of the 2,300 rows timed with zs and dev, 752 had no strict verification result.

| Outcome | Rows |
|---|---:|
| Success on both sides | 1,455 |
| Failure on both sides | 81 |
| Failure with zs only | 10 |
| Failure with dev only | 2 |
| Unverified rows | 752 |

All 752 unverified rows were ties or losses. Their geometric mean ratio was 0.843487, so excluding
them raises the aggregate. Of the 382 wins, 349 passed on both sides, 31 failed on both, and 2
failed only with zs.

The 10 rows that failed only with zs all used fp32 with M or N equal to 1 and a very large K. The
norm error exceeded the 1e-5 limit with zs (1.5e-5 to 4.4e-5) and was about 1e-6 with dev. A
difference in the order of accumulation could explain the gap.

### Differences between the two evaluations

The ratio was 1.111 for cases that passed strict verification on both sides in the first
evaluation and 0.896 for all timed fp32, fp16, and bf16 rows in the second.

The product set contains many large, batched, and skinny shapes and no fp64, int8, or bf8 rows. In
the first evaluation, including fp64 raised the overall ratio from 0.999 to 1.111. For the 432
fp32, fp16, and bf16 cases in that evaluation, the ratio was already 0.930. The second evaluation
used a newer develop tree as its baseline.

The size mix, the verification filters, the devices, the methods, and the baseline all changed
together, so the two evaluations cannot isolate the effect of the newer develop tree. Both
evaluations agree that fp32 is the weak type. It had the lowest throughput ratio in each, 0.637 in
the first and 0.753 in the second. At the time of the case study, no GPU evaluation had compared
all supported gfx1201 types against a current baseline on freshly drawn evaluation sizes.

### Lessons from the run

- The bench in that develop tree did not support `--output_json`.
- `--flush` takes no value. With `--flush true`, a whole pass exited with status 255 while Slurm
  reported the job as completed.
- Classify each row from the bench's output, because the bench exits 0 even when it prints
  `NO solution found!`.
- Wait for balanced repeats before you rank the highest and lowest ratios. A single slow run of
  develop produced an apparent maximum of 10.8.
- Attempt every row, whatever the memory model predicts. It predicted that 264 rows would not fit
  on the GPU, but 64 of them ran.

## Relation to the default methodology

Kintsugi bases its [default evaluation methodology](evaluation-methodology.md) on the second
evaluation. Like the product recipe and the second evaluation, the default fixes the iteration
count of each case. No product lane uses the adaptive mode, which the first evaluation used for its
five repetitions.

Kintsugi computes the iteration count from the nominal device limits for the job's architecture.
The second evaluation used the limits of the R9700, so the two methods can produce different counts
for the same case.

The default leaves the instruction-cache flush off and uses the same iteration count for warm-up
and timing. In the second evaluation, the aggregate ratio was 0.896 in the primary pass, 0.903 with
the flush on, and 0.897 with a warm-up of `ceil(J / 5)`.

The default timing command clears `HIPBLASLT_TUNING_FILE` along with the two selector variables
that the second evaluation cleared. To verify which library each side loaded, the plan calls for
one launch per side with `HIPBLASLT_LOG_LEVEL=4` and the digests of the library directory, as in
the second evaluation.

The second evaluation used the same GPU with unpinned clocks for both sides. The scripts ran them
back to back and alternated which side ran first. An evaluation plan cannot observe these
conditions, so the methodology has no settings for them.

## TensileLite defect on gfx1201

A later probe of large sizes on an R9700 exposed a defect in TensileLite's buffer-load kernels,
where the 32-bit step of a buffer load can wrap. The step is the product of the leading dimension,
the split that the caller sets, `DepthU`, and the element size. `BufferLoadOffsetLimitCheck` bounds
the step without the split, so it admits a request whose step reaches 2^32. The step then wraps,
and the result is wrong.

The fp64 NN case used `--splitk 4`, with M and lda of 4,194,304, N of 1, and K of 256. For the
kernel with `DepthU` 32, strict verification measured a norm error of 0.43 on exact integer inputs
with alpha 1 and beta 0. The defect is TensileLite's to fix, and Kintsugi adds no rule or
workaround for it.

## TensileLite defects on gfx950

Strict verification on exact integer inputs with alpha 1 and beta 0 exposed two more defects on an
MI350X (gfx950). Both affect kernels that read their operands through buffer offsets, and both
fixes belong in TensileLite.

For fp64 NN with M and N both set to 16, the shipped library's first choice faults when K is within
8 of the offset limit. The kernel triggered an illegal memory access at every K tested from
33,554,424 through 33,554,431, the largest K that it admits. The results were exact at 33,554,417
and below.

One fp32 TN kernel returns wrong results whenever it is admitted (M or N below 4). It has
`MatrixInstruction [4, 4, 1, 16]`, a 4x64 macro tile, and `DepthU` 16. When launched by its
solution index with M and N set to 2 and K set to 1000, the kernel returned two wrong results out
of four.

## Related pages

- [gfx1201 case study](case-study-gfx1201.md)
- [gfx1201 build measurements](case-study-gfx1201-build.md)
- [Evaluation runbook](runbook-evaluation.md)
- [Default evaluation methodology](evaluation-methodology.md)
- [Scoring](scoring.md)
- [Dispatch replay](dispatch-replay.md)
- [Limitations](limitations.md)
