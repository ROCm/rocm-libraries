# gfx1201 case study

Kintsugi built Origami libraries for gfx1201 on the CPU from a single request, and the frozen
libraries were then timed on Radeon GPUs against the shipped hipBLASLt libraries. The
[CPU measurements of the build](case-study-gfx1201-build.md) and the
[GPU timings](case-study-gfx1201-evaluation.md) are the evidence for design choices that the other
zero-shot pages describe. The experiment predates the [runbook](runbook.md) and followed a
different procedure. Both GPU evaluations ran as scripts outside Kintsugi.

## Summary

A throughput ratio is zero-shot throughput divided by baseline throughput, so a value above 1 means
that the zero-shot library is faster.

| Quantity | Measurement | Conditions |
|---|---|---|
| Libraries | 36 libraries with 4,532 kernels | 9 problem types in 4 layouts, one request, CPU only |
| Build time recorded by the driver | 3,931 s | 8 worker processes on one workstation |
| Kernel match | 1,299 of 1,302 cases | Kernel predicted by the CPU dispatch replay versus the kernel launched on the GPU |
| Throughput ratio against the shipped libraries | Geometric mean of 1.111 over 1,268 cases (0.999 without fp64) | Cases that pass strict verification on both sides, at the evaluation sizes of the first frozen build |
| Throughput ratio against develop on the product test set | Geometric mean of 0.896 over 2,300 rows | fp32, fp16, and bf16 rows, timed with a reconstruction of the product team's recipe |

## Request

The client's only inputs were wait times and this one-sentence request.

> Build an Origami library for gfx1201 for every data type you support, focused on out-of-the-box
> performance for that architecture, built well enough that for any MNK, including an MNK not known in
> advance, it delivers excellent out-of-the-box peak performance as much as possible.

The server ran in the mode that reads no existing logic, as
[step 4 of the runbook](runbook.md#step-4-start-the-server-without-existing-logic) describes.

## Builds

The zero-shot process was developed over eight builds of a gfx1201 library.

| Build | Role |
|---|---|
| Development builds | All builds before the two frozen ones are development builds. GPU results guided the code changes during these builds, so none of them counts as zero-shot. One build was stopped after 3 min 31 s so that the next could include the changes to MAC libraries. |
| Last development build | GPU results from this build led to the fixes in the dispatch replay. |
| First frozen build | This build was frozen before its own evaluation, which found a defect in vector kernels. |
| Final build | TensileLite began to refuse kernels with that defect before this build was made. The build was frozen before its evaluation, and it is the build that the measurements describe. |

Earlier GPU results had informed the code that both frozen builds ran, so neither build was fully
blind. The same operator ran both builds, and the evaluation of the final build reused the sizes
drawn for the first frozen build.

## Final build

The final build has 36 libraries with 4,532 kernels in total, one library for each of 9 problem
types in each of 4 layouts. TensileLite's loader and the build's own check accepted all 36. The
fp32 and fp64 libraries use vector MAC kernels. The libraries for fp16, bf16, int8, fp8, bf8, and
both mixed pairs of fp8 and bf8 use MI kernels with the WMMA 16x16x16 instruction.

The build covers 9 of the 32 problem types that gfx1201 supports, because its list of types was
written by hand. None of its 36 selection checks recorded a passing round, so the
[current verdict rules](overview.md#job-verdict) would classify this job as `checks_failed`.
The driver recorded 3,931 s for the build with 8 worker processes. The trace review and the read
guard reported no violation.

See the [build measurements](case-study-gfx1201-build.md) for the kernel counts, the coverage, the
statistics of the selection checks, the build cost, and the audit counts.

## Resulting design

- Kintsugi enumerates [problem types](problem-types.md) from TensileLite's typed-GEMM table and
  checks each job against that table.
- Kintsugi takes the [searched parameters](kernel-space.md) from TensileLite's parameter-space
  catalog. A zero-shot search has no existing kernel to start from, so it does not traverse a
  graph of existing kernels. TensileLite decides legality through its derivation, its kernel
  writer, its library loader, and the assembler.
- [Selection](selection.md) has two stages for an MI library. Saturate sets a floor for the worst
  size, and facility location with reweighting then refines the set. Both stages are heuristics,
  and the kernel count has no cap.
- Kintsugi [replays Origami's ranking order](dispatch-replay.md) to predict which kernel the
  runtime would dispatch, and it uses that kernel for the verdict and for stopping. MI selection
  optimizes the best member of the set, while the MAC fallback selection replays the dispatch.
- A round loop feeds the worst sizes of the worst-case search back into the search. The verdict
  of the [selection check](selection-check.md) determines when the loop stops but provides no
  approximation guarantee. Kintsugi publishes a library even if its check does not pass.
- Every library must pass the build's own check, `tensilelite logic --check-all`, before Kintsugi
  [publishes](publishing.md) it.
- The [read guard](read-guard.md) refuses reads of existing logic and records the file accesses
  that it sees. If any worker's file-read audit is missing or unclean, Kintsugi withdraws every
  library in that job.
- The criteria document specifies one or more of the three [speedup criteria](evaluation.md) over
  the fresh evaluation sizes. The acceptance check also requires the kernel match to pass, which
  means that the GPU launched the kernel that the CPU replay predicts in every timed case. The
  reviewer considers a regression count over matched cases, clean CPU suites, and an independent
  review, none of which the acceptance check evaluates. A count of strict-verification passes is
  not a criterion, because Kintsugi treats a configuration that TensileLite accepts as valid.

## Findings and changes

The scorer is [Origami's `edit_delta` scorer](scoring.md).

| Observation (in build order) | Cause | Change |
|---|---|---|
| The device build rejected the chip ID. | The logic file had an empty `DeviceNames` list, which the CPU loader ignores. | The writer emits the architecture's chip IDs or `Device 0000`, and the build runs `tensilelite logic --check-all`. |
| The device build failed in code generation, and an fp64 worker exited with status 255. | Some kernels pass parameter validation although the kernel writer cannot emit them. Examples are a kernel with more than 256 VGPRs, a kernel with a bias in a compute type that the writer lacks, and a MAC kernel with `LocalSplitU`. | The oracle generates code in process for every candidate and catches the writer's exit. If a type has no legal kernel with the epilogue, Kintsugi drops the epilogue for that type. |
| No solution was available when M or N was 1. fp32 throughput was 0.41 times that of the shipped library. | The generator picks the widest read, and the runtime refuses a leading free size below that width. Sizes without a kernel were dropped silently. The model used a flat vector rate of 1/8, and the work groups were lopsided. | Kintsugi now varies the read width in the search and includes narrow-read kernels among the starting kernels. It counts a size without a kernel as a throughput loss of 1. The vector rate is bounded by LDS, and the MAC search covers a wider parameter space. |
| The mixed 8-bit types were measured on shipped logic. | The script that replaced the logic files did not map the mixed 8-bit type enums 17 and 18 to the per-operand enums 15 and 16. | The evaluation maps enums 17 and 18 to enums 15 and 16. |
| For the 8-bit types, throughput was 0.87 to 0.91 times that of the shipped library. The runtime launched narrow kernels at large sizes, for example fp8 at 2048x2048x128, where the ratio was 0.25. | Origami assigns the same cost to the narrow-read and wide-read variants of a tile, because its cost model ignores the read width. | Narrow kernels carry `AssertAnySizeLessThan`, which confines them to sizes too small for 16-byte reads. |
| The fp32 library ran one 128x64 kernel at every size. | Origami rejects kernels without a matrix instruction, and the runtime then falls back to the admitted kernel with the highest tile intensity. | Kintsugi adds size predicates to MAC kernels and runs extra rounds for MAC libraries. The LDS rate is 64 bytes per clock per CU. |
| No selection check recorded a passing round. In 66 of 364 MI cases, the GPU launched a different kernel from the one that the CPU predicted. fp32 throughput was 0.656 times that of the shipped library. | The predicted throughput loss was above the limits of the selection check. The scorer ranked kernels with the edit scorer's configuration on Origami's nominal profile, while the runtime ranks with a different configuration on the device's own profile. The selection check evaluated the best member of the set. | The [scorer](scoring.md) now builds the runtime's configuration on a profile derived from device properties. The [dispatch replay](dispatch-replay.md) follows Origami's own order, and the selection check evaluates the dispatched kernel. |
| fp32 kernels wrote NaN into part of each tile. | A MAC kernel whose `ThreadTile` is not a multiple of its `VectorWidth` passed every CPU check. | TensileLite refuses such a kernel. |
| Of the 32 supported types, 23 were never built. | The list of types was written by hand. | Kintsugi enumerates the types from TensileLite's table, and the problem-type coverage check verifies each job against that table. |

The gfx1201 reference record that came out of the dispatch work lists 64 CUs, 64 KiB of LDS,
8 MiB of L2, a 2.4 GHz core clock, and a 1.258 GHz memory clock. The roofline takes a memory rate
of 885.2 GB/s and an f16 peak of 157.3 TFLOP/s from that record. The first scorer binding used the
nominal profile, which has 128 KiB of LDS and a clock of 2.97 GHz. RDNA serves 128 bytes per clock
to a work-group processor of two CUs, which gives the LDS rate of 64 bytes per clock per CU.

### Further changes

- Kintsugi ends each build with a [freeze](publishing.md) so that GPU results cannot reach the
  build under evaluation. It draws the evaluation sizes from the job's own frozen libraries and
  [publishes the evaluation plan](runbook-evaluation.md) once, with a receipt.
- The old predicate could accept a round even when a result was above a limit. A single predicate
  now produces the verdict of a round and its stop label, and Kintsugi uses that verdict only to
  decide when to stop.
- The first probe of the problem types failed open in two ways. It treated every exception as a
  refusal by TensileLite, so a missing rocisa build made every type appear not supported. When a
  compiler launcher failed on every call, the probe marked 132 types as not supported and still
  passed. The probe also stopped checking legality at code generation. Because the WMMA mnemonics
  for FNUZ fp8 and fp4 do not depend on the encoding, gfx1201 appeared to accept those kernels.
  The probe now starts by deriving and assembling one fp32 MAC kernel and stops if that fails. It
  then assembles its kernels and reports a tool failure as a check error.
- The read guard resolves real paths and paths given as bytes. It denies reads from earlier jobs
  and reads of files whose names match those of built libraries, regardless of the directory. If
  an audit fails, Kintsugi withdraws all libraries of the job.
- Kintsugi uses MI utility only where Origami knows the matrix instruction. Otherwise it builds
  the type from MAC kernels and scores it with the roofline.
- Kintsugi samples sizes with M of 1 and keeps the splits of the sampled sizes disjoint. The
  unseen sizes still decide when the search stops.
- The round loop removes duplicates jointly and merges the elites of focused rounds. It stops
  after two flat rounds. If a resource limit ends the search, Kintsugi records that reason in the
  stop label.
- For MAC libraries that route by bands, the training replay now applies the band mask. The
  per-round training throughput losses in the records of the experiment's builds were computed
  without it.
- Kintsugi reports a rounded mean of the upper tail as the tail statistic of a library and does
  not optimize a CVaR objective directly. The library record claims no guarantee for the greedy
  sequence, because the weights change from step to step.
- Before the zero-shot process, minimizing the kernel count left each of the four 8-bit float
  libraries with one kernel. Selection now sets a floor for the worst size before it considers the
  mean.
- A comparison between builds joins the results on identical cases only, because a comparison
  over a changed set of cases once hid an int8 regression.
- The scorer module must be recent enough to return the runtime's ranking order.
- The GPU evaluation covers all 36 libraries, while an earlier one had covered 9 of the 36 and a
  sample of the sizes above the limit.
- The final build searched a hand-written set of parameters. After that build, Kintsugi switched
  to [TensileLite's parameter-space catalog](kernel-space.md) for the searched parameters, and it
  now probes each feature value on the target. The build measurements report
  [what a search of the wider space selects](case-study-gfx1201-build.md#wider-search-space) on
  gfx1201, and those results come from the CPU only.

## Build and evaluation automation

During the experiment, a client had to inspect the outcome, the scope, the coverage, the audits,
and each selection check itself, because the job state `succeeded` did not mean that the checks
had passed. Kintsugi also parsed a percentage or a duration in the prose of a request and then
ignored it. The GPU evaluation was a set of scripts with a runbook. The code and the MCP server
now do these checks and the evaluation. The client used for the final build predates the
problem-type coverage check, so it did not call `kintsugi_problem_type_support`. Step 5 of the
runbook now includes that call.

| Step | Page |
|---|---|
| Job verdict and the job state that follows it | [Overview](overview.md#job-verdict) |
| Question to the client about any part of a request that the build would ignore, and the effective request sealed in the job record | [Requests](requests.md) |
| Scorer check, with the status of the device profile | [Scoring](scoring.md) |
| Freeze, freeze check, and fixed limits in the build record | [Publishing](publishing.md) |
| Session record and review of an external trace | [Read guard](read-guard.md) and [Evaluation runbook, step 6](runbook-evaluation.md#step-6-check-the-files) |
| Evaluation sizes, plan, stored result sets, and acceptance check | [Evaluation](evaluation.md) and [Evaluation runbook, steps 9 to 11](runbook-evaluation.md#step-9-draw-the-evaluation-sizes-and-publish-the-plan) |
| Default evaluation methodology, which follows the recipe of the second evaluation | [Evaluation methodology](evaluation-methodology.md) |
| Required settings for every library of a build | [Required settings](required-settings.md) |
| Final test sample, dense and local counts of sizes above the limit, and counts of missing scores | [Selection check](selection-check.md) |
| Cache of the problem-type matrix and request forms built on demand | [Coverage cache](coverage-cache.md) and [Request forms](request-forms.md) |

Six `source` entries in the default evaluation methodology cite sections 5, 5.1, and 5.3 of
`KINTSUGI_ZERO_SHOT.md` for this experiment. The zero-shot pages replaced that design document,
but the entries keep their text because the digest of the default methodology covers them. The
[GPU evaluation of the gfx1201 libraries](case-study-gfx1201-evaluation.md) now covers the content
of section 5, with the
[first evaluation](case-study-gfx1201-evaluation.md#evaluation-against-the-shipped-libraries)
from section 5.1 and the
[second evaluation](case-study-gfx1201-evaluation.md#evaluation-on-the-product-out-of-box-test-set)
from section 5.3.

The required settings have been tried on the CPU only, and no GPU build has used them. `StreamK=3`
is legal for every supported gfx1201 type that was tried. The
[evidence](required-settings.md#evidence-from-shipped-logic) for gfx1201 turns on activation, a
bias, and the alpha vector for both fp16 (HHS) and bf16 (BBS). The bias type is S or H for fp16
and S or B for bf16.
For the 8-bit float types the evidence turns on every pattern, and for int8 it turns on activation
and the alpha vector without a bias.

## Remaining work

- Evaluate all 32 supported types on a GPU against a current baseline, with evaluation sizes
  drawn from the job's own freeze. The final build covers 9 of the types, and no GPU evaluation
  has covered a build made under the problem-type coverage check.
- Add a cost model for vector kernels to Origami or calibrate the roofline for those kernels.
  fp32 throughput was 0.64 times that of the shipped library and 0.75 times that of develop. The
  roofline has no latency floor per tile, so it overrates large tiles at small sizes. That is the
  leading explanation, and no experiment has isolated it.
- Measure more int8 cases. Across the 4 matched cases, the throughput ratio fell from 0.872 for
  the earlier count-minimizing libraries to 0.769 for the final build. That sample is too small to
  draw a conclusion from.
- Time kernels that use the features that the wider search selects, such as more instruction
  shapes, Stream-K modes, `DirectToLds`, `SourceSwap`, and dual-issue fp32. The model ranks these
  features, but no GPU run has timed them.
- On a GPU, apply the default methodology and run the timing cases under run-time conditions.
  Every recorded launch used alpha 1, beta 0, no bias, no activation, and packed leading
  dimensions.
- Sweep all 4,532 kernels, because the evaluation launched 731 of them.
- Check the kernel match on another architecture. gfx1201 is the only architecture with recorded
  device properties and a GPU comparison.
- Compare two parts of the dispatch replay with the runtime on a GPU. No GPU run has confirmed
  that the runtime refuses to launch a non-persistent kernel above the work-item limit. None has
  compared the selection filter under uniform summation order with the runtime's filter.

## Related pages

- [CPU measurements of the gfx1201 build](case-study-gfx1201-build.md)
- [GPU evaluations of the gfx1201 libraries](case-study-gfx1201-evaluation.md)
- [Runbook based on the gfx1201 experiment](runbook.md)
- [Goal, constraints, and terms of a zero-shot build](overview.md)
- [Problem types](problem-types.md)
- [Legality](legality.md)
- [Kernel space](kernel-space.md)
- [Starting kernels](starting-kernels.md)
- [Scoring](scoring.md)
- [Selection](selection.md)
- [Selection check](selection-check.md)
- [Default evaluation methodology](evaluation-methodology.md)
- [Limitations of a zero-shot build](limitations.md)
