# gfx1201 build measurements

The final build in the [gfx1201 case study](case-study-gfx1201.md) produced 36 libraries, one per
problem type and layout, with 4,532 kernels in total. TensileLite's loader and the build's own
check accepted all 36. In the [series of eight builds](case-study-gfx1201.md#builds), the final
build followed the last development build and the first frozen build. The
[GPU evaluation](case-study-gfx1201-evaluation.md) reports timings for the final build's libraries.
The CPU measurements cover the builds and the wider searches that followed the experiment.

## Libraries

| Problem type | NN kernels | NT kernels | TN kernels | TT kernels | Total kernels |
|---|---:|---:|---:|---:|---:|
| fp32 (MAC kernels) | 7 | 4 | 4 | 5 | 20 |
| fp64 (MAC kernels) | 7 | 3 | 7 | 7 | 24 |
| fp16, bf16 (each) | 149 | 140 | 143 | 174 | 606 |
| int8 | 153 | 138 | 139 | 146 | 576 |
| fp8, bf8, fp8 with bf8, bf8 with fp8 (each) | 169 | 146 | 175 | 185 | 675 |

On gfx1201, fp32, fp64, and the complex types use vector MAC kernels, while every other type uses
the WMMA 16x16x16 matrix instruction. The build omitted the default epilogue for fp64 and int8
because TensileLite rejects epilogues with a double compute type and does not support bias with an
integer compute type. Origami's gfx1201 profile gives identical costs within a type group, so fp16
and bf16 got identical libraries, and so did the four 8-bit float types.

The selection rules put no cap on the kernel count, which ranged from 138 to 185 per MI library in
the final build. Before the zero-shot process existed, builds run through the MCP server minimized
the kernel count and produced libraries with 1 to 12 kernels. The fix between the first frozen
build and the final build affected only MAC kernels, so the 28 MI libraries kept exactly the
kernels that they had in the first frozen build.

## Coverage

The final build covers 9 of the 32 problem types that gfx1201 supports and 36 of the 138 required
(type, layout) pairs. The build iterated over a hand-written list of 13 input labels, each with a
fixed output type, so it never enumerated problem types. It mapped int8 to int32 and every 8-bit
float to bf8, and it kept the type of the other floats. The build produced libraries for the 9
labels that passed the legality probe.

Of the 23 types that the build left out, 21 are real and 2 are complex (`f32c` and `f64c`). The
real types include f8 to bf16, f8 to f16, f16 to f32, and i8 to i8. The product test set of the
second evaluation includes f8 to bf16 rows that no zero-shot library covered.

A later [problem-type coverage check](coverage-check.md) failed because the final build covered 36
required pairs and left 102 uncovered. The job record predates that check and remains unchanged.

The [problem-type enumeration](problem-types.md) that replaced the hand-written list probes 538
(label, layout) pairs across 132 type labels. On gfx1201, it finds 32 supported types and 100 that
are not supported. The 138 required pairs cover 4 layouts for each of 30 types and 9 layouts for
each of the 2 complex types.

| Types not supported | Reason |
|---:|---|
| 72 | gfx1201 has no instruction family for fp6, bf6, or fp4 inputs. |
| 21 | gfx1201 uses the OCP encoding for fp8, so it does not support FNUZ fp8. |
| 4 | For int8 with an f32 compute type, the assembler rejects `v_wmma_f32_16x16x16_iu8`. |
| 2 | The hipBLASLt API cannot request these types. |
| 1 | The assembler rejects `v_wmma_f32_16x16x16_xf32` for TF32 math. |

The request-form probes found that `OutputAmaxD` and grouped GEMM assemble on gfx1201 for every
supported type and layout. Of the swizzled inputs, only a swizzled A in the TT layout assembles.
The TN probe stops in TensileLite's kernel writer. No MX case is supported on gfx1201, and the MX
probes left none undetermined. The assembler has no scaled matrix instruction, and no instruction
family covers the 4-bit or 6-bit types.

## Selection checks

Each library records a selection check, which compares the model's forecasts of throughput loss
with fixed limits. The limits are 0.05 for the worst size and 0.03 for the 95th percentile. The
check controls when the search stops, but Kintsugi publishes the library regardless of the result.

None of the 36 selection checks in the [final build](case-study-gfx1201.md#final-build) recorded a
passing round, so the [job verdict rules](overview.md#job-verdict) classify the job as
`checks_failed`.

| Statistic for the 28 MI libraries | Value |
|---|---|
| Worst throughput loss on unseen sizes | 0.122 to 0.303 |
| 95th percentile of throughput loss on unseen sizes | 0.024 to 0.049, at or below 0.03 in 8 libraries |
| Worst throughput loss on training sizes | at most 0.05 |
| Mean throughput loss on training sizes in the final round | 0.001842 to 0.003090 |
| Largest mean throughput losses on unseen sizes | 0.006070 (int8 TN) and 0.006603 (fp8 with bf8, NN) |
| Worst throughput loss in the worst-case search | 0.187 to 0.343 |
| Sizes above the limit in the worst-case search | 424 to 524 per library |
| Sizes not covered by the selected kernels | 0 |
| Reason for stopping the rounds | resource cutoff in 18 libraries, no progress in 10 |

The 8 MAC libraries are scored with the roofline model. Their worst throughput loss on unseen
sizes was 0.783 to 0.896, and the worst-case search found 2,346 to 3,427 sizes above the limit.

### Selection in the last development build

- Across the MI libraries, the mean throughput loss on the training sizes in the final round was
  0.001975 to 0.003517.
- The throughput loss can rise from one round to the next. Over five rounds for bf16 NN, the
  worst throughput loss on unseen sizes rose from 0.148 to 0.260 before it fell to 0.184, 0.148,
  and 0.112. Over the same rounds, the 95th percentile rose from 0.030 to 0.040 and the kernel
  count grew from 119 to 140, while the worst-case throughput loss fell from 0.277 to 0.192. The
  extra rounds cost about as much as the first.
- The online bound ranged from 0.996483 to 0.998025 across the 28 MI libraries, with an upper
  limit of 1. At this scale, the online bound and the mean efficiency convey the same
  information.
- In the NN layout, the minimum cover was 128 kernels each for fp16 and bf16, 131 for each 8-bit
  float type, and 135 for int8. The search selected 140 kernels per fp16 or bf16 library and 143
  per 8-bit float or int8 library. For fp16 NN, the greedy floor cover already used 138 kernels,
  and the refinement added 2.
- The fp32 TT library routed sizes into 2 bands of arithmetic intensity, with the edge between
  them at 15.8749. Routing efficiency rose from 0.806303 to 0.819870, and the worst routing
  throughput loss fell from 0.767837 to 0.724548. The fp32 NT library of the first frozen build
  used 15 bands. The final build used none. The band route takes at most 24 bands, and that limit
  applies to this route only.
- In the bf16 NN search, starting kernels accounted for 429 of the 1,083 legal parameter sets and
  403 of the 845 refused ones. The generator performed 2,694 derivations over the whole
  synthesis.
- One MI library took about 9 to 10 million Origami calls.

## Build cost

The last development build and the final build each ran 8 worker processes on one workstation.

| Build | Libraries | MCP job time | Driver time | Time per library |
|---|---:|---:|---:|---|
| Last development build | 36 | 4,221.50 s | 3,993.14 s | 244.30 to 1,072.73 s |
| Final build | 36 | 3,933.21 s | 3,931.40 s | 242.35 to 1,172.36 s |

The client's `build-result.json` records the elapsed time of the whole MCP job. The driver time
comes from `zero-shot-job.json`, and the range of times per library comes from the per-layout
records. Kintsugi starts with MI libraries because their median build time was 937 s, compared
with 468 s for the other libraries.

In single-library builds, peak memory use per worker ranged from 318 to 390 MB. A worker building
an MI library in a full build used up to 690 MB. When the server receives its first library
request after startup, it spends about 8 minutes of CPU time computing the gfx1201 problem-type
matrix before replying.

## Isolation evidence

The final build session ran under `strace` with the read guard enabled.

| Quantity | Count |
|---|---|
| Trace lines | 1,270,361 |
| Processes in the trace | 6,685 |
| Distinct paths in the trace | 4,773 |
| Violations or denied metadata accesses reported by the trace review | 0 |
| Read-guard events in the server | 1,075 |
| Read-guard events in the workers | 11,242 |
| Read-guard violations | 0 |
| YAML files opened | 37 |

Each of the 37 YAML files opened during the session was either one of the job's own files or
TensileLite's `known_bugs.yaml`. No library was withdrawn. These counts are evidence for this build
only, and they cover only [what the read guard and the trace review can see](limitations.md).

The final build's job was frozen less than eight minutes before the GPU build for its evaluation
began. The order of those events was checked against the scheduler's accounting records, with the
cluster's clock offset taken into account. During synthesis of the final build, the scheduler
allocated one diagnostic GPU job for the first frozen build. That GPU job was cancelled after 7 s
of staging, before any GPU work began, and resubmitted after the final build was frozen. There is
no evidence that any GPU result reached the synthesis of the final build.

## Wider search space

The final build used a hand-written set of search parameters. Kintsugi now draws the
[searched parameters](kernel-space.md) from TensileLite's parameter-space catalog and probes each
feature value on the target. The feature probes, the wider searches, and the audit of pinned
parameters ran on the CPU only. The throughput losses are model forecasts, and no kernel from
these searches was timed on a GPU.

When the space was widened, the catalog listed 206 solution parameters and the 17 keys that
TensileLite derives from a matrix instruction. Kintsugi searched 32 of these, pinned 174, and
excluded 17. The search for a gfx1201 MI library starts from 832 kernels. For fp16, the feature
values add 224 parameter sets, of which 160 are legal.

| gfx1201 target (NN) | Searched feature values | Feature probe results |
|---|---|---|
| fp16, MI kernels | Stream-K 3, 4, and 5, `DirectToVgprA`, `DirectToVgprB`, `SourceSwap`, `TransposeLDS` 0 and 2, `LDSTrInst`, and `LocalSplitU` | TensileLite refuses `DirectToLds` with "DirectToLds not supported on ISA". The generator drops the subtile implementation and dual-issue. One instruction shape is usable. |
| fp32, MAC kernels | Stream-K 3, 4, and 5, dual-issue, and `LocalSplitU` | The generator raises `KeyError` for `DirectToLds`, `DirectToVgprA`, and `DirectToVgprB`, and the kernel writer raises an exception for `SourceSwap`. TensileLite refuses `LDSTrInst` with "LDSTrInst + ExpandPointerSwap not supported". The generator drops the subtile implementation and `TransposeLDS`. |

The NN searches used the default budget of 40 x 48 and four extra rounds. The counts come from the
derived state of each selected kernel.

| Quantity | gfx1201 fp16 | gfx1201 fp32 | gfx950 fp16 |
|---|---:|---:|---:|
| Selected kernels | 133 | 9 | 145 |
| Worst and 95th-percentile throughput loss on unseen sizes | 0.103 and 0.031 | 0.500 and 0.177 | 0.205 and 0.026 |
| Instruction shapes | 1 | none (vector) | 4, with 49, 38, 42, and 16 kernels |
| Stream-K 3, 4, and 5 | 27, 22, and 36 | 9, 0, and 0 | 38, 5, and 50 |
| `LocalSplitU` 2 and 4 | 10 and 1 | 0 | 8 and 0 |
| `DirectToLds` | not taken | not taken | 29 |
| `DirectToVgprA` and `DirectToVgprB` | 12 and 1 | not taken | 0 and 0 |
| `SourceSwap` | 69 | not taken | 64 |
| `TransposeLDS` 0 and 2, as requested | 6 and 32 | not taken | 7 and 8 |
| `LDSTrInst`, as requested | 14 | not taken | 54 |
| Dual-issue | not taken | 8 of 9 | not taken |
| Largest wave tile | 10 | none | 11 |

The generator drops dual-issue for the 2 x 5 tile of the ninth fp32 kernel. With
`UseDualFMAC = 0`, the fp32 build produces the same nine kernels with unchanged parameter sets and
macro tiles, but none uses dual-issue.

With the final build's hand-written parameters, gfx1201 fp16 NN had 149 kernels and fp32 NN had 7.
On unseen sizes, the worst throughput loss for fp16 was 0.133 and the 95th percentile was 0.041.
The corresponding fp32 losses were 0.783 and 0.573. The wider search has lower losses, which shows
that the search still covers its own shortlist when the space is wider. Because each build uses its
own shortlist as the baseline for throughput loss, the lower losses do not show that the libraries
of the wider search are faster.

The [audit of pinned parameters](kernel-space.md#pin-audit) tried alternative registry values
on two legal NN kernels per target and compared the model's utility scores. A `better somewhere`
verdict means that the model predicted a higher utility at one or more sizes.

| Target | Pinned parameters | Values tried | `refused` count | `same kernel` count | `blind` count | `never better` count | Values marked `better somewhere` |
|---|---:|---:|---:|---:|---:|---:|---|
| gfx1201 fp16 | 156 | 737 | 202 | 229 | 268 | 38 | none |
| gfx1201 fp32, roofline | 157 | 739 | 211 | 225 | 274 | 18 | `GlobalSplitU` above 32 and `MaxOccupancy` 1 |
| gfx950 fp16 | 157 | 739 | 200 | 230 | 256 | 52 | `LDSTrInst` on (2 % higher utility) |

In the fp32 audit, three values crashed the generator. At the time of the gfx950 audit,
`LDSTrInst` was still pinned. Origami predicted a utility gain of up to 8 % for
`TransposeLDS = 2` on gfx1201 and 2 % for `LDSTrInst` on gfx950, so Kintsugi added both parameters
to the search.

For gfx1201 fp32, Kintsugi does not follow the roofline's preference for `GlobalSplitU` above 32
and `MaxOccupancy` 1. For a fixed split above 32, the roofline assumes that the number of
concurrent workgroups equals the split. It also charges a single-tile launch for the entire
resident set of a compute unit. No measurement supports either assumption.

## Related pages

- [Findings and changes from the gfx1201 case study](case-study-gfx1201.md)
- [GPU timings of the gfx1201 libraries](case-study-gfx1201-evaluation.md)
- [Problem-type enumeration](problem-types.md)
- [Problem-type coverage check](coverage-check.md)
- [Kernel search space](kernel-space.md)
- [Starting kernels](starting-kernels.md)
- [Selection statistics](selection.md)
- [Selection check](selection-check.md)
- [Workers and the CPU budget](workers-and-budget.md)
- [Read guard and its audits](read-guard.md)
