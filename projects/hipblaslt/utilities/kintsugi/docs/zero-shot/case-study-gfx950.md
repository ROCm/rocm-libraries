# Case study of zero-shot libraries for gfx950

This page reports one application of the zero-shot method at scale. Kintsugi searched Origami
libraries for gfx950 (MI350X and MI355X) on CPUs only, in open-ended rounds on two CPU clusters,
until its operator stopped it. The frozen libraries were then timed on GPUs against develop with
Origami-only selection. The page says what was built and what the measurements showed. Four more
pages have the details. [The search](case-study-gfx950-search.md) describes how the libraries were
found. [The GPU evaluation](case-study-gfx950-evaluation.md) has the timings, and
[its tables](case-study-gfx950-evaluation-tables.md) break them down along every axis.
[The known issues](case-study-gfx950-known-issues.md) list the kernels that fail verification.
[The statistics](case-study-gfx950-statistics.md) give the time, the CPU cost and the LLM tokens.
Read this page first if you need to know what the gfx950 logic files of this change are and how far
to trust them.

![Coverage matrix of the 377 gfx950 zero-shot libraries](case-study-gfx950/coverage-matrix.png)

The map shows every library of the frozen set. A row is a data type combination, and a column is a
layout or an MX case. Each cell gives the kernels of one library and the share of its validation
sizes that the library serves. Where the library was compared with develop's Origami-only
selection, the cell also gives the speedup, marked m when it was measured on MI350X and p when the
model predicted it. [coverage-matrix.tsv](case-study-gfx950/data/coverage-matrix.tsv) holds the
same numbers with one line per library, and
[coverage-matrix.svg](case-study-gfx950/coverage-matrix.svg) is the same figure as vector graphics.

## Summary

| Quantity | Measurement | Conditions |
|---|---|---|
| Libraries | 377 libraries with 80,629 kernels | 50 data type combinations in 4 plain layouts, 5 conjugate layouts and 12 MX cases. Every kernel has Stream-K mode 5. The search froze 80,873 kernels, and the 244 that do not assemble were removed |
| Build | The gfx950 device library builds from the published files | A CPU build with develop's TensileLite. It assembled 96,265 kernels, which are these libraries and the 116 shipped files that stay. The 377 libraries have 531 MB of code objects |
| Time to STOP | 1 hour 53 minutes | From the first search job to the operator's STOP. Three rounds completed for every group of data types |
| CPU cost | 2,617 CPU-hours allocated, about 1,330 used | Two CPU clusters, 1,664 CPUs at the peak and 1,294 on average |
| LLM tokens | 546 million at STOP | The lead agent and every sub-agent. Cache reads are 97 percent of them |
| Coverage of the reference problems | 9,174 of 9,174 problems, 4,776 of them batched | CPU replay of the runtime's selection |
| Predicted speed against develop | geomean 1.189 over 4,890 rows | Origami's model on both sides, develop with Origami-only selection, the rows of the product test set |
| Measured speed on MI350X | geomean 0.878 over 4,703 rows | Develop with Origami-only selection, the same test set. It is 0.888 without 23 rows beyond 0.2 and 5 |
| Measured speed on MI355X | geomean 0.889 over 4,727 rows | The same comparison |
| Kernel match | 4,888 of 4,888 rows | CPU replay of the runtime's selection against the kernel the GPU launched |
| Verification | 2,721 rows pass on both sides, 674 fail on both, 177 fail only on the zero-shot side and 3 only on develop | The 3,575 rows that `hipblaslt-bench` verified on both sides |

The speed figures are ratios of zero-shot throughput to baseline throughput, so a value above 1
means the zero-shot library is faster. The libraries are published as the search built them,
without the kernels that do not assemble. They are slower than develop's Origami-only selection on
the product test set, and 83 of their kernels return a wrong result or fault. They are a research
result and do not replace tuned libraries.

## What was asked

The operator asked for a run like the gfx1201 one, for gfx950, with these differences. Batch count
is a search axis next to M, N and K. The search runs in parallel on CPUs, across clusters, and
continues until the operator says stop. A live view shows how the search improves. At the stop the
best library is frozen and compared with develop on GPUs.

The operator also set rules for every library.

- Every candidate and every kernel uses Stream-K mode 5, as a required kernel parameter.
- The epilogue patterns of the shipped gfx950 logic are attached. They are activation, bias with its
  data types, the alpha vector and the scalar scales of A, B, C and D.
- No limit stops the rounds of a search. Only the operator's STOP ends the run.
- The targets are a predicted geomean of 0.95 against develop and 95 percent of the reference
  problems served, batched ones included. Reaching them does not end the run.
- The three known gfx950 buffer-load bugs are avoided or flagged.

## What was built

### The libraries

The published set has one library per data type combination, layout and MX case. TensileLite's
logic check accepted all 377 files, and no solution UID occurs twice.

| Group | Data type combinations | Libraries | Kernels | Kernels per library |
|---|---:|---:|---:|---:|
| Vector kernels, complex fp32 and fp64 | 2 | 18 | 170 | 9 |
| fp32, fp32 with TF32 math and fp64 | 3 | 12 | 2,750 | 229 |
| fp16 and bf16 | 9 | 36 | 8,902 | 247 |
| int8 | 6 | 24 | 6,199 | 258 |
| fp8 and bf8 | 20 | 160 | 38,478 | 240 |
| fp4 | 10 | 127 | 24,130 | 190 |
| All | 50 | 377 | 80,629 | 214 |

Of the 377 libraries, 197 are plain layouts, 10 are conjugate layouts of the complex types and 170
are MX cases. Three plain layouts have no library. They are the NT layout of the three combinations
with fp4 as A and fp8 as B, for which TensileLite's kernel writer has no code.

A matrix-instruction library holds 224 kernels on average, between 60 and 339. Kernels are selected
one library at a time, by the selection of [the search page](case-study-gfx950-search.md#what-the-selection-kept).
No pass removes kernels across libraries, so two libraries can hold kernels that differ only in
their problem type.

### Kernels removed after the freeze

The search froze 80,873 kernels. A build of the whole gfx950 logic tree showed that the assembler
rejects the code TensileLite generates for 244 of them, in 67 libraries. TensileLite's generator
derives these kernels as legal and its logic check keeps them, and the device library does not build
while they are in the tree. They were removed from the published logic files, and nothing else in
the files changed. The other 310 libraries are byte for byte as frozen.

Of the 244 kernels, 230 are in fp4 libraries, 12 in the two bf16 combinations with fp32 inputs
and 2 in fp8 and bf8 libraries. The 27 libraries of the product test set hold none of them, so
the libraries that were measured are the published ones. The 67 changed libraries serve the same
validation sizes as before. The runtime's selection changes on 0.6 percent of those sizes, where it
now takes the next kernel of its ranking.
[The gfx950 kernels that do not assemble](case-study-gfx950-kernels-that-do-not-assemble.md) lists each
kernel with its assembler error, and [the known issues page](case-study-gfx950-known-issues.md#kernels-that-do-not-assemble)
says how they were found.

After the removal the gfx950 device library builds. The confirming build ran on CPUs with develop's
TensileLite. Its logic check kept all 96,286 solutions of the tree, and it assembled 96,265 kernels
without an error. The 377 libraries have 531,183,516 bytes of code objects.
[library-size-all.tsv](case-study-gfx950/data/library-size-all.tsv) has the size of each.

### Required settings

Every one of the 80,629 kernels has Stream-K mode 5, read the way the runtime reads it. No data type
refused the setting.

Of the 377 libraries, 275 carry every epilogue pattern that the shipped gfx950 logic has for their
type. Nine carry some of them, because TensileLite refused the others for a kernel. The other 93
have no shipped pattern to carry. All 27 libraries that serve the product test set carry every
pattern.

### Where the logic files are

The 377 files are in the Origami directory of the gfx950 logic tree. They replace the 663 shipped
gfx950 logic files that serve the same problem types, which were in the Equality, GridBased, Origami
and Range directories and in the directories of the device variants. The 116 shipped files of other
problem types stay. A problem type here is the operand, output and compute data types, the
transposes, the TF32 mode, the MX block form and the operation.
[logic-replacement.tsv.gz](case-study-gfx950/data/logic-replacement.tsv.gz) lists every removed and every
added file with its digest.

A removed file can have a feature that the zero-shot library of its problem type lacks. This holds
for 39 problem types. The features are grouped GEMM (32 problem types), the auxiliary output
(12), the gradient (10), the alpha vector (3), the vector scale of A and B (1) and the fused
activation-to-activation GEMM (1). A request for one of them finds no kernel in this tree.

## What the GPUs showed

The evaluation timed the rows of the product out-of-box test set that the gfx1201 evaluation used,
on MI350X and on MI355X. The baseline is develop with `TENSILE_PREDICTION_LIB=1`, so that develop
also selects by Origami alone. The two measurements of a row ran in the same job on the same GPU.
The 27 libraries that serve the test set are published exactly as they were measured.

| Data type | Rows on MI350X | MI350X | Rows on MI355X | MI355X |
|---|---:|---:|---:|---:|
| FP32 | 746 | 0.866 | 746 | 0.900 |
| FP16 | 785 | 0.812 | 788 | 0.822 |
| BF16 | 788 | 0.839 | 792 | 0.850 |
| TF32X3 | 743 | 0.904 | 746 | 0.915 |
| TF32X1 | 742 | 0.939 | 745 | 0.947 |
| F8 | 513 | 0.872 | 520 | 0.871 |
| MXFP8 | 129 | 0.978 | 130 | 0.969 |
| MXFP4S | 130 | 1.046 | 130 | 1.022 |
| MXFP4B | 127 | 0.894 | 130 | 0.880 |
| All | 4,703 | 0.878 | 4,727 | 0.889 |

On MI350X the zero-shot library wins 1,031 rows, ties 462 and loses 3,210, where a win is a ratio
above 1.02. The 10th percentile of the ratio is 0.677, the median 0.914 and the 90th percentile
1.125.

The runtime launched the kernel that Kintsugi's replay named on every row. The model's forecast of
the speed did not hold. For the measured rows the model predicted a geomean of 1.189, and the GPUs
measured 0.878. The search found kernels that Origami's model ranks above develop's, and the device
does not agree.

The zero-shot kernels store the generator's default launch values, which keeps them off the
runtime's automatic choice that develop's kernels use. Probes with the automatic values gained 1 to
4 percent, so the launch values explain a small part of the gap.

The verification pass was the first time any kernel of this library ran on a device. It found 82
kernels that return a wrong result and one that faults, among the 1,580 kernels it reached.
TensileLite's generator derived these kernels as legal, and its loader and its logic check accepted
them. [The known issues page](case-study-gfx950-known-issues.md) lists them. The list is a lower
bound, because rows above the verification limit of the bench were not verified.

## What the run added to Kintsugi

The search ran on a branch of Kintsugi with four additions. A library search can run open-ended
rounds, which end on the round check or when the caller asks. A search can start from the kernels
that an earlier search of the same library kept. A search can run under the problem type the library
is published with, so that a kernel that cannot carry the epilogue patterns is no candidate. A
library record states the time its search spent on legality, on prediction and on generation.

A second branch makes batch a first-class axis of the planner's sampler, with realistic batch
counts and regimes by batch bucket. It was finished and tested during the run. The stop came before
a search round used it, so the frozen libraries were searched with the stock sampler, which already
draws batch as the fourth axis.

Cross-library deduplication is future work. It would remove kernels that several libraries share.

## Related pages

- [The search for the gfx950 libraries](case-study-gfx950-search.md) describes the rounds, the keep
  rule, the checkpoints and the selection.
- [The GPU evaluation of the gfx950 libraries](case-study-gfx950-evaluation.md) has the method and
  the results of the comparison.
- [The tables of the GPU evaluation](case-study-gfx950-evaluation-tables.md) break the results down
  along every axis.
- [TensileLite known issues found by the gfx950 evaluation](case-study-gfx950-known-issues.md) lists the kernels that fail
  verification and the three buffer-load bugs.
- [The gfx950 kernels that do not assemble](case-study-gfx950-kernels-that-do-not-assemble.md) lists the
  244 kernels that were removed from the published logic files.
- [Statistics of the gfx950 case study](case-study-gfx950-statistics.md) give the time, the cost and
  the tokens.
