# The GPU evaluation of the gfx950 libraries

This page belongs to the [gfx950 case study](case-study-gfx950.md). It reports how the frozen
zero-shot library was timed against develop's own Origami-only selection on MI350X and MI355X, and
what was measured. Read it for the numbers and for the conditions they were measured under. A value
above 1 means the zero-shot library is faster.

Every GPU step ran after the freeze. The evaluation checked the frozen logic files against the
digests of the frozen manifest before it built from them. The files were copied and never edited,
and no result returned to the search.

## What was compared

The frozen library has 377 logic files with 80,873 kernels, all with Stream-K mode 5. The evaluation
built the 27 logic files that serve the data types and transposes of the test set, which hold 6,434
kernels. The zero-shot library was built by develop's TensileLite from a tree that holds these
frozen files and no logic file of develop. A request that no frozen file serves therefore has no
kernel on the zero-shot side and is listed as such.

The baseline is develop with `TENSILE_PREDICTION_LIB=1` (Origami-only selection). develop has no
build option for a library that selects by Origami alone. The stock build keeps the tuned Equality
and Range logic in front of the Origami libraries. The run-time switch makes the ranked selection
skip every Equality, Range and MeshBased row, so the kernel comes from develop's Origami libraries.
The switch was set for the baseline processes only. The zero-shot side ran without it.

For 30 rows of TF32X1 develop has no Origami kernel, and its host falls back to a tuned kernel with
or without the switch. These rows are not a comparison with an Origami-selected kernel. They are
reported apart and are not in the headline.

Both sides ran with one bench binary and one host library, which are develop's. Only the path of the
kernel library differs. The bench is develop's hipblaslt-bench with the `--output_json` change of
the Kintsugi branch, which touches client files only.

## The dataset

The plan has 5,754 rows in three blocks.

| Block | Rows | What it is |
|---|---:|---|
| Main list | 4,910 | The GEMM rows of the Executive Dashboard V9 test set, the set of the gfx1201 out-of-box evaluation. It covers 9 data types and 27 pairs of data type and transpose. |
| Epilogue block | 724 | A sample of sizes of each pair, crossed with each epilogue request develop ships for the type (activation, bias vector, alpha vector, scalar scales, and a combined request). |
| Pointer array sample | 120 | A sample of the batched rows, requested as general batched GEMM with an array of pointers. The main list is strided batched. |

158 rows of the main list fall in a region of a known gfx950 buffer-load bug (40 in the region of
the second bug and 118 in the region of the third). They ran last, in their own jobs, and are
reported apart. The [known issues page](case-study-gfx950-known-issues.md) describes the bugs.

## Method

The protocol is the one of the gfx1201 out-of-box evaluation. One bench process ran per row and per
side, with the first solution of the heuristic, `trig_float` data, alpha 1, beta 0 and a rotating
buffer of 512 MiB. The number of cold iterations equals the number of timed iterations, and the
count comes from the dashboard rule with the MI350 device constants. The metric is GFLOPS, which is
2 M N K batch over the time of one call. The ratio of a row is the GFLOPS of the zero-shot side over
the GFLOPS of develop, and an aggregate is the geometric mean of the ratios. A win is a ratio above
1.02 and a loss is a ratio below 0.98.

The two measurements of a row are paired. The develop process and the zero-shot process of a row ran
in the same job on the same single GPU, one right after the other, and the order rotates from row to
row and from pass to pass. This holds for every pass and for both GPU models. The node and the GPU
of every row are recorded in the per-row files.

| Pass | Rows | What it does |
|---|---|---|
| Timing | All rows, on both GPU models | The headline pass. |
| Verification | All rows on MI350X, up to a limit of 2e12 floating point operations per row | Each side runs the row once more with `--verify_strict`, and the bench compares the GPU result with its CPU reference. |
| Flush sample | 1,375 rows on one MI350X node | The timing pass again with `--flush`, as a stability check on a sample of a quarter of the plan. |
| Repeats | The extreme rows, on both MI350X nodes | The rows with a ratio below 0.2 or above 5, and the rows where one side gave no result, ran again three times. |

## Hardware

The MI350X measurements ran on two nodes with 8 MI350X each, called node A and node B here. Each job
had one GPU and 28 CPU cores. The two nodes run the same ROCm release and the same GPU driver, and
they differ in the build of the Linux kernel (6.8.0-107-generic on node A and 6.8.0-117-generic on
node B). The MI355X measurements ran on three nodes of an MI355X system, called node C, node D and
node E, on GPUs that were free, in a queue that preempts no other user. Only the timing pass and a
part of the verification ran there. MI350X and MI355X are reported apart.

The device properties read on the hardware are 256 compute units, 8 XCCs, an LDS of 163,840 bytes
and an L2 cache of 4 MiB on both models. The MI350X reports a clock of 2.2 GHz and 270.6 GB of
memory. The MI355X reports 2.4 GHz and 309.2 GB.

## Results on MI350X

Of the 4,752 rows of the main list outside the known-bug regions, 4,703 have a ratio. The geomean is
0.878. The 10th, 50th and 90th percentiles are 0.677, 0.914 and 1.125. There are 1,031 wins, 462
ties and 3,210 losses.

The headline holds rows that node B measured while it stalled, as the section on node B explains.
The table gives the headline in the ways a reader may want it.

| Scope | Rows | Geomean | p10 | Median | p90 | Wins | Ties | Losses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All compared rows | 4,703 | 0.878 | 0.677 | 0.914 | 1.125 | 1,031 | 462 | 3,210 |
| Without the rows with a ratio below 0.2 or above 5 | 4,680 | 0.888 | 0.682 | 0.914 | 1.124 | 1,026 | 462 | 3,192 |
| With the extreme rows and the rows without a result at their repeat on node A | 4,720 | 0.887 | 0.680 | 0.915 | 1.126 | 1,040 | 465 | 3,215 |
| Rows measured on node A | 3,539 | 0.888 | 0.683 | 0.914 | 1.124 | 773 | 359 | 2,407 |
| Rows measured on node B | 1,164 | 0.848 | 0.656 | 0.915 | 1.129 | 258 | 103 | 803 |
| Rows that pass verification on both sides | 2,277 | 0.876 | 0.676 | 0.922 | 1.113 | 528 | 229 | 1,520 |
| Rows where only the zero-shot side fails verification | 146 | 0.993 | 0.710 | 1.030 | 1.263 | 74 | 15 | 57 |

### By data type, transpose and batch count

| Data type | Rows | Geomean | p10 | Median | p90 | Wins | Ties | Losses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 788 | 0.839 | 0.666 | 0.852 | 1.108 | 140 | 41 | 607 |
| F8 | 513 | 0.872 | 0.684 | 0.940 | 1.181 | 159 | 41 | 313 |
| FP16 | 785 | 0.812 | 0.579 | 0.839 | 1.148 | 167 | 52 | 566 |
| FP32 | 746 | 0.866 | 0.689 | 0.922 | 1.032 | 89 | 108 | 549 |
| MXFP4B | 127 | 0.894 | 0.762 | 0.895 | 1.057 | 20 | 9 | 98 |
| MXFP4S | 130 | 1.046 | 0.900 | 1.016 | 1.245 | 63 | 18 | 49 |
| MXFP8 | 129 | 0.978 | 0.879 | 0.969 | 1.137 | 34 | 22 | 73 |
| TF32X1 | 742 | 0.939 | 0.738 | 0.956 | 1.140 | 194 | 116 | 432 |
| TF32X3 | 743 | 0.904 | 0.732 | 0.903 | 1.137 | 165 | 55 | 523 |

| Transpose | Rows | Geomean | p10 | Median | p90 | Wins | Ties | Losses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NN | 1,081 | 0.872 | 0.684 | 0.908 | 1.080 | 204 | 117 | 760 |
| NT | 1,051 | 0.844 | 0.620 | 0.868 | 1.169 | 221 | 75 | 755 |
| TN | 1,471 | 0.885 | 0.718 | 0.921 | 1.116 | 309 | 152 | 1,010 |
| TT | 1,100 | 0.907 | 0.689 | 0.934 | 1.158 | 297 | 118 | 685 |

| Batch count | Rows | Geomean | p10 | Median | p90 | Wins | Ties | Losses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3,904 | 0.880 | 0.677 | 0.921 | 1.140 | 925 | 390 | 2,589 |
| 2-8 | 20 | 0.875 | 0.567 | 0.928 | 1.058 | 3 | 2 | 15 |
| 9-64 | 100 | 0.908 | 0.724 | 0.921 | 1.077 | 20 | 10 | 70 |
| 65-1024 | 279 | 0.860 | 0.700 | 0.879 | 1.026 | 31 | 25 | 223 |
| above 1024 | 400 | 0.858 | 0.657 | 0.877 | 1.047 | 52 | 35 | 313 |

The V9 categories range from 0.762 (Large K, smaller M and N) to 1.030 (K = 1). The [tables
page](case-study-gfx950-evaluation-tables.md) has every axis for both GPU models. It holds the V9
category, the size ranges of M, N and K, the cross table of data type and transpose, the cross table
of data type and batch count, and the epilogue variants.

### The other blocks

| Block | Rows | Geomean | p10 | Median | p90 | Wins | Ties | Losses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Epilogue block | 715 | 0.898 | 0.653 | 0.931 | 1.241 | 194 | 58 | 463 |
| Pointer array sample | 120 | 0.830 | 0.623 | 0.850 | 1.024 | 13 | 7 | 100 |
| Known-bug rows | 149 | 0.910 | 0.681 | 0.941 | 1.238 | 38 | 16 | 95 |
| Rows where develop has no Origami kernel (against its tuned kernel) | 30 | 0.788 | 0.305 | 1.466 | 2.777 | 20 | 0 | 10 |

## Results on MI355X

The whole timing pass ran on MI355X. Of the 4,752 rows of the main list outside the known-bug
regions, 4,727 have a ratio. The geomean is 0.889, and the 10th, 50th and 90th percentiles are
0.670, 0.921 and 1.140. There are 1,086 wins, 501 ties and 3,140 losses. No process ran into the
time limit on either side. The lowest ratio is 0.141 and the highest is 18.0. On the 4,703 rows with
a ratio on both models the geomean is 0.878 on MI350X and 0.888 on MI355X. develop launched the same
kernel on both models on 4,561 of these rows, and the zero-shot side on 4,402.

| Data type | Rows | Geomean | p10 | Median | p90 | Wins | Ties | Losses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 792 | 0.850 | 0.657 | 0.862 | 1.122 | 137 | 54 | 601 |
| F8 | 520 | 0.871 | 0.624 | 0.932 | 1.181 | 170 | 42 | 308 |
| FP16 | 788 | 0.822 | 0.583 | 0.853 | 1.146 | 169 | 54 | 565 |
| FP32 | 746 | 0.900 | 0.716 | 0.951 | 1.051 | 102 | 170 | 474 |
| MXFP4B | 130 | 0.880 | 0.703 | 0.885 | 1.080 | 19 | 9 | 102 |
| MXFP4S | 130 | 1.022 | 0.881 | 0.996 | 1.236 | 59 | 14 | 57 |
| MXFP8 | 130 | 0.969 | 0.869 | 0.955 | 1.167 | 33 | 16 | 81 |
| TF32X1 | 745 | 0.947 | 0.755 | 0.958 | 1.176 | 220 | 91 | 434 |
| TF32X3 | 746 | 0.915 | 0.717 | 0.893 | 1.145 | 177 | 51 | 518 |

| Block | Rows | Geomean | p10 | Median | p90 | Wins | Ties | Losses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Epilogue block | 716 | 0.903 | 0.655 | 0.928 | 1.245 | 176 | 69 | 471 |
| Pointer array sample | 120 | 0.831 | 0.608 | 0.867 | 1.054 | 18 | 7 | 95 |
| Known-bug rows | 149 | 0.929 | 0.713 | 0.964 | 1.304 | 43 | 25 | 81 |

## Rows not measured and failures

A row has no ratio when one side has no time for it. The table counts these rows of the timing pass
by block and reason.

| Block | Reason | MI350X rows | MI355X rows |
|---|---|---:|---:|
| Epilogue block | Fault on the zero-shot side | 1 | 0 |
| Epilogue block | No develop Origami solution | 4 | 4 |
| Epilogue block | The zero-shot library has no kernel for this size | 4 | 4 |
| Main list | Develop has no Origami kernel for it and falls back to a tuned kernel | 21 | 21 |
| Main list | Fault on the develop side | 3 | 0 |
| Main list | Fault on the zero-shot side | 8 | 4 |
| Main list | Timeout on the develop side | 3 | 0 |
| Main list | Timeout on the zero-shot side | 14 | 0 |

No row was lost to device memory. The rows where a side ran into the time limit all ran on node B.
The section on node B covers them. The faults are illegal memory accesses. One zero-shot kernel of
FP16 TT faults on each of the 5 rows it serves, on both MI350X nodes and on MI355X. The other 7
faults of the timing pass all happened on node B, on both libraries, and none of them repeats on
MI355X. The files [not-measured.csv](case-study-gfx950/data/not-measured.csv) and
[known-issues.tsv](case-study-gfx950/data/known-issues.tsv) list the rows.

## Kernel match against the CPU replay

The kernel that develop launched has the solution index of the CPU replay of develop's Origami-only
selection on 4,904 of 4,904 rows of the main list. The kernel that the zero-shot side launched is
the one Kintsugi's dispatch replay named on 4,888 of 4,888 rows. Every zero-shot kernel that was
launched, 1,649 in all, has Stream-K mode 5.

The model predicted a geomean of 1.189 for the 4,703 headline rows, and the GPU measured 0.878.
Prediction and measurement fall on the same side of 1 on 2,353 rows. The replay selects the kernels
the device launches, and the predicted speed of those kernels against develop's does not hold.

| Data type | Rows | Predicted geomean | Measured geomean |
|---|---:|---:|---:|
| BF16 | 788 | 1.175 | 0.839 |
| F8 | 513 | 1.167 | 0.872 |
| FP16 | 785 | 1.192 | 0.812 |
| FP32 | 746 | 1.273 | 0.866 |
| MXFP4B | 127 | 0.983 | 0.894 |
| MXFP4S | 130 | 1.043 | 1.046 |
| MXFP8 | 129 | 1.003 | 0.978 |
| TF32X1 | 742 | 1.229 | 0.939 |
| TF32X3 | 743 | 1.195 | 0.904 |

## Verification

The verification pass has a verdict on both sides for 3,575 rows. 2,154 rows are above the limit of
the pass and were not verified.

| Outcome | Rows |
|---|---:|
| Pass on both sides | 2,721 |
| Fail on both sides | 674 |
| Fail on develop only | 3 |
| Fail on the zero-shot side only | 177 |
| Another outcome on one side (fault, no kernel, not run) | 25 |

The rows that fail on both sides are almost all TF32X1 and TF32X3 rows. The strict check compares a
reduced precision compute type with a full precision reference, and develop's kernels fail it in the
same way.

Of the 177 rows that fail on the zero-shot side only, 167 are wrong results, with a norm error above
0.01 or no norm at all. They come from 82 of the 1,580 zero-shot kernels that the pass verified, and
they occur on both nodes. TensileLite's generator derived each of these kernels as legal, and its
loader and logic check accepted them. The zero-shot selection is by a model, and no kernel ran on a
device before the freeze. The [known issues page](case-study-gfx950-known-issues.md) records each
kernel as a TensileLite issue.

A part of the verification also ran on MI355X, 537 rows with a verdict on both sides, with the rows
that fail on MI350X first. Of the 399 zero-shot kernels with a verdict on both models, 69 fail on
both, 3 fail on MI350X only and 1 fails on MI355X only. The wrong results are a property of the
kernels and not of one device.

## The flush sample

The flush sample has a ratio in both passes for 1,375 rows. The geomean of the quotient of the two
ratios is 1.009, and its 10th and 90th percentiles are 0.954 and 1.036. 8 rows are a win beyond 5 %
in one pass and a loss beyond 5 % in the other. The geomean of the sample itself is 0.879 on 1,153
rows.

## The stalls on node B and what the repeats showed

Every extreme result of the MI350X timing pass that is not a real difference between two kernels
came from node B.

| Node | Rows compared | Geomean | Without the rows below 0.2 or above 5 | Ratios below 0.01 | Zero-shot side without a result | develop side without a result | Zero-shot faults | develop faults |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Node A | 3,539 | 0.888 | 0.889 | 0 | 0 | 0 | 2 | 0 |
| Node B | 1,164 | 0.848 | 0.886 | 10 | 14 | 3 | 7 | 3 |

A bench process without a result within 1,800 s was stopped. That happened to 14 rows on the
zero-shot side and to 3 rows on develop's side, all on node B, while the other side of the same row
took about a second. The same node gave ratios below 0.01 where one call took seconds in place of
milliseconds. Away from these rows the two nodes agree.

All 44 extreme rows ran again three times with the timing protocol, twice on node A and once on node
B.

| Outcome of the repeats | Rows |
|---|---:|
| The difference shows again only on node B, and the row is ordinary on node A | 21 |
| The difference shows again in every repeat, on both nodes | 14 |
| The difference does not show again on either node | 9 |

The 14 rows that repeat on both nodes are real differences between the two kernels of the row. 9 of
them are losses with a ratio of 0.133 to 0.199, most of them with N equal to 1, a large M and a
large K. 5 are wins with a ratio of 5.9 to 14.2. On MI355X 13 of these 14 rows show the same
difference, a ratio below 0.5 for the losses and above 2 for the wins.

The rows that repeat only on node B are stalls of that node and not a property of a library. Single
calls on node B show it. The same kernel on the same row and GPU was launched several times in a
row. Most calls took the ordinary time, and some took a fixed extra time of about 0.13 s to 1 s.
This also happened to develop's kernels. Every one of these rows is ordinary on node A and on
MI355X. The cause on node B is not established. The build of the Linux kernel is the one recorded
difference between the nodes.

## What the launch values are worth

develop's Origami kernels and the zero-shot kernels differ in the values the host uses at launch.
For a Stream-K kernel that stores WorkGroupMapping 0 and WorkGroupMappingXCC -1, develop's host asks
the Origami model for the workgroup mapping, the XCC mapping and the StaggerU values of each
problem. A kernel that stores other values is launched with the stored values. Every zero-shot
kernel stores WorkGroupMapping 8, WorkGroupMappingXCC 1 and StaggerU 32, which are the defaults of
TensileLite's generator, because Kintsugi does not search these settings. No zero-shot kernel
therefore takes the automatic path.

Three small diagnostic runs measured what that is worth, on node A and on MI355X. None of them is
part of the headline.

| Diagnostic run | GPU model | Rows | Result |
|---|---|---:|---|
| The frozen kernels launched with WorkGroupMappingXCC 8 in place of 1, on rows that lose 10 to 30 % | MI350X, node A | 60 | The kernels are 1.039 times as fast. |
| The frozen kernels launched with StaggerU 0 in place of 32, on the same rows | MI350X, node A | 60 | The kernels are 0.997 times as fast. |
| The kernels of four libraries generated again with the values of the automatic path (FP16 and BF16, NN and NT) | MI350X, node A | 200 | The regenerated library is 1.018 times as fast as the frozen one. Against develop the frozen library is at 0.791 and the regenerated one at 0.805. |
| The frozen kernels launched with WorkGroupMappingXCC 8 in place of 1, on rows that lose 10 to 30 % | MI355X | 60 | The kernels are 1.024 times as fast. |
| The frozen kernels launched with StaggerU 0 in place of 32, on the same rows | MI355X | 60 | The kernels are 1.000 times as fast. |
| The kernels of four libraries generated again with the values of the automatic path (FP16 and BF16, NN and NT) | MI355X | 200 | The regenerated library is 1.012 times as fast as the frozen one. Against develop the frozen library is at 0.797 and the regenerated one at 0.807. |

The launch values explain a few percent and not the distance to develop. The distance comes from the
kernels the model selects.

## Library size

The table gives the size of the libraries of the 27 measured pairs of data type and transpose.
Kernels are distinct solutions. The code object size is the size on disk of the built library.

| Library | Logic files | Kernels | Code objects, MB |
|---|---:|---:|---:|
| Zero-shot | 27 | 6,434 | 44.1 |
| develop, Origami logic | 84 | 14,190 | 79.9 |
| develop, Origami logic, base directory alone | 28 | 4,730 | not built apart |
| develop, all logic of these types | 196 | 32,297 | 266.0 |

develop keeps the Origami logic of gfx950 in three directories, a base directory and two variants
with non-temporal loads of A or of B. Each holds 192 logic files with 22,246 kernels, and no kernel
is shared between the three. One built library file holds all three, so the code object size cannot
be split. The [tables page](case-study-gfx950-evaluation-tables.md) has the sizes per data type and
transpose, and [library-size.tsv](case-study-gfx950/data/library-size.tsv) holds them in full.

## GPU hours

| Stage | Wall seconds | GPU hours | Jobs |
|---|---:|---:|---:|
| Timing pass | 7,460 | 21.8 | 68 |
| Rows where stock develop does not use Origami, with the stock library as a third variant | 198 | 0.1 | 2 |
| Verification pass | 8,408 | 28.7 | 68 |
| Flush sample | 3,396 | 4.6 | 68 |
| Repeats of the extreme rows on node A, first | 125 | 0.1 | 8 |
| Repeats of the extreme rows on node B | 530 | 0.5 | 8 |
| Repeats of the extreme rows on node A, second | 131 | 0.1 | 8 |
| Single calls of the rows without a result, node B | 339 | 0.1 | 4 |
| Single calls of the rows without a result, node A | 189 | 0.1 | 4 |
| Verification of the extreme rows | 231 | 0.3 | 8 |
| Diagnostic, launch values on the extreme rows, node B | 298 | 0.2 | 8 |
| Diagnostic, launch values on rows that lose 10 to 30 % | 254 | 0.1 | 1 |
| Diagnostic, other kernels on three rows, node B | 98 | 0.0 | 1 |
| Diagnostic, regenerated libraries | 298 | 0.3 | 4 |
| Diagnostic, verification of the regenerated libraries | 971 | 0.8 | 4 |

The flush pass ran on a quarter of the plan. Its other jobs were cancelled before they started and
used no GPU time, and the table counts them. The MI350X comparison used 57.8 GPU hours. The
verification pass costs more than the timing pass, because the CPU reference of the bench is slow on
large rows. The build of the zero-shot library took 80 s on 128 CPU cores, and the build of develop
took 25 minutes.

## Data files

| File | Content |
|---|---|
| [measured-by-cell.tsv](case-study-gfx950/data/measured-by-cell.tsv) | One line per measured pair of data type and transpose, with the headline on each GPU model and the verification failures. |
| [per-row-timing-mi350x.csv.gz](case-study-gfx950/data/per-row-timing-mi350x.csv.gz) | One line per row of the timing pass on MI350X, with both times, the ratio, the node, the GPU and both kernel names. |
| [per-row-timing-mi355x.csv.gz](case-study-gfx950/data/per-row-timing-mi355x.csv.gz) | The same for MI355X. |
| [per-row-timing-flush.csv.gz](case-study-gfx950/data/per-row-timing-flush.csv.gz) | The rows of the flush sample. |
| [verify-rows.csv.gz](case-study-gfx950/data/verify-rows.csv.gz) | One line per verified row, with the verdict and the norm error of each side. |
| [verify-kernels.tsv.gz](case-study-gfx950/data/verify-kernels.tsv.gz) | One line per zero-shot kernel that was verified, with its rows and failures. |
| [known-issues.tsv](case-study-gfx950/data/known-issues.tsv) | One line per failing row of each kernel recorded as a known issue. |
| [not-measured.csv](case-study-gfx950/data/not-measured.csv) | The rows without a ratio, with the reason. |
| [library-size.tsv](case-study-gfx950/data/library-size.tsv) | The library sizes per data type and transpose. |
| [gpu-comparison-timing.json](case-study-gfx950/data/gpu-comparison-timing.json) | Wall time, GPU hours and CPU hours per stage. |

## Related pages

- [The case study](case-study-gfx950.md) says what was built and gives the coverage of all
  libraries.
- [The search](case-study-gfx950-search.md) describes how the libraries were found.
- [The evaluation tables](case-study-gfx950-evaluation-tables.md) hold every axis of this evaluation
  for both GPU models.
- [The known issues](case-study-gfx950-known-issues.md) record the kernels that fail verification as
  TensileLite issues.
- [The statistics](case-study-gfx950-statistics.md) give the time and cost of the search.
