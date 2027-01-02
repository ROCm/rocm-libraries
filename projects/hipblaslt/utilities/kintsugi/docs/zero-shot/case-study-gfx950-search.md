# The search for the gfx950 libraries

This page belongs to the [gfx950 case study](case-study-gfx950.md). It describes how the 377
libraries were searched on CPUs. It covers the jobs and rounds, the rule that keeps a library, the
checkpoints, the required settings, the monitor that predicted the speed against develop, and what
the selection kept. Read it when you need to know why a library holds the kernels it holds, or when
you plan a run of this size.

## Jobs, groups and rounds

The unit of work is the stock zero-shot driver. One job runs the driver for a group of data type
combinations on one node, with no GPU visible to it. The 50 data type combinations were split into
six groups, five on one CPU cluster and one on a second cluster. A group had 128 to 256 CPUs.

A round is one job of every group. When the job of a group ends, a controller collects what it
built and submits the next round of that group. The groups run side by side and do not wait for
each other. Three rounds completed for every group, and the stop cut a fourth short.

Each library search in a job gets a seed of its own. From the second round on, a search starts from
the kernels that earlier searches of the same library kept, as the next sections describe.

## Open-ended rounds

A stock library search stops after a fixed number of rounds, on a plateau or when it finds no new
kernel. For this run those three stops were off. The rounds of a library search end when the round
check passes, when the operator's stop file exists, or when the time slice of the job ends. The
slice was 20 minutes.

The slice is a checkpoint and not a cap. At its end the library is written from what the search
holds, and the search of the same library in the next round goes on from there. The loop of rounds
had no limit and ended only on the operator's stop.

## The keep rule

Every library that a job builds is compared with the best library of its cell so far. A cell is one
data type combination, layout and MX case. The new library replaces the best one if one of three
conditions holds, tested in this order.

1. TensileLite refused fewer of the shipped epilogue patterns on it.
2. It serves more sizes of a validation sample.
3. It is faster on that sample by Origami's model, as the geometric mean over the sizes both
   libraries serve.

The validation sample is drawn by the planner's own sampler with a seed that no search uses. It has
about 1,300 sizes per cell over the whole legal size domain, batch included, and it lies on the size
lattice of an MX library. No search trains on it.

The keep rule never reads the reference problems and never reads develop. The predicted speed
against develop was a monitor, and no number of it entered the search.

Of 1,357 library searches, 1,117 produced a library that was kept.

## Checkpoints and failures

Two things survive a job. The first is the best library of each cell. The second is a pool of
searched kernel parameters per cell, which holds the kernels of the best library, the kernels of
the last library and the rest of the last shortlist, up to 768 entries. A search reads the pool of
its cell as starting kernels. Each starting kernel is derived and checked again by TensileLite, and
nothing else of the earlier search is read.

A job that failed or was cancelled was submitted again by the controller and started from the same
pool. Nine jobs failed, eight were retried, and no kept library was lost.
[The statistics page](case-study-gfx950-statistics.md) has the lost time.

## Required settings

Every candidate and every kernel was derived with Stream-K mode 5 as a required kernel parameter.
No data type refused it.

The shipped epilogue patterns are attached to a library after its selection. TensileLite derives
each selected kernel again under the problem type with the patterns. In the first two rounds the
search ran without them, and 34 libraries lost a shipped pattern to one kernel, for example a kernel
that runs out of registers with the activation code. From the third round on the search ran under
the problem type the library is published with, so a kernel that cannot carry the patterns was no
candidate. The keep rule prefers the library with fewer refused patterns, so the later libraries
replaced the earlier ones.

## The device record

The first round ranked kernels on Origami's nominal gfx950 record with a size budget of 16 GiB. From
the second round on the search ranked on the properties read from an MI350X, which are 256 compute
units, 8 XCCs and the device clock, and it took the size budget from the device memory. The kept
libraries were scored again on the validation sample when the record changed.

## The monitor

A monitor predicted the speed of the best libraries against develop while the search ran. For each
reference problem it divides the model latency of the kernel develop would dispatch by the model
latency of the kernel the zero-shot library would dispatch. Both sides use Origami's model. The
number is a prediction and not a measurement.

The reference problems are 9,174 rows. Of them 4,910 are the rows of the product test set, and 4,264
are a grid of eight shapes and fifteen batch counts for nine data types in four layouts. In all,
4,776 rows are batched.

The zero-shot side of the monitor is Kintsugi's dispatch replay. The develop side is the real code.
A small program makes the request that `hipblaslt-bench` makes and asks the heuristic of develop's
built library for its solution, on a CPU node, with a stand-in that answers the device queries with
the MI350X properties. Nothing is launched.

At the stop the monitor predicted a geomean of 1.403 against develop as built over the 9,154
problems with a model latency on both sides, and 1.189 against develop with Origami-only selection
over the rows of the product test set. The zero-shot libraries served every reference problem.

[The GPU evaluation](case-study-gfx950-evaluation.md) then measured 0.878 on the rows the monitor
had predicted at 1.189. The replay named the launched kernel on every row, so the selection side of
the monitor holds. The predicted latency does not. Where develop also selects by Origami, a ratio
above 1 says that the search found kernels the model prefers. It does not say that the model is
right.

## What the selection kept

Every library is the output of the stock selection, which is the last step of its own build. The
selection adds kernels until every training size is within 5 percent of the best shortlisted
kernel, the 95th percentile of the loss is within 3 percent in every regime, and one more kernel
gains less than 0.001 on average. These are the limits of the gfx1201 case study. Nothing adds a
kernel to a library after its selection. The pool feeds the next search before its own selection,
and the keep step copies a library unchanged.

The count of kernels follows from those limits, from the training sizes and from the shortlist. A
matrix-instruction library had 149 kernels on average after its first selection, on about 1,340
training sizes. The gfx1201 libraries had about 145 on 800 sizes without the batch axis.

The open-ended rounds raise the count. Each round feeds the sizes with the largest loss back into
the training sizes and searches new kernels for them. A library search ran 18 rounds on average. By
its end it had about 1,090 more training sizes and a shortlist of 539 kernels in place of 306, and
its library had 225 kernels.

Kernels are selected one library at a time. A pass that removes kernels across libraries does not
exist yet and is future work.

## Batch

The stock sampler draws batch as the fourth axis of a size. About three quarters of the training
sizes of the frozen libraries are batched. The sampler spreads batch counts up to the limit of the
interface and has one batched regime.

A branch of the planner makes batch counts realistic. Half of its sizes are single GEMMs, and the
batched ones are drawn log-uniformly from 2 to 131,072 with a thin tail above. It adds batch strata
and regimes by batch bucket. The branch was finished and tested during the run, and a smoke job
built eight libraries with it. No search round used it before the stop.

The evaluation and the statistics treat batch as an axis of its own, with batch buckets in every
table.

## The known buffer-load bugs

Three defects of TensileLite's buffer loads on gfx950 were known before the run.
[The known issues page](case-study-gfx950-known-issues.md) describes them and says how the search
refused the kernels of the second one and how the evaluation set the affected rows apart.

## Related pages

- [Case study of zero-shot libraries for gfx950](case-study-gfx950.md) has the summary and the
  coverage matrix.
- [The GPU evaluation of the gfx950 libraries](case-study-gfx950-evaluation.md) has the measured
  comparison with develop.
- [Statistics of the gfx950 case study](case-study-gfx950-statistics.md) give the time, the CPU cost
  and the tokens per round and per phase.
- [TensileLite known issues found by the gfx950 evaluation](case-study-gfx950-known-issues.md) lists the kernels that fail
  verification.
