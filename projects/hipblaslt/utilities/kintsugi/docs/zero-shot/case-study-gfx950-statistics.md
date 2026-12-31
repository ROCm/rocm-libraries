# Statistics of the gfx950 case study

This page gives the time, the CPU cost, the LLM token cost and the search statistics of the gfx950 zero-shot
run. It is for a reader who wants to judge what the library cost to make or to plan a similar run. Predicted
speedups on this page are estimates of the Origami model. The measured results are on the evaluation page.

## Time

All times count from the submission of the first search job. STOP came 1 hour 52 minutes 53 seconds after it.
The last search job ended about 9 minutes after STOP. The library was frozen and verified 30 minutes after STOP.

| Milestone | Hours after the first search job |
| --- | ---: |
| first search job submitted | 0.00 |
| first libraries built and kept (round 0) | 0.44 |
| round 0 complete for every running group, round 1 results in (validation gain above 1) | 1.01 |
| first predicted speedup vs develop: geomean 1.41, target 0.95 reached | 1.31 |
| both targets reached: coverage 100 percent of 9,174 problems (batched 100 percent), predicted geomean 1.39 | 1.56 |
| STOP | 1.88 |
| last search job ended after STOP | 2.03 |
| library frozen and verified (377 libraries, 80,873 kernels) | 2.39 |

![Final snapshot of the live view](case-study-gfx950/live-view.png)

The figure is the final snapshot of the live view of the run. Its time series are in
[metrics.jsonl](case-study-gfx950/data/metrics.jsonl) and its milestones in
[milestones.json](case-study-gfx950/data/milestones.json).

## CPU time

The search ran as batch jobs on two CPU clusters. Allocated CPU-hours are the CPUs of a job times its run time.
Used CPU-hours are the CPU time the processes of the job consumed. One library search is one single-threaded
process, and a job holds its CPUs while the last searches finish, so about half of the allocation was used.

| Cluster | Search jobs | CPU-hours allocated | CPU-hours used | Used percent |
| --- | ---: | ---: | ---: | ---: |
| CPU cluster A | 28 | 2,394.2 | 1,190.6 | 50 |
| CPU cluster B | 5 | 223.1 | 139.4 | 62 |
| Both | 33 | 2,617.3 | 1,329.9 | 51 |

The job count includes the jobs that failed or were cancelled. The run aimed at 1,000 CPUs at once. It reached a
peak of 1,664 CPUs and an average of 1,294 CPUs from the first search job to the end of the last one. The samples of
the CPU count are in [cpus.csv](case-study-gfx950/data/cpus.csv) and the jobs in [jobs.csv](case-study-gfx950/data/jobs.csv).

## LLM tokens

The tokens were read from the session logs of the agents that ran the work. Input is input that was not cached.
Cache read and cache write are cached input. The total is the sum of the four classes. Tokens are counted to
the moment this page was written, 6.8 hours after the first search job, so they include the GPU comparison and
the writing of these pages.

| Moment | Total tokens |
| --- | ---: |
| At STOP | 545,994,897 |
| At the freeze | 624,937,550 |
| When this page was written | 916,348,734 |

| Model | Input | Output | Cache read | Cache write | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| claude-fable-5-2 | 138,087 | 3,274,940 | 857,441,510 | 36,975,948 | 897,830,485 |
| gpt-6.3-astra | 533 | 41,504 | 17,801,025 | 675,187 | 18,518,249 |
| All models | 138,620 | 3,316,444 | 875,242,535 | 37,651,135 | 916,348,734 |

The lead agent planned the run, wrote the collector and directed the other agents. Each other agent had one task.

| Agent | Model | Input | Output | Cache read | Cache write | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| lead | claude-fable-5-2 | 72,323 | 693,939 | 212,705,559 | 13,440,515 | 226,912,336 |
| STOP-time GPU evaluation harness | claude-fable-5-2 | 29,505 | 959,565 | 267,279,547 | 13,185,414 | 281,454,031 |
| Batch first-class planner branch | claude-fable-5-2 | 8,947 | 395,985 | 107,926,391 | 3,611,428 | 111,942,751 |
| Develop predictor and speedup tool | claude-fable-5-2 | 14,506 | 483,968 | 121,544,911 | 2,728,006 | 124,771,391 |
| Live plot, stats and tokens | claude-fable-5-2 | 6,454 | 326,409 | 46,782,017 | 1,622,564 | 48,737,444 |
| Tests for run branch options | claude-fable-5-2 | 6,352 | 415,074 | 101,203,085 | 2,388,021 | 104,012,532 |
| Codex session 1 | gpt-6.3-astra | 533 | 41,504 | 17,801,025 | 675,187 | 18,518,249 |

The lead agent alone used 226,912,336 tokens. The other agents together used 689,436,398.

Four lead sessions that were stopped before the first search job used 37,145,284 tokens more. They are not in the
tables above. The numbers are in [tokens.json](case-study-gfx950/data/tokens.json).

## Search work per round

A round runs every group of data types once. Each group is one job. Rounds are numbered from 0. Rounds 0 to 2
completed for every group. Round 3 was cut short by STOP. The run made 1,357 library searches and kept 1,117 of
them as the best library of their cell at the time. It generated 9,816,090 candidate kernels, of which 1,802,810 were
legal. The rounds overlap in time because each group moves to its next round as soon as its job ends.

| Round | Minutes | CPU-hours allocated | Candidates generated | Legal | Library searches | Kept | Kernels after | Predicted speedup after | Coverage percent after | Validation gain after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 65 | 983.1 | 2,627,388 | 321,139 | 312 | 312 | 70,563 | n/a | 89.9 | 1.008 |
| 1 | 66 | 681.7 | 2,721,752 | 467,692 | 365 | 323 | 79,980 | 1.405 | 91.3 | 1.018 |
| 2 | 65 | 609.9 | 2,738,892 | 555,248 | 377 | 323 | 81,351 | 1.395 | 100.0 | 1.032 |
| 3 (cut short) | 45 | 342.5 | 1,728,058 | 458,731 | 303 | 159 | 80,873 | 1.403 | 100.0 | 1.034 |

The predicted speedup is the geometric mean over the problems that both libraries serve. It was not available
yet when round 0 ended. Coverage is the share of the 9,174 reference problems that the zero-shot library serves.
The validation gain is the throughput of the best libraries on held-out sizes relative to the first library
kept in each cell. The full table is [rounds.csv](case-study-gfx950/data/rounds.csv).

## Search work per phase

The stage records of the library searches split their time into phases. Wall hours are summed over the
searches, which ran in parallel. The records attribute 458.3 CPU-hours to a phase. The rest of the 1,330 CPU-hours
that the jobs used is not attributed to a phase by these records.

| Phase | Wall hours summed over searches | CPU-hours | Share of the attributed CPU-hours, percent |
| --- | ---: | ---: | ---: |
| planning | 13.9 | 75.3 | 16.4 |
| candidate generation | 14.1 | 13.3 | 2.9 |
| legality check | 137.4 | 127.1 | 27.7 |
| performance prediction | 223.6 | 209.2 | 45.6 |
| library build and checks | 2.1 | 2.7 | 0.6 |
| scoring and merge into the best set | 0.4 | 9.8 | 2.1 |
| epilogue attach | 20.8 | 20.8 | 4.5 |

## Per data type

Data types are named as in the reference problem set. Compared counts the problems that both libraries serve.
The cost columns cover the cells that serve each data type.

| Data type | Problems | Served | Compared | Predicted speedup | Kernels | Libraries | Library searches | CPU-hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1,272 | 1,272 | 1,272 | 1.187 | 1,047 | 4 | 16 | 5.0 |
| BF8 | 480 | 480 | 480 | 1.883 | 1,066 | 4 | 16 | 4.2 |
| BF8xFP8 | 480 | 480 | 480 | 1.880 | 1,012 | 4 | 16 | 4.2 |
| F8 | 520 | 520 | 520 | 1.173 | 1,062 | 4 | 16 | 4.2 |
| FP16 | 1,272 | 1,272 | 1,272 | 1.203 | 1,019 | 4 | 16 | 4.9 |
| FP32 | 1,272 | 1,272 | 1,272 | 1.258 | 982 | 4 | 16 | 4.8 |
| FP64 | 452 | 452 | 452 | 1.341 | 906 | 4 | 16 | 4.7 |
| FP8 | 480 | 480 | 480 | 1.866 | 1,068 | 4 | 16 | 4.2 |
| FP8xBF8 | 480 | 480 | 480 | 1.891 | 1,035 | 4 | 16 | 4.2 |
| INT8 | 476 | 476 | 476 | 3.696 | 984 | 4 | 16 | 4.8 |
| MXFP4B | 130 | 130 | 130 | 0.978 | 110 | 1 | 2 | 0.6 |
| MXFP4S | 130 | 130 | 130 | 1.043 | 161 | 1 | 3 | 0.9 |
| MXFP8 | 130 | 130 | 130 | 1.003 | 205 | 1 | 4 | 1.3 |
| TF32X1 | 800 | 800 | 780 | 1.232 | 986 | 4 | 8 | 2.4 |
| TF32X3 | 800 | 800 | 800 | 1.191 | 862 | 4 | 16 | 4.8 |

## Per library family

A library family groups the libraries by their kernel data types. One family can serve several data types of
the reference problem set. CPU-hours here and in the two tables around it are the CPU time of the search processes.

| Library family | Kernels | Libraries | Library searches | Wall hours summed | CPU-hours |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP4 mixed | 8,578 | 37 | 114 | 34.3 | 31.1 |
| MX FP4 | 15,782 | 90 | 267 | 69.3 | 65.6 |
| BF16 | 1,047 | 4 | 16 | 5.3 | 5.0 |
| FP16 and BF16 mixed | 6,848 | 28 | 88 | 27.5 | 24.9 |
| FP16 | 1,019 | 4 | 16 | 5.3 | 4.9 |
| FP32 | 982 | 4 | 16 | 5.1 | 4.8 |
| TF32 | 862 | 4 | 16 | 5.1 | 4.8 |
| FP64 | 906 | 4 | 16 | 5.0 | 4.7 |
| FP8 | 20,113 | 80 | 320 | 97.5 | 90.8 |
| MX FP8 | 18,367 | 80 | 320 | 99.9 | 89.7 |
| INT8 | 6,199 | 24 | 96 | 29.4 | 27.8 |
| FP32 complex | 81 | 9 | 36 | 10.3 | 10.0 |
| FP64 complex | 89 | 9 | 36 | 10.3 | 10.0 |
| All families | 80,873 | 377 | 1,357 | 404.4 | 374.3 |

## Per transpose

The reference problem set has the four real transposes. The conjugate layouts belong to the complex libraries,
which the problem set does not exercise.

| Transpose | Problems | Served | Compared | Predicted speedup | Kernels | Libraries | Library searches | CPU-hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NN | 2,196 | 2,196 | 2,196 | 1.428 | 12,376 | 54 | 195 | 55.6 |
| NT | 2,196 | 2,196 | 2,176 | 1.469 | 11,466 | 51 | 185 | 52.8 |
| TN | 2,586 | 2,586 | 2,586 | 1.290 | 43,363 | 200 | 722 | 194.3 |
| TT | 2,196 | 2,196 | 2,196 | 1.455 | 13,574 | 62 | 215 | 60.4 |
| CC | n/a | n/a | n/a | n/a | 20 | 2 | 8 | 2.2 |
| CN | n/a | n/a | n/a | n/a | 16 | 2 | 8 | 2.2 |
| CT | n/a | n/a | n/a | n/a | 20 | 2 | 8 | 2.2 |
| NC | n/a | n/a | n/a | n/a | 24 | 2 | 8 | 2.2 |
| TC | n/a | n/a | n/a | n/a | 14 | 2 | 8 | 2.2 |

## Per batch bucket

One library serves every batch count, so search time is not attributable to a batch bucket.

| Batch count | Problems | Served | Compared | Predicted speedup |
| --- | ---: | ---: | ---: | ---: |
| 1 | 4,398 | 4,398 | 4,378 | 1.190 |
| 2-8 | 1,460 | 1,460 | 1,460 | 1.356 |
| 9-64 | 964 | 964 | 964 | 1.611 |
| 65-1024 | 1,712 | 1,712 | 1,712 | 1.871 |
| above 1024 | 640 | 640 | 640 | 1.764 |

## Failures and retries

No job was preempted and no node failed. The records below are jobs that failed, jobs that the lead agent
cancelled, and two bugs of the run's own control scripts. The collector counts 9 failed jobs and 8 retries.
The lost CPU-hours are 6.8 percent of the allocated CPU-hours. Most of them come from one job that waited
25 minutes for a lock on a slow node and then gave up.

| Kind | Records | Job minutes lost | CPU-hours lost |
| --- | ---: | ---: | ---: |
| cancelled | 4 | 9.2 | 38.4 |
| controller bug | 1 | 0.0 | 0.0 |
| failed | 5 | 32.9 | 140.3 |
| post step bug | 1 | 0.0 | 0.0 |
| All | 11 | 42.1 | 178.7 |

Each record with its reason is in [failures.csv](case-study-gfx950/data/failures.csv).

## Epilogue patterns and the Stream-K check

After generation the search attaches the epilogue patterns that the shipped gfx950 logic has for the same
library type, and TensileLite derives each kernel again. A pattern is refused when TensileLite rejects the
kernel with it. The counts are for the frozen library of 377 libraries.

| Count | Value |
| --- | ---: |
| Libraries with every shipped pattern attached | 275 |
| Libraries with some patterns attached and some refused | 9 |
| Libraries with every pattern refused | 0 |
| Libraries whose type has no shipped pattern | 93 |
| Patterns attached | 1,335 |
| Patterns refused | 11 |

Every candidate and every build pinned Stream-K to mode 5. The check counts the kernels of the frozen library
that carry Stream-K 5. It found 80,873 of 80,873 kernels.

## Cost of the GPU comparison

The frozen library was timed on GPUs against develop with TENSILE_PREDICTION_LIB=1 (Origami-only selection).
On the V9 reference rows the measured geometric mean is 0.878 on an MI350X system (4,703 rows) and 0.889 on an
MI355X system (4,727 rows). The model predicted 1.19 for the same rows. The evaluation page gives the breakdown.
The table lists the stages that the evaluation harness recorded for its main run.

| Stage | Minutes | GPU-hours | CPU-hours | Jobs |
| --- | ---: | ---: | ---: | ---: |
| develop build (done before STOP, not part of the total) | 24.8 | 0.0 | 52.8 | 1 |
| staging: scan of develop logic | 0.0 | 0.0 | 0.0 | 1 |
| staging: replace logic and prove it | 0.1 | 0.0 | 0.2 | 1 |
| build of the zero-shot variant | 1.3 | 0.0 | 2.8 | 1 |
| staging: plan and shards | 0.0 | 0.0 | 0.0 | 1 |
| staging: pack for the GPU nodes | 0.2 | 0.0 | 0.5 | 1 |
| pass timing | 124.3 | 21.8 | 610.1 | 68 |
| pass devfull | 3.3 | 0.1 | 2.3 | 2 |
| pass verify | 140.1 | 28.7 | 803.5 | 68 |
| pass timing-flush | 56.6 | 4.6 | 128.3 | 68 |
| analysis-interim | 1.5 | 0.0 | 0.1 | 1 |
| analysis-final | 2.8 | 0.0 | 0.2 | 1 |
| Total of the run | 244.1 | 55.1 | n/a | n/a |

## Data files

The files are in the folder case-study-gfx950/data. Times in them are hours after the first search job.

| File | Content |
| --- | --- |
| [metrics.jsonl](case-study-gfx950/data/metrics.jsonl) | The time series of the live view, one object per snapshot. |
| [milestones.json](case-study-gfx950/data/milestones.json) | The milestones and their times. |
| [rounds.csv](case-study-gfx950/data/rounds.csv) | One row per round. |
| [jobs.csv](case-study-gfx950/data/jobs.csv) | One row per job with its allocation and its use. |
| [cpus.csv](case-study-gfx950/data/cpus.csv) | The CPUs in use over time, in total and per cluster. |
| [failures.csv](case-study-gfx950/data/failures.csv) | The failed and cancelled jobs with the reason. |
| [tokens.json](case-study-gfx950/data/tokens.json) | LLM tokens per model and per agent. |
| [rollup.json](case-study-gfx950/data/rollup.json) | The tables of this page per data type, family, transpose, batch bucket and phase. |

## Related pages

- [Case study overview](case-study-gfx950.md)
- [How the search ran](case-study-gfx950-search.md)
- [The GPU comparison](case-study-gfx950-evaluation.md)
- [TensileLite known issues](case-study-gfx950-known-issues.md)
