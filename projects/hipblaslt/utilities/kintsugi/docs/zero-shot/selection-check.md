# Selection check

Kintsugi uses [model forecasts](scoring.md) to evaluate each library's kernel selection over one or
more rounds during a zero-shot build. Each round computes the predicted throughput loss on the
unseen and training sizes and searches for the sizes with the highest loss before returning a
verdict. If the round fails and no stop condition applies, Kintsugi feeds the failing sizes back
into the search and selects the kernels again. To pass the selection check, a library must pass a
round, the final test on a separate sample, and both checks of the size-domain floor. Every launch
pair must also resolve, and TensileLite's loader must retain every selected kernel.

The loop is in [`synth.py`](../../advisor/zeroshot/synth.py), and the verdicts are in
[`select.py`](../../advisor/zeroshot/select.py).
[Selection](selection.md#efficiency-and-throughput-loss) defines the losses, and
[Shape sampling](shape-sampling.md#splits) describes the sample splits.

## Worst-case search

Once per round, Kintsugi runs a four-step search for the sizes with the highest throughput loss.

1. It draws 4,096 Sobol sizes with the seed `seed + 104729 + len(train)` and excludes the unseen,
   routing, and final test sizes. The sizes that remain are the dense sample.
2. For each size in the dense sample, it computes the dispatched kernel's throughput loss relative
   to the best shortlisted kernel.
3. It takes the 24 worst servable sizes and perturbs each of them one axis at a time. For each axis,
   the search tries `exp(0.5)`, `exp(0.2)`, `exp(0.05)`, and their reciprocals as separate scale
   factors. It also tries increasing and decreasing the original value by one. The search keeps
   each perturbed size within the domain and allows K to reach zero if the domain includes
   epilogue-only sizes. After discarding any perturbed size that matches a dense or excluded size,
   it scores the remaining sizes to form the local sample.
4. It classifies every size in the dense and local samples.

A size is servable if at least one shortlisted kernel has positive utility at that size. A kernel
counts at a size if the selection filter admits it and the host can launch and run it there, as
described in [Dispatch replay](dispatch-replay.md).

| Class | Meaning | Throughput loss |
|---|---|---|
| above the limit | A servable size with a loss strictly above `worst_loss`, which is 0.05 | Its own loss |
| uncovered | An unservable size for which no shortlisted kernel counts | 1 |
| unscored | An unservable size for which at least one shortlisted kernel counts but none of those kernels has a finite model score | 1 |
| unserved by the set | A servable size for which the runtime picks no kernel from the selected set or picks one that the host refuses to launch | 1 |

The first three classes are mutually exclusive, but a size unserved by the set is also above the
limit because it is servable and its loss is 1. Each round counts unscored sizes as missing scores,
keeps them separate from uncovered sizes, and records the first eight in `unscored_sizes`. Kintsugi
reports one total of unserved sizes and one of missing scores for the dense and local samples
together. It also reports the number of sizes above the limit for each sample.

The search is a local heuristic, so its results give no guarantees for unsampled sizes.

## Round loop

Kintsugi runs at most 5 rounds per library, numbered from 0 through `extra_rounds`, which is 4.

In each round, Kintsugi first computes the dispatched kernel's throughput loss on the unseen sizes
and records the best-member loss alongside it as `unseen_loss_best_member`. The difference between
the two losses at each size is the dispatch loss. Kintsugi then computes the dispatched kernel's
loss on the training sizes, runs the worst-case search, and determines whether the round passes. A
passing round ends the loop. Otherwise, Kintsugi checks the remaining stop conditions and, if none
applies, feeds the failing sizes back into the search and repeats kernel selection.

When ties or rejected kernels determine the runtime's ranking, the best-member loss overstates
performance. The verdict therefore uses the throughput loss of the
[dispatched kernel](dispatch-replay.md).

A MAC library can use arithmetic-intensity bands to route sizes to its vector multiply-accumulate
kernels. In that case, the replay and the emitted library admit each kernel only for sizes in its
band. This restriction applies to the training, unseen, worst-case, and final test sizes. Each round
evaluates its own selection. For a banded library, Kintsugi computes the final round's training loss
and the record's top-level `train_loss` from the same selection and training sizes, so the values
match. Band restrictions affect the verdict and can therefore change when the loop stops and which
kernels the library contains.

## Round verdict

A round fails on any of the following conditions, and its verdict lists every one that applies.

- The training split or the unseen split is empty or contains only unservable sizes.
- Across all sizes in either the training split or the unseen split, the worst loss exceeds
  0.05 + 1e-12 or the 95th-percentile loss exceeds 0.03 + 1e-12.
- The worst loss or the 95th-percentile loss exceeds its limit in at least one regime of either
  split.
- The shortlist leaves at least one training, unseen, or worst-case size uncovered, or the selected
  set leaves at least one unseen or worst-case size unserved.
- The worst-case search finds a size above the limit.
- At least one size in the training split, the unseen split, or the worst-case search is unscored.

Each round keeps missing scores (`missing_scores`) separate from uncovered sizes and records the
count for each sample in `missing_scores_by_split`. The `dense` and `local` entries in
`sizes_above_limit_by_sample` record how many sizes exceed the limit in each worst-case sample.

## Stop conditions

Kintsugi writes one of these labels to the last round's `stop` field.

| Label | Condition |
|---|---|
| `round check passed` | None of the round's failure conditions applies. |
| `round limit reached: failing sizes remain` | The last allowed round fails. |
| `no progress: the worst-case loss did not fall in 2 rounds` | From round 2 on, the loop stops if `min(a1, a2) > a0 - 1e-3`, where `a0`, `a1`, and `a2` are the last three worst-case losses. |
| `stalled: the search found no new kernel for the failing sizes` | The focused search derives no new kernel, and the shortlist stays the same. |

The no-progress threshold of 1e-3 is independent of `min_gain`.

If the loop stops without a passing round, the library fails the selection check and its record
lists the reasons. Kintsugi still writes and [publishes the library](publishing.md).

## Feedback

If a round fails and the loop continues, Kintsugi builds the feedback list from the failing sizes.

1. The list starts with the first 32 unservable sizes from the worst-case search, whether uncovered
   or unscored. Sizes above the limit follow in descending order of loss.
2. Kintsugi removes duplicates and any sizes already in the training set.
3. It truncates the list to `32 + (64 - min(32, unservable))` sizes, where `unservable` is the
   number of unservable sizes.
4. It appends the remaining sizes to the training sizes, scores them, and records them as
   `feedback_sizes` for the round.
5. It runs the [focused MAP-Elites search](selection.md#shortlist) on the feedback sizes. After
   merging the elites into the shortlist, it repeats kernel selection.

The feedback list is capped at 64 sizes when at least 32 are unservable and at 96 when none are.
Removing duplicates and existing training sizes can leave too few candidates to reach either cap.

## Final test

After the loop stops, Kintsugi evaluates the final set once on the final test sample and records the
result as `selection_check.final_test`. The final test sample is a Sobol sample with a separate seed
offset. It is disjoint from the training, unseen, and routing splits, and the worst-case search
never draws a final test size.

The same limits on worst loss and 95th-percentile loss apply to the entire final test sample and to
each regime. The final test also fails if any size is unserved, uncovered, or unscored.

Kintsugi uses the training sizes to
[swap in the preferred kernel](kernel-space.md#indistinguishable-kernels) for each
class of kernels that the cost model cannot distinguish. The kernel set is fixed before the final
test, so the test cannot change the library.

## Floor checks

After the loop, Kintsugi runs two checks on the [size-domain floor](size-domain-floor.md). If either
fails, the selection check fails and Kintsugi prefixes each reason from that check with
`size domain:`.

The first check verifies that each derived kernel is bounded by at least one floor kernel. It covers
every kernel that either the search oracle or the floor oracle derives, including kernels without
scores. When Kintsugi derives the selected kernels again to attach required epilogue features, the
floor check also covers the replacements written to the library. Kintsugi records the breaches in
`selection_check.floor_breaches` and writes an empty list if it finds none. A derived kernel below
the floor that the assembler rejects does not count as a kernel, so it is not a breach. A note in
the record lists the number of such kernels and the assembler's refusals.

The second check compares the published problem type with the type used in the floor requests. The
types can differ if TensileLite rejects a required epilogue feature that Kintsugi plans to attach.
When the types differ, no floor request covers the published type, and
`selection_check.floor_published` records both types. The field is `null` when the types match. Any
object in this field means the floor check fails, regardless of its contents. Kintsugi sends no
follow-up request for the published type, so the object cannot establish which sizes the floor
excludes.

If either floor check fails, the job lists the domain's exclusions as unverified in the result of
its [problem-type coverage check](coverage-check.md).

All code that reads a recorded floor uses `driver.floor_failures` in
[`driver.py`](../../advisor/zeroshot/driver.py) to verify it. Verification requires all five
conditions below.

1. `selection_check` is an object with a boolean `passes` field.
2. `reasons` is a list, and no entry starts with `size domain:`.
3. `floor_breaches` is an empty list, and `floor_published` is present and `null`.
4. The selection check's domain contains the floor. If the record includes sampled `sizes`, that
   field must also contain the floor, and the two copies must match in canonical JSON.
5. Each recorded floor contains a nonempty `evidence.asked_type` object that identifies the problem
   type used in the floor requests.

If any condition fails or Kintsugi cannot read the record, `driver.floor_failures` reports a reason
that starts with `size domain:`.

## Passing conditions

A library passes the selection check only if all of the following conditions hold.

- The loop ends with `round check passed`.
- The final test passes.
- Every [launch pair](dispatch-replay.md#launch-grid) is resolved.
- TensileLite's loader retains all selected kernels.
- Both floor checks pass.

The library record stores the result and its reasons in `selection_check`, along with the stop
label, the limits, and the final round's statistics.

The selection check determines when the loop stops, but Kintsugi decides whether to publish the
library independently of the verdict. Publication is one of the
[separate decisions that a build makes](overview.md).

## Fixed limits

The job records the limits under `provenance.limits` with `overridable: false`. The MCP server does
not expose them, and both the build tool's schema and the driver's Python interface reject a
`limits` argument.

| Limit | Value | Meaning |
|---|---|---|
| `worst_loss` | 0.05 | Throughput loss allowed at any sampled size |
| `p95_loss` | 0.03 | 95th-percentile throughput loss allowed across the sampled sizes |
| `min_gain` | 1e-3 | Gain in mean efficiency that is too small to act on |
| `extra_rounds` | 4 | Maximum number of rounds per library after round 0 |

During MI [refinement](selection.md#refinement), Kintsugi applies the `min_gain` stopping criterion
only if no regime fails. For a MAC library, Kintsugi uses `min_gain` to choose the number of
[arithmetic-intensity bands](selection.md#arithmetic-intensity-bands) and to decide whether bands
replace the fallback order. The fallback order itself does not use `min_gain` and has a separate
threshold of 1e-4.

From Python, you can set the seed, the generation count, and the offspring count. The job records
the workers' actual settings in `provenance.search`. If any worker's record disagrees with those
settings, the job fails its build checks.

## Request assumptions

The size model computes the reported statistics for the selection check and
[kernel selection](selection.md) from requests that specify only sizes. For these requests, the
model assumes the values below. [`models.py`](../../advisor/models.py) contains the same table of
assumptions and runtime predicates.

| Assumption | Assumed value | Predicates |
|---|---|---|
| `storage` | Storage is packed column-major. Each leading dimension is the stored row count, and each batch stride is the matrix size. | Buffer load extents, buffer store extents, and stride assertions |
| `beta` | Beta is 0, so C is not read. | `BetaZero`, the arithmetic-intensity bands, and `BufferLoadOffsetLimitCheck_Beta` |
| `c_equals_d` | The value is true when beta is nonzero. With beta 0, C is not read. | `CEqualsD` |
| `alpha` | Alpha is a host scalar. | `UseScaleAlphaVec` |
| `workspace_bytes` | The model uses the runtime's 128 MiB cap on split workspace and assumes that automatic splits pass the workspace check. | `WorkspaceCheck` |

The job record stores the assumptions under `request_assumptions`, and the evaluation plan includes
the same list. `models.outside_assumptions(request)` identifies which assumptions a request violates
so tools can flag or reject it.

The selection check applies only to requests that meet these assumptions. When beta is nonzero, the
runtime includes the flops for multiplying C by beta and counts both a read and a write of C. In a
MAC library, the resulting drop in arithmetic intensity can route a size near a band boundary to the
kernel in the adjacent band. The 32-bit extent predicates use the leading dimension, including any
padding.

A problem can specify request fields such as beta, a leading dimension, or the workspace size in
bytes. Kintsugi uses those values to evaluate the problem and
[replay dispatch](run-time-conditions.md). Synthesis never passes request fields.

- The model preserves explicit leading dimensions and strides, including zero, and fills in missing
  ones with packed values. It checks every stride assertion that a kernel can carry against those
  strides. The set of assertions is pinned to TensileLite's
  `Contractions.ASSERT_DIM_MAP_PREDICATES`.
- When the request specifies a workspace size, the replay multiplies the number of whole tiles by
  the split to compute split workspace, as the runtime does in `requiredWorkspaceSizeGsu`. When
  `GlobalSplitU` is -1, the replay uses the automatic split that Origami chooses during grid
  selection. Origami uses the same compute-unit count that the scorer uses to rank kernels. The
  runtime computes its own split at launch, so its workspace requirement can differ from the
  replay's estimate. If Origami chooses a smaller split, the replay underestimates the required
  workspace and can admit a kernel that the runtime rejects for insufficient workspace. A Stream-K
  kernel never needs more workspace than it is given.
- When the model cannot determine whether to admit a kernel, as with a custom kernel or an
  unresolved split, it raises `ReplayUnavailable` without issuing a verdict or admitting the kernel.

## Loss across rounds

When Kintsugi adds failing sizes to the training set, both the weights and the shortlist change. The
worst loss on unseen sizes can then rise in one round and fall in the next even as the kernel count
grows. The library record includes every round.

## Related pages

- [Selection](selection.md)
- [Shape sampling](shape-sampling.md)
- [Size-domain floor](size-domain-floor.md)
- [Dispatch replay](dispatch-replay.md)
- [Scoring](scoring.md)
- [Coverage check](coverage-check.md)
- [Run-time conditions](run-time-conditions.md)
- [Zero-shot library builds](overview.md)
- [Statistics](statistics.md)
- [gfx1201 case study](case-study-gfx1201.md)
- [API reference](../api-reference.md)
