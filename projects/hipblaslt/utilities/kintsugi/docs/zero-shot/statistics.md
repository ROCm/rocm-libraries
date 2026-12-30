# Statistics

The numbers in a zero-shot library record come from a performance model. Before you quote a number
from a library or job record, check which model it comes from and which sizes it covers.

## Notation

Let k denote a kernel, x a size, and S the set of kernels that Kintsugi selects from the
[shortlist](selection.md). Every quantity below is a forecast of the model that scores the library,
and none is a measurement. Kintsugi [scores](scoring.md) MI (matrix-instruction) kernels with
Origami's latency model and MAC (vector) kernels with the advisor's roofline model.

## Quantities

| Quantity | Definition | Meaning | Misreading |
|---|---|---|---|
| `u(k,x)` | The unclamped ratio of the roofline time for x to the model latency of k at x | The model predicts that k achieves this fraction of the roofline for x. | A measured efficiency |
| `E[k,x]` | `u(k,x)` divided by the maximum `u` on the shortlist for x, where that maximum is positive | The ratio compares k with the best synthesized kernel at x under the same model. If the maximum `u` is 0, Kintsugi counts x separately as unservable. | The ratio to the true optimum or to shipped kernels |
| Best-member throughput loss | 1 minus the maximum of `E` over S | Kintsugi uses this loss to select the kernels of an MI library, to compute the online bound, and to find the minimum cover. The fallback selection of a MAC library evaluates the dispatched kernel instead. | The identity of the dispatched kernel |
| Throughput loss of the dispatched kernel | 1 minus `E` of the kernel that the runtime picks | The selection check uses the predicted throughput loss from both library selection and dispatch. | A slowdown on a GPU |
| Dispatch loss | Per size, the throughput loss of the dispatched kernel minus the best-member throughput loss | This is the additional throughput loss that the runtime's dispatch order causes at each size. | A difference of two worst cases or of two 95th percentiles |
| Unseen statistics | Throughput-loss statistics for the unseen sizes | These statistics summarize predicted losses on sampled sizes excluded from the kernel selection objective. Kintsugi uses them adaptively to decide whether to run another round. | An unbiased estimate or a bound on throughput loss for unsampled sizes |
| Worst-case throughput loss | The largest throughput loss that the worst-case search finds | This is a lower bound on the true worst throughput loss under the model. | An upper bound |
| `certified_ratio` | The value of the selected set divided by the online upper bound, where that bound is positive | On the fixed final matrix, S achieves at least this fraction of the best facility value that any set of the same size can reach. | A guarantee for the greedy sequence or for the dispatched kernel's throughput loss |
| `integer_kernels` of the minimum cover | The number of kernels in the cover that the integer program finds at the floor `c`, which is 0.95 (1 minus the worst-case throughput-loss limit of 0.05) | Once the solver proves optimality, no smaller set reaches `c` on the training sizes. Until then, `integer_kernels` is the incumbent count. | A target count |

## Statistical choices

Kintsugi uses geometric means to compute search fitness and aggregate GPU evaluation results. Ratios
multiply, so a 2x win and a 0.5x loss cancel.

Kintsugi proposes M, N, and K in log space, which gives every octave of an axis equal weight before
rounding, and draws the batch count from the [batch marginal](shape-sampling.md#batch-marginal).
The joint limits, duplicate removal, and boundary strata then change the
[sample](shape-sampling.md), so the accepted sizes are not exactly log-uniform.

A library used without tuning must perform well across the full range of sizes, so Kintsugi sets
throughput-loss thresholds of 0.05 for the worst case and 0.03 for the 95th percentile. It sets no
separate limit on the mean loss, because keeping the mean low costs little once a library meets
both tail limits. Both thresholds are policy choices and are not derived from data.

The training, unseen, and routing samples are disjoint but still biased. The unseen and routing
sizes never enter the kernel selection objective, but Kintsugi uses the routing sample to choose
the route and the number of bands of a MAC library. To decide when to stop, it checks the results
on the unseen sizes up to five times. The training sample grows with the failing sizes that the
rounds find.

## Guarantees

These guarantees apply to the sampled sizes under the scoring model.

- Every training size and every unseen size is either served by a selected kernel or reported as
  uncovered.
- If one or more kernels admit a size but none of them has a finite model score for it, Kintsugi
  counts that size under `missing_scores` and never counts it as uncovered.
- The selection check fails if any size is uncovered or if a served size has no score. The verdict
  lists every failure that the selection check detects.
- When the solver reports an optimal solution to the integer program, the cover has the minimum
  number of kernels needed to meet the floor. A successful solve of the linear program gives a lower
  bound on that minimum.
- With the final best-member matrix and base weights fixed, no kernel set of the same size as S has
  a facility value above the online bound.

## Limitations

- The `1 - 1/e` bound of greedy facility location requires a fixed objective. Kintsugi changes the
  weights between the selection steps, so the selected sequence has no approximation guarantee. Both
  the online bound and the minimum-cover bound remain valid for any set, because Kintsugi computes
  them on the fixed final matrix. The Saturate floor and the extra weight assigned to sizes in
  failing groups are heuristics. Kintsugi does not compute an exact solution to either the minimax
  or the CVaR problem for throughput loss.
- The results apply only to sampled sizes. The unseen statistics are not an independent test because
  Kintsugi uses them to decide when to stop. Kintsugi excludes the
  [final test sample](selection-check.md) from selection and scores it once.
- Both sides of each ratio come from the same model. You cannot use these ratios to compare
  selected kernels with shipped kernels or model predictions with GPU measurements.
- For a MAC library, Kintsugi predicts throughput loss with the advisor's roofline, which has not
  been validated against measurements.
- Kintsugi relies on TensileLite to validate the generated code and
  [does not check it for correctness on the CPU](limitations.md).

## Related pages

- [Selection](selection.md)
- [Selection check](selection-check.md)
- [Scoring](scoring.md)
- [Shape sampling](shape-sampling.md)
- [Limitations](limitations.md)
- [gfx1201 case study](case-study-gfx1201.md)
