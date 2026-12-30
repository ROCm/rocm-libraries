# Selection

In a zero-shot build, MAP-Elites shortlists legal kernels based on their scores. Kintsugi then uses
throughput loss to decide which shortlisted kernels go into the library. At each servable size,
throughput loss is the fractional drop from the highest predicted throughput on the shortlist. MI
kernels use the architecture's matrix instructions, while MAC kernels use vector multiply-accumulate
instructions. Kintsugi uses best-member throughput loss to select MI kernels and simulates runtime
dispatch to select MAC kernels. The library record summarizes throughput loss across sizes for the
selected set. For MI libraries, it also reports bounds on the best mean efficiency possible with the
same number of kernels and on the minimum number needed to reach the efficiency floor.

[`synth.py`](../../advisor/zeroshot/synth.py) implements the search and calls the selection
functions in [`select.py`](../../advisor/zeroshot/select.py). The search groups training sizes by
[regime](shape-sampling.md#regimes) and computes fitness from `u(k, x)`, the [utility](scoring.md)
of kernel `k` at size `x`.

Kintsugi checks each selection in rounds and repeats the selection when a round fails and no stop
condition applies. See [Selection check](selection-check.md) for the pass criteria, limits, and
assumptions about the request.

## MAP-Elites

MAP-Elites keeps the best kernels for each niche in an archive and mutates them. Each niche
corresponds to a regime, and a mask identifies the training sizes in that regime. The fitness of
kernel `k` in niche `R` is the geometric mean of its utility over the sizes in `R`.

```
fit(k, R) = exp( mean over x in R of log(max(u(k, x), 1e-6)) )
```

The geometric mean penalizes a kernel that is excellent on half the niche and useless on the rest.
The utility floor of 1e-6 keeps the logarithm finite, so a refused size contributes about -13.8 to
the sum of log utilities.

Classic MAP-Elites keeps one elite per niche, but Kintsugi keeps the top six so that selection has
alternatives within each regime. The cost model cannot distinguish kernels in the same
[model class](kernel-space.md#indistinguishable-kernels), so only one kernel per
class competes for a slot. If two kernels tie on fitness, the kernel that Kintsugi derives first
ranks higher. Each niche therefore keeps the six best kernels seen so far, regardless of how
candidates are grouped for ranking.

1. At the start of each generation, the search samples parents uniformly from the flattened archive
   slots. The probability of drawing a kernel is proportional to the number of niches in which it is
   an elite.
2. It [mutates the parents](starting-kernels.md#mutation) to produce 48 offspring.
3. It scores the legal offspring on all training sizes.
4. For each niche, it ranks the current elites and the legal offspring together and keeps the top
   six.

The default budget is 40 generations of 48 offspring. You can override both defaults from Python.
Each library record reports the values that its search used (see
[Shape sampling](shape-sampling.md#reproducibility)).

## Shortlist

Kintsugi selects library kernels from a shortlist that starts with the archived elites. For each
training size with a positive maximum utility, the shortlist also includes the best legal kernel for
that size, even if it falls outside the top six in every niche. The best shortlisted kernel at each
servable size is also the baseline for throughput loss.

If a round fails and no stop condition applies, Kintsugi reruns the search on the
[failing sizes that the round feeds back](selection-check.md#feedback). Each focused search runs for
`max(8, generations // 4)` generations (10 with the default budget). Its niches are named
`failing:<regime>`, and their masks cover only the sizes fed back in that round. Kintsugi merges the
focused elites into the shortlist.

## Efficiency and throughput loss

Let `F` be the shortlist and `b_x` the best utility of the shortlist at size `x`.

```
b_x     = max over j in F of u(j, x)
E[k, x] = u(k, x) / b_x          for a servable size, where b_x > 0
```

`E[k, x]` is the efficiency of kernel `k` at size `x`, and it is at most 1. The weights `w` are
uniform over the servable training sizes and sum to 1.

Kintsugi defines three losses for a selected set `S`.

| Loss | Definition |
|---|---|
| Best-member throughput loss | `r_best(x) = 1 - f_x(S)`, with `f_x(S) = max over k in S of E[k, x]` |
| Throughput loss of the dispatched kernel | `r_dispatch(x) = 1 - E[pick(S, x), x]`, where `pick` selects the kernel that the runtime would launch and `E` is 0 if no kernel in `S` admits `x` |
| Dispatch loss | `r_dispatch(x) - r_best(x)`, per size |

MI selection, the online bound, and the minimum cover use best-member throughput loss. To decide
whether a round passes and whether to stop, Kintsugi uses `r_dispatch(x)` from the
[dispatch replay](dispatch-replay.md). The record reports the additional throughput loss due to the
runtime's ranking as dispatch loss. Because dispatch loss is defined per size, compute its worst
value and its 95th percentile from the per-size differences `r_dispatch(x) - r_best(x)`. Subtracting
the corresponding statistics of the two losses can give a different result.

A size is unservable when `b_x` is 0, which means that no shortlisted kernel has positive utility
there. Kintsugi counts `uncovered` sizes and missing scores separately. A size is `uncovered` when
the predicates or the launch limits refuse every shortlisted kernel, so none is admitted and
launchable there. A score is missing when at least one shortlisted kernel is admitted and launchable
there, but the model gives none of those kernels a finite latency and therefore no finite score.
Unservable sizes have weight 0 and contribute nothing to the means or quantiles for the training and
unseen samples. The worst-case search assigns them a throughput loss of 1.

If `b_x` is positive but no kernel in `S` serves `x`, Kintsugi includes `x` in the statistics with a
throughput loss of 1.

The model lacks absolute calibration, so ratios of its predictions are more reliable than absolute
throughput estimates. Throughput loss uses the best shortlisted kernel under that model as its
baseline. It cannot tell you how a kernel compares with the hardware peak, shipped kernels, or the
true optimum. Kintsugi uses a limit on this relative loss to determine the kernel count.

For the final selection, the top-level `train_loss` reports best-member throughput loss for MI
libraries and routed throughput loss for MAC libraries. Kintsugi computes routed loss from the
runtime's pick or, when the library uses bands, from the kernel assigned to the band. In contrast,
`rounds[].train_loss` and the train fields of the selection check come from the dispatch replay.

## MI selection

Saturate first tries to bring every servable training size up to the efficiency floor. Refinement
then uses the loss limits for each regime and the gain in mean efficiency to decide whether to add
another kernel.

### Saturate algorithm

Kintsugi uses the Saturate algorithm of Krause et al. with an efficiency floor of
`c = 1 - worst_loss`, which is 0.95. At each iteration, Saturate adds the kernel with the largest
gain.

```
gain(k) = sum over x of w_x * ( min(max(E[k, x], f_x), c) - min(f_x, c) )
```

Saturate considers the floor met for all servable sizes once `sum over x of w_x * min(f_x, c)` is
within 1e-12 of `c * sum of w`. It stops at that point, or earlier if the best gain is at most
1e-15.

Saturate runs first because maximizing mean efficiency alone can leave an entire regime with high
throughput loss. It uses the 0.95 floor as a heuristic to limit tail risk without solving a minimax
problem.

### Refinement

Refinement starts with the kernels selected by Saturate and uses a greedy facility location
algorithm. Each iteration gives more weight to training sizes in failing regimes.

1. Reset the weights to their base values and compute throughput-loss statistics for each regime. A
   regime fails if its worst loss exceeds 0.05 + 1e-12 or its 95th percentile exceeds 0.03 + 1e-12.
2. Multiply the weights for sizes in failing regimes by `1 + boost`, then renormalize all weights.
   Kintsugi sets `boost` to 4, so the multiplier is 5. This reweighting resembles DRO methods that
   optimize for the worst-performing group.
3. Stop before adding a kernel if the best weighted gain is at most 1e-12, in which case no kernel
   improves any size. If all regimes pass, also stop when the best candidate's unweighted mean gain
   is below `min_gain`, which is 1e-3.
4. Otherwise, add the kernel with the largest weighted gain,
   `sum over x of w'_x * max(0, E[k, x] - f_x)`, where `w'` denotes the adjusted weights.

With a fixed best-member matrix and fixed nonnegative weights, each marginal gain is nonnegative and
cannot increase as `S` grows. These properties make the objective monotone and submodular and
justify the [online bound](#online-bound). Refinement changes the weights between iterations, so the
greedy guarantee for a fixed objective does not apply. At size `x`, the dispatch replay can also
pick a kernel whose efficiency is below the best-member efficiency `f_x(S)`.

The stopping conditions determine the kernel count without imposing a global cap.

## MAC selection

For M greater than 2, Origami rejects all MAC kernels, so the runtime launches the admitted kernel
with the highest tile intensity. When M is 1 or 2, Origami can predict a dot2 latency for a MAC
kernel, in which case the runtime uses that latency for ranking. Wherever the highest-ranked kernel
is admitted, adding lower-ranked kernels cannot change the
[runtime's choice](dispatch-replay.md#runtime-pick). Kintsugi therefore uses the scorer's
ranking to simulate dispatch for each candidate set.

### Fallback order

The first step grows a set `S` under the runtime's fallback order. For each candidate `k`, Kintsugi
simulates dispatch over the training sizes with `k` added to `S` and sets `f_x = E[pick(x), x]`. A
candidate becomes the new best if its mean `f` exceeds the best mean so far by more than 1e-4. After
evaluating all candidates, Kintsugi adds the winner to `S` or stops if none clears that threshold.

The simulation follows the runtime's fallback order exactly. It is slow because a shortlist `F` and
training set `X` require on the order of `|F|^2 * |X|` replays. Kintsugi can use
[helper processes](helper-processes.md) to evaluate the candidate sets in parallel. The fallback
step optimizes only mean efficiency, and MAC selection has no Saturate floor.

### Arithmetic-intensity bands

The second step tries to route sizes to kernels by the arithmetic intensity of the problem. The
predicates `AssertAIGreaterThanEqual` and `AssertAILessThanEqual` give each kernel one band of
intensity, and the bands cover the intensity axis without a gap. For a size strictly inside a band,
only the assigned kernel passes the band predicates. If that kernel fails another predicate or
exceeds a launch limit, the runtime has no kernel to launch for that size.

1. Sort the training sizes by arithmetic intensity and sample at most 160 candidate cut positions
   among the distinct intensity values.
2. For each band count up to 24, use dynamic programming to choose the partition and assign one
   kernel per band to maximize total efficiency. The dynamic program finds the exact maximum over
   the sampled cuts.
3. If the same kernel appears in multiple bands, adjust the assignment with a heuristic. The logged
   `train_mean` is the optimum before that adjustment.
4. A band count is eligible if its worst loss on the routing sizes is at most the fallback order's
   worst loss on those sizes plus 1e-9. Choose the smallest eligible count whose mean efficiency on
   the routing sizes is within `min_gain` of the best eligible mean.
5. Use bands only if the chosen partition's mean efficiency on the routing sizes exceeds the
   fallback mean by more than `min_gain`. Otherwise, keep the fallback order.

Each band edge is the geometric mean of two adjacent distinct training intensities, so no training
size falls on an edge. The first band has no lower bound and the last has no upper bound. Adjacent
bands both include their shared edge. At that exact intensity, both kernels pass the band
predicates, and the runtime uses its ranking to choose between them.

Kintsugi limits this routing method to 24 bands and imposes no global cap on the number of kernels.
It chooses the band count using only the routing sample, which is separate from the training and
unseen samples.

The runtime includes beta when computing arithmetic intensity, so a nonzero beta can move a size
near an edge into the adjacent band. The dispatch replays enforce the emitted library's band
predicates on the training, unseen, worst-case, and final test sizes. The routing sizes go through
neither replay. Instead, band selection routes them through each candidate partition and compares
the result with the unbanded fallback order. Because the best-member calculation ignores band
predicates, dispatch loss includes any throughput lost to band routing.

## Statistics

Kintsugi computes each statistic from the per-size throughput losses `r`, both overall and for each
regime. For these statistics, it [merges](shape-sampling.md#regime-statistics) batched regimes that
have fewer than 20 sizes in the sample.

| Statistic | Definition |
|---|---|
| `mean` | The mean of `r` |
| `p95` | `np.quantile(r, 0.95)`, with linear interpolation |
| `worst` | The largest `r` |
| `tail_mean_5pct` | The mean of the worst `ceil(0.05 * n)` losses |

`tail_mean_5pct` rounds the tail size up to a whole number of observations, so it can differ from
fractional CVaR. Kintsugi does not optimize CVaR directly. Saturate targets worst-case loss, while
refinement reweights failing regimes to reduce tail loss.

## Online bound

For MI libraries, Kintsugi uses the method of Minoux and Krause to compute an online upper bound on
mean best-member efficiency. The bound applies to every set with the same number of kernels as `S`.

```
F(S) = sum over x of w_x * f_x(S)
UB   = min over i of ( F(S_i) + sum of the top |S| marginal gains over S_i )
```

Kintsugi caps `UB` at 1, the sum of the weights. It evaluates the bound at about 12 prefixes
`S_i` of the final greedy sequence. For each prefix, the marginal gain of adding kernel `k` is
`sum over x of w_x * max(0, E[k, x] - f_x(S_i))`. These calculations use the base weights and the
fixed final best-member matrix.

For the selected set `S`, the record stores `F(S)` in `value` and `UB` in `upper_bound_same_size`.
Kintsugi records `value / UB` as `certified_ratio`. When `UB` is positive, the selected set achieves
at least that fraction of the best mean efficiency possible with the same number of kernels.
`certified_gap` is `max(0, UB - value)`, an upper bound on the additive shortfall. These bounds
apply only to best-member efficiency on the training sizes. They provide no guarantee for the
throughput loss of the dispatched kernel.

The `greedy_guarantee` field explains that no greedy guarantee applies to the final sequence. The
classic `1 - 1/e` result requires a fixed objective, but refinement changes the weights between
steps. The online bound remains valid for any set of the same size on the fixed matrix.

When `UB` reaches its cap of 1, `certified_ratio` reduces to `F(S)`, the mean best-member efficiency
of the selected set.

## Minimum cover

The MI library record includes a bound on the minimum number of kernels needed to reach the
efficiency floor for all eligible training sizes. Kintsugi computes the bound after selection, so it
cannot affect which kernels enter the library. On timeout, the solver may return a cover without
proving that it is the smallest, and Kintsugi records a lower bound with it where the solver has
one. The solver may also find no cover at all.

Kintsugi formulates the cover as a 0/1 program with a constraint for each training size at which at
least one shortlisted kernel reaches the floor. It solves the program with `scipy.optimize.milp`,
which uses HiGHS.

```
A[x, k] = 1 if E[k, x] >= c - 1e-12, else 0
minimize sum over k of y_k   subject to   A y >= 1,   y_k in {0, 1}
```

Only the integer solve has a time limit, which is 60 seconds. When the solver finds a cover,
`integer_kernels` is the best count found so far. That count is a proven minimum only when
`integer_status` is `optimal`. If the solver finds no cover within the limit, Kintsugi records
`integer_status` without a count.

When the solver supplies a dual bound, `integer_bound` is that bound and `integer_gap` is the
incumbent minus the bound. If the solver proves optimality without supplying a dual bound, Kintsugi
uses the proven objective value as the bound. Without either a dual bound or a proof of optimality,
Kintsugi records both fields as `null`, which means unknown.

When the LP solver proves optimality, `lp_lower_bound` contains the optimal value of the relaxation.
The corresponding lower bound on the number of kernels is
`lp_lower_bound_kernels = ceil(lp.fun - 1e-9)`. Otherwise, both fields are `null`.

When you [compare two frozen jobs](job-identity.md), Kintsugi lists libraries with solver timeouts
separately because their results depend on machine load.

## Related pages

- [Scoring](scoring.md)
- [Dispatch replay](dispatch-replay.md)
- [Selection check](selection-check.md)
- [Shape sampling](shape-sampling.md)
- [Starting kernels and mutation](starting-kernels.md)
- [Helper processes](helper-processes.md)
- [Statistics](statistics.md)
- [gfx1201 case study](case-study-gfx1201.md)
- [API reference](../api-reference.md)
