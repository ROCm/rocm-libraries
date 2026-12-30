# Dispatch replay

At run time, a Prediction library ranks its kernels with `origami::rank_configs` and selects the
first one that passes its selection filter. The host's launch guard can still prevent the selected
kernel from running. During a zero-shot build, Kintsugi replays this dispatch on the CPU to predict
which kernel hipBLASLt launches for a given library and problem size. The replay asks the
[scorer](scoring.md) for the runtime's ranking on the device profile, then applies the runtime's
selection filter and launch limits.

[`scoring.py`](../../advisor/zeroshot/scoring.py) applies the selection filter and picks the first
admitted kernel, while [`launch.py`](../../advisor/zeroshot/launch.py) checks the launch-grid
limits. Check the replay if a library record marks a size as uncovered or unserved, or if the device
launches a different kernel than the replay predicts.

The runtime can skip the best kernel in a library, because the ranking depends on how Origami breaks
ties and orders rejected kernels. For each size, the selection check therefore evaluates the library
using the kernel that the replay dispatches. During [selection](selection.md), Kintsugi simulates
the runtime's pick for every candidate set of MAC kernels. For MI kernels, it maximizes the
efficiency of the best kernel in the set and evaluates the dispatched kernel only during the
selection check.

## Selection filter

The Prediction library keeps a kernel for a problem when the kernel's problem predicates hold. Under
uniform summation order, it also requires that the kernel's task predicates hold and that the
runtime's `streamKDynamicQueueSupported` and `uniformSummationOrderSupported` both accept the
kernel. The replay applies the same three groups of conditions.

The runtime's additional check for device-scalar alpha always passes when alpha is a host scalar.
Synthesis assumes a host scalar, so the replay skips this check. If an evaluated case specifies a
device scalar for alpha, Kintsugi checks it against the library's alpha mode as one of the
[run-time conditions](run-time-conditions.md).

### Problem predicates

For each kernel, the replay checks the following size predicates with the shared implementation of
the runtime predicates in [`models.py`](../../advisor/models.py).

- `LeadingFree0SizesGreaterOrEqual`
- `LeadingFree1SizesGreaterOrEqual`
- `AssertSizeGreaterThan`
- `AssertAnySizeLessThan`
- Arithmetic-intensity band predicates
- Buffer-offset limits

### Task predicates

TensileLite attaches two task predicates, `WorkspaceCheck` and `LaunchLimits`, and the runtime
evaluates them only under uniform summation order.

`WorkspaceCheck` tests whether a split fits within the workspace limit. Under uniform summation
order, the runtime skips kernels that fail `WorkspaceCheck`. When uniform summation order is
disabled, the host selects a kernel even if its split exceeds the workspace limit. That kernel
cannot run at that size, so the replay counts the (kernel, size) pair separately and gives the
kernel no credit.

After applying the selection filter, the replay uses `LaunchLimits` to check the
[launch grid](#launch-grid).

### Refusals under uniform summation order

With uniform summation order enabled, the runtime performs additional checks during selection. The
scorer reports any resulting refusals for each (kernel, size) pair.

The host uses `StreamK::Dynamic::queueUnsupported` to verify that the device has the XCD count used
to generate the kernel's dynamic queue. A hybrid kernel uses a dynamic queue when the scheduling
mode requests one or when Origami's `select_hybrid_mode` chooses dynamic scheduling for a
compute-unit target.

For the following checks, the scorer needs only the kernel and the problem type.

- Atomic Stream-K
- `UseInitialStridesCD`
- Packed C indices
- `WaveSplitK`
- Atomic `GlobalAccumulation` under a fixed split
- MX scale format, block size, instruction depth, and scale granule

Other checks depend on the Stream-K grid, the reduction, or the split. The scorer computes these
values with Origami's launch model, `gemm::compute_context_launch`, and with the split primitives
that Origami and the host share.

If the loader record lacks a host value that a check needs, the check is undecided. The replay
still admits the size, and the job counts the check under `selection_undecided`. This happens for
clustered Stream-K schedules and for atomic accumulation when the host chooses the split per
problem, as it does with automatic splits and adaptive accumulation.

The replay excludes launch-only refusals and those specific to rocRoller or hand-written kernels
because they cannot occur during selection. It also excludes refusals due to stagger, which the
runtime sets to zero under uniform summation order. `scoring.py` lists these refusals with the
reason for excluding each. A test fails if a runtime refusal is missing from both the replay and the
list.

## Launch grid

The number of workgroups in a launch grows with the batch count and with the number of tiles along
M and N. TensileLite attaches the `LaunchLimits` task predicate to every kernel that is not
persistent. The predicate has two limits.

- `threads * ceil(M / tile0) * ceil(N / tile1) * batch` must not exceed `2^32 - 1` work items.
- A cluster launch has at most 65,535 clusters in y and in z.

The Prediction library evaluates task predicates only when uniform summation order is enabled. The
handle enables it by default unless the architecture name contains `gfx11`, `gfx120`, or `gfx942`.

| Uniform summation order | Kernel and size | Host behavior | Replay result |
|---|---|---|---|
| on | The kernel exceeds a limit. | The host skips the kernel. | The replay does not admit the kernel, and the size is uncovered if no admitted kernel remains. |
| on | A cluster kernel has an automatic split, and a split of one fits the cluster limit. | Whether the kernel exceeds the cluster limit depends on the split that the host chooses. | The replay does not admit the pair and counts it as `unresolved`. Any such pair fails the selection check. |
| off | The launch folds the grid into one dimension and exceeds the work-item limit, or a cluster grid exceeds the cluster limit. | The host selects the kernel, and the solution adapter's launch guard refuses the launch. | The replay gives the selection no credit. It counts the size as unserved by the set if any shortlisted kernel can launch there and as uncovered if none can. |
| off | The grid exceeds a limit, but neither condition in the preceding row applies. | The host selects the kernel. | The replay counts the pair without predicting whether the host can launch the kernel. |

If a cluster kernel with an automatic split produces too many clusters even with a split of one,
every split exceeds the limit. The host then skips the kernel when uniform summation order is
enabled and selects it when uniform summation order is disabled.

If the cluster count depends on the automatic split and a split of one fits, the replay needs the
host's split to check the cluster limit. With uniform summation order enabled, the replay counts the
pair as `unresolved`. Otherwise, the host selects the kernel and the replay omits the pair from its
counts.

Every kernel that the search builds folds its grid into one dimension, so the third row covers the
usual case when uniform summation order is disabled.

Kintsugi applies only the host's selection and launch checks. The
[selection check](selection-check.md) fails if a size is uncovered or unserved, or if any
(kernel, size) pair is `unresolved`. If a problem size requires a persistent kernel, the size keeps
failing the selection check until the search finds such a kernel. The
[MI starting kernels](starting-kernels.md#mi-starting-kernels) include persistent kernels for this
case.

Each library record contains the policy, its source, and the four counts under `host_launch`. Tests
check the limits, the list of task predicates, the launch guard, and the architecture default
against their TensileLite and hipBLASLt sources.

## Runtime pick

The replay constructs the library's kernels the same way the loader does. For each size,
`origami::rank_configs` ranks exactly those kernels, and the replay picks the first admitted kernel.
Kintsugi uses Origami's ranking without keeping a copy of it. Origami defines the non-temporal
siblings of each tile. It breaks ties by buffer use, tile intensity, the long dimension, and how
well the kernel's occupancy fits the profile's compute-unit count.

Consider a library with two copies of a 128 x 128 tile, one with occupancy 1 and the other with
occupancy 4. At M = N = 2,048, the replay picks the copy with occupancy 4 on a profile with 64
compute units and the copy with occupancy 1 on a profile with 256.

For every architecture listed in Origami, a test in `tests/test_profiles.py` verifies that the
replay picks the first admitted kernel in the scorer's ranking. The test uses libraries whose
kernels vary in occupancy, buffer loads, and non-temporal loads.

The replay also picks the first admitted kernel in a MAC library, where all kernels use vector
multiply-accumulate instructions and no matrix instructions. When M is above 2, Origami rejects
every MAC kernel but still orders the rejected kernels by tile intensity, so the runtime launches
the admitted kernel with the highest tile intensity. When M is 1 or 2 and Origami assigns a dot2
latency to a MAC kernel, it ranks the kernel by that latency. The replay uses the scorer's ranking
in both cases. The size predicates and arithmetic-intensity bands chosen during
[MAC selection](selection.md#mac-selection) affect the ranking.

## Limitations

The replay computes launch parameters with Origami's model and does not call the host library's
launch code. The model does not account for a debug override of the grid or for a per-call workspace
limit.

The replay always ranks kernels with Origami's analytical model, which the runtime uses by default.
If you configure the runtime to use one of Origami's learned models, for example through
`ORIGAMI_INFERENCE_MODE`, its ranking can differ from the replay's.

During synthesis, the replay receives only problem sizes, so it uses the
[request assumptions](selection-check.md#request-assumptions) for the remaining fields. If an
evaluated case specifies request fields such as beta, a leading dimension, or the workspace size in
bytes, the selection filter uses those values to evaluate the kernel's predicates. The same section
explains how Kintsugi interprets each supplied field.

For each timed case, the [kernel match](evaluation.md#kernel-match) compares the UID predicted
by the replay with the UID of the kernel that the device launches.

## Related pages

- [Scoring](scoring.md)
- [Selection](selection.md)
- [Selection check](selection-check.md)
- [Starting kernels and mutation](starting-kernels.md)
- [Evaluation after the freeze](evaluation.md)
- [Limitations](limitations.md)
- [API reference](../api-reference.md)
