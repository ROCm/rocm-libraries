# Limitations

Kintsugi can publish a zero-shot library even if the library fails its selection check. A passing
check does not establish that the generated code is correct. For measurements on gfx1201, see the
[case study](case-study-gfx1201.md).

## Publication and selection checks

- If a library's logic file passes TensileLite's logic check, Kintsugi publishes the library
  unless the loader rejects the file. The library's row shows `built` if the loader accepts the
  file and `written_not_loaded` if no loader is installed. Every selection check must pass for the
  job to receive the `checks_passed` verdict and reach the `succeeded` state
  ([Publishing](publishing.md)).
- Kintsugi computes the online bound and the bound of the minimum cover on the fixed best-member
  matrix, but it does not compute an approximation guarantee for the selected sequence
  ([Statistics](statistics.md)).
- The [selection check](selection-check.md) assumes packed storage, beta 0, C equal to D when beta
  is nonzero, a host-scalar alpha, and the default workspace. Its result applies only under these
  assumptions, but the MCP server does not refuse a request outside them. Use
  `outside_assumptions` in the advisor's models module to check your request.

## Sizes

- The selection check covers sampled sizes. Kintsugi samples packed GEMMs within the recorded
  limits on indices, strides, and operand memory, treating K = 0 as a separate stratum. A size can
  exceed a joint limit even when every dimension is in range. The workspace, extra buffers, and
  the available device memory can restrict a launch further. Check the recorded source of the
  memory budget before you apply a result to a different device
  ([Shape sampling](shape-sampling.md)).
- Only the fresh evaluation cases are independent of the build. During the build, the unseen sizes
  affect when the rounds stop, and the final test runs once after selection. Once the freeze is
  verified, Kintsugi samples the evaluation sizes using a seed derived from the architecture and
  the list of libraries. If any library lacks a record of its synthesis sizes, the job gets no
  evaluation sizes. At the end of the last search round, known failing sizes still exceed the
  limit, lack a kernel, or lack a model score. The evaluation uses these sizes for diagnostics and
  does not count them as independent cases ([Evaluation after the freeze](evaluation.md)).
- For an MX library, Kintsugi samples sizes on the library's lattice, with K in steps of the MX
  block. The selection check therefore does not cover K values that the kernels refuse.

### Size-domain floor

If every floor kernel of a library refuses a size, Kintsugi treats that size as having no kernel
and leaves it out of the size domain. The predicates of a floor kernel bound the leading sizes from
below and the 32-bit buffer offsets from above, so the excluded sizes can be small or large. To
compute the [floor](size-domain-floor.md), Kintsugi uses the kernels returned by the generator for
a standard set of requests and those already derived by the library's oracles. No kernel from
either source serves an excluded size.

Kintsugi asks for no kernel outside those two sources, so it skips candidates such as these.

- A tile whose depth is neither on nor below the starting kernels' lattice
- A kernel with a feature enabled
- A starting kernel that requires read widths that the search does not request
- Any MAC kernel beyond the 24 that Kintsugi probes during synthesis of an MI library

The selection check does not search for kernels that undercut the floor, but it fails if an oracle
later derives one or if one is written to the library.

If a size is served only by instruction shapes that Origami cannot rank, Kintsugi keeps it in the
domain and counts it as uncovered. The search can also discard an instruction shape after testing
a single probe kernel, even when the generator derives another kernel with that shape. The
affected sizes stay in the domain and count as uncovered.

### Launch grids above the work-item limit

If a nonpersistent kernel's launch grid exceeds the work-item limit, the runtime skips the kernel
when uniform summation order is on. With uniform summation order off (the default on gfx11xx,
gfx120x, and gfx942), the runtime selects that kernel and then refuses the launch.

The [dispatch replay](dispatch-replay.md) follows the runtime's rules for grids above the
work-item limit. If the replay selects a nonpersistent kernel with such a grid, it counts the
(kernel, size) pair but gives the selection no credit. These large batched sizes still fail unless
a persistent kernel is selected first.

If TensileLite selects a kernel that cannot launch, Kintsugi provides no workaround.

## Models

- Origami rejects all MAC kernels when M exceeds 2, so Kintsugi scores them with the advisor's
  roofline ([Scoring](scoring.md)). The MAC ranking is a forecast from that model, which has no
  per-tile latency floor and is not calibrated against measurements.
- Every architecture that Origami lists has a scorer profile once you supply its device record.
  The replay uses the profile's CU count and default summation order. Kintsugi needs recorded
  device properties to build the profile as the runtime does, since the values in a nominal record
  can differ from those the runtime reads.
- When uniform summation order is enabled (the default on gfx950, gfx1250, and gfx90a), the
  runtime resolves the Stream-K grid, reduction, and split at launch to decide whether to reject a
  kernel. The replay uses Origami's launch model to compute these values without calling the host
  library or seeing host overrides. It admits clustered Stream-K schedules and atomic
  accumulations with a split chosen by the host for each problem, but counts both as undecided.
- The dispatch replay models the predicates listed in [Selection check](selection-check.md). It
  does not model `TensorBytesLessThan`, `BufferAddressingLimitCheck`, or
  `GL2PrefetchSAddrOffsetLimitCheck`, which also read strides. If the replay and the runtime
  disagree, the kernel match reports a mismatch for that case.
- The dispatch replay passes the problem's MX block sizes to the scorer, as the runtime's
  Prediction library does when it ranks kernels. Since a block size can leave predicted latency
  unchanged, the scoring module ranks its probe kernel with and without each block and records
  whether the latency changes ([Scoring](scoring.md)). The scale type, the extent of the free
  block, and the scale layout have no cost in Origami. The runtime keeps Origami's order for
  problems with MX blocks because its learned re-rank does not accept them.
- For each type, Kintsugi either uses the entire default epilogue or omits it. It adds
  [required epilogue features](required-settings.md) only when the shipped evidence supports them
  and TensileLite allows them. The model ignores other fusions and omits the cost of both the
  default epilogue and the required features.

### Kernel features

Kintsugi has no measurements of kernel features, so it ranks them with the model alone
([Kernel space](kernel-space.md)).

- The model is insensitive to changes in Stream-K mode, `DirectToVgprA`, or dual-issue, so
  Kintsugi uses an explicit rule as a prior to choose these settings.
- A MAC library selects Stream-K kernels where the roofline prefers them. Use `--pin StreamK=0` to
  build data-parallel kernels only.
- The search has no execution-policy setting for a persistent data-parallel kernel.
- The read widths and the vector widths of A and B move together.
- If Origami cannot rank a legal instruction shape, Kintsugi records the shape but excludes it
  from the search.
- Feature and tile parameters share a single mutation budget of 40 generations with 48 offspring
  per generation.

## Coverage

- The toolchain affects coverage through the assembler's capabilities and the encoding of 8-bit
  floats. Kintsugi keys the optional [disk cache](coverage-cache.md) by the toolchain, generator,
  sources, and scorer. The in-process matrix has no such key. The cache key holds the assembler's
  probed capabilities and no hash of the assembler binary.
- A coverage probe tries at most 6 points per instruction and at most 96 MAC starting kernels.
- Kintsugi classifies every [form](request-forms.md), probes it separately for each layout, and
  counts it. A job builds only the forms you list in `variants`, so it builds none if you omit
  `variants`. Depending on the architecture, a job that builds all forms can need thousands of
  libraries.
- If a combination of classes is missing from the form list, you can still specify that
  combination in a label and synthesize it. A job neither probes nor plans that combination, and
  its coverage check fails if you list the combination in `variants`.
- For forms with converted inputs, the storage types determine the roofline peak.
- Coverage for an architecture remains incomplete as long as any form is unresolved. The form
  search tries one kernel per matrix instruction, then searches a grid using the type's own
  instruction. If no kernel assembles and the form is never rejected, Kintsugi records
  TensileLite's first message in the row. The message can describe a kernel writer crash, a
  rejection that mentions another target, or a parameter that the probe kernels leave unset. None
  of these proves that the form is unsupported.

Kintsugi does not launch kernels from form libraries. To check a form on a GPU, build a device
library from the job's logic files. Choose one request from the table row for the form's class and
submit it through the hipBLASLt API with the product's own client and options. Verify that the
runtime selects one of the library's solutions listed by UID in `freeze.json` and that the
client's own check passes.

| Class | Requests to launch |
|---|---|
| `scale` | Scalar and vector scales for A and B, scales for C and D, and requests with both sets of scales |
| `conversion` | One or both operands stored in a different type |
| `swizzle` | Each operand and layout for which the probe has a kernel |
| `amax` | A request with an `amaxD` pointer, for which the runtime needs a split of one |
| `grouped` | A grouped GEMM |
| `aux` | An AUX epilogue, with and without a bias |
| `gradient` | DGELU or DRELU with a bias gradient, BGRADA, and BGRADB |
| `a2a` | A fused A2A request between devices, in both directions |
| `peer` and the device-scalar alpha | The matching request, if the probe has a kernel |

### MX libraries

Kintsugi generates and checks MX libraries on the CPU only, and the launch stage of every case is
`not_run` ([MX cases](mx-cases.md)).

- By default, hipBLASLt routes some block-scaled requests to rocRoller even when a generated
  TensileLite library is available for them. A case with `conditional` backend routing reaches the
  generated TensileLite library only if you set `HIPBLASLT_USE_ROCROLLER=0`.
- For each MX case, the scoring evidence shows that the scorer receives the block sizes. That alone
  does not show that the scorer costs them, so the evidence also records for each block whether the
  latency changes with it.
- Some supported cases need a client other than `hipblaslt-bench`. The bench's argument checks
  refuse a block scale with an 8-bit output and a swizzled bf8 operand, and the bench does not
  swizzle an OCP fp8 operand.
- Origami has no instruction entry for some cases, and TensileLite's loader invalidates some
  kernels that its generator derived. Kintsugi reports both verdicts and builds nothing from such
  cases.
- On gfx950, TensileLite generates a 6-bit MX kernel only for a pair of 6-bit operands with
  pre-swizzled scales. Only handwritten kernels implement the 128x4 scale format, and Kintsugi
  neither supports nor generates those kernels.
- For each case, the kernel search stops at the first kernel that assembles, even if the loader
  then refuses it. For each combination of instruction, scale format, and kernel writer, Kintsugi
  tries at most seven probe kernels with up to 24 derivations each. The search can reach these
  limits with the case still undetermined.
- The tools that run after the freeze index libraries by type and layout. They skip MX libraries
  even though the freeze seals them.

## Correctness of generated code

Kintsugi treats configurations accepted by TensileLite as valid without testing the generated code
for correctness. A wrong result is a defect in TensileLite's code generation or validation, and the
fix belongs in TensileLite.

Kintsugi adds no rules or workarounds for generator defects. A zero-shot library can therefore
include a kernel that faults or returns a wrong result even though TensileLite accepts it.

One such defect affects kernels that read their operands through buffer offsets. The 32-bit step of
a buffer load is the product of the leading dimension, the split, `DepthU`, and the element size,
but `BufferLoadOffsetLimitCheck` bounds that step without the split. A caller-specified split can
raise the step to 2^32. The request still passes the check, but the kernel returns a wrong result.
The [GPU evaluation of the gfx1201 libraries](case-study-gfx1201-evaluation.md) describes the
request that exposed the defect.

TensileLite's loader can expose a generator defect during the build by invalidating a kernel that
the generator derived from the kernel parameters. In that case, Kintsugi withdraws the kernel from
the library ([Publishing](publishing.md)).

## Read guard and freeze

- A Python audit hook enforces the "no existing logic" constraint, and there is no sandbox. The
  only check on native code is a [review of the external trace](read-guard.md) that the operator
  must capture.
- The owner can make the read-only files writable again after the freeze, so verification relies
  on their hashes.
- A worker process that dies, for example from a native crash or an out-of-memory kill, leaves no
  file-read audit. The worker's library fails, and the missing audit causes Kintsugi to withdraw
  every library in the job ([Workers and the CPU budget](workers-and-budget.md)).

## Evaluation

- The MCP server plans the GPU steps and checks their results, but it cannot run them. Kintsugi
  does not validate the plan's flags unless it has the captured `--help` output from the bench you
  will run. The checks rely on the runner's result rows because they cannot observe the bench
  directly.
- The product launch command is not published, so the
  [default methodology](evaluation-methodology.md) is a reconstruction. The plan labels the
  instruction-cache flush, the timer, and the two constants of the iteration rule as inferred.
- Kintsugi cannot replay baseline dispatch because it has no CPU model for the baseline's library
  families. It reports the baseline kernel match as `unavailable` and therefore marks the results
  `checks_failed`. No job passes the acceptance check without a replay
  ([Evaluation after the freeze](evaluation.md)).
- Kintsugi cannot tell when a measurement ran. Save the receipt before you measure, because it is
  the only evidence that the plan was registered first. The owner of the job directory can rewrite
  everything in it, including the plan, its receipt, the result sets, and the results. You can
  detect a complete rewrite only if you keep both `plan_sha256` and `result_set_sha256` outside
  the job directory.
- Kintsugi reports row counts for a registered dataset but neither plans nor times any of its
  cases. The plan still uses only the evaluation sizes.
- All three kinds of acceptance criteria use paired timings for fresh cases. The check ignores
  other policy inputs, such as the number of regressions.
- For a [job merged from shares](merging-shares.md), Kintsugi has no external audit and cannot
  verify that a registered dataset was withheld.

### Run-time conditions

For each library, the plan includes timing cases for every planned
[run-time condition](run-time-conditions.md). If the catalog excludes a condition, Kintsugi records
the reason, and that condition requires no timing cases. The plan is diagnostic if the methodology
has no `conditions` entries.

- The default methodology uses the product dashboard's host alpha and padding values along with
  the bench's default workspace. These settings match the base request, so a plan made from the
  default methodology alone times no case with a different alpha, a padded layout, or a small
  workspace. To time such a case, override the corresponding setting.
- Kintsugi derives each case's request from the command and the bench's source code. From those
  inputs alone, you cannot verify which request the bench issues on the GPU. Set `request_capture`
  to include the request in each result.
- Each timing case exercises one condition. Kintsugi does not plan combinations such as a bias
  with an alpha vector, even though the `BiasSrcWhiteList` predicate checks both inputs together.
- The evaluation times requests with a device-scalar alpha or operand scaling only when the
  library header enables the corresponding feature. Default zero-shot libraries enable neither
  feature, so Kintsugi excludes both conditions for them.
- A library whose header requires a general batch needs its own timing command. The methodology
  cannot use the same command for general and strided batches, so the plan is diagnostic for that
  library.

## Related pages

- [Meaning and limits of each number in a record](statistics.md)
- [Design rules enforced by the code](design-decisions.md)
- [Scope of the acceptance check after the freeze](evaluation.md)
- [Limits of the file-read audit](read-guard.md)
- [Measurements on gfx1201](case-study-gfx1201.md)
