# Scoring

The kernel family determines which of two cost models a zero-shot build uses to predict latency at
a given problem size. MI kernels use the architecture's matrix instructions, and Kintsugi scores
them with the same Origami latency estimates that hipBLASLt uses for runtime ranking. MAC kernels
use vector multiply-accumulate instructions. Origami returns no latency for kernels without matrix
instructions when M exceeds 2, so Kintsugi scores MAC kernels with the advisor's roofline at every
size. The [mode probe](legality.md#mode) decides whether a problem type is scored by Origami or by
the roofline.

The build converts the selected model's latency estimate into a utility that all later stages use.
Every library uses Prediction dispatch, regardless of its kernel family.

Kintsugi calls [Origami's `edit_delta` scorer](#origami-scorer) through
[`scoring.py`](../../advisor/zeroshot/scoring.py) to estimate MI latency and
[replay the runtime's kernel selection](dispatch-replay.md).
[`models.py`](../../advisor/models.py) implements the roofline, the ideal time calculation, and the
runtime predicates. The [API reference](../api-reference.md) documents the functions of both
modules.

Kintsugi does not include the scorer, so build it from `shared/origami`. You can
[enumerate problem types without the scorer](#builds-without-the-scorer), but you need it to start
synthesis.

## Ideal time and utility

For each kernel `k`, Kintsugi compares the predicted latency with the ideal time for the same
problem size `x`. The batch count and the dimensions `M`, `N`, and `K` define `x`. The operand
element sizes `|a|`, `|b|`, and `|d|` are in bytes.

```
flops(x)    = 2 * M * N * K * batch
bytes(x)    = (M * K * |a| + K * N * |b| + M * N * |d|) * batch
ideal_us(x) = max(flops / peak, bytes / HBM) * 1e6 + launch_us
u(k, x)     = ideal_us(x) / L(k, x)
```

Here `peak` is the peak throughput of the type class, `HBM` is the memory bandwidth, and
`launch_us` is the launch time. `L(k, x)` is the latency that the model predicts for kernel `k` at
size `x`, in microseconds.

Utility `u` estimates the fraction of roofline performance that the kernel achieves at a given
problem size. It is 0 if the size fails a kernel predicate, the host cannot launch the kernel, or
the model returns no finite latency.

Raw utility is not clamped, so it can exceed 1 where the two models disagree. Kintsugi computes
[efficiency and throughput loss](selection.md#efficiency-and-throughput-loss) from utility. Only the
normalization against the shortlist keeps efficiency at or below 1.

## Origami scorer

The scorer is Origami's `origami-score` executable and the native module `_origami_edit_delta`.
Both are built from `shared/origami/edit_delta`, and [Getting started](../getting-started.md)
explains how. The build places them in the same directory. Kintsugi locates `origami-score` through
`KINTSUGI_SCORER` or on the search path. It looks for `_origami_edit_delta*.so` in the executable's
directory and loads the first match in filename order.

Besides latency estimates, the scorer returns Origami's ranking at each problem size and identifies
the first kernel that the runtime admits.

| Question | Answer |
|---|---|
| Which architectures does Origami recognize? Can it build a profile for the target architecture from this device record? | The architecture names and either the requested profile or the reason Origami cannot build it |
| What latency does Origami predict for this kernel and problem size on the specified profile? | The ranking status, the latency in microseconds or the reason it is unavailable, and whether the profile recognizes the kernel's matrix instruction |
| How does Origami rank the library's kernels for a given problem size? Which admitted kernel ranks first? | The kernel order returned by `origami::rank_configs` and the first admitted kernel at each size |
| Which kernels does the runtime reject at this size when uniform summation order is enabled? | One refusal clause per kernel and size, or a marker if the scorer cannot evaluate the clause |
| How does the scorer translate a kernel and its data types for Origami? | All fields of the Origami problem and config, plus the type table that maps TensileLite types to Origami types |
| Which matrix instructions does Origami's table list for the architecture? | The instruction shapes per data type, with their cycle counts |

Kintsugi passes each kernel to the scorer as a [loader record](#mi-latency) that matches the host
library's representation of the kernel. For other uses of the scorer, see its documentation or run
`origami-score --help`.

Kintsugi checks the module before using it. It rejects the module if the interface generation
(`RANK_PARITY`) is below the minimum in `scoring.py` or if the module lacks an entry point required
for ranking. Each check has a distinct error message that tells you to rebuild `origami-score`.

A probe checks whether the scorer can rank kernels for the target architecture. After building the
profile, it finds the first data type for which the profile lists a matrix instruction. For that
type, it ranks a one-wave kernel that uses the largest listed instruction. The probe succeeds only
if the scorer returns status `ok` and confirms that the profile recognizes the selected instruction.
It never compares rankings. If the probe fails, it reports one of the following reasons for the
target architecture.

- There is no scorer.
- The module is older than required.
- Origami does not recognize the architecture name.
- There is no device record.
- Origami cannot build a profile from the device record.
- The profile lists no instruction.

### Builds without the scorer

A build does not fall back to another model when the scorer is missing. The probe reports that the
scorer is unavailable and explains why without raising an exception.

Kintsugi checks for the scorer when it [enumerates problem types](problem-types.md) but continues
even if the scorer is missing. In that case, Kintsugi records the verdict `gap` (not buildable) for
every problem type with at least one kernel that assembles. It builds no library for such a type
and reports that `origami-score` cannot rank the type's kernels.

Synthesis cannot start without the scorer, even for MAC libraries whose utility comes from the
roofline. Kintsugi needs the scorer to build the profile, apply the selection filter, and reproduce
the runtime's pick.

After the freeze, the [kernel match](evaluation.md#kernel-match) replays the dispatch with the
same scorer and checks whether the replay selects the kernel that hipBLASLt launches on the device.
If the scorer is missing, Kintsugi reports that check as unavailable.

## Device profiles

Origami's factory builds the architecture's hardware table from a device record, and Kintsugi uses
that table as the device profile for ranking. Neither Kintsugi nor the scorer binding keeps a list
of architectures. The scorer gets the list from Origami and can build a profile for any listed
architecture from a device record.

The record kind (`properties` or `nominal`) determines which factory Origami uses to build the
profile and which status the job records.

A `properties` record contains the device properties that HIP and a hipBLASLt handle report, with
HIP's field names. Origami builds the profile with `hardware_t::get_hardware_for_properties`, the
same factory that hipBLASLt uses in `HipHardware.cpp`. The resulting profile matches the runtime's,
so the job records `device_profile.status = matches_runtime`.

A `nominal` record contains the compute-unit count, the capacities, the clock, and the summation
order. Origami uses `hardware_t::get_hardware_for_arch` to model the architecture without a device.
The job records `status = nominal` because the profile need not match the runtime's.

The scorer's reference records show the exact field names of both kinds. On RDNA, the processor
count in a `properties` record is the number of work-group processors. When HIP reports a physical
processor count, the record uses that value. The summation order in a record is the value that a
new hipBLASLt handle reports for the device. If the record includes the device memory,
[shape sampling](shape-sampling.md#device-memory) uses it to set the memory budget.

A device record distinguishes device variants by its compute-unit count, its XCD count (`numXccs`
in HIP), and its PCI chip ID. Origami selects its memory constants by the PCI chip ID on the
architectures where the runtime reads that ID.

The following conditions invalidate a device record. In each case, the error message identifies the
offending field.

- A count, a capacity, or the clock is missing, zero, negative, or out of range.
- The record has more XCDs than compute units.
- A `properties` record leaves out `numXccs` or `pciChipId`. Each must be present as a number, or as
  `null` where HIP reports none.
- A `properties` record lacks a PCI chip ID on an architecture where the runtime uses that ID to
  build its hardware profile. TensileLite's `supportsChipIdPredicate` identifies these
  architectures.

If you set `KINTSUGI_DEVICE_PROPERTIES`, point it to a JSON file with exactly one record for the
target architecture. The file can contain a single record, a list of records, or an object with a
`devices` list. If you leave the variable unset, the job uses the scorer module's built-in reference
records from `shared/origami/edit_delta/devices.json`.

The scorer has reference records for only some architectures. If it has both kinds of reference
record for the target architecture, the job uses the `properties` record for ranking. If the target
architecture has no reference record, the probe reports the missing record and names the
architecture. Kintsugi scores kernels for that architecture once you supply a record through
`KINTSUGI_DEVICE_PROPERTIES`. The [build runbook](runbook.md) shows how to supply the scorer and a
device record to a build.

The job stores the device record, its hash, the derived hardware, and the launch policy under
`provenance.scorer.probe.device_profile`. The driver passes the same record and policy to every
synthesis worker and to the dispatch replay. All rankings in a job therefore use the same profile,
even if later processes run in different environments. The profile's hash is also part of the
coverage cache key.

## Launch policy

When hipBLASLt ranks kernels, it passes the launch policy along with the problem. The binding and
the Python code use the same policy from the native profile, so they always agree on its values and
the installed package needs no separate data file.

The default for `uniform_summation_order` comes from the record's `uniformSummationOrder`. A new
handle enables uniform summation order unless the architecture name contains `gfx11`, `gfx120`, or
`gfx942`. A test checks every reference record against this rule, which comes from `handle.h` and
the `_rocblaslt_handle` constructor in `handle.cpp`.

`num_cus` defaults to 0, which selects all compute units and matches `sm_count_target` in
`handle.h`. `stream_k_scheduling_mode` also defaults to 0, as in `ContractionProblem.hpp`. The same
file defines `cuContentionUnknown`, which computes `contention_unknown` from the scheduling mode and
the compute-unit target. The flag is true in mode 2 when no target is set.

You can override the launch policy in Python, and the job records the effective policy. The binding
passes the summation-order flag to Origami's latency model, where it affects Stream-K grids. The
flag also determines which [selection filter](dispatch-replay.md#selection-filter) the runtime uses.

## Roofline constants

During synthesis, Kintsugi uses the roofline constants from the job's profile to compute both the
ideal time and the predicted MAC latency. To compute peak throughput for a type class, Kintsugi
assumes that every compute unit runs the class's fastest matrix instruction at the profile's clock
rate. Kintsugi and Origami's cycle model both use `mem3_perf_ratio * compute_clock_ghz` GB/s for
memory bandwidth. The LDS size comes from the device record.

For fp64 and complex double, Kintsugi uses the profile's fp64 peak if Origami lists an fp64 matrix
instruction. Otherwise, Kintsugi divides the fp32 peak by 32 and adds a note about that assumption
to the record. When Kintsugi computes peak throughput, it has no native mapping for complex types.
It assigns complex single to the fp32 class by element width and complex double to the fp64 class.
Treat scores for both types as exploratory.

The advisor uses its own nominal hardware table to rank kernels in shipped logic files, and the
roofline backend uses the same table outside zero-shot builds. For each row, a test compares the
compute-unit count with the reference record and the peak throughputs with Origami's instruction
table. For an architecture without a row, the advisor falls back to the profile.

## MI latency

The latency of an MI kernel is Origami's runtime ranking latency. To compute it, the binding builds
the config, checks the LDS, runs `gemm::compute_total_latency`, and converts cycles to microseconds.

The binding uses a loader record to reproduce the config that hipBLASLt builds in
`makeOrigamiConfig`. It reads the workspace and per-tile extra-iteration fields from the record and
accounts for the split along K when it computes the grid.

For a `properties` device record, the binding calls the same factory that hipBLASLt uses to build
its ranking profile from `hipDeviceProp_t`. With a `nominal` device record, the binding estimates
latency from a model of the architecture.

A loader record contains the kernel fields that the host library loads from a stored solution.
Kintsugi converts the solution to a size mapping with TensileLite and keeps the serialized field
names from `Serialization/ContractionSolution.hpp`. The derived values are therefore the same as
the host loader's, including the work-group mapping of a space-filling kernel. The record also
carries the solution's library index and the values that the loader takes from elsewhere in the
solution, such as the `perTileExtraIters` flag. A test checks the field names and the set of
required fields against that header and `makeOrigamiConfig`.

The search uses Origami's latency estimate only if the profile recognizes the kernel's matrix
instruction. Otherwise, Origami returns a placeholder cost and the search leaves the kernel
unscored.

## Scorer inputs

The binding uses TensileLite's type table, rocisa's `DataType`, which it includes at build time. For
each TensileLite type ID, it looks up the Origami type with the same name. This mapping covers the
4-bit and 6-bit floats, the integer types including int4, and the single- and double-precision
complex types. The binding splits each mixed 8-bit pair into the type of operand A and the type of
operand B.

If an operand's TensileLite type has no Origami type of the same name, the binding rejects the
operand and reports the type name. The MX scale types `E8` and `E5M3` have no match in Origami's
type table.

In a problem type, the binding checks every field whose key names a data type, even if ranking
ignores the field. The field's value must be a valid ID from TensileLite's type table, and in a
list field every element must be a valid ID. If the check fails, the binding rejects the value with
an error that begins with `unsupported data type:` and identifies the field.

To match the runtime in `PredictionLibrary.hpp`, the binding builds the Origami problem with the
same tensor types, layout, and problem size. It uses the MAC type of A as the instruction type
(`XFloat32` for TF32) and includes the MX block sizes and the launch policy in the problem.

The scorer can return all fields of the problem and the config used for ranking.
`tests/test_scorer_inputs.py` checks each field against the corresponding assignment in the runtime
source. It also converts every operand pair in TensileLite's GEMM type catalog in both orders. A
separate [cost-model coverage](kernel-space.md#cost-model-coverage) check accounts for every
solution field that a cost model reads.

## MX blocks

Origami's `a_mx_block_size` and `b_mx_block_size` specify how many elements share a scale in A and
B, respectively. For blocks specified as tiles, Kintsugi first applies TensileLite's
`normalizeMXBlockTile`. For each operand, it multiplies the block size along K (`MXBlockA` or
`MXBlockB`) by the free extent of the scale tile (`MXBlockFreeA` or `MXBlockFreeB`). An omitted
extent defaults to 1. The Prediction library computes the same sizes for its ranking problem in
`setOrigamiMXBlockSizes`, so the replay and the runtime rank the same problem.

`scoring.capability` always tests the current scorer build to determine whether each MX block size
changes predicted latency. At each of four problem sizes, it compares the predicted latency of the
probe kernel with and without the block. It reports whether each block affects the score and marks
the block as not modelled if none of the four comparisons shows a change in latency. `capability`
also reports the operand scale types and the scale layout as not modelled, because Origami's
problem has no fields for them. The [MX cases](mx-cases.md) use this probe.

The same function determines whether the requested operand pair can be scored on the target
architecture. It finds out by probing the scorer and returns the scorer's reason if the pair cannot
be scored. The analytical backend scores 4-bit and 6-bit operands, but Formocast rejects both widths
because it counts operand sizes in whole bytes.

## MAC scoring

For kernels without matrix instructions, the runtime passes a dot2 config to Origami. Origami's
`is_config_feasible` rejects dot2 configs when M exceeds 2, so Origami can return a dot2 latency
estimate only when M is 1 or 2. Kintsugi therefore computes MAC utility from the advisor's
roofline at every size. To reproduce the runtime ranking, the dispatch replay uses Origami's native
scores, including any dot2 score for M below 3.

In the roofline model, `vector_rate` is the fraction of peak throughput that a MAC kernel achieves
with FMAs.

```
fma_per_clock     = peak / (2 * CUs * clock)
lds_fma_per_clock = LDS_BYTES_PER_CLOCK * TT0 * TT1 / ((TT0 + TT1) * |a|)
vector_rate       = min(1, lds_fma_per_clock / fma_per_clock)
```

`TT0` and `TT1` are the sides of the thread tile. Computing `TT0 * TT1` FMAs for a thread tile
requires `TT0 + TT1` operand reads from the LDS, so LDS bandwidth limits small tiles. On RDNA, the
two compute units in a work-group processor share 128 bytes of LDS bandwidth per clock. The model
uses 64 bytes per clock per compute unit for `LDS_BYTES_PER_CLOCK`.

For a library built from MAC kernels, Kintsugi writes `not_ranked_by_origami` to the library record
and `ranked_by_origami: false` to the job row. `kintsugi_parse_request` lists the library's data
type under `data_types.not_ranked_by_origami`.

## Roofline latency

The roofline model estimates kernel latency at a given problem size in six steps. In the formulas,
`MT0` and `MT1` are the macro tile dimensions, and `DU` is the loop depth.

1. The tile count is `ceil(M / MT0) * ceil(N / MT1) * batch`.
2. LDS usage and the wave count determine residency. The model caps residency at 4 workgroups per
   compute unit and uses `min(1, waves * resident / 4)` for the busy fraction.
3. The time of one loop iteration is the larger of a compute term and an L2 operand term. The
   compute term is `2 * MT0 * MT1 * DU / (peak / CUs * busy * rate)`, where `rate` is 1 for an MI
   kernel and `vector_rate` for a MAC kernel.
4. The epilogue adds a store term and 600 clocks.
5. For a non-Stream-K kernel with automatic splitting, the model chooses the best split `s` from 1,
   2, 4, 8, 16, and 32 subject to `s <= max(1, ceil(K / DU))`. For a fixed split, it evaluates only
   the stored value. If `s` exceeds 1, the model adds one launch and the time to transfer
   `8 * M * N * batch * s` bytes of reduction traffic at the modeled memory bandwidth. A Stream-K
   kernel uses its own work division and a fix-up term.
6. With the compute time `C` and the memory time `T` in seconds, the result is
   `1e6 * (max(C, T) + 0.05 * min(C, T)) + launch_us`. The model assumes that 95 percent of the
   shorter phase overlaps the longer phase.

A split `s` fits a size when `s <= max(1, ceil(K / DU))`, so a split of 1 fits every size. When
K = 0, the loop count is 0, so only the epilogue rounds contribute to compute time. Because 1 is the
only split that fits at K = 0, the host launches the kernel unsplit for both automatic splitting and
a fixed split of 1.

At any K, including K = 0, a kernel whose fixed split does not fit the problem size has no roofline
latency estimate and a utility of 0.

The first-order roofline model has not been validated against measurements. Because it has no
per-tile latency floor, it overestimates performance for large tiles on small problems.
[Limitations](limitations.md) lists what the two cost models do not cover. For one build scored
with both models, the [gfx1201 case study](case-study-gfx1201.md) reports what the GPU evaluation
measured.

## Related pages

- [Dispatch replay](dispatch-replay.md)
- [Selection](selection.md)
- [Legality](legality.md)
- [Kernel space](kernel-space.md)
- [Problem types](problem-types.md)
- [MX cases](mx-cases.md)
- [Build runbook](runbook.md)
- [Evaluation after the freeze](evaluation.md)
- [Limitations](limitations.md)
- [gfx1201 case study](case-study-gfx1201.md)
- [API reference](../api-reference.md)
