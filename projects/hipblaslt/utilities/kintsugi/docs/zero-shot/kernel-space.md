# Kernel space

The kernel space of a zero-shot search is the set of kernels that the search can reach for one
architecture, data type, and layout. Kintsugi classifies each TensileLite solution parameter as
searched, pinned, or excluded. It uses TensileLite and the assembler to determine which values the
target supports, then records the resulting search space for each library. The search begins with a
[grid of starting kernels](starting-kernels.md) and generates new candidates by mutation.

Kintsugi builds each library from a single kernel family, either MI (matrix instructions) or MAC
(vector multiply-accumulate).

[`genes.py`](../../advisor/zeroshot/genes.py) implements the search space, and
[`synth.py`](../../advisor/zeroshot/synth.py) creates a new instance for each synthesis. In records,
reports, and the docs, a [parameter set](overview.md) contains one kernel's values for the searched
parameters. The code calls each searched parameter a gene and the parameter set a genome.

## Parameter roles

In the planner package (`tensilelite.Kintsugi`),
[`catalog.py`](../../../../tensilelite/tensilelite/Kintsugi/space/catalog.py) builds the
parameter-space catalog. The catalog lists every solution parameter that the generator registers and
every key that TensileLite derives from `MatrixInstruction`. Kintsugi gives each catalog parameter
exactly one role. It raises `Unclassified` for any parameter without a role, so a test fails until
you classify each new parameter that TensileLite registers.

| Role | Meaning |
|---|---|
| searched parameter | Kintsugi sets this catalog parameter from a [value that the search varies](#searched-parameters). |
| pinned | The parameter keeps one value, and the classification records the reason. |
| excluded | The zero-shot search does not choose a value for this parameter. |

A parameter is pinned for one of the following reasons.

- Its registry value is automatic, and the generator resolves it from the kernel's other parameters.
- It belongs to one of the following families, which Kintsugi keeps at the generator's default.
  - Loop layout
  - Cache modifiers
  - LDS layout
  - Store path
  - Addressing
  - Dispatch mapping
  - Stream-K refinements
  - Size and stride predicates
  - Accumulation precision
- It belongs to a different request class. A plain GEMM search cannot select MX operands,
  structured-sparse inputs, or fused all-to-all GEMM.
- It needs a hardware capability. The tensor data mover requires `HasTDM`, and GL2 prefetch requires
  `HasGlobalPrefetch`. TensileLite rejects kernels that enable either feature without the required
  capability, so Kintsugi keeps both features off, as the generator does by default.
- Its pinned value differs from the catalog default. When
  [converting a parameter set](#conversion-to-kernel-parameters), Kintsugi pins `GlobalSplitU` to -1
  for kernels that do not use Stream-K and `ScheduleIterAlg` to 1 for MAC kernels.

The search excludes `ISA` because the architecture determines the target. A zero-shot search
synthesizes every kernel without reading kernel sources, so it never sets `CustomKernel`, the name
of a hand-written kernel. The search leaves the debugging switches alone, along with the switch that
bypasses the generator's validation. Kintsugi writes the arithmetic-intensity band predicates during
selection, so the search does not vary them. The search also excludes `MacroTile` and the output
keys that the generator writes from `MatrixInstruction`. `MacroTile` is a consistency check on the
tile dimensions derived from the searched parameters.

The following command prints the role of every catalog parameter with its reason. If you specify an
architecture and a data type, the command also lists the searched parameters available on that
target. With `--audit`, it also prints the [pin audit](#pin-audit).

```
python3 -m kintsugi.advisor.zeroshot.genes [--arch A --type L [--audit]]
```

## Searched parameters

A search varies the parameters of its kernel family (`mi` or `mac`) and the parameters marked
`both`. The Domain column lists explicit values or explains how Kintsugi derives them from
TensileLite's catalog. Run the command above with `--arch` and `--type` to list the values available
on your target. For domains with more than 64 values, the command prints the count and the first and
last values.

| Searched parameter | Family | TensileLite parameter | Domain | Move policy |
|---|---|---|---|---|
| `mi` | mi | `MatrixInstruction` shape | Shapes from TensileLite's tables for this data type, filtered by the [derivation, assembly, and ranking checks](#target-probe) | any other |
| `wt0`, `wt1` | mi | wave tile | Positive integers | catalog `wave_tile` |
| `wg` | mi | wave group | Wave grids with thread counts listed in the `WorkGroup` registry | catalog `wave_group` |
| `tt0`, `tt1` | mac | `ThreadTile` | Side lengths of the registered tiles | catalog `wave_tile` |
| `wg` | mac | `WorkGroup` thread grid | Grids in the registry | catalog `wave_group` |
| `lsu` | both | `WorkGroup[2]` (`LocalSplitU`) | Third entries of the registered work groups | adjacent |
| `du` | both | `DepthU` | Values listed explicitly in the registry | catalog `scale` |
| `pgr` | both | `PrefetchGlobalRead` | All registered values | adjacent |
| `lds1` | mi | `1LDSBuffer` | 0 or 1 | any other |
| `sk` | both | `StreamK` | 0, 3, 4, or 5 | any other |
| `grvw` | both | `GlobalReadVectorWidthA/B` | Any explicit width in the registry, plus 0 for `mi` only | adjacent |
| `vw` | mac | `VectorWidthA/B` | Values listed explicitly in the registry | adjacent |
| `gate` | mac | `AssertSizeGreaterThan` | 0, 1, 2, or 4 macro tiles per side | adjacent |
| `dtl` | both | `DirectToLds` | All registered values | any other |
| `dtva`, `dtvb` | both | `DirectToVgprA`, `DirectToVgprB` | off or on | any other |
| `swap` | both | `SourceSwap` | off or on | any other |
| `subtile` | both | `UseSubtileImpl` | off or on | any other |
| `tlds` | both | `TransposeLDS` | All registered values | any other |
| `ldstr` | both | `LDSTrInst` | off or on | any other |
| `dual` | both | `UseDualFMAC` | off or on | any other |

Because the catalog has no wave tile registry, the generator and the kernel writer determine the
wave tile limits for each kernel. On an MI kernel, a `grvw` of 0 leaves the read width to the
generator, which picks the widest legal one. For `tlds`, -1 is the automatic value.

The [move policy](starting-kernels.md#mutation) determines which values mutation can try next for a
parameter.

The following searched parameters are feature parameters, which enable a kernel feature or select a
variant of it.

- Stream-K mode (`sk`)
- Local split (`lsu`)
- Direct loads to LDS (`dtl`)
- Direct loads to VGPRs (`dtva` and `dtvb`)
- Source swap (`swap`)
- Subtile implementation (`subtile`)
- LDS transposition (`tlds`)
- LDS transpose-read instruction (`ldstr`)
- Dual issue (`dual`)

The [target probe](#target-probe) checks which values of each feature parameter TensileLite and the
assembler accept.

## Conversion to kernel parameters

An MI parameter set becomes one flat list of nine numbers,
`MatrixInstruction = [*shape, 1, wt0, wt1, wg0, wg1]`. The first four numbers specify the
instruction shape. If the parameter set omits it, Kintsugi uses the shape selected by the
[mode probe](legality.md). Kintsugi always sets the fifth number to 1, the block factor for every
shape in Origami's hardware profiles.

The Stream-K parameter `sk` selects how the kernel divides its work. For a data-parallel kernel
(`sk = 0`), Kintsugi sets `GlobalSplitU = -1` so the runtime chooses the split. For `sk = 3`,
`sk = 4`, or `sk = 5`, Kintsugi sets `StreamK` and omits `GlobalSplitU`. Mode 3 uses a static grid,
mode 4 uses a dynamic work queue, and mode 5 combines the two.

Kintsugi also sets `ScheduleIterAlg = 1` for MAC kernels because the generator rejects the default
for kernels without a matrix instruction.

For a MAC parameter set with `gate > 0`, Kintsugi adds a
[size predicate](starting-kernels.md#size-predicates-of-mac-kernels). With macro tile dimensions
`MT0 = tt0 * wg0` and `MT1 = tt1 * wg1`, the predicate is
`AssertSizeGreaterThan = {0: gate * MT0 - 1, 1: gate * MT1 - 1}`. The predicate admits the kernel
only when each side of the problem spans at least `gate` macro tiles.

Kintsugi pins `GlobalSplitU` to -1 for every kernel that is not Stream-K. The runtime chooses the
automatic split from the request's grid and the device's compute unit count, while a stored split
applies to every size that a kernel serves. Origami ignores the stored split when ranking kernels at
runtime, but the MAC roofline uses it and favors fixed splits above 32 at some sizes. Kintsugi keeps
the automatic split because no measurements support [the roofline's preference](#pin-audit).

## Legality

A candidate is legal when TensileLite derives it and TensileLite's kernel writer generates its code.
Kintsugi adds no rule of its own and does not pass candidates through the library loader. For each
feature value, the [target probe](#target-probe) checks whether the assembler accepts a kernel that
uses it.

Kintsugi varies the thread tile and the vector width independently for MAC kernels, so TensileLite
must reject any combination in which the thread tile is not a multiple of the vector width.
[Legality](legality.md) explains what such a kernel computes and what the oracle does without that
rule.

TensileLite's loader and logic check run only on the library that Kintsugi writes. Even when the
generator accepts a kernel, the loader can invalidate it or the logic check can reject the library.
Kintsugi relies on TensileLite to preserve the counts of transposed global loads and to reject
unregistered work groups.

- The loader derives each kernel again from the state stored in the library. On some targets,
  `DirectToVgprA` or `DirectToVgprB` produces a transposed global load. The loader must derive each
  transposed global load from its original count to avoid invalidating the kernel or swapping its
  two load counts.
- Because Kintsugi varies the wave group and `LocalSplitU` independently, it can produce a work
  group that the `WorkGroup` registry does not list. The generator must reject any derived work
  group that is missing from the registry. The logic check rejects a library if it contains a kernel
  with an unregistered work group.

If the loader invalidates a selected kernel, Kintsugi omits it from the library and lists it under
`withdrawn_by_loader` in the library record. The selection check then fails. If the logic check
rejects the library, Kintsugi records the outcome as `failed` and skips publication.
[Publishing](publishing.md) describes the loader and the logic check.

## Target probe

Each registry covers all architectures. After selecting a mode, Kintsugi runs the following checks
with TensileLite and the assembler to determine which values the target supports.

1. Kintsugi records one verdict for each matrix-instruction shape in TensileLite's tables except the
   shape selected by the mode probe. It checks in order whether TensileLite can derive a kernel with
   that shape, whether the assembler accepts the kernel, and whether Origami can rank it using the
   target's profile. If the profile has no latency entry for a legal shape, its kernels have no
   score, so Kintsugi records the shape as `unranked` and skips it. The scorer decides whether to
   rank such shapes.
2. Kintsugi samples the grid of starting kernels and keeps only the legal ones. It tries each
   feature value on eight of those kernels and includes the value in the search if the assembler
   accepts at least one kernel that retains it.
3. Some features require a deep loop or a wide tile, so if all eight attempts fail, Kintsugi retries
   the value on every legal kernel in the sample.
4. If the value still fails, Kintsugi retries it with the first accepted value of each other
   feature. It then tries the value on each alternative instruction shape and finally tests the
   feature and shape changes together. If a combination works, Kintsugi keeps the value and applies
   that combination to the starting kernels that request the value. For example, without persistent
   execution, TensileLite accepts the subtile implementation only when the split is 1. No
   data-parallel kernel in this search space has that split, so Kintsugi pairs the subtile
   implementation with a Stream-K mode. If the assembler rejects the resulting kernel for one
   instruction shape, Kintsugi uses another shape that the assembler accepts.
5. If every attempt fails, Kintsugi records that the target does not accept the value and includes
   one of four reasons from TensileLite. TensileLite rejects the value, silently drops it, derives
   the same kernel for the requested value and the default, or generates a kernel that the assembler
   rejects.
6. Kintsugi marks a value `fragile` when the assembler accepts some of its kernels and rejects
   others. It then assembles every later candidate that has a fragile value and rejects any
   candidate that fails to assemble.
7. When a requirement removes a parameter from the search, as a `StreamK` requirement does, Kintsugi
   skips probing that parameter and records only the required value in its domain. Requiring
   `UseDualFMAC` leaves the search unchanged, so Kintsugi probes `dual` as usual and records the
   required value alongside the probed domain.

Each verdict in `search_space` includes TensileLite's original message, so you can see why Kintsugi
skips a value on that target. Where a library has [helper processes](helper-processes.md), they
derive and assemble the candidates of the probe.

## Pin audit

A pin is a claim that no other value is worth searching, and the pin audit tests that claim against
the cost model. For each pinned parameter, the audit tries the other registry values on two legal
starting kernels. Across a range of training sizes, the audit scores the kernels that TensileLite
derives. For each value, it checks the conditions in table order and reports the verdict for the
first match.

| Verdict | Condition |
|---|---|
| `refused` | TensileLite derives neither kernel with the value. |
| `same kernel` | In every successful derivation, the new value produces the same kernel as the pinned value. |
| `blind` | TensileLite derives another kernel, and the model gives it exactly the pinned value's utility at every sampled size. |
| `never better` | The utilities differ, but the alternative does not improve utility by more than 0.1 percent at any sampled size. |
| `better somewhere` | At one or more sampled sizes, the alternative improves modeled utility by more than 0.1 percent over the pinned value. The pin excludes a kernel that the model ranks higher at those sizes. |

The command tests each value in a child process so the audit can report a sixth verdict, `crashed`,
and continue even if TensileLite crashes in native code. For parameters with more than eight
alternatives, such as `GlobalSplitU`, the audit samples eight values across the range. Its verdicts
describe the model's behavior on the sampled values and training sizes.

Kintsugi varies `TransposeLDS` and `LDSTrInst` because the audit shows that Origami reads both
settings and that they change its ranking. At some sizes, Origami prefers `TransposeLDS = 2` to the
automatic layout. On targets that support the LDS transpose-read instruction, Origami ranks it above
a plain read.

The audit also shows that the MAC roofline prefers a fixed `GlobalSplitU` above 32 at some sizes.
The roofline counts such a split as that many concurrent workgroups, while its automatic split stops
at 32. It also charges a single-tile launch for a compute unit's entire resident set, which makes
`MaxOccupancy = 1` look faster at small sizes. No measurements support either preference, so
Kintsugi keeps both parameters pinned.

One test checks the pinned parameters that the model reads for a data type with MI kernels. It fails
if one of those parameters gains a value that Origami ranks higher. The test for a data type with
MAC kernels fails if the roofline favors an alternative for any pinned parameter except
`GlobalSplitU` and `MaxOccupancy`.

## Cost-model coverage

A test checks that Kintsugi classifies every solution field that a cost model reads. It collects
those fields from the scorer binding (`shared/origami/edit_delta/bindings.cpp`), TensileLite's
`ExecutionPolicy.py`, and `scoring.runtime_fields`, which prepares solution fields for the scorer.
Each field must belong to one of these categories.

- Searched parameters
- Pinned parameters, each with a reason of its own
- Fields derived from searched or pinned parameters, such as the macro tile
- Bookkeeping fields that the scorer reads from a stored solution, such as the solution index

If the binding starts reading a new field, the test fails until you classify it.

The binding is part of [Origami's `edit_delta` scorer](scoring.md#origami-scorer). If the source tree
lacks `shared/origami/edit_delta`, the test that reads the binding is skipped.

## Indistinguishable kernels

Some searched parameters change the kernel without changing anything that the cost model reads.
Kernels form one class when their latency, admission, launch outcome, and utility agree at every
training size and they have the same macro tile, loop depth, and occupancy. Only the first kernel
that Kintsugi derives in each class enters the archive, the shortlist, and kernel selection, so the
other variants cannot affect the search.

Within each selected class, Kintsugi compares each kernel's feature settings with their preferred
values. The kernel with the fewest differences goes into the library. Kintsugi uses the training
sizes to choose that kernel and evaluates the final test sample afterward, so the sample cannot
affect the library.

Kintsugi prefers the generator's default for every feature parameter except `UseDualFMAC`.
TensileLite's registry describes dual issue as doubling the FMA issue rate, so Kintsugi requests
dual issue for every starting kernel on targets that support it. The generator honors that request
only for plain fp32 MAC kernels with even thread tiles on targets whose assemblers support the
dual-issue instruction.

Each library record reports the classes whose members differ in a searched parameter. No
measurements support the prior that Kintsugi uses to choose among indistinguishable kernels.

## Required kernel parameters

A build can [require a specific value](required-settings.md) for `StreamK` or `UseDualFMAC`. A
`StreamK` requirement fixes the value on every candidate, including during mutation.

Kintsugi sets the required `UseDualFMAC` value on every request without changing the search because
no cost model reads that parameter. A build that requires `UseDualFMAC = 0` therefore contains the
same kernels as a build without the requirement, except that none uses dual issue. A test compares
every selected parameter set between builds with and without this requirement.

Under either requirement, Kintsugi rejects a kernel at admission if TensileLite derives it without
the required value.

## Search-space record

Kintsugi stores each library's search space in `record_<layout>.json` under `search_space`, using
the schema `kintsugi.zero-shot-search-space/1`. For each searched parameter, the entry lists its
domain, move policy, and probe verdicts. Along with the catalog and generator fingerprints, Kintsugi
records two summaries.

- For each feature value, `usage` counts the kernels that request it and the kernels that have it
  after derivation. It reports both counts separately for legal and selected kernels. The counts
  differ where TensileLite drops a request or settles it to a different value.
- For each searched parameter, `blind` counts the classes of indistinguishable kernels whose members
  differ in that parameter.

For each library, the job summary lists the searched parameters and the feature usage among selected
kernels. Each kernel record lists its `features`.

A record can also use the key `genes` and the schema `kintsugi.zero-shot-genes/1` for the same
content. [`names.py`](../../advisor/zeroshot/names.py) maps those names to `search_space` and
`kintsugi.zero-shot-search-space/1`, respectively. The [API reference](../api-reference.md)
documents the functions of these modules.

## Related pages

- [Starting kernels and mutation](starting-kernels.md)
- [Legality](legality.md)
- [Scoring](scoring.md)
- [Selection](selection.md)
- [Required settings](required-settings.md)
- [Helper processes](helper-processes.md)
- [Zero-shot overview](overview.md)
