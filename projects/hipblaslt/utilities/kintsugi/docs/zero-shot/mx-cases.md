# MX cases

An MX case is a class of hipBLASLt requests that use MX block scaling or have a 4-bit or 6-bit
input. Kintsugi implements MX support in [mx.py](../../advisor/zeroshot/mx.py). It evaluates each
case in stages for the target architecture and uses TensileLite to derive candidate kernels during
generation. A build produces one library for each supported case in its scope unless the request
excludes that case.

## Case definition

Each case requires a problem type with an MX matrix class on at least one input. Most candidate
labels qualify because they have an fp8, bf8, fp6, bf6, or fp4 input. For fp8 and bf8, Kintsugi
considers both the OCP and the FNUZ encodings. A case also specifies a layout and, for each operand,
a storage order and an optional block scale mode. For each label, `mx.dispositions` returns its
class or the reason it has none.

An architecture has about 180,000 cases, most of which the API refuses. Kintsugi derives the values
for every axis from TensileLite or hipBLASLt without relying on handwritten lists.

| Axis | Source |
|---|---|
| Operand types and encodings | `_MX_ALL` in TensileLite's `SolutionStructs/Validators/MXScaleFormat.py`, combined with the typed-GEMM table |
| Scale type and block size | Mappings of `hipblasLtMatmulMatrixScale_t` in `rocblaslt_auxiliary.cpp` and `tensile_host.cpp` |
| Kernel scale layout required by the mode | `mx_scale_format.hpp` |
| Kernel scale format | `ValidParameters["MXScaleFormat"]` in TensileLite |
| Storage order of an operand | `hipblasLtOrder_t` and `isValidOrderForDatatype` |
| Free block | `mx_scale_setup.hpp` |
| Layout | The layouts NN, NT, TN, and TT of the problem type |

In `rocblaslt_auxiliary.cpp`, separate switches map the scale modes for A and B. If a mode attaches
no MX scale, Kintsugi records the reason. The other modes attach E8 scales with a block size of 16,
32, or 128 and E4M3 or E5M3 scales with a block size of 16 or 32. Each of these modes requires the
kernel to read packed scales, scales pre-swizzled in 32x8 tiles, or scales pre-swizzled in 128x4
tiles.

An operand can use column, swizzled, or tiled storage. For 6-bit operands, tiled storage is the
swizzled order. hipBLASLt never passes a free block, so the free block is always 1 and a request
cannot have a 2D scale tile.

Kintsugi reads the generator's axes from TensileLite at run time. The API tables come from a copy in
`mx_api.json`, because the server can run without the hipBLASLt sources. To enumerate the cases,
Kintsugi uses the copy's type map, storage orders, and scale modes for A and B. The copy also
contains the bench client's argument checks. Its routing rule and fp8 encoding check each list the
architectures they apply to, so `mx.py` contains no hard-coded architecture names. A test runs
`mx.api_tables` on a source tree and fails if the resulting tables differ from `mx_api.json`.

The tests also fail in the following cases.

- A public scale mode, a kernel scale format, or a tuple of the typed-GEMM table has no
  classification.
- Kintsugi cannot read an enumerator.
- The switches for A and B map the same MX mode differently.
- A line that `mx.py` quotes from the generator moves.

If no MX label matches a type filter, Kintsugi reports an error instead of returning an empty
result.

Without block scaling, a request counts as an MX case only if it has a 4-bit or 6-bit input. For all
other input types, Kintsugi handles the request under the base type or its swizzled form.

## Verdict stages

Every case gets one verdict per stage, and each stage keeps its own evidence.

| Stage | Pass condition | Evidence |
|---|---|---|
| API and backend routing | hipBLASLt accepts the request and routes it to a TensileLite library. | The validator responsible for a rejection |
| Generation | TensileLite derives a kernel whose scale format supports the requested modes. | Each kernel that Kintsugi tries, the generator's message for each attempt, and the classified root cause with its source line |
| Assembly | The ROCm assembler accepts the kernel. | The assembler diagnostic |
| Scoring | The scorer build ranks the kernel and reports the requested MX block sizes as model inputs. Synthesis starts from that kernel. | The probe results, the scorer's report, and the latency with and without the MX blocks |
| Loader | TensileLite's loader accepts a library that contains a single kernel for this case. | The loader report |
| Publication | The artifact check confirms that the library file matches the case. | The reason reported by the artifact check |
| Launch | On a GPU, the request launches a solution whose UID is in the job's frozen library for this case. A build never runs this stage. | The request, the backend setting, and either the `hipblaslt-bench` arguments or the argument check that prevents `hipblaslt-bench` from making the request |

A case can be `served` without a GPU launch, because only the CPU stages need to pass.

| Verdict | Condition |
|---|---|
| `served` | Every CPU stage passes. |
| `gap` | A kernel assembles, but scoring, the loader, or the artifact check fails. The reason lists each failing stage. |
| `excluded` | The API, a capability rule, the generator, or the assembler rules the case out, and the stage records the evidence. |
| `inconclusive` | Kintsugi finds no kernel and cannot determine why. |
| `error` | A tool or a stage probe fails. |

An unevaluated stage never counts as a pass. Kintsugi neither keeps nor caches a verdict that
contains an error. The verdicts `gap`, `inconclusive`, and `error` fail the problem-type coverage
check, as they do for a base type.

### API and backend routing

The first stage returns `pass` when hipBLASLt routes the request to a TensileLite library by default
and `conditional` when that route requires `HIPBLASLT_USE_ROCROLLER=0`. If hipBLASLt rejects the
request, the stage records which of the following validators is responsible.

- `validateMatmulSwizzleArgs`
- `validateFp6Tile128x4Args`
- `rocblaslt_epilogue_valid_args` for different scale modes on A and B
- `validateFp8InputEncoding` for a FNUZ fp8 input with an E8/32 scale

For an accepted request, Kintsugi determines the backend from the copy of hipBLASLt's routing rule
in `mx_api.json`. If either operand uses E8/32 scales that are packed or pre-swizzled in 32x8 tiles,
hipBLASLt routes the request to rocRoller by default and bypasses the TensileLite library.

The routing table lists the architectures that never use rocRoller. On those architectures,
hipBLASLt routes accepted requests with these E8/32 scales to TensileLite. On the other
architectures, hipBLASLt still routes a request to TensileLite when both operands have E8/32 scales
pre-swizzled in 32x8 tiles and the inputs are both fp4 or both OCP e4m3 fp8.

All other accepted requests with either of these E8/32 layouts are `conditional`, because hipBLASLt
uses a TensileLite library for them only with `HIPBLASLT_USE_ROCROLLER=0`. The launch stage records
that setting. If the routing table lists no block-scaled rocRoller kernel for the architecture, the
routing stage notes that in its explanation of the verdict. Kintsugi marks a rejected request
`excluded` before it checks the routing.

On the architectures listed for `validateFp8InputEncoding`, the host rejects a FNUZ fp8 input if
either operand uses packed E8/32 scales or E8/32 scales pre-swizzled in 32x8 tiles. Because the
check returns `rocblaslt_status_not_supported` with either backend, the case is `excluded` at this
stage instead of `conditional`. `mx_api.json` records the input types, the architecture names, and
the status of the check. On other architectures, or when neither operand uses one of these E8/32
layouts, the check does not reject the request. If the target uses OCP for fp8 arithmetic, Kintsugi
still excludes the FNUZ input during generation.

### Launch stage

During a build, Kintsugi skips the GPU launch but records the request and the backend setting for
every case whose kernel assembles. If `hipblaslt-bench` can make the request, the stage also records
the command, as in this example.

```
hipblaslt-bench -m 1024 -n 1024 -k 1024 --transA T --transB N --a_type f8_r --b_type f8_r --c_type bf16_r --d_type bf16_r --compute_type f32_r --scaleA 1001 --scaleB 1001
```

Otherwise, the stage records which argument check prevents `hipblaslt-bench` from making the
request. The bench rejects block scaling with an 8-bit output, block scaling on a FNUZ input, and a
swizzled bf8 operand. It accepts a request to swizzle an OCP fp8 operand but leaves the operand
unswizzled (`isSwizzleSupported`). These requests require a client that sets the matmul attributes
itself.

To verify a launch on a GPU, put the job's frozen library for this case in the device library. Run
the request with the timing options from the job's evaluation plan, and check that the UID of the
launched solution is in the frozen library.

## Kernel search

In the generation stage, Kintsugi searches for a kernel and does not copy the configuration of a
known kernel. For each scale format compatible with the requested modes, it tries every matrix
instruction in the tables with TensileLite's main writer, its subtile writer, and the TDM load path.
It derives up to seven probe kernels per combination of format, instruction, and writer.

When a generator or assembler diagnostic matches a rule, Kintsugi tries each way to satisfy the
requirement by changing one parameter at a time. The search allows up to 24 derivations per probe
kernel. Changing a parameter for A cannot satisfy a requirement for B. Kintsugi records every
attempt as stage evidence.

The rules are in `mx.RULES`, and each one quotes the generator.

- The `subtile` rule sets `UseSubtileImpl` for "MX requires UseSubtileImpl".
- The `no-split` rule sets `GlobalSplitU=1` for "UseSubtileImpl=1 without persistence requires
  GlobalSplitU=1".
- The `tdm` rule sets `TDMInst=3` for "MXScaleFormat=InMemorySwizzle requires MXLoadInst=TDM".

When the generator reports "Tensor A swizzling requires DirectToVgprA", the `swizzle` rule can set
`DirectToVgprA/B` for the affected operand. Because the subtile writer and the TDM read swizzled
operands directly, the rule can also set `UseSubtileImpl` or `TDMInst=3`. The `subtile-instruction`
rule sets `UseSubtileImpl` when the assembler rejects the unscaled 4-bit MFMA, because the subtile
writer selects the scaled instruction.

The `lds-transpose` rule enables `LDSTrInst` when the generator reports "TileMajorA with TDM
requires LDSTrInst=True". For "FP4 requires LDSTrInst == True", `narrow-lds-transpose` enables the
same parameter. When an `LDSTrInst` or TDM diagnostic names a parameter, Kintsugi applies the
corresponding rule.

- The `lds-buffer` rule sets `1LDSBuffer=1`.
- The `pointer-swap` rule sets `ExpandPointerSwap=False`.
- The `lds-pad` rule sets `LdsPadA/B=0`.

The `scale-read-width`, `read-width`, `local-read-width`, and `transposed-read-width` rules take the
width from the diagnostic. Depending on the rule, Kintsugi sets `VectorWidthA/B`,
`GlobalReadVectorWidthA/B`, or `LocalReadVectorWidth` to that width.

If a refusal applies to every kernel that a writer can produce, Kintsugi closes the writer and stops
trying its kernels. `mx.REFUSALS` pins each such refusal to its source line. These refusals come
from generator rules, limits of the kernel writer, formats that only a handwritten custom kernel
implements, and the instruction tables.

Kintsugi also closes a writer if two probe kernels fail in the same way. Either the assembler
rejects the instruction in both probes, or the generator repeats the same requirement after every
parameter that satisfies it has been set.

If the search finds no kernel and neither condition closes the writer, the search remains open and
the verdict is `inconclusive`. This includes a search that reaches the derivation limit.

## Requirements and root causes

Kintsugi can satisfy some generator requirements by changing a parameter. It records a refusal as a
root cause only when the refusal closes the writer under the conditions in
[Kernel search](#kernel-search).

For example, when the generator reports "MX requires UseSubtileImpl", Kintsugi sets `UseSubtileImpl`
and derives the kernel again. If the retry fails without closing the writer, the search stays open
and the case is `inconclusive`.

If `_selectF8F6F4InstType` in TensileLite's `Components/Subtile/Kernel.py` does not list the pair of
operand types, the subtile writer reports "Unsupported data types for MFMA instruction". Kintsugi
records that diagnostic as the root cause.

If only handwritten kernels implement the scale format that a case requires, TensileLite cannot
generate a kernel for the case. For the 128x4 format, the validator in TensileLite's
`SolutionStructs/Validators/MXScaleFormat.py` reports "MXScaleFormat=HostPreSwizzle128x4 is only
implemented by handwritten custom kernels", which Kintsugi records as the root cause.

"Invalid MFMA configuration" means that the MFMA tables lack the requested shape. Kintsugi treats it
as the root cause only if the tables list no shape at all for the input pair.

Packed scales require a `NoSwizzle` or `InMemorySwizzle` kernel. If the generator rejects both
formats, it cannot produce a kernel for the case. On gfx950, the generator rejects `NoSwizzle` with
"NoSwizzle is not implemented for UseSubtileImpl=1" and `InMemorySwizzle` with "This arch does not
support TDM". These rejections leave only pre-swizzled scales for 8-bit MX on gfx950. The generator
also reports "No TLU=1 subtile geometry for dtype F8", which limits 8-bit MX there to TN.

## Plain 4-bit and 6-bit inputs

hipBLASLt accepts 4-bit and 6-bit inputs without block scaling. The type map includes both, and the
scale-mode switch leaves the MX block at 0 when no block scale is specified. Only the batch-offset
check uses the narrow-type predicate. A test verifies that no validator requires a block scale mode
for either input type.

When Kintsugi enumerates the [problem types](problem-types.md), it sends the labels with these
inputs to the MX probe and reads their verdicts from `mx.base_probe`. The probe identifies a root
cause for each label whose verdict would otherwise be undetermined.

For plain 4-bit inputs, the main writer emits an unscaled MFMA instruction such as
`v_mfma_f32_16x16x128_f4`. When the assembler rejects it, the `subtile-instruction` rule sets
`UseSubtileImpl` so that the subtile writer selects the scaled instruction.

## Scoring evidence

A latency value alone cannot establish that the [scorer](scoring.md) ranked the MX kernel. For a
case to pass scoring, the scorer build must list the requested MX block sizes among the model inputs
in `scoring.capability(arch, problem_type)["mx"]["ranking_inputs"]`. Kintsugi marks the case as not
buildable if the scorer build omits the report or reports other block sizes. The scoring evidence
then includes both latencies that `rank_latency` returns, one with the blocks and one without them.

Kintsugi also keeps the `read_by_the_score` and `not_modelled` entries of the scorer's report as
evidence. `read_by_the_score` records whether each block affects the latency. The model assigns no
cost to the scale types or the scale layout, so `not_modelled` lists both. If a block in
`ranking_inputs` has no effect on the latency, `not_modelled` also lists it. The verdict changes
automatically when the scorer build changes.

## Building a library for a case

Each supported case has a plan that records its problem fields, its matrix instruction, and the
probe kernel that passed. The plan pins parameters according to the kernel scale format and the
rules applied during the search.

The plan also records the size lattice that the kernels of the case assert. Kintsugi derives that
lattice from `AssertSummationElementMultiple` and the multiples of the free dimensions. For E8/32, K
advances in steps of 32.

`Synthesis(..., mx=plan)` runs the usual synthesis with four changes. Kintsugi adds the MX fields to
the problem type and sets the pinned parameters on every candidate.
[Mode selection](legality.md#mode) starts with the probe kernel in the plan. Kintsugi moves every
sampled size onto the lattice and drops any duplicate that results, so the size sets stay disjoint.

Kintsugi builds one library for each supported MX case in scope unless the [request](requests.md)
excludes it. If the request restricts the MX cases, `scope.mx_cases` lists the cases to build under
`required` and the cases to omit under `excluded`. Each row of the job's `mx_libraries` identifies a
library and its case.

For types with a 4-bit or 6-bit input, the build process takes the base library plan from its own
staged verdict for the type and layout. If the process probed the types itself, it already has the
stage results. It probes a pair only when those results are missing.

If the verdict is anything other than `served`, for example because a probe fails, the build raises
`CoverageError` before synthesis. The error identifies the type and layout and explains why the case
is not `served`. Taking the plan from the staged verdict ensures that the build applies the same
rules that established support for the pair.

Once a kernel assembles, `mx.plan(arch, case, scored=False)` returns a plan even if the case has not
passed scoring. You can use that plan to build the library.

## Artifact check

The artifact check of an MX library covers the header and then every solution.

`mx.artifact_problem` constructs a form label from the problem type and the `MXBlockA/B`,
`DataTypeMXSA/B`, and `SwizzleTensorA/B` values of the case. It uses that label for the standard
[header check](coverage-check.md). The header passes only if every key, as TensileLite reads it,
matches the problem type that the label specifies.

For each solution, Kintsugi then resolves `MXScaleFormat` against `DefaultSolution` and checks that
the format supports the requested scale modes. The header cannot distinguish a kernel with packed
scales from one with pre-swizzled scales, and the runtime drops a kernel with an incompatible
format.

The artifact check accepts
[required scaling](required-settings.md#attached-scaling-and-scaled-forms) on MX libraries under the
same conditions as on base libraries. The same check ensures that a base library has neither an MX
block nor a swizzled operand.

## MX cases and forms

As the registered owner of the delegated MX keys, `mx.py` returns no forms to the generic form
probe. That probe covers the [forms of the keys that are not delegated](request-forms.md). MX cases
already have staged verdicts and libraries of their own, so the generic probe skips them and omits
its own MX row with a fixed kernel.

A request with an unscaled, swizzled operand of a 4-bit or 6-bit type counts as both an MX case and
a `swizzle` form in [Request forms](request-forms.md).

## MX cases in the coverage report

The `mx` section of the coverage report lists the case counts and the supported cases. It reports
each failing case individually and groups the exclusions by reason, with examples.

If any MX case fails, `architecture_complete` cannot be true. To pass the
[coverage check](coverage-check.md), a job needs a library for every supported MX case in scope
unless the request excludes it. The report lists scope exclusions under `excluded_by_scope`.

If the caller supplies no MX cases, Kintsugi probes them when it generates the report. As a result,
it runs the same coverage check regardless of how the caller supplies the base type rows.

## Probe processes and the read guard

Each spawned probe process uses the same denied and allowed roots as the caller's read guard.
Kintsugi adds the accesses and violations of each process to that guard, so the session's file-read
audit includes them. If a process violates the guard, Kintsugi stops enumerating cases.

## Command line

```
python3 -m kintsugi.advisor.zeroshot.mx --arch ARCH [--type LABEL]... [--case ID] [--output report.json] [--workers N]
                                        [--coverage-cache DIR]
python3 -m kintsugi.advisor.zeroshot.mx --api-tables HIPBLASLT_DIR
```

With `--case`, the command prints the full verdict for one case, including every attempt. Use
`--api-tables` to print the content of `mx_api.json` as derived from a hipBLASLt source tree. As in
the coverage command, `--coverage-cache` sets the directory of the coverage cache.

The [coverage cache](coverage-cache.md) stores MX case rows by label. If more than two labels still
need probing and the worker count is above 1, Kintsugi probes them in spawned processes. Use
`--workers N` to override `KINTSUGI_MX_WORKERS`. If neither is set, Kintsugi uses a third of the
CPUs.

The [MCP tool](mcp-tools.md) `kintsugi_mx_support` calls the same functions as the command and
returns either the full report or the verdict of a single case. It has no worker-count argument.

### Report exit codes

| Exit code | Meaning |
|---|---|
| 0 | No listed case fails. |
| 1 | A listed case is not buildable, is undetermined, or has a check error. |
| 2 | The probe cannot run, or the specified type or case is unknown. |

With `--case`, read the printed verdict to see whether the case is supported, because the command
exits with 0 for every verdict. It still exits with 2 if the probe cannot run or the case ID is
unknown.

## Related pages

- [Problem types](problem-types.md)
- [Request forms](request-forms.md)
- [Coverage check](coverage-check.md)
- [Coverage cache](coverage-cache.md)
- [Scoring](scoring.md)
- [Legality](legality.md)
