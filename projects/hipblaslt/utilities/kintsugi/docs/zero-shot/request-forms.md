# Request forms

A base problem type fixes the data types and the layout. A form is the set of fields that a request
adds to its base type. For example, a form can request the largest absolute value as an output or
specify a storage type that differs from the type that the kernel computes with. On the command line
and in the MCP tools, a form is called a variant. [axes.py](../../advisor/zeroshot/axes.py)
generates the forms, and [coverage.py](../../advisor/zeroshot/coverage.py) probes each form for a
kernel and plans the libraries. A zero-shot job builds libraries for the forms you select, which is
how it serves scaled, converted, swizzled, and other non-base requests.

## Form labels

The label of a form names the base type and the fields. For example, `f16->f16/f32+OutputAmaxD` is
fp16 GEMM with `OutputAmaxD` set, and `f8->bf16/f32+DataTypeA=f16+DataTypeB=f16` is a type whose
inputs are stored as fp16. Use the bare key for a flag that is set and `Key=value` for any other
field. The label grammar accepts every key that the
[key classification](problem-types.md#key-classification) marks as enumerated, so you can name,
probe, and check any combination of fields.

## Classes of forms

Each form belongs to a class, which is named after the kind of request. Kintsugi lists the following
forms for each type and layout.

| Class | Forms |
|---|---|
| `scale` | `UseScaleAB` as Scalar or Vector, each with and without `UseScaleCD`, and `UseScaleCD` alone |
| `epilogue` | `UseBias=1`, `Activation`, `UseScaleAlphaVec=1`, and `UseScaleAlphaVec=5` (an alpha stored as a scalar on the device), each alone |
| `conversion` | Every pair of storage types that the API maps to the base type's MAC types, with one or both operands converted |
| `int4` | A stored as int4 (W4A16) with every group size, in both encodings, with and without zero points |
| `swizzle` | `SwizzleTensorA` alone, `SwizzleTensorB` alone, or both together |
| `amax` | `OutputAmaxD` |
| `grouped` | `GroupedGemm` |
| `aux` | `UseE` with the activation it requires, for each aux output type |
| `gradient` | `UseE+Gradient` for each aux output type, `Gradient+BiasSrc=A`, and `Gradient+BiasSrc=B` |
| `peer` | `OutputPeerD` |
| `a2a` | `FusedA2A` as GemmA2A and as A2AGemm |
| `mx` | The forms that the owner of the MX keys registers |

The API restricts only the `conversion`, `int4`, `swizzle`, and `gradient` classes. For a
`conversion` form, `roc2TensileComputeInputTypeA` and `roc2TensileComputeInputTypeB` must map the
storage types of A and B to the base type's MAC types, under the default rule or a fast compute
mode. The TF32 and int8 compute modes each take one storage type (`validateMatmulArgs`), so the TF32
and int8 types have no converted form. For an `int4` form, A is dequantized to the type of B, which
must be fp16 or bf16 (`validateW4A16Args`).

A request can swizzle A only when A is transposed, and B only when B is not
(`validateMatmulSwizzleArgs`). The `gradient` forms in the table correspond to the classes of
hipBLASLt's epilogues. Kintsugi also lists `Gradient` alone, but you cannot request it, because no
epilogue asks for a bias gradient of D without E.

Only the `swizzle`, `amax`, `peer`, and `a2a` forms
[require particular kernel parameters](#kernel-requirements).

If the MX keys have no registered owner, Kintsugi records one evidence row without a label for each
MX type, so no job can name or build the corresponding form. The row describes TensileLite's subtile
MX kernel in TN, with `MXBlockA` and `MXBlockB` both set to 32.

Kintsugi generates the whole list from the key classification, so no form is listed by hand. For
each enumerated key outside the base type, and for each value of that key that a request can carry,
it generates a form that sets the key alone. A single request can also set both scales or swizzle
both operands, so Kintsugi lists those two combinations as forms. It likewise lists the fields of an
epilogue with each aux type, and the storage types of both operands together. Once you classify a
new key, Kintsugi generates its forms without further code. The `variants.combinations` field of the
report explains that other combinations are not listed.

## Form probes

Kintsugi probes each form in every supported layout of its type. The probe tries one kernel per
matrix instruction, starting with the type's own instruction and continuing with the others that
TensileLite lists. If TensileLite rejects a kernel because of a parameter, such as a tile size that
the form cannot use, the probe retries the type's own instruction with a grid of tile sizes and
depths.

The verdict for a pair of storage types is independent of the verdicts for the two storage types
alone. If the target does not compute in the 8-bit encoding of a storage type, the probe marks that
storage type `refused` and records this as the reason. For the pairs that the API's argument checks
refuse, the report records the rule and the number of pairs in one evidence row,
`DataTypeA=*+DataTypeB=*`.

For each combination of type, form, and layout, the probe records one of four verdicts and the
reason for it.

| Verdict | Meaning |
|---|---|
| `scoped` | A kernel assembles for the target. |
| `refused` | TensileLite refuses the problem type or ends kernel generation and reports why. The probe also returns `refused` if the target does not compute in the encoding of a storage type. |
| `unreachable` | No hipBLASLt request can carry the form in that layout. The reason identifies the API rule. |
| `unresolved` | No kernel assembles in the probe's search, but the form itself is not refused. The probe keeps the first reason. |

A form can have alternative sets of kernel parameters. When a kernel assembles with one of the
alternatives, the row records that set for the layout under `pins`.

Kintsugi lists the forms in the calling process and probes them in separate processes. The worker
count limits how many probe processes run at once. Because the owners of delegated keys register in
the calling process, Kintsugi probes their forms regardless of the worker count.

As in the [type enumeration](problem-types.md#probing-in-several-processes), each probe process runs
under a read guard with the session's rules and journals the reads that the guard refuses. When
Kintsugi stops the probe processes, it also stops everything that they started.

Kintsugi probes a whole type in one process if there is one worker or the type needs at most 16
probes. Otherwise, it runs one process per piece. It treats a layout with at most 150 probes as one
piece and divides a larger layout into evenly sized pieces. In each round, Kintsugi starts one piece
for every type that has pieces left before it starts another piece for any type. The enumeration
therefore does not wait for the type that has the most to probe.

If a process dies while it probes a piece, Kintsugi probes the whole type again in one process. In
that run it isolates a form whose probe kills TensileLite's generator and marks only that form
`unresolved`.

Regardless of the worker count, Kintsugi produces the same rows as it does with one process per
type. It caches form rows and type rows the same way, except that the cache key for form rows also
includes the registered owners.

A build runs the form probes before it synthesizes any library, so a failure in the probes cannot
leave a library without a job record. If you cancel the job, the form probes stop at the next
progress report.

The following command probes the forms of an architecture and writes the counts per status and per
class to the report, under `variants.counts` and `variants.classes`.

```
python3 -m kintsugi.advisor.zeroshot.coverage --arch ARCH --variants --workers N --output probe.json
```

## Unresolved forms

The target may still support a form whose verdict is `unresolved`. The probe can return this verdict
for three known reasons.

- The probe kernels may not meet a requirement of the generator. For example, on a target with ECC
  half registers, TensileLite requires an even value for `AssertFree0ElementMultiple` when a
  converted fp16 input is not accumulated in a wider type. The probe kernels leave that parameter
  unset, so the form stays `unresolved`.
- A defect of the generator, such as a missing `printExit` or a math domain error for an aux output
  type, can stop the kernel writer while it processes the form. The row records the writer's error
  message.
- TensileLite can reject every kernel that the probe derives for the form without refusing the
  problem type itself. It reports a reason for each rejected kernel.

## Building forms

To build libraries for selected forms, use `--variant` on the driver's command line, or pass the
selection as `variants` to the driver's build function or to the MCP tool `kintsugi_build_library`.
The tool refuses `variants` on a server that permits reads of existing logic.

Kintsugi handles form labels like other problem type labels. For example, in a given layout,
`f16->f16/f32+OutputAmaxD` follows the same synthesis path as a base type.

### Form selection

The selection is either `"all"` or a list of class names and form names. For example, `scale`
selects a whole [class](#classes-of-forms), while `UseScaleAB=Scalar` names a single form by its
fields. Kintsugi refuses an unknown name before it writes anything. It records the selection in the
scope of the job as `scope.variants`.

### Problem type of a form

The oracle adds the form's fields to the problem type and fills in the fields that TensileLite and
the API imply. For a converted operand, it supplies the MAC type and the setting for high-precision
accumulation. It adds the required activation for an aux output and the required bias for a bias
gradient.

Kintsugi adds the [default epilogue](legality.md#epilogue) only where it leaves the form's equality
classes unchanged. For example, a bias-gradient form gets no activation, because an activation would
turn the bias gradient into an activation gradient.

### Kernel requirements

For every candidate and every probe kernel, Kintsugi sets the kernel parameters that the form's keys
require. `OutputAmaxD`, `OutputPeerD`, and fused A2A require `GlobalSplitU=1` and no Stream-K. The
kernel needs `DirectToVgprA` if A is swizzled and `DirectToVgprB` if B is swizzled, so a form with
both operands swizzled needs both. If the assembler supports WMMA v3, the probe also tries `TDMInst`
in place of those parameters, with the bit set for each swizzled operand.

As with [required kernel parameters](required-settings.md), Kintsugi freezes these parameters in the
search and checks them on every selected kernel. The build of a form's library fails if a required
kernel parameter conflicts with one of them, or if no hipBLASLt request can carry the form in that
layout.

### Unchanged stages

Origami or the roofline scores the kernels of a form's problem type just as it does for a base type.
The loader check and `logic --check-all` read the library's logic file, and the freeze hashes it.

### Library plan

After the probes, the job plans which libraries to build. Each selected form with a kernel gets a
library of its own unless another library admits it. That library can be the base type's library
with the default epilogue, or a library that is already planned for another form. A library with
both A/B and C/D scaling, for example, also serves requests for either scale alone.

Synthesis can drop the default epilogue, so the job plans again after synthesis, against the headers
of the libraries it built. It then builds libraries for the forms that none of those libraries
admits. The job records each form that another library serves under `coverage.forms.served_by`.

For each form, the job gives the worker the form's fields and the kernel parameters that the probe
used to assemble a kernel. The worker therefore resolves no label and needs no registered owner.

### Coverage check

For each type in scope, every selected form with a kernel needs a built library that admits it. The
report lists these forms under `forms.required`, `covered`, and `uncovered`. The job also fails in
the following cases.

- No type in scope supports a selected name. The failure reason then starts with
  `requested form not supported`.
- A selected form has no probe verdict (`forms.missing`), or its verdict has no reason
  (`forms.unreasoned`).

The report counts an unresolved form under `forms.unresolved`. A form's library passes the
[header check](coverage-check.md) only under its own label.

`forms.libraries` lists the libraries that serve forms, each with the forms it serves. Because
`coverage.covered` includes these libraries, the evaluation plan times them like the base libraries
and uses the label of the form as the type.

### Buildable forms

A client that needs to know which forms it can request calls two functions in `coverage.py`.
`capabilities()` reports that forms are built and lists each class with its keys.
`buildable(arch, types)` returns, for each class, every form that has a kernel on the target, with
the fields that the form's name sets. For each type, it adds the layouts in which the form assembles
and the complete set of fields for that type. It also lists the forms without a kernel, each with
the reason.

## Forms and completeness

A job that builds no forms produces libraries only for the base types and their MX cases. It can
still pass the problem-type coverage check for its scope. The architecture is not complete, however,
because every architecture supports some forms, and
[completeness](coverage-check.md#completeness-of-an-architecture) requires a built library that
admits each of them.

## Related pages

- [Key classification for request forms](problem-types.md)
- [Staged verdicts and libraries of the MX cases](mx-cases.md)
- [Coverage check for selected forms](coverage-check.md)
- [On-disk cache of the form rows](coverage-cache.md)
- [Required kernel parameters](required-settings.md)
- [Form selection in a request](requests.md)
- [MCP build tool and its `variants` argument](mcp-tools.md)
