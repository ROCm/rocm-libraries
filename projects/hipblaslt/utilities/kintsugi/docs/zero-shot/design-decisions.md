# Design decisions and enforcement

The driver and the MCP server enforce most of the rules for a zero-shot build. The operator handles
the remaining steps, including the GPU build and timing.

## Design decisions

1. A zero-shot library must handle problem sizes that are unknown at build time. Kintsugi therefore
   builds only Origami (`Prediction`) libraries, which rank kernels at run time for any M, N, and K
   without a size table.

2. TensileLite's generator is the [legality oracle](legality.md), and Kintsugi has no hand-written
   rule set. A parameter set is legal if TensileLite derives a solution from it and generates code
   for that solution. The coverage probes also assemble the generated code.

3. Kintsugi uses scores from a single model to compute each kernel's throughput loss relative to
   the best kernel on the shortlist. When selecting an MI (matrix-instruction) library, Kintsugi
   uses the loss of the best kernel in the selected set. It uses the dispatched kernel's loss both
   in the fallback selection of a MAC (vector) library and in the verdict of the selection check
   ([Selection](selection.md)).

4. Kintsugi runs [Saturate before facility location](selection.md) for MI libraries because
   maximizing the mean alone can hurt performance for an entire group of sizes. When Kintsugi
   selects the kernels of a MAC library, it applies no Saturate floor. Kintsugi sets no cap on the
   number of kernels.

5. Kintsugi replays the runtime's ranking to decide whether the selection check passes, when to
   stop the rounds, and which kernels to select for a MAC library. The runtime can dispatch a
   kernel other than the best one in the library, so only a [dispatch replay](dispatch-replay.md)
   shows which kernel would run for a given request.

6. When the model mispredicts a kernel's performance at certain sizes, Kintsugi attaches a runtime
   predicate that excludes the kernel at those sizes. During kernel selection, Kintsugi relies on
   the runtime to enforce that restriction and needs no heuristic for those sizes. Origami's cost
   model ignores read width, so a predicate restricts kernels with narrow reads to small problem
   sizes. For MAC kernels, a size predicate rules out large tiles when the problem is too small to
   fill them ([Starting kernels and mutation](starting-kernels.md)).

7. Kintsugi never includes unseen sizes or routing sizes in the kernel selection objective. The
   [routing sample](shape-sampling.md) determines the route for a MAC library, while the unseen
   sizes determine when to stop the rounds.

8. Because a search can run out of candidates even for a supported type, exhaustion alone does
   not count as a failure or justify a "not supported" verdict. When a search finds nothing,
   Kintsugi reports the type as not supported only if every refusal identifies a capability limit
   in TensileLite, the target, or the assembler. If a refusal identifies no capability limit,
   Kintsugi passes the bare mnemonic of the instruction to the assembler. The diagnostic "too few
   operands" means that the target has the instruction, and "invalid instruction" means that it
   does not. The type is undetermined if any refusal remains unexplained. If a tool fails,
   Kintsugi reports a check error, never a verdict about the type
   ([Problem types](problem-types.md)).

9. MAC kernels are the fallback for a type whose matrix instruction cannot be used. On gfx942, for
   example, f64 and the complex types have a legal matrix instruction that Origami does not model,
   so Kintsugi builds those types with MAC kernels.

10. The MX fields in a [request](requests.md) limit which MX cases the job builds, and the job
    never builds those cases in place of the base libraries. Among those fields, `mx` means "has an
    MX block". Because Kintsugi replays the coverage check from the job record, it stores the MX
    restriction in the job's scope. If the request has no MX field, the coverage check keeps every
    MX case. A restricted job is never architecture-complete.

## Enforcement

For entries marked "Code", the driver or server runs or checks the step and blocks the next one if
a precondition fails. The server's tool handlers enforce rules marked "MCP server", while a person
or script outside Kintsugi performs steps marked "Operator".

| Rule or step | Enforcement | Reference |
|---|---|---|
| Enumeration of all supported types | Code | [Type enumeration](#type-enumeration), [Problem types](problem-types.md) |
| Request constraints | MCP server | [Requests](requests.md) |
| Scorer check per architecture | MCP server | [Scorer check](#scorer-check) |
| Blocking calls to tools that require the logic tree | MCP server | [Zero-shot MCP tools](mcp-tools.md) |
| No reads of existing logic | Code, a trace review command, and the operator | [Read guard](read-guard.md) |
| Legality checks and per-file logic checks | Code | [Legality](legality.md), [Publishing](publishing.md) |
| Stream-K mode, searched or pinned | Code | [Required settings](required-settings.md) |
| Kernel features | Code | [Kernel features](#kernel-features), [Kernel space](kernel-space.md) |
| Search, selection, round loop, and selection check | Code | [Search and selection](#search-and-selection), [Selection](selection.md), [Selection check](selection-check.md) |
| Job verdict | Code | [Publishing](publishing.md) |
| Build record | Code | [Publishing](publishing.md) |
| Problem-type coverage check | Code and an MCP tool | [Required settings and ProblemType keys](#required-settings-and-problemtype-keys), [Coverage check](coverage-check.md) |
| Classification of ProblemType keys | Code and tests | [Required settings and ProblemType keys](#required-settings-and-problemtype-keys) |
| Epilogue and prologue fusions | Code | [Required settings](required-settings.md) |
| Forms | Code | [Forms](#forms), [Request forms](request-forms.md) |
| MX cases and the 4-bit and 6-bit types | Code | [MX verdicts and libraries](#mx-verdicts-and-libraries), [MX cases](mx-cases.md) |
| Freeze | Code | [Publishing](publishing.md) |
| Evaluation sizes | MCP server | [Evaluation after the freeze](evaluation.md) |
| Evaluation plan | MCP server | [Evaluation after the freeze](evaluation.md) |
| GPU build and timing | Operator following the evaluation plan | [Evaluation runbook](runbook-evaluation.md) |
| Results, UID isolation, and the kernel match | MCP server | [Evaluation after the freeze](evaluation.md) |
| Acceptance criteria and the acceptance check | MCP server, advisory | [Evaluation after the freeze](evaluation.md) |
| External dataset | MCP server or command line | [Evaluation after the freeze](evaluation.md) |
| Scorer profile of a new architecture | Code, with one manual step | [Scorer profile of a new architecture](#scorer-profile-of-a-new-architecture) |
| Evaluation records | Code and the MCP session | [Evaluation after the freeze](evaluation.md) |

### Type enumeration

A job uses the problem types that [coverage.py](../../advisor/zeroshot/coverage.py) enumerates for
the architecture. An agent cannot pass a type list of its own. The MCP server omits the type list
when an unrestricted request covers all types, but it passes explicit labels for a subset.

Kintsugi can [cache the enumeration on disk](coverage-cache.md). It uses a cached matrix only if
its digest matches and it contains a well-formed verdict for every label and layout in the table.

### Scorer check

You can call `kintsugi_capabilities` for one architecture or for all architectures that Origami
lists. It reports whether Origami ranking is available for each one. If an architecture has no
profile, the report explains why. The status of the device profile is `matches_runtime` when the
profile is built from recorded device properties, `nominal` when it is built from a nominal
record, and `unknown` otherwise. Kintsugi refuses to build for an architecture whose scorer probe
fails.

### Kernel features

[genes.py](../../advisor/zeroshot/genes.py) classifies every parameter in TensileLite's catalog as
searched, pinned, or excluded. Kintsugi probes each feature value on the target. If TensileLite
refuses or drops a value, Kintsugi records the value and leaves it out of the search. The library
record lists the searched parameters and their domains, shows how the search used them, and
identifies the model's blind spots.

### Search and selection

The throughput-loss limits are fixed in code, so Kintsugi rejects any option that tries to set
them. The job records that you cannot override those limits. The selection check also follows
these rules.

- A missing model score counts against the selection check for any training size, unseen size, or
  size in the worst-case search. Kintsugi reports sizes with missing scores separately from the
  sizes that no kernel admits.
- Kintsugi counts the sizes above the throughput-loss limit separately for the dense and local
  samples of the worst-case search.
- Kintsugi evaluates a final test sample once after the rounds, and that sample must pass too.
- The dispatch replay ranks kernels with the scorer's own CU count.

### Required settings and ProblemType keys

The coverage check reads every ProblemType key in the library header the same way TensileLite does.
It rejects a field attached as a [required setting](required-settings.md) unless the field's
pattern was requested. The target's evidence must also include that field's value for the types in
the library. If the coverage check fails, so do the job's build checks. You can also run the check
with the MCP tool `kintsugi_problem_type_support`.

The coverage check stops if any ProblemType key lacks a classification in
[axes.py](../../advisor/zeroshot/axes.py). Tests compare the evidence for each classification with
the sources.

### Forms

In addition to data types, a request can specify forms like these.

- Scaled, converted, or swizzled inputs
- AmaxD
- Grouped GEMM
- An auxiliary output
- A gradient

To select forms, use `--variant` on the driver's command line or pass `variants` to `build_all`,
`kintsugi_build_library`, or `kintsugi_problem_type_support`.

Kintsugi probes forms per layout and counts them by class. It also plans, synthesizes, and checks
forms, and it builds each form that the job names. An architecture is complete only if it has a
library for every supported form. The job stores the form rows in `coverage-forms.json` and
records their sha256 in its coverage check.

### MX verdicts and libraries

[mx.py](../../advisor/zeroshot/mx.py) handles the MX cases and the 4-bit and 6-bit types. Kintsugi
builds one library for each supported MX case that the [job's scope](requests.md) requires. It
records one verdict per stage for each case, although it never runs the launch stage. The
problem-type coverage check includes the MX artifact check. Kintsugi records the request for each
case and includes the corresponding bench command when the bench client can issue that request.

### Scorer profile of a new architecture

Kintsugi builds the scorer profile of an architecture from Origami's table and a device record, and
the probe reports what is missing. The only manual step is to call `hipGetDeviceProperties` on a
GPU and record the device properties that it returns.

## Related pages

- [Goal and constraints of a zero-shot build](overview.md)
- [Pinned kernel parameters and attached epilogue features](required-settings.md)
- [Read guard and its limits](read-guard.md)
- [Job verdict, build record, and freeze](publishing.md)
- [Rules for every step after the build](evaluation.md)
- [Limitations of zero-shot builds](limitations.md)
- [Design decisions in the gfx1201 case study](case-study-gfx1201.md)
