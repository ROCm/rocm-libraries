# Requests

A zero-shot build starts from one request, which can be plain English, structured fields, or both.
From that request, the server either selects the libraries to build or asks a question instead of
building. Each job records the effective request.

## Scope of a request

`kintsugi_parse_request` and `kintsugi_build_library` share the parser in
[mcp/constraints.py](../../mcp/constraints.py), which uses the vocabulary in
[advisor/problem_words.py](../../advisor/problem_words.py). The
[generated API reference](../api-reference.md) lists the arguments of both tools.

You can specify required settings and select libraries by any of the following criteria.

- Data type
- Problem class
- Form
- MX case
- Layout
- Batch count

The build chooses its own sizes, budget policy, and scoring configuration. The server asks a
question when a request states any of the following.

- Size list
- Kernel cap
- Target efficiency
- Time budget
- Efficiency reference
- Backend
- CU count
- Hardware override

Before it applies any default, the parser records every stated value, including a flag that is
explicitly false. If the build has no selector for a stated field, the server asks a question before
any job starts. The server returns `needs_input` when the request matches no label.

A description is at most 4000 characters of plain English. When a structured field disagrees with
the description of a zero-shot request, the server asks a question.

## Reading a description

The parser reads a description in two passes.

### Selectors

The first pass reads the selectors and removes them from the text. A selector is a `name=value`
pair, a `--name` flag, a `hipblaslt-bench` option, or a `HIPBLASLT_` enumerator. The name of a
selector is one of the following.

- Request field or `swizzle`
- Key of TensileLite's default problem type or an alternative spelling of that key
- Bench option
- Enumerator of the hipBLASLt API

If a build has no use for a bench option or an enumerator, Kintsugi records the reason, and the
server includes that reason in its question. Every other bench option and enumerator maps to request
fields.

The server asks a question when a value is not valid for its field, when one field is given two
values, or when the name of a `name=value` pair is unknown.

If a `name=value` pair specifies a kernel parameter that you can pin, as in `StreamK=3`, the parser
adds the pair to the [required kernel parameters](required-settings.md).

### English text

The second pass matches the rest of the text against a literal vocabulary of ProblemType keys and
common phrases such as "grouped GEMM", "A/B scaling", and "AmaxD". The vocabulary also maps words
such as "GemmA2A" and "pointer array" to individual values of ProblemType keys.

The server asks a question when the two passes read a value differently, or when the description
states two targets or two batch counts. When your request includes prose, check the `stated` part of
the answer and the parsed fields.

### Type words

The parser matches type names as whole words in both passes and in type fields. It recognizes
`f32_c` as the complex type and distinguishes `f8_fnuz_r` from `fp8`. If you omit the encoding of an
8-bit float, the type takes the encoding that the target uses for computation.

### Type labels

You can include a job's problem type label, such as `f8xb8->f16/f32`, in a description. The parser
accepts the ASCII arrow or the single arrow character U+2192, with or without blanks around it.

A label from [TensileLite's typed-GEMM table](problem-types.md) specifies all four types, with the
8-bit encodings that it names. The parser treats the label as a unit, so the words that it joins do
not count as types of their own. The label selects the libraries of that type, and a form cannot
extend the selection to another type.

### Label syntax and conflicts

- The server asks a question when an arrow touches a word that is not part of a label, when the
  description contains two labels, or when a type stated elsewhere in the description conflicts
  with one of the label's types.
- A bare `fp8` beside a label takes the label's encoding.
- TF32 math is compatible with a label that computes in TF32, but a mention of it does not specify
  an output type.
- The parser reads an arrow as part of the sentence when it has blanks on both sides and is not part
  of a label.
- You can put blanks around the `x` between the two input types of a pair, as in
  `f8 x b8->f16/f32`.
- The server asks a question when `x`, `*`, `-`, `+`, `&`, `/`, or the multiplication sign U+00D7
  joins another word to the input of a label. Kintsugi never falls back to the input type alone.
- When a comma, `and`, or `or` separates a type word from the label that follows it, the server asks
  a question unless the text gives that type word a role such as input or output.

The type fields accept the type words that labels use. The parser reads `f32c` and `f64c` as `f32_c`
and `f64_c`, both in a type field and in a description. Beside a label, it also reads `b8` as `bf8`,
`f8n` as `f8_fnuz`, and `b8n` as `bf8_fnuz`. If one of them contradicts the label, the server asks a
question. In a text without a label, the parser accepts these three words only as values of a type
field.

## Library selection

### Types

The server filters the supported labels of the target by input storage type, output type, and
compute type. `all_types` leaves the input types unrestricted, so the server asks a question when a
request also states an input type. If you omit the output type or the compute type, the server
leaves that type unrestricted as well.

For example, `all_types=true, d_type=bf16, compute_type=fp32` selects every supported label with
BF16 output and an FP32 accumulator. The driver receives those labels explicitly, writes
`scope.all_types=false`, and checks the subset. `kintsugi_problem_type_support` uses the same scope
when you pass it the job. Only an unrestricted build of all types runs the coverage check on the
whole architecture.

### Problem class

The server compares each stated ProblemType field with the problem type of every library that the
driver would build. That problem type consists of TensileLite's defaults for the label and the
layout, plus the fields of a buildable form.

- For a switch, the requested value (true or false) must match the library's setting.
- For any other field, true matches any value other than the default, and false matches only the
  default.
- A written value must match exactly, so `UseScaleAlphaVec=5` does not match 1, and "GemmA2A" does
  not match `A2AGemm`.

The server selects a type in any of three cases.

- All libraries of the type match every stated field.
- One form of the type matches every stated field in each layout that the form is built for.
- A supported MX case of the type matches every stated field.

A form inherits the fields of its type and can change the storage types. Neither a successful probe
nor an optional epilogue guarantees that a library has the requested field. If the server refuses
the request, it quotes the probe results for the forms that set that field.

### Variants

Set `variants` to `"all"`, class names, or form names to add libraries without narrowing the set of
selected types. For each class or form that you name, the driver validates the name and requires a
kernel for at least one selected type. Problem-class fields also add the
[forms](request-forms.md) that match them. The build result shows that the driver builds each form
beside the base libraries of its type. If the driver builds no forms, the server asks a question.

### MX cases

When a request states a field that an MX case sets, the server restricts the
[MX cases](mx-cases.md) of the job to those that match it. Such a field is `mx`, a swizzle field, an
`mx_*` field, or a type word such as `mxfp8`. The server reads each case as the base fields of its
layout plus the fields that the case adds.

- Either operand can match `mx` or `swizzle`. `mx` means "has an MX block on A or B".
- An `mx_*` field implies `mx=true`, so the server asks a question when a request also states
  `mx=false`.
- An operand matches a stated scale type or free block only when that operand has a block. On an
  operand without a scale, TensileLite's default does not count as a scale.
- With `mx=true`, the driver builds the supported scaled cases beside the base libraries of their
  type, as it does for a form.
- With `mx=false`, the driver builds no scaled case but keeps the unscaled swizzled cases of a type
  with a 4-bit or 6-bit input.
- A case that matches the stated MX fields stays in the coverage check when it is not buildable, is
  undetermined, or has a check error.

The server can select a type through its base libraries, a form, or a supported MX case that matches
every stated field. When no type is selected and an MX case that would match every stated field is
not supported, the server's question names that case, its stage, and the reason for its verdict.

Every base library and every MX case of the job must be consistent with the request, whether or not
the request states an MX field. The server first removes the types whose sampled batch range
excludes the stated batch count. If it then finds either of the following conflicts, its question
lists what the job would include, as it does for [layouts](#layouts).

- All base libraries of a type match a stated field, such as a layout, but a supported MX case that
  the job would build for that type does not.
- A type is selected through an MX case, but a base library of that type does not match a stated
  field that MX cases do not set.

The driver still adds libraries for each class or form that you name in [`variants`](#variants).
When a request states no MX field, the driver builds every supported MX case of the selected types,
and the coverage check requires each of them.

### Layouts

Use `transpose`, `trans_a`, `trans_b`, `TransposeA=false`, or `transA` to state a transpose or a
conjugation. The server matches these fields the same way that it matches any other field of a
library. Because the driver builds every supported layout of a type, the server selects a type only
when all its libraries match the stated value. Otherwise it asks a question that lists the layouts
that the job would include.

### Batch count

`HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT` is an `int32_t` and defaults to 1, so the parser accepts
counts from 1 through 2,147,483,647. A count selects the labels whose sampled batch range includes
it, but the sampler still chooses the individual sizes. A sampler without a batch axis draws single
GEMMs. The server then accepts only the default count, so `batch=32` leads to a question.

### Required settings and job control

A server accepts required settings only if it reads no existing logic. It then merges the
`required_settings` of a call with its own `--required-settings`.

A call can also set the output directory, a progress token, and a wait of 0 to 600 seconds. The wait
defaults to 50 seconds when the call starts a job and to 0 when it polls one.

## Recorded request

Before synthesis starts, the driver writes the selected labels and the constraints to `scope.json`.
The job record includes that scope and the effective request before the freeze. The effective
request contains the following.

- Constraints of the scope
- Normalized type codes
- Fixed limits
- Seed
- Merged required settings

The result of a build includes the effective request and omits the raw request, so it contains no
default for an efficiency reference, a target, or a time budget.

The effective request lists the selected forms in the driver's normalized format. When the driver
builds forms, it writes that same list to the scope. `kintsugi_problem_type_support` checks those
forms again when you pass it the job.

## MX restriction

When a request restricts the MX cases, the job's scope records two lists under `mx_cases`. Both
lists contain only identifiers of MX cases in that scope. Neither list contains a plain case,
because a plain case is the base library of its type.

- `required` lists the supported cases that the job builds.
- `excluded` lists the cases that do not match the stated MX fields, whether they are supported or
  not.

Every supported case is in exactly one of the two lists, while a case that matches the stated MX
fields and is not supported is in neither. The coverage check still includes those unsupported
cases and any case that the matrix excludes. During selection, the server applies the
[MX restriction rule](design-decisions.md) to compute both lists and records them in the effective
request.

The driver takes the lists as a separate argument, because the effective request by itself does not
restrict the MX cases. Before it writes `scope.json`, the driver checks the lists against the cases
that it is about to plan. It then builds the required cases.

The coverage check also takes the lists as an argument and validates them against its own MX matrix.
When you replay the check, it reads both lists from the job record.

- The check requires a library for every case in `required`.
- A case in `excluded` needs no library, and the check does not fail because of that case. The check
  refuses a library that is built for an excluded case.
- The `mx` section of the check still reports the counts, the gap lists, and the completeness of the
  whole architecture.

The coverage check refuses a malformed record. A record is malformed if its `mx_cases` is null or
has any structure other than the `required` and `excluded` lists. It is also malformed if the scope
and the effective request contain different lists, or if only one of them contains `mx_cases`.

A job with an MX restriction is never architecture-complete. When the restriction excludes a case,
the coverage check reports its `scope` as `subset`. The job's scope has no `mx_cases` when the
request states no MX field, or when the selected types have no MX case to build or to leave out.

## Data sources

On the request path, the server makes no decision about support itself. It reads what the build
describes and asks a question when a description is missing. It takes the forms from the coverage
module, the MX cases from the MX module, and the fields of each library from the oracle.

The server uses the batch interval of each label's sampling box in the shapes module as the label's
batch range. If the shapes module defines no per-label domains, the server uses the common box,
`shapes.BOX`. A box without a batch interval has no batch axis, so the server accepts only the
default count.

The driver receives the selection and the effective request, which it records in the job before the
freeze. If you request all types without restrictions, the driver receives no labels. When you
supply a job, `kintsugi_problem_type_support` forwards the job's required settings to the coverage
check.

## Related pages

- [MCP tools that take a request](mcp-tools.md)
- [Problem type labels and layouts](problem-types.md)
- [Request forms](request-forms.md)
- [MX cases](mx-cases.md)
- [Coverage check of a restricted job](coverage-check.md)
- [Required settings](required-settings.md)
- [Design decisions behind the MX restriction](design-decisions.md)
