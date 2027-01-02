# Run-time conditions

Beyond its problem type and sizes, a GEMM request can specify a nonzero beta, a bias, an activation,
padded leading dimensions, a batch layout, an alpha vector, scaling, or a workspace. Kintsugi calls
each of these a run-time condition, and it builds a catalog of conditions from the header of each
frozen library. Only the conditions that the catalog marks `planned` need timing cases, and the
evaluation plan is `diagnostic` if one of them has none. You specify the arguments for each
condition in the `conditions` section of the evaluation methodology. Kintsugi derives the request
from each rendered `hipblaslt-bench` command. For a condition case, it checks that the request is
the base request with exactly the changes that the condition requires.

Kintsugi derives the catalog, plans the timing cases, and checks its own records on the CPU after
the freeze. None of these steps verifies a kernel's output.

## Condition catalog

[conditions.py](../../advisor/zeroshot/conditions.py) derives the catalog for each frozen library,
starting from the values that the library enables. Kintsugi reads the bias data types, the
alpha-vector bits, the scaling, and the batch layout from the `ProblemType` header of the logic
file. It enumerates every activation on the header's whitelist from the generator's table. For each
value, it then identifies the runtime predicate that reads the value and the option that the
`hipblaslt-bench` client uses to request it.

The predicates come from `ContractionProblemPredicates.hpp`, where Kintsugi matches braces to find
them at every nesting depth. The accessor that a predicate calls shows which request property the
predicate reads. Kintsugi also reads the modes that a problem can request from `ScaleAlphaVec.hpp`
and the stride assertions that a kernel can have from `Contractions.py`.

The options come from `client.cpp`, where Kintsugi scans every option group to find each option's
default and to determine whether the option takes a value. It reads `testing_matmul.hpp` for the
activations that the client's epilogue switch forwards, and it reads `hipblaslt_arguments.cpp` for
the layout to which the client raises leading dimensions and strides.

In `tensile_host.cpp`, the hipBLASLt host selects a mode for an alpha vector and an activation for
each epilogue. A session that reads no existing logic cannot access the directory that contains
`tensile_host.cpp`. The catalog therefore stores copies of both settings, and a test checks them
against the host code.

## Planned and excluded conditions

For each library, the catalog marks each condition as `planned` or `excluded`. If a `planned`
condition has no timing cases, the plan is `diagnostic`. An `excluded` condition needs no timing
cases, but the catalog records the reason for the exclusion and the supporting evidence.

| Condition | Planning rule | Exclusion example |
|---|---|---|
| `beta` (a nonzero beta, in place) and `c_differs_from_d` (a nonzero beta with C separate from D) | `UseBeta` is true in the header. | `UseBeta` is false in the header. |
| `c_equals_d` (C and D in the same memory, beta zero) | It is always planned. | |
| `bias_<type>`, one per listed bias data type | The header enables bias through `UseBias`, and the client accepts the data type through `--bias_type`. | The library has no epilogue (`UseBias 0`), or the client has no name for the type. |
| `activation_<value>`, one per whitelist value | The client's epilogue switch forwards an activation name that requests the value. | The library has no epilogue, the value is `sigmoid` (which the client accepts by name and never forwards), or the client has no name for the value. |
| `padded_leading_dimensions` | It is always planned, and Kintsugi counts the kernels with stride assertions. | |
| `padded_batch_strides` | The library uses strided batching. | `StridedBatched` is false in the header. |
| `general_batched` | `StridedBatched` is false in the header. | The default header sets `StridedBatched` to true. |
| `alpha_host_scalar` | It is always planned. | |
| `alpha_vector` | The vector bit (1) is set in `UseScaleAlphaVec`. | The header sets `UseScaleAlphaVec` to 0. |
| `alpha_device_scalar` | The scalar bit is set in `UseScaleAlphaVec` (modes 5 to 7). | The default epilogue uses mode 1. |
| `alpha_vector_mode_2` | It is never planned, because the host requests only modes 0, 1, and 4. | Kintsugi excludes this condition for every library. |
| `scale_ab_scalar`, `scale_ab_vector`, `scale_cd` | The header enables the corresponding scaling mode. | Kintsugi excludes these conditions for base libraries. |
| `workspace` | At least one kernel in the library uses a split workspace. | The library has no such kernel. |

The catalog also lists frozen libraries that the problem-type coverage check does not count as
covered. For those libraries, Kintsugi excludes every condition and records the missing coverage as
the reason.

Kintsugi includes the batch count in both the sampled sizes and the evaluation sizes, so the fresh
cases cover it without a separate condition. The catalog lists the predicates that read the batch
count as size predicates.

## Conditions left to the base cases

The [default evaluation methodology](evaluation-methodology.md) keeps the parameters of some
conditions at the values of the client's default request. The base cases of a library already time
that request. When a plan uses the default methodology with `hipblaslt-bench`, Kintsugi therefore
changes each such condition from `planned` to `excluded` in the catalog and records the matching
parameter as evidence. If you replace either the default methodology or `hipblaslt-bench`, Kintsugi
does not exclude a condition just because its parameters match the client's defaults.

The values of the default request come from the client. Kintsugi reads the defaults for `alpha` and
`workspace` from the client's option table, and for `workspace` it uses the default that applies
when tuning mode is off. The default padding is zero, because the client uses the leading dimensions
and strides of a packed layout as lower bounds.

Either default can be an expression in the client's option table. Kintsugi evaluates a plain decimal
number and, for `workspace`, a single integer literal or a product of integer literals that stays
within the range of a C++ `int`. If it cannot evaluate a default that a plan needs for the
comparison, it skips the exclusions based on client defaults, reports the catalog as unavailable,
and marks the plan `diagnostic`.

If no evaluation size has a batch count above 1, no case issues a strided batch, and the
`padded_batch_strides` entry of the catalog records that.

## Classification of predicates and options

Each runtime predicate either reads a request property in the catalog or is classified as a size,
problem-type, or dispatch predicate. For each client option, the catalog records whether the option
sets a condition, qualifies one, or does neither.

Kintsugi can report the predicates and options that it could not classify, and that report stays
empty. The tests add a predicate at several indentation levels, an option in a second option group,
an activation, a bias type, and an alpha bit. They check that each addition either gets a verdict,
which is `planned` or `excluded`, or appears in the report.

## Request derivation

Kintsugi reconstructs the request by parsing each rendered command against the client's option
table, without searching for particular flags. It uses the client's defaults for omitted options and
applies the same layout adjustments as the client. The client raises an undersized leading dimension
to the stored row count. Unless the command has `--any_stride`, the client also raises an undersized
stride to the matrix size. The derived request contains every field that a condition can change,
including alpha, beta, the strides, and the workspace size.

Kintsugi follows the parsing rules below, which it checks against the client's parser in
`clients/bench/include/program_options.hpp`.

- After `hipblaslt-bench`, the parser accepts only options and their values. It recognizes an option
  by its exact name or its one-letter form, and an option that takes a value reads the next word.
- An option of type `value<bool>` is a switch and takes no value.
- If a scalar option appears twice, the later value applies. A list option, such as a leading
  dimension or a stride, keeps both values.
- Kintsugi parses each value according to the option's type. For a numeric option, the client's
  `sscanf` must consume the entire value, and the result must fit in the option's type. Kintsugi
  checks the range itself, because `sscanf` reports no error when it reads `1e40` into a `float`.

For an executable other than `hipblaslt-bench`, Kintsugi parses only the client options. The
replacement runner handles its own options, including any that appear in condition arguments.

Kintsugi reports a rendered command that violates one of the following rules as a problem and lists
the reason in the plan's `diagnostic_reasons`. If the command belongs to a condition case, that
condition gets no timing cases. One rule takes effect earlier. During methodology validation,
Kintsugi rejects a methodology whose condition arguments repeat an option reserved for the timing
command, and it publishes no plan.

- Specify each option once. The one exception applies when the timing command already sets a scalar
  option of the condition, for example alpha to 1 or beta to 0. The condition arguments may then set
  that option once more, provided that they come later in the command, because the parser keeps the
  later value. No other option may appear twice.
- In the condition arguments, specify only options that control run-time conditions. Set sizes,
  transposes, types, iteration counts, and initialization in the timing command. Kintsugi rejects
  the methodology if condition arguments repeat any of those settings.
- Kintsugi records alpha and beta after applying the client's conversion to the library's compute
  type (single precision, double precision, half precision, or a 32-bit integer). It reports any
  result that is not finite. An alpha that converts to 1 or a beta that converts to 0 is the base
  value, so it requests no condition. A beta of 1 does.
- For a complex compute type, Kintsugi records both parts of alpha and beta. For a real compute
  type, the client drops the imaginary parts, so Kintsugi reports any nonzero imaginary part in the
  command.
- When D is the bias source, Kintsugi reports any bias stride greater than M, because the client
  rejects it.
- Kintsugi reads scaling separately for each operand. `scale_ab_scalar` and `scale_ab_vector` each
  require scaling on both A and B.
- Kintsugi reports a bias whose source is A or B wherever a command requests it. For such a bias,
  the client requires gradient mode and a bias stride, which this check does not read.
- For both base and condition cases, Kintsugi checks that the zero-shot and baseline commands issue
  the same request and differ only in the library that they load. With `hipblaslt-bench`, the
  commands differ only in the value of `HIPBLASLT_TENSILE_LIBPATH`, the variable that names the
  library. With a replacement runner, they differ in one word.
- A base timing case must issue the library's base request, which is the client's default request
  with the case's batch count and the batch layout that the header requires. The base request sets
  beta to 0 and alpha to 1, with bias and activation disabled. It uses a packed layout with separate
  storage for C and D.
- A condition case must change the fields of its condition from their base values to the values that
  the condition requires. All other fields must match the base request. For example, `--beta 0`
  leaves beta unchanged, so it cannot exercise the `beta` condition. The batch count must match the
  case, and the library's header must allow the resulting request.

The [dispatch replay](dispatch-replay.md) uses the same derived request.

## Conditions in the plan

For each planned condition in a library, Kintsugi selects the first fresh evaluation sizes that fit,
up to the limit in `settings.condition_sizes`. At those sizes, it adds timing cases for both the
zero-shot library and the baseline, with the sample set to `condition`. You can compare each
condition case with the fresh case of the same shape. Each condition case carries the UID capture of
the timing step, so the record shows which kernel serves such a request and how fast it runs.

`padded_batch_strides` and `general_batched` fit only evaluation sizes with a batch count above 1.
Use `{batch}` in the timing command to set the batch count of each case. If a batched case keeps the
client's default of 1, Kintsugi marks the plan `diagnostic`.

The evaluation methodology supplies every flag.

| Methodology item | Description |
|---|---|
| `conditions.<name>` | The entry contains the arguments of the condition, optional parameters, a source, and a status. All activations share the entry `activation`, and all bias types share `bias`. |
| `{condition}` in the timing command | Kintsugi places the rendered arguments here. |
| Placeholders in the arguments | For each case, Kintsugi computes values for `{lda}` to `{ldd}`, `{stride_a}` to `{stride_d}`, `{activation}`, `{bias_type}`, `{bias_source}`, `{workspace_bytes}`, and `{alpha}`. |
| `parameters` | With the default methodology, the base cases cover the client's defaults of 0 elements for `padding`, 134217728 for `workspace_bytes`, and 1 for `alpha`. Kintsugi rejects overrides of the default methodology that use other parameter names. |
| `settings.condition_sizes` | This setting limits the number of evaluation sizes for each condition in each library. The catalog's `cases` field records how many timing cases Kintsugi plans. |
| `settings.request_capture`, optional | The value describes how a result reports the request that the client issued. With this setting, every timing result must include that request. |

Kintsugi omits timing cases for a planned condition and marks the plan `diagnostic` if the
methodology lacks an entry for the condition or leaves `condition_sizes` unset. The same happens if
the timing command omits `{condition}` or the rendered command fails to request the condition. A
base case that does not issue the base request also makes the plan `diagnostic`. The plan lists each
reason in its `diagnostic_reasons`.

The [default evaluation methodology](evaluation-methodology.md) defines the conditions whose
`hipblaslt-bench` arguments are documented. Use an override for the remaining conditions.

For each condition case, Kintsugi records how the request differs from the base request and which
[request assumptions](selection-check.md#request-assumptions) the case violates. When Kintsugi
checks a plan, it rebuilds the condition catalog and the timing cases, so a plan without its
condition cases is not the plan that Kintsugi issued.

## Conditions in the record

A timing row must report the UID of the launched solution on each side. The zero-shot UID must
identify a kernel in the entry's own frozen library, while the baseline UID must identify a kernel
outside the frozen libraries. If the ratio of the two times is not finite, the row is not a
measurement. If a timing row includes a captured request, that request must match the planned
request.

To check the kernel match, Kintsugi replays each zero-shot case with the request derived from its
command. If the replay is inconclusive for any case, Kintsugi marks the kernel match `unavailable`
and never counts that case as a match. Kintsugi cannot replay dispatch for the baseline library, so
the [baseline kernel match](evaluation.md) is `unavailable`.

Kintsugi evaluates the acceptance criteria over the fresh cases only. It summarizes the cases of
each condition and the build's known failing sizes separately, and neither group enters a
criterion.

## Related pages

- [Evaluation after the freeze](evaluation.md)
- [Default evaluation methodology](evaluation-methodology.md)
- [Selection check](selection-check.md)
- [Dispatch replay](dispatch-replay.md)
- [Limitations](limitations.md)
- [Zero-shot runbook for checking and evaluating a frozen job](runbook-evaluation.md)
