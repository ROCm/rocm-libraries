# Coverage check

The problem-type coverage check verifies that a job built a library for every problem type, layout,
form, and MX case that its scope requires. It also verifies that each logic file's header matches
the problem type specified by the library's label and layout. The build, the MCP tools, and the
coverage command run the check by calling `report` in
[coverage.py](../../advisor/zeroshot/coverage.py).

## Job scope

`scope.json` contains the scope of a job, including `all_types` and `types`. The build refuses an
empty scope. When the MCP server starts a job, the scope also includes the `constraints` of the
[request](requests.md). If the request restricts the MX cases, the scope records the restriction in
`mx_cases`.

The build writes only `scope.json` before synthesis. After the coverage check, it writes the job
record, which also contains the scope.

## Required libraries

The job must build a library for every
[supported combination of problem type and layout](problem-types.md) in its scope. These pairs are
the required set.

A library covers a required pair only if its logic file meets the three conditions of the artifact
check.

- The file exists under the job's directory and is not shared with another library.
- The header's `ArchitectureName` is the job's architecture.
- When TensileLite reads the header, every key of the resulting `ProblemType` has the value that the
  label and layout require.

The third condition is the header check in [axes.py](../../advisor/zeroshot/axes.py). The check
normalizes the header the same way the logic loader does and builds a `ProblemType` from it. Like
the loader, it uses TensileLite's default for each key that the header omits. The resulting
`ProblemType` state must equal either the state of the request or that state with the default
epilogue.

The header check compares every key, including `GroupedGemm`, `SwizzleTensorA`, `SwizzleTensorB`,
`OutputAmaxD`, and the MX blocks. It also compares any keys that you add later, without requiring
you to list them separately. A library's label can name a form, but a base label admits no form.

Each MX library has a row in `mx_libraries` that identifies its [MX case](mx-cases.md). The case
label combines the problem type with the case's MX and swizzle fields. The artifact check in
[mx.py](../../advisor/zeroshot/mx.py) runs the same header check against that label and verifies the
`MXScaleFormat` of every solution.

### Attached required fields

If [required epilogue features](required-settings.md) attach fields to a library after selection,
the header must contain exactly those fields. The check uses the library's own types to look up each
field's expected value in the evidence shipped for the target. For a converted form, it uses the
storage types. The check rejects the library if an attached field has the wrong value or does not
belong to a requested feature.

## Failure conditions

The check sets `passes` to false in each of the following cases.

- A combination of problem type and layout in the job's scope is not buildable, is undetermined, or
  has a check error. The same conditions apply to MX cases in scope unless `scope.mx_cases` excludes
  them.
- The recorded `scope.mx_cases` contains an ID that matches no MX case in the job's scope, includes
  an ID in both lists, or omits a supported MX case from both lists.
- The job builds a library for an MX case that its scope excludes.
- The job's libraries leave a required pair or a required MX case uncovered.
- A requested label is not supported.
- The required set is empty.

If the job selects forms, it must also meet the conditions in [Request forms](request-forms.md).

## Limitations

For each built library, the coverage check reads the library row, the path of its logic file, and
the YAML header of that file. Outside the coverage check, the loader check derives the solutions
again, the freeze checks file digests, and the selection check looks at throughput loss.
[Zero-shot library builds](overview.md) lists every decision of a build.

## Batch outcome

The build reports the batch outcome `built` only if it builds every library and the coverage check
passes. Otherwise, it reports `partial` if it writes at least one logic file and `failed` if it
writes none.

## Sizes without a kernel

A library can lack a kernel for some sizes that the hipBLASLt API accepts. In each library row,
`no_kernel` lists the sizes that the library's [size domain](size-domain-floor.md) leaves out. Each
entry includes the rule that excludes the size and TensileLite's message.

For each built library with a verified floor, the coverage report lists these sizes under
`no_kernel`. These entries are informational and do not change `passes` or cause any check to fail.

The [`floor_verified`](selection-check.md) field in a library row is true only if nothing
contradicts the recorded floor. Any of the following conditions prevents verification.

- A kernel is derived below the floor.
- The problem type of the published library differs from the one used to query the floor.
- The record lacks enough evidence to verify the floor.

When the floor is not verified, the library row also has `floor_failures`, the reasons from the
floor verdict that start with `size domain:`. For each library with an unverified floor, the report
lists the sizes that its size domain leaves out under `no_kernel_unverified` and uses the library's
`floor_failures` as `reasons`. A size on that list may have a kernel.

The report lists a row under `no_kernel` only if `floor_verified` is true and the row has no
`floor_failures`. Every other row with such sizes goes under `no_kernel_unverified`. That includes a
row without a floor verdict, such as a row from a job record that predates the verdict. For such a
row, the report uses `floor_failures` as `reasons` if the row has that list. If the list is missing
too, the report records the missing floor verdict as the reason.

An unverified floor does not change `passes`, but its row fails the selection check. The row's
`selection_check_passed` is then false, so the job gets a failing verdict.

## Completeness of an architecture

`passes` reports whether the job covers its own scope, while `architecture_complete` reports whether
it covers the whole architecture. The check sets `architecture_complete` to true only if all of the
following conditions are met.

- Every problem type and layout in the whole enumeration has the verdict `served` or `excluded`.
- Every MX case has the verdict `served` or `excluded`.
- The job's scope does not restrict its MX cases with `scope.mx_cases`.
- The forms are probed. If there are no form rows, the report includes `forms not probed`.
- For each supported layout, the form rows have a verdict and a reason for every expected form. The
  report lists missing forms under `variants.missing` and verdicts without a reason under
  `variants.unreasoned`.
- No form has the verdict `unresolved`. The report lists unresolved forms under
  `variants.unresolved`.
- For each `scoped` form, at least one built library of the same type and layout admits the form.

To decide whether a library admits a form, the coverage check applies the runtime's match rules for
each key. The default epilogue serves the `UseBias=1`, `Activation`, and `UseScaleAlphaVec=1` forms,
and attached scaling serves the scaled forms. A library admits a request that uses a bias only if
its `BiasDataTypeList` contains the requested bias types.

The report lists what is missing under `incomplete` and `variants.unserved`. It counts the forms by
status under `variants.counts` and by class under `variants.classes`. If a job builds no forms, it
produces libraries only for the base types and their MX cases. Because every architecture supports
some forms, `architecture_complete` is false for that job.

Only a job scoped to the whole architecture can establish coverage of the whole architecture. The
check sets `scope` to `architecture` only if the job names no subset of types and excludes no MX
case.

## Job records of the first schema version

Job records from the first schema version use a fixed set of short labels for problem types and omit
the scope. The coverage check translates those labels with the `LEGACY_LABELS` table in
`coverage.py` and evaluates the job against the whole architecture.

## Command line

The coverage command lists the problem types of an architecture and their verdicts. With `--job`, it
also checks the given job.

```
python3 -m kintsugi.advisor.zeroshot.coverage --arch ARCH [--job FILE] [--output report.json] [--variants] [--workers N] [-v]
                                              [--coverage-cache DIR]
```

The report's `kind` is `gate` if you supply a job record with `--job` and `probe` otherwise. Use
`--variants` to probe the forms and `-v` to print the status of every problem type and layout. You
can set the directory of the [coverage cache](coverage-cache.md) with `--coverage-cache`.

| Exit code | Meaning |
|---|---|
| 0 | The coverage check passes. |
| 1 | The coverage check fails. |
| 2 | The enumeration cannot run, or the job is malformed. |

The command exits with 0 if `passes` is true and 1 if it is false. Lines that start with
`architecture incomplete:` explain why `architecture_complete` is false. The
[build runbook](runbook.md) and the [evaluation runbook](runbook-evaluation.md) show how to run the
coverage command before and after a build.

## Related pages

- [Problem type verdicts](problem-types.md)
- [Building request forms](request-forms.md)
- [MX cases and the MX artifact check](mx-cases.md)
- [Coverage cache](coverage-cache.md)
- [Job record and freeze](publishing.md)
- [Build runbook](runbook.md)
- [Evaluation runbook](runbook-evaluation.md)
