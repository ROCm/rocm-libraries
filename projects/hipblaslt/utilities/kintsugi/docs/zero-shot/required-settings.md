# Required settings

Required settings apply to every library in a zero-shot build. Kintsugi pins each required kernel
parameter on every kernel before the search. After it selects the kernels for a library, it tries to
attach the requested epilogue features. For example, you can pin the Stream-K mode or request the
epilogue features that shipped libraries have.

## Specifying required settings

The settings are implemented in [always_on.py](../../advisor/zeroshot/always_on.py). The build is
unchanged if you omit the settings, pass an empty object, or pass empty lists.

Over MCP, pass the settings as the `required_settings` argument of `kintsugi_build_library`.

```json
{"kernel_parameters": {"StreamK": 3}, "epilogue": "shipped"}
```

`kernel_parameters` maps a parameter name to its required value, and `epilogue` is either the string
`"shipped"` or a list of pattern names.

To set the default for every build in the session, pass the same JSON to the server with
`--required-settings JSON`. This option requires `--no-existing-logic`. If you pass
`required_settings` to a server running without `--no-existing-logic`, the server rejects the call
and reports invalid arguments. The server merges each call's `required_settings` with the session
default. It takes the union of the epilogue patterns and reports an error if the call and the
default pin the same parameter to different values.

If `name` is a kernel parameter that you can pin, Kintsugi adds a `name=value` pair from the
[request description](requests.md) to the required kernel parameters. For example, `StreamK=3` pins
the Stream-K mode to 3.

The Python functions `build_all` and `synthesize` accept the settings through `always_on`, while the
driver accepts repeated `--pin` and `--attach` options.

```
python3 -m kintsugi.advisor.zeroshot.driver --arch A --out DIR [--type L]... [--pin NAME=VALUE]... [--attach PATTERN|shipped]...
```

The driver refuses to write to a nonempty `--out` directory.

Before a build starts, Kintsugi checks the settings for the following errors.

- The settings contain an unknown member, kernel parameter, or epilogue pattern.
- A pin specifies a noninteger value or an integer outside the allowed set for that parameter.
- `epilogue` is neither `"shipped"` nor a list of pattern names.
- The settings include `BiasDataTypeList` without `UseBias`.

For any of these errors, the Python parser raises `AlwaysOnError` and the MCP server reports invalid
arguments.

`kintsugi_capabilities` reports the server's default, the kernel parameters that can be pinned, and
the epilogue features with their fields.

## Required kernel parameters

You can pin `StreamK` to any value that TensileLite accepts (0, 3, 4, or 5) and `UseDualFMAC` to 0
or 1.

Unless you pin `StreamK`, Kintsugi searches MI and MAC kernels with Stream-K disabled or set to
mode 3, 4, or 5. When Stream-K is disabled, `GlobalSplitU` is -1. The base starting kernels have
Stream-K disabled, and the search for each mode begins with
[legal parent kernels](kernel-space.md). If you pin `StreamK`, every kernel uses the pinned value.

To build a library with dual issue disabled, pass `--pin UseDualFMAC=0` to the driver. Use the same
seed for the pinned build and the default build so that their kernels, parameter sets, and macro
tiles match. Then time the two libraries against each other to measure the effect of dual issue.

### Pin enforcement

Kintsugi sets the pin on every MI and MAC candidate before TensileLite derives the kernel, so the
legality check, the MAP-Elites search, and Origami's ranking all use the pinned value. A `StreamK`
pin also applies to the probes that determine what the target accepts. Kintsugi omits a
`UseDualFMAC` pin from those probes, because that pin must not change the search.

Before and after attaching epilogue features, Kintsugi checks that the runtime and Origami both read
the pinned value from every selected kernel. If TensileLite drops the pinned value during
derivation, Kintsugi rejects the candidate immediately. This happens, for example, with dual issue
on an odd thread tile.

Because Kintsugi never drops a pin, the build fails for any type that has no legal starting kernel
with the pinned value. The error identifies the pin, and the job records the failure for that type
under `required_settings.unmet`.

## Required epilogue features

To request specific epilogue features, list their pattern names in `epilogue`. Set `epilogue` to
`"shipped"` to request every pattern that `kintsugi_capabilities` reports.

- The `Activation` pattern sets both `Activation` and `ActivationType`.
- If you request `BiasDataTypeList`, you must also request `UseBias`.
- For scaling, you can request `UseScaleAlphaVec`, `UseScaleAB`, or `UseScaleCD`.

If the build's settings require no epilogue features, Kintsugi runs the
[default epilogue probe](legality.md#epilogue) for each type and layout before the search. For each
combination, it either uses the entire default epilogue or omits it. When a pattern is required, the
build skips that probe and synthesizes the type without the default epilogue, so the patterns cannot
influence selection. Origami does not model these patterns, and the cost calculation excludes them.
If you specify a fusion as a request field, Kintsugi rejects it and directs you to
`required_settings`.

### Evidence from shipped logic

For each type, Kintsugi gets the pattern values from
[shipped_patterns.json](../../advisor/zeroshot/shipped_patterns.json), a survey of headers in
shipped logic files. The survey is checked into the repository as data, and CMake installs it. To
regenerate the survey offline, run the following command.

```
python3 -m kintsugi.advisor.zeroshot.always_on LOGIC_ROOT
```

The evidence in the survey is indexed by the `ArchitectureName` of each surveyed file. Kintsugi
searches the survey first for evidence from the target's Origami libraries and then for evidence
from the target's other logic. If neither source matches, it uses the survey results for all shipped
logic. Each library record identifies the source that was used.

The worker's [read guard](read-guard.md) makes an exception for `shipped_patterns.json` only, so
synthesis never reads a logic tree.

### Attachment

After kernel selection, Kintsugi uses the evidence to determine which requested patterns to enable
for the type. It builds the problem type with all those patterns and derives every selected kernel
again. If the combination fails, Kintsugi adds one pattern at a time and keeps each one that
TensileLite accepts.

Kintsugi rejects a pattern if it makes any selected kernel illegal or changes a field that defines
the kernel's tile or schedule. The module's `TILE_FIELDS` list includes the tile, `DepthU`, the
instruction, and the Stream-K mode.

Kintsugi omits rejected patterns and records the reasons for each library under
`required_settings.refused`. Each refusal also appears under `required_settings.unmet` in the job
record. If Kintsugi attaches none of the requested patterns, it writes the library without an
epilogue.

After attachment, the resulting problem type determines the name and the header of the logic file.
Each kernel record contains the legality result of the second derivation and retains the digest of
the first as `search_certificate_sha256`. The `epilogue` entry of the library record reflects the
attachment.

### Attached scaling and scaled forms

Attaching `UseScaleAB` or `UseScaleCD` adds scaling support to the base type's library. The
[scaled form](request-forms.md) has its own library, which Kintsugi must generate if a request
includes `scale_ab` or a job lists that form in `variants`.

The [problem-type coverage check](coverage-check.md) accepts an attached header only if the job
requested the pattern and the header uses the exact value that the target's evidence specifies for
the library's types.

## Related pages

- [Design decisions and enforcement](design-decisions.md)
- [Kernel space](kernel-space.md)
- [Legality](legality.md)
- [Request forms](request-forms.md)
- [Coverage check](coverage-check.md)
- [Requests](requests.md)
- [Read guard](read-guard.md)
