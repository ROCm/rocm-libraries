# Structural edits

A structural edit changes a kernel parameter stored in a logic file. The runtime cannot override
that parameter at launch, so you need to patch the file and rebuild the library to try a
different value. Kintsugi checks the edit with TensileLite's generator and uses Origami to
forecast its effect. If the generator accepts the edit, `patch` can write a diff or the patched
logic file. Kintsugi never measures a structural edit, and `run` never queues, measures, or
exports one.

Set `$logic` as in [Getting started](getting-started.md#planning-edits-for-a-shipped-logic-file) and run the
commands from `projects/hipblaslt/utilities`.

## Structure plan

`structure` checks each kernel that an exact row selects. For every parameter in
[`structural_parameters.json`](../../../tensilelite/tensilelite/Kintsugi/structural_parameters.json),
it tries the values next to the one stored in the logic file. It loads each value with the same
TensileLite library loader that a rebuild uses, so the generator itself decides whether the value
is legal.

The plan that `structure` writes includes a copy of the table in `structural_parameters.json`,
which assigns every structural parameter to one of four groups.

| Group | Description | Examples |
| --- | --- | --- |
| Geometry | These parameters set the number of matrix-instruction blocks per wave, the number of waves per workgroup, and the summation depth. The stored value of `WorkGroup` depends on the wave group. | `MIWaveTile`, `MIWaveGroup`, `DepthU` |
| Memory path | For transfers from global memory to the LDS and the registers, these parameters control prefetch distances, direct loads, LDS buffers and padding, and read vector widths. | `PrefetchGlobalRead`, `DirectToLds`, `1LDSBuffer` |
| Scheduling | These parameters control how the kernel interleaves reads, writes, and matrix instructions within a loop iteration. They also set the staggered starting offsets along the summation dimension. | `ScheduleIterAlg`, `StaggerU` |
| Dispatch | The launch arguments stored in the logic file distribute workgroups across accelerator complexes and determine the order of the workgroups in a split. | `WorkGroupMappingXCC`, `GlobalSplitUCoalesced` |

An edit to a dispatch parameter leaves the kernel binary unchanged. You still need to rebuild the
library to test the edit, because neither the runtime nor `hipblaslt-bench` can override dispatch
parameters at launch.

The plan records the following for each value that `structure` tries.

| Fact | Description |
| --- | --- |
| Verdict | The generator accepts the value or refuses it with a reason, such as `Kernel Uses 82432 > 65536 bytes of LDS`. |
| Derived quantities | TensileLite recomputes the macro tile, depth, thread count per workgroup, number of loop iterations, and LDS usage. `structure` reports the LDS usage in bytes against the device limit. |
| Companions | Some edits are legal only when TensileLite also recomputes other values, such as a vector width. The plan lists those values and explains why the edit fails without them. |
| Rebuild | The plan shows whether the rebuild compiles a new kernel or only stores a launch argument. |
| Forecast | Origami produces one forecast for each exact row where the model reads a changed field. If the model reads none of the changed fields, the edit stays unmeasured and `structure` records the reason. |

Pass `--no-forecast` to replay the parameter values without calling the scorer. The forecast uses
the CU count that HIP reports for the device. If the logic file omits `CUCount`, pass that count
with `--compute-units`. [Structural planner](planner/structural-planner.md) describes how the
generator replays an edit, which companion values TensileLite recomputes, and which neighboring
values `structure` tries for each parameter.

## Patching and rebuilding

The last command, `invoke build`, needs a ROCm build environment.

```sh
python3 -m kintsugi structure --logic "$logic" --output structure.json
python3 -m kintsugi patch --logic "$logic" --solution 0 --set 'MIWaveTile=[2,8]' --diff ../../../edit.patch
(cd ../../.. && git apply edit.patch)   # the diff names paths from the repository root
(cd .. && invoke build -ca gfx942 -f 'gfx942/Equality/*')
```

`--solution` selects a solution by its index in the logic file. `patch` parses each `--set` value
as YAML, and you can repeat `--set` to change several parameters as one edit.

Use `--diff FILE` to save the diff. To write the patched logic, use `--output FILE` for a new
file or `--in-place` to rewrite the logic file itself. If you omit these output options, `patch`
prints the diff to standard output. Pass `--json` to print the whole verdict.

Before deciding whether to keep the patch, use `hipblaslt-bench` to time the rebuilt kernel on
the exact rows that select it.

## Patch guarantees

`patch` asks the generator to validate the exact edit that you specify. If the generator accepts
it, `patch` rewrites only the lines for the changed fields and reloads the patched file to verify
the derived values. If the generator refuses the edit, `patch` reports the reason and exits with
code `3`. It never writes an invalid file.

By default, `patch` assigns a new `SolutionUID` to the edited solution because no overlay row was
measured on it. Pass `--keep-uid` to keep the original `SolutionUID`.

## Limitations

A legal verdict means only that TensileLite can derive the kernel. Rebuild the library to check
that the kernel assembles, and run the hipBLASLt tests to check that it computes correctly.
Since Kintsugi never measures structural edits, time the rebuilt kernel to find out whether it
runs faster.

`structure` varies one parameter at a time and tries the values next to the stored one. With
`patch`, you can change several parameters in one edit and choose any registered value for each.

## Related pages

- [Structural planner](planner/structural-planner.md)
- [Parameter space](parameter-space.md)
- [Optimization graph](optimization-graph.md)
- [Adding a parameter](planner/adding-a-parameter.md)
- [Runtime edits](runtime-edits.md)
