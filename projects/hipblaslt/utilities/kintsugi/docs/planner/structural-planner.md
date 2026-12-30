# Structural planner

The structural planner checks changes to stored kernel parameters that hipBLASLt cannot
override at launch. It replays each edit with the TensileLite code that derives kernel state
during library creation. From the result, it determines whether the edit is legal and which
fields to patch. `plan_structure` returns a `kintsugi.structure/1` plan for one logic file,
while `evaluate_edit` returns a `kintsugi.structural-edit/1` verdict for the requested edit.

## Structural parameters

Structural parameters include those that set a solution's tile geometry, memory path, and
scheduling. To change even one structural parameter, you must patch the logic file and rebuild
the library.
[`structural_parameters.json`](../../../../tensilelite/tensilelite/Kintsugi/structural_parameters.json)
lists each structural parameter, its group, and its policy for choosing neighboring values. The
planner refuses to load the table if it includes a parameter that hipBLASLt can override at
launch.

## Running the planner

For each kernel selected by an exact row, `plan_structure` tries neighboring values for every
structural parameter. To test specific values for one stored solution, call `evaluate_edit`. If
you pass several parameters, the planner tests those changes together as one edit. Run this
example from `projects/hipblaslt/tensilelite`.

```python
from tensilelite.Kintsugi import evaluate_edit, plan_structure

logic = "tensilelite/Kintsugi/tests/fixtures/gfx942.yaml"
plan = plan_structure(logic)                                  # kintsugi.structure/1
verdict = evaluate_edit(logic, 0, {"PrefetchGlobalRead": 1})  # kintsugi.structural-edit/1
```

The utility's `structure` and `patch` commands call these functions.
[Structural edits](../structural-edits.md) describes how to plan and forecast an edit, patch
the logic file, and rebuild the library.

## Replay through library creation

Although the logic file stores each solution's derived state, TensileLite recomputes that state
from the stored fields when it creates the library. For each candidate, the planner sets the
proposed value in a copy of the logic file. It then loads only the edited entry with
`LibraryIO.parseLibraryLogicData`, the same loader that TensileLite uses during library
creation. The loader derives any missing fields just as it would during a rebuild.

A successful first load does not guarantee that the edit is legal.

| Outcome | Condition | Plan entry |
| --- | --- | --- |
| Refused | The load fails or invalidates the solution. | The planner traces the derivation to recover the generator's messages and records them in `reject_reasons`. One example is `Kernel Uses 74240 > 65536 bytes of LDS`. |
| Left out | The generator replaces the value or derives the stored kernel again. | The planner omits this value from the candidate list. |
| Legal | The first load succeeds, and TensileLite derives the same kernel when it reloads exactly the fields that the patched logic file would contain. | The plan records which fields to write or remove, which derived quantities change, and whether the kernel binary changes. |

If the second load derives a different kernel, the logic file cannot preserve the edit, so the
planner refuses it.

For a legal candidate, `changes` lists the stored fields to rewrite, and `removed` lists the
fields to delete. The planner compares the macro tile, depth, threads per workgroup, LDS usage
in bytes, and loop iteration count before and after the edit. Only the quantities that change
appear in `quantities`. `kernel_changed` is true if the kernel binary changes and false if the
edit affects only a stored value.

`lds` records the kernel's LDS usage and the device limit in bytes. The planner includes `lds`
even when it refuses a candidate for exceeding that limit.

The planner cannot replay some solutions alone. A solution may fail to load on its own, store a
value of a type that library creation refuses, or load differently in isolation than it does in
the full logic file. For each such solution, the planner records a `reason` and no candidates.

[`structure.py`](../../../../tensilelite/tensilelite/Kintsugi/structure.py) implements the
replay.

## Companions

A companion is a stored value, such as a vector width, that the generator computes when the
corresponding parameter is set to automatic. Some edits are legal only if the generator
recomputes a companion.

If the generator rejects an edit with the companions pinned to their stored values, the planner
releases them and retries the edit once. The candidate is legal if the retry succeeds. `closure`
records the old and new values of each companion that changed, while `pinned_reject_reasons`
records why the generator rejected the edit with the companions pinned.

The generator sets `MIWaveTile` and `MIWaveGroup` together with the matrix instruction and the
keys written during its conversion. The planner never releases these fields, but it can release
`DepthU`.

The planner edits `MIWaveTile` and `MIWaveGroup` through `matrixInstructionToMIParameters`, so
the stored `WorkGroup` always follows the new geometry.

## Candidate values

`plan_structure` does not search the parameter space. For each structural parameter, it uses
the `neighbors` policy in `structural_parameters.json` to choose alternatives to the stored
value.

| Policy | Candidates |
| --- | --- |
| `registry` | Every other value that TensileLite registers for the architecture |
| `adjacent` | The nearest registered value on each side of the stored one |
| `scale` | Registered values obtained by multiplying the stored value by one half, three quarters, one and a half, or two |
| `wave_tile` | Tiles with M or N halved, reduced by one, increased by one, or doubled |
| `wave_group` | Groups with M or N halved or doubled, plus the swapped group and reshapes that preserve the thread count |
| `none` | No value |

`evaluate_edit` ignores the `neighbors` policy. For any structural parameter, including one
whose policy is `none`, you can request any other value that TensileLite registers for the
architecture. `evaluate_edit` raises `ValueError` if TensileLite has not registered the value
for the architecture, if the solution already stores that value, or if TensileLite derives the
stored kernel again from the edited fields.

## Checking a patched file

The utility calls `check_patched` with the exact bytes it is about to write to the patched
logic file. The function loads those bytes with the same code that TensileLite uses during
library creation. Unless the solution remains valid and TensileLite derives every value that
the edit expects, `check_patched` raises `ValueError` and the utility does not write the file.

## Plan format

A `kintsugi.structure/1` plan records the architecture, CU count, and problem type for one
logic file. As in a [launch plan](launch-planner.md#plan-format), `source` binds the plan to
the logic file and the checkout. It also records whether the file stores its logic as a mapping
or a list.

`rows` lists every exact row with its problem sizes and the solution that it selects. The plan
also contains the structural table, including the group labels and derived quantities. For each
parameter, the table lists its label and description along with its policy and registered
values.

`solutions` groups the exact rows into one entry per selected solution. Along with the
solution's derived quantities, `lds`, and companions, each entry records the stored value and
candidates for each parameter. If the planner skips a solution or one of its parameters during
replay, `reason` explains why.

As with launch edits, the planner assigns an `id` to each proposal. For a structural candidate,
it computes `id` by applying SHA-256 to the canonical JSON encoding of `logic_sha256`,
`solution_index`, `param`, `from`, and `to`.

A `kintsugi.structural-edit/1` document describes one requested edit using the same candidate
fields as a structural plan. It includes `source` and the rows that select the solution, and it
records both the stored and requested values for each edited parameter.

## Limitations

A legal verdict means that TensileLite can derive the kernel from the patched fields. The
planner never builds or measures the edited kernel, so the verdict cannot tell you whether the
kernel assembles, computes correctly, or runs faster. Rebuild the library, run the hipBLASLt
tests, and time the result.

`plan_structure` varies one parameter of one kernel at a time according to that parameter's
`neighbors` policy, so it does not search the parameter space. For broader questions about a
single kernel, use the [parameter space oracle](parameter-space.md), which derives each
request's state from the same structural replay.

## Related pages

- [Planner overview](overview.md)
- [Structural edits](../structural-edits.md)
- [Planner parameter space](parameter-space.md)
- [Adding a parameter](adding-a-parameter.md)
- [API reference](../api-reference.md)
