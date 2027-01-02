# Launch planner

For each exact row in a logic file, the launch planner proposes runtime edits for the selected
kernel. TensileLite's generator checks each proposed override, and the planner records the
results in a `kintsugi.candidates/1` plan. The utility can then
[forecast, time, and export](../runtime-edits.md) the proposed edits.

## Proposed edits

hipBLASLt can override a few solution parameters when it launches an existing kernel, and
[`tunable_parameters.json`](../../../../tensilelite/tensilelite/Kintsugi/tunable_parameters.json)
lists them. A runtime edit changes one of these parameters without recompiling anything. The
[structural planner](structural-planner.md) covers the parameters that hipBLASLt cannot
override at launch.

Only `ExactLogic` rows produce candidates. For each exact row, the planner proposes one edit
per parameter for the solution that the row selects. For each parameter in the table, it
proposes the `neutral` value, which disables the corresponding mechanism. If the kernel already
uses that value, the planner proposes the `alternative` from the same entry. It skips a
parameter whose value would stay the same.

If any flag listed in the entry's `blocked_by` field is true, the planner skips the override
and records the row and the name of the flag in `unresolved`. Otherwise, the kernel must
advertise support for the override in its internal support parameters. A `directional`
parameter is the exception, since the planner proposes its edit without that support and sets
`runtime_expressible` to false.

## Running the planner

Run the planner from `projects/hipblaslt/tensilelite` on a logic file inside this Git checkout.

```sh
logic=tensilelite/Kintsugi/tests/fixtures/gfx942.yaml
python3 -m tensilelite.Kintsugi "$logic" --compute-units 304 --target WorkGroupMapping=4
```

`--target NAME=VALUE` replaces the planner's proposal for one parameter with an integer that you
choose. You can repeat `--target` for different parameter names, and the planner still proposes
edits for the remaining parameters.

Use `--compute-units` to supply the CU count that HIP reports for the device. The planner uses
that count only if the logic file omits `CUCount`.

The planner writes the JSON plan to stdout or to the file specified by `-o FILE`, and the
generator's own output goes to stderr. `python3 -m tensilelite.Kintsugi --help` prints the
arguments. From Python, call `plan_candidates`, which takes the same inputs and returns the plan
as a dictionary.

The utility's `candidates` and `run` commands both call the launch planner to propose
[runtime edits](../runtime-edits.md).

## Legality check

The planner loads the logic file and applies its defaults just as TensileLite does when it
creates a library. The loader queries the ROCm compiler with the file's `ArchitectureName`, so
you can run the check without a matching GPU. It reads the sizes in each exact row as M, N,
batch, and K, and it rejects the file if `IndexOrder` specifies a different order.

As a control, the planner asks TensileLite to derive each selected solution again from its
stored parameters before it applies any edits to that solution. If TensileLite marks the
solution invalid or cannot derive it again, the planner skips it and records the reason for
each affected row in `unresolved`. The same rule applies to handwritten kernels, which
TensileLite never derives, and to solutions that set `NoReject`, which turns every rejection
into a pass. The planner also skips solutions without a `SolutionUID`.

For each edit, the planner starts from the same stored solution, sets the proposed value, and
asks TensileLite to derive the parameters again. It runs this replay once per distinct starting
value, however many exact rows the file contains.
[`legality.py`](../../../../tensilelite/tensilelite/Kintsugi/legality.py) implements the replay.

An edit is `legal` when TensileLite derives a valid kernel and keeps the requested value. If the
generator invalidates the solution, the planner copies the generator's messages into
`reject_reasons`. If the generator replaces the requested value with another, the edit is not
legal either, and its reason includes the value that the generator chose. For each legal edit,
`derived_changes` records the old and new values of every other solution field that the edit
affects.

Even for a `legal` edit, you need a measurement to determine whether the kernel launches
successfully with the override and whether it runs faster. The separate `runtime_expressible`
flag indicates whether the solution advertises support for the override.

The `direction` of an edit is `removal` when a directional parameter goes to its neutral value
and `addition` when it leaves that value. Every other edit is a `change`.

## Plan format

Each `kintsugi.candidates/1` plan covers one logic file and records its architecture, its
problem type, and its CU count if known.

`source` binds the plan to the logic file and the checkout. It records the file's
repository-relative path and SHA-256, the Git revision of the checkout, and the
`tensilelite_dirty` flag. The flag is true if TensileLite's sources or build definitions
contain tracked changes or untracked files that Git does not ignore. The planner hashes the
logic file separately. To record the revision and the flag, it needs a Git checkout with a
committed `HEAD`. `legality_scope` is `generator_only`, which means that every verdict in the
plan comes from TensileLite's generator.

The planner orders the independent entries in `edits` first by exact row and then by each
parameter's position in the table. Each edit records the problem sizes, the incumbent
solution's identity and names, and the results of the check. For each row that the planner
cannot resolve, `unresolved` records a reason per parameter.

Because `exact_index` and `solution_index` refer to zero-based positions in the logic file, do
not use them to index an installed library.

The planner computes an edit's `id` by applying SHA-256 to the canonical JSON encoding of
`logic_sha256`, `exact_index`, `solution_index`, `param`, `from`, and `to`. Because the `id`
identifies the proposal, it stays the same across runs and measurements.

You can inspect the groups in `equivalence` to see which solutions in the logic file share a
compiled code object or an active signature. The active signature is a digest of the kernel's
compilation key and the solution state that TensileLite reads during derivation or uses to
generate code. The planner excludes solutions without a signature from all groups.

A group is not proof that its kernels are interchangeable, and the planner never substitutes
one solution for another. For each solution in the logic file, `solution_fingerprints` returns
the information that the planner uses to determine group membership. If you have the compiled
code objects, you can pass their paths to `solution_fingerprints`.

## Automatic splits

For a kernel stored with `GlobalSplitU: -1`, hipBLASLt chooses the split at launch. The planner
uses Origami's grid selection to compute a starting value for the edit from the kernel's macro
tile and `DepthU`, the exact problem, and the device. Origami's `select_reduction` chooses the
reduction, and `select_grid_size` returns the corresponding grid. The planner sets `from` to the
number of workgroups per tile in that grid and records `[-1, from]` in
`derived_changes.AutoGSU`.

At launch, hipBLASLt computes its own split in `ContractionSolution::calculateAutoGSU`, so the
result can differ from Origami's choice. Origami keeps eight `DepthU` steps per split and stays
within the CU count, while the runtime keeps three steps per split and also applies its launch
limits.

The utility times the incumbent kernel with and without the override. The baseline uses
hipBLASLt's own split, so the comparison is unaffected when Origami chooses a different split.

The planner targets 2 when `from` is 1 and targets 1 when `from` exceeds 1. It derives
`direction` from the starting value and the target. If Origami chooses one workgroup per tile
but hipBLASLt chooses more, the planner classifies the edit as an `addition` even though the
runtime already splits the work.

### Requirements

To resolve an automatic split, the planner needs the device's CU count and Origami's Python
package.

The planner reads the count from `CUCount` in the logic file. If the file omits `CUCount`,
supply the count with `--compute-units N`. This is the count that HIP reports for the device
(`multiProcessorCount`), which `hipblaslt-bench` prints as `CUs`. The planner always applies
Origami's conversion ratio for the target architecture to HIP's count before it passes the
result to Origami. The two counts are equal on gfx90a, gfx942, and gfx950. On RDNA, HIP reports
one processor per two CUs. When HIP reports 32 processors on gfx1201, the planner passes 64 CUs
to Origami.

The planner reads the conversion ratio from `hardware_t.get_simds_per_cu` and
`hardware_t.OCCUPANCY_SIMDS`, so
[build the `origami` Python package](#installing-origamis-python-package) from a checkout that
provides both members.

If the CU count or `origami` is missing, the planner records the row and the reason in
`unresolved` and guesses nothing. If `origami` lacks either member, the planner lists the
row in `unresolved` and reports that the package is too old.

The planner calls Origami only for ordinary GEMM kernels that do not use Stream-K. It passes
Origami the kernel's macro tile, `DepthU`, the data types of A and the matrix instruction, the
architecture from the solution's ISA, and the converted CU count. The call omits the kernel's
reduction (`GlobalSplitUAlgorithm`), its workgroup size, and the caller's workspace. Origami
has no hardware table for some architectures and no name for some data types. The planner lists
the rows of such kernels in `unresolved`.

An entry in the parameter table can specify a resolver in `automatic_resolver`.
[`automatic.py`](../../../../tensilelite/tensilelite/Kintsugi/automatic.py) implements the
resolver for `GlobalSplitU`. The planner leaves an automatic value unresolved unless the
parameter has a resolver and the library type is `Equality`, `GridBased`, or `MeshBased`.

### Workspace check

For `GlobalSplitU: -1`, the utility's advisor uses the same Origami split as the planner. When
a request specifies a workspace limit, the advisor compares it with the workspace required for
the kernel's split. If the runtime chooses a larger split than Origami, the advisor
underestimates the workspace requirement. It can then accept a kernel that the runtime rejects,
but only if the tile and CU count are large enough for the split workspace to reach the
requested limit. No shipped kernel with an automatic split reaches the default workspace limit
of 128 MiB.

### Installing Origami's Python package

To build the Python package in `bindings/python/rocm-origami`, you need Python 3.11 or later,
CMake 3.26 or later, ROCm with HIP, and an installed copy of the Origami shared library.
Activate a virtual environment so that `$VIRTUAL_ENV` points to it, then run these commands
from the repository root.

```sh
cmake -S shared/origami -B build/origami -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_LIBDIR=lib
cmake --build build/origami --parallel
cmake --install build/origami --prefix "$VIRTUAL_ENV"
CMAKE_PREFIX_PATH="$VIRTUAL_ENV:${ROCM_PATH:-/opt/rocm}" python -m pip install ./bindings/python/rocm-origami
python -c "import origami; print(origami.select_grid_size, origami.hardware_t.get_simds_per_cu)"
```

Installing the native Origami library under `$VIRTUAL_ENV` lets the Python extension find
`liborigami` without `LD_LIBRARY_PATH`. The planner itself builds nothing for this.

If you also build `origami-score`, use the same Origami build for the Python package and the
scorer. A process that loads both must use a single `liborigami` built with the scorer option,
because the library otherwise lacks symbols that `origami-score` requires. To build the scorer
at `build/origami/origami-score`, add
`-DORIGAMI_BUILD_EDIT_DELTA_CLI=ON -DPython_EXECUTABLE="$VIRTUAL_ENV/bin/python"` to the first
CMake command.

The last command raises `AttributeError` if the Python bindings in your checkout lack
`hardware_t.get_simds_per_cu`. Rebuild and install `origami` from a checkout that provides both
required members.

## Related pages

- [Planner overview](overview.md)
- [Runtime edits](../runtime-edits.md)
- [Adding a parameter](adding-a-parameter.md)
- [Structural planner](structural-planner.md)
- [API reference](../api-reference.md)
