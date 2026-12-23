# Solution UID foundation

`SolutionUID` is a 64-bit identifier for a hipBLASLt/TensileLite solution. A
UID is stable once it is stored in logic YAML. Tensile and
`TensileMergeLibrary` claim UIDs in the files they write. Geko draws new UIDs on
every export, including for solutions copied from Origami, so the UIDs in
`final_libs` and `full_libs` change from run to run. A Geko UID becomes stable
only after `TensileMergeLibrary` merges it into the library.

Library generation decodes a stored UID and stores it in runtime metadata. When
the YAML has no UID, generation assigns one for that build without updating the
YAML, so rebuilding can produce a different UID. Loading older prebuilt metadata
with no UID leaves the runtime value at zero. Runtime selection by UID is a
later migration step.

## Solution indices and the UID

A solution has three numbers:

- `SolutionIndex` in logic YAML is the solution's position in that file. Every
  file starts at 0, and the file's size table refers to solutions by this
  position. Tuning, `TensileMergeLibrary`, and Geko renumber it when they add,
  remove, or copy solutions.
- The solution index used by `hipblaslt-bench --solution_index` and
  `getIndexFromAlgo` is not stored in logic YAML. Each `TensileCreateLibrary`
  run assigns it by numbering the solutions of every architecture and logic
  file in the build, and writes it only to that build's outputs. Adding,
  removing, or filtering logic files, or building a different set of
  architectures, can change it.
- `SolutionUID` is stored with the solution record and is not derived from
  either position, so renumbering leaves it unchanged. Generation needs no
  shared counter: the timestamp separates UIDs drawn in different
  milliseconds, and the 24 random bits make a collision within one millisecond
  unlikely. `test_solution_uid_uniqueness.py` (`tox -e logic-corpus`) fails on
  a duplicate UID in the shipped logic files, which catches the rare collision.

`TensileCreateLibrary` writes `MatchTable.yaml` unless it runs with
`--no-generate-solution-table`. It maps each
UID, as `0u` base62 text, to `[logic YAML path, SolutionIndex in that file]`.
It is written after the build has settled the UIDs, so a UID drawn for a
solution that stores none is the one in the table, and it lists the same
solutions as the per-architecture UID maps. The runtime UID maps are per
architecture, so one UID can name different logic locations in different
architectures; such a UID is left out of the table with a warning, because a
tool that reads the table could not tell which one ran. A build split by
architecture, such as `gfx1250;gfx1250-strict`, builds each part in its own
process: each part writes its table to `MatchTable.<arch>.part.yaml` in a
directory the parent makes for that build alone, and the parent merges them into
`MatchTable.yaml` after every part succeeds, then removes the directory. Two
builds started in the same directory therefore never read each other's parts.
`MatchTable.yaml` is written to a temporary file and renamed, so a reader sees a
whole table. Geko's
`library.operations.create` runs `TensileCreateLibrary` in the output
directory, so each build's table sits next to the library it describes, and
Geko reads the table of the library it benchmarked. Geko and `find_exact.py` read the UID that
`hipblaslt-bench --print_kernel_info` prints, then look it up in this table. A
`MatchTable.yaml` keyed by solution index, from an older build, is rejected;
build it again. QuickTune does not read the table: it records the printed UID,
or the solution index when the bench prints no UID. The Geko steps that
identify or replay a solution fail on bench output in which some or all GEMMs
ran a solution with no UID, such as a rocRoller or JIT kernel, because those
cannot be tuned by UID; steps that read only the timings accept it. `UpdateGrid` in
`find_exact.py` finds the solution the heuristic picks from the `TENSILE_DB`
debug log. The distance-table lookups (binary and naive search) and the
`GridBased` lookup print the selection on one line,
`Solution UID selected: <UID> at <m>, <n>, <b>, <k>`, with the UID in decimal,
not as `0u` text, and the table point it was matched at; the `Equality` and
`Range` lookups print none. Search a debug log for the decimal value. `UpdateGrid` replays the recorded bench command with
every recorded selector (`--algo_method`, `--solution_index`, `--solution_uid`,
`--requested_solution`) replaced by its own, and accepts a bench output with a
single measurement, for which the bench prints no `Winner:` block.

Columns that hold UIDs are named for them: Geko's `solutionUid` columns and
QuickTune's new `baseline_solution_uid` and `tuned_solution_uid`. A QuickTune
UID cell is empty when the bench prints no `--Solution UID:` line; the index
of this build is in `baseline_solution_idx` and `tuned_solution_idx`,
which also record `NO_SOLUTION` or `PARSE_ERROR` for a run with no result. The
`ExperimentalLibrary find-index` subcommand keeps its name and lists the
`--Solution UID:` lines. The `patch-logic` manifest of `ExperimentalLibrary`
has both a `solution_index` and a `solution_uid` column, so a row names its
solution in a logic file with or without UIDs.

Inputs that name solutions by index are rejected, with a message that says
how to regenerate them: Geko results with `solutionIdx` columns, a QuickTune
CSV with `*_solution_idx` but no `*_solution_uid` columns, a `MatchTable.yaml` keyed by index, and a
`find_exact.py` config with `AlgoMethod: index`. Geko deletes saved search
results that record no UID and benchmarks their GEMMs again, and benchmarks a
cached bench output again when it records no UID. Geko's pruning resolves the
UIDs `TensileCreateLibrary` drew for logic that records none through the
`MatchTable.yaml` of the cluster build.

The table is keyed by UID for every project that builds with TensileLite. Its
keys are stable across builds only where the logic YAML stores UIDs, as
hipBLASLt's does. For logic without them, such as hipSPARSELt's, the UIDs are
drawn for each build and name solutions only in the library built with them.

A UID is stable only while the YAML keeps it. Regenerating it with
`TensileGenerateUID`, or a tool that writes a new solution record instead of
copying the old one, gives the solution a new UID.

## Identifier format

```text
| 40 bits: milliseconds since 2026-01-01 UTC | 24 bits: OS randomness |
```

UIDs are generated by
`tensilelite/tensilelite/SolutionIdGen.py`. Internally, a UID remains an
unsigned 64-bit integer. Human-readable files and command-line output use an
unpadded base62 representation:

- the frozen alphabet is `0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz`;
- writers use the `0u` prefix; readers also accept `0U`;
- leading zero digits are forbidden, except that zero is written as `0u0`;
- values larger than `2^64 - 1` are rejected.

For example, decimal UID `200` is represented as `0u3E`. A UID is stored as
the optional, unquoted `SolutionUID` field immediately after the local
`SolutionIndex` in dict-format logic YAML:

```yaml
- SolutionIndex: 0
  SolutionUID: 0u3E
```

Decoding is explicit: a reader calls `decode_solution_uid` and then uses the
unsigned 64-bit value for identity, comparison, and mapping. New dict-format
files from LibraryLogic (tuning) and TensileMergeLibrary keep `SolutionUID`
immediately after `SolutionIndex`. Legacy list-format files keep keys in their
existing alphabetical layout, so `SolutionUID` follows `SolutionNameMin`.

## Regenerate a UID

To replace one solution's UID after a duplicate is reported:

```bash
cd projects/hipblaslt/tensilelite
python3 -m tensilelite.TensileGenerateUID path/to/logic.yaml --index 5 --inplace
```

`--index` is the solution's local `SolutionIndex` in that YAML file. Without
`--inplace`, the command prints the new canonical `0u` UID without modifying
the file.

`--index --inplace` rewrites the whole file in the LibraryLogic layout, so it
can reorder keys in other solutions too, and it rejects list-format files. Use
it to replace one duplicate UID in a file already in that layout, and check the
diff. To add UIDs without touching any other line, use `--fill-missing` below.

## Fill in missing UIDs

The logic-corpus lane requires a UID on every solution. To add the missing
ones:

```bash
cd projects/hipblaslt/tensilelite
python3 -m tensilelite.TensileGenerateUID --fill-missing \
  --corpus ../library/src/amd_detail/rocblaslt/src/Tensile/Logic \
  path/to/logic.yaml [more.yaml ...]
```

The command only inserts `SolutionUID` lines and changes no other line. Each
new UID goes where the rules above put it: right after `SolutionIndex` in a
dict-format file, and right after `SolutionNameMin` in a list-format file.
It is unique against the
UIDs already in the given files and, with `--corpus`, every `*.yaml` under that
directory. Solutions that already have a `SolutionUID` keep it, even a zero or
malformed one; use `--index` to replace those.

One Tensile process gives every solution it writes a UID that is unique in that
run. A solution keeps its UID when the UID is non-zero, well-formed, and not
used yet in the run. A missing, zero, malformed, or colliding UID is replaced
with a new one. A normal tuning config builds its solutions from parameters, so
they carry no UID, and every winner in `3_LibraryLogic` gets a new one. Only
`TensileRetuneLibrary`, which benchmarks the solutions of an existing logic file
again, keeps their stored UIDs. When the tuned file is merged,
`TensileMergeLibrary` matches solutions by `SolutionNameMin`. A kernel the
library already has keeps the library's solution and its UID, so a UID copied
out of `3_LibraryLogic` after a normal tuning run ships only for a kernel the
merge adds as new. In each output file, a UID that is non-zero, well-formed,
and not used yet in that file is kept, and a missing, zero, malformed, or
colliding UID is replaced, including on solutions that came from the base file.
An incremental file with no base file of the same name is written the same
way, in the LibraryLogic layout, so a file not already in that layout is
reordered; it is copied byte for byte when none of its UIDs needs replacing. A
MeshBased file with a `.csv.xz` companion is copied unchanged. Input files are
left unchanged unless the output path is one of them. The merge does not
compare UIDs across output files. When library generation reads a logic file
whose solution has no `SolutionUID`, it assigns a UID for that build only and
does not write it back to the file. Uniqueness across the shipped logic tree
is checked by `test_solution_uid_uniqueness.py` in the logic-corpus lane
(`tox -e logic-corpus`), and `TensileCreateLibrary` fails when one
architecture's assembled library holds a stored UID that is zero or maps to
two solution indices. The error names the logic file of each solution. A UID
assigned for the build that matches a UID already in that architecture's
library is drawn again, so logic files without stored UIDs, such as
hipSPARSELt's, build as before.

## Runtime lookup

For each architecture, `TensileCreateLibrary` writes the map from UID to
solution index of the assembled library, lazy libraries included, to
`TensileLiteLibrary_lazy_<arch>_UidMapping` next to the other library files.
`MasterSolutionLibrary::getSolutionByUid` loads that file the first time it is
called, then resolves the index like `getSolutionByIndex`. It returns null when
the UID is not in the map, and when the file is absent or fails to load;
`uidMappingStatus()` tells those cases apart, and a failed load is not retried
for the life of the process. It also returns null when the solution at the
mapped index stores another UID, as with a map left from another build of the
same architecture, so a stale map never runs another kernel. JIT kernels are
not in the map, so a lookup never returns them. A registered local kernel is
found by the UID it kept at registration, before the map is consulted (see
below).

The public extension API exposes this lookup. `hipblaslt_ext::getUidFromAlgo`
returns the UID of an algo, and `hipblaslt_ext::getAlgosFromUid` returns the
algos of a list of UIDs, so a caller can store a UID and resolve it in a later
build. That holds for a UID stored in the logic YAML; a UID assigned at build
time, for a file that stores none, can change on rebuild.

An algo holds both. Bytes 0-3 are the solution index in this build of the
library, which is what every call that takes an algo runs, and they name
another solution, or none, in another build. Bytes 8-15 hold the UID, and bit 1
of byte 4 says they do. The algos that the heuristic, `getAllAlgos`,
`getAlgosFromIndex` and `getAlgosFromUid` return store the UID of their
solution, and `getUidFromAlgo` returns it without a lookup. For an algo that
stores none, such as one from an earlier build or one built by writing only
bytes 0-3, `getUidFromAlgo` looks the UID up from the index. To keep a
solution across builds, keep its UID and get the algo again with
`getAlgosFromUid`, not the algo's bytes. A JIT kernel and a rocRoller algo
store no UID. `getIndexFromAlgo`, `getAlgosFromIndex` and everything else that
takes an algo work as before.

A kernel registered with `hipblasLtLocalKernelRegister` keeps the UID its
payload's library file gives it, which TensileCreateLibrary writes for every
solution, unless that UID already names a solution: one of the shipped library
for the device's architecture, or a kernel registered earlier in the process.
The first solution registered with a UID keeps it; any later one keeps none and
is found by index only. A payload copied from the shipped library therefore
keeps no UIDs. Without the architecture's UID map no shipped UID can be ruled
out, so no registered kernel keeps a UID. A kernel that kept its UID is found by
`getAlgosFromUid`, on the devices it can run on, and its algos store the UID.
With `HIPBLASLT_LOCAL_KERNEL_LIBRARY`, "earlier" is across all processes:
registration saves the payload, then registers it together with what other
processes saved before it, in the order they were saved, and a later process
registers the saved payloads in that order. So every process that loads the
library gives a UID to the same kernel, and a UID saved in one process finds
that kernel in the next. A process that skips a saved payload because its files
are missing or damaged, or that cannot read the library back, would otherwise
give that payload's UIDs to later kernels, which a process that loads it gives
to its own. So the kernels it registers after the skipped payload keep no UID
and reserve theirs: those UIDs find no kernel in that process, no kernel
registered later there keeps them, and the kernels still work by index. Once the
skipped payload loads, through `hipblasLtLocalKernelRefresh` or in a new
process, it keeps the UIDs not reserved. Likewise, when the journal is replaced
(deleted and written again), a process that read the old one cannot tell which
kernel the new one gives a UID to, so when it reads the new journal, the kernels
it registered before give up their UIDs, which stay reserved. A local kernel's
UID is always looked up, so `getUidFromAlgo` reports 0 for it then, even for an
algo returned earlier. Payloads are saved per kind of device,
so all this holds for processes whose devices are of one kind, as local kernels
require. As for
any UID, it stays the same across rebuilds of the payload only if the logic
YAML it is built from stores it.

A UID that is neither in the UID map nor kept by a registered kernel, including
zero, has no result and makes the call return `HIPBLAS_STATUS_INVALID_VALUE`;
the results of the UIDs that were found are still returned. `getAlgosFromUid`
never returns a JIT kernel, and a payload UID a registered kernel did not keep
resolves to the solution that has it, if any: a shipped one, or a kernel
registered earlier that kept it. When no UID map is
loaded, because the library has none (a library built with
`HIPBLASLT_ENABLE_LAZY_LOAD=OFF` never has one) or it failed to load, no UID
can be found, and the call returns `HIPBLAS_STATUS_NOT_SUPPORTED` with no
results; an empty list checks for that. Each result has a `workspaceSize` of 0
and its algo sets no workspace limit, since no problem is given; use the size
`matmulIsAlgoSupported` returns. The first call reads the architecture's UID
map, which has one entry per shipped solution.

A process loads one library, for the architecture of the first device it
initializes, so UIDs can be looked up only for devices of that architecture.
With a handle on a device of another architecture, `getAlgosFromUid` returns
`HIPBLAS_STATUS_ARCH_MISMATCH` with no results.

`hipblaslt-bench --algo_method uid --solution_uid <UID>` runs the solution with
that UID, the same way `--algo_method index --solution_index <n>` runs a solution
by index. `--solution_uid 0`, the default, searches the solutions that have a
UID, as `--solution_index -1` does for indices: they are checked in batches of
100, and the search stops at the first batch with a solution that supports the
problem. With the C API, the default `--api_method c`, the bench keeps every
solution in that batch that supports the problem and benchmarks each of them,
so the default invocation can run more than one kernel. With `--api_method mix`
or `cpp`, or a grouped GEMM, it keeps only the first. The client's
YAML test data takes the same `solution_uid` text, and a solution is selected
there, not on the command line: with `--yaml` or `--data`, the bench rejects
`--solution_uid`, `--solution_index` and `--algo_method uid` or `index`, which
the file runner would otherwise ignore. The `solution_uid` field changed the
layout of the arguments in a `.data` file, so the bench rejects a `.data` file
from an earlier version; regenerate it from its YAML with the
`hipblaslt_gentest.py` of the same build, which rejects a nonzero `solution_uid`
in a row whose `algo_method` is not 3. In `hipblaslt-test`, a UID case fails
with `NO SolutionUID map` when the library has no map, and is skipped instead
in a build with `HIPBLASLT_ENABLE_LAZY_LOAD=OFF`, which ships none. Only the bare `0` asks for
a search: `0u0`, the text of a solution without a UID, is rejected on the
command line and in YAML, so a command built from it cannot run another
solution. In YAML, other spellings of the integer zero, such as `00`, `0x0`,
`-0` and `+0`, are rejected too. A UID the library does not have, or one whose solution does not
support the problem within the workspace limit (`max_workspace_size`), is an
error, not a fallback to another solution. A line names the UID and says which
of the two it is; without a UID map, the line says that the library cannot
select by UID. The bench then prints `NO solution found!` but, like `--solution_index`, still exits 0,
so a script must read that line rather than the exit code. `--solution_uid` is
read only with `--algo_method uid`, and `--solution_index` only with
`--algo_method index`; the bench warns when one is given with another method,
and does not parse a `--solution_uid` it does not use.
With `HIPBLASLT_TUNING_FILE` set, `--algo_method all`, `index` and `uid` use the
heuristic, as before, and the bench warns that the method and the solution it
names are not used.

The bench command that hipBLASLt logs (`HIPBLASLT_LOG_MASK` bit 5) names the
solution with `--algo_method uid --solution_uid <UID>`. A solution the library
cannot look up by UID, such as a JIT kernel, a kernel registered with
`hipblasLtLocalKernelRegister`, or any solution of a library without a UID map,
is logged with `--algo_method index --solution_index <n>` instead, because
`--solution_uid 0` would try every solution. The UID logged is the one the algo
stores, checked against the UID map and against the UID the solution at the
logged index stores, the check `getSolutionByUid` makes on replay, so a map left
from another build makes the line name the index; only an algo that stores none
has its UID looked up from the index. A map for another architecture than the device's, which
`getAlgosFromUid` also rejects, makes the line name the index. For a TensileLite
solution, the profile and extended profile lines keep `solution_index` and add
`solution_uid`, except when the bench line names the index, including for a
solution whose UID this build cannot look up: those lines leave `solution_uid`
out, since `hipblaslt-bench --yaml` rejects `0u0`. An extended profile line
with `solution_uid` also has `algo_method: 3`, the only method that reads it;
one without keeps the default method. A rocRoller solution is logged as before: its bench line
names `--solution_index`, its extended profile line has `solution_index` and no
`solution_uid`, and its profile line has neither, so a script that reads the logs
of both backends must allow for a missing `solution_uid`. The first logged GEMM,
and the first tuning-file row with a UID, read
the architecture's UID map, which has one entry per shipped solution and then
stays loaded; before, only `getAlgosFromUid` read it.
`samples/06_hipblaslt_gemm_get_algo_by_uid_ext` saves the UID of a heuristic
result and finds the solution again by that UID.

Tuning files have an optional `solution_uid` column, which `hipblaslt-bench`
and the online tuner write next to `solution_index`. On replay, a row's UID is
looked up first, so the row keeps its solution after a rebuild moves the index,
as long as that solution still has the recorded kernel name. A row without a
UID, with a UID the running library does not know, or whose UID's solution has
another name, is resolved by index and kept only while the index still names
the recorded kernel, as before; the message for a row that fails both says what
its UID named. A row that records no name has nothing to check its UID against,
so its index decides, and its UID is used only when the index names no
solution. A build without a UID map, such as one with
`HIPBLASLT_ENABLE_LAZY_LOAD=OFF`, resolves every row by index. Legacy rows,
which match a problem without its device, are tried with those that record
this device's `gcnArchName` and `CUs` first, then those that record none, then
those tuned on another device. An empty cell is a row without a UID, also as
the last cell of a row that ends in a comma, and a cell that is not a UID makes
the row invalid; the load logs how many rows it dropped for that. A reader that
does not know the column ignores it in every file hipBLASLt writes, which puts
other columns after it, so the column takes no new schema version; a
hand-edited row that ends with an empty `solution_uid` cell is rejected by such
a reader, which drops the trailing empty cell.

A Geko export replaces every UID: each solution written to `final_libs` or
`full_libs` gets a new UID, drawn against one set for the output directory,
whatever UID the source solution had. Geko's `merge_solutions`, which a tune
runs and which can also run on its own, replaces only missing, zero,
malformed, or colliding UIDs in the libraries it returns, after merging
solutions with the same `SolutionNameMin`. It does not edit its input files.

`find_exact.py` also draws a new UID for each solution it writes to an exact
or grid logic file, since that file is built next to the logic it was copied
from, and a solution written again with another `GlobalSplitU` is a different
solution. UIDs that two written files happen to draw alike are drawn again.

## Cross-file solutions

A logic file can run a solution that another logic file holds, without building
the kernel twice, through a stub: an entry of `Solutions` with only a
`SolutionIndex` and an `ExternalUID`, the stored `SolutionUID` of the solution
to run. The file's `ExactLogic` rows use the stub's `SolutionIndex` like any
other. A stub is not a solution: it has no kernel and no UID of its own, and it
is not in the UID map, in `MatchTable.yaml` or in a code object.

```yaml
Solutions:
- SolutionIndex: 0
  ExternalUID: 0uR2gHCZEn12
ExactLogic:
- - [416, 128, 1, 5120]
  - [0, 24197.9]
```

`TensileCreateLibrary` loads every logic file and settles the SolutionUIDs
first, and then resolves each stub to the solution of the same architecture
with that stored UID. The build fails when:

* an entry has both a `SolutionUID` and an `ExternalUID`, or a stub has any
  other key, a bad `SolutionIndex`, or an `ExternalUID` that is malformed or `0u0`;
* an entry of a file with stubs has no `SolutionIndex`, or two entries share
  one, since its rows name entries by `SolutionIndex`;
* the stub is in a file whose `LibraryType` is not `Matching` (any distance,
  such as `Equality` or `GridBased`), or in a fallback architecture's file;
* no solution of the architecture has the UID stored in its logic file (a UID
  drawn for the build cannot be named);
* the target's file has another `ProblemType` (every key is compared,
  including those, such as `Int4EncodingA`, that only become problem
  predicates);
* the target's file names chip IDs and one of the stub file's chip IDs neither
  matches one of them nor falls back to one (`75a3` falls back to `75a0`, so a
  `75a3` file can run a `75a0` solution, but not the reverse, and a file for any
  chip cannot run a solution limited to one);
* the library is lazy and YAML (`--library-format yaml` with lazy loading) and
  the target is in another file than the stub. A YAML build cannot read the
  index mapping, which is MessagePack, so it loads a file only when a query
  reaches it and could not load the target's file. Build MessagePack or without
  lazy loading, or keep the target in the stub's file.

A malformed stub fails as its file is read. The stubs of the last four cases
are listed together, so one build reports all of them.

`CUCount` is not compared. The stub's own file decides which CU counts its rows
serve, as any logic file's `CUCount` does for its solutions.

A build for some variants of an architecture, such as `gfx942[cu=228]`, drops
the other variants' logic files before it resolves stubs. When a kept stub names
a solution of a dropped file, that file is still loaded, for the solutions the
stubs name only: they are built into a shard of their own, whose name ends in
`_ExternalTargets`, and none of the file's rows is dispatched, so the build
serves only the variants it was asked for.

Each stub gets a library index after the largest index of every architecture's
solutions, so the indices of real solutions do not change. The library file
that holds the stub maps that index to the target's index under an `externals`
key. At run time the stub's row runs the target solution from the code object of
the file that holds it, through the master library the caller queries, so the
target's file is loaded when it is first needed. The target's hardware
predicate is not checked, because the stub's file already matched the device.
The master library records each device a stub was reached on, and
`matmulIsAlgoSupported` and the grouped-GEMM checks accept the target on those
devices only. A check before any query walks the stubs of the problem's GEMM
type on the device once, which can load shards, and every later check for that
device and GEMM type reuses the walk. A walk that fails to load a shard is not
kept, so the next check walks again. The master library file lists the target
index of every stub under an `externalTargets` key, and for any other index a
check walks nothing. `getSolutionByIndex`, the algo index and the UID that hipBLASLt
reports are the target's, so a stub row is indistinguishable from the target to
a caller. A library tree kept after its master library is destroyed matches
nothing through a stub. `tensilelite-client` loads the lazy library's index
mapping, as hipBLASLt does, so a stub can reach a target in a file not yet
loaded. It also launches and validates a target that a stub selects on the
device although the target's own predicate is for other hardware, such as
another CU count, as hipBLASLt does, instead of reporting `WRONG_HARDWARE`.
`TENSILE_SOLUTION_INDEX` forces such a target on that device as well.
The Tensile `LibraryClient` step writes the client config of a file of
only stubs, which holds no solution, for that file's `ProblemType`; a file with
neither solutions nor stubs still fails with `No valid solutions found`.

A stub and its target can both match one problem. `findTopSolutions` returns
each solution once, so the stub takes no place in the count, and each query
records on its problem how it matched the solutions it returns.

Tools that rewrite, renumber or copy solutions reject a file with stubs:
`TensileMergeLibrary` (also an incremental file it would only copy),
`TensileUpdateLibrary`, `TensileRetuneLibrary`, `find_exact.py` and Geko.
`TensileLibLogicToYaml` finds the entries of a file with stubs by their
`SolutionIndex` and refuses to extract a stub. `TensileLogic` fails a file whose
stubs the build would reject and validates only the real solutions.
`TensileGenerateUID` never gives a stub a `SolutionUID`, also when its keys are
quoted. `test_solution_uid_uniqueness.py` fails on an entry with both fields and
on a stub, in block or one-line flow form, whose UID no logic file of its
architecture stores. Neither `TensileLogic` nor that test checks that a target
has the stub file's `ProblemType` or serves its chip IDs: that needs the
target's parsed file, so only `TensileCreateLibrary` checks it, when it resolves
the stubs.

Turning a full solution into a stub removes that solution's `SolutionUID` from
the library, so a saved copy of the UID (in a tuning file, `MatchTable.yaml` or
a bug report) no longer resolves, and `getAlgosFromUid` returns
`HIPBLAS_STATUS_INVALID_VALUE` for it. A stub also needs its target to stay in
its own file. `TensileMergeLibrary` keeps only the solutions that the file's own
`ExactLogic` rows use, so a retune that stops using the target there leaves the
stub unresolved, and the build fails.

Stubs are used instead of building identical kernels once and keeping both
copies, because the copies would keep two UIDs for one kernel; a stub leaves one
UID per solution, the target's.
