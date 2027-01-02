# Shares

If a zero-shot job is too large or too slow to build on one host, you can split its libraries across
several hosts. Each host builds its share independently and exchanges nothing with the others. A
single [merge](merging-shares.md) then checks the shares and assembles the job.

## Splitting a job

The libraries of a job do not depend on each other until Kintsugi plans the late form libraries, so
you can build everything before that point in any order on any number of hosts. Kintsugi uses the
headers of the libraries built so far to plan late form libraries for the forms that those libraries
do not cover.

For each K from 1 to N, run the first command below on the host that builds share K. The shares can
run in any order. Run the second command once, on any host that can read all the shares.

```
python3 -m kintsugi.advisor.zeroshot.driver --arch ARCH --out JOB --share K/N
python3 -m kintsugi.advisor.zeroshot.driver --arch ARCH --out JOB --merge-shares N
```

Hosts build their shares without leases, heartbeats, claims, or a coordinator. Work stays on its
assigned host throughout the build, and no process waits for another.

## Python interface

To build a share in Python, call `reserve` on a `Share` from
[shares.py](../../advisor/zeroshot/shares.py), then pass it to the driver's `build_all`. Call
`finish` when `build_all` returns.

```python
part = shares.Share(JOB, K, N)
part.reserve()
build_all(ARCH, JOB, shares=part)
part.finish()
```

To merge the shares, pass `shares.Merge(JOB, N)` to `build_all`.

```python
build_all(ARCH, JOB, shares=shares.Merge(JOB, N))
```

The generated [API reference](../api-reference.md) describes both classes and `build_all`.

Only the driver command runs the session under a read guard and passes the session's file-read audit
to `finish`. The merge accepts a share that was built in Python without that audit, but the merged
job never passes its build checks. If no logic file is left in the job, Kintsugi reports that none
was written and gives the verdict `failed` before it examines any session. Otherwise, the verdict
reports that the share did not declare a file-read audit for its session.

Run a share or a merge in a process of its own, as the command does.

## Library assignment

A share is an ordinary build on one host, so it runs discovery and plans the entire job. During
discovery, a share and a merge both keep their probes within the build's CPU budget.

The plan lists every library of the first pass in start order, longest first. The first pass
consists of the base types, the forms that are planned before synthesis, and the MX cases. To spread
the longest builds across the shares, Kintsugi numbers the libraries from 0 in start order and
assigns library i to share `(i mod N) + 1`. When a job has fewer libraries than shares, a share
without libraries still writes its outcome.

Each share uses the [standard pool, workers, helpers, and guards](workers-and-budget.md) to build
its assigned libraries.

## Share directory

Each share writes its libraries, records, audits, and outcome only under
`JOB.shares/K-of-N/<attempt>/`, where `<attempt>` consists of 16 hex digits. The share uses a single
exclusive `mkdir` to create the directory and follows no link in any component of the path. For
writes outside the attempt directory, see [Costs and requirements](#costs-and-requirements).

A share stages its libraries under `tree/<the job's own name>/` in the attempt directory, because
TensileLite's logic check reads the names of the directories above a logic file. The check skips
logic files under an `Experimental` directory and otherwise uses the nearest architecture or chip-id
directory. Keeping the job's own name in the staging path preserves the directory names that the
check reads in a single-host build.

A share's library records and the audits of both its library guards and its helper guards use the
same job paths as in a single-host build. When a guard allows the attempt's tree and denies the job,
it writes the corresponding job path for each path in the tree. If a process tries to access the job
directory itself, the guard denies the request and records the violation in its audit under the
job's own path.

A share writes each record and each audit to a new file, without overwriting an existing file or
following a link. If the destination is a link or a pipe, Kintsugi treats the library as if its
worker had died.

## Share outcome

Once the share has finished all its work, the process writes the session's file-read audit to the
attempt directory. It writes `outcome.json` last, in full and without overwriting an existing file.

| Part | Content |
|---|---|
| Plan | The outcome stores the sha256 of the canonically encoded plan, which specifies the architecture, the job's path, N, and the scope. The plan also includes the effective request, the settings common to all workers, and the roots that the guards deny. The plan lists every first-pass library in start order. For each library, it includes all inputs to the worker except the helpers, which each host chooses. |
| Libraries | For each library in the share, the outcome lists its plan number, type, layout, and record file. The share writes the worker's record unchanged to a new file, `records/<number>.json`, where `<number>` is the library's plan number. The record contains the sha256 of every file that the library wrote. |
| Files | When the share writes the outcome, it lists every file in the attempt directory, including the session's audit. Each entry records the file's path in the directory, its sha256, and whether it is a library's own file. |
| Host | The outcome records the host's self-reported name and its [fingerprint](#host-fingerprint). |
| Session | The outcome includes the command's report on the session's file-read audit, but a merge reads the audit itself. |

The outcome omits the library records themselves, so it takes about a kilobyte per library
regardless of the size of the records. Constants in the shares module limit `outcome.json` to 16 MiB
and each file of a share to 256 MiB.

In each of the following cases, the share reports the error and writes no `outcome.json`.

- A library file does not match the worker's report.
- The directory contains something that is not a regular file with exactly one name, such as a
  symbolic link, a pipe, or a file with a second name.
- The directory already contains records. You can call `finish` only once per attempt, so build the
  share again in a new attempt if the call fails.
- The outcome would exceed the merge's 16 MiB limit. Split the job into more shares.

Kintsugi treats a share without `outcome.json` as incomplete and never reads any of its files.

If a worker dies, its library appears in the outcome as a failed row without an audit. As in a
single-host build, Kintsugi withdraws the job because the audit is missing.

A worker that dies or fails after writing to the tree can leave files that no library reported. The
outcome lists these files alongside the reported files, and the merge includes them in the job with
the libraries. The usual rules of a single-host build then apply to them. If an audit is missing,
Kintsugi withdraws the libraries. The freeze rejects any logic file that is not a published library.

## Host fingerprint

The merge accepts a share only if the build host and the merge host have matching fingerprints.
Besides the task itself, a library record depends on the following inputs, which Kintsugi includes
in the fingerprint.

- The toolchain entry in the build record
- The name and sha256 of the compiler file used for the architecture probes, with links resolved by
  the generator's loader
- The HIP version that the generator builds for
- Separate digests of the generator and of the list of known bugs bundled with its sources
- The digest of Kintsugi's sources and a digest of every file in the package
- The scorer module, its executable, and what its probe reports for the architecture
- The versions of Python, NumPy, SciPy, and the YAML reader
- The CPU model
- The sha256 of every environment variable that Kintsugi and the generator read, except for the
  per-host settings described below
- The sha256 of the locally resolved paths that the host's guards deny

Different compilers can produce identical probe results, so Kintsugi hashes the compiler file
itself. The scorer's probe must report that the scorer module is available for the target
architecture.

The fingerprint covers the variables that match `KINTSUGI_*`, `Tensile_*`, or `TENSILE_*` and the
additional generator variables that the shares module lists. These include `ROCM_VERSION`,
`ROCM_PATH`, `HIP_PATH`, and the variables that set options for the generator's own tools. Kintsugi
excludes the `KINTSUGI_*` variables that only control what one host may use. The shares module lists
these exceptions, which include `KINTSUGI_CPU_BUDGET` and `KINTSUGI_WORKER_MEMORY_MB`.

Kintsugi refuses to build a share or to merge on a host where any part of the fingerprint is
missing, for example if the host's kernel reports no CPU model.

With `--mixed-cpus`, the merge lets the build host and the merge host report different CPU models,
provided that both report one. The job records this exception. Kintsugi does not claim identical
results across CPU models.

Library records include the scorer module's installation path, but the fingerprint omits it. The
fingerprint also omits the shared libraries that the compiler or the scorer loads. Use one checkout
and one toolchain installation at the same path on every host. Loading different shared libraries
can change which kernels a compiler accepts and which kernels the search selects.

## Coverage caches

A share and a merge cannot use a common writable coverage cache, because a host fingerprint cannot
account for what other hosts write to it.

During a share build or a merge, Kintsugi disables the cache configured with
`KINTSUGI_COVERAGE_CACHE` for the build process and the processes that it starts. It reports this in
one line of progress output and restores the setting when the build ends. Creating a `Share` or a
`Merge` object does not change this setting or anything else in the process. Kintsugi rejects a
cache under `JOB` or `JOB.shares`, and it rejects a cache that is switched on while the build is
running.

A share or a merge can use a coverage cache only if you [prepare it](coverage-cache.md) first and
request read-only access with `--coverage-cache DIR --read-only-cache`. The share or the merge stops
if it cannot plan the job from the probe rows collected in a single prepare step. It never writes to
the cache, and the processes that it starts run without a cache. The build must use the same
read-only cache throughout, so any call that would change the cache settings fails immediately. The
driver command rejects a cache that a share or a merge would write to.

## Refused configurations

A share or a merge refuses the following configurations before it creates any file.

| Configuration | Reason |
|---|---|
| A compiler launcher, set with `Tensile_ASM_COMPILER_LAUNCHER` or `Tensile_CXX_COMPILER_LAUNCHER` | The host fingerprint does not cover the launcher. |
| The generator's debug output, set with `ENABLE_DEBUG_STINKYTOFU_ASM` or `ENABLE_DEBUG_STINKYTOFU_LOGICAL` | The generator writes this output into the working directory, which hosts may share. |
| A `JOB` inside the installed package, the generator, or the rocisa module | Each host hashes the entire contents of those directories for its fingerprint. |
| A share whose tree path length plus 1024 bytes exceeds the system's path limit | Each library needs 1024 bytes for its paths below the tree. The extra directories of a share can push a library path over the limit even when the same library builds on a single host. |

As in any build, Kintsugi writes probe journals, assembler scratch files, and MX probe scratch files
to the system's temporary directory and then removes them.

## Building a share again

An attempt can end without `outcome.json` if the host dies, the allocation is cancelled, or the
share is killed. To retry or resume the job, build that share again and then merge. The new attempt
gets a new directory, and Kintsugi never reads the old one.

Kintsugi continues to use a complete attempt until you remove its directory. To replace the attempt
(for example, after a library in it failed for a reason that no longer applies), remove its
directory and build the share again.

If the share command is killed, the processes that it started keep running, just as in a single-host
build. Any files that they still write go to the abandoned attempt directory, which Kintsugi never
reads. Stop those processes before you build the share again.

## Costs and requirements

- With N shares, discovery runs N times in parallel, once in each share, and once more in the merge.
- Every host must resolve `JOB` to the same path, because the records refer to the job by that path.
- Only the merge builds the late form libraries.
- Like other builds, a share and a merge reuse any probe rows that are already in memory. A
  long-lived Python process can retain rows from earlier probes or cache reads, but the driver
  command runs in a fresh process.
- A share and a merge write only to their own directories and the system's temporary directory, with
  the same exceptions as any build of the checkout. Python may write bytecode caches, and Git may
  refresh its index when Kintsugi runs `git status` to collect the build record.

## Related pages

- [Merge checks, records, and limitations](merging-shares.md)
- [Processes in each share](workers-and-budget.md)
- [Parallel digest checks during the merge](check-processes.md)
- [Driver checks and the final freeze for a merged job](publishing.md)
- [Read guards and audits for each share](read-guard.md)
- [Commands for a multi-host build](runbook.md)
