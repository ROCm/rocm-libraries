# Coverage cache

The coverage cache stores the results of the architecture enumeration on disk. A later build can
reuse an entry with a matching key without probing again. If you
[build a job on several hosts](shares.md), you can prepare the cache once and run each build with
`--read-only-cache` so that every host plans from the same rows. The cache is implemented in
[coverage.py](../../advisor/zeroshot/coverage.py) and [mx.py](../../advisor/zeroshot/mx.py), and
the driver's options for it are in [driver.py](../../advisor/zeroshot/driver.py).

## Cache entries

Enumerating an architecture takes minutes of CPU time, and the result does not depend on the job.
The process keeps the rows in memory and, if a cache directory is set, also stores them on disk. The
directory contains three kinds of entry, and the [coverage check](coverage-check.md) reads their
rows.

| Entry | Page |
|---|---|
| Problem type rows | [Problem types](problem-types.md) |
| Form rows | [Request forms](request-forms.md) |
| MX cases, one entry per type | [MX cases](mx-cases.md) |

Kintsugi computes each cache key from all the inputs that determine the entry's rows.

- Architecture
- Toolchain (assembler capabilities and the target's fp8 encodings)
- Generator (TensileLite's generator sources, its Kintsugi helpers, and the rocisa module)
- Kintsugi sources
- Scorer module
- Scorer's device profile (with the operand memory setting)

An entry under any other key is a miss. The key for form rows also includes the registered owners of
the delegated keys, while the key for MX entries also includes the digest of the API tables in
`mx_api.json`.

For each problem type, the MX record also includes a digest of the rows as originally probed. The
digest distinguishes tuples from lists. Kintsugi writes the record only if reading it back gives the
same digest. A record that does not match its digest is a miss.

Kintsugi stores only rows that are facts about the target, so it never keeps or caches a verdict
with an error. If the read guard refuses a read during an enumeration, Kintsugi discards the whole
enumeration.

## Cache directory

Pass `--coverage-cache DIR` to set the driver's cache directory for a single command. The default is
the directory in the environment variable `KINTSUGI_COVERAGE_CACHE`. The coverage command and the MX
command take the same option. After a process calls `coverage.set_cache_dir(path)`, commands in that
process use `path` unless they specify a cache directory.

With `--coverage-cache DIR` as the only cache option, the build probes missing entries and stores
them in `DIR`. If no cache directory is set on the command line, in the environment, or in the
process, the build keeps the rows only in memory.

## Prepare step

The prepare step fills the cache and builds nothing.

```
python3 -m kintsugi.advisor.zeroshot.driver --arch A --coverage-cache DIR --prepare [--workers N]
```

Several builds can then plan from the same rows, which one process probed under one key.

### Probing

The prepare step ignores any rows, toolchain probe results, and source digests that the process
already has in memory for that architecture. A process can attempt to prepare a given architecture
only once, even if that attempt fails.

The prepare step probes every entry that is missing or is not in the format of a prepared entry. The
read guard applies the same rules to these probes as it does in a build session.

During the probes, no thread in the process writes to the cache. The prepare step saves each record
in memory when it reads the rows from the cache or when a build would have stored them. While the
prepare step runs, Kintsugi rejects any call that would change the cache settings.

The prepare step keeps a single record of the type rows, exactly as it probed them or read them from
the cache. It probes the forms from its own copy of that record and stores the mark of those type
rows in the form record. The prepare step uses no more processes for MX probes than a build does.

### Publishing

The step publishes its records once the probes have ended, and only if all of the following
conditions are met.

- The cache settings, the key, and the form owners are the same as when the probes started. The
  prepare step computes the key again from the files for this comparison.
- The rows in the process's memory still match the rows in the step's records.
- The read guard has allowed every read.

The step reads nothing between the computation of the key and the first write.

The prepare step writes each entry in full and removes nothing from the directory. Each entry's
`prepared` mark is the digest of its rows in the order they were probed. The step publishes form
rows only with their type rows.

After publishing, the prepare step reads each entry back as a cache reader would. The command exits
with 0 only if every entry is present and matches what the step probed.

### Unpublished rows

A tool failure is not a fact about the target, so the prepare step checks its own records for tool
failures and does not publish the affected rows.

The prepare step probes forms in the layouts marked as supported in the type rows. If the type rows
record a tool failure, the step skips both the type rows and the form rows derived from them. The
step also skips form rows if a form remains unresolved because the assembler cannot run or the probe
process dies. It skips a type's entire MX entry if any of its cases records a tool failure.

If the read guard refuses a read, the prepare step publishes nothing, and the process discards the
probe results that it kept in memory.

### Entries stored by a build

Builds write entries without the `prepared` mark. The prepare step probes those entries again and
replaces them, but a build never replaces a prepared entry.

### Running the step

Run the prepare step without a compiler launcher and with the same toolchain and sources as the
builds. The cache key excludes compiler launchers, so the prepare step refuses to run if either
`Tensile_ASM_COMPILER_LAUNCHER` or `Tensile_CXX_COMPILER_LAUNCHER` is set. A share of a job also
refuses to run with a launcher set.

Wait for the prepare step to finish before you build. If a prepare step and a build run in separate
processes, Kintsugi does not serialize their writes to the same cache directory.

While a prepare step runs, other threads in the process can still ask for rows. They read rows from
memory or run their own probes as usual, but they do not write to the cache. The prepare step
publishes only its own records.

## Read-only cache

With `--read-only-cache`, a build plans from a prepared cache or stops. The build accepts an entry
only if all of the following conditions are met.

- The entry has the `prepared` mark, and its rows are in the original probe order.
- A form entry must identify the accompanying type rows by their mark and include a verdict for
  every form that the probe requests for those rows.
- The build reads the entry from a regular file without waiting.

The build does not create the cache directory or write anything in it. If an entry is missing or
refused, the build stops instead of probing.

The process indexes rows in memory by the cache directory and the key used to read them. It resolves
the directory when you set it and computes the key once per request. On each read, the process
ignores rows from its own probes and from reads under different settings.

As elsewhere in `coverage.py`, callers receive the row objects that the process keeps. If a caller
changes a row, later callers in the same process see the change.

The driver checks for cache entries that match the build's toolchain and sources. It reports any
missing type rows, form rows, or per-type MX cases before it creates anything. The build stops with
a `CoverageError` as soon as it refuses an entry that it reads.

For a given job, either every build on every host plans from the same rows, probed by one prepare
step, or no build plans at all. [test_prepared_cache.py](../../tests/test_prepared_cache.py) checks
that a build produces the same job whether it uses a prepared cache or runs its own probes.

The cache does not contain the kernel plan of a base library with a 4-bit or 6-bit input, so each
build still derives that plan itself.

## Cache placement

Before it creates anything, the driver refuses any cache placement that breaks one of the following
rules.

- Neither the cache directory nor the job directory may contain the other.
- The cache must be outside the job's parent directory. The build's [read guard](read-guard.md)
  treats the job's sibling directories as other jobs and refuses all cache reads from them.
- The cache must be outside the Kintsugi package, the generator, and the rocisa module. Kintsugi
  uses these sources to compute the cache key, so writing cache entries there would change the key.
- The cache must be outside the job's shares directory, `JOB.shares`, even if the job is not built
  as shares.
- A read-only cache must not contain any of the directories that `tempfile` may use.
  - The temporary directory selected by the process
  - The directories in `TMPDIR`, `TEMP`, and `TMP`
  - `/tmp`, `/var/tmp`, and `/usr/tmp`
  - The working directory
- If a process marks a cache read-only, no command in that process may write inside it.

The build function also refuses a job if its directory contains the process's read-only cache or
lies inside that cache. Kintsugi applies the same check when you build a share or merge shares.

## Cache mode of a command

When a process calls `coverage.set_cache_dir(path, read_only=True)`, later commands in that process
inherit the read-only setting.

- When the process has a read-only cache, commands without an explicit cache directory use that
  cache under the rules of `--read-only-cache`.
- Once a command reads its cache in read-only mode, that mode remains in effect for the entire
  command.
- If you pass no cache option, the build uses the cache that the process has set. It falls back to
  `KINTSUGI_COVERAGE_CACHE` only if the process has set none. When that cache is writable, the build
  probes what the cache lacks and stores it there.

If you pass `--read-only-cache`, Kintsugi follows the read-only rules when it
[builds or merges job shares](shares.md). Otherwise, neither operation uses a cache.

## Related pages

- [Problem types](problem-types.md)
- [Request forms](request-forms.md)
- [MX cases](mx-cases.md)
- [Coverage check](coverage-check.md)
- [Jobs built as shares on several hosts](shares.md)
- [Read guard](read-guard.md)
