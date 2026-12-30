# Merging shares

The merge combines [shares](shares.md) from several hosts into one job. It does not trust a share's
summary of itself, and it verifies every file before it creates anything.

## Planning and attempts

Only one merge can create `JOB`. If the directory already exists, the merge stops before it reads
any input.

After it runs discovery, the merge builds its own plan for the job and checks each share against
that plan.

An attempt is a real directory in `K-of-N/` with a 16-digit hexadecimal name and an outcome file.
The merge neither reads nor counts other entries, including files, links, directories without an
outcome, and directories with other names. It reports these entries in its progress output even if
it later fails.

## Attempt checks

For each share, the merge checks the attempts in order of their directory names and selects the
first one that passes every check. It reads and hashes all of its inputs before it creates any
output.

### Directory access

The merge walks the path from the parent directory of `JOB` to the attempt directory. At each step,
it checks that the next path component names a real subdirectory of the current directory. The name
must still refer to the directory that the merge first entered. The merge never follows a link, even
if one replaces a directory during the walk.

The merge opens each file by its full path and reports every directory that it lists to the read
guard of its own process, so the guard checks everything that the merge reads. If the merge finds a
pipe where it expects a file, it rejects the pipe without blocking.

### Outcome

The outcome must identify the job, the plan, and the share. It must list exactly the libraries that
the merge's plan assigns to that share. The host that produced the outcome and the host that runs
the merge must have matching [fingerprints](shares.md#host-fingerprint). If you pass `--mixed-cpus`
to the merge, the two fingerprints may differ in the CPU model, provided that each host reports one.
The merge records this exception in the job record.

### Files

The directory must contain exactly the files that the outcome lists, so the merge rejects an attempt
if a file is missing, unlisted, or changed. Each listed file must be a regular file with one name,
and its sha256 must match the value in the outcome. Only the outcome file may have a second name. If
the writer is killed between writing the outcome and renaming it, the file has two names, and the
merge treats both names as the same outcome.

### Records

The merge parses each record from the bytes that it hashes and rejects a record in which a member
appears more than once. For each library number, it checks that the record and the plan identify the
same library and agree on whether it is an MX library.

The merge checks that each record lists exactly the files that a library of its kind writes. A
synthesized library's record must list its own record file, the library's audit, the helpers'
audits, and the logic file. The logic file must be in the library's own directory and named for the
problem type in the record. The outcome must mark each listed file as a library's own file. The
record must serialize to exactly the bytes of its record file. It must also state the sha256 of its
logic file and of each helper audit, and those values must match the files.

The merge accepts only three kinds of record.

| Library | Required record |
|---|---|
| Library whose worker died | The build's row for a dead worker, with no files for the library |
| Library that raised an error | The worker's error record, with no missing or extra members and no logic file |
| Synthesized library | A record that contains every worker setting with the exact type and value specified in the plan |

For a synthesized library, the merge checks the recorded architecture, search settings, pins, and
attachments against the plan. If the plan specifies a scorer profile, the merge uses the scorer to
build the expected profile from the plan's device record and launch policy, just as the worker does.
It then compares the profile's sha256 with the recorded value. The record must include the form if
and only if the plan specifies one, and the same rule applies to the MX plan.

### Audits

The merge parses each audit from the bytes that it hashed and rejects an audit in which a member
appears more than once. The guard that wrote the audit must have allowed the share's tree and denied
`JOB` and every root that the plan denies.

For the library and each helper, the merge checks that the record and the corresponding audit file
agree on the process, the number of paths opened, and the number of refused reads. The record also
includes what each helper sent about its own audit, which must match that helper's audit file.

A record may mark the library's audit as not clean even if every audit file is clean. For example, a
helper may not receive every function that the pool installed. The pool detects this even though the
audit files do not show it. A record must not mark the audit as clean if any audit file records a
refused read or if a helper ended abnormally.

### Contribution to the job

Before it creates `JOB`, the merge checks every part of a record that the build later reads for the
job's rows, the coverage check, and the freeze. Each part must have the JSON type that the build
expects (an object or a list of objects). The merge makes the job's row for each record once during
this check.

A file that no record lists must be at the top of the share's tree, in one of the share's library
directories, or at an audit path for a library in that share. The merge rejects a logic file at the
top of the tree and any name that the build itself uses for a file or a directory in `JOB`.

If a file's destination in `JOB` conflicts with a file or a directory from a share that the merge
has already accepted, the merge names the later share and tries its next attempt.

### Session audit

For each share, the merge creates the session entry in the job record from the session's file-read
audit itself. The entry contains the audit's digest and the number of reads that the guard refused.
That guard must have allowed the attempt directory, and the share's own report on its session must
match the audit.

## Making the job

If a share has no attempt that passes, the merge fails without creating anything. The error lists
every share that you need to build again and explains why.

Otherwise the merge creates `JOB` with one exclusive `mkdir` and copies the trees of the shares
without overwriting any file. It copies the libraries' own files in plan order and then the
remaining files. As it copies each file, the merge compares the digest of the bytes that it writes
with the digest in the outcome. It stops if the file has changed since the attempt check.

The merge then runs the same code that a single-host build runs after its first pass. It uses the
headers of the libraries built in the first pass to plan the late form libraries, which it builds
with its own pool. After it applies the audit rule and runs the problem-type coverage check, the
merge [writes the job record, freezes the job, and verifies the freeze](publishing.md).

## Job record

The merge adds a `shards` section to the job record and seals it with the record. `shards` is the
record's name for the shares. The section contains the number of shares, the digest of the plan, and
the sha256 of the fingerprint. For each share, it identifies the attempt that the merge selected and
contains the following.

- The name of the attempt directory
- Separate sha256 values for the outcome, the host's name, the host's fingerprint, and the CPU model
- The digest of the session's file-read audit and the number of reads that its guard refused
- The number of complete attempts and the attempts that the merge passed over

The generated [API reference](../api-reference.md) describes the shares module, which writes the
section.

The section identifies each attempt by its 16-digit hexadecimal directory name and omits host names,
paths, and text from the shares. The fingerprint contains digests of the paths that the guards deny.
During the merge, Kintsugi reports the reason for each attempt that it passes over.

Because `JOB.shares` stays outside `JOB`, the freeze is the same as for any job, and the audits in
`JOB` refer to the job's own paths.

## Verdict

When a verdict depends on sessions, Kintsugi counts the merge's own session and every share's
session. The verdict lists a reason for each share whose session has no file-read audit or whose
audit records a refused read. If no logic file is left, Kintsugi marks the job `failed` before it
examines any session, just as it does for a single-host build.

Two checks after the build are not available for a merged job.

- The merged job omits the shares' session guards, so it cannot prove that a dataset registered with
  the evaluation plan was withheld from the build.
- The trace review rejects a job with a `shards` section, because one trace of the merging process
  cannot show what the shares read. The [external audit of the acceptance check](evaluation.md) is
  therefore not available for such a job.

The guarantees of a single-host build apply to a merged job as well. Each library runs in a separate
process under its own guard. The merge copies and seals the library together with its audit. If any
audit is missing or fails, Kintsugi withdraws every library in the job. The freeze seals exactly the
bytes that the workers reported.

## Limitations

If the merge command does not end with its verdict line, it may have failed or been stopped, and it
may leave `JOB` behind. The job may be incomplete, or it may be frozen and pass verification even
though the command wrote the session's file-read audit after the freeze. The merge refuses an
existing `JOB`, so leave the directory in place if it predates the merge. Once you have confirmed
that this merge created `JOB` and that all of its processes have exited, remove `JOB` and merge
again. A merge does not change the shares.

When a library's worker is killed, a helper can still write its audit after the share writes the
outcome. The merge rejects the attempt and names the audit file if it lists the attempt directory
after the audit appears. The merge also rejects a file with two names in a share. A library leaves
such a file when it is killed while it publishes. Build the share again in either case.

A build and a merge never write to the same job. Whether you start a build from the command line,
from Python, or through MCP, the build creates a missing output directory in one exclusive step. If
the output directory already exists beside a shares directory, the build refuses to use it because a
merge created it. The build command treats a directory that it creates as its own for that one build
only. Two plain builds can still write to the same directory if both find it empty.

A file from a share can conflict with an output path of a late form library. When the library writes
its record or its audit, it overwrites any existing file at that path. Kintsugi never publishes a
logic file over an existing file, so the library fails if a file already occupies the path of its
logic file. Each library in a share writes files only in its own directory and under its own audit
names, so these conflicts can occur only if the share was altered.

The merge cannot detect a forgery if the whole attempt is consistent. For each share, compare the
outcome digest that the share command prints with that share's `outcome_sha256` in the sealed job
record.

## Related pages

- [Share builds, outcomes, and host fingerprints](shares.md)
- [Parallel checks of record digests](check-processes.md)
- [Publishing steps after the shares are copied](publishing.md)
- [Read guard audits checked by the merge](read-guard.md)
- [Evaluation checks unavailable for merged jobs](evaluation.md)
