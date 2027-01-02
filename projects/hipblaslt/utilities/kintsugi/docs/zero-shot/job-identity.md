# Comparing two frozen jobs

Two zero-shot builds of the same request produce different bytes. Every Solution UID contains the
time and random bits, and the records contain times, process IDs, and CPU counts. If you rebuild a
job on another machine or with a different number of workers, use
[identity.py](../../advisor/zeroshot/identity.py) to check whether the two frozen jobs are the same
build.

The tool compares a view of each job, which contains the data that must match even if the two builds
use different numbers of workers, helpers, CPUs, or hosts.
[Shape sampling](shape-sampling.md#reproducibility) explains when two builds produce the same view.

## Usage

Run the module with the directories of two frozen jobs.

```
python -m kintsugi.advisor.zeroshot.identity JOB_A JOB_B
```

| Output | Exit status | Meaning |
|---|---|---|
| `identical: DIGEST` | 0 | The two jobs are the same build. |
| `different: ...`, followed by the affected libraries and the location of each difference | 1 | The two jobs differ. |
| Error message on standard error | 2 | The command cannot read a job or fails for another reason. |

Python itself exits with status 1 when it cannot import the package, so read the first word of the
output and do not rely on the exit status alone.

Given a single job, the command prints the digest of that job's view. With `--json`, the command
prints the result as JSON and uses the form `{"<non-finite>": "nan"}` for a number that JSON cannot
represent. `--help` lists the command's options, and the generated
[API reference](../api-reference.md) documents the module's functions.

## Guard policy

After the result of a comparison, the command prints `guard policy: equal` if the guard policies of
the two sessions match. Otherwise it prints `guard policy: differs`, followed by both recorded
values of each entry that differs. Where a value is a list of roots, the command prints every root
in the recorded order, including duplicates. The JSON output has the same content under
`guard_policy`.

The guard policy of a session consists of the roots that the session allowed and denied, the path of
its audit file, and the number of denied roots in both copies of the build record. These values name
the job's own directory and whatever was next to it during the build. Because they are not results
of the build, the tool leaves them out of the view and its digest. The command compares the recorded
policies without normalization, so it normally prints `guard policy: differs` for builds in
different directories.

Use `identical` to decide whether the jobs are the same build. The guard policy line is
informational and affects neither the digest nor the exit status, so the command can report
`identical` and exit with status 0 even if the two sessions denied different roots.

## Job requirements

The tool compares the data that each verified freeze seals, but it does not attest to the
authenticity of either job. If someone edits a job and reseals it under the build's user ID, the
tool still verifies and compares the edited job.

Both freezes must verify. The tool has a single reader, which performs this verification itself. It
reads each byte once through pinned descriptors and applies the rules of the
[freeze](publishing.md) to those same bytes. The reader checks the mark, the digest of the freeze
record, the list, and the sha256 of every sealed file, and it checks that every logic file and
record is sealed. The tool does not call `freeze.verify`, Kintsugi's own freeze check, which reads
files by path.

The rows, records, freeze entries, logic files, and audits of a job must also correspond one to one,
and their computed hashes must match the hashes that the job records. The tool refuses a job in any
of the following cases.

- The job has an audit that no record lists.
- A helper has no sealed, clean audit of its own.
- The manifest that the job record keeps under `written` does not list exactly the sealed files.
- The `scope.json` file differs from the sealed scope.

A job with a `shards/` directory requires the freeze of a [multi-host build](shares.md). That freeze
leaves the directory out.

## Reading a job

The reader walks only the path that you supply, opens the job's directory once, and pins its
descriptor as the root. It obtains the path of the opened directory from the descriptor's entry in
`/proc/thread-self/fd`. The tool therefore needs procfs, and it refuses a job where it cannot read
that entry.

The reader looks up every name and reads every byte through descriptors below that root. It opens a
file or a subdirectory relative to the descriptor of its parent directory, without following a
symbolic link. When it opens a file, it does not wait for the writer of a pipe, and it accepts only
a regular file.

Once the job's directory is open, the reader never follows a symbolic link, not even to see what the
link leads to. It checks the type of each entry through the descriptor of the entry's parent
directory. It refuses a symbolic link directly inside the job's directory or in any component of the
path of a sealed file, including the file itself. The one exception is the transport of a multi-host
job, which the reader does not look into.

The reader uses the build directory in the job record's `out_dir` field, so copying a job or opening
it through a symbolic link leaves its view unchanged. It never rewrites a path just because the path
begins with the directory that you opened.

The freeze check uses paths to list every directory and to examine every name with a logic suffix.
Descriptors let the reader reach entries whose paths are longer than the file system allows, which
the freeze check cannot reach. The tool does not accept more than the freeze check can verify, so it
enforces the path limit itself. For every file that it reads, every directory, and every name with a
logic suffix, the tool checks the length of the full path, which includes the job's directory. It
refuses the job if any of those paths is longer than the path limit. It also refuses a job in which
it cannot examine a name with a logic suffix. The tool makes no guarantee about other trees that a
descriptor-based reader can examine and a path-based reader cannot.

## Name lookups

On the job's file system, name lookups must be case-sensitive and agree exactly with the directory
listings.

The freeze check's patterns include the literal names of the form rows file and the `audit`
directory. Depending on the Python version, the check either looks up each name directly or matches
it against the directory listing. The result of the check can therefore differ between Python
versions on a file system where a name resolves under a spelling that the listing does not contain.
For example, one version counts an unsealed `Coverage-forms.json` as an extra record, while the
other ignores it. But if the `audit` directory is spelled `Audit` and contains no audits, both
versions miss the same sealed audits.

The tool therefore probes every fixed name that it or the freeze check looks up in the job's
directory. It looks up the list, the job record, `scope.json`, the form rows, and `audit` exactly as
they are written. For the mark and the freeze record, it tries the written spelling and two others,
because a directory that ignores case for every name lists at most one spelling of each. If a lookup
succeeds for a name that the directory does not list, the name is an alias, and the tool refuses the
job with exit status 2.

The error message identifies the alias and explains the lookup requirement. Case folding and Unicode
compatibility normalization can both produce an alias, but the tool cannot determine the cause. The
message ends with an example that contains the phrase
`its directory answers to names it does not list (case-insensitive lookups)`. In the example, the
directory lists another spelling of one of the literal names in the freeze check's patterns, so the
check returns different results under different Python versions. The example applies to the refused
job only if the alias is for the form rows file or the `audit` directory. The freeze check looks up
the mark, the freeze record, the list, and the job record as the tool does, and it does not read
`scope.json`.

The probe looks up only the fixed names and the two other spellings of the mark and the freeze
record, so an alias of any other name can go undetected. Selective case folding can produce such an
alias, and the reader can then still return a digest for one job or report `identical` for two. In a
directory that passes the probe, each fixed name resolves only if the directory lists it, so a
lookup and a match against the listing give the same result.

Even if the probe misses an alias, a later check can refuse the job. For example, `b/kernel.yaml`
may resolve to a sealed file although the listing shows its directory as `wide-b`. The listing then
yields the path `wide-b/kernel.yaml`, which is not in the frozen list, so the tool refuses the job.
The tool and the freeze check agree about sealed files, because both look up the names from the list
and the records and match the patterns against listings.

## Reader guarantees

The reader verifies and compares the same bytes, which it reads through descriptors below the pinned
root. To build the view, the reader opens each directory once and uses the same descriptor for every
listing and read in that directory.

The reader guarantees nothing beyond these two properties. It opens directories in sequence, so a
concurrent change can leave it with a verified set of bytes that never existed together. Compare
jobs only while they are at rest.

The directory layout of the job bounds the number of descriptors that the reader holds. At peak use,
the reader holds the following descriptors.

- One for the job
- One for each directory that contains a listed logic file and one for each directory above it,
  until that directory has been listed
- One for each top-level directory that contains a record or an audit, from the time the reader
  lists it
- One for each directory on the current path down the tree that still has entries to examine
- Two more, one for the directory being listed and one for the listing or the file being read

Once the reader has opened the last child directory that it needs, it closes the descriptor of the
parent before it descends into that child. It keeps the descriptor of a top-level directory that
contains a record or an audit, because it reads those files later through the same descriptor. If a
job needs more descriptors than the process may hold, the tool exits with status 2, as it does for
any job that it cannot read.

The reader never waits for the writer of a pipe. It does ask the operating system about every name,
so it waits like any other program when a file system does not answer.

## View contents

In the view, the tool compares the job record, every library record, the scope, the form rows of the
coverage check, and the freeze record as parsed JSON. It compares every published logic file line by
line as text. Because TensileLite's loader and PyYAML interpret some scalars differently, the tool
does not interpret any scalar in these files as a number or a string.

Before it compares two jobs, the tool visits the libraries of each job in the planned order and
numbers the distinct Solution UIDs as they first appear. It decodes a UID as TensileLite does, so
two spellings of one UID get the same number. The tool substitutes these numbers for the UIDs in the
logic files, the records, and the freeze record alike, so it still compares which kernel each row
refers to. In a logic file, each solution must have its UID exactly once, as a single scalar on one
line after its key.

The tool lists separately each library whose [minimum-cover solve](selection.md#minimum-cover)
stopped at its time limit. In any build, what such a solve reports depends on the load of the
machine, but the tool still compares the library.

## Normalization

The module's table `RUN_DEPENDENT` lists the only values that the tool normalizes, with the reason
for each. Its entries fall into the following groups.

| Entries | Treatment |
|---|---|
| Wall and CPU times, memory, process IDs and counts, worker and CPU counts, and the cost of discovery for the process that ran it | The tool masks these values. |
| Hashes of files that contain UIDs or times | Before it masks a recorded hash, the tool checks it against the hash of the sealed bytes. |
| Helper rows of a library's audit | The tool removes these rows after it verifies that each listed helper has a clean audit. |
| Time prefix of a log line | The tool strips the prefix. The time in it is signed, because the wall clock can be set back between its two readings. |
| Last six lines of build check output | Only the counts `Total`, `Keep`, and `Reject` are compared. |
| Hosts of a multi-host build | The tool leaves the hosts out of the view. |
| Path fields for the build's own files | The tool replaces the path of the job directory. |
| Job's summary of row errors | The tool checks the summary against the row errors before masking it. It compares the individual errors. |
| Guard policy of the session | The tool leaves the policy out of the view and reports it separately. |

For each library, the build runs TensileLite's logic check on the written file. The library record
keeps the last six lines of output from this build check. The load of the machine affects which
lines those are, so the tool compares only the counts `Total`, `Keep`, and `Reject`. If a count is
not among the six lines, the tool uses the count that the check recorded. It ignores all other text
in the six lines, including warnings and progress output in any format.

The tool compares all other fields of the build check individually, including the lines that
identify what the checker rejects. The build check records those lines without progress output, with
`FILE` in place of the path of the checked file and `UID` in place of each Solution UID. These
substitutions make the lines the same in two builds, so the tool compares them as recorded.

In the fields where a build records the paths of its own files, the tool replaces the path of the
job directory. It does so only if the value is the directory itself or a path inside it that is
spelled without `.`, `..`, or an empty component. The tool makes the same replacement in error
messages and log lines, where the whole path must meet the same condition and the path of the job
directory must start and end at path boundaries. In those lines, the tool also replaces a helper's
index and process ID, along with the random name of the directory used for the library check. The
tool leaves all other text unchanged, even where it begins with the path of the job directory. That
includes a note, the request, and the path of an external executable such as the scorer.

The view keeps everything else, including the following items.

- Derivation and scorer-call counters
- Stage names
- Build record
- Search settings
- Thread policy
- Selection check

The contents of `audit/`, including the guard rules of the workers, depend on the process layout, so
the tool does not compare them. The tool refuses a path or a diagnostic that already contains its
placeholder `<job>`.

## MCP tool

The [MCP server](mcp-tools.md) has a tool, `kintsugi_job_identity`, that calls the same functions as
the command and returns the same results. Pass one job of the current session to get its digest, or
two to compare them. If the jobs belong to different sessions, compare their digests or use the
command.

## Related pages

- [Reproducibility of zero-shot builds](shape-sampling.md#reproducibility)
- [Publishing and the freeze](publishing.md)
- [Shares](shares.md)
- [Selection](selection.md)
- [Zero-shot MCP tools](mcp-tools.md)
- [API reference](../api-reference.md)
