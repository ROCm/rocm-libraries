# Publishing

At the end of a zero-shot build, each worker writes its selected kernels to a logic file. The worker
publishes the file only if TensileLite's logic check accepts a staged copy and the loader reports
`accepted` or `unchecked`. After all workers exit, the driver checks the job and writes the verdict
to the job record. If any library remains published, the driver attempts to freeze the job. When you
verify the freeze against the build's digest, you can detect changes to published logic files,
worker records, and the job record.

## Steps and guarantees

A separate [worker process](workers-and-budget.md) builds each library. When the
[selection check](selection-check.md) stops the round loop, the worker writes the logic file and
validates it before publication.

| Step | Process | Guarantee |
|---|---|---|
| Writing | Library's worker | The selected kernels are in one Origami logic file with fresh solution UIDs. |
| Validation | Library's worker | TensileLite's logic check reads a staged copy of the file. Where the generator is installed, TensileLite's loader reads the same copy first. |
| Publication | Library's worker | A logic file is in the job directory only if the logic check accepted it and the loader did not reject it. |
| Driver checks | Driver | No library stays published unless every worker has a clean file-read audit. The problem-type coverage check and the verdict are recorded. |
| Freeze | Driver | A successful freeze seals the bytes that the workers validated, so verification against the build's digest detects changes to any sealed file. |

## Writing the logic file

[synth.py](../../advisor/zeroshot/synth.py) calls the writer in
[oracle.py](../../advisor/zeroshot/oracle.py) for one combination of architecture, type, and layout
at a time. The writer emits an Origami logic file with `LibraryType: Prediction` and `CUCount: None`
in the header. It assigns each solution a fresh SolutionUID and, like TensileLite's
`createLibraryLogic`, writes only the fields that differ from `defaultSolution`.

If TensileLite uses chip IDs in its predicates for the architecture, the writer sets `DeviceNames`
to those IDs. Otherwise it uses `["Device 0000"]`, the placeholder that TensileLite's own converter
writes. The writer always supplies at least one entry in `DeviceNames`, because an empty list fails
the chip-ID check during a hipBLASLt build.

## Validating the staged copy

The worker first writes the logic file as a staged copy, in a temporary directory of its own under
the job's output directory. The logic check reads the staged copy, as does the loader if the
generator is installed.
The separate directory isolates both checks from files that other workers write concurrently for
other layouts in the same output directory.

The worker calls TensileLite's library loader through
[advisor/library.py](../../advisor/library.py) to load the staged file without sample sizes. The
loader reports `accepted` or `refused` when the generator is installed and `unchecked` otherwise. If
the loader invalidates some of the kernels that TensileLite derived from their parameters, the
worker rewrites the file without those kernels and records them as withdrawn by the loader. The
library's selection check then fails and names the withdrawn kernels.

The oracle module then starts a subprocess to run the same TensileLite logic check that a hipBLASLt
build runs on its logic files.

```
python -m tensilelite logic FILE --architecture ARCH --use-bundled-known-bugs --check-all
```

The worker rejects the file if this check fails.

## Publication

The worker publishes the file under the job's output directory if the logic check accepts it and the
loader reports `accepted` or `unchecked`. Publication never overwrites an existing file. The
library's row records the combined result of the two checks.

| Logic check | Loader | Publication status | Row outcome |
|---|---|---|---|
| Accepted | `accepted` | Published | `built` |
| Accepted | `unchecked` | Published | `written_not_loaded` |
| Accepted | `refused` | Not published | `failed` |
| Rejected | Any | Not published | `failed` |

The selection check determines when the round loop stops and records why. A failed selection check
rules out `checks_passed` for the job without affecting publication. See the
[overview](overview.md) for the different meanings of "built".

## Driver checks

After all workers have exited, `build_all` in [driver.py](../../advisor/zeroshot/driver.py) checks
their [file-read audits](read-guard.md). A clean audit records no refused reads and accounts for
every helper process that the worker starts for its library. If any worker's audit is missing or is
not clean, the driver moves all the job's libraries to `withdrawn-audit/` and marks each one as
withdrawn. The driver also moves any logic file missing from the worker records to
`withdrawn-audit/`. These files come from workers that died after publication.

The driver then runs the [problem-type coverage check](coverage-check.md), computes the verdict, and
writes the job record.

## Job verdict

The job verdict is `checks_passed`, `checks_failed`, or `failed`. The driver assigns `checks_passed`
only if the job passes all of the following build checks.

- The outcome of the job is `built`, which requires every library row to be `built` and the
  problem-type coverage check to pass.
- The loader accepts every library, and every library passes its selection check.
- The workers run with the search settings that the job records.
- Every worker has a clean file-read audit.
- The session runs under an active read guard that records no violation.
- Every required setting is met.
- The build record is complete.

If a build check fails and at least one logic file remains published, the driver assigns
`checks_failed` and lists every failed check in the verdict. The verdict is `failed` if no worker
publishes a logic file, if the driver withdraws every published file, or if the freeze is refused.

The driver computes the verdict before the freeze, which seals it with the job record. Kintsugi
publishes the finished job with the final verdict, which also requires the freeze to verify against
the build's digest. For a build through MCP, the job runner recomputes the final verdict to
determine the job state shown to the client and the first line of text in the tool result.

## Job record

The driver writes the following information to the job record, `zero-shot-job.json` in the job
directory.

- Scope of the job
- Outcome of each library
- State of the file-read audits
- Result of the coverage check
- Request assumptions
- Build record
- Verdict

Each worker returns a sha256 for its record, each of its audits, and each logic file it publishes.
The driver stores these hashes under `written` in the job record so the freeze can check the files
on disk against them. The [generated API reference](../api-reference.md) lists the schema for
`zero-shot-job.json` and documents the module that writes the file.

The build record identifies the commit and indicates whether the tree had local changes. It also
contains the following build and session data.

- Hashes of the sources, the scorer, and the toolchain
- Limits and search settings that the workers ran with
- Device masks and device nodes of the session
- Initial working directory of the session

The trace review uses that directory to resolve relative paths. Because
[provenance.py](../../advisor/zeroshot/provenance.py) runs git, it collects the build record before
the read guard starts. It limits its git queries to the relevant paths.

The build checks fail if any value in the build record is unavailable or if the record contains only
a status for that value.

## Support table

[support.py](../../advisor/zeroshot/support.py) builds `support_matrix`, a human-readable table in
the job record. Each data type has a row labeled `input->output/compute`, with one cell per
transpose. The table includes supported data types even if a narrower request left them out.

| Cell | Meaning |
|---|---|
| `passed` | Kintsugi builds the library, TensileLite's loader accepts it, and the library passes its selection check. |
| `built` | Kintsugi builds the library and the loader accepts it, but the job record does not show that the library passed its selection check. |
| `failed` | The request includes this supported combination of data type and transpose, but the job has no built library for it. |
| `not_requested` | The architecture supports this combination of data type and transpose, but the request leaves it out. |
| `not_supported` | The hipBLASLt API does not allow this combination, TensileLite has no kernel for it, or the target architecture has none. |
| `not_buildable` | A TensileLite kernel assembles, but Kintsugi cannot build a library from it. |
| `undetermined` | The support check cannot determine why no kernel assembles. |
| `check_error` | The support check itself fails. |

For each built library, the cell includes the kernel count. For a data type with MX cases, each
transpose has an extra cell that counts the libraries of that transpose's MX cases. The `text` field
stores the table as a sequence of lines. Because the table omits paths and times, two builds of the
same request produce identical tables.

To print the job's support table, pass the job directory as `JOB`.

```
python -m kintsugi.advisor.zeroshot.support JOB
```

If the job record has no stored table, the command computes one from the rest of the record. Such a
record does not list the supported data types that a narrower request left out, so the computed
table lacks them too.

## Freeze

At the end of the build, the driver attempts to freeze each job that still has a published logic
file after its checks. It skips the freeze if it withdrew every library. Before sealing the job,
[freeze.py](../../advisor/zeroshot/freeze.py) reconciles the files on disk with the workers'
reports.

### Reconciliation

For each published library, the freeze reads the logic file, the worker's record, and the worker's
audit to check the following conditions.

- The sha256 of the logic file on disk matches the hash of the file that the worker validated and
  published.
- The worker record identifies both the logic file and the published library.
- The worker record contains a nonempty kernel list with distinct solution UIDs.
- The library's row in the job record lists the same kernel count as the worker record.
- The logic file and the worker record list exactly the same solution UIDs.
- The worker's file-read audit is clean.

Before sealing a logic file, worker record, or audit, the freeze compares the file's sha256 with the
corresponding hash under `written` in the job record. A file that was edited, added, or removed
after its worker finished is therefore not sealed, even if the recorded hash of that file was edited
to match.

The freeze reads each logic file, worker record, and worker audit once, so it parses and hashes the
same bytes. For the job record, it uses the sha256 of the bytes that the build wrote. These checks
prevent the freeze from sealing bytes that were not validated or a kernel list that differs from the
one in the logic file.

The audit of a helper process is the exception. The freeze judges it from one read while reconciling
the helper's library, and hashes it from a second read after it has reconciled all libraries. The
freeze is refused if that hash differs from the hash that the worker returned, but the comparison
misses changes reverted before the second read. If a
[check process](check-processes.md) reads an audit in advance, the freeze checks and seals the same
bytes.

If any check finds a mismatch or the job directory contains an unpublished logic file, the freeze is
refused and the job fails.

### Sealing

The freeze writes three files.

- `libraries.sha256` lists the sha256 of each published logic file.
- `freeze.json` contains the digest of `libraries.sha256` and a sha256 for the job record, each
  library record, and each audit. It also lists the published libraries with their solution UIDs
  and includes the verdict, the coverage check, and the build record.
- `FROZEN` contains the sha256 of `freeze.json`, which is the digest that the build issues for the
  job.

The freeze seals the coverage check's form rows (`coverage-forms.json`) along with the records, then
makes the sealed files and library directories read-only in place. Evaluation writes to the
`evaluation/` subdirectory, so the job root stays writable. Verification relies on hashes because
the owner can restore write access.

### Verification

Both the MCP tool `kintsugi_freeze_check` and the following command recompute every hash in the
freeze. The tool serves the jobs of its own session, while the command works on any job directory.

```
python -m kintsugi.advisor.zeroshot.freeze verify DIR
```

Verification returns `verified`, `not frozen`, or `mismatch`. If any files differ, the result
identifies the first one. The tool and the command report any writable frozen files but do not rely
on file permissions.

The tool and the command check the files against the freeze in the job directory. The MCP server
keeps the build's digest for the session, so the tool also compares it with the digest of the freeze
on disk. If the two differ, the tool reports `mismatch` even when every file matches the freeze in
the directory.

The command prints the digest of the verified freeze but has no copy of the build's digest. If you
saved the build's digest, compare it with the printed value. Without that comparison, a job passes
verification even after its owner edits and reseals it.

The evaluation tools refuse a job unless its freeze verifies, so no evaluation step can start before
the freeze. The tools resolve library paths relative to the verified job directory, so they use the
new location if you move the job.

## Steps after the freeze

After the freeze, Kintsugi uses the CPU to check its own records and to plan and record a GPU
evaluation that runs outside Kintsugi. None of these steps tests a kernel's output.
[Evaluation after the freeze](evaluation.md) describes the plan, the result sets, and the acceptance
check, and [Run-time conditions](run-time-conditions.md) describes the requests that the plan times
beyond the base request.

## Related pages

- [Selection check](selection-check.md)
- [Workers and the CPU budget](workers-and-budget.md)
- [Stage records](stage-records.md)
- [Check processes](check-processes.md)
- [Shares](shares.md)
- [Read guard](read-guard.md)
- [Evaluation after the freeze](evaluation.md)
