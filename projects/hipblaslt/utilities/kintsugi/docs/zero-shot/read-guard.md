# Read guard

A zero-shot build must not read existing logic files or built libraries. In every Python process of
the build, the read guard refuses those reads, logs each path that it sees, and records each refusal
as a violation. The job's build checks use these file-read audits. The guard cannot see reads by
native code, so Kintsugi needs an external trace of the server and its descendants to check them.

## Audit hook

The guard is a Python audit hook (PEP 578), implemented as `LibraryFree` in
[guard.py](../../advisor/zeroshot/guard.py). The hook runs inside the process and checks file opens,
directory listings, file copies, and renames.

When the hook denies access, it records a violation and raises `PermissionError`. The access log
and any violations form the file-read audit of the process. The guard is not a sandbox, because it
audits only these Python operations and misses file access by native code
([Limitations](#limitations)).

## Guarded processes

The `--no-existing-logic` flag enables the guard for the entire server at startup. Individual
requests cannot enable or disable this mode. In this mode, all library builds are zero-shot builds,
and the server rejects calls to the [MCP tools that need the logic tree](mcp-tools.md). The
command-line driver also runs under a guard.

The server's session guard denies access to the logic root and to every path in
`KINTSUGI_DENY_PATHS`. It allows access to the work directory itself but denies the entries that
were already there when the server started, including jobs from other sessions. The guard writes its
audit to `library-free-audit.json` in the work directory.

Every library worker installs a guard of its own, and so does every helper process.
[Check processes](check-processes.md) are guarded while they parse. Kintsugi collects the build
record before starting the guard because it needs to run git.

## Denied paths

Denied roots are directories given to the guard, such as the logic root. The guard looks for denied
fragments such as `/Tensile/Logic/` anywhere in a path to identify existing kernel libraries. File
name patterns such as `TensileLibrary*` and `*.hsaco` match installed or built kernel libraries. The
full lists of fragments and names are in the guard module. The rules apply in the following order of
precedence.

1. The guard always denies a file whose name matches a pattern for a built library, even inside an
   allowed root.
2. When a path is inside both an explicitly denied root and an allowed root, the deeper root takes
   precedence, and at equal depth the allowed root wins. Entries present in the work directory at
   startup stay denied because each is a denied root below that directory.
3. The fragment rules apply only when no allowed root contains the path.

The guard checks every path twice, once as the absolute lexical path and once as the real path with
links resolved. If the path is a byte string, the guard decodes it before either check.

Of the data files derived from shipped logic, a worker's guard allows only the
[evidence file for the required epilogue features](required-settings.md). Synthesis still does not
read a logic tree.

## Audits in the job verdict

The [build checks](publishing.md#job-verdict) use the worker and session audits to determine the
job's verdict.

If any worker's audit is missing or unclean, the driver withdraws every library in the job. A clean
worker audit records no violation and accounts for all of the library's
[helper processes](helper-processes.md). Each helper must be listed once, exit with code 0, and
produce its own audit with no violations.

In the job record, `file_read_audit.session` identifies the server process, lists the guard's roots,
and records the violation count at the end of the job. A session counts as guarded only if the guard
was checking the process. The job fails its build checks if the session had no guard, an inactive
guard, or a recorded violation. For a [job built from shares](merging-shares.md), the build checks
apply to each share's session and to the merge session.

The server closes its own audit file when the session ends, so each job records the state of the
session as the job finishes.

## Limitations

The hook can miss Python file operations that use paths relative to a directory descriptor
(`dir_fd`). It cannot see file access by native code, including C extensions, compiler subprocesses,
and assembler subprocesses. Kintsugi can check those accesses only if you capture an external trace
of the whole process tree.

The read guard does not control GPU access. In `--no-existing-logic` mode, the server refuses to
start unless `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`, and `CUDA_VISIBLE_DEVICES` are all -1.
The `--require-masks` option controls this check. Workers set only `HIP_VISIBLE_DEVICES` by default,
and you have to hide the device node yourself.

## Trace review

Set all three device masks to -1 before you start the server under `strace` with file and process
tracing.

```
export HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1
strace -f -y -e trace=%file,%process,chdir,fchdir -o TRACE \
    python3 -P -m kintsugi.mcp --work-dir DIR --no-existing-logic
```

TRACE is the file that `strace` writes, and DIR is a fresh work directory. A server that was started
without `strace` leaves no trace to review. The [build runbook](runbook.md) lists the remaining
environment settings and includes a wrapper script that runs this command.

The command below and the MCP tool `kintsugi_strace_review` use
[attest.py](../../advisor/zeroshot/attest.py) to review the trace. After the server exits, replace
JOB with the directory of the frozen job and run the command.

```
python3 -m kintsugi.advisor.zeroshot.attest TRACE --job JOB
```

The review examines the system calls in the trace that specify a path. It resolves relative paths
against the working directory of the calling process and checks each path against the guard's fixed
rules and the denied roots that the job recorded. Opening or executing a denied path counts as a
violation. The review lists separately any call that only asks about a denied path, such as a stat,
because that call shows that the path exists and not what the path contains.

Kintsugi binds each review to a specific job and its freeze. Every input except the trace comes from
that frozen job. The review requires a traced session and refuses a trace that does not belong to
the job. The trace must show the job's server process and a process that writes the job record. It
must also show that every worker descends from the server, writes its own record, and exits. A trace
of the merge alone cannot show what the shares read, so the review rejects jobs with a `shards`
section.

The review reports `clean`, `violations`, or `inconclusive`. For each open, it checks the descriptor
path in the trace and reports a violation if the open follows a link into a denied root. An
unreadable trace line, an unresolved path, or a truncated descriptor path makes the result
`inconclusive`. Kintsugi never counts that result as `clean`. The review does not examine hard links
or the second path argument of `rename`.

The review writes `evaluation/external-audit.json` and keeps a compressed copy of the trace beside
it. Both files are outside the frozen set. The review holds the evaluation lock while it writes
them, so an acceptance check that starts once the job has its lock file reads both files or neither.
If `evaluation` is a symbolic link, the review refuses it and does not take the lock.

The [acceptance check](evaluation.md) reruns the review with the saved trace and the frozen job. It
accepts the stored record only if the new record matches it exactly.

The MCP tool `kintsugi_strace_review` checks the path of the trace before and after it opens the
file.

- The trace must be a regular file under the server's work directory or one of its evaluation roots.
  The tool refuses any path that the session guard denies.
- After taking the evaluation lock, the tool opens the trace exactly once, using the validated path.
  It never passes the supplied name to the open call. The tool then applies the same checks to the
  descriptor path exactly as the kernel reports it, without resolving links again.
- The tool rejects the trace if the file has been removed by the time it checks the descriptor
  path. Once both checks pass, the review reads from the open descriptor, even if the supplied name
  points elsewhere before or after the open.
- The suffix of the supplied name determines whether the tool reads the trace as gzip (`.gz`).
- If you call the tool in the session that built the job, it reviews only the part of the server's
  trace that `strace` has written so far. The command reviews the whole trace after the server has
  exited.

## Operator responsibilities

Set `KINTSUGI_DENY_PATHS` for any additional paths that the build must not read. Hide the device
node, then follow the [build runbook](runbook.md) to start the server under `strace` in a fresh work
directory. After the server exits, run the trace review command in the
[evaluation runbook](runbook-evaluation.md).

## Related pages

- [Design decisions and enforcement](design-decisions.md)
- [Publishing](publishing.md)
- [Evaluation after the freeze](evaluation.md)
- [Zero-shot MCP tools](mcp-tools.md)
- [Limitations](limitations.md)
