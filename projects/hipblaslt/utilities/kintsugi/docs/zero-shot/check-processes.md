# Check processes

When you run the driver from the command line, the build can start check processes that parse the
job's logic files for the problem-type coverage check and the [freeze](publishing.md). During a
merge of shares, they serialize each library record again so that the merge can compare digests. The
build process still reads every file and checks every library and record in the same order as it
does without check processes, but it reads some files earlier. After a refusal, the session's
file-read audit can therefore list paths to files that a build without check processes would never
have opened.

## Requirements

The driver enables check processes for a command-line build when the platform and the CPU budget
permit. If you call the freeze, the coverage report, or the merge check from Python, it runs without
check processes by default. To enable check processes, use the `beside` and `checking` context
managers in [coverage.py](../../advisor/zeroshot/coverage.py), as the driver does. A build that an
MCP server runs has no check processes. The server's discovery does not run on the same CPU budget
as its builds.

The freeze loop and the merge check each start check processes only after reading at least 256 KiB.
The coverage check starts none if it has no MX library to check. Even a command-line build starts no
check process in the following cases.

- Python is older than 3.12.
- A new pipe holds less than 64 KiB, or the interpreter's path and arguments take more than half of
  that. The build uses the combined size of the path and arguments to estimate how many bytes a new
  process receives at startup. The actual number can be higher.
- The process pool's termination signal is ignored or blocked.
- The build has one worker.

In each of these cases, the build runs exactly as it does without check processes.

Check processes also require the build process and a fresh Python process to parse files the same
way. The first check process reports its interpreter, its text encoding, and its limit on integer
digits, along with PyYAML's safe loaders, code, and tables. The build compares these values with its
own. If the build detects a run-time change in its own process, it parses the files without check
processes. Adding a constructor or a resolver triggers this fallback, and so does replacing a
function or a class.

Check processes do not support a run-time change that the comparison cannot detect. For example, the
comparison cannot tell that a name used by a PyYAML function now refers to another object. It also
misses code that runs during a parse and returns a different result in another process. If the
comparison misses a change, enabling check processes can change the result of the coverage check or
the freeze.

## Parsing in check processes

The coverage check and the freeze each loop over the job's libraries and read a library's files
before they check it. Parsing logic files takes nearly all the time in both loops. The coverage
check parses the entire logic file of each MX library, while the freeze parses every published file.

Before checking a library, the build can read ahead by at most one library per check process. Check
processes parse those bytes on [the build's CPU slots](workers-and-budget.md) while the build
continues reading. Each CPU slot runs at most one check process. A build has at most
`min(items, the build's workers, 128)` check processes, where the items are the libraries to parse.
[Stage records](stage-records.md) explains how the `gate` and `freeze` stages record the use of
check processes.

The build passes file contents to check processes as bytes, so they never open a file of the job.
Each check process runs the build's parsing code under a [read guard](read-guard.md), and the build
trusts the result that it computes. The session's file-read audit counts what each guard checked.

## Work in the build's own process

With or without check processes, the build process reads every file in the same order. It checks
each library in turn, using the result of parsing the exact bytes that it read for that library.

In the following cases, the build cannot rely on a check process to return the result that its own
parse would produce, so it parses the file itself.

- The check process reports a parse error, so the build parses the file again to get the exact error
  and message from its own process.
- The result contains a value that pickling could change, such as a set or a NaN.
- The build process has fewer recursion levels left than the check process was given for the parse.
- The check process dies.
- The job is cancelled.

If the coverage check falls back to the build process for a file that it read ahead, it parses from
the interpreter's text stream for those bytes. Decoding then succeeds or fails exactly as it does
without check processes.

Freeze verification reads and hashes each file in the caller's process and never uses check
processes.

## File read timing

If the freeze refuses a job while it checks a library, it has already read the files of later
libraries, at most one library per check process. Without check processes, the freeze would never
open those files. The session's audit lists their paths and records any of those reads that the
guard refuses. If a read of one of those files never returns, the stage hangs before the freeze can
refuse the job.

With check processes, the coverage check reads each MX library's entire logic file before it sends
the bytes to a check process. Without check processes, the parser stops reading as soon as it
rejects the input.

With or without check processes, the audits of a library's helpers come immediately after the
library's own files in the read order. The freeze uses those audits when it checks the library. When
the freeze reads ahead, it reads a library's files before it checks the earlier libraries, whether
or not the library has helpers.

When the freeze reads a file ahead, it seals the hash of the exact bytes that it checked. If a logic
file, a record, a worker's audit, or a helper's audit changes after that read, the freeze still
seals the file as it was read, and verification then reports the mismatch. If a helper's audit is
replaced by another file during the read, the bytes differ from what its worker wrote, so the freeze
is refused.

If the freeze first reads a helper's audit when it reaches the library, as it does without check
processes, it checks the library with that read and reads the audit again after the loop to compute
the hash. The freeze is refused if a change persists until the second read, but a change that is
reverted before then goes undetected.

If the freeze cannot account for all of a library's helpers, it reads no further, just as on a read
error. It refuses the library only when it reaches that library, by which time it has read the
helpers' audits. Without check processes, the freeze might refuse the library for another reason
before reading those audits.

## Error handling

On a read error, the build stops reading at once, but it raises the error only when it reaches the
affected library.

If reading ahead raises `SystemExit` or `KeyboardInterrupt`, the build does not defer the exception
the way it defers a read error. The stage ends at once, before the build checks the libraries that
it read earlier.

When the stage ends, the build waits for the running parses to finish and does not terminate any
process.

When a check process dies, Python's process pool terminates the remaining check processes, and the
build goes on parsing in its own process. If the pool has not returned all the parse results by
then, the guard counts of its processes are incomplete. The session's audit then records a refusal
for each of those processes, so the audit is not clean.

During the coverage check, these refusals make the job fail its build checks. If a check process
dies during the freeze, the failure appears only in the session's audit file, because the build has
already written the job record.

## Check processes in a merge of shares

During a [merge of shares](merging-shares.md), serializing each record must reproduce the exact
bytes that its library wrote to the record file. The merge uses check processes only to serialize
the records again and hash the results. They do so a few records ahead of the record that the merge
is checking, at most one record ahead per check process. Each check process works from the bytes
that the merge read and hashed for its record.

The last member of a record contains the sha256 of each file that the library wrote. The merge
leaves that member empty when it sends the record, so the check process never receives the digest
that it is asked to compute. The merge sends a record to a check process only if the record's final
bytes match the share's serialization format.

The merge compares the returned digest with the digest that the record lists for its record file,
and it can skip its own serialization if they match. After any other response, or none, the merge
serializes the record itself, so every refusal rests on a digest that the merge computed.

The check process decodes the record only as UTF-8, so no codec is loaded for a record. It never
opens a file from a share or from the job. The merge still reads, hashes, and decodes every file
itself, checks every record in plan order, and copies every file.

If the build has one worker or the CPU budget leaves no slot for the check, the merge check runs
without check processes. The merge honors a cancellation request that arrives while the check waits
for a slot.

When a check process dies, the merge serializes and hashes the remaining records itself. As in the
coverage check, the job fails its build checks if the process dies while a result is still
outstanding for a record that was sent to the pool.

## Blocking files

The build stops reading ahead if a file is not regular or if opening it would block.

The freeze checks file types without blocking. If a library's logic file, record, or worker's audit
is not a regular file, the freeze releases its check processes. When it reaches that library, it
opens the files again, and from then on it reads and checks one library at a time.

If a helper's audit is not a regular file, or if opening it would block, the freeze also stops
reading ahead. After the last check process exits, the freeze reads that audit and the remaining
helper audits as it would without check processes. It checks the library using those audits and the
data it already read, so it never opens any of the library's files twice. To avoid unblocking a
writer that waits on a FIFO, the freeze checks the audit's file type by name before it opens the
file.

In three cases, check processes can cause the freeze to block or the caller's audit hook to refuse a
read.

- The freeze checks the file type and opens the file in two separate calls. If a FIFO replaces the
  audit between those calls, the freeze opens the FIFO and unblocks its writer without reading any
  data. When the freeze reaches the library, it waits for another writer. Without check processes,
  the freeze would read the first writer's data. The freeze still seals only files that it checked.
- To read ahead without waiting, the freeze opens files with `O_NONBLOCK`. That flag can cause the
  caller's audit hook to refuse a read that it would allow without check processes.
- The interpreter's resource tracker keeps its pipe open for the life of the process. Python starts
  the tracker the first time a process spawns a child, and the build spawns both library workers and
  check processes. If a library file links to the tracker's pipe descriptor and check processes have
  started, the freeze blocks when it reaches that library. If the process has never spawned a child,
  the link is dangling, so the freeze refuses the library.

## Related pages

- [Publishing](publishing.md)
- [Stage records](stage-records.md)
- [Merging shares](merging-shares.md)
- [Workers and the CPU budget](workers-and-budget.md)
- [Read guard](read-guard.md)
