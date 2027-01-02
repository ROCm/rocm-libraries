# Workers and the CPU budget

A zero-shot build starts a separate worker process for each library. The workers and their helpers
share a CPU budget. Use the [budget limits](#budget-limits) to size a build for a machine or an
allocation. If a build holds CPUs longer than you expect, check for
[quarantined slots](#process-groups-and-quarantined-slots). The build
[confirms that a worker has exited](#worker-exit-confirmation) before the budget frees the worker's
slots. A caller that violates the budget module's [contract](#caller-contract) can stall the build.

## Library workers

Kintsugi starts each worker with the `spawn` method, so the worker imports everything in a fresh
interpreter. The worker installs its own [read guard](read-guard.md) and exits when it has finished
its library.

Each library has its own worker and executor. If the worker dies or synthesis raises an exception,
only that library fails, and the others run to completion. Changing the worker count leaves the
libraries and any partial records of failed libraries unchanged. Some
[parts of a record](#job-record), such as the times and the process counts, vary between runs.

A worker that dies leaves no file-read audit. If any file-read audit is missing, the driver
withdraws every library of the job, and the job verdict is `failed`. The driver moves every logic
file of the job to `withdrawn-audit/`, including any file that the worker published before it died.
[Publishing](publishing.md) describes this check and what each worker does at the end of its
library.

## Slots

The budget, implemented in [budget.py](../../advisor/zeroshot/budget.py), counts CPU slots. Each
slot in use accounts for one computing process of a library. That process is the library's worker, a
helper that you requested with an exact helper count, or a helper that the build lent to the
library. A lent helper holds its slot only while it has work. There is at most one worker per slot,
so live workers never outnumber the slots.

Each library's [helper processes](helper-processes.md) work alongside its worker to derive,
assemble, and score candidates. By default, command-line and MCP builds lend helpers to running
libraries once no library is waiting for a slot. A lent helper computes only while it holds a slot
that no library holds. If you call `build_all` directly, it starts helpers only if you ask for them.

If you request exactly N helpers per library, the budget charges each library N + 1 slots, or every
slot of the build if the build has fewer. Even a library whose helper count is larger than the
budget starts, but it runs alone, with more computing processes than the build has slots.

When a worker starts a tool such as the assembler or a logic check and waits for it to finish, the
tool holds no slot of its own. The [discovery probes](#discovery-probes) hold no slot either, unless
the caller passes their count as a function that claims slots from the budget.

## Budget limits

Kintsugi applies the following limits to the CPU count that the process's affinity mask and cgroup
quota allow.

- Under Slurm, Kintsugi caps the budget at the CPU allocation of the task. It reads
  `SLURM_CPUS_PER_TASK` if that variable is set and `SLURM_CPUS_ON_NODE` otherwise.
- The operator can cap the budget with `--cpu-budget` on the server, with `--workers` on the
  driver's command line, or with `KINTSUGI_CPU_BUDGET`.
- Kintsugi assumes 512 MB per worker unless you set `KINTSUGI_WORKER_MEMORY_MB`. To calculate the
  worker cap, it divides the available memory by that figure. The available memory is the smallest
  of the machine's memory, the cgroup limit of a container or a Slurm step, and the Slurm limit from
  `SLURM_MEM_PER_NODE` or `SLURM_MEM_PER_CPU`.
- The open-file limit caps the budget, because the parent process keeps 8 file descriptors open per
  live worker. A limit of 1024 open files allows 112 workers.

An MI (matrix-instruction) library can need more than 512 MB when you build all problem types. If
your allocation has little memory per CPU, set `KINTSUGI_WORKER_MEMORY_MB` to 768.

At startup, the command-line driver raises its soft open-file limit to accommodate one library
worker per CPU, up to the hard limit. Other entry points can do the same by calling the budget
module's `raise_file_limit` before the budget is detected.

`--workers` on the command line and `workers` in Python cap the slots that one build holds for its
libraries and their helpers. The value 0 means no cap.

## Library start order

The build expects MI libraries to take longer than the others, so it starts them first as slots come
free. It follows the planned order within each of the two groups. The job record lists the libraries
in planned order, whatever order they started in.

Builds that run at the same time in one [MCP server](mcp-tools.md) share its slots. A free slot goes
to the build that holds the fewest slots, and a tie goes to the build that was served least
recently.

## Threads

At startup, the command-line driver limits OpenMP, OpenBLAS, MKL, BLIS, vecLib, and numexpr to one
thread each in its own environment. A server that reads no existing logic does the same. Every
worker and every tool that the driver or the server starts inherits the setting. Each worker sets it
again before it imports the generator. `build_all` itself never changes the environment of its
caller.

For the minimum-cover solves, Kintsugi passes `threads=1` to HiGHS, which otherwise starts one
thread for every two CPUs of the machine.

## Logic check concurrency

TensileLite's logic check starts 24 threads, one per supported instruction set, so Kintsugi runs one
check at a time for every 24 CPUs of the budget. Each check waits for its turn without a timeout,
and Kintsugi never skips a check. A worker claims its turn with a byte-range lock that the kernel
releases when the process exits. If the worker dies, another worker can take the turn at once.

## Discovery probes

Before any library starts, the build probes the [problem types](problem-types.md), the forms, and
the MX cases of the architecture. The probes hold no slots of the budget unless the caller passes
the probe count as a function that claims slots for them.

An explicit probe count limits how many probe processes run at once.

- On the driver's command line, `--workers N` sets the count for the types, the forms, and the MX
  cases.
- In Python, `build_all(workers=N)` sets the count for the forms and the MX cases.
- `discovery_workers=N` sets the count for the types and takes precedence over `workers`. When N is
  above 1, the same holds for the forms.

Without a count, the calling process probes the types itself. For the MX cases, the MX module uses
`KINTSUGI_MX_WORKERS` if that variable is set and a third of the machine's CPUs otherwise.

When you run the driver from the command line or call `build_all` directly, the build makes its own
CPU budget. Its form probes default to the CPUs of that budget, and not to a third of the machine,
because an allocation can be a small part of a machine. Builds inside a server share the server's
budget, so their form probes still default to a third of the machine's CPUs.

[Shares](shares.md) spread the libraries of one job over several hosts. A share and a merge cap the
probe count at the number of CPUs in their budget, whether or not you state a count.

## Job record

The job record's `workers` and `cpu_budget` fields reflect any limit that you set with `--workers`
or `workers`. `cpu_budget` records the slot count, each cap, and which cap determined the budget.
`workers` is the number of libraries that run at once when each holds one slot. With an exact helper
count, each library is also charged slots for its helpers, so fewer libraries run at once. For
example, a build with four slots and one helper per library runs four libraries two at a time. The
build's first progress line reports both the slot count and the number of libraries that run at
once.

For a given request, changing the number of slots, helpers, or probe processes leaves the libraries,
their kernels, and their verdicts unchanged. The [comparison of two frozen jobs](job-identity.md)
ignores the following parts of a record, because they describe the run and differ between two
builds.

- Solution UIDs
- Times
- Process IDs and counts
- Worker and CPU counts
- Helper rows of an audit

[Stage records](stage-records.md) describes the timing and process counts that a build records.

The budget also counts the [slots that stay charged](#process-groups-and-quarantined-slots) after a
library has ended, but the job record omits that count.

## Process groups and quarantined slots

At startup, each worker makes itself the leader of a new process group and reports the group ID. A
worker that cannot lead a process group fails as soon as it receives its library, before any work on
that library starts. This happens when the platform has no process groups or does not allow the
call.

Each helper watches its worker and exits within half a second after the worker exits, unless the
helper is stopped or stuck in native code.

After a worker has exited, the budget frees its slots once the worker's process group is empty. If a
process remains in the group after ten seconds, the build receives the library's outcome and the
slots stay charged to the budget. Such slots are quarantined. A process left in the group is
typically a tool that the worker started or a helper that could not exit on its own.

The budget withholds quarantined slots from other libraries and helpers, but the build continues
without waiting for those slots. The budget starts to watch the worker's process group before the
build receives the library's outcome. As soon as it sees that the group is empty, it frees the
slots, without waiting for anything that the outcome triggers. After 1,000 seconds, the budget
counts the slots as lost, whether or not anything in the group is still running. Lost slots stay
unavailable for the life of the process that owns the budget. If the loss makes a request impossible
to satisfy, the request fails without waiting.

The build uses the PID from the worker's process handle as the process group ID. It never signals
the group, because the kernel may have given that number to another process by then. The build
treats the group as empty only if the kernel reports that no such group exists. If the query
succeeds or the kernel refuses it, the build cannot confirm that the group is empty, so the slots
stay charged. The slots also stay charged if someone else stops or hides a process of the group, or
if the group ID has gone to another group.

A cancelled build withdraws the libraries that it has not started, so it does not wait for
quarantined slots.

## Cancellation

A caller cancels a build by setting a flag, which a thread of the build polls every half second.
When the flag is set, the thread sets the cancellation event that the workers see and does nothing
else.

Inside the `with` block of its library pool, the build waits up to half a second at a time for the
next library outcome. After each wait, it checks the event and leaves the block if the event is set.
Detecting a cancellation therefore takes about a second of polling plus the time to handle any
outcomes that have already arrived. On exit, the block waits for the running libraries, whose
workers see the event, but not for quarantined slots. The two half-second polls place no bound on
how long a running worker takes to stop.

The thread that leaves a pool's `with` block cancels the libraries that have not started, one after
the other. If a caller registered a callback on one of their futures with `add_done_callback`, that
same thread runs it. The callback must not block on anything that the thread holds or on another
library of the pool.

If you wait for the pool's futures in some other way, the libraries that have not started stay in
the queue until you leave the `with` block.

## Worker exit confirmation

Closing a library's executor normally confirms that its worker has exited. If the executor fails to
close, the build terminates the worker through its own handle to the worker process and waits for
the worker to exit. The build does the same if the executor spawns a worker but never gives it its
library because the executor's own thread could not start. Either way, the library fails, with its
own error if it had one. If terminating the worker fails too, the exit is unconfirmed and the slots
are lost at once.

When a library is submitted, the build process starts a separate thread for it. The thread closes
the library's executor, settles the library's slots, and then hands the outcome to the build,
without waiting for any other library. The slots are therefore free or quarantined before the build
receives the outcome, or lost if the worker's exit could not be confirmed.

## Caller contract

The budget module's docstring describes its contract with the Kintsugi modules that call it. Callers
pass module-level functions and picklable arguments, and they use plain integers and booleans for
counts, limits, and flags. The budget reports errors to callers as ordinary exceptions.

When callers follow the contract, the budget never runs a submitted object's code while it holds its
lock. Under the lock, it does not release, call, compare, hash, or convert a submitted object. The
thread that starts requests keeps no reference to a call once it has started that call.

The following limits apply to code that runs under the budget's lock and to object lifetimes.

- The budget holds its lock while it opens its files, checks the machine's resources, and starts its
  threads. The audit hook of the session's read guard runs under that lock and can deny access to a
  path.
- If starting a call raises an error, the traceback keeps the call's arguments until the call is
  settled.
- The contract does not specify when an object is destroyed.

The contract excludes the following objects, any of which can stop a build from making progress.

- An object whose finalizer, conversion method, or comparison method calls into the budget, waits
  for another budget call to finish, or raises an exception
- An audit, profile, or trace hook that does the same
- An executor factory that must be released before another operation can proceed
- An executor whose futures run a blocking callback before the budget's own callback

## Related pages

- [Publishing](publishing.md)
- [Helper processes](helper-processes.md)
- [Stage records](stage-records.md)
- [Shares](shares.md)
- [Read guard](read-guard.md)
- [Zero-shot MCP tools](mcp-tools.md)
