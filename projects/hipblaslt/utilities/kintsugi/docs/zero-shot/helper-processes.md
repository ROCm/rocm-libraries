# Helper processes

A library's worker can start a pool of helper processes that derive candidates, assemble kernels,
and score kernel-size pairs alongside the worker. Each helper keeps its memory until the library
finishes but uses a CPU only while computing. Helpers wait between batches and during selection,
dispatch replay, and writing. The pool is implemented in
[helpers.py](../../advisor/zeroshot/helpers.py).

## Helper count

The build function defaults to 0 helpers, so each library runs entirely in its worker. The
command-line driver and MCP builds default to `--helpers spare`, which lets libraries borrow
helpers when the CPU budget has spare capacity. Use `--helpers N` to give each library exactly N
helpers.

[Sharing work with helpers](#sharing-work-with-helpers) changes when the work runs. If a library
builds successfully, the worker selects the same kernels and records the same counters as it would
without helpers, so the logic file contains the same solutions. The file-read audit lists the
helpers. If the library fails to build, its partial record can differ from the one produced without
helpers.

## Lending helpers from spare capacity

With `--helpers spare`, each library starts with an empty helper pool and one budget slot (one
CPU). Once the build has submitted the entire batch of libraries and no library is waiting for a
slot, the budget lends helpers to running libraries. The library with the fewest helpers gets
priority. The code in [budget.py](../../advisor/zeroshot/budget.py) and
[driver.py](../../advisor/zeroshot/driver.py) enforces the following limits on lending.

- A library can borrow up to 23 helpers (`driver.SPARE_MOST`). At that limit, each of the 24
  processes, including the worker, handles two of the 48 candidates in a generation.
- The budget lends at most two helper processes per spare slot (`budget.PROCESSES_PER_CPU`).
- No library gets more helpers than there are spare slots.
- The budget lends a helper only if there is enough memory for another worker process. If the
  memory limit is unknown, the budget allows one process per slot.

The budget counts each lent helper until its library's worker exits, and it tracks that count
separately from its CPU slots. It allows two processes per CPU if the allocation has enough memory
for two workers per CPU. At the default of 512 MB per worker, that requires 1 GB per CPU. With less
memory, the budget allows as many processes as fit, with a minimum of one per CPU.

If `--workers` is below the budget's CPU count, it caps the combined number of library workers and
helpers in the build. At or above that count, `--workers` caps the number of slots, while available
memory limits how many helpers can run.

## CPU slots for helpers

Lent helpers take their own CPU slots, while a library with an
[exact helper count](#exact-helper-count) holds the slots for its helpers.

A slot is spare if no library holds it. The budget publishes the number of spare slots as a single
integer in an unnamed file. When a library takes a slot, the budget lowers the number before the
library starts.

Before installing a function and before each call, a lent helper tries to take a spare slot. It
takes a slot with a non-blocking lock on one byte of the file, at an offset below the published
number. After returning the result, the helper releases the slot unless another call is waiting. If
it cannot take a slot, it computes nothing and immediately hands the call back to the worker, which
always has a slot and executes the call itself.

When a library has a batch ready, its helpers compute on the CPUs that another library's helpers
leave idle. Except in the following cases, the number of CPU slots limits how many processes can
compute at once.

- A helper starts up, writes its audit, or finishes a call on a slot that a new library has taken
  (see [Work without a slot](#work-without-a-slot)).
- A library with an exact helper count requests more slots than the budget can provide.
- A worker runs a [build check](workers-and-budget.md).

The helper owns the lock, so if the library's worker dies, the slot stays locked until the helper
exits.

### Work without a slot

Interpreter startup and the imports in a helper's entry module run once per process without a CPU
slot. The helper also writes its audit without a slot at shutdown.

A library that starts while helpers compute on the spare slots takes a slot from them. The helper
on that slot releases it after its current call. This happens only when a second build runs on the
same budget, because a build submits every library before the budget lends a helper.

While helpers are on loan, a new request waits for a library to finish if there is too little
memory for its worker.

### Starting helpers

The worker reads its helper limit from an integer that it shares with the budget. Its pool starts
more helpers only when all of the following conditions hold.

- A batch or request still has work that no running helper has picked up.
- The number of running helpers is below the limit.
- Every running helper has already used a CPU slot for computation.

The first time these conditions hold, the pool starts one helper. Each time it grows after that, it
doubles the number of running helpers up to the limit. The pool sends calls to a helper once the
helper has reported that it is ready. The helper installs a function on the first call that needs
it and runs only calls meant for that installation. It stays alive until the library finishes.

## Exact helper count

With `--helpers N`, or `helpers=N` in the build function, each library starts exactly N helpers
once it has [chosen its oracle](#derivations).

At startup, the library requests N + 1 slots and holds as many as the budget can grant. If the
budget cannot grant N + 1 slots, the library still starts all N helpers and runs alone, with more
processes than slots.

## CPU time and wall time

When helpers get CPU slots, the library takes less wall time to build, but synthesis uses more
total CPU time than it does in a single process. The worker handles sizes, writing, and checks on
its own, so helpers do not speed up those stages.

## Sharing work with helpers

### Derivations

The worker passes the pool to the oracle once per library, after the epilogue probe and the mode
choice determine which oracle to use. With an exact helper count, the pool starts all helpers when
the derivation function is installed. A pool of lent helpers starts a helper when a shared batch
or a split request has work for it. Each helper uses the library's toolchain and ISA data, so it
skips the assembler probe.

The worker uses separate oracles to probe the epilogue, choose the mode, and attach the required
epilogue features. Coverage probes also run in the worker, because the oracle refuses to assemble a
legality result without the derived `Solution`, which helpers do not return.

In a batch of derivations, Kintsugi sends each uncached parameter set exactly once, either to a
helper or to the worker. The worker puts each result in its request's original position, regardless
of completion order. Synthesis reads only the verdict, reasons, derived state, and digest that the
helper returns. The worker keeps the cache and the refusal tallies, records the first parameter set
to produce each digest, and tracks `generator_derivations`.

The worker and its helpers derive the same legality result for a parameter set, because the result
depends on the parameter set alone. [Legality](legality.md#derivation-independence) describes the
one case in which Origami must preserve that independence.

For a stub generator, one MI library, and one MAC library,
[test_helpers.py](../../tests/test_helpers.py) compares the records and logic files produced with
and without helpers. The job record omits the helper count from `options`, because that field
contains only search settings.

### Assembly

Helpers assemble kernels during the [feature probe](kernel-space.md) of the search space and when
Kintsugi adds candidates to a synthesis.

In both stages, the loops run the same code and visit the same points in the same order with or
without helpers. The counters, caches, and exceptions are unchanged. The loops differ only at
assembly points. If a helper has a verdict for the kernel, the loop takes the verdict, whether the
kernel assembles or not, and does not run the assembler. If no helper has a verdict, the worker
makes its own attempt to assemble the kernel, as it does without helpers.

A batch sent to helpers before a loop only supplies those verdicts. It never raises an exception,
updates a counter or cache, or waits for a helper. If a helper fails for any reason, or returns a
kernel because it cannot take a CPU slot, the batch produces no verdict for that kernel.

The loop uses each verdict once for a request with the same kernel. A helper uses the same function
for derivation and assembly. To obtain the `Solution` for assembly, it derives the parameter set
again without incrementing any counters.

### Batched derivations for the feature probe

Before each of the feature probe's three loops, Kintsugi collects all the requests that the loop is
certain to make. It uses the helpers that can run at that point to derive those requests in one
batch. If the budget has lent no helpers to the pool, the worker derives the batch.

The pool derives requests for the third loop in rounds. In each round, it derives the next
companion for every value that is still not taken, as long as the earlier requests for that value
all have verdicts and none of them took the value. The pool derives only the requests that the loop
would make, so the census, domains, and counters match those of a library without helpers.

Batching changes the order in which legality results enter the cache. The oracle then puts the
cached results in the order of the loops' requests, because Kintsugi reads the derived kernels in
cache order to compute the floor of the size domain.

By the time a batched probe fails, it has derived more requests than a sequential probe would have
at the same point. The worker restores the oracle and the search space to their states before the
probe and reruns the probe without helpers, one request at a time. At each assembly point, it
reuses the original verdict, so no kernel is assembled twice. The replay fails after the same
derivations and with the same error as a probe without helpers.

Helpers stay alive throughout the probe. If a process limit then leaves no room for the assembler
beside them, the probe fails. A library without helpers might have had room. If a tool fails in the
worker's own assembly attempt, the library fails with or without helpers.

If a derivation fails in the worker and succeeds on replay, the library still fails with the same
error as it would without helpers. Its partial record then includes the counters, cache, and census
for the entire probe. Without helpers, the probe stops at the failing request.

The pool also replays other failed batches of derivations one request at a time. If a derivation
failed in the worker, the library still fails with the original error even if the replay succeeds.

[test_probe_batches.py](../../tests/test_probe_batches.py) compares the results of the feature
probe with batched and sequential derivations. A stub generator exercises every probe outcome and
forces failures. The tests cover fixed-size pools and pools that start helpers on demand, both with
and without CPU slots for helpers. Using the TensileLite generator, the tests also compare the
search space and a library across runs with and without helpers.

### Scoring

Scoring on helpers is implemented in [score_helpers.py](../../advisor/zeroshot/score_helpers.py).
During synthesis, the worker splits a scoring request into blocks of whole kernels if the request
contains at least 4,000 kernel-size pairs and at least 32 sizes. The worker and its helpers score
the blocks, and the worker then stacks the rows in request order. Each row reports latency and
utility, indicates whether the kernel admits the size, and lists the launchable pairs.

Once per request, the worker sends each helper the sizes, the kernels' derived states, and the
scoring state. It then sends only two row numbers per block, with at most two blocks in flight per
helper.

Scoring a block leaves the synthesis state unchanged. Each block returns counts of Origami
refusals, launch outcomes, and scorer calls. The worker adds the counts in block order once every
block has returned, and it records the observed sizes itself. As a result, `refusals_top`,
`host_launch`, the observed sizes, and `origami_calls` do not depend on the number of helpers.

When a scoring request fails, the worker scores it again without splitting it into blocks. If that
run does not fail, the request failed only in a helper and leaves no count behind. Otherwise, the
error and the scorer calls match those of a run without helpers.

The worker scores a request locally if it falls below either threshold. Sending a request with
fewer than 4,000 pairs takes more time than the helpers save. With fewer than 32 sizes, each
kernel's row is short enough that sending every kernel's derived state to every helper can also
outweigh the savings.

Each helper loads the scorer module independently. Its first block fails if that module differs
from the one the worker loaded. Rebinding an attribute of the synthesis object during block scoring
causes the request to fail, but the check misses in-place changes to the attribute's value.

### Trial sets for MAC fallback selection

At each greedy step of MAC fallback selection, Kintsugi computes one trial set per open kernel.
When a step has at least 4,000 trial-size pairs, Kintsugi computes the trial sets in parallel and
then compares them in kernel order, so the helper count does not affect the choice.
[test_score_helpers.py](../../tests/test_score_helpers.py) uses a stub scorer, one MI library, and
one MAC library to check block scoring and to verify that kernel selection is independent of the
helper count.

## Records and errors

A library's record does not identify which process handled each task. If the pool never starts a
helper, the library's record and audit match those from a run with helpers disabled. Otherwise, the
library's audit lists every helper that the pool expected to start.

If evaluating a candidate, block, or trial raises an exception in a helper or the worker, the
worker restores its counters and reruns the entire request in order without helpers. After replay,
the error and cached legality results match those of a run without helpers, and the stage counts
the same derivations and scorer calls. If the library fails during replay, its partial record
matches as well.

An error identifies a helper only when the failure is the helper's alone, which happens in the
following cases.

- The helper dies, in which case nothing is computed again for it.
- The helper cannot be initialized.
- The same call raises an exception in the helper but succeeds in the worker.

If a `SystemExit` from the generator propagates out of a derivation, the library fails as it would
for any other error. Synthesis raises a `RuntimeError` that identifies the `SystemExit` and
includes the partial record.

## Helper audits

Each helper runs under the `LibraryFree` read guard with its library's rules and writes its own
audit file at the following path.

```
audit/<type>_<layout>.helper-<n>.json
```

A process under a guard cannot start helpers outside the guard.

In the library's `file_read_audit`, `helpers_expected` is the expected helper count, and `helpers`
lists each helper's pid, exit code, and audit. The build and the freeze each reread every listed
helper's audit file. The check fails if the helper's exit code is not 0 or if its audit is missing,
changed, unclean, or written by another process. The build then withdraws every library in the
job, just as it does when a worker's file-read audit is unclean. The freeze refuses to seal the job
(see [Publishing](publishing.md)).

A helper failure can affect a single library or every library in the job.

- If a function raises an exception in a helper, only that helper's library fails, just as it would
  if the function raised in the worker. The error is recorded in `helpers_failed`, separately from
  the read guard's findings.
- If a helper leaves no clean audit, the build withdraws every library in the job. Such a helper
  either died or was killed because it had not exited 60 seconds after its pool closed on an
  error.

If a helper cannot start, its library fails and the library's audit reports the missing helper.

For each helper listed in a published library's record, `attest` checks that the external trace
shows the library's worker creating the helper, the helper writing its own audit, and the helper
exiting before the trace ends.

## Cancelling a build

`build_all(cancelled=...)` polls the caller's cancellation flag twice a second. For MCP builds, the
server supplies the job's flag.

Once the flag is set, the build skips libraries that have not started. Each running library stops
at its next progress message or batch of derivations and shuts down its helpers. The build function
raises an exception after the libraries have waited for their helpers to exit.

When the build detects cancellation, it sets an event that the build loop checks at least twice a
second while waiting for a library. The loop then leaves its pool, which cancels the libraries that
it has not started and waits for the running ones to finish.

Polling the flag and the event adds about a second to cancellation. On top of that, the build
finishes any batch submission in progress and processes the results that have already arrived. It
shuts down the executors of the running libraries once they have responded to cancellation, and it
waits for their process groups to exit.

During a command-line build, the first Ctrl-C sets the cancellation flag. The driver defers
`KeyboardInterrupt` until the build ends, so the exception cannot interrupt cleanup or code that
holds a lock. A second interrupt restores the usual handling, and a third ends the command at once.

A worker closes its pool on every exit path. If the worker dies, its helpers exit within half a
second unless they are stopped or held in native code. Any tool that the dead worker started runs
to completion without a time limit, because the worker enforces the 900-second timeout for build
checks. Cancellation does not stop the surviving helpers or tools. The
[CPU budget](workers-and-budget.md) keeps the library's slots charged until the last of those
processes exits.

## Related pages

- [Legality oracle](legality.md)
- [Feature probe of the kernel space](kernel-space.md)
- [Scoring](scoring.md)
- [MAC fallback selection](selection.md)
- [Workers and the CPU budget](workers-and-budget.md)
- [Library withdrawal and the freeze](publishing.md)
- [Read guard and trace review](read-guard.md)
