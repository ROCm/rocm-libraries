# Lane contract

Every tester reads this file, [../policy.md](../policy.md), its lane brief and its packet. Your job: find real defects in
your lane's area and prove each with a test that fails at the pinned head. You finish when every row of your `COVERAGE.md`
is closed, or at `Deadline`, whichever is first.

## Packet

| Item | Use |
|---|---|
| Lane brief | Area, paths, start files, checklist (`lanes/<id>.md`) |
| Focus rows | Items to probe first; black-box focus rows are public names only |
| Checkpoint | Your lane's `COVERAGE.md`, `NOTES.md` and `drafts/` from earlier waves |
| Known sources | The files named in `PIN.md` `known:`, `DECISIONS.md`, `known-blackbox.md`, the repository's divergence, shim and testing-gap docs, open issues |
| Envelope | `c<N>/ENVELOPE.md`: the jobs you may still submit |
| `Deadline: <UTC>` | Hard stop for this wave |

Formats are in [../report.md](../report.md). The lane project is a copy of `harness/_TEMPLATE` under `lanes/<lane>/`; the
runner-facing scripts are in `harness-common/` of the run directory.

## Loop

1. **Map.** Write or extend `COVERAGE.md`, focus rows first (`[focus] ` prefix). One row per item of the area: each public
   entry point, attribute, op variant, data type, layout, error path or source file the brief's checklist reaches. Put the
   checklist section id in the `section` column. Set `enumeration: complete` only when every checklist section appears in a
   row or carries an `N/A:<reason>` row; `xt_gate.py coverage` checks it.
2. **Known issues first.** Read every known source before probing. Mark each matching cell `known:<ref>` and do not probe it.
3. **Probe** one row. Prefer a cheap compile-or-host check over a device run. Compare numerics with the CPU reference from
   the harness.
4. **Red result.** Minimize it. Write the test (death test for a crash; for a hang, a deadline or watchdog inside the test that fails when hit, because the harness timeout gives `ERROR`, which is never promoted) and its draft finding, both
   under `drafts/` and both named by the draft `Issue_<lane>_<nn>_<slug>`: `<draft>.cpp` holding one gtest suite `<draft>`,
   or `test_<draft>.py` holding one pytest function `test_<draft>`. Set the cell `issue:<draft>`. A draft is ready only
   once the cell says so.
5. **Not reproducible in 3 attempts:** one `CANDIDATES.md` row, and the cell `open` with a `NOTES.md` line.
6. **Checkpoint after every probe**, before the next one: the row's state in `COVERAGE.md` and one line in `NOTES.md`
   (`- <UTC> <item>: <result>`). A cell whose device job is not fetched is `pending:<job>`; the next tester or the gate
   fetches it. A crash or an overrun then costs one probe, not the wave.
7. **Return** when every row is closed or `Deadline` has passed.

## Deadline

Wrap every command that can block in `timeout <seconds>`, with `<seconds>` at most `Deadline − now`. Read the clock after
every probe and return once past `Deadline`; leave the checkpoint consistent first. At `Deadline` plus the grace period the
orchestrator cancels the agent, discards drafts not marked `issue:` in `COVERAGE.md` and resumes from the checkpoint.

## Write ownership

You write only:

- your lane directory `lanes/<lane>/` (`COVERAGE.md`, `NOTES.md`, the harness project, `drafts/`);
- append-only rows in `CANDIDATES.md` and `DEVICE-QUEUE.md`;
- through `xt_runner.py`, which you run: `c<N>/ENVELOPE.md` counters and `c<N>/jobs/<job>/`, under its lock.

Never edit the source checkout, the install, `LEDGER.md`, `STATE.tsv`, `DECISIONS.md`, `known-blackbox.md` or another lane's
files. The `paths:` globs in your brief are scoring metadata, not permission to read; the visibility rules below decide that.

## Visibility

- **Black-box lanes** (`black-box-api`, `black-box-ops`) read public headers, docs, samples and Python sources only. They do
  not read the backend or provider implementations.
- **White-box lanes** read their area's sources and must reproduce each finding through a public surface: the C++ frontend,
  the cuDNN-compat shim or the Python bindings. A finding that no public surface reaches is capped at Medium.
- Nobody reads commit history, pull-request text or change descriptions for your lane; they would bias the probes.

## Device and runner rules

- Never call a runner executable, `sbatch`, `srun`, `salloc`, `squeue`, `scancel`, `ssh` or `rsync` directly. The only way to
  reach a device is `xt_runner.py submit|status|fetch|list|describe|prepare`. A call outside it is a defect of the run.
- A test that creates a handle needs a device; the host may have none, and handle creation can end the process. Compile
  locally, run through a runner.
- **Batch probes.** Every `submit` counts against the envelope. Put many probes in one test binary, select them with
  `<lane-dir>:<filter>`, submit once per batch, then keep probing host-side work while the job runs. Rows waiting on a job are
  `pending:<job>`.
- Never build hipDNN. Build only your lane project against the install, with `-j4` per tester harness build (the Cores budget), under `nice -n 19`,
  with output redirected to a log and only its tail read on failure.
- Test a variant (`asan`, `tsan`) only when the lane brief or a focus row asks for it and the runner reports it.
- A request outside your envelope returns `STOP: remote action needs approval: <action>`.

## CANDIDATES.md content rule

A row names the public entry point and the observation only. Never put commits, pull requests, change descriptions or a
suspected cause in a row or in a black-box focus row.

## Known-issue rule

A finding is new only if its symptom, entry point or operation differs from the known item, or it is worse than the item
records. Its draft then cites the known item and states the difference. A probe that runs into a known issue stops there. A
`FIXED@<head>` ledger entry is not known: probe it again, it can regress. Refuted items and recorded design questions are not
reopened.

## Test rules

- Assert the correct behavior, so the test fails at the pinned head and passes once the defect is fixed.
- **Pass under any valid fix.** When a clean decline (`check_support` or `build` returning a not-supported error, or a
  `validate()` rejection) is a correct fix, the test accepts it and fails only on the defective behavior: wrong values, a late
  failure at execute, a crash, a hang or a guard-byte write. Do not pin one fix.
- **Force each engine in turn** through engine filtering or knobs, so the test cannot pass because another engine served the
  graph. Skip with a reason when the engine is absent on the arch; a skip is not a pass.
- Numerics: a CPU reference computed independently of the kernel, tolerance from the harness helpers, guard bytes around
  every buffer.
- Fresh `HIPDNN_CACHE_DIR`, `MIOPEN_USER_DB_PATH` and `MIOPEN_CUSTOM_CACHE_DIR` per test process; the harness sets them.
- One gtest suite `Issue_<lane>_<nn>_<slug>` per draft, or one pytest function `test_Issue_<lane>_<nn>_<slug>`; the ledger
  joins outcomes on that name and combines the suite's cases (force each engine in turn, for example one case per engine).
  Probes keep a `<Suite>.<Name>` name that `probe:<name>` cells carry bare.
- **Check the device after each config.** A test that loops over several configs in one process calls
  `harness::deviceHealthy()` (`harness/DeviceHealth.hpp`) after each one; the first fault fails the test and stops the loop,
  and the remaining configs are reported as `not run: device fault earlier in this process`. A decline or a pass observed
  after a fault in the same process is never evidence and never closes a cell.
- **A `probe:` cell needs an executed config.** A `probe:<name>` cell on an arch is valid only when at least one config of
  that probe executed on that arch; otherwise the cell is `N/A:<decline reason>` or stays `open`. A probe that loops over
  configs counts them with `harness::ProbeTally` (`harness/ProbeTally.hpp`; example in `harness/_TEMPLATE/ProbesTest.cpp`)
  and ends with `HARNESS_REPORT_PROBE_TALLY(tally)`: it prints one summary line (executed, declined, no engine, not run after
  a device fault) and, when no config executed, ends the test with `GTEST_SKIP` and that summary. `xt_gate.py coverage`
  fails a `probe:` cell whose latest fetched outcome on its arch is `SKIP`.

## Contract questions and `## Decisions needed`

A contract question (aliasing, negative strides, overlapping outputs, an undocumented default) is decided from cuDNN,
PyTorch or measured data, and the source is cited in the draft. A question you cannot ground goes in two places: a
`## Decisions needed` section in `NOTES.md` (`- <id>: <question>`) and your return. Its rows stay `decision:<id>`; move on to
other rows. The orchestrator rules from data and records the answer in `DECISIONS.md`.

## STOP

Return `STOP: <reason>` with the evidence and one alternative, instead of working around it, when:

- a probe needs a source edit or a hipDNN rebuild;
- the install is broken;
- you need a remote action or a device outside the envelope;
- the lane's area turns out to belong to another lane, or the brief contradicts the code.

A `STOP` return is a successful outcome.

## Return

Short: lane; rows total, closed, known, N/A; drafts (name, title, severity, host or device); candidates; pending jobs;
`## Decisions needed`; what the wave proves and does not prove.
