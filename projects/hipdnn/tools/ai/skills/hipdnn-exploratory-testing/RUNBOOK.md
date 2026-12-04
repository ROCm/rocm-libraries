# Runbook: exploratory testing

You are the orchestrator. Each step ends in a **Gate:**; do not start the next step until it holds. After every step set
`STATUS` ([report.md](report.md) *STATUS*) to the next phase, so a new session can resume. Inputs and prerequisites:
[SKILL.md](SKILL.md); formats: [report.md](report.md).

Conventions. `<run-dir>` is `$EVIDENCE/runs/<run-id>/`; `<N>` is the cycle (setup is cycle 0, and its jobs count against
cycle 1's envelope), `<k>` the wave, numbered across the whole run (cycle 2 continues where cycle 1 ended), `<lane>` a lane
id, `<runner>` a registered runner name, `<draft>` a draft name (`Issue_<lane>_<nn>_<slug>`), `<job>` a job id (kept under
the cycle that submitted it, found from every later cycle), `<head>` the full pinned commit, `<variant>` a runner variant,
`<install-id>` the id `prepare` prints, `<out-dir>` a fresh directory under `<run-dir>/c<N>/out/`. Scripts are run as
`python3 $SKILL/scripts/<script>`; below a script name stands for that path.
`<briefs>` is `$SKILL/lanes`; pass `--hazard-dir` (`hazard-knowledge:`) and `--operation-support`
(`projects/hipdnn/docs/OperationSupport.md` of the clone) to any script that takes them. Run builds and tests under
`nice -n 19`, with output in a log file and only its tail shown on failure. You are the single writer of `LEDGER.md`,
`STATE.tsv` (through `xt_allocate.py`), `DECISIONS.md` and `STATUS`; testers write their lane directory, `CANDIDATES.md`
and `DEVICE-QUEUE.md` ([lanes/common.md](lanes/common.md)).

## 1. Host check (`STATUS` `cycle 0 host-check`)

Confirm the host provides subagents, agent cancel and a way to list live agents. Otherwise tell the user the host is
unsupported and stop.

**Gate:** the host is supported.

## 2. Pin (`cycle 0 pin`)

1. Ask for missing inputs ([SKILL.md](SKILL.md) *Entry contract*). If `since:` is missing, suggest the newest `head` in
   `$EVIDENCE/RUNS.tsv`; never apply it unasked.
2. Resolve `head` (default `origin/develop`) to a full commit id, and `since` if given. Use a clone under `$SCRATCH`
   with full history; testers read it at `head` and its ancestors only.
3. Create the run id `xt_ledger.py run-id $EVIDENCE --head <head>`, then `<run-dir>` with `PIN.md`, `STATUS`, `scope/`,
   `lanes/`, empty `CANDIDATES.md` and `DEVICE-QUEUE.md`, and:
   - a copy of `$SKILL/harness/common/` at `<run-dir>/harness-common/`;
   - a copy of `$SKILL/harness/SMOKE` at `<run-dir>/lanes/SMOKE`, beside `harness-common` (a runner finds the harness
     from the lane directory's grandparent);
   - `known-blackbox.md`, so wave 1's black-box packets have it:
     `xt_ledger.py known-blackbox $EVIDENCE/LEDGER.md <run-dir>/known-blackbox.md`.
4. Write `PIN.md` ([report.md](report.md) *PIN.md*): every input of the entry contract and the effective window start. Then
   record each runner's `describe` output in it: `xt_runner.py describe <run-dir> <runner> --record` (the `describe:` line
   decides whether the runner needs an envelope).

**Gate:** `PIN.md` is complete; `xt_runner.py describe` succeeds for every runner. Set `STATUS` to `cycle 0
awaiting-envelope`.

## 3. Envelope (`awaiting-envelope`, every cycle)

Before cycle 1 and each later cycle, ask the user to approve one envelope per runner whose `describe` says
`approval: per-cycle`: job count, walltime per job, jobs at once. Propose a tester share of `2 × testers × waves per
cycle` and an equal orchestrator share for setup, smoke, gate and re-runs. Waves per cycle is the number that fit, where a
wave needs `wave-time + grace + wave-time / 2 + 15 min` (gate, audit and triage reserve). Write the approved values to
`<run-dir>/c<N>/ENVELOPE.md` (setup writes `c1`). A runner with `approval: none` needs no row.

**Gate:** the user approved, and `ENVELOPE.md` states exactly what they approved. Without approval no job is submitted;
runners stay unused and device results stay `UNVERIFIED`.

## 4. Install, prepare, smoke (`install`, `prepare`, `smoke`)

1. **Install.** Build at `head` ([SKILL.md](SKILL.md) *Default install*) into `$SCRATCH`, or verify the `install:` prefix is
   at `head`. Record `install` and `install-flags` in `PIN.md`.
2. **Prepare.** `xt_runner.py prepare <run-dir> <runner> <head> <variant> --share orchestrator` for each runner and
   variant; it prints the install id and counts the jobs the runner adds.
3. **Smoke.** The runner builds and runs the smoke lane, so nothing is built here. Submit the copy made at pin:
   `xt_runner.py submit <run-dir> <runner> --share orchestrator -- <install-id> <out-dir> <run-dir>/lanes/SMOKE`, wait with
   `xt_runner.py status <run-dir> <runner> <job>` and collect with `xt_runner.py fetch <run-dir> <runner> <job>`.

**Gate:** every smoke outcome is `PASS` (host graph build, one device convolution against the CPU reference, Python import).
A failure stops the run; report it. Set `STATUS` to `cycle 0 scope` after smoke passes.

## 5. Scope (`scope`)

1. `xt_scope.py score --repo <clone> --briefs <briefs> --pin <run-dir>/PIN.md --digest <run-dir>/scope/digest.md` writes the
   digest. Without `since` every lane is tier `none`: the run is a general sweep ordered by `risk:`.
2. With `since`, spawn up to four scouts, one per group (API A1 to A8, Ops O1 to O5, Code C1 to C9, Fuzz F lanes and T1),
   with [roles/scout.md](roles/scout.md); each writes its own `<run-dir>/scope/focus-<group>.md` (`focus-API.md`,
   `focus-Ops.md`, `focus-Code.md`, `focus-Fuzz.md`). Merge them: `xt_scope.py merge-focus <run-dir>/scope` writes
   `scope/focus.md` and fails when a lane is in two files. `xt_scope.py adjust --digest <run-dir>/scope/digest.md --focus
   <run-dir>/scope/focus.md` prints the final tiers.
3. `xt_allocate.py init <run-dir> --briefs <briefs> --repo <clone> [--digest ... --focus ...]` writes `STATE.tsv`.
4. Create each lane's directory under `<run-dir>/lanes/<lane>/`: copy the harness project of the newest earlier run, or
   `$SKILL/harness/_TEMPLATE`. With an earlier run, carry coverage over:
   `xt_state.py carryover <earlier COVERAGE.md> --ledger $EVIDENCE/LEDGER.md --decisions $EVIDENCE/DECISIONS.md --out
   <run-dir>/lanes/<lane>/COVERAGE.md`.
5. Seed focus rows: `xt_state.py seed-focus <run-dir>/lanes/<lane>/COVERAGE.md <run-dir>/scope/focus.md <lane> --arch <arch>
   [--arch <arch>]... --out <run-dir>/lanes/<lane>/COVERAGE.md` for each lane with a focus section, with one `--arch` per
   arch the runners serve (`arch=` of their `describe:` lines). A lane that has no `COVERAGE.md` yet needs them, because
   an added row is open on those archs.

**Gate:** `STATE.tsv` has one row per lane of the run's lane set, and focus rows are open. Set `STATUS` to `cycle 0 regress`.

## 6. Regress (`regress`)

Only when earlier runs exist. Per runner, one batch (orchestrator share) re-runs the carried `probe:` tests and every
ledger test from earlier runs, `FIXED` included, at this head. Submit with `xt_runner.py submit`, fetch with
`xt_runner.py fetch`, then one `xt_ledger.py update $EVIDENCE/LEDGER.md <outcomes.tsv>... --head <head> --repo <clone>`
with the `outcomes.tsv` of every fetched job of the batch, so each entry's status is computed from all archs at once.
Reopen carried `probe:` cells per lane: `xt_gate.py reopen-changed <run-dir> <lane> --earlier <earlier-run-dir>
<outcomes.tsv>...` with the same files. It reopens a cell only if its probe's outcome differs from the latest in the
earlier run. An `ERROR` row of `<lane>/build` (the lane no longer builds at this head), or a `.listing` or `.collect` row, is
a changed outcome: `update` gives the lane's ledger entries `NOT-RUN error`, and `reopen-changed` reopens every `probe:`
cell of that lane on that arch. Then rewrite `known-blackbox.md`:
`xt_ledger.py known-blackbox $EVIDENCE/LEDGER.md <run-dir>/known-blackbox.md`.

**Gate:** the ledger and cells reflect the batch, and `known-blackbox.md` matches the ledger. Set `STATUS` to `cycle 1
testing wave 1`.

## 7. Wave (`testing`, `wave <k>`)

Start a wave only if it fits in the cycle time left (step 3) and the device budget allows it: at least one runner that
needs approval still has tester share in `c<N>/ENVELOPE.md` (`tester_share - tester_used > 0`), or the run has a runner
with `approval: none`. Otherwise go to step 11, unless the user asks for a host-only wave. `<k>` is the number in
`STATUS`; it is the next wave of the whole run (`resume` prints it), so cycle 2 does not restart at 1.

1. Allocate: `xt_allocate.py wave <run-dir> --briefs <briefs> --repo <clone> --wave <k>` picks one lane per slot, per kind,
   updates the focus credit and counts in `STATE.tsv` and sets each allocated lane `testing` with no agent yet. Gate and
   triage agents count toward `agents:`.
2. Spawn one tester per allocated lane. Each packet holds [lanes/common.md](lanes/common.md), the lane brief, the lane's
   focus rows, its checkpoint, the known sources, `DECISIONS.md`, the cycle's `ENVELOPE.md` and `Deadline: <UTC>`
   (now plus `wave-time`). Black-box packets carry the public focus names only and `known-blackbox.md`.
3. Record each tester immediately after spawning it, before spawning the next:
   `xt_allocate.py lane-state <run-dir> <lane> testing --agent <agent-id> --deadline <UTC>`.
4. While testers run, answer `## Decisions needed` from data and log them in `DECISIONS.md`; take new questions to the
   user in the cycle report.
5. When a tester returns, give its lane back: `xt_allocate.py lane-state <run-dir> <lane> idle` (clears `agent` and
   `deadline`).

**Gate:** every allocated lane returned (`idle`), or is handled by step 8. Set `STATUS` to `cycle <N> gating wave <k>`.

## 8. Overrun

At `Deadline + grace`, cancel the tester with the host's agent-cancel primitive and mark the lane:
`xt_allocate.py lane-state <run-dir> <lane> overrun`. Wait until the agent has ended, then reset the lane to its
checkpoint: discard drafts whose cell is not `issue:<draft>`, and set the lane `idle` with
`xt_allocate.py lane-state <run-dir> <lane> idle`. Then run `xt_gate.py checkpoint <run-dir> <lane>`: for each
`unmarked: <job>` it prints, run `xt_runner.py fetch <run-dir> <runner> <job>` once the job is done, and name the job and
its out directory in the lane's next tester packet, so the cancelled tester's device work is not lost. The lane is neither
allocated nor gated while `overrun`. The agent id you recorded in `STATE.tsv` is what resume uses to find a lost tester
(step 14).

**Gate:** no lane is `overrun` or `testing`.

## 9. Gate (`gating`, `wave <k>`)

Per lane that returned:

1. `xt_gate.py checkpoint <run-dir> <lane>` and `xt_gate.py coverage <run-dir> <lane>` (checks `enumeration: complete`
   against the brief's sections). Fix or reset what fails. An `unmarked: <job>` line is a tester job of the lane that no
   `pending:` cell names: fetch it (`xt_runner.py fetch`) once it is done and hand the job and its out directory on in the
   lane's next packet rather than dropping it.
2. `xt_gate.py drafts <run-dir> <lane>` lists ready drafts. For each, per runner and variant: submit it
   (`xt_runner.py submit ... --share orchestrator`), and track it with
   `xt_gate.py progress <run-dir> <draft> <runner> <variant> queued|running|done --job <job>` (pass `--job` on every update).
   Fetch pending cells' jobs too. Also submit again every draft that is `PENDING-DEVICE` from an earlier gate (timed out, or
   awaiting its `error` retry), whether or not its lane was allocated in this wave.
   Wait at most `wave-time / 2`; drafts still waiting become `PENDING-DEVICE` and are gated in a later wave. Batch at most
   two lanes' drafts per job to keep latency short. After a fetch, `xt_gate.py verdict <lane> <draft> <outcomes.tsv>`
   prints the draft's combined outcome per arch; its `.listing` and `.collect` rows and the lane's `build` row count.
3. Only a `FAIL` is promoted. Spawn a fresh reviewer per lane ([roles/gate-reviewer.md](roles/gate-reviewer.md)), also
   within `wave-time / 2`, to audit severity, reachability, dedup and the test's assertion, and the harness check itself.
   For each audited `FAIL`: `xt_ledger.py add $EVIDENCE/LEDGER.md --title ... --severity ... --reachable yes|no --lane <lane>
   --test <draft> --arch <arch> --head <head>`, write `issues/XT-NNN.md`, and apply fetched outcomes with
   one `xt_ledger.py update $EVIDENCE/LEDGER.md <outcomes.tsv>... --head <head> --repo <clone>` with all of the batch's
   `outcomes.tsv` files.
4. Resolve every other draft: `xt_gate.py dispose <run-dir> <lane> <draft> --outcome pass|duplicate|bad-assertion|error|skip`
   (with `--arch`, `--ref`, `--entry-point`, `--observation` or `--note` as that outcome needs). Use `error` for a draft
   whose outcomes are `ERROR` (and no `FAIL`) and `skip` when every case was `SKIP`. The first `error` prints `pending`
   and changes nothing: the draft keeps its `issue:` cell and is submitted again at the next gate (step 2, whose
   `progress ... queued` appends the retry). The second `error` writes a `CANDIDATES.md` row marked `not confirmed:` and
   reopens the cell; `skip` does that at once. A resolved draft's files move to `<lane>/disposed/`. Attempts are counted from `gate/progress.tsv` ([report.md](report.md) *Gate*).
5. `xt_gate.py reconcile <run-dir> <runner>` for each runner; it compares the runner's list with the jobs of every cycle. An
   `unlisted:` job that matches a `submit` of this runner counted as failed in this cycle (the submit's `xt_runner.py`
   call failed, and its job time is within that call's window) is that failed submit's job: report it to the user as the
   counted failed submit and continue. Any other `unlisted:` job means someone submitted outside `xt_runner.py`: stop and
   report it. Reconciled jobs become `reconciled` in `gate/progress.tsv`, and the result is kept in `c<N>/gate/reconcile-<runner>.txt`.
6. `xt_ledger.py known-blackbox $EVIDENCE/LEDGER.md <run-dir>/known-blackbox.md`.

**Gate:** every ready draft is promoted, disposed or `PENDING-DEVICE`; `reconcile` is clean; `known-blackbox.md` is
rewritten. Set `STATUS` to `cycle <N> triage wave <k>`.

## 10. Triage (`triage`)

One agent per lane batch of new findings ([roles/triager.md](roles/triager.md)). It returns `introduced: <sha> (#PR)` or
`introduced: unknown: <reason>`, and `window: inside|outside|n/a`, with evidence; you write them to the ledger and the
`issues/` file. Device bisects run only when the user asks.

**Gate:** every new entry has `introduced` and `window`. If the cycle has time for another wave and the device budget
allows it (step 7), set `STATUS` to `cycle <N> testing wave <k+1>` and return to step 7; otherwise step 11.

## 11. Cycle report (`awaiting-user`)

Write `<run-dir>/c<N>/REPORT.md` with the sections of [report.md](report.md) *Cycle REPORT.md*: findings, coverage, waves
(and how many each `high` lane got), pending device work, decisions needed. Say when every lane is closed.

**Gate:** `REPORT.md` exists. Set `STATUS` to `cycle <N> awaiting-user`.

## 12. The user's call

Present the report; the user chooses:

- **continue**: same pin, next cycle; set `STATUS` to `cycle <N+1> awaiting-envelope` and go to step 3. The cycle's first
  wave is the next wave of the run: `xt_state.py resume` names it once the envelope is in place. When `$SKILL/harness/common/`
  changed since pin, refresh `<run-dir>/harness-common/` from it before the next wave, because runners build lanes against
  that copy.
- **expand**: add lanes, optional lanes or runners, or raise slots or time; update `PIN.md`. New runners need `prepare` and
  `smoke` (step 4) after their envelope. For each added lane run
  `xt_allocate.py add-lane <run-dir> <lane> --briefs <briefs> --repo <clone>`: it appends the lane to `lanes:` of `PIN.md`
  (an empty `lanes:` or exclusions only becomes the current default set minus exclusions plus the lane, as bare ids; do
  not edit `lanes:` by hand), and adds the `STATE.tsv` row with tier `none` and quota 0 (rotation slots only), leaving
  every other row alone. Then do the lane setup of steps 5.4 and 5.5 for it.
- **stop**: `xt_ledger.py runs-append $EVIDENCE/RUNS.tsv --run <run-id> --head <head> [--since ...] [--window-start
  <window-start>] --cycles <N> --lanes-worked <n> --findings <n>`, then set `STATUS` to `cycle <N> closed`.

The skill never ends a run on its own.

## 13. Pending device work

Rows in `DEVICE-QUEUE.md` are requests from testers that needed work outside the envelope. Handle them when proposing the
next envelope; they never run unapproved.

## 14. Resume

A run is resumable from its files alone.

1. List `$EVIDENCE/runs/`; a run whose `STATUS` phase is not `closed` (`cycle <N> closed`) is a candidate. Offer it to the user.
2. Ask the host which agents are still live. Run
   `xt_state.py resume <run-dir> --live <agent-id>` once per live id.
3. It prints `status`, `action`, `detail`, open queue and gate counts, and an `overrun: <lane> <reason>` line for each
   lane `testing` with an agent that is not live or past `deadline + grace`. Handle overruns first (step 8), then do the
   printed action. `spawn-testers` means the wave was allocated but its testers were not (all) recorded. For each named
   lane, first look among the live agents of step 2 for one working that lane (its packet names the lane) and record it with
   `lane-state ... testing --agent <agent-id> --deadline <UTC>`; spawn a tester (step 7.2 and 7.3) only when none is live.
   `allocate` and `begin-gate` name the run-wide wave. Every phase is idempotent: repeat the interrupted one.

**Gate:** the printed `action` is carried out; `STATUS` advances as in the step it belongs to.
