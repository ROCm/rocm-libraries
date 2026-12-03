# Formats and rules

Every file a run reads or writes, and the rules that bind them. `scripts/xt_state.py` parses and writes all of them, the runner's `describe`, `list` and `submit` output and the `JOB` record included, and holds the column lists of every table and TSV file; no other script defines a parser or a column list. State lives in files only, so a new session can resume any run.

## Layout

```
$EVIDENCE/
  LEDGER.md, issues/XT-NNN.md, DECISIONS.md, RUNS.tsv      global, across runs
  runs/<YYYYMMDD>-<head12>-<n>/                            one run; n counts runs at that head and day
    PIN.md, STATUS, STATE.tsv, CANDIDATES.md, DEVICE-QUEUE.md, known-blackbox.md
    scope/           digest.md, focus-<group>.md (one per scout), focus.md (merged)
    harness-common/                                        copy of harness/common/, made at pin
    lanes/<lane>/    COVERAGE.md, NOTES.md, harness project, drafts/, disposed/
    lanes/SMOKE/                                           copy of harness/SMOKE, made at pin; the smoke lane
    c<N>/            ENVELOPE.md, REPORT.md, gate/progress.tsv, gate/reconcile-<runner>.txt, jobs/<job>/, out/
```

`YYYYMMDD` in a run id is the run date.

Conventions: Markdown tables are pipe tables whose header row names the columns; an empty cell is written `-`; a literal `|` is written `\|`. TSV files have a header row, tab separators, `-` for an empty cell, and ignore `#` lines. Times are UTC, `YYYY-MM-DDTHH:MM:SSZ`. Run ids, ledger dates and `resume` take an injectable date (`--date` or `--now`, or the variables `XT_TODAY` and `XT_NOW`) so tests are deterministic.

## PIN.md

One `key: value` line per field, written at pin. Keys are lowercase; the parser also accepts any case. `runners`, `describe` and `known` repeat, one line per value; every other key appears once. Values for a missing optional input are omitted.

| Key | Value |
|---|---|
| `run` | run id |
| `head`, `since` | full commit ids; `since` omitted for a general sweep |
| `window-start`, `window-note` | effective window start, and a note when it is `merge-base(since, head)` |
| `black-box`, `white-box` | tester slots per wave for each kind |
| `agents`, `cores` | concurrency cap; build CPU budget |
| `cycle-time`, `wave-time`, `grace` | durations such as `6 h`, `60 min`, `15 min` |
| `focus-share` | fraction such as `2/3` |
| `lanes` | comma list of lane ids and `-<id>` exclusions (below) |
| `install`, `install-flags`, `therock-revision` | prebuilt prefix or `built`; flags used; revision cited for the flag set |
| `runners` | `<name> <executable> [fixed args...]` (below) |
| `describe` | `<runner name> <key>=<value>...` from that runner's `describe` (`arch`, `variants`, `approval`, `limits`, `latency`) |
| `known`, `hazard-knowledge`, `contract-knowledge` | known-issue files; checklist directory; contract files |
| `evidence`, `scratch`, `terms` | directories and private leak-terms file |

**`lanes:`** Bare ids make the run's lane set exactly those lanes: `STATE.tsv` has rows only for them, allocation considers only them, and tiers rank within them. `-<id>` removes a lane from the default set (all non-optional catalog lanes). With no `lanes:`, the default set applies. A bare id may be an optional lane.

**Runner identity.** A runner is registered as `<name> <executable> [fixed args...]`, one `runners:` line each, and is run as an argv with no shell: `<executable> [fixed args...] <command> ...`, with the run id in the environment variable `XT_RUN_ID`. Its `list` returns only the jobs of that run id. A runner that serves two archs is registered twice with different fixed args; its `describe` reports that arch. Envelopes, locks and counters are per registered runner.

## STATUS

One line, `cycle <N> <phase> [wave <k>]`. Setup is cycle 0 and runs these phases in order: `host-check pin awaiting-envelope install prepare smoke scope regress`. Setup jobs count against the cycle 1 envelope, so cycle 1's `awaiting-envelope` is the setup one. After `regress` the status becomes `cycle 1 testing wave 1`.

A cycle `N >= 1` runs `awaiting-envelope`, `prepare` and `smoke` (only for runners added by expand), then per wave `testing`, `gating` and `triage` (each carries `wave <k>`), then `awaiting-user`. `cycle <N> closed` ends the run. `awaiting-envelope`, `prepare` and `smoke` are valid in any cycle. Every phase is idempotent: resume repeats the interrupted one.

**Waves are numbered across the whole run.** `wave <k>` in `STATUS` and `--wave` of `xt_allocate.py wave` are the same run-wide number: a new cycle continues where the last one ended, so when cycle 1 worked waves 1 and 2, cycle 2 starts at `testing wave 3`. The allocator refuses a wave that is not above every `last_wave`, and `resume` prints the next number.

## STATE.tsv

Columns: `lane kind tier score quota_left focus_open open closed known na waves last_wave state agent deadline`.

- `kind` is `black-box` or `white-box`. Lane-brief kinds map to it: `black-box-api` and `black-box-ops` to `black-box`; `white-box`, `white-box-fuzz` and `optional` to `white-box`. Tiers, slots and credit use only these two kinds.
- `tier` is `high`, `med`, `low` or `none`; `score` is the weighted changed-line count.
- `open closed known na focus_open` are the `COVERAGE.md` counts below. `waves` counts waves worked, rotation included; `last_wave` is the run-wide number of the lane's latest allocation (0 for none).
- `state` is `idle`, `testing`, `overrun` or `closed`. `xt_allocate.py wave` sets every lane it allocates `testing` with an empty `agent`: allocated, tester not yet recorded. `xt_allocate.py lane-state` then records the tester (`agent` and `deadline`, still `testing`), returns the lane to `idle` when the tester returns (clearing both), or marks it `overrun`.
- A lane added after `init` (expand) is added by `xt_allocate.py add-lane`: it appends the lane to `lanes:` of `PIN.md` (an empty `lanes:` or exclusions only becomes the current default set minus exclusions plus the lane, as bare ids, so the set is kept) and writes its row: tier `none`, `score` 0, quota 0, so it receives rotation slots only; the rows of every other lane are untouched.
- A trailing `# credit <kind> <value>` line per kind holds the focus credit, a number or fraction (`4/3`).

Rotation gives wave slots, after focus slots, to lanes not given a focus slot this wave, lowest tier first, then fewest waves worked, then `risk`.

## Lane brief

`lanes/<id>.md` starts with a frontmatter block:

| Key | Value |
|---|---|
| `id` | lane id |
| `kind` | `black-box-api`, `black-box-ops`, `white-box`, `white-box-fuzz` or `optional` |
| `surface` or `area` | public surface (black-box) or code area (white-box) |
| `paths` | list of repo-root globs; may reach beyond `projects/hipdnn/` and `dnn-providers/` |
| `risk` | integer rank, 1 = highest |
| `start` | list of files to read first |
| `checklist-source` | `brief` or `hazard-knowledge` |
| `provider` | for `hazard-knowledge` lanes: `miopen-provider`, `hipblaslt-provider` or `hip-kernel-provider` |

Lists are block lists (`- item`) or inline (`[a, b]`). A `brief` lane has a `## Checklist` section with one heading per checklist section, `### <id>.<n> <title>`; the section id is `<id>.<n>`.

**Property-fuzzer lanes** name no section ids; the sections come from the run's inputs. With `hazard-knowledge:` given:

- `<hazard_dir>/property-checklist.md` has one `###` heading per property id.
- `<hazard_dir>/providers/<provider>.md` has a `## Condensed matrix` section whose first table lists the engines. When the first header cell is `Property`, the engines are the other header cells; otherwise they are the first-column cells of the body rows.
- A section id is `<lane>.<property-id>.<engine-slug>`, one per property and engine. A slug is lowercase, with each run of non-alphanumerics replaced by one `-` and the ends trimmed.

Without `hazard-knowledge:`, the sections come from `projects/hipdnn/docs/OperationSupport.md`: the second-level bullets under the entry in `### Available Plugins` whose link target contains `dnn-providers/<provider>/`. The id is `<lane>.<slug of the bullet text before the first ':' or '('>`.

`xt_state.py` `parse_lane_brief(path, hazard_dir=None, operation_support=None)` returns the frontmatter and the section ids.

## COVERAGE.md

```
enumeration: partial
| item | section | expected | edge | error |
|---|---|---|---|---|
| [focus] <item> | A1.2 | gfx942=open;gfx950=probe:<name> | host=issue:<draft> | gfx942=N/A:<reason> |
```

- `enumeration` is `partial` or `complete`. `complete` is valid only when every section id from the lane brief appears in the `section` column of at least one row. A section that does not apply gets a row whose cells are `N/A:<reason>`. A row with no section uses `-`.
- `expected`, `edge` and `error` are the three probe cells. Each holds one state per selected runner, `<arch>=<state>` joined by `;`; host-only probes use `host=`.
- States: `open`, `probe:<name>` (the test name, no lane prefix; valid on an arch only when at least one config of the probe executed there, otherwise the cell is `N/A:<reason>` or `open`; `xt_gate.py coverage` fails it when the probe's latest fetched outcome on that arch is `SKIP`), `pending:<job>`, `issue:<draft>`, `known:<ref>`, `decision:<id>`, `N/A:<reason>`. Reasons and refs contain no `;` or `|`.
- A cell is closed only when every runner's state is neither `open` nor `pending:`. `gfx942=probe:x;gfx950=open` is not closed. A row is closed when its three cells are.
- Row counts: a row is `open` unless closed; a closed row is `na` when every state is `N/A:`, `known` when every state is `known:`, else `closed`. `focus_open` counts open rows tagged `[focus] `.
- A lane is closed only when `COVERAGE.md` exists, is `enumeration: complete`, and has no open row. A missing file or `partial` counts as open.

**Carry-over** starts a lane from the newest earlier run's `COVERAGE.md` with `enumeration: partial`. Per cell state:

| State | Becomes |
|---|---|
| `open` | `open` |
| `probe:` | kept; the setup `regress` phase re-runs it and reopens the cell only if its outcome changed (`xt_gate.py reopen-changed`) |
| `pending:` | `open` |
| `issue:<draft>` | `known:<XT-id>` when a non-`FIXED` ledger entry's `test` is that draft (the draft was promoted); otherwise `open` |
| `known:XT-<n>` | kept while that ledger entry exists and is not `FIXED`; otherwise `open`. Other refs are kept |
| `decision:<id>` | kept until `DECISIONS.md` has that id with a ruling; then `open` |
| `N/A:` | kept |

`[focus] ` tags are stripped. `xt_state.py carryover` implements this.

**Focus seeding** (`xt_state.py seed-focus`) applies a lane's `scope/focus.md` items after carry-over. An item matches a row when the item text equals the row's item. A match is tagged `[focus] ` and every cell state becomes `open` except `N/A:`, `known:` and `decision:`. An item with no matching row is added as an open `[focus] ` row.

## scope/

`scope/digest.md`: a table `lane kind tier score commits prs`, one row per lane in the run's lane set.

`scope/focus.md`: one `## <lane>` section per lane, holding `adjust: +1|0|-1 <reason>` (a reason is required unless `0`) and one `- <item>` line per focus row. Black-box lanes list public-surface names only; the change itself is never described.

Each scout writes `scope/focus-<group>.md` (`focus-API.md`, `focus-Ops.md`, `focus-Code.md`, `focus-Fuzz.md`) in that format, for the lanes of its group only. `xt_scope.py merge-focus` joins the files into `scope/focus.md` and rejects a lane that appears in two of them; the other scripts read `focus.md` only.

## Ledger and records

`LEDGER.md` is a table with columns `id title severity reachable lane status arches introduced window test known-ref`.

- `id` is `XT-NNN`; ids continue across runs.
- `status` is the summary: `OPEN`, `FIXED@<head>`, `UNCONFIRMED`, `PENDING-DEVICE` or `UNVERIFIED`.
- `arches` holds per-arch states as `<arch>:<state>@<head12>` joined by `,`. Per-arch states are `OPEN`, `PASS` and `NOT-RUN <reason>` (no `,` in the reason).
- `reachable` is `yes` when a public surface reproduces the finding and `no` otherwise.
- `introduced` is `<sha> (#<PR>)` or `unknown: <reason>`; `window` is `inside`, `outside` or `n/a` (`n/a` in a general sweep).
- `test` is the draft's `Issue_<lane>_<nn>_<slug>` name. That name links a draft to its `XT-NNN` entry. A draft is either one gtest suite of that name (any number of cases, for example one per forced engine) or one pytest function `test_<name>`; outcome rows join to it as described under `outcomes.tsv`.

Outcome rules. Per arch, `FAIL` gives `OPEN`, `PASS` gives `PASS`, and `SKIP` or `ERROR` gives `NOT-RUN <reason>`, each stamped with the head it ran at. The summary is:

- `OPEN` when any arch is `OPEN` at the head being updated, including an arch another runner's run left `OPEN` at that head: updates from several runners at one head give the same result in any order;
- `FIXED@<head>` when every arch that was ever `OPEN` is `PASS` at that head;
- `UNCONFIRMED` when no arch fails but a previously failing arch was not run in the newest run;
- `PENDING-DEVICE` or `UNVERIFIED` before any device result.

"Newest" means the newest run, not commit order. A `FAIL` reopens `FIXED@<h>` only when the run's `head` descends from `<h>`; on any other head the per-arch outcome is recorded and the summary kept. `SKIP` and `ERROR` never yield `FIXED`. A lane-level `ERROR` (the lane's `build` row, or a `.listing` or `.collect` row, with no other row of the draft on that arch) says nothing about the draft's tests: it does not replace an arch state recorded at the same head from a real outcome (`OPEN` or `PASS`), and it still gives `NOT-RUN error` where the arch has no state at that head.

| File | Format |
|---|---|
| `issues/XT-NNN.md` | Sections: summary, entry point, reproduction, expected vs observed with the reference, severity reason, test, evidence, dedup check, introduced |
| `DECISIONS.md` | Table `id question ruling grounding lanes`. A decision is answered when its id has a non-empty ruling |
| `RUNS.tsv` | Header `run head since window_start date cycles lanes_worked findings`; one row per closed run; a record only |
| `CANDIDATES.md` | Table `lane entry_point observation arch`. Rows name the public entry point and the observation only, never commits, PRs or change details. A row the gate could not confirm starts its observation with `not confirmed:` |
| `c<N>/jobs/<job>/JOB` | `key: value` lines in the `PIN.md` format: `runner`, `share` (`tester` or `orchestrator`), `state`, `submitted` (UTC), `out` (the out directory of the submit), and for a `submit` `lanes`, the comma-joined lane ids of its lane directories (the basename of each `<lane-dir>[:<filter>]`). `xt_runner.py fetch` adds a copy of `outcomes.tsv` beside it |
| `known-blackbox.md` | `LEDGER.md` without the `introduced` and `window` columns; written at pin (from the earlier ledger) and after `regress`, so it exists before wave 1, and rewritten after each gate |
| `DEVICE-QUEUE.md` | Table `request lane test arch variant runner status job`. A row is open until its `status` is `done` |
| `lanes/<lane>/NOTES.md` | One line per probe, `- <UTC> <item>: <result>`; a `## Decisions needed` section holds `- <id>: <question>` |
| `lanes/<lane>/drafts/` | `<draft>.md`, a draft finding in the `issues/` section layout, beside the test: `<draft>.cpp` (gtest suite `<draft>`) or `test_<draft>.py` (function `test_<draft>`), plus any helper modules; `build-lane.sh` builds and stages them with the lane. `xt_gate.py dispose` moves a resolved draft's files to `lanes/<lane>/disposed/` once no `issue:<draft>` cell remains in `COVERAGE.md`, which no build or run reads; promoted drafts stay |
| `c<N>/gate/reconcile-<runner>.txt` | The last `xt_gate.py reconcile` result for the runner in cycle `N` (`unlisted:` and `unreported:` lines, or `ok`), overwritten on each call |

## Gate

A draft that is not promoted is resolved from its combined outcome per arch (`xt_gate.py verdict`):

- device `PASS`: a `CANDIDATES.md` row, and the cell `open` on that arch;
- duplicate of a known source: the cell `known:<ref>`;
- bad assertion: the cell `open`, with the reviewer's note in `NOTES.md`;
- `ERROR` (no `FAIL`): the draft stays `PENDING-DEVICE`, its `issue:` cell untouched, for exactly one retry at the next gate. A second `ERROR` gives a `CANDIDATES.md` row marked `not confirmed:` and the cell `open`;
- every case `SKIP`: the same row and cell at once, without a retry.

**Attempts.** The attempts of a draft are counted from the `c<N>/gate/progress.tsv` files of all cycles: the number of distinct `job` ids one (runner, variant) holds, and the largest such number over the runners and variants. A job that spans a cycle boundary is one attempt even though its `done` update is a new row in the later cycle, as long as that update passes `--job`. A `queued` update of a (draft, runner, variant) whose newest row is `reconciled` appends a new row, which becomes the retry's attempt once it has a job. `xt_gate.py dispose --outcome error` reports `pending` while the attempts are fewer than two.

Only `FAIL` results are promoted. After each gate `xt_ledger.py` rewrites `known-blackbox.md`.

`c<N>/gate/progress.tsv` has the columns `draft runner variant state job updated`; `state` is `queued`, `running`, `done` or `reconciled`. An update changes the newest row of its (draft, runner, variant); a retry appends a row (above).

`c<N>/ENVELOPE.md` is a table `runner approved walltime at_once tester_share orch_share tester_used orch_used`: the approved job count (`tester_share + orch_share`), walltime per job, jobs at once, and the used counters per share. Failed jobs count, and so does a `submit` on which the runner exits non-zero (the remote job may exist). Counters are added under one run-wide lock that re-reads the file, so runners never overwrite each other's counts. Setup jobs count against the orchestrator share of cycle 1.

Jobs belong to the run, not to a cycle: a job is recorded under the `c<N>/jobs/` of the cycle that submitted it and found there from every later cycle by `status`, `fetch`, the jobs-at-once count, `reconcile` and `pending:<job>` checks. Only the current cycle's envelope is counted.

**Unmarked tester jobs.** `xt_gate.py checkpoint <run-dir> <lane>` prints `unmarked: <job>` for every job of any cycle whose `JOB` says `share: tester`, names the lane in `lanes:`, is not `fetched` and is named by no `pending:<job>` cell of the lane's `COVERAGE.md`, and fails. The job is a tester's device work that the lane's checkpoint does not account for: fetch it and hand it on in the lane's next packet. `checkpoint` itself fetches nothing.

## Runners and harness

A runner implements these commands:

| Command | Contract |
|---|---|
| `describe` | Prints `arch`, `variants` (`default`, `asan`, `tsan`), `approval: none\|per-cycle`, `limits` (jobs at once, per-job walltime), `latency` (`sync`\|`async`) as `key: value` lines. `xt_runner.py describe <run-dir> <runner> --record` stores them as the runner's `describe: <name> key=value ...` line in `PIN.md` (whitespace inside a value becomes `,`) |
| `prepare <head> <variant>` | Makes an install of `head` for its arch and variant; idempotent; prints the install id `<head12>-<variant>` |
| `submit <install-id> <out-dir> <lane-dir>[:<filter>]... [--env K=V]... [--timeout S]` | Builds each lane directory against the install, runs the selected tests one process each with fresh `HIPDNN_CACHE_DIR`, `MIOPEN_USER_DB_PATH` and `MIOPEN_CUSTOM_CACHE_DIR`, applies the per-test timeout (default 60 s; a timeout is `ERROR timeout`), prints a job id. A job builds and runs each lane directory as it was when `submit` was called (the runner copies the lane directories at submit time, or does the equivalent), so edits made after a submit never change what that job runs |
| `status <id>` | `queued`, `running`, `done` or `failed` |
| `fetch <id>` | Writes `outcomes.tsv` and the logs into `<out-dir>` and exits 0 once both are written, whether the job finished `done` or `failed` (non-zero exit means retrieval itself failed) |
| `list` | Prints this runner's jobs for the run id in `XT_RUN_ID` |

A runner that needs approval runs only inside the cycle's envelope. Testers call runners only through `xt_runner.py`, which also writes `c<N>/ENVELOPE.md` counters and `c<N>/jobs/<job>/`.

**Harness interface.** The reference way to meet `submit` is two scripts from the harness copy:

- `build-lane.sh <lane-dir> <install-prefix> <build-dir>` writes `<build-dir>/<lane-id>/`, where `lane-id` is the basename of `<lane-dir>`. A lane without `CMakeLists.txt` (a Python-only lane) has its `test_*.py` files staged into `<build-dir>/<lane-id>/`, and the script exits 0 without building.
- `run-tests.sh <build-dir> <out-dir> --install <prefix> --arch A --variant V --head H [--filter <lane>/<pattern>]... [--env K=V]... [--timeout S]` iterates `<build-dir>/*/`, takes `<lane>` from the subdirectory, and applies each `--filter` to its lane (a lane with no filter runs all its tests). It sets the library and Python-binding paths from `--install`, runs each selected gtest or pytest test as one process with fresh cache directories, applies the timeout, appends to `<out-dir>/outcomes.tsv` and writes the logs.

A runner may meet the `submit` contract differently.

**`outcomes.tsv`** has no header row and seven tab-separated columns: `test head arch variant outcome seconds log`. `test` is `<lane>/<name>`, where `<name>` is `Suite.Case` for a gtest and the function name, with any `[<id>]` parameter suffix, for a pytest; `outcome` is `PASS`, `FAIL`, `SKIP` (engine absent on that arch) or `ERROR` (harness or device fault).

Faults that precede any test case are rows of their own, all `ERROR`: a gtest executable whose listing failed is `<lane>/<D>.listing` for the executable `draft_<D>` and `<lane>/<exe>.listing` for any other executable; a pytest file that failed to collect is `<lane>/<file-stem>.collect`; a lane that failed to build is `<lane>/build`, written by the runner. pytest exit codes 2, 3 and 4, errors in fixture setup or teardown, and exit code 5 (nothing collected) are `ERROR`, not `FAIL`.

The join key is `(lane, name)`, with `lane` taken from the `outcomes.tsv` prefix. A probe cell `probe:<name>` joins on the full outcome name, `<name>` exactly; a `<lane>/build` `ERROR` is also an `ERROR` of every carried probe of that lane. A ledger `test` (draft `D`) joins every row of its lane whose name is `D.<Case>` (gtest suite `D`, `D.listing` included), `test_D`, `test_D[<id>]` or `test_D.collect` (pytest function `test_D`), and `build`; a name that only shares the prefix (`D2.x`, `test_Dx`) does not match. The matching rows of one arch combine as `FAIL`, then `ERROR`, then `PASS`, then `SKIP`. The matcher is `xt_state.draft_matches`; a `.listing`, `.collect` or `build` `ERROR` therefore gives `NOT-RUN error`, like any other `ERROR`.

## Cycle REPORT.md

`c<N>/REPORT.md` has these sections, in order:

1. `## Findings`: table `severity lane arch window count`.
2. `## Coverage`: table `lane open closed known na focus_open`.
3. `## Waves`: table `lane tier quota waves`, plus one line per `high` lane saying how many waves it was granted.
4. `## Pending device work`.
5. `## Decisions needed`: unanswered decisions and the user questions behind them.

## Resume

`xt_state.py resume <run-dir> [--live <agent-id>]...` reads `STATUS`, `PIN.md`, `STATE.tsv`, `c<N>/ENVELOPE.md`, `DEVICE-QUEUE.md` and `c<N>/gate/progress.tsv` and prints `key: value` lines: `run`, `status`, `action`, `detail`, `queue_open`, `gate_open`, and one `overrun: <lane> <reason>` line per overrun lane.

The orchestrator records each tester's agent id in the `agent` column of `STATE.tsv` with `xt_allocate.py lane-state`. A `testing` lane with no agent id is allocated but not yet recorded: the action is `spawn-testers`. At resume it asks the host which agents are still live and passes those ids with `--live`. A `testing` lane is an overrun when its agent is absent from `--live` (`agent-not-live`) or `deadline + grace` has passed (`past-deadline`); in `gating` a `testing` lane with no agent is an overrun too (`no-agent`); a lane already `overrun` is reported too. The action `handle-overrun` comes first: cancel the agent if live, reset the lane to its checkpoint, mark it `idle`, repeat the phase.

Actions: `host-check`, `pin`, `request-envelope` or `advance` (`awaiting-envelope`; `advance` names the next run-wide wave), `install`, `prepare`, `smoke`, `scope`, `regress`, `allocate` (names the wave), `spawn-testers`, `wait-testers` or `begin-gate` (`testing`), `continue-gate` or `finish-gate` (`gating`), `triage` (names the next wave), `ask-user` (`awaiting-user`), `none` (`closed`).
