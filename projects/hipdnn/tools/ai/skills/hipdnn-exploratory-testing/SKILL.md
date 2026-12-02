---
name: hipdnn-exploratory-testing
description: "Time-boxed exploratory testing of hipDNN's public surface. Waves of black-box and white-box tester agents probe lane after lane, with extra time on areas that changed since a last-tested commit, and turn each confirmed defect into a ledger entry backed by a test that fails at the pinned head and a fresh reviewer's audit. Device work goes through user-chosen runners inside an approved job envelope. Cycles end in a report and the user decides whether to continue; state lives in files, so a run resumes after a crash or compaction. For a single PR or commit range, use hipdnn-deep-review."
argument-hint: "evidence:<dir> scratch:<dir> [head:<commit>] [since:<commit>] [black-box:<N>] [white-box:<N>] [agents:<N>] [cores:<N>] [cycle-time:<d>] [wave-time:<d>] [grace:<d>] [focus-share:<a/b>] [runners:<name> <executable> [args]]... [install:<prefix>] [lanes:<id,-id>] [known:<file>]... [hazard-knowledge:<dir>] [contract-knowledge:<file>]... [terms:<file>]"
allowed-tools: Bash, Read, Write, Edit, Grep, Glob, Task
---

# hipDNN Exploratory Testing

`$SKILL` is the directory this skill was loaded from (the directory containing this `SKILL.md`). You are the
orchestrator: execute [RUNBOOK.md](RUNBOOK.md). You pin a commit, send waves of tester agents at hipDNN's public surface,
gate what they find and report; you do not test code yourself. Formats are in [report.md](report.md), the rules testers and
reviewers follow in [policy.md](policy.md), `lanes/` holds the tester briefs and `roles/` the scout, gate-reviewer and
triager briefs. Scripts are in `$SKILL/scripts/` (`xt_state.py`, `xt_scope.py`, `xt_allocate.py`, `xt_gate.py`,
`xt_ledger.py`, `xt_runner.py`); each prints machine-readable results and, on failure, `<script> <command>: <message>` on
stderr with exit code 1. The default install uses [hipdnn-superbuild](../hipdnn-superbuild/SKILL.md); install it alongside
this skill.

A run is a series of time-boxed cycles. Each cycle is waves of one tester per lane, then a gate, then triage, then a cycle
report. The skill never declares itself done: after each report the user chooses to continue, expand or stop.

## Prerequisites

- Linux with bash. The harness builds and runs on a ROCm host.
- `git` 2.38 or later, an authenticated `gh` with read access, Python 3.10 or later, ROCm, CMake, Ninja, GTest, and disk
  space for a hipDNN build plus a copy per runner.
- At least one device runner (below). With none, every device result stays `UNVERIFIED`.

**Host check.** The host must provide subagents and agent cancel, and a way to ask which agents are still live. Without
them the host is unsupported: say so and stop before anything else.

## Entry contract

Ask the user for anything missing and record the answers in `PIN.md` ([report.md](report.md) *PIN.md*).

| Input | Default | Meaning |
|---|---|---|
| `head:` | `origin/develop` tip | Commit under test, pinned for the run. Commits that land later are ignored; testing them takes a new run |
| `since:` | none: general sweep | Last tested commit. If it is not an ancestor of `head`, the window starts at `merge-base(since, head)` and `PIN.md` says so; an unknown commit is a STOP. The newest `head` in `RUNS.tsv` is a suggestion only, never used unasked |
| `black-box:` | 3 | Tester slots per wave for black-box lanes |
| `white-box:` | 3 | Tester slots per wave for white-box lanes |
| `agents:` | asked | Concurrency cap, counting scouts, testers, gate reviewers and triagers. When `black-box + white-box` exceeds it, slots shrink evenly per kind and the report says so |
| `cores:` | asked | CPU budget for builds, split into Ninja jobs and `HKP_PACK_JOBS` (default 7:1) and shared evenly across concurrent builds; tester harness builds take `-j4` each from the same budget |
| `cycle-time:` | 6 h | Wall-clock budget of a cycle. Pin, install, `prepare`, smoke, scope and regress run before cycle 1 and do not count |
| `wave-time:` | 60 min | Budget of one tester wave |
| `grace:` | 15 min | Time a tester gets past its deadline before it is cancelled |
| `focus-share:` | 2/3 | Share of each kind's slots given to focus lanes |
| `runners:` | asked | One line per runner, `<name> <executable> [fixed args...]`; [report.md](report.md) *Runners and harness* defines the commands. A runner serving two archs is registered twice with different fixed args |
| `install:` | built at `head` | A prebuilt prefix at `head`, instead of the default install below |
| `lanes:` | default lane set | Comma list of lane ids and `-<id>` exclusions: bare ids make the run's lane set exactly those lanes; `-<id>` removes a lane from the default set (every non-optional lane) |
| `known:` | public defaults | Extra known-issue files, repeatable. Always added: the repository's divergence, shim and testing-gap documents, open GitHub issues, `LEDGER.md` and every run's `CANDIDATES.md`. Black-box testers get `known-blackbox.md` instead of the ledger and never read `issues/` |
| `hazard-knowledge:` | none | Directory of per-provider property checklists for the property-fuzzer lanes. Without it those lanes enumerate from `projects/hipdnn/docs/OperationSupport.md` |
| `contract-knowledge:` | none | Files defining the execution and data contracts (aliasing, strides, capture); read before writing `DECISIONS.md` |
| `evidence:` | asked | `$EVIDENCE`, outside the product tree and readable and writable by every runner |
| `scratch:` | asked | `$SCRATCH`, discardable: clones, builds, installs |
| `terms:` | asked | Optional private file of terms that must not appear in anything the skill writes for publication, one fixed string per line |

The coverage rules, formats and carry-over from earlier runs are in [report.md](report.md); the run's order is
[RUNBOOK.md](RUNBOOK.md).

## Rules

- hipDNN source is never edited. Write only `$EVIDENCE` and `$SCRATCH`.
- A runner that needs approval runs only inside the cycle's approved envelope. Every GitHub or Jira write, and any push,
  needs the user's approval for that exact action; the skill drafts, the user posts.
- Testers never spawn subagents and never build hipDNN; they reach devices only through `xt_runner.py`.
- A finding reaches `LEDGER.md` only with a test that fails at the pinned head and a fresh reviewer's audit
  ([policy.md](policy.md)).
- Carried over from earlier runs: coverage maps and harness projects restart as `enumeration: partial`; ledger tests re-run
  at the new `head`; `FIXED` entries are not known issues ([report.md](report.md) *Carry-over*).
- An unresolved contract question goes to the user in the cycle report; its rows stay `decision:<id>`.
- Output of builds and tests goes to log files; show only a short tail on failure.

## Default install

Without `install:`, build hipDNN at `head` with [hipdnn-superbuild](../hipdnn-superbuild/SKILL.md):

- preset `hipdnn-providers-all`, with `hipdnn-python` added to `ROCM_LIBS_ENABLE_COMPONENTS` for the Python bindings;
- `HIPDNN_ENABLE_CUDNN_COMPATIBILITY=ON`;
- TheRock's flag set: override the superbuild's defaults to the values TheRock's `FLAGS.cmake` and `ml-libs/CMakeLists.txt`
  set for the hipDNN component (for example rocKE and MX GEMM off), read at TheRock's current main; record the revision and
  the flags used in `PIN.md` (`therock-revision`, `install-flags`);
- build jobs from `cores:`: Ninja jobs and `HKP_PACK_JOBS` split 7:1, wrapped in `nice -n 19`, never auto-detected.

Two prerequisites hold for this build:

1. The kpack Python virtual environment is created at configure time, in a dedicated directory under `$SCRATCH`, so the
   build never installs packages into a system interpreter.
2. The Python bindings have no install rule: stage them into the install prefix after the build so the smoke lane and
   `import` checks find them.

Each runner prepares its own install for its arch and variant (`xt_runner.py prepare`).
