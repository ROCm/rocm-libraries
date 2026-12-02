# Exploratory-testing policy

The rules every tester, reviewer, triager and the orchestrator apply. A finding reaches `LEDGER.md` only with a test that
fails at the pinned head and a fresh reviewer's audit. Formats are in [report.md](report.md); the tester's working rules are
in [lanes/common.md](lanes/common.md).

## Severity rubric

| Severity | Definition |
|---|---|
| Critical | A reproducible crash, incorrect result, hang or data corruption |
| High | Behavior contradicts the API documentation; an expected API flow is unsupported; a cuDNN-frontend parity gap |
| Medium | An internal-only issue; an issue that needs extreme effort to hit |
| Low | A nitpick |

Each draft states the severity with a one-line reason. A reviewer re-derives it from the rubric; the reviewer's value wins.

## Reachability cap

A finding that no public surface triggers is at most Medium. The public surfaces are the C++ frontend, the cuDNN-compat shim
and the Python bindings (native and cuDNN-style). The ledger's `reachable` column is `yes` when a public surface reproduces it and `no` otherwise; the issue file's entry point
names the surface. A white-box finding is proved through a public surface or it is capped.

## Parity claims

A claim that hipDNN differs from cuDNN cites the cuDNN frontend path and tag. For the shim the reference is cuDNN frontend
v1.24.0 (graph API) and v0.x (builders). A divergence the repository documents is known, not a finding.

## Test rules

- The test asserts the correct behavior, so it fails at the pinned head and passes once the defect is fixed.
- It passes under any valid fix: a clean decline (`check_support` or `build` returning a not-supported error, or a
  `validate()` rejection) is accepted when it is a correct fix; only the defective behavior fails it.
- It forces each engine in turn, so another engine cannot make it pass. An engine absent on the arch is a skip with a reason.
- It is named `Issue_<lane>_<nn>_<slug>`; a crash uses a death test or subprocess check, a hang test bounds the hang itself (a watchdog or deadline inside the test) and fails when the bound is hit. The harness timeout yields `ERROR`, which is never promoted.
- Numerics use an independent CPU reference, guard bytes and fresh cache directories.
- A test that loops over several configs in one process calls `harness::deviceHealthy()` after each one and stops at the
  first fault, which fails it; the remaining configs are `not run: device fault earlier in this process`. Nothing observed
  after a fault in that process is evidence (see [lanes/common.md](lanes/common.md)).
- A harness that scores a fault as a pass is a defect in the test. The gate reviewer audits the harness check (see
  [roles/gate-reviewer.md](roles/gate-reviewer.md)).

## Known-issue rule

Known sources are the files in `PIN.md` `known:`, the repository's divergence, shim and testing-gap documents, open issues,
`known-blackbox.md` and the ledger. A cell that matches one is `known:<ref>` and is not probed. A finding is new only if its
symptom, entry point or operation differs, or it is worse than the known item records; its draft cites the item and states the
difference. A ledger entry with status `FIXED@<head>` is not known: it is probed again and reopens if it fails at a
descendant head. Refuted items and recorded design questions are not reopened.

## Contract escalation

When the expected behavior is undefined (aliasing, negative strides, overlapping outputs, an undocumented default):

1. The tester decides from cuDNN, PyTorch or measured data and cites the source in the draft.
2. A question the tester cannot ground goes under `## Decisions needed` in `NOTES.md` and in its return; its rows stay
   `decision:<id>`.
3. The orchestrator rules from data and records the ruling and its grounding in `DECISIONS.md`. Every lane that touches the
   question follows the ruling.
4. A question the orchestrator cannot ground goes to the user in the cycle report under `## Decisions needed`; the rows stay
   `decision:<id>` until a ruling exists.

## Outcome semantics

| Outcome | Meaning | Per-arch state |
|---|---|---|
| `FAIL` | The test failed: the defect is present | `OPEN` |
| `PASS` | The test passed | `PASS` |
| `SKIP` | The engine is absent on that arch | `NOT-RUN <reason>` |
| `ERROR` | A harness or device fault, including a timeout | `NOT-RUN <reason>` |

Only `FAIL` results are promoted to the ledger. `SKIP` and `ERROR` are never a pass and never yield `FIXED`. The summary
statuses and the rule that a `FAIL` reopens a `FIXED` entry only at a descendant head are in [report.md](report.md). A device
`PASS` of a draft is a `CANDIDATES.md` row and an open cell, not a finding.

## Black-box discipline

Black-box testers see public names only. Focus rows, `CANDIDATES.md` rows and `known-blackbox.md` carry no commit, pull
request or change detail, so a black-box finding is independent evidence that a defect is reachable without knowing the
change. The ledger's `introduced` and `window` columns never reach a black-box packet.

## Remote and external actions

- Device work runs only through `xt_runner.py`, inside the cycle's approved envelope. A runner that needs approval is not
  called before the user grants it.
- The skill never writes to GitHub or an issue tracker. Reading issues and pull requests is allowed.
- Nothing edits the hipDNN source or the install; a probe that needs it is a `STOP`.
