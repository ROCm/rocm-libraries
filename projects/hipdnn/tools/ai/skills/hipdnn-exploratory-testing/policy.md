# Exploratory Testing Policy

Every tester, gate reviewer, critical reviewer, triager, and orchestrator follows these rules. A finding reaches `LEDGER.md` only with a deterministic failing test at the pinned `head` and a fresh reviewer's cold audit. Formats are in [report.md](report.md); tester harness rules are in `lanes/common.md`.

## Severity rubric

| Severity | Definition |
|---|---|
| `Critical` | (a) Reproducible crash, hang, or memory corruption on **any** public-API call (except caller-side C UB such as dangling pointers); (b) silent `NaN`-swallowing (turning `NaN` inputs into finite outputs such as `0.0` in norm, conv, matmul, or pointwise); OR (c) silently wrong numeric/functional result on realistic inputs within the operation's documented domain (explicitly including `-inf` additive attention/softmax masks, `NaN` in masked-out/padding/unused KV-page slots, and `±inf` pointwise clip bounds) |
| `High` | API contract or doc contradiction on supported workflows, expected API flow unsupported on a shipped full-engine build, or cuDNN-frontend parity gap |
| `Medium` | Wrong numeric results limited to algorithmic `NaN` produced from `±inf` (or `0 * ±inf`) inputs in transform/GEMM algorithms (Winograd/FFT conv, GEMM matmul) where direct evaluation yields `±inf`/finite and matches cuDNN (unless the engine claims `STRICT_NAN_PROP`), extreme/pathological shapes (e.g., `> 2^31` pooling window volumes), non-crash misbehavior on invalid/extreme API use, or unreachable/internal-only paths |
| `Low` | Diagnostic text, nitpicks, or doc typo/stale wording where behavior already matches the documented cuDNN/PyTorch contract |

Each draft states a severity with a one-line reason. The gate reviewer re-derives severity from this rubric (reviewer value wins over the draft), and the critical reviewer's calibrated severity supersedes the gate reviewer's.

## Reachability cap

A finding that no public surface triggers is capped at `Medium`. The public surfaces are the C++ frontend, the cuDNN compatibility shim, and the Python bindings (native and cuDNN-style). `reachable` is `yes` when a public surface reproduces the defect and `no` otherwise. White-box findings must prove public reachability or take the `Medium` cap.

## Parity claims

Claims of cuDNN divergence must cite the cuDNN frontend path and tag (graph API `v1.24.0`, builders `v0.x`). Divergences already documented in `projects/hipdnn/docs/KNOWN_DIVERGENCES.md` are known issues, not findings.

## Determinism, test rules, and clean decline

- Assert the correct behavior so the test fails at the pinned `head` and passes once fixed.
- Accept a clean decline (`check_support` or `build` returning not-supported, or `validate()` rejection) when it is a valid fix; only defective behavior may fail the test.
- Force each engine in turn so another engine cannot mask a failure; an absent engine on an arch yields `SKIP` with a reason.
- Name each draft `Issue_<lane>_<nn>_<slug>` (gtest suite or pytest `test_<draft>`). Crash tests use death tests or subprocess checks; hang tests bound themselves with an internal watchdog and fail on timeout (harness timeouts produce `ERROR`, never promoted).
- Numerics use an independent CPU reference, guard bytes around every buffer, and fresh per-process cache directories.
- Multi-config loops in one process must call `harness::deviceHealthy()` (`DeviceHealth`) after each config and stop at the first fault; nothing observed after a device fault in that process is valid evidence.
- Every probe reports execution counts via `HARNESS_REPORT_PROBE_TALLY` (`ProbeTally`). A harness that scores a fault or `SKIP` as `PASS` is a test defect.

## Black-box vs. white-box isolation

Black-box testers read public headers, `projects/hipdnn/docs/`, `projects/hipdnn/samples/`, and `<run-dir>/known-blackbox.md` only; they never read `projects/hipdnn/backend/src/`, `dnn-providers/*/src/`, internal provider READMEs (such as `dnn-providers/hip-kernel-provider/README.md`), `git log`, pull requests, or triage columns (`introduced`, `window`). The `Black-Box` scout may read window commits and pull requests read-only solely to translate changed areas into public-surface focus notes and tier bumps (such as bumping `BB_Ops_Spatial` `+1` on `dnn-providers/hip-kernel-provider` conv, norm, pointwise, or resample changes) without leaking internal paths, symbols, commits, or PRs into black-box tester packets. Black-box notes, `CANDIDATES.md`, and `known-blackbox.md` contain public-surface names only.

## Known-issue and dedup rule

Known sources include `known:` files in `run.json`, `projects/hipdnn/docs/KNOWN_DIVERGENCES.md`, shim/testing-gap docs, open GitHub issues, `<run-dir>/known-blackbox.md`, and `$EVIDENCE/ledger.json` (`LEDGER.md`). A probe matching a known item stops without drafting. A finding is new only if its symptom, entry point, or operation differs, or its severity is worse; the draft must cite the prior item and state the difference. Entries with status `DISMISSED` or `MERGED:<XT-NNN>` in the rendered known-findings table are terminal dispositions: testers stop without re-drafting (including under "worse severity"). Only entries with status `FIXED@<head>` are re-tested and reopen if they fail at a descendant head.

## Freeform `COVERAGE.md` checklist discipline

`<run-dir>/lanes/<lane>/COVERAGE.md` is a freeform Markdown checklist (`- [ ]` / `- [x]`) under `## Focus` and `## Checklist`. Never check off an item when its probe returned `SKIP` or `ERROR` on any required arch, or when `ProbeTally` shows `executed=0`. Record `DeviceHealth` faults and unexecuted configs explicitly.

## Contract escalation

When a tester logs an ungroundable spec question under `<lane>/NOTES.md` `## Decisions needed`, the orchestrator checks `contract-knowledge:` files first, records unresolved questions in `$EVIDENCE/DECISIONS.md` with an empty ruling for the cycle report, and surfaces them to the user. Once ruled, the ruling becomes binding across waves and runs.

## Outcome semantics and promotion

| Outcome | Meaning | Per-arch ledger state |
|---|---|---|
| `FAIL` | Defect reproduced | `OPEN` |
| `PASS` | Test passed | `PASS` |
| `SKIP` | Engine absent on arch | `NOT-RUN <reason>` |
| `ERROR` | Harness or device fault (incl. timeout) | `NOT-RUN <reason>` |

Only audited `FAIL` drafts promote to `$EVIDENCE/ledger.json`. `SKIP` and `ERROR` never yield `PASS` or `FIXED`. A device `PASS` is recorded in `<run-dir>/CANDIDATES.md` and is not a ledger entry.

## Source immutability and remote-write approval

- Never edit hipDNN product source or installed prefixes; a probe requiring source edits is a stop condition.
- Never write to GitHub, Jira, or remote git branches, and never submit device work outside an explicitly approved cycle envelope. Drafts and comments are written locally for the user to post.
