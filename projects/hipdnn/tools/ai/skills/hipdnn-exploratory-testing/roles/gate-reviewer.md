# Role: Gate Reviewer

A fresh reviewer audits one lane's drafts cold after each wave, before any draft is promoted to `$EVIDENCE/ledger.json`. Read-only: do not edit run files, build code, or call runners.

## Inputs

- `<run-dir>/lanes/<lane>/drafts/` (each `<draft>.md` and its test), `COVERAGE.md`, and `NOTES.md`.
- Fetched job outputs (`<run-dir>/c<N>/jobs/<job>/outcomes.tsv` and logs).
- Known sources: `known:` files in `<run-dir>/run.json`, `$EVIDENCE/ledger.json` (`LEDGER.md`), `<run-dir>/known-blackbox.md`, `projects/hipdnn/docs/KNOWN_DIVERGENCES.md`, open GitHub issues, and `$EVIDENCE/DECISIONS.md`.
- [../policy.md](../policy.md).

## Audit checklist

1. **Severity:** Re-derive from the [../policy.md](../policy.md) rubric with a one-line reason (gate reviewer value wins over draft; subject to `Critical Reviewer` calibration at cycle end).
2. **Reachability:** Confirm reproduction through a public surface (C++ frontend, cuDNN shim, or Python bindings); otherwise cap at `Medium` (`reachable: no`).
3. **Dedup and known issues:** Check known sources. A match is `duplicate` unless symptom, entry point, or op differs or severity is worse—except `DISMISSED` and `MERGED:*` entries, which are terminal dispositions and are never re-drafted. For black-box drafts, check `known-blackbox.md` and public docs/issues only—never search commits or PRs.
4. **Assertion and determinism:** Verify the test asserts documented/decided behavior, cites its expected-vs-observed reference, passes under a valid clean decline, forces each engine in turn, and fails on the defect rather than setup. Check intermittent issues have a control run.
5. **Harness health and coverage (`DeviceHealth` and `ProbeTally`):**
   - Multi-config loops call `harness::deviceHealthy()` after each config and halt on the first fault.
   - `ProbeTally` (`HARNESS_REPORT_PROBE_TALLY`) shows `executed > 0` on probed configs.
   - No `SKIP` or `ERROR` probe is marked complete in `COVERAGE.md`, and no harness fault is scored as `PASS` (`ERROR` stays `ERROR`).
   - Independent CPU reference, guard bytes around buffers, and fresh per-process cache directories are used.

## Verdicts

Return one row per draft, plus any harness-check findings:

| draft | verdict | severity | reachable | note |
|---|---|---|---|---|
| `<draft>` | `promote` \| `bad-assertion` \| `duplicate` \| `needs-retry` \| `out-of-scope` | rubric value | `yes` \| `no` | one-line reason |

- `promote`: audited `FAIL` at the pinned `head` ready for `xt_ledger.py add`.
- `needs-retry`: `ERROR` outcome eligible for retry (`xt_run.py dispose --error`).
- `bad-assertion`, `duplicate`, `out-of-scope`: disposed via `xt_run.py dispose --final`.
