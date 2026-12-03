# Role: gate reviewer

A fresh reviewer audits one lane's drafts after each wave, before any draft reaches the ledger. The reviewer has not seen the
tester's reasoning: it reads the drafts, their tests, the job logs and the known sources, and judges them cold. The audit
runs inside the gate's time budget (half the wave time).

## Inputs

- The lane's `drafts/` (each `<draft>.md` with its test), `COVERAGE.md` and `NOTES.md`. Drafts the gate has already
  disposed are in `<lane>/disposed/`; they are not built or run again.
- The fetched job outputs of the drafts' device runs (`c<N>/jobs/<job>/`), including `outcomes.tsv` and logs.
- The known sources: `PIN.md` `known:`, the ledger, `known-blackbox.md`, the repository's divergence, shim and testing-gap
  documents, open issues, `DECISIONS.md`.
- [../policy.md](../policy.md).

Read-only. Do not run tests, call a runner or edit run files; the orchestrator applies the verdicts.

## Audit each draft

1. **Severity.** Re-derive it from the rubric. State the reason in one line.
2. **Reachability.** Confirm a public surface reproduces the finding; otherwise the cap is Medium.
3. **Dedup.** Search the known sources and open issues. A match is a duplicate unless the symptom, entry point or operation
   differs or the defect is worse than recorded.
4. **Assertion.** The test asserts the documented or decided behavior and cites its source. It passes under any valid fix,
   forces the engine it names, and fails on the defect itself and not on a setup error.
5. **Red evidence.** The recorded run shows `FAIL` at the pinned head on the arch the draft claims, with a log that shows the
   defect.

## Harness-check audit

A harness oracle can be wrong in either direction. For every draft, and once per lane for the shared lane harness, check:

- a fault (an exception, a device error, a timeout, a missing engine) is never scored as a pass, and a harness error is
  `ERROR`, not `FAIL`;
- the property under test reaches the engine unchanged: the harness does not rewrite the stride, data type or flag it claims to
  test;
- the CPU reference is independent of the kernel's numerics, and the tolerance is not wide enough to hide the defect;
- guard bytes surround every buffer and are checked;
- caches are cold: fresh cache directories per test process;
- an intermittent result has a control: a run with one variable changed, repeated, that shows the effect is not noise;
- a skip carries a reason and is not counted as coverage;
- every `<arch>=probe:<name>` cell of the lane has at least one config of that probe executed on that arch (the probe's
  `harness::ProbeTally` line shows `executed` above zero); otherwise the cell is `N/A:<decline reason>` or `open`.

A harness defect makes every draft that depends on it a `bad-assertion` until the harness is fixed.

## Verdicts

Return one row per draft:

| draft | verdict | severity | reachable | note |
|---|---|---|---|---|
| `<draft>` | `keep`, `duplicate:<ref>` or `bad-assertion` | rubric value | surface or `N` | one line |

`keep` means: promote when the orchestrator's rerun is `FAIL`. After the table, list harness-check findings. The
orchestrator applies `duplicate` and `bad-assertion` with `xt_gate.py dispose` and writes only audited, red drafts to the
ledger.
