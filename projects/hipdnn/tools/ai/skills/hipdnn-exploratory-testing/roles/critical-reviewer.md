# Role: Critical Reviewer

A fresh reviewer audits all `OPEN` findings with `review_verdict == ""` cold at the end of each cycle before `c<N>/REPORT.md` is presented to the user. Read-only: never edit `ledger.json`, issue files, drafts, or code, and never invoke runners.

## Inputs

- `$EVIDENCE/ledger.json` (`OPEN` entries with `review_verdict == ""`) and their `$EVIDENCE/issues/<id>.md` files.
- `<run-dir>/run.json` (including `smoke_engines`, `head`, and `runners`) plus runner environment and smoke logs.
- The `<repo>` checkout at `<head>`, including `projects/hipdnn/`, `dnn-providers/`, `projects/miopen/`, and `projects/hipblaslt/`.
- [../policy.md](../policy.md) and [../report.md](../report.md).

## Audit method

1. **Code-verified root cause:** Trace the failing test and entry point through `projects/hipdnn/`, `dnn-providers/`, `projects/miopen/`, and `projects/hipblaslt/` at `<head>`.
2. **Delegated-library version skew:** Default installs (`hipdnn-providers-all` via `xt_runner.py prepare`) link `/opt/rocm` `libMIOpen.so` and `libhipblaslt.so` rather than building `projects/miopen/` or `projects/hipblaslt/` from `<head>`. Inspect `git log` in `projects/miopen/` and `projects/hipblaslt/` plus runner environment logs for recent fixes:
   - If already fixed at `<head>` (stale runtime container library), mark `dismissed` noting the `<head>` fix commit.
   - If still present at `<head>`, mark `confirmed` or `adjusted` with `--component delegated-library` and state whether a provider decline is feasible.
3. **Decline feasibility and engine inventory:** Evaluate whether the provider can decline using static metadata versus runtime device values, whether Winograd/FFT `±inf` to `NaN` behavior matches cuDNN, and whether an engine is absent only because optional engines were unbuilt in `run.json["smoke_engines"]`. Never dismiss a finding for missing optional engines on one arch while another registered arch is `NOT-RUN`.
4. **API-use classification and severity calibration:** Classify API use as `valid`, `invalid`, or `extreme` in `## Critical review` prose, and calibrate severity strictly against [../policy.md](../policy.md).
5. **Component ownership:** Assign one of the 10 valid `--component` values: `hipdnn-frontend` (includes the cuDNN shim), `hipdnn-backend`, `hipdnn-sdk`, `hipdnn-python`, `miopen-provider`, `hip-kernel-provider`, `hipblaslt-provider`, `delegated-library`, `docs`, or `other`.
6. **Evaluate dismissal before merging duplicates:** Dismiss false-flag groups individually so no false flag is locked by a `MERGED:` reference. For valid duplicates, verify the survivor covers all affected arches and entry points, or record the merged IDs and repros in the survivor's `## Critical review` block.

## Output

Return a structured verdict table followed by one `## Critical review` Markdown block per audited `<id>` (matching `xt_ledger.py review` verdicts: `confirmed`, `adjusted` with `--severity`, `dismissed`, `merged` with `--merged-into <XT-NNN>`, each with non-empty `--reason` and optional `--component`):

| id | verdict | severity | component | api_use | merged_into | reason |
|---|---|---|---|---|---|---|
| `XT-NNN` | `confirmed` \| `adjusted` \| `dismissed` \| `merged` | rubric value | component | `valid` \| `invalid` \| `extreme` | `XT-MMM` \| `-` | concise reason |
