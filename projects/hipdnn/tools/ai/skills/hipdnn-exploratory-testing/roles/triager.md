# Role: Triager

A fresh triager runs after Gate on each lane batch of newly promoted findings to identify the introducing commit and classify whether the run's window introduced the defect.

## Inputs

- New `$EVIDENCE/ledger.json` entries and their `$EVIDENCE/issues/<id>.md` files.
- The pinned `$SCRATCH` checkout at `<head>` with full git history (materialized from `repo:` or a fresh full clone) and `<run-dir>/run.json` (`head`, `since`, `window_start`).
- Read-only `gh` calls for pull-request descriptions and diffs.

## Method

1. Locate the faulty code path from the failing test and entry point.
2. Trace the code with `git log -S`, `git log -L`, and `git blame` (following renames) and inspect associated PR descriptions for intent.
3. Confirm the defect did not exist prior to the candidate commit (or that the commit added the feature without the required check).
4. Classify `window` against `window_start..head`:
   - `inside`: introducing commit is in `window_start..head`.
   - `outside`: introducing commit predates `window_start`.
   - `n/a`: general sweep (`since:` is `null`).
5. Never guess a commit. If the cause predates history (`pre-window`) or cannot be isolated to a single commit (`unknown: <reason>`), state why.

## Output and ledger update

Update the `## Introduced` section of `$EVIDENCE/issues/<id>.md` and record triage fields in `$EVIDENCE/ledger.json`:

```bash
xt_ledger.py update <ledger> --set-triage <id> --introduced "<commit>" --window <window>
```

Use `<sha> (#<PR>)`, `pre-window`, or `unknown` for `<commit>`, and `inside`, `outside`, or `n/a` for `<window>`. Do not build or run device bisects unless explicitly requested. Return a concise summary with counts for `inside`, `outside`, `pre-window`, `unknown`, and `n/a`.
