# Intake record, ledger and report

Formats the orchestrator writes; lanes use [findings.md](findings.md).

## PIN.md

`$EVIDENCE/r<N>/PIN.md`, one `Key: value` line per field; read one with `awk -F': *'
'/^<Key>:/{print $2}'`.

```markdown
Change: <PR URL | branch:<name> | <base>..<head>>
Round: <N>
Repo: <owner>/<repo>
<VAR>: <value>   one line each: SKILL EVIDENCE SCRATCH CLONE KEY TARGET TARGET_TIP HEAD HEAD_SHORT BASE REPO REPO_BASE KNOWLEDGE
Stack parent: <PR number and URL | none>
Description: pr/body.md | intent.md
Files: <count> (GitHub <count> | unverifiable (>3000))
Lines: <numstat total; a rename counts twice>
Checks: <pr/checks.tsv | none>
PR bot: pass | fail | absent
Build host: yes | no (<missing>)
GPU: <gfx architecture> | none
Leak terms: <path | absent>
Knowledge: <$KNOWLEDGE>; <rule that chose it; why an earlier rule failed>
Previous head: <sha>   Previous base: <sha>     (round > 1)
```

## Final IDs

`ledger.py ids` assigns `<LANE>-<n>` (no `<k>`), continuing each lane's counter in
`LEDGER.md`; all correctness lanes share `CORR-<n>`. It writes `ID-MAP.md`, a table with the
columns `Lane / provisional | Final ID | SUPERSEDED-BY`; the first column is `<report
stem>/<provisional ID>` (`CORR2/CORR2-p3`, `TESTQ-f1/TESTQ-p4`), and `SUPERSEDED-BY` holds the
kept finding's final ID or is empty. A later run keeps assigned IDs and applies each
`SUPERSEDED-BY` cell to the ledger row's Status.

## LEDGER.md

`$EVIDENCE/LEDGER.md`, the complete machine record across rounds, written by `ledger.py` and
by hand. It holds only `##` headings and pipe tables (the scripts reject any other line). The
schema is stable; a row in another format is a candidate, not a record.

```markdown
## Coverage (round N)     table: File | Lines | Owner lane | Read depth | Tests reaching it
## Findings               table: ID | Tier (`<reported> -> <final>`) | Kind | Status | Verdict | Claim (narrowed
                          if PARTIAL; until a verdict, `Actual:` collapsed to one line, cut after its first
                          sentence and capped at 200 characters) | Where | Evidence |
                          Round opened | Round closed | known-open-item (empty or `K<n>`)
## Lanes (round N)        table: Lane | Ran / N/A / merged into / split / FAILED (reason) | Report | STOP
## Decisions              table: Round | Question | Decision | Findings affected
## Open questions         table: ID | Question | Options | Recommendation
## Threads                optional table: Thread URL | Finding | Opened by | State | Last reply | Round seen
```

`ledger.py seed` writes the Coverage and Lanes tables, `ids` the candidate Findings rows,
`verdicts` the verdict, status and final tier. A candidate has empty Status and Verdict. A second-verifier verdict that differs from the
first replaces it.

From round 2, append; never rewrite the file. The seed has one Coverage row per changed file (Read depth `pending`, Tests `-`) and one
Lanes row per lane; copy each lane's read depth and tests in as it reports.

A **candidate** is a reported finding with no verdict. A verdict sets the status:
`REFUTED` and `UNVERIFIED` keep their name; any other verdict gives `OPEN`. Other statuses:
`FIXED@<sha>`, `ACCEPTED-RISK` (human decision recorded), `SUPERSEDED-BY:<ID>`. `ledger.py set` records `FIXED`, `ACCEPTED-RISK` and reopening to `OPEN` ([RUNBOOK.md](RUNBOOK.md) *Iterate*). **Closed**
is every status except `OPEN` and `UNVERIFIED`. Never delete a row. A row closed by a fix
begins its Evidence cell with the evidence class ([findings.md](findings.md) *Verdicts*).

### Threads

One row per `(Thread URL, Finding)` pair, where `Finding` is a final ID and the URL is the
posted inline comment's web URL. `ledger.py link` adds the optional table on the first
import that adds a link. New rows have `Opened by` = `review`, `Round seen` = the import
round, and empty `State` and `Last reply` cells. Existing pairs are not rewritten.
MIOpen keeps its usual PR intake; it does not fetch thread resolution state or match
comments to findings automatically. URLs here are references, not proof of a fix.
Linking never changes a Findings row or the review's closure.

### posted.tsv

A UTF-8 file with no header, one line per posted inline comment:
`<comment URL><TAB><final ID>[,<final ID>...]`. Use the REST `html_url`
(`https://<host>/<owner>/<repo>/pull/<N>#discussion_r<id>`), never the API URL.
List all final IDs covered by a comment, including merged items. Omit comments with
no ledger ID, top-level PR comments (`#issuecomment-<id>`) and review bodies
(`#pullrequestreview-<id>`). The comments skill writes this file by default under
`$EVIDENCE/r<N>/comments/c<k>/`; `posted:<file>` supplies a different path.
`ledger.py link ... --from <posted.tsv>` rejects a malformed mapping, a non-inline
URL or an unknown ID without importing any rows from that file.

## Assessment and risk

`APPROVED`: policy met; a documented, accepted waiver does not block. `CHANGES REQUESTED`:
an `OPEN` or `UNVERIFIED` `BLOCKING` finding (unless a human decision records
`ACCEPTED-RISK`), a missing test, flag or waiver, absent tracking, a defect without a
regression plan, or a weak waiver. `REJECTED`: the approach is fundamentally wrong.

Risk 1: docs, comments or isolated non-shipping tests. 2: narrow, good coverage, no API,
schema or build impact. 3: core subsystem, new feature path, schema or API addition,
dispatch, build or test infrastructure. 4: broad behavior change, compatibility-sensitive
public API, performance-critical path, incomplete coverage. 5: cross-project or
architectural, default behavior change in a critical path, ABI break, large unproven
refactor, known unresolved failures. A required run that has not passed raises the level.

## REPORT.md

The human handoff: the reader acts without opening the ledger. Group findings by theme;
lead each bullet with the problem, not an ID (cite IDs sparingly, in parentheses). Every
statement traces to a ledger row; the REPORT may call a finding with a
`known-open-item` understated and cite the author's `K<n>`. Omit `REFUTED` findings and empty sections. Aim for about
80 lines.

```markdown
# Review of <owner>/<repo>#<pr> | <branch or range>: <title or intent summary>
<one line: commit and base or stack parent reviewed, size, whether the head moved>
Target drift: <`DRIFT` result: no trigger | merges clean, tests pass | conflicts resolved mechanically | breaks the merge (see fix list)>; target tip <12 hex digits>

## Verdict
<paragraph 1: assessment and risk (*Assessment and risk* above); open
BLOCKING and IMPORTANT counts; what to fix before merge; M-rule failures. End with
`Closure: OPEN | CLOSED` ([SKILL.md](SKILL.md) *Completion*); if OPEN, list what waits:
unverified findings, pending approvals, open decisions, `STOP:` rows, FAILED lanes.>
<paragraph 2: what was run and what was not>

## Decisions needed
| # | Question | Recommendation |
## Fix list, in priority order
### 1. <theme, stated as the consequence>
- **<one-line problem>** (`path:line` [([diff](...) | [file](...))]): consequence. Fix: <smallest change>.
<test gaps: group by theme; name the surviving mutation and the test to add>
## Lower priority (<n> suggestions, <m> future work)
<a few bullets batched by theme; `LEDGER.md` holds the full list>
## Earlier reviews
<round 2 on: what closed, what changed tier, corrections to earlier claims>
## What this review does not establish
<unrun hardware, platforms and builds; the runs that would close the gaps>
## Evidence
<`$EVIDENCE` paths: `LEDGER.md`, `r<N>/COMMENTS.md`, `r<N>/verify/`. Nothing posted.>
```

Keep `path:line` plain so editors and terminals can open it locally. In PR mode, append a separate
`([diff](https://github.com/<owner>/<repo>/pull/<pr>/files#diff-<sha256(path)>R<line>))` for
head-side in-diff lines (or `...#diff-<sha256(path)>L<line>` for base-side/removed lines, where
`<sha256(path)>` is the SHA-256 hex digest of the unencoded repo-relative path with no trailing
newline, e.g. `printf '%s' "$path" | sha256sum`), or
`([file](https://github.com/<owner>/<repo>/blob/<headSha>/<encodedPath>#L<line>))` for head-side
out-of-diff lines (and `.../blob/<baseSha>/<encodedPath>#L<line>` for base-side lines), where
`<encodedPath>` percent-encodes each path segment (e.g. `urllib.parse.quote(path, safe="/")`).
In local mode (no PR), omit GitHub links.

## COMMENTS.md

Local drafts for the user. `OPEN` findings of any tier and `UNVERIFIED` `BLOCKING` or
`IMPORTANT` findings are eligible. The latter are marked as unverified with the verifier's
reason when available. List `SUGGESTION` and `FUTURE WORK` findings under `## General`,
one item per finding, below a `**<tier>: <kind>**` line.

`comments.py draft` writes the first draft from those ledger rows. A `BLOCKING` or
`IMPORTANT` finding with an anchor inside a changed new-side hunk between `$BASE` and
`$HEAD` gets one `### <path>:<line> (<ID>, <tier>)` entry (with a `([diff](...))` link in PR mode;
problem, consequence, smallest
fix). The hunk ranges come from `-U0` `@@ +<start>,<count>` headers; a count of 0 is an empty
range. A finding outside every hunk or about removed content (`$BASE:` anchors) goes under
`## General` with one `path:line` anchor (plus `([diff](...))` or `([file](...))` in PR mode for
non-removed anchors, including `SUGGESTION` and `FUTURE WORK` items) and its one-line claim. A `$HEAD:path:line` anchor
counts as `path:line`. Pasted text carries no code fences, `$VAR`s, lane stems,
provisional IDs or `$EVIDENCE` paths. Edit the draft before the user sees it.

### Comment handoff JSON

`comments.py universe <evidence dir> <round>` prints a JSON array of the same eligible
findings, in ledger order, for the sibling comments skill. Each object has `id`, `tier`
(final), `kind`, `status`, `where`, `claim`, `evidence`, `fix` (the mapped lane report's
`Fix`, or empty), and `lane` (the final ID prefix). The root `LEDGER.md` holds current
state, not per-round snapshots, so the command rejects any round other than the highest
numbered `r<N>` directory. The newest published round can be exported without `PIN.md`
or a checkout; the command writes nothing.

## DIGEST.md

Local plain-English finding-by-finding summary (`$EVIDENCE/r<N>/DIGEST.md`), written by the
`DIGEST` agent ([lanes/digest.md](lanes/digest.md)) or `digest.py write-empty` when zero active
findings remain. It groups shared root causes into `P1` / `P2` entries and a `P3` table with a
1-to-1 `## Disposition map` covering the same active universe as `comments.py draft` (`OPEN`
rows plus `UNVERIFIED` `BLOCKING` and `IMPORTANT` rows).

`digest.py check "$EVIDENCE" <N>` enforces exact universe coverage, `BLOCKING`→`P1` and
`IMPORTANT`→`P1`/`P2` tier floors, `UNVERIFIED` labels, and leak/jargon hygiene. `DIGEST.md` is
local-only (never linked from `REPORT.md`, never published to the knowledge base, and nothing
posted to GitHub) and is included in the `LEAK` output sweep whenever present.
