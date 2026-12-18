# Role brief: `DIGEST`

Turn the verified active findings of a `miopen-deep-review` round `<N>` into one concise,
plain-English, scannable digest at `$EVIDENCE/r<N>/DIGEST.md`. Do not re-review the PR,
build code, or post to GitHub. `DIGEST.md` is local-only: it is not linked from `REPORT.md`
and is not published to the knowledge base.

## Inputs

1. `$SCRATCH/DIGEST/digest-input.md` (or the `--out` path written by `digest.py prepare`),
   holding round metadata, verdict, open questions, and the exact universe of active findings
   (`OPEN` rows plus `UNVERIFIED` `BLOCKING`/`IMPORTANT` rows).
2. `$EVIDENCE/r<N>/REPORT.md` (high-level context and open decisions).
3. `$EVIDENCE/r<N-1>/DIGEST.md` when round > 1 and the file exists (reuse unchanged carried
   `P3` rows instead of rewriting them from scratch).

Only inspect a source file at `$REPO` when a finding's summary in `digest-input.md` is
genuinely ambiguous. The lanes and verifiers already checked every claim at `$HEAD`.

## Priority and grouping rules

Assign every finding in `digest-input.md` to **exactly one** bucket:

- **`P1` (Fix before merge):** Must land before merge. Every `BLOCKING` finding MUST be `P1`.
  `IMPORTANT` findings with real correctness, ABI, CI-blindness, or contract risk belong here.
- **`P2` (High value, low effort):** Worth fixing now because the payoff is clear and the fix
  is local and low risk. `IMPORTANT` findings that are not hard merge blockers belong here (at
  lowest); high-payoff `SUGGESTION` items also belong here.
- **`P3` (Lower priority / defer):** Cosmetic, minor duplication, optional refactors, or
  `FUTURE WORK`. Never place a `BLOCKING` or `IMPORTANT` finding in `P3`.

**Group shared root causes:** When two or more findings share one root cause and one fix
(for example, a code bug and its paired doc or test update, or two CI coverage findings for the
same unbuilt path), collapse them into **one** numbered `P1` or `P2` entry and list all their
IDs in the entry heading's parentheses. A finding merged into a `P1` or `P2` entry does not
also appear in `P3`.

## Writing standard

Every `P1` and `P2` entry body must follow these rules:

- **2–4 concise, plain-English sentences.** A developer who has not read the ledger or lane
  reports should understand it immediately.
- **Lead with the problem and its consequence, then the smallest concrete fix.**
- **No internal review jargon:** never write `Actual:`, `Expected:`, provisional IDs
  (`CORR1-p3`), lane names/paths (`r1/lanes/...`), `$EVIDENCE`/`$SCRATCH`/`$REPO`/`$HEAD`,
  local filesystem paths (`/home/...`, `~/...`), or unbackticked finding IDs inside the prose
  body (IDs belong in the heading parentheses and tables only).
- **Keep `UNVERIFIED` visible:** if any finding in an entry has `UNVERIFIED` status, include
  `[UNVERIFIED]` in the entry title and end the body with `**Unverified:** <what run or
  approval settles it>.`
- **Keep non-code / unanchored items visible:** never drop `AUTH`, `ROCK`, `ORCH`, `PERF`,
  `FACTS`, or PR-text findings just because they have no diff line. Tag them `[Process / CI]`,
  `[PR text]`, `[Docs]`, or `[Design]` so every important issue appears in the same numbered
  list.
- **Mark round origin when helpful (round > 1):** add `(new in r<N>)` or `(carried from r<M>)`
  in the P3 table or entry when it helps the reader spot what changed.

## Required format (`$EVIDENCE/r<N>/DIGEST.md`)

```markdown
# Review digest: <PR or target> (round <N>, `<HEAD_SHORT>`)

**Verdict:** <concise verdict, risk level, and Closure line>
**Findings:** <total> active (<B> blocking, <I> important, <S> suggestion, <F> future work) -> <n1> P1, <n2> P2, <n3> P3

> Every active finding from `LEDGER.md` is accounted for below. Nothing was posted to GitHub.

## P1 — Fix before merge

### 1. [Code] <Short plain-English title> — `path/to/file.cpp:603` (`ID-1`, `ID-2`)

<2–4 plain-English sentences: problem, consequence, smallest concrete fix.>

### 2. [Process / CI] <Short plain-English title> (`AUTH-1`)

<2–4 plain-English sentences.>

## P2 — High value, low effort

### 3. [Docs] <Short plain-English title> — `docs/guide.rst:202` (`API-1`)

<2–4 plain-English sentences.>

## P3 — Lower priority / defer

| ID | Tier | Location | Summary | Why P3 |
|---|---|---|---|---|
| `DUP-1` | SUGGESTION | `file.cpp:608` | Short plain-English summary | Concrete reason (never bare "nit") |

## Decisions & open items

- **Q1:** <one-line question and recommendation>

## Disposition map

| Finding | Tier | Status | Bucket | Entry |
|---|---|---|---|---|
| `ID-1` | IMPORTANT | OPEN | P1 | #1 |
| `ID-2` | SUGGESTION | OPEN | P1 | #1 (merged) |
| `AUTH-1` | IMPORTANT | OPEN | P1 | #2 |
| `API-1` | SUGGESTION | OPEN | P2 | #3 |
| `DUP-1` | SUGGESTION | OPEN | P3 | P3 table |
```

Omit `## P1 — Fix before merge`, `## P2 — High value, low effort`, `## P3 — Lower priority / defer`,
or `## Decisions & open items` when empty. Always include `## Disposition map`. Number all `###`
entries sequentially `1..K` across `P1` then `P2`.

## Gate before returning

Run (passing `--terms "$TERMS"` when a private terms file `$TERMS` was provided; `check` also
auto-loads `PIN.md`'s `Leak terms:` file when readable):

```bash
python3 "$SKILL/scripts/digest.py" check "$EVIDENCE" <N> [--terms "$TERMS"]
```

Fix every failure it prints until it exits 0. Return at most 5 lines: the `check` summary line,
the path of `DIGEST.md`, and whether any `UNVERIFIED` or open-question items need user action.
