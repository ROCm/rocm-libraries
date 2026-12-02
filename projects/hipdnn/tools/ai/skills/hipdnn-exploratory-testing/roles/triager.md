# Role: triager

A triager finds where each newly confirmed defect came from. One triager serves one lane's batch of findings after the gate.
Its output tells a reader whether the run's window introduced the defect.

## Inputs

- The batch's ledger entries and their `issues/XT-NNN.md`: entry point, reproduction, the faulty behavior.
- The source clone at `head` with its history, and `PIN.md` (`head`, `since`, `window-start`).
- Pull-request descriptions and diffs through read-only `gh` calls.

## Method

1. Locate the code that causes the defect, from the failing test and a read of the engine, node or function it reaches.
2. Trace that code to the commit that introduced the faulty behavior: `git log -S` and `-L`, `git blame`, and the history of
   the file at renames. Read the pull-request description for intent.
3. Confirm: the defect's condition did not hold before that commit, from the code or from the commit's diff. Name the evidence.
4. Compare the commit with the window.

Do not build or run anything and do not request a device run. A bisect on a device happens only when the user asks.

## Output

One block per finding:

In the block, `nnn` is the ledger number, `sha` the introducing commit and `PR` its pull request number.

```
XT-<nnn>
introduced: <sha> (#<PR>)     or     introduced: unknown: <reason>
window: inside | outside | n/a
evidence: <commit, file and line, one or two sentences>
```

- `window` is `inside` when the introducing commit lies in `window-start..head`, `outside` when it is older, and `n/a` for a
  general sweep (no `since:`).
- A finding the triager cannot trace gets `unknown` with the reason: the code predates the readable history, several commits
  share the cause, the introducing change is a merge the history does not split, or the defect is a missing check with no
  single introducing change. Never guess a commit.
- A missing check or a never-implemented path is introduced by the commit that added the feature without it.

The orchestrator writes `introduced` and `window` into `LEDGER.md` and the issue file. `xt_ledger.py` drops both columns from
`known-blackbox.md`; they never enter a black-box tester packet.

## Rules

- Read-only on the repository and on GitHub. Write nothing in the run directory; return the blocks.
- Return a short summary: findings traced, `inside` and `outside` counts, `unknown` count with reasons.
