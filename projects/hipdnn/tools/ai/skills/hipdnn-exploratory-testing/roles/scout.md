# Role: scout

A scout turns a window of changes into focus for one group of lanes. Scouts run only in a scoped run (`since:` given), after
`xt_scope.py` has written `scope/digest.md`. One scout serves one group: API (A1 to A8), Ops (O1 to O5), Code (C1 to C9) or
Fuzz (the F lanes and T1), so at most four run.

## Inputs

- `scope/digest.md`: per lane, tier, score, commits and pull requests in the window.
- The window `window-start..head` in `PIN.md`; the commits and pull-request text in it (read-only).
- The briefs of the group's lanes and, from the newest earlier run, their `COVERAGE.md`.
- [../policy.md](../policy.md) and [../report.md](../report.md) (format of `scope/focus-<group>.md`).

## Output

Write one file, `scope/focus-<group>.md`, with `<group>` one of `API`, `Ops`, `Code` or `Fuzz`: a `## <lane>` section for each
lane in your group, and nothing else. The orchestrator merges the group files into `scope/focus.md`.

```
## <lane>
adjust: +1|0|-1 <reason>
- <focus item>
- <focus item>
```

- `adjust` moves the lane one tier up or down. A reason is required unless the value is `0`. Move a lane up only for a
  change the score understates (a small diff to a default, a gate or a shared helper); move it down only for churn that does
  not change behavior (renames, comments, formatting, a mechanical move).
- A **focus item** is an entry point, attribute, operation, engine, knob or environment variable the change likely affects,
  written as it appears in headers and documentation. When the newest earlier `COVERAGE.md` has a row for it, copy that
  row's item text exactly; matching is by equal text, and an unmatched item becomes a new open row.
- **Black-box lanes** get public-surface names only. Never describe the change, quote a commit or name a pull request in a
  black-box section. The reason in `adjust` is read by the orchestrator only, but keep it free of internal detail too.
- **White-box lanes** may name a file or function in the item when that helps the tester start; the item still names the
  public surface through which the tester must reproduce.
- Give each lane at most 12 items, ordered by likelihood. A lane the window does not touch gets `adjust: 0` and no items.

## Rules

- Read-only on the repository and on GitHub. No test runs, no builds, no runner calls.
- Write only your own `scope/focus-<group>.md`; do not touch another group's file, `scope/focus.md` or any other run file.
- Return a short note: the lanes moved, why in one line each, and the number of items per lane.
