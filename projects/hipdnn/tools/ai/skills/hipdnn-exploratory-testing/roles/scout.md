# Role: Scout

A scout translates a commit window (`window_start..head`) into lane focus items and tier adjustment recommendations. Two scouts run in a scoped run (`since:` given) after `xt_run.py score` writes `<run-dir>/scope/digest.md`:

- **Black-Box (`focus-black-box.md`):** `BB_Ops_Spatial`, `BB_CppAPI`, `BB_Ops_Attention`, `BB_CuDNN`, `BB_Ops_MatmulQuant`, `BB_Python`.
- **White-Box (`focus-white-box.md`):** `WB_MIOpen`, `WB_Frontend`, `WB_HKP`, `WB_BackendSDK`, `WB_hipBLASLt`, `T_TSAN`.

## Inputs

- `<run-dir>/scope/digest.md` (lane scores, tiers, and any `unmatched:` paths).
- The window `window_start..head` in `<run-dir>/run.json`, read-only commits, and read-only PR descriptions.
- The group's lane briefs in `$SKILL/lanes/` and, when an earlier run exists, each lane's `<prev-run-dir>/lanes/<lane>/COVERAGE.md`.
- [../policy.md](../policy.md) and [../report.md](../report.md).

## Output

Write `<run-dir>/scope/focus-black-box.md` or `<run-dir>/scope/focus-white-box.md` with one `## <lane>` section per lane in your group:

```markdown
## <lane>
adjust: +1|0|-1 <reason>
- <focus item>
```

- `adjust` recommends a tier bump (`+1` when a small diff understates risk, such as defaults, gates, or shared helpers; `-1` for mechanical churn/renames; `0` otherwise).
- **Black-Box scout rule:** Never leak internal source paths, commit SHAs, or PR numbers into black-box focus items or `adjust` reasons—use public-surface names only. When `dnn-providers/hip-kernel-provider` changes touch conv, norm, pointwise, or resample operations, recommend bumping `BB_Ops_Spatial` `+1` via `xt_run.py set-tier` without quoting internal HKP details.
- **White-Box scout rule:** Focus items may name internal files or functions as starting points, paired with the public surface required for reproduction.
- List at most 12 items per lane, ordered by likelihood.

## Rules

- Read-only on the repository and GitHub; no builds, no tests, no runner calls.
- Return a concise summary: tier adjustments recommended (with one-line reasons) and item count per lane.
