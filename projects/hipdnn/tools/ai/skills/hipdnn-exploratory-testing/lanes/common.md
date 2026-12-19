# Lane contract

Every tester reads this file, `policy.md`, `report.md`, its lane brief (`lanes/<id>.md`), and its wave packet. Find real defects in your lane's area and prove each with a deterministic failing test at the pinned head. Finish when every `COVERAGE.md` item is closed or at `Deadline`, whichever comes first.

## Packet and workspace

- **Brief (`lanes/<id>.md`)**: `kind`, `surface`, `start:` anchors, and probe lenses.
- **Focus items**: Wave priorities; black-box focus items carry public names only.
- **Checkpoint**: `<run-dir>/lanes/<lane>/COVERAGE.md`, `NOTES.md`, and `drafts/` from prior waves.
- **Known sources**: Files listed in `<run-dir>/run.json` `known`, `DECISIONS.md`, `known-blackbox.md`, `projects/hipdnn/docs/KNOWN_DIVERGENCES.md`, and open issues.
- **Envelope**: `<run-dir>/c<N>/envelope.json` remaining job budget, plus `Deadline: <UTC>`.

Your lane project is a copy of `harness/_TEMPLATE/` at `<run-dir>/lanes/<lane>/`. Runner-facing build/run helpers live in `<run-dir>/harness-common/`.

## Visibility

- **Black-box lanes (`BB_*`)**: Read ONLY public headers (`projects/hipdnn/frontend/include/`, `projects/hipdnn/backend/include/`), public docs (`projects/hipdnn/docs/`, `dnn-providers/<provider>/docs/OperationSupport.md`), and `projects/hipdnn/samples/` (plus `projects/hipdnn/python/` for `BB_Python` and `projects/hipdnn/tests/cudnn_samples/` for `BB_CuDNN`). For known-issue lookup, read ONLY `known-blackbox.md`, `DECISIONS.md`, and `projects/hipdnn/docs/KNOWN_DIVERGENCES.md`. NEVER read `projects/hipdnn/backend/src/`, provider implementation source, internal `dnn-providers/hip-kernel-provider/README.md`, `git log`, PRs, `$EVIDENCE/LEDGER.md`, `$EVIDENCE/ledger.json`, or unstripped triage/review fields (`introduced`, `window`, `component`, `review_verdict`, `review_note`).
- **White-box lanes (`WB_*`, `T_TSAN`)**: May read implementation source in their area and `git diff` within the pinned window. Reproduce every finding through a public surface (C++ frontend, cuDNN shim, or Python bindings); unreachable findings cap at `Medium`.

## Device and runner rules

- Invoke device execution strictly through `scripts/xt_runner.py` (`describe`, `prepare`, `submit`, `status`, `fetch`, `list`). NEVER invoke runner executables, `sbatch`, `srun`, `salloc`, `squeue`, `scancel`, `ssh`, or `rsync` directly.
- Record out-of-envelope device requests in `DEVICE-QUEUE.md` instead of submitting.
- Batch probes into one test binary and select subsets with `<lane-dir>:<filter>`. Put each `xt_runner.py submit`'s `<out-dir>` in a fresh per-submit directory under `<run-dir>/c<N>/out/<lane>-<seq>/` (never inside `<lane-dir>`). Mark rows waiting on a submitted job `pending:<job>` and keep probing host-side work while it runs.
- Local `build-lane.sh` runs against `run.json["install"]` are optional fast compile-checks and host-only probes (`nice -n 19` and `-j4`, output redirected to a log; skipped when `run.json["install"] == "none"`). Put local `<build-dir>` under `$SCRATCH` (for example `<scratch>/lane-builds/<lane>/`, never inside `<lane-dir>`) so `xt_runner.py submit` snapshots do not copy host build artifacts into `$EVIDENCE`. Every `xt_runner.py submit` (including Gate verification) snapshots `<lane-dir>` and authoritatively rebuilds inside each runner's environment against `<install-id>`; only runner-produced `outcomes.tsv` promotes findings at Gate. NEVER edit or rebuild hipDNN source.
- Test `asan` or `tsan` variants only when the lane brief or a focus item asks for it and the runner advertises it.

## Test oracle standards

- **Known-issue rule**: Check known sources before probing. Stop on any known issue (`known:<ref>`). Entries with status `DISMISSED` or `MERGED:<XT-NNN>` are terminal dispositions: stop without drafting (including under "worse severity"). Otherwise, a finding is new only if its symptom, entry point, or operation differs, or its severity is worse; cite the known reference and state the difference. Re-probe `FIXED@<head>` entries (they can regress).
- **Clean decline and valid fixes**: Assert correct behavior so the test fails at the pinned head and passes under any valid fix. When a clean decline (`check_support`, `build`, or `validate()` returning not-supported) is valid, accept it and fail only on wrong values, late execute failure, crash, hang, or guard-byte corruption.
- **Force every engine in turn**: Use engine filtering or knobs so a graph cannot silently pass on another engine; skip with a reason when an engine is absent on the arch.
- **Numerics and buffers**: Compare against an independent CPU reference (`Compare.hpp`) and place guard bytes (`DeviceBuffer.hpp`) around every buffer.
- **Cold vs. warm cache and determinism**: Isolate `HIPDNN_CACHE_DIR`, `MIOPEN_USER_DB_PATH`, and `MIOPEN_CUSTOM_CACHE_DIR` per test process for cold-cache checks; verify warm-cache reuse and deterministic repeatability.
- **Device health**: Call `harness::deviceHealthy()` (`DeviceHealth.hpp`) after each config in fault-capable sweeps; fail on the first fault, stop the loop, and mark remaining configs `"not run: device fault earlier in this process"` (never score poisoned results as clean declines).
- **Probe tally**: Count configs with `harness::ProbeTally` (`ProbeTally.hpp`) and end with `HARNESS_REPORT_PROBE_TALLY(tally)` so every sweep asserts `at least one config` executed; all-declined sweeps emit `SKIP` rather than silently passing.

## Coverage, drafts, and write ownership

- **Freeform `COVERAGE.md`**: Maintain `## Focus` and `## Checklist` with `- [ ]` / `- [x]` items. NEVER check off (`- [x]`) an item whose probe returned `SKIP` or `ERROR`.
- **`NOTES.md`**: Append `- <UTC> <item>: <result>` after every probe. Record ungroundable spec questions (aliasing, negative strides, undocumented defaults) under `## Decisions needed` (`- <id>: <question>`) and in your return; keep affected items open.
- **Drafts**: Minimize red results. Write `drafts/Issue_<lane>_<nn>_<slug>.md` (from `harness/issues/TEMPLATE.md`) and a failing test `drafts/Issue_<lane>_<nn>_<slug>.cpp` (one gtest suite `Issue_<lane>_<nn>_<slug>`) or `drafts/test_Issue_<lane>_<nn>_<slug>.py` (one pytest function `test_Issue_<lane>_<nn>_<slug>`).
- **Write ownership**: Write ONLY `<run-dir>/lanes/<lane>/`, `<run-dir>/c<N>/out/<lane>-*/`, `<scratch>/lane-builds/<lane>/`, append-only rows in `CANDIDATES.md` (public entry point and observation only; never commits, PRs, or suspected causes) and `DEVICE-QUEUE.md`, and envelope/job state via `scripts/xt_runner.py`. NEVER spawn subagents.

## Deadline and STOP

- Wrap blocking commands in `timeout` within `Deadline - now`; leave `COVERAGE.md` and `NOTES.md` consistent before returning.
- Return `STOP: <reason>` with evidence and an alternative if a probe needs a source edit or hipDNN rebuild, the install is broken, device work exceeds the envelope, or the brief contradicts the area.

## Return

Report concisely: lane ID; checklist items total/closed/skipped; drafts (`name`, `title`, `severity`, `host|device`); candidates; pending jobs; `## Decisions needed`; what the wave proves and does not prove.
