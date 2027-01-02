<!-- Copyright (c) Advanced Micro Devices, Inc., or its affiliates. -->
<!-- SPDX-License-Identifier: MIT -->

# Lane template

Copy this directory to `<run-dir>/lanes/<lane>/`, rename `ProbesTest.cpp`, and edit `CMakeLists.txt`.
A Python-only lane has no `CMakeLists.txt`: a directory of `test_*.py` files (plus helper modules)
that `build-lane.sh` stages unchanged. Draft tests live in `drafts/`, which the build covers
without edits: every `drafts/*.cpp` becomes a gtest executable and every `drafts/*.py` is staged
beside the lane's own Python files. Name one gtest suite `Issue_<lane>_<nn>_<slug>` per draft
(`drafts/Issue_<lane>_<nn>_<slug>.cpp`), or one pytest function `test_Issue_<lane>_<nn>_<slug>` per
draft (`drafts/test_Issue_<lane>_<nn>_<slug>.py`). Force each engine in turn, for example one case
per engine; the ledger combines a draft's cases. Device probes carry a `Device` prefix (`Device...`
in gtest or `test_Device...` in pytest); C++ device draft cases should carry a `Device` prefix
(`Issue_<lane>_<nn>_<slug>.Device...`), while pytest drafts remain `test_Issue_<lane>_<nn>_<slug>`.

## Worker loop

1. Populate `COVERAGE.md` from the lane brief as a freeform Markdown checklist under `## Focus` and
   `## Checklist` (`- [ ]` items; never machine-parsed).
2. Optionally compile-check or run host-only probes locally with `harness-common/build-lane.sh <lane-dir> <install> <build-dir>` using a `<build-dir>` under `$SCRATCH` (such as `<scratch>/lane-builds/<lane>/`, never inside `<lane-dir>`, and skipped when `run.json["install"] == "none"`). Run `xt_runner.py submit` (which rebuilds the lane inside each runner's environment) with a fresh per-submit `<out-dir>` under `<run-dir>/c<N>/out/<lane>-<seq>/` (never inside `<lane-dir>`) inside the cycle envelope, never directly. Use `DEVICE-QUEUE.md` only for device work outside the envelope.
3. Guard device sweeps with `DeviceHealth` (`harness::deviceHealthy()`) after each config and
   report coverage with `ProbeTally` (`HARNESS_REPORT_PROBE_TALLY`).
4. On a red probe: minimize it, write `drafts/Issue_<lane>_<nn>_<slug>.md` from
   `harness/issues/TEMPLATE.md` with its dedup check, and add its failing test beside it asserting
   the correct behavior at the pinned head.
5. Check off completed items in `COVERAGE.md` and append a line to `NOTES.md` per probe.

## Known-issue rule

A probe that hits a known issue stops there: no minimizing, no draft; note the known reference in
`COVERAGE.md` and `NOTES.md`. Entries with status `DISMISSED` or `MERGED:<XT-NNN>` are terminal
dispositions and are never re-drafted (including under "worse severity"). Otherwise, a finding is
new only if it has a different symptom, entry point, or op, or a worse severity than the known item
records; the draft then cites the known item and states the difference.

## Rules

- Black-box lanes use public headers, docs, and samples only; no `backend/src`, no provider source.
  White-box lanes may read source, but every finding is reproduced through the frontend, the shim, or
  the Python bindings; an unreachable finding is capped at Medium.
- Never edit hipDNN source: findings are tests plus write-ups.
