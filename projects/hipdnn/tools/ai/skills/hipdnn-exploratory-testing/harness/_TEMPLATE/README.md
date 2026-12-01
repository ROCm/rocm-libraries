<!-- Copyright (c) Advanced Micro Devices, Inc., or its affiliates. -->
<!-- SPDX-License-Identifier: MIT -->

# Lane template

Copy this directory to `<run-dir>/lanes/<lane>/`, rename `Probes.cpp` and edit `CMakeLists.txt`.
A Python-only lane has no `CMakeLists.txt`: a directory of `test_*.py` files (plus helper modules)
that `build-lane.sh` stages unchanged. Pytest draft tests are named `test_Issue_<lane>_<nn>_<slug>`
and device tests `test_Device...`.

## Worker loop

1. Fill `COVERAGE.md` from the lane brief: one row per item, `section` from the brief's checklist
   ids, `enumeration: complete` only when every section id appears.
2. Probe each open cell. Build with `harness-common/build-lane.sh <lane-dir> <install> <build-dir>`;
   run device probes only through the runner (`DEVICE-QUEUE.md`), never directly.
3. A red probe: minimize it, write `drafts/<draft>.md` from `harness/issues/TEMPLATE.md` with its
   dedup check, and add an `Issue_<lane>_<nn>_<slug>` test that asserts the correct behavior (it
   fails at the pinned head).
4. Record each cell as `probe:<name>`, `issue:<draft>`, `known:<ref>`, `N/A:<reason>` or
   `decision:<id>`, and append a line to `NOTES.md` per probe.

## Known-issue rule

A probe that hits a known issue stops there: no minimizing, no draft; the cell is `known:<ref>`. A
finding is new only if it is a different symptom, entry point or op, or a worse severity than the
known item records; the draft then cites the known item and states the difference.

## Rules

- Black-box lanes use public headers, docs and samples only; no `backend/src`, no provider source.
  White-box lanes may read source, but every finding is reproduced through the frontend, the shim or
  the Python bindings; an unreachable finding is capped at Medium.
- Never edit hipDNN source: findings are tests plus write-ups.
