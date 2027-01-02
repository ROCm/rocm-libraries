---
id: T_TSAN
kind: optional
surface: ThreadSanitizer race detection across concurrent handles, graphs, caches, plugins, logging, and last-error
paths:
  - projects/hipdnn/backend/**
  - projects/hipdnn/frontend/**
risk: 12
start:
  - projects/hipdnn/docs/Design.md
  - projects/hipdnn/docs/Environment.md
  - projects/hipdnn/frontend/include/hipdnn_frontend.hpp
---

# T_TSAN

Optional ThreadSanitizer lane targeting data races and lock-order inversions across `projects/hipdnn/backend/` and `projects/hipdnn/frontend/`.

## Gating

- Run ONLY when at least one registered runner advertises `tsan` in `describe.<runner>.variants` (check `<run-dir>/run.json`). Otherwise mark `N/A` and return without submitting.

## Probe lenses

1. **Concurrent handles and streams**: Parallel handle creation/destruction and concurrent graph execution across per-thread `hipdnnHandle_t` instances sharing a finalized graph/descriptors (or externally synchronized shared handles, since `hipdnnHandle_t` is not thread-safe per `projects/hipdnn/docs/Design.md`).
2. **Graph build and caches**: Concurrent graph building, heuristic queries, autotune, and kernel/plan cache population.
3. **Plugins, logging, and last-error**: Concurrent plugin loading, logging callbacks, and thread-local vs. shared last-error state.
4. **Oracles**: Submit all TSAN tests (including host-only multi-threaded TSAN tests) through a `tsan`-capable runner via `xt_runner.py submit` with the `tsan` variant, never against the non-TSAN host default install. Distinguish hipDNN data races and lock-order inversions from third-party/dependency races before filing a finding.
