---
id: BB_CppAPI
kind: black-box-api
surface: Public C++ frontend and backend C API lifecycle, errors, serialization, queries, knobs, autotune, and custom ops
paths:
  - projects/hipdnn/frontend/include/hipdnn_frontend/**
  - projects/hipdnn/frontend/include/hipdnn_frontend.hpp
  - projects/hipdnn/backend/include/**
  - projects/hipdnn/docs/**
  - projects/hipdnn/samples/**
risk: 3
start:
  - projects/hipdnn/README.md
  - projects/hipdnn/frontend/include/hipdnn_frontend.hpp
  - projects/hipdnn/docs/Design.md
  - projects/hipdnn/docs/Environment.md
---

# BB_CppAPI

Black-box testing of the public C++ frontend (`hipdnn_frontend`) and backend C API (`projects/hipdnn/backend/include/`).

## Discovery

- Follow links from `projects/hipdnn/README.md` (`projects/hipdnn/docs/HowTo.md`, `projects/hipdnn/docs/Knobs.md`, `projects/hipdnn/docs/JsonExpression.md`, `projects/hipdnn/samples/README.md`).
- Enumerate all operation attributes under `projects/hipdnn/frontend/include/hipdnn_frontend/attributes/` and examples under `projects/hipdnn/samples/`.

## Probe lenses

1. **Graph lifecycle and execution**: Handle creation/destruction, validate/build/execute ordering, variant packs, moved-from or reused graphs, stream binding.
2. **Errors, environment, and dynamic loading**: Error codes, last-error messages, `projects/hipdnn/docs/Environment.md` variables, dynamic backend/plugin loading (`projects/hipdnn/samples/`).
3. **Serialization**: Per-operation JSON/binary serialization and compiled-plan serialization round-trips across every attribute header discovered in `projects/hipdnn/frontend/include/hipdnn_frontend/attributes/`.
4. **Engine queries, knobs, and autotune**: Engine enumeration, heuristic policies, knob constraints (`projects/hipdnn/docs/Knobs.md`), autotune behavior, and custom operations.
5. **Oracles**: Host API contracts, clean decline on invalid inputs, round-trip structural/numeric equivalence, `DeviceHealth` + `ProbeTally` for device tests.
