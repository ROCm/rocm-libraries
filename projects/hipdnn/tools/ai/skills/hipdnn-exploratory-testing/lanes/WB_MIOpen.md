---
id: WB_MIOpen
kind: white-box
surface: MIOpen provider implementation, applicability checks, plan builders, and single-property fuzzing
paths:
  - dnn-providers/miopen-provider/**
risk: 2
start:
  - dnn-providers/miopen-provider/docs/OperationSupport.md
  - projects/hipdnn/docs/OperationSupport.md
---

# WB_MIOpen

White-box audit and single-property fuzzing of the MIOpen provider (`dnn-providers/miopen-provider/`), reproduced through the public C++ frontend.

## Discovery

- Read `dnn-providers/miopen-provider/docs/OperationSupport.md` and inspect `dnn-providers/miopen-provider/` source and `git diff` within the pinned window.
- If `<run-dir>/run.json` `hazard_knowledge` is set, use it to prioritize fuzzing targets and treat confirmed hazard rows as known issues (`known:<ref>`); otherwise derive property invariants from applicability checks and plan builders.

## Probe lenses

1. **Applicability vs. plan boundary**: Tensor properties (dtypes, layouts, strides, padding, dilation, groups, zero/empty dims) accepted by applicability checks that fail or miscompile in plan building or execution.
2. **Single-property fuzzing**: Mutate one tensor or op property at a time from a valid baseline graph across conv, batchnorm, pointwise, reduction, resample, and fusions.
3. **Workspace and determinism**: Workspace size calculation mismatches, buffer overruns (`DeviceBuffer.hpp`), and deterministic engine selection/fallback.
4. **Engine registration and knobs**: Engine discovery, heuristic ordering, and knob handling across supported ops.
5. **Oracles**: Reproduce every finding through the public C++ frontend (`Compare.hpp`, `DeviceHealth`, `ProbeTally`); unreachable findings cap at `Medium`.
