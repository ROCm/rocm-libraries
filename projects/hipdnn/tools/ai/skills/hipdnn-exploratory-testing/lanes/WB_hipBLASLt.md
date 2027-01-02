---
id: WB_hipBLASLt
kind: white-box
surface: hipBLASLt provider implementation, applicability checks, plan builders, and single-property fuzzing
paths:
  - dnn-providers/hipblaslt-provider/**
risk: 11
start:
  - dnn-providers/hipblaslt-provider/docs/OperationSupport.md
  - projects/hipdnn/docs/OperationSupport.md
---

# WB_hipBLASLt

White-box audit and single-property fuzzing of `dnn-providers/hipblaslt-provider/`, reproduced through the public C++ frontend.

## Discovery

- Read `dnn-providers/hipblaslt-provider/docs/OperationSupport.md` and inspect `dnn-providers/hipblaslt-provider/` source and `git diff` within the pinned window.
- If `<run-dir>/run.json` `hazard_knowledge` is set, use it to prioritize fuzzing targets and treat confirmed hazard rows as known issues (`known:<ref>`); otherwise derive property invariants from applicability checks and plan builders.

## Probe lenses

1. **Applicability vs. plan boundary**: Matrix shapes, batch broadcasts, transposes, non-packed strides, alignment, and dtypes accepted by applicability checks that fail or miscompile in plan building.
2. **Single-property fuzzing**: Mutate one tensor, epilogue, or scale-factor property at a time from valid Matmul, fusion, MX GEMM, and MoE baselines.
3. **Matrix layout and workspace**: Leading-dimension/stride translation, epilogue pointer validation, and workspace size bounds (`DeviceBuffer.hpp`).
4. **Oracles**: Reproduce every finding through the public C++ frontend (`Compare.hpp`, `DeviceHealth`, `ProbeTally`); unreachable findings cap at `Medium`.
