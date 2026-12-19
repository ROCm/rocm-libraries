---
id: WB_HKP
kind: white-box
surface: hip-kernel-provider core, compilation/cache, ingestor, shipped engines, and single-property fuzzing
paths:
  - dnn-providers/hip-kernel-provider/**
risk: 7
start:
  - dnn-providers/hip-kernel-provider/README.md
  - projects/hipdnn/docs/OperationSupport.md
---

# WB_HKP

White-box audit and single-property fuzzing of `dnn-providers/hip-kernel-provider/`, reproduced through the public C++ frontend.

## Discovery

- Read `dnn-providers/hip-kernel-provider/README.md` and `projects/hipdnn/docs/OperationSupport.md`.
- Enumerate all shipped engines dynamically from `dnn-providers/hip-kernel-provider/config/*.toml` plus `git diff` within the pinned window.
- If `<run-dir>/run.json` `hazard_knowledge` is set, use it to prioritize fuzzing targets and treat confirmed hazard rows as known issues (`known:<ref>`); otherwise derive invariants from engine configs, applicability checks, and plan builders.

## Probe lenses

1. **Applicability vs. plan boundary**: Configs accepted by applicability checks that fail or miscompile in kernel selection, plan building, or execution across every shipped engine.
2. **Single-property fuzzing**: Mutate one property at a time (dtypes, layouts, strides, dims, masks, dropout, scale/bias, padding) from valid baselines across ingestor packs and standalone engines.
3. **Compilation, cache, and serialization**: Cold vs. warm module/kpack cache, compiled-plan serialization, and optional/off-by-default engine activation.
4. **Device fault isolation**: Verify `DeviceHealth` (`harness::deviceHealthy()`) after edge-case launches and `ProbeTally` execution counts.
5. **Oracles**: Reproduce every finding through the public C++ frontend (`Compare.hpp`, `DeviceBuffer.hpp`); unreachable findings cap at `Medium`.
