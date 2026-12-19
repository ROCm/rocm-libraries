---
id: BB_CuDNN
kind: black-box-api
surface: cuDNN compatibility shim (v9 graph API, v0.x builders, hipify, and documented divergences)
paths:
  - projects/hipdnn/frontend/include/hipdnn_compatibility/**
risk: 5
start:
  - projects/hipdnn/docs/cudnn-shim.md
  - projects/hipdnn/docs/KNOWN_DIVERGENCES.md
  - projects/hipdnn/frontend/include/hipdnn_compatibility/cudnn/cudnn_frontend.h
---

# BB_CuDNN

Black-box testing of the cuDNN compatibility shim across v9 graph APIs, v0.x builders, and hipify compatibility.

## Discovery

- Read `projects/hipdnn/docs/cudnn-shim.md` and `projects/hipdnn/docs/KNOWN_DIVERGENCES.md` for supported nodes, status codes, and documented divergences (without pinning to a single upstream version).
- Enumerate public headers under `projects/hipdnn/frontend/include/hipdnn_compatibility/`, examples under `projects/hipdnn/samples/cudnn_shim/`, and the sample corpus under `projects/hipdnn/tests/cudnn_samples/`.

## Probe lenses

1. **v9 graph API**: Graph construction, tensor descriptors, node attributes, build/plan/execute, workspace and variant-pack handling.
2. **v0.x builders and hipify**: Legacy builder APIs, macro/type/status mappings, and hipify compatibility paths.
3. **Divergence verification**: Confirm documented divergences in `projects/hipdnn/docs/KNOWN_DIVERGENCES.md` behave as specified and probe for undocumented divergences.
4. **Error handling**: Unsupported node types, invalid attributes, and clean status/error reporting before execute.
5. **Oracles**: Host compile/API checks, `projects/hipdnn/samples/cudnn_shim/` and `projects/hipdnn/tests/cudnn_samples/` corpus parity, `Compare.hpp` + `DeviceHealth` + `ProbeTally` for device runs.
