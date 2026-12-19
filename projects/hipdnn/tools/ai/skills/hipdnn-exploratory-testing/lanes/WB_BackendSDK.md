---
id: WB_BackendSDK
kind: white-box
surface: Backend C API runtime, descriptors, plugin/handle/heuristics/logging/last-error, and data/flatbuffers/plugin SDKs
paths:
  - projects/hipdnn/backend/**
  - projects/hipdnn/data_sdk/**
  - projects/hipdnn/flatbuffers_sdk/**
  - projects/hipdnn/plugin_sdk/**
risk: 10
start:
  - projects/hipdnn/backend/include/hipdnn_backend.h
  - projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/PluginApi.h
  - projects/hipdnn/flatbuffers_sdk/schemas/graph.fbs
  - projects/hipdnn/data_sdk/include/hipdnn_data_sdk/types.hpp
---

# WB_BackendSDK

White-box audit of the backend C runtime and the three SDKs (`data_sdk`, `flatbuffers_sdk`, `plugin_sdk`).

## Discovery

- Inspect `projects/hipdnn/{backend,data_sdk,flatbuffers_sdk,plugin_sdk}/` and `git diff` within the pinned window.
- Start from `hipdnn_backend.h`, `PluginApi.h`, `graph.fbs`, and `types.hpp`.

## Probe lenses

1. **Backend C API and descriptors**: `hipdnnBackend*` descriptor creation/set/get/finalize validation, null/out-of-bounds/type mismatches, and lifetime leaks.
2. **Plugins, handles, and heuristics**: Dynamic plugin discovery/unloading, handle/stream binding, engine-config resolution, and heuristic fallbacks.
3. **Logging and last-error**: Thread-local last-error propagation, log-level filtering, and callback safety.
4. **Data, FlatBuffers, and Plugin SDKs**: Schema bounds/malformed-buffer handling, data-type conversions, and kernel-ingestor runtime contract checks.
5. **Oracles**: Reproduce every finding through the public C/C++ frontend or Python surface; unreachable findings cap at `Medium`.
