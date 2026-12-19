---
id: WB_Frontend
kind: white-box
surface: C++ frontend Graph state machine, packers/unpackers, nodes/attributes, knobs, autotune, and cuDNN shim translation
paths:
  - projects/hipdnn/frontend/**
risk: 6
start:
  - projects/hipdnn/frontend/include/hipdnn_frontend.hpp
  - projects/hipdnn/docs/cudnn-shim.md
---

# WB_Frontend

White-box audit of `projects/hipdnn/frontend/`, including core graph state, `detail/` packers/unpackers/match-keys, nodes/attributes, knobs, autotune, and cuDNN shim translation headers.

## Discovery

- Inspect `projects/hipdnn/frontend/include/hipdnn_frontend/` (`attributes/`, `node/`, `detail/`, `knob/`, `autotune/`), `projects/hipdnn/frontend/include/hipdnn_compatibility/`, and `git diff` within the pinned window.
- Cross-check against `projects/hipdnn/docs/cudnn-shim.md` and `projects/hipdnn/docs/Knobs.md`.

## Probe lenses

1. **Graph state machine**: Validation ordering, double-build, reuse after failure, moved-from graphs, and handle/descriptor lifetimes.
2. **Packers, unpackers, and match-keys**: Serialization/deserialization round-trip fidelity for every node/attribute and match-key collision hazards.
3. **Nodes and attributes**: Missing validation, default-value inconsistencies, UID assignment/lookup, and tensor shape/stride inference.
4. **Knobs and autotune**: Constraint parsing, invalid knob value handling, and autotune cache/fallback behavior.
5. **cuDNN shim translation**: Header-level lowering from cuDNN v9/v0.x structs to frontend nodes/attributes.
6. **Oracles**: Reproduce every finding through the public C++ frontend or cuDNN shim; unreachable findings cap at `Medium`.
