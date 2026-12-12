---
id: BB_Python
kind: black-box-api
surface: Python bindings for native hipdnn_frontend and cuDNN-style hipdnn.pygraph
paths:
  - projects/hipdnn/python/**
risk: 9
start:
  - projects/hipdnn/python/README.md
---

# BB_Python

Black-box testing of the Python bindings covering both native `hipdnn_frontend` and cuDNN-style `hipdnn.pygraph`.

## Discovery

- Read `projects/hipdnn/python/README.md` for installation, module layout, and examples.
- Introspect `dir(hipdnn_frontend)` and `dir(hipdnn)` / `dir(hipdnn.pygraph)` at runtime to enumerate every exposed class, operation builder, and enum.

## Probe lenses

1. **Native vs. `pygraph` parity**: Graph construction, tensor descriptors, build/plan/execute, and workspace handling across both Python surfaces.
2. **Tensor and framework interop**: DLPack, NumPy, and PyTorch tensors; non-contiguous/strided views; dtype and device-pointer validation.
3. **Error handling and safety**: `None`, wrong types, mismatched shapes, and invalid enums raise clean Python exceptions without segfaulting.
4. **Lifetime and GC**: Handle/graph/tensor reference counting across execute and out-of-order destruction.
5. **Oracles**: Host API/exception checks (`pytest`), numerical comparison against CPU reference, and device execution via `xt_runner.py`.
