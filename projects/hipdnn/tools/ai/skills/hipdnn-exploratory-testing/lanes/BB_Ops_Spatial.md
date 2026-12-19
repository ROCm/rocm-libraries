---
id: BB_Ops_Spatial
kind: black-box-ops
surface: Spatial, normalization, pointwise, reduction, and resample operations via public C++ frontend
paths:
  - dnn-providers/miopen-provider/**
risk: 1
start:
  - projects/hipdnn/docs/OperationSupport.md
  - dnn-providers/miopen-provider/docs/OperationSupport.md
---

# BB_Ops_Spatial

Black-box operation coverage for convolution, normalization, pointwise, reduction, resample, fusions, and any newly added operation not in Matmul/Quant or Attention.

## Discovery

- Enumerate supported operations, dtypes, layouts, fusion patterns, and deterministic-mode rules from `projects/hipdnn/docs/OperationSupport.md` and `dnn-providers/miopen-provider/docs/OperationSupport.md`.
- List `projects/hipdnn/frontend/include/hipdnn_frontend/attributes/` to catch newly added spatial/norm/elementwise/reduction/resample attributes.
- Query available engines at runtime rather than hardcoding engine names.

## Probe lenses

1. **Convolution**: Forward, dgrad, wgrad; grouped, depthwise, dilated, asymmetric padding, 2D/3D, non-packed/strided layouts.
2. **Normalization**: Batchnorm (training, inference, backward), Layernorm (fwd/bwd), RMSNorm (fwd/bwd); running stats, epsilon, bias/scale dtypes.
3. **Pointwise, reduction, resample**: Unary/binary/ternary activations and arithmetic, axis/full reductions, bilinear/nearest resample fwd/bwd.
4. **Fusions and determinism**: Conv+bias+act, norm+act, and deterministic engine selection vs. non-deterministic parity.
5. **Oracles**: CPU reference parity (`Compare.hpp`), guard bytes (`DeviceBuffer.hpp`), force every runtime-discovered engine in turn, clean decline before execute on unsupported configs, `DeviceHealth` + `ProbeTally`, cold vs. warm cache.
