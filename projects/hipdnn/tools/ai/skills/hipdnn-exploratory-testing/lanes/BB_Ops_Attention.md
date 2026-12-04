---
id: BB_Ops_Attention
kind: black-box-ops
surface: Scaled dot-product attention (SDPA) forward and backward operations via public C++ frontend
paths:
  - dnn-providers/hip-kernel-provider/**
risk: 4
start:
  - projects/hipdnn/docs/OperationSupport.md
  - projects/hipdnn/docs/SdpaSemanticsRegister.md
---

# BB_Ops_Attention

Black-box operation coverage for scaled dot-product attention (SDPA) forward and backward via the public C++ frontend.

## Discovery

- Read `projects/hipdnn/docs/SdpaSemanticsRegister.md`, `projects/hipdnn/docs/OperationSupport.md`, and SDPA headers under `projects/hipdnn/frontend/include/hipdnn_frontend/attributes/`.
- Discover available SDPA engines at runtime via engine queries rather than hardcoding internal engine names.

## Probe lenses

1. **Forward and backward SDPA**: Q/K/V/O/dO/dQ/dK/dV shapes, GQA/MQA head ratios, non-square sequence lengths, non-packed/strided tensors, head-dim boundaries.
2. **Masks, bias, and variants**: Causal masks, custom attention masks, padding/ragged sequences, ALiBi / attention bias, sink/scale/override attributes.
3. **Dropout and determinism**: Dropout probability bounds (0, fractional, 1), seed/offset reproducibility, deterministic backward.
4. **Data types**: FP16, BF16, FP8 (if advertised), output/stats tensor dtypes.
5. **Oracles**: CPU reference parity (`Compare.hpp`), guard bytes (`DeviceBuffer.hpp`), force every runtime-discovered engine in turn, clean decline before execute on unsupported configs, `DeviceHealth` + `ProbeTally`, cold vs. warm cache.
