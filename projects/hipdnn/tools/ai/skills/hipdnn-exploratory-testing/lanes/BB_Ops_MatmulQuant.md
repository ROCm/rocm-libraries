---
id: BB_Ops_MatmulQuant
kind: black-box-ops
surface: Matmul, matmul fusions, block-scale quant/dequant, MX GEMM, and MoE grouped matmul via public C++ frontend
paths:
  - dnn-providers/hipblaslt-provider/**
risk: 8
start:
  - projects/hipdnn/docs/OperationSupport.md
  - dnn-providers/hipblaslt-provider/docs/OperationSupport.md
---

# BB_Ops_MatmulQuant

Black-box operation coverage for matrix multiplication, matmul fusions, block-scale quantize/dequantize, MX GEMM, and MoE grouped matmul via the public C++ frontend.

## Discovery

- Read `dnn-providers/hipblaslt-provider/docs/OperationSupport.md` and `projects/hipdnn/docs/OperationSupport.md` for supported dtypes, layouts, fusions, and MX build/arch constraints.
- List `projects/hipdnn/frontend/include/hipdnn_frontend/attributes/` for matmul, block-scale, and MoE attributes.

## Probe lenses

1. **Matmul**: Batched, broadcast-batch, transposed A/B, non-packed/strided tensors, odd/unaligned K/M/N dimensions, FP16/BF16/FP8/FP32.
2. **Matmul fusions**: Bias, activation, and epilogue combinations; verify fused vs. unfused reference parity.
3. **Block-scale and MX GEMM**: BlockScale quantize/dequantize, scale-factor tensor shapes/dtypes, fused BlockScaleDequantize+Matmul.
4. **MoE grouped matmul**: Token/expert routing counts, empty/zero-token experts, ragged group offsets.
5. **Oracles**: CPU reference parity (`Compare.hpp`), guard bytes (`DeviceBuffer.hpp`), force every runtime-discovered engine in turn, clean decline before execute on unsupported configs, `DeviceHealth` + `ProbeTally`, cold vs. warm cache.
