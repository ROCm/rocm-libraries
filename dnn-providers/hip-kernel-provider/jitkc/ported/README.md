# Ported kernels

This directory is a temporary kernel tree: every kernel brought into jitkc from another project, grouped by
origin (today `hipdnn/`). They stay here until the production set is decided. Each keeps the original's kernel
symbol, argument list and launch geometry, so the original's host code can launch it, and is compared with the
original's output or code object. Some are used by hipDNN engines.

None of them stays here. Each kernel moves to its family under `../kernels/`, with clean tests and an independent
reference, or is removed.

| Directory | Holds |
|---|---|
| `hipdnn/` | Ports of the hip kernel provider's HIP convolution kernels (`dnn-providers/hip-kernel-provider`, kernel ingestor descriptors `conv/igemm` and `conv/depthwise_valu`): `conv_fwd_igemm_wmma/` (CONV_IGEMM_FWD, k1ConvMma on the wmma11 atoms) and `conv_fwd_dw_rowtile/` (CONV_DEPTHWISE_VALU_FWD, v7_rowtile_core_nhwc); `tests/`, their tests and the benchmark against the HIP originals (`tests/bench/`, `tools/conv_hip_baseline.sh`) |

Like `../kernels/`, this tree is its own CMake project on the jitkc package interface. The jitkc build
adds it with its tests; its tests carry the label `ported`. Resource budgets and determinism cover the `hipdnn/`
ports.
