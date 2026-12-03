# HostNumerics

HostNumerics is a shared CPU-only component for generating test inputs,
computing numerical reference results, and comparing them with observed results.
It builds and tests independently of HIP, GPU toolchains, and GPU hardware.

## Current scope

The component is being introduced incrementally. The endpoint is demonstrated in
[prototype PR #10553](https://github.com/ROCm/rocm-libraries/pull/10553).

The goal is to share CPU numerical work across hipBLASLt, TensileLite,
rocRoller's GEMM paths, and other components. Products own GPU execution,
tolerance selection, and reporting. See the
[migration plan](docs/migration.md) for the intended architecture and landing
stages.

## Documentation

- [Build, test, and package integration](docs/build_and_test.md).
- [Error handling](docs/error_handling.md).
- [Scalar metadata and dispatch](include/roc/hostnumerics/scalar_type.hpp).
- [Scalar storage](include/roc/hostnumerics/scalar_storage.hpp), which encodes
  and decodes elements of every scalar type, including FP16, BF16, FP8, FP6,
  FP4 and scales.
- [Core tests and compiled usage example](tests/core_test.cpp).
- [Permutations](include/roc/hostnumerics/permutation.hpp), which order
  axes from slowest to fastest, and the Python `Permutation` docstrings.
- [Logical tensor shapes](include/roc/hostnumerics/shape.hpp), including
  ordered coordinate traversal, and the Python `Shape` docstrings.
- [Index orders](include/roc/hostnumerics/index_order.hpp), which pass either
  `LastDimensionFastest` or an explicit `Permutation` to code that learns the
  rank later, with a tutorial in the [core tests](tests/core_test.cpp).
- [Index ranges](include/roc/hostnumerics/index_range.hpp), which select
  strided flat indices, and the Python `IndexRange` docstrings.
- [Sampling](include/roc/hostnumerics/sampling.hpp), which chooses the flat
  indices that reference validation checks.
- [Tensor layouts](include/roc/hostnumerics/layout.hpp), which map coordinates
  to element offsets, and the Python `Layout` docstrings.
- [Physical layouts](include/roc/hostnumerics/reshape_permutation.hpp), described by tiling or by padding,
  reshaping, and permuting factors, with a [compiled tutorial](tests/reshape_permutation_test.cpp).
- [AMD GPU MX scale layouts](include/roc/hostnumerics/amd_gpu_layout/mx.hpp),
  which copy scales into the physical storage orders that AMD GPU kernels
  read, with tutorials in the [MX scale layout tests](tests/amd_gpu_mx_layout_test.cpp).

## Contributing

For HostNumerics PRs that have no effect on other components, add the `ci:skip`
and `project: none` labels. Standalone HostNumerics CI still runs. See the
[migration plan](docs/migration.md) for guidance on implementation and consumer
changes.
