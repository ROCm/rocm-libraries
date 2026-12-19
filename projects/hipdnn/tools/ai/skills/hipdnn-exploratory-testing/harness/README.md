<!-- Copyright (c) Advanced Micro Devices, Inc., or its affiliates. -->
<!-- SPDX-License-Identifier: MIT -->

# Harness

Standalone CMake projects that consume an installed hipDNN through `find_package` only, like an
external user. `common/` holds the helpers and the two runner-facing scripts, `_TEMPLATE/` is the
lane copy source, `SMOKE/` proves an install is consumable, `issues/TEMPLATE.md` is the draft layout.

A run holds a copy of `common/` as `<run-dir>/harness-common/` beside the lanes in
`<run-dir>/lanes/<lane>/`. All paths come from arguments; nothing is installed or fetched.

In the commands below, `lane-dir` is a lane project, `install-prefix` the hipDNN install, `build-dir` the build output, `sha` the pinned head commit and `pattern` a test-name pattern.

```bash
harness-common/build-lane.sh <lane-dir> <install-prefix> <build-dir>
harness-common/run-tests.sh <build-dir> <out-dir> --install <install-prefix> --arch gfx942 \
    --variant default --head <sha> [--filter <lane>/<pattern>]... [--env K=V]... [--timeout S]
```

`build-lane.sh` writes `<build-dir>/<lane-id>/`: a CMake lane is built against the install (ROCm
clang; `CMAKE_PREFIX_PATH`, `CXXFLAGS` and `LDFLAGS` are read from the environment, so extra
prefixes such as one holding GTest and sanitizer flags need no change here), a Python-only lane has
its `*.py` files staged. `run-tests.sh` runs each test as one process with fresh cache directories
and appends `<lane>/<name>` rows to `<out-dir>/outcomes.tsv` (format in `../report.md`).

| Header (`common/include/harness/`) | Provides |
|---|---|
| `DeviceBuffer.hpp` | `DeviceBuffer` RAII, `fromHost`, `toHost`, `zero`; `HARNESS_HIP_CHECK` |
| `DeviceHealth.hpp` | `deviceHealthy()`: false once a device fault has poisoned the process; checked after each config of a sweep |
| `Fill.hpp` | deterministic `randomFloats`, `iotaFloats`, `fillRandom` |
| `Compare.hpp` | `Dtype`, `defaultTolerance`, `compare`, `allClose` (gtest `AssertionResult`) |
| `Handle.hpp` | `makeHandle()`, `good(Error)` |
| `ProbeTally.hpp` | `ProbeTally`, `HARNESS_REPORT_PROBE_TALLY(tally)`: counts a probe's configs (executed, declined, no engine, not run after a fault), prints one summary line and skips when none executed |
| `Skip.hpp` | `HARNESS_SKIP_IF_NO_DEVICE()`; a device arch sets `HARNESS_REQUIRE_DEVICE=1` so it fails instead |

The CPU reference is `hipdnn_test_sdk` (`CpuFpReference*.hpp`), linked by `harness_add_test`; see
`SMOKE/SmokeConvTest.cpp` for conv fprop. A draft test is one gtest suite `Issue_<lane>_<nn>_<slug>` or
one pytest function `test_Issue_<lane>_<nn>_<slug>`, built or staged from `drafts/`, asserting the
correct behavior; device tests carry a `Device` prefix.
