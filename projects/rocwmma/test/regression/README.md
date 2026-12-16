# gfx1251 WMMA validation

The `WmmaGfx1251` cases in `rocwmma_regression_tests` check `load_matrix_sync`, `mma_sync`, and
`store_matrix_sync` against a CPU reference on gfx1251, including zero padding
for FP64 fragments with K=1 and K=2. Compile-time assertions check the GEMM dispatch predicates,
including FP32 on gfx1250 and gfx1251, rejection of FP64 on gfx1250, and
unsupported tile and wave sizes.

The `regression_tests` CTest entry includes all six device cases.
The `regression_gfx1251_wmma` entry runs the same cases in a separate process so
an abort in another regression cannot prevent them from running. Both entries
are registered in the build tree and the installed `rocwmma`, `rocwmma/smoke`,
and `rocwmma/regression` test directories. They carry `quick`, `ffm-quick`, and
`ffm-full` labels in the installed trees. The regression runner uses ordinary
GoogleTest filters and does not use emulation modes.

Build with a HIP compiler that supports gfx1251:

```sh
cmake -S projects/rocwmma -B build-gfx1251 \
  -DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc \
  -DGPU_TARGETS=gfx1251 -DCMAKE_BUILD_TYPE=Release \
  -DROCWMMA_BUILD_TESTS=ON -DROCWMMA_BUILD_SAMPLES=OFF \
  -DROCWMMA_BUILD_REGRESSION_TESTS=ON \
  -DROCWMMA_VALIDATE_WITH_ROCBLAS=OFF
cmake --build build-gfx1251 --target rocwmma_regression_tests -j4
```

Run on a gfx1251 device with a compatible runtime. For simulator runs, first
configure the runtime using the setup instructions supplied with the simulator
package, then run the same test command:

```sh
ctest --test-dir build-gfx1251 -R '^regression_gfx1251_wmma$' --output-on-failure
```

Device tests skip on other GPUs. The dispatch assertions are checked when the
regression source compiles and do not require a GPU. To run all regressions:

```sh
ctest --test-dir build-gfx1251 -R '^regression_tests$' --output-on-failure
```

The CPU reference avoids requiring a gfx1251 rocBLAS kernel library.
The existing GEMM suite can additionally exercise the restored runtime
architecture dispatch:

```sh
cmake --build build-gfx1251 --target gemm_PGR0_LB0_MP0_SB_NC-validate -j4
build-gfx1251/test/gemm/gemm_PGR0_LB0_MP0_SB_NC-validate --emulation smoke
```

# Large leading dimensions

The `LargeLdm` cases (ROCM-36468) load and store int8 tiles whose element
offsets reach 2^32 or more, which needs up to about 4.5 GB of device memory per
case. Each case skips if the device does not have enough free memory.

To keep them out of the quick test tiers, `regression_tests` excludes them with
`--gtest_filter=-*LargeLdm.*`, and the `regression_large_ldm` CTest entry runs
them. That entry is registered in the build tree and in the installed `rocwmma`
test directory only, so it carries the `standard`, `comprehensive` and `full`
labels, but not `quick` or `ffm-quick`. To run the cases directly:

```sh
ctest --test-dir build -R '^regression_large_ldm$' --output-on-failure
build/test/regression/rocwmma_regression_tests --gtest_filter='*LargeLdm.*'
```
