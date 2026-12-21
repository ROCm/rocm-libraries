# Fused BF16 GEMM, column bias and ReLU on gfx1250

The [gfx1250 example](gemm_bias_relu_gfx1250.cpp) computes a linear layer and its activation in
one GPU launch. For output row `i` and column `j`:

```text
acc     = sum over p of X[i,p] * W[j,p]        FP32 accumulation
Y[i,j]  = round_bf16(max(0, acc + bias[j]))    one rounding, ties to even
```

A separate bias kernel would have to read the GEMM result back from memory. Here the epilogue
(the last part of the GEMM) adds the bias and applies ReLU while the sum is still in registers.
Only the final BF16 result goes to the output buffer.

## Build and check the example

From `projects/composablekernel`, with a ROCm compiler that supports gfx1250:

```sh
cmake --preset dev-minimal -G Ninja -B build-gfx1250 \
  -DGPU_TARGETS=gfx1250 -DCMAKE_HIP_ARCHITECTURES=gfx1250 \
  -DBUILD_CK_EXAMPLES=ON -DBUILD_TESTING=ON -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm
cmake --build build-gfx1250 --target \
  tile_example_gemm_bias_relu_gfx1250 test_gemm_bias_relu_bf16_gfx1250
ctest --test-dir build-gfx1250 -R '^test_gemm_bias_relu_bf16_gfx1250$' \
  --output-on-failure --no-tests=error

exe=./build-gfx1250/bin/tile_example_gemm_bias_relu_gfx1250
"$exe" -m=1152 -n=12288 -k=256 -v=1
"$exe" -m=131 -n=264 -k=136 -v=1     # partial tiles on all three axes
```

Expect `All BF16 output bits match` after each run. The [driver](gemm_bias_relu_example.hpp)
checks every element against a host GEMM followed by FP32 bias and ReLU. If you set `DTYPES`,
include `bf16` to build the test. Use a separate build directory for gfx942 or gfx950.

## Follow one output tile

### 1. Read the operands in place

All four buffers contain contiguous BF16 values. A row of W holds all the weights for one output
column. The GEMM reads those bytes as a column of B, so no transpose kernel or host packing is needed.

| Buffer | Logical view | Offset in BF16 elements |
|---|---|---|
| X | A, row-major M × K | `i*K + p` |
| W | B, column-major K × N | `j*K + p` |
| bias | D0, one row of N values | `j` for every row |
| Y | E, row-major M × N | `i*N + j` |

The [argument builder](gemm_bias_relu.hpp) passes zero as D0's row stride. Bit 0 of the
[TDM epilogue](../../../include/ck_tile/ops/epilogue/tdm_multi_d_epilogue.hpp) broadcast mask
tells the kernel to reuse those column values across rows. It never allocates an M × N bias matrix.

### 2. Assign the work to four waves

A workgroup owns a 128 × 128 output tile. The 2 × 2 wave grid uses 4 × 32 = 128 threads.
Each wave computes part of the tile with 16 × 16 × 32 wave matrix multiply-accumulate (WMMA)
operations. The block advances 64 elements along K at a time, or two WMMA reduction steps.

At the default shape the grid has `1152 / 128 = 9` rows of workgroups and `12288 / 128 = 96`
columns: 864 output tiles. Each workgroup processes `256 / 64 = 4` K steps. No split-K reduction
is needed, so each output gets its bias exactly once.

### 3. Load the next K step while computing the current one

The Tensor Data Mover (TDM) transfers tiles from global memory into the workgroup's local data
share (LDS). Wave 0 issues the X transfer and wave 1 issues the W transfer. All four waves
participate in the matrix multiplication.

![The two LDS slots alternate between a TDM fill and a read across four K steps. The FP32 result then enters the fused epilogue.](gemm_bias_relu_pipeline.svg)

The [run-ahead policy](../../../include/ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_comp_tdm_run_ahead_policy.hpp)
takes two parameters: `<2, 1>` reserves **two slots** and issues transfers **one K step ahead**.
In the diagram K0 covers indices 0–63, K1 covers 64–127, and so on. At step 1 the waves read
K1 from slot 1, so the pipeline can refill slot 0 with K2.
The [handoff](../../../include/ck_tile/ops/gemm/pipeline/gemm_pipeline_ag_bg_cr_comp_tdm_run_ahead.hpp)
waits for the incoming transfer and synchronizes LDS reads before reusing a slot.

Each step needs `(128*64 + 64*128) * 2 = 32 KiB` of input data. Two slots use 64 KiB of
payload versus 128 KiB for the default four slots, before LDS layout padding. The tradeoff is
less room to hide a long transfer. These are storage calculations, not a predicted speedup.

### 4. Apply bias and ReLU before rounding

Consider a small corner of the FP32 accumulator tile. The same three bias values are used twice:

```text
      accumulator                 bias              after ReLU and BF16 rounding
  [ 1 + 2^-9   -3    257 ]    + [ -1   2   1 ]  →   [ 2^-9   0   258 ]
  [   -2        4     -5 ]    + [ -1   2   1 ]  →   [  0     6     0 ]
```

Rounding `1 + 2^-9` to BF16 before subtracting 1 would give zero. Rounding `257` before
adding 1 would give 256 after the second rounding. The [store adapter](gemm_bias_relu_gfx1250.hpp)
keeps the add and ReLU in FP32 and converts only the final value. After the last K step the
epilogue reuses LDS to stage Y for the TDM store.

## How the compiler selects the kernel

The [CMake targets](CMakeLists.txt) have separate entry points. Each names an architecture
tag for the same `run_example<Arch>` driver. The compiler fills in the types below; no device-side
architecture branch runs in the K loop.

| Raw W | [`BiasReluPolicy<Gfx9>`](gemm_bias_relu.hpp) | [`BiasReluPolicy<Gfx1250>`](gemm_bias_relu_gfx1250.hpp) |
|---|---|---|
| Target | gfx942 / gfx950 | gfx1250 |
| Wave and matrix tile | Wave64, MFMA 32 × 32 × 16 | Wave32, WMMA 16 × 16 × 32 |
| Main loop | CompV3 | TDM run-ahead `<2, 1>` |
| Edges | Padded views | TDM clips to the actual extents |
| Epilogue | CShuffle with row broadcast | TDM multi-D with D0 broadcast |

Both instantiate `GemmKernelMultiD` with the same tile partitioner and share the argument
builder, FP32 `AddRelu`, launch helper and host reference. The optional
[gfx950 packed-weight path](README.md#optional-packed-w-on-gfx950) has its own layout and pipeline.

## Limits and validation

- Use positive M, N and K. The example requires N and K to be multiples of 8 and each matrix
  buffer to be smaller than 2 GiB. Full tiles are optional: at K = 136 the last step reads only
  eight valid elements per row. TDM clips the rest against the original tensor extents.
- Use raw W, one bias vector with row stride zero, and `k_batch = 1`. The gfx1250 driver rejects
  `--prepack-w` before allocating buffers.
- The [device tests](../../../test/ck_tile/gemm_multi_d/test_gemm_bias_relu_bf16_gfx1250_wmma.cpp)
  check short K, full and partial tiles, a grid spanning one full 9-row partitioner group,
  rounding ties, cancellation, ReLU, the guard region after Y, and rejected arguments. The
  example uses small integer inputs and quarter-step biases for exact comparisons at the
  demonstrated sizes.

## Check the launch with rocprofv3

```sh
rocprofv3 --kernel-trace -d trace -o fused -f csv -- "$exe" -warmup=5 -repeat=14 -v=1
```

Look for `GemmKernelMultiD` with `GemmPipelineAgBgCrCompTDMRunAhead` in the kernel trace.
Five warmups and fourteen timed iterations give 19 fused dispatches. Each iteration needs just
one GPU kernel. For timing, run without the profiler and compare the same shapes, compiler flags,
warmup and repeat counts. The driver times the entire fused launch, excluding transfers and
host verification. Its TFLOP/s calculation counts the GEMM work only (`2*M*N*K` FLOPs).
