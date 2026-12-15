# Multiple D GEMM with CK Tile

This example demonstrates GEMM with multiple D tensors (multi-output GEMM) using the CK Tile programming model. This is useful for fused operations where the GEMM output is combined with multiple side inputs (e.g., bias, residual, or other elementwise sources).

---

## Algorithm and Math

Given:
- $A$: $[M, K]$
- $B$: $[K, N]$
- $D_0, D_1, ..., D_n$: $[M, N]$ (multiple side inputs)
- $E$: $[M, N]$ (output)

The operation:
$$
E = f(A \times B, D_0, D_1, ..., D_n)
$$
where $f$ is a fused elementwise function (e.g., add, multiply, activation).

- **Tilewise Multi-D GEMM**: Each thread block processes a tile of $E$, loading corresponding tiles from $A$, $B$, and all $D_i$, performing blockwise GEMM and fused elementwise operations.

---

## Tile Programming Model

- **Tiles**: Each thread block processes a tile of $E$.
- **Pipeline**: Modular, supports different memory/computation pipelines and multi-D fusion.

---

## Features

- **Multiple D Inputs**: Supports arbitrary number of side inputs for fusion.
- **Flexible Layouts**: Supports row/column-major and custom strides for all tensors.
- **SplitK**: Supports K-batching for large K dimensions.
- **Validation**: GPU validation and benchmarking options.

---

## Build & Run

```
#in the root of ck_tile
mkdir build && cd build
#you can replace < arch> with the appropriate architecture(for example gfx90a or gfx942) or \
    leave it blank
../script/cmake-ck-dev.sh  ../ <arch>
#The basic pipeline method on the gemm calculation
make tile_example_gemm_multi_d_fp16 -j
```
This will result in an executable `build/bin/tile_example_gemm_multi_d_fp16`

### BF16 GEMM with column bias and ReLU (gfx942, gfx950)

[`gemm_bias_relu.hpp`](gemm_bias_relu.hpp) computes
`Y[m,n] = BF16_RNE(max(0, dot(X[m,:], W[n,:]) + bias[n]))` in one kernel.
All buffers are contiguous BF16. By default the column-major view of `W` needs
no transpose or packing. Pass the `N`-element bias as the only row-major D with stride zero.

The default CShuffle applies D after converting the accumulator to the shuffle
type, normally the output type. `CShuffleEpilogue<Problem, CShuffleRowBroadcast>`
instead loads each lane's bias columns once and broadcasts them across its rows.
The composed `Add` and `Relu` operate on FP32 registers. Only then does the
shuffle convert to BF16. The example and test targets select round-to-nearest-even
(`CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT=CK_TILE_FLOAT_TO_BFLOAT16_STANDARD`).
Use `k_batch=1`; split-K and additional scales are unsupported.

From a configured CK build directory:

```sh
cmake --build . --target tile_example_gemm_bias_relu test_gemm_bias_relu_bf16
./bin/test_gemm_bias_relu_bf16
./bin/tile_example_gemm_bias_relu -m=1152 -n=12288 -k=256
./bin/tile_example_gemm_bias_relu -m=131 -n=264 -k=136
# gfx950 only: pack W once, then reuse it for all warmups and timed launches
./bin/tile_example_gemm_bias_relu -m=1152 -n=12288 -k=256 --prepack-w
```

The example checks every output bit against a host FP32 reference. Use `-v=0`
to skip validation. With raw W (`-prepack_w=0`), partial tiles are supported;
`N` and `K` must be multiples of eight for vectorized memory access.

`--prepack-w` (alias `-prepack_w=1`) selects the double-buffered weight
preshuffle V2 pipeline. It requires gfx950, positive `M`, `N`, `K` divisible
by 64, 128, 64 respectively, and buffers smaller than 2 GiB. Unsupported
requests fail before packing; the example never treats packed W as raw.
Both paths use the same FP32 bias and ReLU epilogue. GEMM timing excludes
allocation, transfers and the one-time host shuffle, which is reported separately.

For reuse across inputs, view contiguous `W[N,K]` as `B[K,N]` with strides
`{1,K}`. Apply `ck_tile::shuffle_b_v0<gemm_bias_relu::WeightLayout>(B)` once
and upload the result. In the packed buffer `W[j,p]` is indexed as
`[j/16, p/8, j%16, p%8]` in a contiguous `[N/16,K/8,16,8]` tensor.
Pass that device pointer to `gemm_bias_relu::run<gemm_bias_relu::PackedKernel>`
for each new X. Repack when W changes. If W changes frequently, compare the
total cost with the default raw path.

### Arguments

```
args:
          -m    m dimension (default:3840)
          -n    n dimension (default:4096)
          -k    k dimension (default:4096)
   -a_layout    A tensor data layout - Row by default (default:R)
   -b_layout    B tensor data layout - Col by default (default:C)
  -ds_layout    Ds tensor data layout - Row by default (default:R)
   -e_layout    E tensor data layout - Row by default (default:R)
   -stride_a    Tensor A stride (default:0)
   -stride_b    Tensor B stride (default:0)
  -stride_ds    Tensor Ds stride (default:0)
   -stride_e    Tensor E stride (default:0)
          -v    0. No validation, 1. Validation on GPU (default:1)
     -warmup    number of iterations before benchmark the kernel (default:50)
     -repeat    number of iterations to benchmark the kernel (default:100)
     -kbatch    kbatch for SplitK (default:1)
       -json    0: No Json, 1: Dump Results in Json format (default:0)
   -jsonfile    json file name to dump results (default:cktile_gemm_multi_d_fp16.json)
```

---

## Source Structure

- **Kernel**: [`gemm_multi_d_fp16.hpp`](gemm_multi_d_fp16.hpp) (tile-programming kernel template)
- **Executable**: [`gemm_multi_d_fp16.cpp`](gemm_multi_d_fp16.cpp)
- **Utils**: [`utils.hpp`](utils.hpp)
- **Build**: `CMakeLists.txt`, `run_gemm_multi_d_fp16_example.inc`

---

## Related CK Tile Examples

- [03_gemm](../03_gemm/README.md): Single GEMM with tiles
- [16_batched_gemm](../16_batched_gemm/README.md): Batched GEMM with tiles
- [17_grouped_gemm](../17_grouped_gemm/README.md): Grouped GEMM with tiles

For distribution, see [`include/ck_tile/tile_engine/`](../../../include/ck_tile/tile_engine/) and [`include/ck_tile/tile_program/tile_distribution/`](../../../include/ck_tile/tile_program/tile_distribution/).

---
[Back to CK Tile Examples](../README.md)
