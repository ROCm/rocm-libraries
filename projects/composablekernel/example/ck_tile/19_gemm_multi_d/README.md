# Multiple D GEMM with CK Tile

This example demonstrates GEMM with multiple D tensors (multi-output GEMM) using the CK Tile programming model. This is useful for fused operations where the GEMM output is combined with multiple side inputs (e.g., bias, residual, or other elementwise sources).

For BF16 GEMM with column bias and ReLU, choose the example for your device:

| Device | Executable | Raw weight path | Guide |
|---|---|---|---|
| gfx942 / gfx950 | `tile_example_gemm_bias_relu` | Wave64 MFMA, CompV3, CShuffle | [Fusion and optional gfx950 prepacking](#bf16-gemm-with-column-bias-and-relu-gfx942-gfx950) |
| gfx1250 | `tile_example_gemm_bias_relu_gfx1250` | Wave32 WMMA, two LDS slots, TDM | [Follow a tile from input to output](README_gfx1250.md) |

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

### BF16 GEMM with column bias and ReLU (gfx942, gfx950)

[`gemm_bias_relu.hpp`](gemm_bias_relu.hpp) runs a GEMM, a per-column bias add and a ReLU in one
kernel launch:

`Y[m,n] = bf16(max(0, acc[m,n] + bias[n]))`, with `acc[m,n]` the FP32 accumulation of `X[m,:] . W[n,:]`

`X[M,K]`, `W[N,K]`, `bias[N]` and `Y[M,N]` are contiguous BF16 buffers. By default `W` is read as
it is; on gfx950 `--prepack-w` packs it once on the host (see "Optional: packed W on gfx950"). The
bias add and the ReLU run in the epilogue; one policy argument of `CShuffleEpilogue`
([`cshuffle_epilogue.hpp`](../../../include/ck_tile/ops/epilogue/cshuffle_epilogue.hpp)) makes them
run on the FP32 accumulators, before the LDS shuffle:

```cpp
// Inside BiasReluPolicy<Gfx9>:
using Epilogue = CShuffleEpilogue<Problem<Shape, Traits>, CShuffleRowBroadcast>;
```

`gemm_bias_relu::Kernel` instantiates `BiasReluKernel<Gfx9>` for raw W. The optional
`PackedKernel` pairs the same epilogue policy with a weight preshuffle pipeline.

| Per 128 x 128 output tile (one workgroup) | `CShuffleEpilogue<Problem>` | `CShuffleEpilogue<Problem, CShuffleRowBroadcast>` |
|---|---|---|
| Bias and ReLU applied | after the LDS shuffle, on BF16 values | before it, on the FP32 accumulators |
| Bias (D) element loads (not DRAM bytes) | 16,384 | 512 |
| FP32 -> BF16 roundings per output | 2 | 1 |

Both columns are a single launch. The counts are derived from the source for the default raw-W
kernel: tile 128 x 128 x 64, 2 x 2 waves (wave64, 256 threads), 32 x 32 x 16 warp tile. The figures
below show this kernel. The policy is opt-in; `CShuffleEpilogue<Problem>` keeps its existing path.

#### How it works

##### 1. Three ops, one launch

**[FIGURE 1: gemm_bias_relu_three_vs_one.svg]**
<!-- alt text: GEMM, bias add and ReLU as separate kernels take 3 launches, 3 M x N writes and 2 roundings per output; the fused launch takes 1 of each -->

Run as separate BF16 kernels, the GEMM rounds its accumulators and writes `C`, a bias-add kernel
reads `C`, rounds again and writes `C + bias`, and a ReLU kernel reads it and writes `Y`. The fused
launch adds `bias[n]` and applies `max(0, .)` to the accumulators in registers, so only `Y` goes to
global memory. The separate-kernel path is a model; this example does not build or time one.

##### 2. What fusing removes

**[FIGURE 2: gemm_bias_relu_traffic.svg]**
<!-- alt text: Logical bytes per call at the default shape: fused 35.22 MB against 91.84 MB and 148.46 MB for the same ops as 2 or 3 separate kernels -->

Each extra launch adds an M x N intermediate that is written and read back: 2 x 28.31 MB at the
default shape (M = 1,152, N = 12,288, K = 256). These are logical bytes from the shapes
(1 MB = 10^6 B), not measured traffic.

##### 3. Operands: raw W read in place, bias as one stride-0 row

**[FIGURE 3: gemm_bias_relu_operands.svg]**
<!-- alt text: With raw W (the default), X, W, bias and Y are passed as they are: row-major W[N,K] is read in place as column-major B[K,N], and the bias is a D tensor with row stride 0 -->

By default, row-major `W[N,K]` holds the same bytes as the column-major `B[K,N]` the kernel reads
(`stride_B = K`), so no transpose or packing pass runs. The bias is the only D tensor, with row
stride 0, so its N elements stand for the whole M x N view; with this policy `IsSupportedArgument`
rejects any other D stride.

##### 4. Epilogue: bias and ReLU before the shuffle

**[FIGURE 4: gemm_bias_relu_epilogue.svg]**
<!-- alt text: Without the policy: round, shuffle, load a 128 x 128 D tile, add on BF16 and round again; row broadcast: load 2 bias values per lane, add and ReLU on FP32, round once -->

Without the policy, `CShuffleEpilogue<Problem>` converts the accumulators to the shuffle type (by
default the output type, here BF16), shuffles them through LDS, loads a full D tile and applies the
element-wise functor to BF16 values: `Add` converts both operands to FP32, adds and rounds a second
time. `CShuffleRowBroadcast` loads the bias first, runs the functor (here
`Compose<Add, Relu, true>`) on the FP32 accumulators and rounds once on the way into LDS. The
shuffle and the stores of `Y` are the same in both.

##### 5. Row broadcast: 2 bias values per lane

**[FIGURE 5: gemm_bias_relu_row_broadcast.svg]**
<!-- alt text: Lane 0 of wave 0 owns 32 rows of columns 0 and 64, so it loads 2 bias values for 64 accumulators: 512 element loads per workgroup against 16,384 -->

`detail::load_row_broadcast_d`
([`row_broadcast.hpp`](../../../include/ck_tile/ops/epilogue/row_broadcast.hpp)) reduces the
accumulator distribution over M, so each lane loads only the columns it owns: in the raw-W kernel
2 bias values for 64 accumulators (32 rows of 2 columns). The helper was moved out of the TDM
multi-D epilogue, which now calls it.

##### 6. One BF16 rounding instead of two

**[FIGURE 6: gemm_bias_relu_rounding.svg]**
<!-- alt text: On BF16 number lines, one rounding gives the exact 258 and 2^-9, while two roundings give 256 and 0 -->

Rounding the accumulator before the bias is added can miss a result that BF16 holds exactly. With
`acc = 257` and `bias = 1` the sum 258 is a BF16 value, but 257 rounds to 256 and `256 + 1` rounds
to 256 again. With `acc = 1 + 2^-9` and `bias = -1` the output `2^-9` becomes 0. The two results can
differ only when `acc` is not itself a BF16 value (for an integer `acc`, `|acc| >= 257`). The unit
test contains the second case, so a two-rounding epilogue would fail its bit-exact check.

The example and test targets select round to nearest even
(`CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT=CK_TILE_FLOAT_TO_BFLOAT16_STANDARD`). Without that definition the
macro defaults to `CK_TILE_FLOAT_TO_BFLOAT16_TRUNCATE`, which `float_to_bf16` ignores in some builds
that target gfx950 or gfx12; where truncation applies, the bit-exact checks would fail.

#### Optional: packed W on gfx950

`--prepack-w` (alias `-prepack_w=1`) selects `PackedKernel`, which uses the double-buffered weight
preshuffle V2 pipeline (`WeightPreshufflePipelineAGmemBGmemCRegV2`, tile 64 x 128 x 64) with the same
`CShuffleRowBroadcast` epilogue. It requires gfx950, positive `M`, `N`, `K` divisible by 64, 128, 64
respectively, and buffers smaller than 2 GiB. Unsupported requests fail before packing; the example
never treats packed W as raw.

To reuse one packed weight across inputs:

1. View contiguous `W[N,K]` as `B[K,N]` with strides `{1,K}`.
2. Apply `ck_tile::shuffle_b_v0<gemm_bias_relu::WeightLayout>(B)` once and upload the result. In the
   packed buffer `W[j,p]` is indexed as `[j/16, p/8, j%16, p%8]` in a contiguous `[N/16, K/8, 16, 8]`
   tensor.
3. Pass that device pointer to `gemm_bias_relu::run<gemm_bias_relu::PackedKernel>` for each new `X`.

Repack when `W` changes. If `W` changes frequently, compare the total cost with the default raw
path.

#### Build and run

From a CK build directory configured for gfx942 or gfx950 (the test also needs `BUILD_TESTING`,
and `bf16` in `DTYPES` if `DTYPES` is set):

```sh
cmake --build . --target tile_example_gemm_bias_relu test_gemm_bias_relu_bf16
./bin/test_gemm_bias_relu_bf16
./bin/tile_example_gemm_bias_relu -m=1152 -n=12288 -k=256   # default shape
./bin/tile_example_gemm_bias_relu -m=131 -n=264 -k=136      # partial tiles in M, N and K
# gfx950 only: pack W once, then reuse it for all warmups and timed launches
./bin/tile_example_gemm_bias_relu -m=1152 -n=12288 -k=256 --prepack-w
```

The example fills `X` and `W` with integers in [-5, 5] and the bias with multiples of 0.25, so the
FP32 sums are exact in any order for K <= 167,768. It compares every output bit with a host FP32
GEMM followed by the same bias add, ReLU and rounding, and prints the mean time of `-repeat` launches
(default 50, after `-warmup` 5) and TFLOP/s. `-v=0` skips the host check; timing is unchanged. GEMM
timing excludes allocation, transfers and the one-time host shuffle, which is reported separately.

The test checks a single tile (2 x 8 x 64), partial tiles (131 x 264 x 136), rounding ties, and
that a non-zero D stride is rejected. On gfx950 it also runs the packed kernel (128 x 256 x 256):
it checks the packed layout, reuses one packed buffer for two inputs, and checks cancellation and
both rounding-tie directions. It also checks that unsupported packed shapes are rejected.

#### Limits

| Limit | Where it is checked |
|---|---|
| Raw W (`-prepack_w=0`, the default): `N` and `K` are multiples of 8 (16-byte vectors of BF16); `M` is any positive size | `IsSupportedArgument`; positive sizes in `gemm_bias_relu::is_supported` |
| Packed W: gfx950; `M`, `N`, `K` are multiples of 64, 128, 64 | `gemm_bias_relu::is_supported` |
| `k_batch = 1`: with split-K each split would add the bias and clamp a partial sum | `IsSupportedArgument` |
| Exactly one D, row-major, with row stride 0; row-major `Y` | `static_assert`; the stride in `IsSupportedArgument` |
| No epilogue scales (`scale_m`, `scale_n`) | `static_assert` when both are passed |
| `X`, `W` and `Y` are each smaller than 2 GiB (fewer than 2^30 BF16 elements) | `IsSupportedArgument` |
| MFMA example and test: gfx942 and gfx950 only | CMake filters their targets to gfx942/gfx950; gfx1250 has [separate targets](README_gfx1250.md) |

`gemm_bias_relu::run` throws `std::invalid_argument` for any rejected argument set.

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
