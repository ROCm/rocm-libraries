# GEMM with CK Tile

This example demonstrates matrix multiplication (GEMM) using the CK Tile programming model, focusing on tile-based parallelism and modular kernel design.

---

## Algorithm and Math

GEMM computes:
$$
C = A \times B
$$
where $A$ is $[M, K]$, $B$ is $[N, K]$, and $C$ is $[M, N]$.

- **BlockTile GEMM**: Each Block Tile computes a tile of $C$ by loading tiles of $A$ and $B$, performing blockwise matrix multiply-accumulation, and writing results back with the epilogue.

---

## Tile Programming Model

- **Configuration**: The Configuration of how the kernel going to be initialized with Block Tile Dimension, Warps Layout, Warp Tile Dimension, and other improvements.
- **Block Tile**: Each block tile allocates in the compute unit of AMD GPU grabbing the .
- **Pipeline**: Modular design allows swapping different memory/computation pipelines (e.g., basic, memory-bound, compute).
- **Block GEMM**: Block Level implementation on how to coordinate the warps iteration and memory layout in block tile.
- **Warp GEMM**: Each Warp's GEMM Calculation
- **Epilogue**: Transferring the Accumulated result from register to global memory.

---

## Features

- **Flexible Layouts**: Supports row/column-major and custom strides for $A$, $B$, $C$.
- **Split K**: Split the Block Tile also on K Dimension and add it back after the matrix multiply-accumulation. Have a higher performance when M and N is small and K is large.
- **Preshuffled GEMM**: In inference task, shuffle the GEMM of B (weight) matrix in the warp layout and bypass the shared memory to do the GEMM calculation. Best performance solution for GEMM.
- **Precision**: Supports fp16, bf16, fp8, bf8, int4 (for B Matrix).
- **Validation**: CPU/GPU validation and error tolerance options.

---

## Build & Run

```bash
mkdir build && cd build
# you can replace <arch> with the appropriate architecture (for example gfx90a or gfx942) or leave it blank
../script/cmake-ck-dev.sh  ../ <arch>
# The basic pipeline method on the gemm calculation
make tile_example_gemm_basic -j`nproc`
# The memory bound pipeline on the gemm calculation
make tile_example_gemm_universal -j`nproc`
# The weight preshuffle pipeline on the gemm calculation
make tile_example_gemm_weight_preshuffle -j`nproc`
# gfx125 only: weight preshuffle TDM pipeline with data cache prefetch controls
make tile_example_gemm_weight_preshuffle_tdm_data_cache_prefetch -j`nproc`
# gfx125 only: TDM pipelines with data cache prefetch controls (TdmEpilogue)
make tile_example_gemm_tdm_data_cache_prefetch -j`nproc`
# gfx125 only: the same, with C written through LDS one M iteration at a time
# (TdmEpilogueStagedForPipeline) instead of the whole tile
make tile_example_gemm_tdm_data_cache_prefetch_staged -j`nproc`
```
This will result in an executable `build/bin/tile_example_gemm_basic` & `build/bin/tile_example_gemm_universal`

### Fused GEMM + permute (gfx950, gfx1250)

`tile_example_gemm_permute` runs two ops of a model layer at the trace shape T=768, B=512, K=384,
D=256, H=8 (M = T*B = 393,216, N = H*D = 2,048):
`C[t*B+b, d*H+h] = A[t,b,:] x W[:,d,h]` (BF16, FP32 accumulation), followed by the pure data
movement `Y[h,b,t,d] = C[t,b,d,h]`. Run as two kernels, the GEMM writes C (about 1.61 GB) to
memory and a second kernel reads it back to write Y (also about 1.61 GB). Fused means both ops
run inside one kernel launch: each C tile is stored from the accumulators straight to its place
in Y, and C never reaches memory.

The example has two fused paths. They take the same inputs (`A[t,b,k]` and the original weight
`W[k,d,h]`, i.e. `[K, N]` row-major with `n = d*H+h`), write the same dense `Y`, and neither
writes an intermediate tensor. Each reorders the 1.5 MiB weight on every call, inside the timed
path.

- **Library kernel** (`gemm_permute.hpp`): a thin user of `ck_tile::GemmEPermuteKernel`
  (`include/ck_tile/ops/gemm/kernel/gemm_e_permute_kernel.hpp`) with a stock pipeline (CompV3 on
  gfx950, TDM run-ahead on gfx1250), `CShuffleEpilogue` and `GemmSpatiallyLocalTilePartitioner`,
  unchanged.
- **A-stationary kernel** (`gemm_permute_astationary.hpp`): a hand-written gfx950 kernel built
  from CK-Tile parts, for this shape; on gfx1250 the kernel of
  `gemm_permute_astationary_gfx1250.hpp`, with the same interface.

Sections 3 to 8 and the figures show the gfx950 configuration; gfx1250 is described at the end of
"Build, run and results".

#### How it works

##### 1. Two kernels against one fused launch

![Two kernels write C to memory and read it back; the fused launch keeps each C tile on chip and stores it permuted into Y](misc/gemm_permute_two_vs_one.svg)

The two-kernel path is a `GemmKernel` that stores the dense C, then an `ElementWiseKernel` that
copies C into Y order. In the fused launch the epilogue does that copy: it writes each tile of
accumulators to its permuted address in Y.

##### 2. What fusing removes

![HBM traffic per call: about 5.13 GB for two kernels against about 1.91 GB fused](misc/gemm_permute_traffic.svg)

The C write and the C read, 3.2 GB together, disappear, and one launch with them. What is left is
reading A once and writing Y once, about 2.7x fewer bytes.

##### 3. Library kernel: the output seen through a 4-D view

![GemmEPermuteKernel splits m and n into two sub-dimensions each, with their own strides, so C is stored straight to Y](misc/gemm_permute_e_view.svg)

`GemmEPermuteDesc {M0, M1, N0, N1, stride_M0, stride_M1, stride_N0}` views E as
`[M0, M1, N0, N1]` with `m = m0*M1 + m1`, `n = n0*N1 + n1` and stride 1 on N1; for the trace
shape `M0=T, M1=B, N0=H, N1=D` with strides `(D, T*D, B*T*D)`. The kernel derives from
`UniversalGemmKernel`; on the device it replaces only `MakeCBlockWindows` (the host side adds the
descriptor and `IsSupportedArgument`), through a small hook in
`universal_gemm_kernel.hpp` that leaves the instructions of existing kernels byte-identical
(checked on gfx950 and gfx1250).
Rows past M are masked, because a row at `m = M` would otherwise fold back into valid E.

##### 4. Library kernel: weight reorder

![With the original weight a tile row lands in Y as eight 64-byte pieces; after the reorder it lands as one 512-byte run](misc/gemm_permute_weight_reorder.svg)

With `W[k,d,h]`, neighbouring GEMM columns belong to different heads, so they land far apart in
Y. `prepermute_weight` writes `Wp[k,h,d] = W[k,d,h]` (1.5 MiB, under 1% of the call), after which the GEMM
computes `C[t*B+b, h*D+d]` and one tile row holds one head with contiguous `d`.

##### 5. Library kernel: where one tile lands in Y

![One 128 x 256 tile is 128 consecutive b at one t and one head; each of its rows is one contiguous 512-byte run of Y](misc/gemm_permute_tile_to_y.svg)

The tile is 128 x 256 x 32 (2 x 2 waves, 32x32x16 MFMA), 3072 x 8 = 24,576 workgroups. The stock
`CShuffleEpilogue` stores each tile row as one 512-byte run with 16-byte stores; consecutive rows
are `T*D` elements apart.

##### 6. A-stationary kernel: A in LDS once, weight into registers

![One workgroup loads its 128 x 384 A tile into LDS once; 4 waves compute 8 output tiles each while the weight streams into the MFMA registers](misc/gemm_permute_astationary.svg)

One workgroup per `(b, 128 rows of t)`, 3072 in all, loads its A tile (96 KiB) into LDS once,
behind the only workgroup barrier, and reuses it for all 2048 columns. The weight is repacked on
every call into the `ck_tile::shuffle_b_permuteN` layout (`repack_weight`, under 1% of the call), stays
in L2 and goes from global memory straight into the MFMA registers, 2 K steps ahead, never
through LDS.

##### 7. A-stationary kernel: direct store

![Each lane owns 4 consecutive d of 4 rows, so a wave writes 128 contiguous bytes per row of Y straight from the accumulators](misc/gemm_permute_direct_store.svg)

With the repacked weight, N-repeat `r` and MFMA column `j` of the 16x16x32 MFMA hold tile column
`4*j + r`, so each lane owns 4 consecutive `d` and stores them as one 8-byte write. The 16 lanes
of a row write 128 contiguous bytes of Y, with no LDS round trip.

##### 8. A-stationary kernel: store under the next tile's MFMAs

![While the MFMAs of tile i run its first 4 K steps, tile i-1 is converted to BF16 and stored, 32 rows per step](misc/gemm_permute_overlap.svg)

Two FP32 accumulator tiles alternate: tile i accumulates in one while tile i-1 is converted and
stored from the other, spread over the first 4 K steps of tile i. The kernel uses 224 VGPR,
224 AGPR and 96 KiB of LDS, one workgroup per compute unit.

#### Effect of each step

![Speedup of the fused kernel over the best two-kernel pair after each optimization step on gfx950, from 0.90x to 2.48x](misc/gemm_permute_step_effect.svg)

The first fused kernel (0.90x) was no faster than the best two-kernel pair; the library kernel
reaches 1.71x (1.72x in the results below) and the A-stationary kernel 2.48x, 2.76x over the
first one. The values come from different sessions, each the median of 11 interleaved samples,
so the ratio is indicative. The weight-preshuffle variant is not in the tree.

#### Build, run and results

```sh
cmake --build . --target tile_example_gemm_permute
./bin/tile_example_gemm_permute               # bit-exact checks at four small shapes (five on gfx1250)
./bin/tile_example_gemm_permute --benchmark   # also check and time the trace shape
```

The driver compares every output bit of both fused paths and of the unfused baselines (two on
gfx950, one on gfx1250) with `reference_gemm_gpu` followed by an independent permute, and checks
guard regions around every output. It runs the paths in both orders, so a stray write into another
path's output cannot be overwritten before the check, and with `--benchmark` checks again after
the timed launches. Inputs are multiples of 0.25 in [-2, 1.75], so FP32 sums are exact in any order. The
benchmark times each path with its weight reorder included on every call, as the median of 11
interleaved, rotated samples of 20 back-to-back launches, against two existing CK-Tile op pairs
launched back to back: the weight-preshuffle `GemmKernel`
(`WeightPreshufflePipelineAGmemBGmemCRegV2`, the fastest existing GEMM op for this shape) or the
CompV3 `GemmKernel` the library kernel builds on, each followed by `ElementWiseKernel` as a
strided copy. It also reports both GEMM ops alone.

![Speedup over the best two-kernel pair on gfx950: A-stationary 2.48x, library 1.72x, CompV3 GEMM + ElementWise 0.90x](misc/gemm_permute_results.svg)

Two runs on MI350X (ROCm 7.1.1, 1000 W power cap); each value is the median of 11 samples, and the
two runs agree to two decimals. Speedup is over the best two-op pair, higher is better:

| Path | Speedup |
|---|---:|
| A-stationary fused | 2.48x |
| Library fused (`GemmEPermuteKernel`) | 1.72x |
| Weight-preshuffle `GemmKernel` + `ElementWiseKernel` | 1.00x |
| CompV3 `GemmKernel` + `ElementWiseKernel` | 0.90x |
| Weight-preshuffle `GemmKernel` alone (writes C, no permute) | 2.18x |
| CompV3 `GemmKernel` alone (writes C, no permute) | 1.73x |

On N(0,1) data instead of the exactly representable test data, the A-stationary speedup is 2.27x
to 2.29x.

![Times relative to the fused kernel: matrix cores alone 0.52, Y write alone 0.50, their serial sum 1.02, HBM byte floor 0.60](misc/gemm_permute_roofline.svg)

The A-stationary kernel runs at about 52% of the capped matrix-core rate and takes 1.66x the HBM
byte floor. Its time is about the serial sum of the matrix-core time (0.52 of it) and the Y write
(0.50): turning the Y stores on lowers the clock by about 17%, so overlapping the two gains
little. Against the kernel's own mainloop (about 0.72 with the stores off) the overlap of step 8
hides part of the Y write, but against the matrix cores alone (0.52) it does not, because the
stores slow the clock.

On gfx1250 (`GPU_TARGETS=gfx1250`) the same driver runs with that architecture's tiles. The library
kernel and the unfused baseline use `GemmPipelineAgBgCrCompTDMRunAhead` with
`GemmPipelineAgBgCrCompTDMRunAheadPolicy<2, 1>` (two LDS slots, filled one K step ahead of the
math) on a 192x256x64 tile of 2x8 waves (16x16x32 WMMA, `TransposeC`), the fastest TDM pipeline and
tile for this shape. Measured in one binary against the fastest TDM V3 tile (160x256x64), the
run-ahead `GemmKernel` alone is 1.04x and the library kernel 1.03x faster. The run-ahead pipeline
pads nothing; TDM clips the M tail. There is no weight-preshuffle baseline, so the driver checks
three outputs. The A-stationary kernel
(`gemm_permute_astationary_gfx1250.hpp`) runs one 8-wave workgroup per `(b, 256 rows of t)`: it
copies its A tile into LDS asynchronously in three K pieces and starts on the first one; each wave
reads the weight straight into WMMA registers from the `ck_tile::shuffle_b` layout (repacked on
every call) and converts each finished `[128, 64]` tile to BF16 into an LDS stage that asynchronous
stores drain during the next tile's K loop. It uses 484 VGPRs, no scratch and all 320 KiB of LDS
(one workgroup per CU). The driver adds T=259 to the checked shapes.

Two runs on gfx1250, each the median of 11 samples; the ratios of the two runs agree within
0.01x. Speedup is over the two-op pair, whose time is mostly the stock `ElementWiseKernel` permute
(see below):

| Path | Speedup |
|---|---:|
| A-stationary fused | 4.11x |
| Library fused (`GemmEPermuteKernel`) | 3.33x |
| TDM run-ahead `GemmKernel` + `ElementWiseKernel` | 1.00x |

On N(0,1) data the A-stationary speedup is 3.86x to 3.87x. About 70% of the two-op time is the
stock `ElementWiseKernel` permute (two-op minus GEMM alone), which is about 4.5x slower than a
plain copy of the same bytes on this device (measured separately), so the two-op speedup mostly
reflects that op. Against the TDM run-ahead `GemmKernel` alone, which does not write Y, the
A-stationary kernel is 1.20x faster.

#### Limits

- `GemmEPermuteKernel`: row-major E, no D tensors, one A and one B tensor, no split-K, no
  TDM epilogue. `IsSupportedArgument` rejects views that may overlap themselves (sorted by
  stride, each dimension must start at or past the span of the ones below it), non-positive
  strides, `N1` or the stride of a longer-than-1 `M0`/`M1`/`N0` not a multiple of the vector
  size, sub-length products that overflow 32 bits, and an E span of 2 GB or more; gapped targets
  and ragged `M0`/`M1` are accepted. For the example's library kernel this means any T >= 1 and
  B >= 1 whose Y span stays below 2 GB (B = 1024 at T = 768 is rejected); N must be a multiple of
  the N tile, except with a pipeline that sets `kPadN` (tested with TDM V3).
- A-stationary kernel: gfx950 and gfx1250, one kernel each (the driver exits on other arches),
  `K = 384`, `D = 256`, `H = 8` compiled in. Any T, and B up to 21,845 on gfx950 and 10,922 on
  gfx1250 (the A window of a workgroup uses 32-bit offsets); A, weight and Y must be dense,
  non-overlapping and 16-byte aligned.
- gfx1250 A-stationary kernel: the async stores read the BF16 stage after `s_wait_dscnt 0` with no
  `lds_flush`, which `arch.hpp` asks for ahead of a copy out of DS-written LDS (a flush there cost
  about a third of the kernel time; `tdm_store_2d` in `tdm_epilogue.hpp` issues none either). The
  bit-exact checks pass, but they cannot rule out a stale read from a still-queued DS write.
- BF16 outputs are converted with `type_convert`, which on gfx950 and gfx1250 (ROCm 7 and later)
  is the native conversion instruction, round to nearest even as in torch.
- Tests: four gtests run the same 21 cases, 8 on the device with a sentinel over the whole E span
  (one of them over 5 K tiles) and 13 argument checks: `test_ck_tile_gemm_e_permute` (XDL CompV3,
  gfx950), `test_ck_tile_gemm_e_permute_wmma` (WMMA CompV3, gfx125),
  `test_ck_tile_gemm_e_permute_tdm` (the example's gfx1250 run-ahead pipeline and tile) and
  `test_ck_tile_gemm_e_permute_tdm_v3` (TDM V3, 160x256x64, with `kPadN`, where the ragged-N case
  runs on the device instead of being rejected).

## example
```
args:
          -m    m dimension (default:1024)
          -n    n dimension (default:2048)
          -k    k dimension (default:64)
   -a_layout    Tensor A data layout (default: R)
   -b_layout    Tensor B data layout (default: C)
   -c_layout    Tensor C data layout (default: R)
   -stride_a    Tensor A stride (default:0)
   -stride_b    Tensor B stride (default:0)
   -stride_c    Tensor C stride (default:0)
          -v    0. No validation, 1. Validation on CPU, 2. Validation on GPU (default:2)
       -prec    data type. fp16/bf16/fp8/bf8 (default:fp16)
     -warmup    number of iterations before benchmark the kernel (default:50)
     -repeat    number of iterations to benchmark the kernel (default:100)
      -timer    gpu:gpu timer, cpu:cpu timer (default:gpu)
          -split_k    splitK value (default:1)
       -init    0:random, 1:linear, 2:constant(1) (default:0)
 -persistent    0:non-persistent, 1:persistent (default:0)
       -json    0: No Json, 1: Dump Results in Json format (default:0)
   -jsonfile    json file name to dump results (default:gemm.json)
```


## Source Structure

- **Executables**: `gemm_basic.cpp`, `universal_gemm.cpp` (different kinds of GEMM implementation)
- **Utils**: `gemm_utils.hpp` (helper functions)
- **Build**: `CMakeLists.txt`, `run_gemm_example.inc`
- **Scripts**: `script/` (build and run helpers)

---

## Related CK Tile Examples

- [01_fmha](../01_fmha/README.md): Fused multi-head attention (FMHA)
- [18_flatmm](../18_flatmm/README.md): Preshuffled GEMM alternative solution
- [16_batched_gemm](../16_batched_gemm/README.md): Batched GEMM with tiles

For distribution, see `include/ck_tile/tile_program/tile_distribution/`.

---
[Back to CK Tile Examples](../README.md)
