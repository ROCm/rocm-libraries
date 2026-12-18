# CONV_FFT on jitkc: tiled overlap-save FFT convolution for large filters

> Engines: `jitkc:conv_fft_fwd`, `jitkc:conv_fft_bwd`, `jitkc:conv_fft_wrw` · Kernel: `conv_fft.jitkc` (one file, three
> descriptors `conv_fft_{fwd,bwd,wrw}.jitkcd.json`) · Engine plan: `src/engines/jitkc/conv/fft/JitkcConvFft.cpp`
> · Journal: [NOTES.md](NOTES.md) · Port of the hip kernel provider's `hipkernel:CONV_FFT_*` (design doc `conv/docs/engines/FFT.md`).

## At a glance
- **What:** overlap-save tiled FFT convolution. Real 2-D (or 1-D row) transforms run in fp32 registers and LDS, a
  per-bin complex GEMM runs over channels, then the inverse transform.
- **Covers:** forward, backward data and backward weights · fp32 / fp16 / bf16 tensors, compute type unset or fp32 ·
  any element strides (NCHW, NHWC, non-packed) · 1-D and 2-D · any groups, with a fused path for depthwise · any
  padding and dilation, both conv modes · unit stride only · every extent and tensor stride within 32 bits.
- **Arches:** every jitkc target. The kernels use vector FMA only (no matrix cores) and keep LDS within 64 KiB, so
  one descriptor compiles everywhere. Compiled at plan build (JIT), never shipped as code objects.
- **Wins when:** fp32 dense filters of 5x5 and up, 1-D filters of 7 taps and up, 16-bit dense filters from about
  11x11, and large-kernel depthwise (13x13 to 31x31), where backward weights gains the most.
- **Loses when:** 3x3 and other small filters, and 16-bit dense filters below about 11x11. The admission floor keeps
  the engines off those graphs.
- **Precision:** fp32 transforms and products, rounded once to the output type; numerical note `fft`. Deterministic:
  no atomics, every sum has one owner and a fixed order.
- **Catalog:** 100 transform configs × product tiles × 3 dtypes: 1200 forward, 1200 backward-data and 900
  backward-weights UKDs.
- **Workspace:** frequency-domain spectra under a 1 GiB cap; tiles run in chunks below it. No allocations.

## Why it exists
- No other engine gets cheaper as the filter grows. Direct convolution costs r·s MACs per output and channel; the
  frequency-domain product costs 4·F/(oh·ow) with F = th·(tw/2+1) bins. The ratio is at most 4.5 for 3x3, 25 for
  11x11 on 32x32 tiles and 116 for 31x31 on 64x64 tiles.
- Large-kernel depthwise backward weights is slow on the direct engines (tens to hundreds of milliseconds per layer);
  the FFT form reduces it to a per-bin sum over tiles.
- Under 1% of the usage-weighted work of the internal real-model corpus lies above the admission floor: the engines'
  value lies in large-kernel CNNs, long 1-D filters and fp32 filters of 7x7 and up.

## How it works
Overlap-save: an output tile of oh x ow points is the circular cross-correlation of a th x tw input window with the
zero-padded, dilated filter, valid on the first oh x ow points, where oh = th − span_h + 1 and span = (r−1)·dil + 1.
Tiles step by (oh, ow) over the output, so any image size, pre/post padding and dilation work.

```
fwd/bwd:  W_f   = conj(FFT(pad(w)))                          once, per (g, a, b)
          per chunk of tiles:
            X_f = FFT(window)                                per (tile, input channel)
            Y_f[g][bin][b][tile] = Σ_a X_f[g][bin][a][tile] · W_f[g][bin][a][b]   complex GEMM per (g, bin)
            y   = crop(IFFT(Y_f))                            per (tile, output channel)
wrw:      per chunk: X_f, DY_f (zero-padded dy tile); DW_f[g][bin][k][c] (+)= Σ_tile conj(DY_f)·X_f
          dw = taps of IFFT(DW_f) at the dilated lags
```

- **Backward data** correlates dy with the reflected filter at padding span − 1 − pad, with the channel roles swapped.
- **Conv mode** reflects the filter in forward and backward weights, and un-reflects it in backward data.
- **Depthwise** (one input and one output channel a group) has no product to amortize the transforms over: forward
  and backward data run a filter transform and one fused transform-multiply-inverse launch per `pb` tiles of a
  channel; backward weights keeps per-partition sums of conj(DY)·X in registers, folds the partitions in order and
  inverts.

## Implementation design

### Kernel: one file, a `stage` knob per launch
`conv_fft.jitkc` serves the three descriptors. Its `stage` knob selects one launch: `filter`, `data`, `product`,
`output`, `dw` (forward / backward data); `data`, `wgrad`, `wgrad_out`, `dw_wgrad`, `dw_fold`, `nf_clear`, `wfix`
(backward weights). The engine launches stages of the UKD's own descriptor with knob overlays; each overlay fixes the
knobs a stage does not read (the product ignores the transform and the element type, the transforms ignore the
product tile), so the whole catalog needs four forward product code objects and three backward-weights ones.

- **Transforms:** a real tile becomes th x (tw/2+1) bins. Two real rows at a time go through one complex register FFT
  of compile-time length (radix 2, fully unrolled, trivial twiddles special-cased); Hermitian symmetry splits the
  result. Columns then run as complex register FFTs through LDS. A 1-D transform pairs two tiles instead of two rows.
- **Twiddles:** cos / sin of 2πk/1024 are evaluated in double at code generation, with exact operations only
  (symmetry reduction to [0, π/4] and a Taylor series, so every platform gets the same bits), and emitted as
  correctly rounded f32 immediates; every index is a compile-time constant, so no table is loaded. The constants
  equal the original's 512-entry table bit for bit.
- **Transform blocks:** a block transforms `pb` tiles (or filters) of one channel with `tb` threads, stages the real
  tiles in LDS (rows padded to tw + 1 floats; cooperative, coalesced loads), and writes spectra bin-major with the
  block's tiles contiguous, the operand layout of the product.
- **Product (forward / backward data):** a complex GEMM per (group, bin), 256 threads, 4 output channels × `tm` tiles
  a thread, block tiles 64x64 or 128x64 (`gn` 64, `tm` 4 or 8), 128x32 (`gn` 32) or 256x16 (`gn` 16); the next channel
  slice is fetched into registers during the current step.
- **Product (backward weights):** contracts over the chunk's tiles, 4096/`gn` input channels by `gn` dy channels a
  block; chunk 0 writes, later chunks add, in stream order.
- **Arguments:** sizes and tensor strides are i32 parameters; element offsets are 64-bit products formed in the
  kernel (correct past 2 GiB). The workspace (≤ 1 GiB a region) is addressed through buffer resources with 32-bit
  offsets.

### Engine plan (`JitkcConvFft.cpp`)
- **Launches:** forward / backward data: filter, then per chunk data, product, output; backward weights: per chunk
  data (x), data (dy), wgrad, then wgrad_out; depthwise: filter + dw, or dw_wgrad + dw_fold + wgrad_out.
- **Workspace regions:** `fixed` (filter or weight-gradient spectra), `spec_a`, `spec_b` (per-chunk spectra), and,
  with the non-finite fallback, `flags` and `dwfix`. 256-byte aligned, carved from hipDNN's workspace.
- **Graph gates:** single conv node; compute type unset or fp32; rank 1 or 2; unit stride; sizes and strides within 32
  bits; the dilated span fits the transform; a 1-D transform needs a one-row filter.
- **Admission floor:** direct MACs over product MACs must reach 4 for fp32, 16 for fp16 / bf16 (the direct engines
  use 16-bit matrix cores) and 1 for depthwise (transforms counted as 2.5·n·log2 n each); the problem needs at least
  2^26 MACs. `HIP_KERNEL_PROVIDER_CONV_FFT_FLOOR=0` disables it (tests and A/B runs; the original reads the same
  switch).
- **Workspace cap:** filter spectra within half the 1 GiB cap; a chunk holds at least min(tiles, 64) tiles;
  `HIP_KERNEL_PROVIDER_CONV_FFT_WORKSPACE_CAP` lowers it for tests; larger values are clamped to 2 GiB - 4 KiB, the
  most the kernels' 32-bit workspace offsets (through a 0x7fffffff-byte buffer resource) address.
- **Ordering:** each engine ranks after the provider's other conv engines of its direction and before the naive floor.

### Catalog
Policy B: every transform config — square or one-row tiles from 8 to 64; `pb` every power of two whose spectra fit
64 KiB of LDS; `tb` the least legal thread count and 256 — crossed with every legal product tile and all dtypes.
- The `tb ∈ {least legal, 256}` rule reproduces the original generator's rule; it is recorded as a decision for the
  user.
- The one-tile 64x64 block at 256 threads is declined on wave32 gfx11 / gfx12 by applicability (it spills there, as
  the original's build does); CDNA and gfx10 keep it, and so does gfx1250 (a datacenter part: 512 VGPRs a wave at 256
  threads, where the block compiles at 170 VGPRs with no spills; COMPILED).
- The transform size th x tw is a compile-time knob: the register FFT is fully unrolled with compile-time indices.
  It is a tile size, not a shape: every extent runs on every transform that covers the dilated span.

### Registers
Measured with the same LLVM as the original's build (gfx942): 16x16 transforms match the original (54-56 VGPRs);
32x32 within 8; 64x64 within 20 (both 2 waves); products at or below the original except `gn` 64 / `tm` 8 (234 vs 144
VGPRs). No VGPR spills and no scratch on any catalog vector of the supported targets.

## Fusion
`jitkc:conv_fft_fwd` takes a forward convolution followed by a pointwise chain under its own engine id. The output
stage (and the depthwise `dw` stage) applies the chain at hook `y` on (n, k, z, p, q) to each point's fp32 value before
its single rounding. A plan with several chunks writes y from one output launch a chunk; the chunks partition the
output tiles and each tile is summed over every channel in one launch, so every output launch applies the chain to
the values it writes, and fusion does not depend on the workspace cap. Backward data and backward weights decline
fused graphs.

## Strengths and weaknesses
- **Strengths:** large dense filters in fp32, long 1-D filters, large-kernel depthwise (especially backward
  weights), any layout and dilation from one catalog.
- **Weaknesses:**
  - small images: power-of-two tiles waste bins (a 7x7 image in a 16x16 tile uses about half);
  - short 1-D filters in 16-bit;
  - 64x64 tiles are register-bound at 256 threads;
  - inputs near the fp32 maximum: a transform sums th·tw inputs, so values around 1e37 overflow where a direct
    convolution stays finite.

## Numerical precision
- **Arithmetic:** fp32 transforms and products for every tensor type; inputs convert once on load, outputs round once
  on store (bf16 round-to-nearest-even with NaN quieting). No reduced-precision product, so no TF32 sibling.
- **Contraction:** every stage is built with LLVM's contract flag, matching the original's
  `-ffp-contract=fast-honor-pragmas` compile; the transforms' FMA / multiply / add mix is within a few percent of the
  original's.
- **Error model:** absolute, about c·log2(n)·ε of the transform's magnitude, not relative to each output. Outputs much
  smaller than their neighbours (near-zero results of cancellation) carry a large relative error, hence the `fft` note.
  Tests grade against 8·log2(th·tw) u32 of the largest reference magnitude plus the storage roundings.
- **Determinism:** no atomics; chunks in stream order, depthwise partitions folded in order. Relaunch tests compare
  bits.
- **Non-finite inputs:** a non-finite value enters every bin of its window's transform, so the plain engines make every
  output of every tile that reads it non-finite, where PyTorch poisons only the outputs whose windows touch it. The
  knob `nanfix` gives PyTorch's semantics:
  - the data stages mark each tile whose window held a non-finite value (a 1-D transform also marks its FFT partner,
    which shares the complex transform);
  - forward and backward data recompute marked tiles by direct correlation in f32 (forward: padding multiplies as
    zeros; backward data: out-of-range dy contributes nothing);
  - backward weights leaves marked tiles out of the products and adds their direct sums (dy × zero-padded x) before
    the inverse's rounding.
  - With finite inputs the outputs are the plain engines' bit for bit. The engine plan sets the knob when
    `HIP_KERNEL_PROVIDER_JITKC_CONV_FFT_NANFIX=1`; its cost on finite inputs is being measured before it becomes the
    default.

## Comparison with MIOpen
- MIOpen's `fft` solver transforms the whole padded image with no tiling (12x12, 18x18 or 32x32, radix 2/3), runs
  seven launches with a per-bin GEMM, and bakes image size, batch and channel counts. It covers fp32 NCHW 5x5 /
  pad 2 / stride 1 forward and backward data only.
- The tiled engine needs no shape baking, covers every direction, dtype and layout, and is gated by its admission
  floor instead. Measurements of the HIP original: 1.06-1.56x MIOpen's FFT on 27x27 images, 0.6-1.0x on 14x14 and 7x7;
  against MIOpen's Find winner on gfx950, 6-17x in fp32 and 1.1-3.3x in fp16 from 11x11 filters.

## Status of the port
- **Correctness:** kernel-tree tests (every stage of every direction against an f64 direct convolution, tensors past
  2^31 elements, relaunch bit identity, non-finite twins), provider host and device tests and the engine-pinned
  integration lanes pass on gfx90a and gfx1201 for all three engines.
- **Integration lanes with the floor off** (stress coverage): the only failures are FFT's error model against
  direct-convolution tolerances on small-filter grouped / depthwise graphs the floor declines, and transform overflow
  on inputs near the fp32 maximum.
- **Performance:** the matched and engine-level A/B against the HIP original runs with the floor off on both sides
  (the internal real-model corpus admits no graph above the floor).

## Prior art considered
- MIOpen's `fft` solver, as a test reference and as an example of what not to bake.
- cuDNN `FFT` / `FFT_TILING`: 32x32 tiles, stride 1, the `FFT` numerical note.
- Mathieu, Henaff & LeCun 2013: transform once and reuse across filters.
- fbfft (Vasilache et al. 2014): custom batched small FFTs, with tiling as the way to scale.
- Lavin & Gray 2015: the crossover against Winograd around 7-9 taps.
- Highlander & Rodriguez 2016: overlap tiles a few times the filter size.
- Zlateski et al. 2019: roofline view, in which transforms are the bandwidth term.
- FlashFFTConv 2023: four-step FFT on matrix units, for long 1-D filters.
- Only techniques were taken; no FFT library code was used.

## Next steps and deferred ideas
1. Make the non-finite fallback the default once its cost on finite inputs is measured.
2. Large-kernel depthwise occupancy: a 64-point transform split across 2-4 lanes per row would lift 64x64 tiles off
   the register limit.
3. 1-D tiles beyond 64 (a four-step FFT of 256-1024 points) for long 1-D filters.
4. Radix-3 tiles (12, 18, 24) for small images.
5. An opt-in TF32 / three-bf16 product as a precision-tagged sibling engine, which would lower the 16-bit floor.
6. 3-D and strided convolutions (strided needs a phase decomposition).
7. The `gn` 64 / `tm` 8 product's register use on gfx942.

## Tests
- `src/tests/engines/jitkc/conv/fft/kernels/test_conv_fft.cpp` (kernel tree, C API JIT): dense, NHWC grouped with dilation and asymmetric
  padding, conv mode, 1-D, 1 x s on 2-D, depthwise, 31x31, multi-chunk, every product tile, three dtypes, past 2^31,
  the non-finite twins.
- `TestJitkcConvFft` (host): one decline per gated field, the admission floor and its switch, malformed config fields,
  plans (tiles, reflection, chunking, depthwise), launch sequences and overlays, the engine wiring against the
  descriptors, ordering.
- `TestGpuJitkcConvFft` (device): every direction and dtype through the engine's match / prepare / launch against
  hipDNN's CPU reference, chunked, conv mode, the fallback switch, fused epilogues (one over several chunks),
  relaunch bit identity.
