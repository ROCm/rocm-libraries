# Convolution

The algorithm catalogue below is target-independent. The sections after it carry gfx1151 evidence unless marked;
CDNA-only lessons are marked [CDNA]. jitKC ships no convolution kernel: the conv kernels, their notes and the
family's decision journal live with the library that ships them.

Sources: rocKE `platform/dsl_docs/optimization/optimization_runbook.md` and its empirical case studies, including the gfx1151
fused-convolution case study (rocKE `library/builders/gfx1151/deep_conv_fusion/CASE-STUDY-optimizations.md`). rocKE paths are relative to
`dnn-providers/hip-kernel-provider/rocke/` in the public ROCm/rocm-libraries repository. External papers are cited in full; a citation marked
"(not checked against the publication)" was written from memory and still needs a check.

## Ground rules for jitKC conv kernels

- Only filter geometry is baked (R, S, stride, pad, dilation as `bucket` knobs); N, H, W, C, K, P, Q are
  runtime params. Declare `P`/`Q` as param facts and the 2^31 element limits in applicability.
- NCHW and NHWC both need native support; fp32, fp16 and bf16 are all required.
- A direct (one thread per output) kernel is a correctness and fusion baseline, not a fast kernel; jitKC's test
  kernel `tests/kernels/stencil2d` is one (prologue and epilogue hooks, baked filter loops).

## Algorithm catalogue

Notation (forward): batch N, input channels C, output channels K, groups G, output extent Z x P x Q (Z = 1 in
2-D), filter T x R x S with F = T·R·S taps. Matrix work = 2·N·Z·P·Q·K·(C/G)·F operations. "Input reads" counts
how many times each input element travels from L2 (or memory) to the CU in a straightforward implementation,
before cache hits; it is the main on-chip data-movement term, and on a power-capped part it costs clock
(`gpu/cdna-profiling.md`). All figures are model reasoning from the algorithm's structure, not measurements.

| Algorithm | Arithmetic | Input reads | Workspace | Applies when |
|---|---|---|---|---|
| Direct | dense; VALU, or matrix units per tap | 1 + halo overhead when a tile and its halo are staged once; up to F without staging | none | tiny C·F or K, depthwise, large dilation, no matrix units |
| Explicit im2col + GEMM | dense, plus the lowering pass | the lowered matrix holds each input F times (written, then read) | (N·Z·P·Q) x (C·F) elements | the GEMM is much better than any conv kernel and memory is spare |
| Implicit GEMM | dense on matrix units; ~15-20 VGPRs of coordinate math | up to F per output-column tile (each input feeds F outputs and is gathered per tap); input-reuse variants below cut this | none (split-K: partial sums) | large C·F and K |
| Winograd F(m, r) | multiplies cut by m²r²/(m+r-1)² per 2-D tile (2.25x for F(2,3), 4x for F(4,3)), plus transform arithmetic | about 1 per transformed tile, with (m+r-1)² / m² overlap | none when fused; transformed input, filter and output when staged | 3x3 (small r), stride 1, compute-bound; accuracy falls as m grows |
| FFT | O(log) per element for the transforms, pointwise complex products summed over C; independent of filter size | about 1, plus padded transforms | transformed (padded) input, filter and output | large filters, large spatial extent, many channels reusing each transformed map |
| Channel-blocked depthwise | F multiply-adds per output: bandwidth-bound | 1 + halo when rows are reused in registers across taps | none | C = G (one filter per channel) |
| Block-diagonal grouped (small C/G) | packs several groups into one matrix atom; zeros in the off-diagonal blocks | 1 per group block | none | C/G = K/G in {2, 4, 8, 16} |

### Implicit GEMM variants

- **Tap-outer, channel-inner** (the base form): the GEMM K loop runs filter taps outside and channel chunks
  inside, so one tap's input row is a contiguous NHWC run; coordinates are decoded once per tile.
- **x-halo input staging:** a block owns a row of outputs and, for each (z, y) tap pair, stages one input row
  segment widened by (S-1)·dilation columns, reusing it across the S x-taps. Each input row is still read once
  per (z, y) tap pair that touches it: T·R times (9 for a 3x3x3 filter, 3 for a 3x3 one) across the output rows
  that need it, before L2 hits.
- **y-ring input reuse:** a block sweeps consecutive output rows and keeps the last R input rows in an LDS (or
  register) ring, loading one new row per step and per z tap. Reads per input row fall from T·R to T, at an
  LDS cost of R rows x segment x channel chunk.
- **z-ring input reuse (under evaluation):** a block streams along z over a strip of output rows and keeps the
  last T input planes of the strip in a ring, loading one new plane per output plane. Reads per input row
  approach 1 (plus the strip's (R-1)-row halo), at an LDS or register cost of T planes of the strip. Target
  class: 3-D conv, large spatial extent, 3x3x3 filter, where x-halo's T·R re-reads dominate on-chip traffic.
  Streaming along the slowest dimension with a ring of planes is the standard 3-D stencil scheme: P.
  Micikevicius, "3D finite difference computation on GPUs using CUDA", GPGPU-2 2009,
  doi:10.1145/1513895.1513905 (registers along z, shared memory in the xy-plane, input-read redundancy as the
  design metric); A. Nguyen, N. Satish, J. Chhugani, C. Kim, P. Dubey, "3.5-D Blocking Optimization for Stencil
  Computations on Modern CPUs and GPUs", SC 2010 (not checked against the publication).
- **Tap-outer shifted 1x1 GEMMs:** every tap is a 1x1 GEMM on a shifted input window accumulating into one
  output tile; no halo, so large dilations fit in LDS. No kernel in this tree implements it.
- **Split-K and stream-K over C·F:** more workgroups when the output has too few tiles for the CUs. Partial sums
  go to an fp32 workspace (splits x M x N x 4 bytes) and a reduction pass, or to atomics. Atomics make the
  result depend on arrival order; a **deterministic fold** reduces the slabs in a fixed order, which is what the
  same-result-everywhere rule requires (`B/docs/kernel-best-practices.md`).
  No kernel in this tree implements it.
- **Indirect convolution:** a buffer of pointers to input rows replaces per-element coordinate math in the
  gather; useful when address arithmetic dominates the VALU budget.

### References

| Topic | Reference |
|---|---|
| im2col lowering | K. Chellapilla, S. Puri, P. Simard, "High Performance Convolutional Neural Networks for Document Processing", IWFHR 2006 (not checked against the publication) |
| Implicit GEMM ("lazy materialization" of the lowered matrix, index math on the fly) | S. Chetlur, C. Woolley, P. Vandermersch, J. Cohen, J. Tran, B. Catanzaro, E. Shelhamer, "cuDNN: Efficient Primitives for Deep Learning", arXiv:1410.0759, 2014, implementation section (section number not checked) |
| Implicit GEMM: K-loop over filter positions and channel intervals, alignment | NVIDIA CUTLASS, "Implicit GEMM Convolution", `media/docs/cpp/implicit_gemm_convolution.md` in github.com/NVIDIA/cutlass (rendered at docs.nvidia.com/cutlass) |
| Indirect convolution | M. Dukhan, "The Indirect Convolution Algorithm", arXiv:1907.02129, 2019 (CVPR 2019 EDLCV workshop) |
| Direct convolution without packing | J. Zhang, F. Franchetti, T. M. Low, "High Performance Zero-Memory Overhead Direct Convolutions", ICML 2018, PMLR 80:5776-5785, arXiv:1809.10170 |
| Winograd for CNNs | A. Lavin, S. Gray, "Fast Algorithms for Convolutional Neural Networks", CVPR 2016, pp. 4013-4021, doi:10.1109/CVPR.2016.435, arXiv:1509.09308 |
| Minimal filtering (theory) | S. Winograd, "Arithmetic Complexity of Computations", SIAM, 1980 (not checked against the publication) |
| Winograd accuracy | B. Barabasz, A. Anderson, K. M. Soodhalter, D. Gregg, "Error analysis and improving the accuracy of Winograd convolution for deep neural networks", ACM TOMS 2020, arXiv:1803.10986 (not checked against the publication) |
| FFT convolution | M. Mathieu, M. Henaff, Y. LeCun, "Fast Training of Convolutional Networks through FFTs", ICLR 2014, arXiv:1312.5851; N. Vasilache, J. Johnson, M. Mathieu, S. Chintala, S. Piantino, Y. LeCun, "Fast Convolutional Nets With fbfft: A GPU Performance Evaluation", ICLR 2015, arXiv:1412.7580 (§4: comparison with cuDNN's time-domain convolution over many layer configurations) |
| Stream-K | M. Osama, D. Merrill, C. Cecka, M. Garland, J. D. Owens, "Stream-K: Work-centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU", PPoPP 2023, doi:10.1145/3572848.3577479, arXiv:2301.03598 |
| Depthwise separable convolution (the operation) | A. G. Howard et al., "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications", arXiv:1704.04861, 2017 |

## Algorithm choice

| Regime | Choice |
|---|---|
| Large C·R·S and K | implicit GEMM on WMMA (C·R·S is the GEMM K, N·P·Q the M, K the N) |
| Tiny C·R·S or K, 1x1 with tiny C | direct conv |
| Depthwise | VALU direct conv; merge groups to restore wide loads and sweep the merge degree |
| Small groups, C/G = K/G in {2, 4, 8, 16} | block-diagonal WMMA, 16/cg groups per atom |
| 3x3 stride 1, compute-bound | Winograd F(2,3) does 2.25x fewer multiplies (MIOpen's pick on gfx1151) |
| 1x1 stride 1 NHWC | a plain GEMM over `N·H·W x C` |

f32 VALU direct conv on CDNA: accumulate in `vec<f32,2>` pairs (`std.math.fma2`; `gpu/cdna-common.md`, Packed f32).

Implicit GEMM costs ~15-20 extra VGPRs for coordinate math and reached ~60-65% of the GEMM efficiency on CDNA
(rocKE `platform/dsl_docs/optimization/optimization_runbook.md` §4.2a); do not push VGPRs below that floor.

## Implicit GEMM levers

- Decode the output coordinate (n, p, q) once per tile, put the filter tap (r, s) in the outer loop and C in the
  inner loop so each tap's input row is a contiguous NHWC run; carry addresses across iterations instead of
  recomputing.
- Decode coordinates once per tile and advance them incrementally inside the loop. `std.index` divisors are for
  per-tile decode: a step loop that decodes its step with them pays a `s_mul_hi_u32` sequence per divisor per
  iteration (8 per iteration in one narrow-channel kernel whose C original had none).
- Epilogues: form one 64-bit base per (image, channel) tile and store with i32 in-tile offsets and a tile-edge
  mask computed once per tile (`std.view` `:window`). A strided store helper that sums 64-bit products and tests
  bounds per element cost one Winograd output transform about 1.4x its C original's instructions.
- Padding: zero the out-of-bounds input in registers (select on the validity predicate) before the prologue hook
  (fusion.md).
- Everything from `gemm-wmma.md` applies: LDS staging with padding, one barrier per K step, wave count.
- Scheduling a main loop (hints, scheduler strategy, inline assembly; CDNA against RDNA): `scheduling.md`.
- Vectorized epilogue stores were the biggest win after the K atom in the CDNA bake-off.

## Fused conv evidence on gfx1151

- Wave count was a free latency lever: 4→16 waves per workgroup +24% (only one workgroup per CU fit by LDS).
- Short-K WMMA loops: prefetch all K-step B fragments and put them in one scheduling group: +6-7%, only when
  both are applied together. Scheduling hints alone ~+2%.
- WMMA→WMMA handoff in registers via `permlanex16` + `v_perm_b32` deleted an LDS buffer and a barrier: +10%.
- Did not help: `waves_per_eu` (VGPR-limited), a persistent kernel, cross-lane shuffles replacing LDS elsewhere,
  generic VALU trimming off the operand path.
- A 2x2 max-pool after the WMMA tile must gather through LDS: the C fragment spreads rows across lane halves.

## Small groups (C/G = K/G <= 16): block-diagonal WMMA

The implicit GEMM per group fills 1/4 (cg 8) to 1/64 (cg 2) of a 16x16 WMMA and loads 16-byte channel
slices; on ResNeXt g32 it ran 0.38-0.60x MIOpen. Packing 16/cg groups per WMMA against the
block-diagonal filter (built per tap in registers by masked buffer loads: the other groups' zeros
come back from out-of-range offsets) runs 1.8-2.9x MIOpen there (timed against PyTorch in one process). Each A fragment feeds one
WMMA (output block j needs input block j), so LDS staging buys nothing: read fragments straight from x.

## Measuring against MIOpen (PyTorch)

- PyTorch passes channels_last tensors to MIOpen as NHWC only with `PYTORCH_MIOPEN_SUGGEST_NHWC=1`;
  otherwise it makes x contiguous and MIOpen runs NCHW (the output comes back NCHW). Check
  `y.is_contiguous(memory_format=torch.channels_last)`; a timing harness should report which ran.
- `torch.backends.cudnn.benchmark=True` runs MIOpen Find on the first call; `MIOPEN_LOG_LEVEL=6` shows the
  pick (`GetInvoker ... algorithm ...`). On gfx1151 MIOpen picks **Winograd F(2,3)**
  (`TransposedConvWinoFuryRxS<2-3>`, `TransposedConvBinWinoRxS<2-3>`, with NHWC<->NCHW transposes) for
  3x3 stride-1 UNet c320/c640 and ResNeXt g32, and CK's WMMA implicit GEMM
  (`DeviceGroupedConvFwdMultipleABD_Wmma_CShuffle_V3`) for the others. Winograd does 2.25x fewer
  multiplies: an implicit GEMM at the same efficiency cannot tie it on compute-bound 3x3 s1 shapes; that
  gap needs a Winograd kernel, not tuning (VERIFIED(log)).

## Backward passes

dgrad and wgrad in NHWC need K-outer operand tiles; on gfx11 build the transpose on the store side (no
transpose reads). [CDNA] gfx950 uses `ds_read_tr` for this.

## Correctness checklist

Stride/dilation/pad combinations including pad > 0 with stride 2; tiny spatial sizes (H=W=1); C not a multiple
of the vector width (applicability must reject it); fused prologue with `f(0) != 0`; large tensors near the
2^31 element limit; all three dtypes.
