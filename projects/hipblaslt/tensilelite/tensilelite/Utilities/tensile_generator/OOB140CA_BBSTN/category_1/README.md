# OOB BBS TN exact tuning, category 1, CA sizes (gfx1250, BF16 in/out, FP32 compute, TN)

`fused_ldaPadded/` holds the logic file and the tuning configs of the 10 category 1 sizes of the CA list. Fused problem type (Bias + ScaleAlphaVec, ActivationFuncCall true on every
solution), ExactLogic keyed on [M, N, 1, K] only (no strides).

## 2026-12-28: 10 of 10 sizes get a new kernel

- **Codegen**: develop 9d8df49df12, no unmerged change. The logic file builds with its TensileCreateLibrary: 0 rejects.
- **Compared with** the kernel the develop library picks for the size.
- **Measured with** hipblaslt-bench on one gfx1250 (SPX), GPU0: cold / hot iterations of the list, first benchmark after 2 s of idle, trig data, LDA / LDB / LDC / LDD padded to 128,
  RotatingBufferSize 512, 16 I$ copies, `--api_method cpp`, not pinned to CPUs; mean of 16 to 48 program runs per version, order alternated.
- **Tuning** (`fused_ldaPadded/tuning/<size>.yaml`, the full set as run, 18764 candidates in this category): macro tile, wave shape, DepthU, ClusterDim, ClusterAIDMapping, TDMStoreInst, TemporalHintD
  and the local-read, LDS and prefetch parameters around the best structures.

| size (MxNxK) | MAIDAS us | develop us | new us | faster | %MAIDAS | macro tile x DepthU | ClusterDim | D written with | TemporalHintD |
|---|---|---|---|---|---|---|---|---|---|
| 512x62x512 | 1.82 | 4.33 | 3.09 | +40.0 % | 42.0% -> 58.7% | 32x32x512 | 4x2 | buffer store | RT (0) |
| 512x52x1024 | 1.92 | 4.84 | 3.23 | +49.9 % | 39.6% -> 59.4% | 32x32x1024 | 4x2 | buffer store | RT (0) |
| 512x180x1024 | 2.01 | 5.33 | 3.35 | +59.1 % | 37.6% -> 59.9% | 32x16x1024 | 4x1 | buffer store | RT (0) |
| 1024x210x512 | 1.99 | 4.45 | 3.29 | +35.0 % | 44.8% -> 60.5% | 64x32x512 | 2x1 | TDM | NT (1) |
| 512x458x512 | 1.97 | 4.53 | 3.34 | +35.4 % | 43.5% -> 58.8% | 64x32x512 | 1x4 | TDM | NT (1) |
| 512x478x512 | 1.97 | 4.56 | 3.35 | +36.1 % | 43.1% -> 58.7% | 64x16x512 | 1x4 | TDM | NT (1) |
| 1024x320x512 | 2.03 | 4.56 | 3.35 | +36.0 % | 44.4% -> 60.4% | 64x32x512 | 2x2 | TDM | NT (1) |
| 512x860x512 | 2.06 | 4.83 | 3.35 | +44.2 % | 42.6% -> 61.4% | 64x32x512 | 1x2 | TDM | NT (1) |
| 1024x570x512 | 2.15 | 5.27 | 3.41 | +54.7 % | 40.9% -> 63.2% | 64x64x512 | 2x1 | TDM | NT (1) |
| 512x866x1024 | 2.30 | 5.53 | 3.82 | +44.7 % | 41.7% -> 60.3% | 64x32x512 | 4x1 | TDM | NT (1) |

Mean %MAIDAS 42.0% -> 60.1%, geomean +43.3 %.

- **Launch time**: without pinning, nine of the ten new kernels finish faster than the host launches the next one (about 3.3 us per launch), so their times above show the launch time and vary by up to 20 %; only
  512x866x1024 is limited by the kernel itself. The Tensile client, which has less overhead per launch, reports a mean %MAIDAS of 39.6 % -> 66.3 % for the same kernels.
- **Validation**: all 50 kernels of the final selection, 2,235 answers, every element compared, 0 wrong (fused with bias, ScaleAlphaVec, relu and beta 1, and as the pure call; the real size and edge sizes down to 17 x 33 and K = 1; padded and tight LDs; guard pages around every buffer).
- **Restrictions**: none of the kernels needs M, N or K to be a multiple of anything.
