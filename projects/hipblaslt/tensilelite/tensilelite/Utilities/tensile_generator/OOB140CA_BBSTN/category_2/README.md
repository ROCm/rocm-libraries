# OOB BBS TN exact tuning, category 2, CA sizes (gfx1250, BF16 in/out, FP32 compute, TN)

`fused_ldaPadded/` holds the logic file and the tuning configs of the 10 category 2 sizes of the CA list. Fused problem type (Bias + ScaleAlphaVec, ActivationFuncCall true on every
solution), ExactLogic keyed on [M, N, 1, K] only (no strides).

## 2026-12-28: 10 of 10 sizes get a new kernel

- **Codegen**: develop 9d8df49df12, no unmerged change. The logic file builds with its TensileCreateLibrary: 0 rejects.
- **Compared with** the kernel the develop library picks for the size.
- **Measured with** hipblaslt-bench on one gfx1250 (SPX), GPU0: cold / hot iterations of the list, first benchmark after 2 s of idle, trig data, LDA / LDB / LDC / LDD padded to 128,
  RotatingBufferSize 512, 16 I$ copies, `--api_method cpp`, not pinned to CPUs; mean of 8 program runs per version, order alternated.
- **Tuning** (`fused_ldaPadded/tuning/<size>.yaml`, the full set as run, 20850 candidates in this category): macro tile, wave shape, DepthU, ClusterDim, ClusterAIDMapping, TDMStoreInst, TemporalHintD
  and the local-read, LDS and prefetch parameters around the best structures.

| size (MxNxK) | MAIDAS us | develop us | new us | faster | %MAIDAS | macro tile x DepthU | ClusterDim | D written with | TemporalHintD |
|---|---|---|---|---|---|---|---|---|---|
| 4608x190x2048 | 3.40 | 8.29 | 6.95 | +19.3 % | 40.9% -> 48.8% | 64x64x256 | 2x1 | TDM | NT (1) |
| 1024x1798x2560 | 4.95 | 10.09 | 8.31 | +21.4 % | 49.0% -> 59.5% | 128x64x256 | 4x4 | TDM | RT (0) |
| 4096x526x5632 | 10.84 | 18.43 | 15.25 | +20.9 % | 58.8% -> 71.1% | 128x80x256 | 4x4 | TDM | RT (0) |
| 4096x5314x1024 | 17.03 | 25.91 | 20.05 | +29.2 % | 65.7% -> 84.9% | 256x352x64 | 4x4 | buffer store | RT (0) |
| 2560x4340x2560 | 21.05 | 28.29 | 23.14 | +22.3 % | 74.4% -> 91.0% | 256x192x128 | 2x4 | TDM | RT (0) |
| 2560x8086x1536 | 23.38 | 35.59 | 25.07 | +42.0 % | 65.7% -> 93.3% | 320x256x128 | 2x4 | TDM | NT (1) |
| 3072x6918x1536 | 24.20 | 32.17 | 26.95 | +19.4 % | 75.2% -> 89.8% | 256x352x128 | 4x2 | buffer store, DataParallel | NT (1) |
| 3072x4012x3072 | 26.92 | 30.42 | 28.72 | +5.9 % | 88.5% -> 93.7% | 256x192x128 | 4x1 | TDM | NT (1) |
| 6656x4388x1536 | 32.34 | 45.81 | 38.01 | +20.5 % | 70.6% -> 85.1% | 320x192x128 | 1x2 | TDM | NT (1) |
| 3584x5156x3584 | 45.71 | 52.46 | 48.78 | +7.5 % | 87.1% -> 93.7% | 256x288x128 | 1x1 | TDM | RT (0) |

Mean %MAIDAS 67.6% -> 81.1%, geomean +20.5 %.

- **Validation**: all 50 kernels of the final selection, 2,256 answers, every element compared, 0 wrong (fused with bias, ScaleAlphaVec, relu and beta 1, and as the pure call; the real size and edge sizes down to 17 x 33 and K = 1; padded and tight LDs; guard pages around every buffer).
- **Restrictions**: 2560x4340x2560: M has to be a multiple of 8; 3072x4012x3072: M has to be a multiple of 8. No effect on the sizes in this file.
