# OOB BBS TN exact tuning, category 3, CA sizes (gfx1250, BF16 in/out, FP32 compute, TN)

`fused_ldaPadded/` holds the logic file and the tuning configs of the 10 category 3 sizes of the CA list. Fused problem type (Bias + ScaleAlphaVec, ActivationFuncCall true on every
solution), ExactLogic keyed on [M, N, 1, K] only (no strides).

## 2026-12-28: 10 of 10 sizes get a new kernel

- **Codegen**: develop 9d8df49df12, no unmerged change. The logic file builds with its TensileCreateLibrary: 0 rejects.
- **Compared with** the kernel the develop library picks for the size.
- **Measured with** hipblaslt-bench on one gfx1250 (SPX), GPU0: cold / hot iterations of the list, first benchmark after 2 s of idle, trig data, LDA / LDB / LDC / LDD padded to 128,
  RotatingBufferSize 512, 16 I$ copies, `--api_method cpp`, not pinned to CPUs; mean of 8 program runs per version, order alternated.
- **Tuning** (`fused_ldaPadded/tuning/<size>.yaml`, the full set as run, 7430 candidates in this category): macro tile, wave shape, DepthU, ClusterDim, ClusterAIDMapping, TDMStoreInst, TemporalHintD
  and the local-read, LDS and prefetch parameters around the best structures.

| size (MxNxK) | MAIDAS us | develop us | new us | faster | %MAIDAS | macro tile x DepthU | ClusterDim | D written with | TemporalHintD |
|---|---|---|---|---|---|---|---|---|---|
| 5632x4664x4096 | 72.44 | 85.05 | 79.20 | +7.4 % | 85.2% -> 91.5% | 256x208x128 | 2x1 | buffer store | NT (1) |
| 5632x6282x4608 | 108.40 | 117.95 | 112.49 | +4.9 % | 91.9% -> 96.4% | 256x288x128 | 2x2 | TDM | NT (1) |
| 5632x6466x4608 | 110.73 | 126.93 | 114.84 | +10.5 % | 87.2% -> 96.4% | 192x384x128 | 2x1 | TDM | NT (1) |
| 6656x6262x4096 | 112.00 | 124.89 | 115.08 | +8.5 % | 89.7% -> 97.3% | 384x224x128 | 2x4 | TDM | RT (0) |
| 5632x4922x7168 | 131.52 | 139.98 | 136.81 | +2.3 % | 94.0% -> 96.1% | 256x224x128 | 2x2 | TDM | RT (0) |
| 4608x6496x6656 | 132.52 | 138.40 | 135.16 | +2.4 % | 95.7% -> 98.0% | 256x240x128 | 2x4 | TDM | NT (1) |
| 7168x4888x6656 | 152.12 | 170.28 | 159.04 | +7.1 % | 89.3% -> 95.6% | 256x288x128 | 4x2 | buffer store | RT (0) |
| 5120x7128x6656 | 158.24 | 172.68 | 158.60 | +8.9 % | 91.6% -> 99.8% | 320x224x128 | 4x4 | TDM | RT (0) |
| 7680x5118x7168 | 181.36 | 196.38 | 184.27 | +6.6 % | 92.4% -> 98.4% | 256x320x128 | 4x2 | buffer store | RT (0) |
| 6144x7810x6656 | 206.89 | 222.31 | 211.92 | +4.9 % | 93.1% -> 97.6% | 256x256x128 | 4x4 | TDM | RT (0) |

Mean %MAIDAS 91.0% -> 96.7%, geomean +6.3 %.

- **Validation**: all 32 kernels of the final selection, 1,464 answers, every element compared, 0 wrong (fused with bias, ScaleAlphaVec, relu and beta 1, and as the pure call; the real size and edge sizes down to 17 x 33 and K = 1; padded and tight LDs; guard pages around every buffer).
- **Restrictions**: 5632x4664x4096: M has to be a multiple of 8. No effect on the sizes in this file.
