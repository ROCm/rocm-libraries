# OOB BBS TN exact tuning, category 4, CA sizes (gfx1250, BF16 in/out, FP32 compute, TN)

`fused_ldaPadded/` holds the logic file and the tuning configs of the 10 category 4 sizes of the CA list. Fused problem type (Bias + ScaleAlphaVec, ActivationFuncCall true on every
solution), ExactLogic keyed on [M, N, 1, K] only (no strides).

## 2026-12-28: 10 of 10 sizes get a new kernel

- **Codegen**: develop 9d8df49df12, no unmerged change. The logic file builds with its TensileCreateLibrary: 0 rejects.
- **Compared with** the kernel the develop library picks for the size.
- **Measured with** hipblaslt-bench on one gfx1250 (SPX), GPU0: cold / hot iterations of the list, first benchmark after 2 s of idle, trig data, LDA / LDB / LDC / LDD padded to 128,
  RotatingBufferSize 512, 16 I$ copies, `--api_method cpp`, not pinned to CPUs; mean of 8 program runs per version, order alternated.
- **Tuning** (`fused_ldaPadded/tuning/<size>.yaml`, the full set as run, 7164 candidates in this category): macro tile, wave shape, DepthU, ClusterDim, ClusterAIDMapping, TDMStoreInst, TemporalHintD
  and the local-read, LDS and prefetch parameters around the best structures.

| size (MxNxK) | MAIDAS us | develop us | new us | faster | %MAIDAS | macro tile x DepthU | ClusterDim | D written with | TemporalHintD |
|---|---|---|---|---|---|---|---|---|---|
| 12800x7964x1536 | 107.14 | 124.63 | 119.29 | +4.5 % | 86.0% -> 89.8% | 256x320x128 | 2x1 | buffer store | RT (0) |
| 14848x7124x3072 | 212.07 | 237.31 | 224.33 | +5.8 % | 89.4% -> 94.5% | 384x224x128 | 4x2 | TDM | NT (1) |
| 14848x5948x5120 | 291.22 | 318.12 | 288.83 | +10.1 % | 91.5% -> 100.8% | 256x272x128 | 2x2 | TDM | RT (0) |
| 27136x3948x1536 | 114.96 | 145.21 | 127.77 | +13.7 % | 79.2% -> 90.0% | 256x352x128 | 2x2 | buffer store | NT (1) |
| 51712x2648x512 | 60.07 | 86.33 | 77.55 | +11.3 % | 69.6% -> 77.5% | 256x288x128 | 2x2 | buffer store | RT (0) |
| 76288x4316x3072 | 658.39 | 722.84 | 684.21 | +5.6 % | 91.1% -> 96.2% | 256x288x128 | 2x1 | buffer store | NT (1) |
| 98816x1744x5120 | 599.80 | 638.32 | 582.47 | +9.6 % | 94.0% -> 103.0% | 256x352x128 | 4x1 | TDM | RT (0) |
| 153088x8006x512 | 513.61 | 711.75 | 628.69 | +13.2 % | 72.2% -> 81.7% | 256x352x128 | 4x1 | buffer store | RT (0) |
| 227840x4372x5632 | 3567.67 | 4066.56 | 3598.47 | +13.0 % | 87.7% -> 99.1% | 256x320x128 | 4x2 | buffer store | RT (0) |
| 491008x3260x2560 | 2714.52 | 2960.81 | 2812.45 | +5.3 % | 91.7% -> 96.5% | 256x272x128 | 4x2 | TDM | RT (0) |

Mean %MAIDAS 85.2% -> 92.9%, geomean +9.2 %.

- **Above 100 %**: 14848x5948x5120 and 98816x1744x5120 are faster than the MAIDAS projection; their answers were checked at the full size.
- **Validation**: all 32 kernels of the final selection, 1,320 answers, every element compared, 0 wrong (fused with bias, ScaleAlphaVec, relu and beta 1, and as the pure call; the real size and edge sizes down to 17 x 33 and K = 1; padded and tight LDs; guard pages around every buffer, with M limited to 4096); the winners also at the full size with hipblaslt-bench, norm error 0.
- **Restrictions**: 12800x7964x1536: M has to be a multiple of 8; 51712x2648x512: M has to be a multiple of 8; 153088x8006x512: M has to be a multiple of 8; 227840x4372x5632: M has to be a multiple of 8. No effect on the sizes in this file.
