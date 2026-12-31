# OOB BBS TN exact tuning, category 13, CA sizes (gfx1250, BF16 in/out, FP32 compute, TN)

`fused_ldaPadded/logic/` holds one logic file for the 10 category 13 sizes of the CA list: fused problem type (Bias + ScaleAlphaVec), Equality table, ExactLogic keyed on [M, N, 1, K] only (no strides), 9 solutions.

## 2026-12-30: OOB200 category 13 kernels for 6 sizes, develop's own kernels for 4, no tuning

- **6 sizes** use winners of `OOBExactTuningBBSTN/category_13/fused_ldaPadded` (commit 61dafffbc2b), not changed. None of the CA sizes is among their own sizes, so all 10 kernels were measured on every CA size and the fastest one was taken.
- **4 sizes keep the kernel that develop picks** (10752x12016x11264, 8704x10548x15872, 10752x8970x16384, 12288x8854x15872): on three of them even the fastest of the 10 OOB200 kernels is 3.5 to 10.0 % slower, on 8704x10548x15872 it is only 0.4 % faster (second table). The solutions are copied from develop 9d8df49df12, `Logic/asm_full/gfx1250/gfx1250/Origami/gfx1250_Cijk_Alik_Bljk_BBS_BH_BiasSB_HAS_SAV_UserArgs.yaml`, SolutionIndex 870, 644, 1264, 879; no parameter is changed.
- The develop kernels are StreamK kernels with ActivationFuncCall false; the OOB200 kernels are not StreamK and have it true.
- The SolutionUID lines of the develop solutions are left out. TensileCreateLibrary refuses a library in which two solutions have the same stored UID, and develop's own file has these four.
- There is no `tuning/` directory because nothing was tuned.
- **Codegen**: develop 9d8df49df12. The logic file builds with its TensileCreateLibrary: 0 rejects. The machine code of every kernel is byte for byte the one that was measured.
- A few derived values stored in the solutions are old (for example, the kernel names stored with the develop solutions say AFC1). They are derived again at build time, so they have no effect.
- **Answers**: all 10 sizes with the library built from this file, hipblaslt-bench `--verify_strict`: norm error 0, and the library picks the expected solution for every size. The OOB200 kernels were also checked at edge sizes with the Tensile client (N 9084, 8854, 8970, 10548, 15022, 15564 among them; as built and as the pure GEMM; guard pages around every buffer): 330 answers, 0 wrong.
- **Compared with** the kernel the develop library picks for the size.
- **Measured with** hipblaslt-bench on GPU0: one run over the 10 sizes in the order of the list, without idle time between them, 8 runs per version, order alternated; cold / hot iterations of the list, trig data, LDA / LDB / LDC / LDD padded to 128, RotatingBufferSize 512, 16 I$ copies, not pinned to CPUs. For the 4 sizes with develop's kernel the new number is the develop number of the same run. The READMEs of categories 1 to 4 have numbers taken after 2 s of idle, which are higher for large sizes: do not compare them with these.

| size (MxNxK) | MAIDAS us | develop us | new us | faster | %MAIDAS | kernel of | macro tile x DepthU | ClusterDim |
|---|---|---|---|---|---|---|---|---|
| 13312x9084x8704 | 657.7 | 746.5 | 690.6 | +8.1 % | 88.1% -> 95.2% | 11840x8576x11360 (OOB200) | 320x256x128 | 1x2 |
| 9216x11128x13824 | 879.0 | 993.5 | 931.0 | +6.7 % | 88.5% -> 94.4% | 11840x8576x11360 (OOB200) | 320x256x128 | 1x2 |
| 10752x12016x11264 | 904.2 | 993.7 | 993.7 | same kernel | 91.0% -> 91.0% | develop | 384x192x128 | 4x4 |
| 8704x10548x15872 | 907.2 | 1021.3 | 1021.3 | same kernel | 88.8% -> 88.8% | develop | 256x352x128 | 2x2 |
| 16384x8422x10752 | 920.6 | 1036.1 | 1010.1 | +2.6 % | 88.8% -> 91.1% | 13952x14736x13616 (OOB200) | 256x352x128 | 4x4 |
| 10752x8970x16384 | 986.3 | 1060.1 | 1060.1 | same kernel | 93.0% -> 93.0% | develop | 256x256x128 | 2x4 |
| 12288x8854x15872 | 1077.3 | 1044.5 | 1044.5 | same kernel | 103.1% -> 103.1% | develop | 384x224x128 | 4x4 |
| 13312x13008x10752 | 1152.4 | 1313.2 | 1186.0 | +10.7 % | 87.8% -> 97.2% | 9344x13600x13344 (OOB200) | 256x320x128 | 4x4 |
| 13824x15564x9728 | 1291.7 | 1489.2 | 1415.2 | +5.2 % | 86.7% -> 91.3% | 13120x13264x14880 (OOB200) | 320x256x128 | 4x4 |
| 12288x15022x16384 | 1855.8 | 1920.6 | 1827.9 | +5.1 % | 96.6% -> 101.5% | 13568x12752x9328 (OOB200) | 256x320x128 | 4x4 |

Mean %MAIDAS: 91.3% -> 94.7%.

The 4 sizes that keep develop's kernel:

| size (MxNxK) | develop us | fastest OOB200 kernel us | OOB200 kernel against develop |
|---|---|---|---|
| 10752x12016x11264 | 993.7 | 1104.7 | -10.0 % |
| 8704x10548x15872 | 1021.3 | 1017.0 | +0.4 % |
| 10752x8970x16384 | 1060.1 | 1112.3 | -4.7 % |
| 12288x8854x15872 | 1044.5 | 1082.9 | -3.5 % |
