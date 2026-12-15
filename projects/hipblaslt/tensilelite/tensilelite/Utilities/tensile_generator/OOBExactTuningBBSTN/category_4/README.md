# OOB BBS TN exact tuning, category 4 (gfx1250, BF16 in/out, FP32 compute, TN)

Only `fused_ldaPadded/` is kept (logic + tuning configs). `pure_LdaPadded/` and `fused_ldaK/` were removed on 2026-12-08;
the sections below that describe them are history (last version: commit 8b3eaa0a327). The logic file holds only the 10 sizes of this
category, use the fused problem type (Bias + ScaleAlphaVec, ActivationFuncCall true on every solution), and key
ExactLogic on [M, N, 1, K] only (no strides).

## 2026-12-14 update: LocalSplitU / LDSSegment fork retune, 0 of 10 sizes changed (`fused_ldaPadded/tuning` only)

- **Codegen**: develop 54619ebbb9a + #17758 (c126a266e51, pure-gemm bit) + #17665 (b3fecbcfaaa) + #17751 (501eecbbdac).
- **New forks** (appended to `tuning/<size>.yaml`, the previous full set is kept): LocalSplitU {1,2} (4-wave bases: MIWaveGroup halved, MIWaveTile
  doubled or kept; LSU2 + SourceSwap 0 needs StoreVectorWidth <= VectorWidthA -> SVW = VWA or SourceSwap 1) x (LDSSegmentInterleave,
  LDSSegmentBRotate) {(0,0),(1,0),(1,1)} (LSI1 also with the active tensor's VectorWidth = MIWaveTile) x ClusterDim [x ClusterAIDMapping {-1,-2}].
- **Method**: fused kernels benched as the pure problem (`PureGemmCall: [Pure]`), I$ rotation 16, RotatingBufferSize 384, LDA/LDB/LDC/LDD padded,
  MEAN; 3 interleaved confirm rounds vs the current winner, replace only with >= +0.5 % in every round (> +1 % if AssertFree0ElementMultiple > 1).
- No winner changed. M315952 LSI1 + CD4x4 + CAIDM -2 was +0.96 % (rounds +1.0 / +1.1 / +0.8 %) but is AssertFree0ElementMultiple 8, which
  needs > +1 % in every round -> kept the current winner.
- Mean %MAIDAS (this confirm) 89.4 %.

## 2026-12-13 update: retune on develop e08175b905f (`fused_ldaPadded/` logic + tuning)

- **Codegen**: origin/develop e08175b905f, no unmerged changes. It includes #17519, which makes ClusterAIDMapping -2 (per-AID cluster remap) work for any cluster count and padded grid.
- **Tuning** (Tensile client, GPU1, pure GEMM, beta 0, LDA = LDB = ceil(K/128)*128, LDC = LDD = ceil(M/128)*128, IcacheRotateCopies 16, no I$ flush, RotatingBufferSize 384, benchmark 0 dropped):
  - RULER = the 12/04 winner;
  - the full 12/04 candidate set and the 12/04 phase-2 rules (persistent DP/SK x PAP x ClusterDim);
  - new forks on up to 6 bases (category 4: 2-3): ClusterDim {1x1, 2x2, 4x2, 4x4, own (+2x1/1x2/4x1/1x4 for small grids)} x SourceSwap {0,1} x StoreVectorWidth {1,2,4,8} x TDMStoreInst {0,1} x ClusterAIDMapping {-1,-2};
  - ActivationFuncCall true; no GSU > 1, no TDMSplit.
- **Confirm**: RULER + top candidates, 3 interleaved rounds. Each candidate is measured as a pure kernel and as a fused kernel called as the pure problem (PureGemmCall [Pure]). A candidate replaces RULER only if the **fused kernel + pure problem** is >= 0.5 % faster in **every** round.
- This category: **9 of 10 sizes switched**; fused geomean **+3.66 %**; %MAIDAS (fused, mean) 85.5 % -> 88.7 %.
- `fused_ldaPadded/logic`: the fused build state of every winner (12/04 winners rebuilt on this codegen), ActivationFuncCall true, ExactLogic [M, N, 1, K], no name stamps / SolutionUID.
- `fused_ldaPadded/tuning/<size>.yaml`: the **full** candidate config as run, converted to the fused problem type. CompactLoopStore true; identical groups are merged; PureGemmCall [Pure]. It contains the previous (12/04) candidate set.
- Checks:
  - TensileCreateLibrary (gfx1250, every reject logged): 0 rejects, 0 codegen failures; the built kernel names are the measured fused kernels.
  - Every tuning yaml passes BenchmarkProcess.
  - Validation of the new winners (Tensile client, BoundsCheck, all elements): pure, fused EPI (bias + ScaleAlphaVec + relu, beta 1) and fused NOEPI (PureGemmCall Pure); real size (M = 4096) and 1031/1032x517 x K {real, DepthU+1}; LDA = K and padded. 0 FAILED. DID_NOT_SATISFY_ASSERTS only on the M = 1031 rows of AF0EM > 1 kernels, by design.

| size (MxNxK) | MAIDAS us | 12/04 winner fused us | new fused us | fused +% | pure +% | %MAIDAS (fused) | winner |
|---|---|---|---|---|---|---|---|
| 11600x7936x6048 | 338.04 | 393.346 | 393.346 | +0.00% | +0.00% | 85.9% -> 85.9% | 12/04 winner (kept) |
| 168464x3200x6368 | 2037.76 | 2320.456 | 2162.780 | +7.29% | +7.24% | 87.8% -> 94.2% | new |
| 315952x3696x1424 | 1153.90 | 1348.136 | 1303.495 | +3.42% | +2.36% | 85.6% -> 88.5% | new |
| 411648x3248x5008 | 4031.32 | 4773.023 | 4648.321 | +2.68% | +2.14% | 84.5% -> 86.7% | new |
| 540528x7600x1008 | 2886.03 | 3405.153 | 3322.660 | +2.48% | +3.49% | 84.8% -> 86.9% | new |
| 563008x2192x8080 | 6000.28 | 7131.511 | 6537.241 | +9.09% | +6.67% | 84.1% -> 91.8% | new |
| 573776x7936x6512 | 17463.58 | 19957.250 | 19526.950 | +2.20% | +2.20% | 87.5% -> 89.4% | new |
| 721520x6032x1072 | 3227.64 | 4041.176 | 3932.942 | +2.75% | -0.02% | 79.9% -> 82.1% | new |
| 814128x5376x2912 | 7758.79 | 8869.987 | 8658.225 | +2.45% | +2.40% | 87.5% -> 89.6% | new |
| 838752x5696x3584 | 10095.91 | 11523.750 | 11027.058 | +4.50% | +4.61% | 87.6% -> 91.6% | new |

## 2026-12-04 update: phase-1 retune on develop + #17162 (`pure_LdaPadded/` and `fused_ldaPadded/` logic + tuning)

- **Codegen**: origin/develop 1904ba4513e + PR #17162 (TailFolding for MX / NN / NT / TT / one-wave; merged into develop as a3b17cd4b6d).
  Logic, tuning and every number below come from that tree. Nothing here needs the unmerged PRs #17246 (PLRwhenLoopIters1) or #17248 (persistent TailFolding).
  A phase-2 logic built on develop d58ff1ad2a0 + #17246 + #17248 exists locally (7 of 40 sizes change, +0.2..+1.0 % per category) and is **not** in this commit; it waits for those PRs.
- `fused_ldaK/` is unchanged.
- **Retune (phase 1)**, per size, one Tensile client run on GPU1/GPU0 (pure GEMM, LDA = LDB = ceil(K/128)*128, rotating buffer 384):
  - RULER = the 11/27 winner; the full 11/27 candidate set (categories 1-3);
  - new forks on the 11/27 winner and the best other structures: ClusterDim {1x1, 2x2, 4x2, 4x4 (+1x4 / 2x1 / 4x1 for small grids)} × TDMStoreInst {0,1} × LDSSegmentInterleave {0,1} × TDMFuse {0,1};
  - every group with SwInstructionPrefetch 1 and 0 (MODE.SCALAR_PREFETCH_EN, #16937);
  - GlobalSplitU > 1 removed (hang rule), exact duplicates removed.
- **Cuts (category 4 only)**: no 11/27 full set (RULER only), new forks on 2 structures instead of 4, ClusterDim only 1x1 / 2x2 / 4x2 / 4x4.
  Category 4 candidates were measured many times 11/12-11/27; the full set is in this directory's git history.
- **Confirm** (GPU0, Tensile client, cat 1 1000/300/5, cat 2-3 400/160/5, cat 4 100/40/3, median of rounds 1+): RULER, RULER with SIP0 and the top 3 (cat 4: top 2) of the retune,
  4 runs (forward / reverse order × 2). A candidate replaces RULER only if the median gain is ≥ 1 % **and** all 4 runs are faster.
  This category: **1 of 10 sizes switched**, the rest keep the 11/27 winner.
- `pure_LdaPadded/logic`: the 10 winners, fused problem type, ActivationFuncCall true, ExactLogic [M, N, 1, K], same treatment as 11/27 (name stamps / SolutionUID dropped).
- `fused_ldaPadded/logic`: the same winners built as fused GEMM kernels (Bias [s, B] + ScaleAlphaVec + hipblaslt_all), CompactLoopStore 1, ActivationFuncCall true.
- `pure_LdaPadded/tuning/<size>.yaml`: the **full** phase-1 candidate config exactly as run (group 1 = RULER; header gives the counts).
  `fused_ldaPadded/tuning/<size>.yaml`: the same candidates converted to the fused problem type (CompactLoopStore true, ActivationFuncCall true; candidates that became identical are merged).

### Results (GPU0, 2026-12-04)

- **confirm**: pure winner in the confirm run; gain vs the 11/27 winner (RULER) in the same run.
- **same-run pure / fused**: one Tensile client run per kernel, pure winner and fused kernel back to back in one GPU lock hold, 4 runs (f/r × 2), median;
  the fused kernel is called as the **pure GEMM problem** (bias / ScaleAlphaVec null, activation none, beta 0). +% = fused faster.
- **NA hipblaslt-bench**: two hipBLASLt builds of the same tree: NA pure = the pure winners in develop's pure-problem-type Equality file, NA fused = the fused logic of this directory; North-America OOB settings (trig_float, rotating 512, flush, per-size iters),
  cpp API (use_ext + use_ext_setproblem), LDA = LDB padded, pure problem; median of 2-4 interleaved passes. Every row ran the intended kernel (40/40 per library).

Category mean vs MAIDAS: confirm pure **79.6%**, fused (same-run, pure call) **80.4%**; fused vs pure geomean -0.17% (Tensile client), -0.40% (NA hipblaslt-bench).

| size (MxNxK) | LDA=LDB | sol | MAIDAS us | confirm pure us | vs 11/27 winner | confirm vs MAIDAS | same-run pure us | same-run fused us | fused vs pure | fused vs MAIDAS | NA pure us | NA fused us | winner | key parameters (fused kernel) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 540528x7600x1008 | 1024 | 0 | 2886.03 | 3895.458 | +1.45% | 74.1% | 3878.480 | 3883.652 | -0.13% | 74.3% | 3934.480 | 3941.615 | W:CD2x2:SI0:LSI1:F0:SIP0 | MT256x320x128, CD2_2, TPSN, CLS1, SIP0, LSI1 |
| 721520x6032x1072 | 1152 | 1 | 3227.64 | 4557.595 | +0.00% | 70.8% | 4534.003 | 4561.760 | -0.61% | 70.8% | 4705.415 | 4738.305 | 11/27 winner (kept) | MT256x320x128, CD1_1, TPSSK, CLS1, SIP1, LSI1 |
| 315952x3696x1424 | 1536 | 2 | 1153.90 | 1495.355 | +0.00% | 77.2% | 1485.503 | 1485.162 | +0.02% | 77.7% | 1557.735 | 1553.355 | 11/27 winner (kept) | MT256x320x128, CD4_4, TPSN, CLS1, SIP1, LSI1 |
| 11600x7936x6048 | 6144 | 3 | 338.04 | 410.776 | +0.00% | 82.3% | 391.306 | 392.830 | -0.39% | 86.1% | 425.446 | 426.962 | 11/27 winner (kept) | MT256x320x128, CD2_2, TPSN, CLS1, SIP1, LSI1 |
| 563008x2192x8080 | 8192 | 4 | 6000.28 | 7478.525 | +0.00% | 80.2% | 7350.573 | 7310.135 | +0.55% | 82.1% | 7114.295 | 7134.310 | 11/27 winner (kept) | MT256x320x128, CD1_1, TPSN, CLS1, SIP1, LSI1 |
| 411648x3248x5008 | 5120 | 5 | 4031.32 | 4873.965 | +0.00% | 82.7% | 4842.338 | 4856.022 | -0.28% | 83.0% | 4926.275 | 4995.800 | 11/27 winner (kept) | MT256x256x128, CD1_1, TPSN, CLS1, SIP1, LSI1 |
| 814128x5376x2912 | 2944 | 6 | 7758.79 | 9771.960 | +0.00% | 79.4% | 9694.660 | 9719.080 | -0.25% | 79.8% | 9865.030 | 9872.810 | 11/27 winner (kept) | MT256x320x128, CD1_1, TPSN, CLS1, SIP1, LSI1 |
| 573776x7936x6512 | 6528 | 7 | 17463.58 | 21046.375 | +0.00% | 83.0% | 21007.225 | 21081.300 | -0.35% | 82.8% | 22378.750 | 22449.750 | 11/27 winner (kept) | MT256x320x128, CD1_1, TPSSK, CLS1, SIP1, LSI0 |
| 838752x5696x3584 | 3584 | 8 | 10095.91 | 12232.825 | +0.00% | 82.5% | 12180.275 | 12189.950 | -0.08% | 82.8% | 12107.250 | 12190.950 | 11/27 winner (kept) | MT256x288x128, CD4_4, TPSN, CLS1, SIP1, LSI1 |
| 168464x3200x6368 | 6400 | 9 | 2037.76 | 2437.338 | +0.00% | 83.6% | 2414.695 | 2418.257 | -0.15% | 84.3% | 2361.270 | 2368.540 | 11/27 winner (kept) | MT256x320x128, CD4_2, TPSN, CLS1, SIP1, LSI1 |

### Checks (CPU unless stated)

- TensileCreateLibrary --architecture=gfx1250 on each logic file (develop 1904ba4513e + #17162), every reject logged: pure 0 rejects, 0 codegen failures, fused 0 rejects, 0 codegen failures.
- Built pure states = the kernels benched in the confirm (names compared); built pure vs fused states differ only in CompactLoopStore / ActivationFuncCall / derived keys (+ the 2 replacements).
- Tuning: all 20 yamls of this category parse through Tensile's BenchmarkProcess parameter check; expanded group counts = header counts (1010 pure, 1010 fused groups).
- Validation (GPU, Tensile client, BoundsCheck 3, all elements, seed 1, beta 1): pure, fused EPI (bias + ScaleAlphaVec + relu) and fused NOEPI on the real size (cat 4: M=4096) and 1031/1032x517 × K {real, DepthU+1}, LDA = K and padded: 216 PASSED, 0 FAILED, 84 DID_NOT_SATISFY_ASSERTS (1031-row edge of AssertFree0ElementMultiple > 1 kernels, by design; the 1032 rows pass).

## 2026-11-27 update (`pure_LdaPadded/` and `fused_ldaPadded/` superseded by the 2026-12-04 update above): TailFolding retune (`pure_LdaPadded/` logic + tuning) and new `fused_ldaPadded/`

- **Requires** develop with TailFolding (PR #16312, merged as 0b95005e6af) **plus** the TDMStoreInst PR #15133 (head 4eb56fa3f5a, not merged yet).
  Checked on develop bec78032039 + #15133 4eb56fa3f5a. Under that PR head, TDMStoreInst 1 + AdaptiveGemm 1 is rejected for a pure GEMM, so the TDMStoreInst 1 winners use AdaptiveGemm 0.
- `fused_ldaK/` is unchanged.
- `pure_LdaPadded/logic`: the 10 winners of the 11/21–11/27 TailFolding retune. Fused problem type, ActivationFuncCall true, ExactLogic [M, N, 1, K], same treatment as before.
- `pure_LdaPadded/tuning`: the existing full-candidate file + the retune sets (all existing candidates kept, exact de-dup).
  - Sets: retune_1121 pass A/B/C, retune_tf1_1122, fixfold_1123, retune_1127 (WaveTileContiguousA × LDSSegmentInterleave, TPS None copies of persistent winners, TDMStoreInst 0 reference).
  - Group 1 = new winner, group 2 = previous (11/12) winner. The header lists the merged sets and the candidate count.
  - The retune trees' test knobs TailFolding / TailFoldingTestOff are removed (develop folds whenever legal).
  - Category 1 takes no StreamK candidates, as before.
- `fused_ldaPadded/` (new): the same winners built as fused GEMM kernels and called as the pure GEMM problem. See the section below.
- Checks (CPU, on that tree): TensileCreateLibrary --architecture=gfx1250 on the 4 logic files of each variant: **0 rejects, 0 codegen failures**.
  - Built kernel names = benched kernel names (except AFC).
  - Every tuning yaml parses and passes the Tensile parameter check; its group count matches the header.

### pure_LdaPadded results (Tensile client, GPU3, 2026-11-26, pure GEMM, LDA = LDB = ceil(K/128)*128, median of rounds 1+)

Category mean vs MAIDAS: **81.6%**.
The 11/12 us comes from the 11/12 table below (GPU3, older develop, different run), so it is a reference only, not a same-run gain.
The retune itself switched a winner only when it was >= 1% faster than the incumbent in the same client run on all 4 runs (fwd / rev × 2).

| size (MxNxK) | LDA=LDB | sol | MAIDAS us | 11/12 us | new us | vs 11/12 | new vs MAIDAS | winner | kernel |
|---|---|---|---|---|---|---|---|---|---|
| 540528x7600x1008 | 1024 | 0 | 2886.03 | 3968.57 | 3872.88 | +2.5% | 74.5% | 11/27: TPS None copy of the persistent winner | MT256x320x128, MIWT8_10, MIWG2_2, CD1_1, TPS None, SS1, VWA8, VWB2, HPLR2, LSI1, TDMSI0, AG1, PGL0 |
| 721520x6032x1072 | 1152 | 1 | 3227.64 | 4490.00 | 4454.77 | +0.8% | 72.5% | TF retune winner (fixfold 11/23) | MT256x320x128, MIWT8_10, MIWG2_2, CD1_1, TPS StreamK, SS1, VWA8, VWB2, HPLR2, LSI1, TDMSI0, AG1, PGL0 |
| 315952x3696x1424 | 1536 | 2 | 1153.90 | 1518.32 | 1473.89 | +3.0% | 78.3% | TF retune winner (fixfold 11/23) | MT256x320x128, MIWT8_10, MIWG2_2, CD4_4, TPS None, SS1, VWA8, VWB2, HPLR2, LSI1, TDMSI0, AG1, PGL0 |
| 11600x7936x6048 | 6144 | 3 | 338.04 | 417.37 | 405.48 | +2.9% | 83.4% | TF retune winner (fixfold 11/23) | MT256x320x128, MIWT8_10, MIWG2_2, CD2_2, TPS None, SS1, VWA8, VWB2, HPLR2, LSI1, TDMSI0, AG1, PGL0 |
| 563008x2192x8080 | 8192 | 4 | 6000.28 | 7141.75 | 7104.55 | +0.5% | 84.5% | TF retune winner (fixfold 11/23) | MT256x320x128, MIWT8_10, MIWG2_2, CD1_1, TPS None, SS1, VWA8, VWB2, HPLR1, LSI1, TDMSI1, AG0, PGL0 |
| 411648x3248x5008 | 5120 | 5 | 4031.32 | 4790.60 | 4765.70 | +0.5% | 84.6% | TF retune winner (fixfold 11/23) | MT256x256x128, MIWT8_8, MIWG2_2, CD1_1, TPS None, SS1, VWA8, VWB4, HPLR1, LSI1, TDMSI0, AG0, PGL0 |
| 814128x5376x2912 | 2944 | 6 | 7758.79 | 9455.81 | 9350.24 | +1.1% | 83.0% | TF retune winner (fixfold 11/23) | MT256x320x128, MIWT8_10, MIWG2_2, CD1_1, TPS None, SS1, VWA8, VWB2, HPLR1, LSI1, TDMSI0, AG1, PGL0 |
| 573776x7936x6512 | 6528 | 7 | 17463.58 | 20794.85 | 20541.95 | +1.2% | 85.0% | TF retune winner (fixfold 11/23) | MT256x320x128, MIWT8_10, MIWG2_2, CD1_1, TPS StreamK, SS1, VWA4, VWB2, HPLR2, LSI0, TDMSI0, AG1, PGL0 |
| 838752x5696x3584 | 3584 | 8 | 10095.91 | 12680.45 | 11933.10 | +6.3% | 84.6% | TF retune winner (fixfold 11/23) | MT256x288x128, MIWT8_9, MIWG2_2, CD4_4, TPS None, SS1, VWA8, VWB1, HPLR1, LSI1, TDMSI0, AG1, PGL0 |
| 168464x3200x6368 | 6400 | 9 | 2037.76 | 2459.32 | 2376.06 | +3.5% | 85.8% | TF retune winner (fixfold 11/23) | MT256x320x128, MIWT8_10, MIWG2_2, CD4_2, TPS None, SS1, VWA8, VWB2, HPLR2, LSI1, TDMSI0, AG1, PGL1 |

- 540528x7600x1008: the only 11/27 switch. The persistent DataParallel winner was replaced by its TileProcessingStrategy None copy (GSU 1, MultipleBuffer), **+1.95%** in the same run (+1.92..+1.99%).

- WaveTileContiguousA × LDSSegmentInterleave (11/27) did not win anywhere. With SourceSwap it needs VWA 1 and a native store width; best per size −0.2% .. −65%.

### fused_ldaPadded (new variant)

- Kernels: the `pure_LdaPadded` winners built as fused GEMM kernels: Bias [s, B] + ScaleAlphaVec + hipblaslt_all activation, ActivationFuncCall true.
  - CompactLoopStore 1, so the pure-gemm store pass (#15650) exists. TailFolding / TDMStoreInst as in the winner. No runtime pure bit.
  - Called as the **pure GEMM problem**: bias / ScaleAlphaVec null, activation none, beta 0. LDA = LDB padded to 256 B.
- `logic/`: ExactLogic [M, N, 1, K] for the 10 sizes, same file name and format as the other variants.
- `tuning/`: the `pure_LdaPadded` tuning file converted to the fused problem type.
  - Every candidate is kept, with ActivationFuncCall true + CompactLoopStore true (candidates that became identical are merged; the header gives the counts). Group 1 = fused winner.
  - NOEPI call: the problem type carries Bias + SAV, so after the Tensile build edit each ClientParameters.ini to `use-bias=0`, `use-scaleAlphaVec=0`, `activation-enum-args=None`, `init-beta=Zero`.
- Numbers: the 11/27 Excel column "20261127 Winner (g04-2 gpu0) - 256B alignment (Fused GEMM kernel + Pure GEMM problem)".
  - Tensile client, GPU0, NOEPI call, 4 runs (fwd / rev × 2), median of rounds 1+.
  - In those runs the fused kernel is −0.0 .. −0.7% vs the pure winner for most sizes of categories 3–4. Category 1 is −6 .. −22%, because without a runtime pure bit the store pass is picked in the epilogue.

Category mean vs MAIDAS: **79.5%**.

| size (MxNxK) | LDA=LDB | sol | MAIDAS us | us | vs MAIDAS | gflops | kernel |
|---|---|---|---|---|---|---|---|
| 540528x7600x1008 | 1024 | 0 | 2886.03 | 3947.655 | 73.1% | 2097892 | retune winner + CompactLoopStore 1 |
| 721520x6032x1072 | 1152 | 1 | 3227.64 | 4568.915 | 70.6% | 2042309 | retune winner + CompactLoopStore 1 |
| 315952x3696x1424 | 1536 | 2 | 1153.90 | 1495.275 | 77.2% | 2224191 | retune winner + CompactLoopStore 1 |
| 11600x7936x6048 | 6144 | 3 | 338.04 | 409.855 | 82.5% | 2716888 | retune winner + CompactLoopStore 1 |
| 563008x2192x8080 | 8192 | 4 | 6000.28 | 7397.110 | 81.1% | 2696090 | retune winner + CompactLoopStore 1 |
| 411648x3248x5008 | 5120 | 5 | 4031.32 | 4882.595 | 82.6% | 2742746 | retune winner + CompactLoopStore 1 |
| 814128x5376x2912 | 2944 | 6 | 7758.79 | 9747.375 | 79.6% | 2615084 | retune winner + CompactLoopStore 1 |
| 573776x7936x6512 | 6528 | 7 | 17463.58 | 21087.850 | 82.8% | 2812264 | retune winner + CompactLoopStore 1 |
| 838752x5696x3584 | 3584 | 8 | 10095.91 | 12267.850 | 82.3% | 2791471 | retune winner + CompactLoopStore 1 |
| 168464x3200x6368 | 6400 | 9 | 2037.76 | 2436.915 | 83.6% | 2817408 | retune winner + CompactLoopStore 1 |

### Pure GEMM, LDA/LDB padded (`pure_LdaPadded/`; 11/12 description, see the 2026-11-27 update for the current files)

- `pure_LdaPadded/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: ExactLogic for the 10 sizes below, 9 solutions.
  Winners tuned as pure GEMM (no bias / ScaleAlphaVec / activation) with LDA = LDB = ceil(K/128)*128.
- `pure_LdaPadded/tuning/M<m>_N<n>_K<k>.yaml`: one Tensile tuning config per size with the full candidate search for that size
  (all tuning rounds merged into one file, including a ClusterDim / ClusterAIDMapping / WorkGroupMapping sweep in which
  cluster candidates use ClusterAIDMapping -2; identical solutions removed; the header comment lists the merged sets
  and the candidate count). Group 1 = winner, group 2 = previous logic kernel (logic_1109a).
  Pure GEMM, `Exact: [M, N, 1, K, M, M, LDA, LDB]` with LDA = LDB = ceil(K/128)*128,
  EnqueuesPerSync 400 / NumWarmups 160 / NumBenchmarks 5, RotatingBufferSize 384.

### Fused GEMM, LDA = LDB = K (`fused_ldaK/`)

- `fused_ldaK/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: ExactLogic for the 10 sizes below, 9 solutions.
  Winners tuned as fused GEMM (Bias (f32) + ScaleAlphaVec, activation none) with unpadded leading dimensions.
- `fused_ldaK/tuning/M<m>_N<n>_K<k>.yaml`: one Tensile tuning config per size with the full candidate search of the
  fused retune for that size (all candidate sets merged into one file, including a ClusterDim sweep; identical
  solutions removed; the header comment gives the candidate count). Group 1 = winner of the pure padded logic
  (previous winner), group 2 = previous logic kernel (logic_1109a).
  Fused GEMM, Bias (f32) + ScaleAlphaVec, activation none, ActivationFuncCall true,
  `Exact: [M, N, 1, K, M, M, K, K]` (LDA = LDB = K, LDC = LDD = M),
  EnqueuesPerSync 200 / NumWarmups 80 / NumBenchmarks 3, RotatingBufferSize 384.

## Results, pure GEMM, LDA/LDB padded (11/12 logic, superseded by the 2026-11-27 update above; Tensile client, GPU3, median of rounds 1+)

Category mean: gain vs previous **+1.6%**, vs MAIDAS **78.6% -> 79.8%**
(logic_1109a: 74.7%; 6 of 10 sizes have a new winner; vs MAIDAS = MAIDAS us / measured us).
Previous = winner of the previous pure padded logic of this directory; logic_1109a = previous logic kernel. All three
kernels of a size are measured in the same client run; if the previous winner measured faster it is kept.

| size (MxNxK) | LDA=LDB | sol | MAIDAS us | logic_1109a us | previous us | new us | gain vs previous | previous vs MAIDAS | new vs MAIDAS | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| 11600x7936x6048 | 6144 | 3 | 338.04 | 439.93 | 422.39 | 417.37 | +1.2% | 80.0% | 81.0% | new |
| 168464x3200x6368 | 6400 | 3 | 2037.76 | 2532.19 | 2459.32 | 2459.32 | +0.0% | 82.9% | 82.9% | same as previous |
| 315952x3696x1424 | 1536 | 2 | 1153.90 | 1631.13 | 1557.18 | 1518.32 | +2.6% | 74.1% | 76.0% | new |
| 411648x3248x5008 | 5120 | 5 | 4031.32 | 5032.19 | 4790.60 | 4790.60 | +0.0% | 84.2% | 84.2% | same as previous |
| 540528x7600x1008 | 1024 | 0 | 2886.03 | 4395.07 | 4090.05 | 3968.57 | +3.1% | 70.6% | 72.7% | new |
| 563008x2192x8080 | 8192 | 4 | 6000.28 | 7388.88 | 7141.75 | 7141.75 | +0.0% | 84.0% | 84.0% | same as previous |
| 573776x7936x6512 | 6528 | 7 | 17463.58 | 23132.10 | 21484.55 | 20794.85 | +3.3% | 81.3% | 84.0% | new |
| 721520x6032x1072 | 1152 | 1 | 3227.64 | 4878.06 | 4562.38 | 4490.00 | +1.6% | 70.7% | 71.9% | new |
| 814128x5376x2912 | 2944 | 6 | 7758.79 | 10297.35 | 9857.11 | 9455.81 | +4.2% | 78.7% | 82.1% | new |
| 838752x5696x3584 | 3584 | 8 | 10095.91 | 13496.80 | 12680.45 | 12680.45 | +0.0% | 79.6% | 79.6% | previous kept |

## Results, fused GEMM, LDA = LDB = K (`fused_ldaK/`; Tensile client, GPU0 and GPU3 (column), median of rounds 1+)

Category mean: gain vs previous **+2.4%**, vs MAIDAS **64.7% -> 66.2%**
(8 of 10 sizes have a new winner; the others keep the previous winner).
Fused GEMM: Bias (f32) + ScaleAlphaVec, activation none, LDA = LDB = K, LDC = LDD = M. Previous = winner of the
earlier pure padded logic, measured in the same client run as the new winner; a size keeps the previous winner
when it measured faster. Rows marked GPU0 come from one bench of all sizes on GPU0; rows marked GPU3 are the sizes
whose winner was re-selected afterwards, re-measured on GPU3 (compare gains, not absolute us, across GPUs).

| size (MxNxK) | sol | GPU | MAIDAS us | previous us | new us | gain vs previous | previous vs MAIDAS | new vs MAIDAS | winner |
|---|---|---|---|---|---|---|---|---|---|
| 11600x7936x6048 | 2 | GPU0 | 338.04 | 548.91 | 548.91 | +0.0% | 61.6% | 61.6% | kept |
| 168464x3200x6368 | 8 | GPU3 | 2037.76 | 2765.89 | 2761.78 | +0.1% | 73.7% | 73.8% | new |
| 315952x3696x1424 | 1 | GPU0 | 1153.90 | 1891.11 | 1803.51 | +4.9% | 61.0% | 64.0% | new |
| 411648x3248x5008 | 4 | GPU0 | 4031.32 | 6280.07 | 5959.90 | +5.4% | 64.2% | 67.6% | new |
| 540528x7600x1008 | 0 | GPU0 | 2886.03 | 5168.10 | 4987.73 | +3.6% | 55.8% | 57.9% | new |
| 563008x2192x8080 | 3 | GPU0 | 6000.28 | 9536.69 | 9536.69 | +0.0% | 62.9% | 62.9% | kept |
| 573776x7936x6512 | 6 | GPU0 | 17463.58 | 26489.40 | 25949.00 | +2.1% | 65.9% | 67.3% | new |
| 721520x6032x1072 | 1 | GPU0 | 3227.64 | 5543.49 | 5343.64 | +3.7% | 58.2% | 60.4% | new |
| 814128x5376x2912 | 5 | GPU0 | 7758.79 | 11624.10 | 11434.50 | +1.7% | 66.7% | 67.9% | new |
| 838752x5696x3584 | 7 | GPU3 | 10095.91 | 13119.10 | 12772.85 | +2.7% | 77.0% | 79.0% | new |

## Winner key parameters, pure GEMM, LDA/LDB padded (11/12 logic, superseded)

| size | sol | kernel | winner |
|---|---|---|---|
| 11600x7936x6048 | 3 | MT256x320x128, MIWT8_10, WG32_4_1, CD1_1, TPS None, SS1, VWA8, VWB2, SVW8, HPLR1, LDSSI1, TDMIM1, LPA8, LBSPPA2048, PLR1, CLS1, AG1, PGL2, PAP0, WGM16 | new |
| 168464x3200x6368 | 3 | MT256x320x128, MIWT8_10, WG32_4_1, CD1_1, TPS None, SS1, VWA8, VWB2, SVW8, HPLR1, LDSSI1, TDMIM1, LPA8, LBSPPA2048, PLR1, CLS1, AG1, PGL2, PAP0, WGM16 | same as previous |
| 315952x3696x1424 | 2 | MT256x320x128, MIWT8_10, WG32_4_1, CD1_1, TPS StreamK, SS1, VWA8, VWB2, SVW8, HPLR1, LDSSI1, TDMIM1, LPA8, LBSPPA2048, PLR1, CLS1, AG1, PGL0, PAP0, WGM16 | new |
| 411648x3248x5008 | 5 | MT256x256x128, MIWT8_8, WG32_4_1, CD1_1, TPS None, SS1, VWA8, VWB4, SVW8, HPLR2, LDSSI1, LDSSBR1, TDMIM0, LPA8, LBSPPA1024, PLR1, CLS0, AG0, PGL0, PAP0, WGM16 | same as previous |
| 540528x7600x1008 | 0 | MT256x320x128, MIWT8_10, WG32_4_1, CD1_1, TPS DataParallel, SS1, VWA8, VWB2, SVW8, HPLR2, LDSSI1, TDMIM1, LPA8, LBSPPA2048, PLR1, CLS1, AG1, PGL0, PAP0, WGM32 | new |
| 563008x2192x8080 | 4 | MT256x320x128, MIWT8_10, WG32_4_1, CD1_1, TPS None, SS1, VWA8, VWB2, SVW8, HPLR2, LDSSI1, TDMIM1, LPA8, LBSPPA2048, PLR1, CLS1, AG1, PGL1, PAP0, WGM8 | same as previous |
| 573776x7936x6512 | 7 | MT256x320x128, MIWT8_10, WG32_4_1, CD1_1, TPS StreamK, SS1, VWA4, VWB2, SVW4, HPLR1, LDSSI0, TDMIM0, LPA8, LBSPPA1024, PLR1, CLS1, AG1, PGL0, PAP0, WGM16 | new |
| 721520x6032x1072 | 1 | MT256x320x128, MIWT8_10, WG32_4_1, CD1_1, TPS StreamK, SS1, VWA8, VWB2, SVW8, HPLR2, LDSSI1, TDMIM1, LPA8, LBSPPA2048, PLR1, CLS1, AG1, PGL0, PAP0, WGM32 | new |
| 814128x5376x2912 | 6 | MT256x320x128, MIWT8_10, WG32_4_1, CD1_1, TPS None, SS1, VWA8, VWB2, SVW8, HPLR1, LDSSI1, TDMIM1, LPA8, LBSPPA2048, PLR1, CLS1, AG1, PGL0, PAP0, WGM32 | new |
| 838752x5696x3584 | 8 | MT256x288x64, MIWT8_9, WG32_4_1, CD4_4, TPS None, SS1, VWA8, VWB1, SVW8, HPLR0, LDSSI1, TDMIM0, LPA8, LBSPPA1024, PLR1, CLS1, AG1, PGL0, PAP0, WGM8 | previous kept |

## Winner key parameters, fused GEMM, LDA = LDB = K (`fused_ldaK/`)

| size | sol | kernel | winner |
|---|---|---|---|
| 11600x7936x6048 | 2 | MT256x320x128, MIWT8_10, WG32_4_1, CD1_1, TPS None, SS1, VWA8, VWB2, SVW8, HPLR1, LDSSI1, TDMIM1, LPA8, LBSPPA2048, PLR1, CLS1, AG1, PGL2, PAP0, WGM8 | kept |
| 168464x3200x6368 | 8 | MT256x320x128, MIWT8_10, WG32_4_1, CD1_1, TPS None, SS1, VWA8, VWB2, SVW8, HPLR2, LDSSI1, TDMIM1, LPA8, LBSPPA2048, PLR1, CLS1, AG1, PGL2, PAP0, WGM16 | new |
| 315952x3696x1424 | 1 | MT256x320x128, MIWT8_10, WG32_4_1, CD1_1, TPS StreamK, SS1, VWA8, VWB2, SVW8, HPLR2, LDSSI1, TDMIM1, LPA8, LBSPPA2048, PLR1, CLS1, AG1, PGL0, PAP0, WGM32 | new |
| 411648x3248x5008 | 4 | MT256x320x128, MIWT8_10, WG32_4_1, CD1_1, TPS None, SS1, VWA8, VWB2, SVW8, HPLR0, LDSSI1, TDMIM1, LPA8, LBSPPA2048, PLR1, CLS1, AG1, PGL0, PAP0, WGM16 | new |
| 540528x7600x1008 | 0 | MT256x320x128, MIWT8_10, WG32_4_1, CD1_1, TPS DataParallel, SS1, VWA8, VWB2, SVW8, HPLR2, LDSSI1, TDMIM1, LPA8, LBSPPA2048, PLR1, CLS1, AG1, PGL0, PAP1, WGM32 | new |
| 563008x2192x8080 | 3 | MT256x320x128, MIWT8_10, WG32_4_1, CD1_1, TPS None, SS1, VWA8, VWB2, SVW8, HPLR2, LDSSI1, TDMIM1, LPA8, LBSPPA2048, PLR1, CLS1, AG1, PGL1, PAP0, WGM8 | kept |
| 573776x7936x6512 | 6 | MT256x320x128, MIWT8_10, WG32_4_1, CD1_1, TPS StreamK, SS1, VWA8, VWB2, SVW8, HPLR0, LDSSI1, TDMIM1, LPA8, LBSPPA2048, PLR1, CLS1, AG1, PGL0, PAP0, WGM8 | new |
| 721520x6032x1072 | 1 | MT256x320x128, MIWT8_10, WG32_4_1, CD1_1, TPS StreamK, SS1, VWA8, VWB2, SVW8, HPLR2, LDSSI1, TDMIM1, LPA8, LBSPPA2048, PLR1, CLS1, AG1, PGL0, PAP0, WGM32 | new |
| 814128x5376x2912 | 5 | MT256x320x128, MIWT8_10, WG32_4_1, CD1_1, TPS None, SS1, VWA8, VWB2, SVW8, HPLR0, LDSSI1, TDMIM1, LPA8, LBSPPA2048, PLR1, CLS1, AG1, PGL0, PAP0, WGM8 | new |
| 838752x5696x3584 | 7 | MT256x256x128, MIWT8_8, WG32_4_1, CD1_1, TPS None, SS1, VWA8, VWB4, SVW8, HPLR2, LDSSI1, TDMIM0, LPA8, LBSPPA1024, PLR1, CLS0, AG1, PGL0, PAP0, WGM32 | new |

## Requirements / notes

- gfx1250 (`Device 73f0`), Tensile with TDM (TDMInst 3), TDMIterateMode, LDSSegmentInterleave, HalfPLR, ClusterDim and
  AdaptiveGemm support. TensileCreateLibrary --architecture=gfx1250 on each logic file: 0 rejects.
- The two tables differ in LDA alignment (with LDA = K, K*2 bytes not a multiple of 128 makes TDM loads go
  indirect) and in the fused epilogue, so the two variants can pick different kernels for the same size.
- The tables come from different GPUs and runs (pure: GPU3; fused: GPU0, plus GPU3 rows where marked); compare gains
  within a row, not absolute us across tables.
- `pure_LdaPadded/logic/`: 6 solution(s) (7 size(s)) use TDMIterateMode 1, which sets
  AssertFree0ElementMultiple 8: they are only selected when M % 8 == 0 (true for these exact sizes).
- `fused_ldaK/logic/`: 8 solution(s) (9 size(s)) use TDMIterateMode 1, which sets
  AssertFree0ElementMultiple 8: they are only selected when M % 8 == 0 (true for these exact sizes).
