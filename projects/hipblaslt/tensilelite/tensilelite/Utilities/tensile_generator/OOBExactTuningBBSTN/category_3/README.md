# OOB BBS TN exact tuning, category 3 (gfx1250, BF16 in/out, FP32 compute, TN)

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
- No winner changed (best: M7008 +0.40 % mean, min round +0.12 %). LSU2 is mostly rejected or VGPR-bound for these 4-wave 256-wide tiles.
- Mean %MAIDAS (this confirm) 88.3 %.

## 2026-12-13 update: retune on develop e08175b905f (`fused_ldaPadded/` logic + tuning)

- **Codegen**: origin/develop e08175b905f, no unmerged changes. It includes #17519, which makes ClusterAIDMapping -2 (per-AID cluster remap) work for any cluster count and padded grid.
- **Tuning** (Tensile client, GPU1, pure GEMM, beta 0, LDA = LDB = ceil(K/128)*128, LDC = LDD = ceil(M/128)*128, IcacheRotateCopies 16, no I$ flush, RotatingBufferSize 384, benchmark 0 dropped):
  - RULER = the 12/04 winner;
  - the full 12/04 candidate set and the 12/04 phase-2 rules (persistent DP/SK x PAP x ClusterDim);
  - new forks on up to 6 bases (category 4: 2-3): ClusterDim {1x1, 2x2, 4x2, 4x4, own (+2x1/1x2/4x1/1x4 for small grids)} x SourceSwap {0,1} x StoreVectorWidth {1,2,4,8} x TDMStoreInst {0,1} x ClusterAIDMapping {-1,-2};
  - ActivationFuncCall true; no GSU > 1, no TDMSplit.
- **Confirm**: RULER + top candidates, 3 interleaved rounds. Each candidate is measured as a pure kernel and as a fused kernel called as the pure problem (PureGemmCall [Pure]). A candidate replaces RULER only if the **fused kernel + pure problem** is >= 0.5 % faster in **every** round.
- This category: **5 of 10 sizes switched**; fused geomean **+1.31 %**; %MAIDAS (fused, mean) 86.0 % -> 87.1 %.
- `fused_ldaPadded/logic`: the fused build state of every winner (12/04 winners rebuilt on this codegen), ActivationFuncCall true, ExactLogic [M, N, 1, K], no name stamps / SolutionUID.
- `fused_ldaPadded/tuning/<size>.yaml`: the **full** candidate config as run, converted to the fused problem type. CompactLoopStore true; identical groups are merged; PureGemmCall [Pure]. It contains the previous (12/04) candidate set.
- Checks:
  - TensileCreateLibrary (gfx1250, every reject logged): 0 rejects, 0 codegen failures; the built kernel names are the measured fused kernels.
  - Every tuning yaml passes BenchmarkProcess.
  - Validation of the new winners (Tensile client, BoundsCheck, all elements): pure, fused EPI (bias + ScaleAlphaVec + relu, beta 1) and fused NOEPI (PureGemmCall Pure); real size and 1031/1032x517 x K {real, DepthU+1}; LDA = K and padded. 0 FAILED. DID_NOT_SATISFY_ASSERTS only on the M = 1031 rows of AF0EM > 1 kernels, by design.

| size (MxNxK) | MAIDAS us | 12/04 winner fused us | new fused us | fused +% | pure +% | %MAIDAS (fused) | winner |
|---|---|---|---|---|---|---|---|
| 4464x5968x6464 | 107.79 | 126.124 | 125.258 | +0.69% | +0.99% | 85.5% -> 86.1% | new |
| 4928x4848x7216 | 105.99 | 132.571 | 132.571 | +0.00% | +0.00% | 79.9% -> 79.9% | 12/04 winner (kept) |
| 5504x6096x5440 | 111.83 | 128.366 | 128.366 | +0.00% | +0.00% | 87.1% -> 87.1% | 12/04 winner (kept) |
| 6000x4928x7216 | 133.61 | 153.590 | 147.452 | +4.16% | +0.26% | 87.0% -> 90.6% | new |
| 6496x7056x5664 | 160.19 | 194.895 | 194.895 | +0.00% | +0.00% | 82.2% -> 82.2% | 12/04 winner (kept) |
| 7008x5808x6288 | 156.05 | 180.169 | 176.325 | +2.18% | +1.21% | 86.6% -> 88.5% | new |
| 7040x6912x6256 | 184.96 | 214.524 | 208.142 | +3.07% | +2.86% | 86.2% -> 88.9% | new |
| 7200x6304x5888 | 161.62 | 200.278 | 194.208 | +3.13% | +2.29% | 80.7% -> 83.2% | new |
| 7808x7088x5424 | 186.47 | 206.904 | 206.904 | +0.00% | +0.00% | 90.1% -> 90.1% | 12/04 winner (kept) |
| 7856x5120x7200 | 175.45 | 185.894 | 185.894 | +0.00% | +0.00% | 94.4% -> 94.4% | 12/04 winner (kept) |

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
  This category: **0 of 10 sizes switched**; all 10 keep the 11/27 winner.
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

Category mean vs MAIDAS: confirm pure **84.5%**, fused (same-run, pure call) **85.4%**; fused vs pure geomean -0.80% (Tensile client), -0.07% (NA hipblaslt-bench).

| size (MxNxK) | LDA=LDB | sol | MAIDAS us | confirm pure us | vs 11/27 winner | confirm vs MAIDAS | same-run pure us | same-run fused us | fused vs pure | fused vs MAIDAS | NA pure us | NA fused us | winner | key parameters (fused kernel) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4928x4848x7216 | 7296 | 0 | 105.99 | 134.404 | +0.00% | 78.9% | 132.168 | 132.810 | -0.48% | 79.8% | 147.808 | 148.916 | 11/27 winner (kept) | MT192x256x128, CD1_1, TPSN, CLS1, SIP1, LSI1 |
| 7040x6912x6256 | 6272 | 1 | 184.96 | 216.932 | +0.00% | 85.3% | 213.127 | 213.753 | -0.29% | 86.5% | 222.131 | 221.231 | 11/27 winner (kept) | MT256x256x128, CD2_1, TPSN, CLS1, SIP1, LSI1 |
| 6496x7056x5664 | 5760 | 2 | 160.19 | 202.286 | +0.00% | 79.2% | 199.477 | 199.194 | +0.14% | 80.4% | 220.192 | 218.645 | 11/27 winner (kept) | MT384x160x128, CD1_1, TPSN, CLS1, SIP1, LSI0 |
| 6000x4928x7216 | 7296 | 3 | 133.61 | 150.465 | +0.00% | 88.8% | 147.586 | 155.136 | -4.87% | 86.1% | 168.422 | 177.524 | 11/27 winner (kept) | MT192x320x128, CD4_4, TPSDP, CLS1, SIP1, LSI0 |
| 7008x5808x6288 | 6400 | 4 | 156.05 | 184.136 | +0.00% | 84.7% | 182.498 | 182.575 | -0.04% | 85.5% | 185.943 | 186.563 | 11/27 winner (kept) | MT320x256x128, CD2_1, TPSN, CLS1, SIP1, LSI0 |
| 7808x7088x5424 | 5504 | 5 | 186.47 | 210.441 | +0.00% | 88.6% | 206.335 | 208.515 | -1.05% | 89.4% | 232.020 | 227.941 | 11/27 winner (kept) | MT256x320x128, CD4_4, TPSN, CLS1, SIP1, LSI1 |
| 4464x5968x6464 | 6528 | 6 | 107.79 | 129.296 | +0.00% | 83.4% | 125.651 | 126.180 | -0.42% | 85.4% | 141.472 | 140.727 | 11/27 winner (kept) | MT224x256x128, CD2_2, TPSN, CLS1, SIP1, LSI1 |
| 7856x5120x7200 | 7296 | 7 | 175.45 | 195.159 | +0.00% | 89.9% | 191.464 | 191.835 | -0.19% | 91.5% | 215.671 | 214.599 | 11/27 winner (kept) | MT256x320x128, CD4_4, TPSN, CLS1, SIP1, LSI1 |
| 7200x6304x5888 | 5888 | 8 | 161.62 | 201.661 | +0.00% | 80.1% | 199.182 | 199.228 | -0.02% | 81.1% | 219.296 | 215.691 | 11/27 winner (kept) | MT240x256x128, CD2_1, TPSN, CLS1, SIP1, LSI1 |
| 5504x6096x5440 | 5504 | 9 | 111.83 | 129.576 | +0.00% | 86.3% | 126.150 | 126.965 | -0.64% | 88.1% | 145.793 | 145.683 | 11/27 winner (kept) | MT192x384x128, CD4_4, TPSN, CLS1, SIP1, LSI0 |

### Checks (CPU unless stated)

- TensileCreateLibrary --architecture=gfx1250 on each logic file (develop 1904ba4513e + #17162), every reject logged: pure 0 rejects, 0 codegen failures, fused 0 rejects, 0 codegen failures.
- Built pure states = the kernels benched in the confirm (names compared); built pure vs fused states differ only in CompactLoopStore / ActivationFuncCall / derived keys (+ the 2 replacements).
- Tuning: all 20 yamls of this category parse through Tensile's BenchmarkProcess parameter check; expanded group counts = header counts (11146 pure, 10470 fused groups).
- Validation (GPU, Tensile client, BoundsCheck 3, all elements, seed 1, beta 1): pure, fused EPI (bias + ScaleAlphaVec + relu) and fused NOEPI on the real size (cat 4: M=4096) and 1031/1032x517 × K {real, DepthU+1}, LDA = K and padded: 288 PASSED, 0 FAILED, 12 DID_NOT_SATISFY_ASSERTS (1031-row edge of AssertFree0ElementMultiple > 1 kernels, by design; the 1032 rows pass).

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

Category mean vs MAIDAS: **86.8%**.
The 11/12 us comes from the 11/12 table below (GPU3, older develop, different run), so it is a reference only, not a same-run gain.
The retune itself switched a winner only when it was >= 1% faster than the incumbent in the same client run on all 4 runs (fwd / rev × 2).

| size (MxNxK) | LDA=LDB | sol | MAIDAS us | 11/12 us | new us | vs 11/12 | new vs MAIDAS | winner | kernel |
|---|---|---|---|---|---|---|---|---|---|
| 4928x4848x7216 | 7296 | 0 | 105.99 | 133.13 | 131.03 | +1.6% | 80.9% | TF retune winner (fixfold 11/23) | MT192x256x128, MIWT12_4, MIWG1_4, CD1_1, TPS None, SS1, VWA4, VWB4, HPLR1, LSI1, TDMSI1, AG0, PGL0 |
| 7040x6912x6256 | 6272 | 1 | 184.96 | 214.93 | 214.17 | +0.4% | 86.4% | TF retune winner (fixfold 11/23) | MT256x256x128, MIWT8_8, MIWG2_2, CD2_1, TPS None, SS1, VWA8, VWB4, HPLR2, LSI1, TDMSI1, AG0, PGL0 |
| 6496x7056x5664 | 5760 | 2 | 160.19 | 203.07 | 197.14 | +3.0% | 81.3% | TF retune winner (fixfold 11/23) | MT384x160x128, MIWT6_10, MIWG4_1, CD1_1, TPS None, SS1, VWA2, VWB2, HPLR2, LSI0, TDMSI1, AG0, PGL0 |
| 6000x4928x7216 | 7296 | 3 | 133.61 | 150.60 | 146.41 | +2.9% | 91.3% | TF retune winner (fixfold 11/23) | MT192x320x128, MIWT12_5, MIWG1_4, CD4_4, TPS DataParallel, SS1, VWA4, VWB1, HPLR1, LSI0, TDMSI0, AG1, PGL2 |
| 7008x5808x6288 | 6400 | 4 | 156.05 | 189.06 | 181.93 | +3.9% | 85.8% | TF retune winner (fixfold 11/23) | MT320x256x128, MIWT10_8, MIWG2_2, CD2_1, TPS None, SS1, VWA2, VWB4, HPLR2, LSI0, TDMSI1, AG0, PGL0 |
| 7808x7088x5424 | 5504 | 5 | 186.47 | 205.98 | 196.91 | +4.6% | 94.7% | TF retune winner (fixfold 11/23) | MT256x320x128, MIWT8_10, MIWG2_2, CD4_4, TPS None, SS1, VWA8, VWB2, HPLR1, LSI1, TDMSI0, AG1, PGL2 |
| 4464x5968x6464 | 6528 | 6 | 107.79 | 131.79 | 123.88 | +6.4% | 87.0% | TF retune winner (fixfold 11/23) | MT224x256x128, MIWT14_4, MIWG1_4, CD2_2, TPS None, SS1, VWA2, VWB4, HPLR1, LSI1, TDMSI1, AG0, PGL2 |
| 7856x5120x7200 | 7296 | 7 | 175.45 | 189.09 | 192.29 | -1.7% | 91.2% | TF retune winner (fixfold 11/23) | MT256x320x128, MIWT8_10, MIWG2_2, CD4_4, TPS None, SS1, VWA8, VWB2, HPLR1, LSI1, TDMSI0, AG1, PGL2 |
| 7200x6304x5888 | 5888 | 8 | 161.62 | 203.58 | 201.07 | +1.2% | 80.4% | TF retune winner (fixfold 11/23) | MT240x256x128, MIWT15_4, MIWG1_4, CD2_1, TPS None, SS1, VWA1, VWB4, HPLR2, LSI1, TDMSI1, AG0, PGL0 |
| 5504x6096x5440 | 5504 | 9 | 111.83 | 129.62 | 125.30 | +3.4% | 89.2% | TF retune winner (fixfold 11/23) | MT192x384x128, MIWT12_6, MIWG1_4, CD4_4, TPS None, SS1, VWA4, VWB2, HPLR1, LSI0, TDMSI1, AG0, PGL2 |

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

Category mean vs MAIDAS: **84.5%**.

| size (MxNxK) | LDA=LDB | sol | MAIDAS us | us | vs MAIDAS | gflops | kernel |
|---|---|---|---|---|---|---|---|
| 4928x4848x7216 | 7296 | 0 | 105.99 | 133.718 | 79.3% | 2578522 | retune winner + CompactLoopStore 1 |
| 7040x6912x6256 | 6272 | 1 | 184.96 | 216.070 | 85.6% | 2817793 | retune winner + CompactLoopStore 1 |
| 6496x7056x5664 | 5760 | 2 | 160.19 | 201.018 | 79.7% | 2582991 | retune winner + CompactLoopStore 1 |
| 6000x4928x7216 | 7296 | 3 | 133.61 | 157.506 | 84.8% | 2709269 | retune winner + CompactLoopStore 1 |
| 7008x5808x6288 | 6400 | 4 | 156.05 | 184.288 | 84.7% | 2777577 | retune winner + CompactLoopStore 1 |
| 7808x7088x5424 | 5504 | 5 | 186.47 | 209.434 | 89.0% | 2866600 | retune winner + CompactLoopStore 1 |
| 4464x5968x6464 | 6528 | 6 | 107.79 | 128.034 | 84.2% | 2690047 | retune winner + CompactLoopStore 1 |
| 7856x5120x7200 | 7296 | 7 | 175.45 | 193.767 | 90.5% | 2989186 | retune winner + CompactLoopStore 1 |
| 7200x6304x5888 | 5888 | 8 | 161.62 | 201.467 | 80.2% | 2653036 | retune winner + CompactLoopStore 1 |
| 5504x6096x5440 | 5504 | 9 | 111.83 | 128.489 | 87.0% | 2841099 | retune winner + CompactLoopStore 1 |

### Pure GEMM, LDA/LDB padded (`pure_LdaPadded/`; 11/12 description, see the 2026-11-27 update for the current files)

- `pure_LdaPadded/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: ExactLogic for the 10 sizes below, 10 solutions.
  Winners tuned as pure GEMM (no bias / ScaleAlphaVec / activation) with LDA = LDB = ceil(K/128)*128.
- `pure_LdaPadded/tuning/M<m>_N<n>_K<k>.yaml`: one Tensile tuning config per size with the full candidate search for that size
  (all tuning rounds merged into one file, including a ClusterDim / ClusterAIDMapping / WorkGroupMapping sweep in which
  cluster candidates use ClusterAIDMapping -2; identical solutions removed; the header comment lists the merged sets
  and the candidate count). Group 1 = winner, group 2 = previous logic kernel (logic_1109a).
  Pure GEMM, `Exact: [M, N, 1, K, M, M, LDA, LDB]` with LDA = LDB = ceil(K/128)*128,
  EnqueuesPerSync 400 / NumWarmups 160 / NumBenchmarks 5, RotatingBufferSize 384.

### Fused GEMM, LDA = LDB = K (`fused_ldaK/`)

- `fused_ldaK/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: ExactLogic for the 10 sizes below, 10 solutions.
  Winners tuned as fused GEMM (Bias (f32) + ScaleAlphaVec, activation none) with unpadded leading dimensions.
- `fused_ldaK/tuning/M<m>_N<n>_K<k>.yaml`: one Tensile tuning config per size with the full candidate search of the
  fused retune for that size (all candidate sets merged into one file, including a ClusterDim sweep; identical
  solutions removed; the header comment gives the candidate count). Group 1 = winner of the pure padded logic
  (previous winner), group 2 = previous logic kernel (logic_1109a).
  Fused GEMM, Bias (f32) + ScaleAlphaVec, activation none, ActivationFuncCall true,
  `Exact: [M, N, 1, K, M, M, K, K]` (LDA = LDB = K, LDC = LDD = M),
  EnqueuesPerSync 400 / NumWarmups 160 / NumBenchmarks 3, RotatingBufferSize 384.

## Results, pure GEMM, LDA/LDB padded (11/12 logic, superseded by the 2026-11-27 update above; Tensile client, GPU3, median of rounds 1+)

Category mean: gain vs previous **+1.5%**, vs MAIDAS **83.4% -> 84.7%**
(logic_1109a: 76.8%; 7 of 10 sizes have a new winner; vs MAIDAS = MAIDAS us / measured us).
Previous = winner of the previous pure padded logic of this directory; logic_1109a = previous logic kernel. All three
kernels of a size are measured in the same client run; if the previous winner measured faster it is kept.

| size (MxNxK) | LDA=LDB | sol | MAIDAS us | logic_1109a us | previous us | new us | gain vs previous | previous vs MAIDAS | new vs MAIDAS | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| 4464x5968x6464 | 6528 | 6 | 107.79 | 144.04 | 131.79 | 131.79 | +0.0% | 81.8% | 81.8% | previous kept |
| 4928x4848x7216 | 7296 | 0 | 105.99 | 144.75 | 134.28 | 133.13 | +0.9% | 78.9% | 79.6% | new |
| 5504x6096x5440 | 5504 | 9 | 111.83 | 134.35 | 129.71 | 129.62 | +0.1% | 86.2% | 86.3% | new |
| 6000x4928x7216 | 7296 | 3 | 133.61 | 173.76 | 162.93 | 150.60 | +8.2% | 82.0% | 88.7% | new |
| 6496x7056x5664 | 5760 | 2 | 160.19 | 225.71 | 205.01 | 203.07 | +1.0% | 78.1% | 78.9% | new |
| 7008x5808x6288 | 6400 | 4 | 156.05 | 197.10 | 189.06 | 189.06 | +0.0% | 82.5% | 82.5% | previous kept |
| 7040x6912x6256 | 6272 | 1 | 184.96 | 260.22 | 215.00 | 214.93 | +0.0% | 86.0% | 86.1% | new |
| 7200x6304x5888 | 5888 | 8 | 161.62 | 210.84 | 203.58 | 203.58 | +0.0% | 79.4% | 79.4% | previous kept |
| 7808x7088x5424 | 5504 | 5 | 186.47 | 227.91 | 214.87 | 205.98 | +4.3% | 86.8% | 90.5% | new |
| 7856x5120x7200 | 7296 | 7 | 175.45 | 218.48 | 189.69 | 189.09 | +0.3% | 92.5% | 92.8% | new |

## Results, fused GEMM, LDA = LDB = K (`fused_ldaK/`; Tensile client, GPU0 and GPU3 (column), median of rounds 1+)

Category mean: gain vs previous **+3.4%**, vs MAIDAS **66.0% -> 68.3%**
(9 of 10 sizes have a new winner; the others keep the previous winner).
Fused GEMM: Bias (f32) + ScaleAlphaVec, activation none, LDA = LDB = K, LDC = LDD = M. Previous = winner of the
earlier pure padded logic, measured in the same client run as the new winner; a size keeps the previous winner
when it measured faster. Rows marked GPU0 come from one bench of all sizes on GPU0; rows marked GPU3 are the sizes
whose winner was re-selected afterwards, re-measured on GPU3 (compare gains, not absolute us, across GPUs).

| size (MxNxK) | sol | GPU | MAIDAS us | previous us | new us | gain vs previous | previous vs MAIDAS | new vs MAIDAS | winner |
|---|---|---|---|---|---|---|---|---|---|
| 4464x5968x6464 | 6 | GPU0 | 107.79 | 155.92 | 146.95 | +6.1% | 69.1% | 73.4% | new |
| 4928x4848x7216 | 0 | GPU0 | 105.99 | 186.69 | 186.69 | +0.0% | 56.8% | 56.8% | kept |
| 5504x6096x5440 | 9 | GPU3 | 111.83 | 137.25 | 137.24 | +0.0% | 81.5% | 81.5% | new |
| 6000x4928x7216 | 3 | GPU3 | 133.61 | 216.40 | 215.03 | +0.6% | 61.7% | 62.1% | new |
| 6496x7056x5664 | 2 | GPU0 | 160.19 | 282.13 | 275.23 | +2.5% | 56.8% | 58.2% | new |
| 7008x5808x6288 | 4 | GPU0 | 156.05 | 241.94 | 231.95 | +4.3% | 64.5% | 67.3% | new |
| 7040x6912x6256 | 1 | GPU0 | 184.96 | 308.09 | 300.02 | +2.7% | 60.0% | 61.6% | new |
| 7200x6304x5888 | 8 | GPU0 | 161.62 | 232.90 | 216.01 | +7.8% | 69.4% | 74.8% | new |
| 7808x7088x5424 | 5 | GPU0 | 186.47 | 278.18 | 263.70 | +5.5% | 67.0% | 70.7% | new |
| 7856x5120x7200 | 7 | GPU0 | 175.45 | 239.26 | 228.15 | +4.9% | 73.3% | 76.9% | new |

## Winner key parameters, pure GEMM, LDA/LDB padded (11/12 logic, superseded)

| size | sol | kernel | winner |
|---|---|---|---|
| 4464x5968x6464 | 6 | MT224x256x128, MIWT14_4, WG16_8_1, CD2_2, CAIDMn2, TPS None, SS1, VWA2, VWB4, SVW2, HPLR2, LDSSI1, TDMIM0, LPA8, LBSPPA512, PLR1, CLS1, AG1, PGL0, PAP0, WGM8 | previous kept |
| 4928x4848x7216 | 0 | MT192x256x128, MIWT12_4, WG16_8_1, CD1_1, TPS None, SS1, VWA4, VWB4, SVW4, HPLR0, LDSSI1, TDMIM0, LPA8, LBSPPA1024, PLR1, CLS1, AG1, PGL0, PAP0, WGM16 | new |
| 5504x6096x5440 | 9 | MT192x384x128, MIWT12_6, WG16_8_1, CD4_4, TPS None, SS1, VWA4, VWB2, SVW4, HPLR1, LDSSI0, TDMIM0, LPA8, LBSPPA1024, PLR1, CLS1, AG1, PGL2, PAP0, WGM8 | new |
| 6000x4928x7216 | 3 | MT192x320x128, MIWT12_5, WG16_8_1, CD4_4, TPS None, SS1, VWA4, VWB1, SVW4, HPLR1, LDSSI0, TDMIM0, LPA8, LBSPPA1024, PLR1, CLS1, AG1, PGL0, PAP0, WGM8 | new |
| 6496x7056x5664 | 2 | MT384x160x128, MIWT6_10, WG64_2_1, CD1_1, TPS None, SS1, VWA2, VWB2, SVW2, HPLR2, LDSSI0, TDMIM0, LPA8, LBSPPA512, PLR1, CLS0, AG1, PGL0, PAP0, WGM32 | new |
| 7008x5808x6288 | 4 | MT320x256x128, MIWT10_8, WG32_4_1, CD1_1, TPS None, SS1, VWA2, VWB4, SVW2, HPLR2, LDSSI0, TDMIM0, LPA8, LBSPPA512, PLR1, CLS1, AG1, PGL2, PAP0, WGM16 | previous kept |
| 7040x6912x6256 | 1 | MT256x256x128, MIWT8_8, WG32_4_1, CD2_1, TPS None, SS1, VWA8, VWB4, SVW8, HPLR2, LDSSI1, TDMIM1, LPA8, LBSPPA2048, PLR1, CLS0, AG1, PGL2, PAP0, WGM8 | new |
| 7200x6304x5888 | 8 | MT160x384x128, MIWT10_6, WG16_8_1, CD1_1, TPS None, SS1, VWA2, VWB2, SVW2, HPLR1, LDSSI0, TDMIM0, LPA8, LBSPPA512, PLR1, CLS1, AG1, PGL0, PAP0, WGM8 | previous kept |
| 7808x7088x5424 | 5 | MT256x320x128, MIWT8_10, WG32_4_1, CD4_4, CAIDMn2, TPS None, SS1, VWA8, VWB2, SVW8, HPLR1, LDSSI1, TDMIM0, LPA8, LBSPPA1024, PLR1, CLS0, AG1, PGL2, PAP0, WGM8 | new |
| 7856x5120x7200 | 7 | MT256x320x128, MIWT8_10, WG32_4_1, CD4_4, CAIDMn2, TPS None, SS1, VWA8, VWB2, SVW8, HPLR2, LDSSI1, TDMIM1, LPA8, LBSPPA2048, PLR1, CLS1, AG1, PGL2, PAP0, WGM8 | new |

## Winner key parameters, fused GEMM, LDA = LDB = K (`fused_ldaK/`)

| size | sol | kernel | winner |
|---|---|---|---|
| 4464x5968x6464 | 6 | MT224x256x128, MIWT14_4, WG16_8_1, CD2_2, CAIDMn2, TPS None, SS0, VWA2, VWB4, SVW8, HPLR1, LDSSI0, TDMIM0, LPA8, LBSPPA512, PLR1, CLS0, AG1, PGL0, PAP0, WGM8 | new |
| 4928x4848x7216 | 0 | MT192x256x128, MIWT12_4, WG16_8_1, CD1_1, TPS None, SS1, VWA4, VWB4, SVW4, HPLR0, LDSSI1, TDMIM0, LPA8, LBSPPA1024, PLR1, CLS1, AG1, PGL0, PAP0, WGM8 | kept |
| 5504x6096x5440 | 9 | MT192x384x128, MIWT12_6, WG16_8_1, CD4_4, TPS None, SS1, VWA4, VWB2, SVW4, HPLR1, LDSSI0, TDMIM0, LPA8, LBSPPA1024, PLR1, CLS1, AG1, PGL2, PAP0, WGM8 | new |
| 6000x4928x7216 | 3 | MT192x320x128, MIWT12_5, WG16_8_1, CD1_1, TPS DataParallel, SS1, VWA4, VWB1, SVW4, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA1024, PLR1, CLS1, AG1, PGL0, PAP0, WGM8 | new |
| 6496x7056x5664 | 2 | MT384x160x128, MIWT6_10, WG64_2_1, CD1_1, TPS None, SS0, VWA2, VWB2, SVW8, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA512, PLR1, CLS1, AG1, PGL0, PAP0, WGM16 | new |
| 7008x5808x6288 | 4 | MT320x256x128, MIWT10_8, WG32_4_1, CD2_1, CAIDMn2, TPS DataParallel, SS0, VWA2, VWB4, SVW8, HPLR1, LDSSI0, TDMIM0, LPA8, LBSPPA512, PLR1, CLS1, AG1, PGL2, PAP0, WGM16 | new |
| 7040x6912x6256 | 1 | MT256x256x128, MIWT8_8, WG32_4_1, CD1_1, TPS None, SS1, VWA8, VWB4, SVW8, HPLR1, LDSSI1, TDMIM1, LPA8, LBSPPA2048, PLR1, CLS1, AG1, PGL2, PAP0, WGM8 | new |
| 7200x6304x5888 | 8 | MT240x256x128, MIWT15_4, WG16_8_1, CD2_1, TPS None, SS0, VWA1, VWB4, SVW8, HPLR2, LDSSI0, TDMIM0, LPA8, LBSPPA256, PLR1, CLS0, AG0, PGL0, PAP0, WGM8 | new |
| 7808x7088x5424 | 5 | MT256x320x128, MIWT8_10, WG32_4_1, CD2_1, TPS StreamK, SS1, VWA8, VWB2, SVW8, HPLR2, LDSSI0, TDMIM1, LPA8, LBSPPA2048, PLR1, CLS1, AG1, PGL2, PAP0, WGM16 | new |
| 7856x5120x7200 | 7 | MT256x320x128, MIWT8_10, WG32_4_1, CD2_1, TPS StreamK, SS1, VWA8, VWB2, SVW8, HPLR2, LDSSI1, TDMIM1, LPA8, LBSPPA2048, PLR1, CLS1, AG1, PGL2, PAP0, WGM8 | new |

## Requirements / notes

- gfx1250 (`Device 73f0`), Tensile with TDM (TDMInst 3), TDMIterateMode, LDSSegmentInterleave, HalfPLR, ClusterDim and
  AdaptiveGemm support. TensileCreateLibrary --architecture=gfx1250 on each logic file: 0 rejects.
- The two tables differ in LDA alignment (with LDA = K, K*2 bytes not a multiple of 128 makes TDM loads go
  indirect) and in the fused epilogue, so the two variants can pick different kernels for the same size.
- The tables come from different GPUs and runs (pure: GPU3; fused: GPU0, plus GPU3 rows where marked); compare gains
  within a row, not absolute us across tables.
- `pure_LdaPadded/logic/`: 2 solution(s) (2 size(s)) use TDMIterateMode 1, which sets
  AssertFree0ElementMultiple 8: they are only selected when M % 8 == 0 (true for these exact sizes).
- `fused_ldaK/logic/`: 3 solution(s) (3 size(s)) use TDMIterateMode 1, which sets
  AssertFree0ElementMultiple 8: they are only selected when M % 8 == 0 (true for these exact sizes).
