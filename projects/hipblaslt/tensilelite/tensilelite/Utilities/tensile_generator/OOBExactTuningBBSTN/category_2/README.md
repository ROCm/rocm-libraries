# OOB BBS TN exact tuning, category 2 (gfx1250, BF16 in/out, FP32 compute, TN)

Only `fused_ldaPadded/` is kept (logic + tuning configs). `pure_LdaPadded/` and `fused_ldaK/` were removed on 2026-12-08;
the sections below that describe them are history (last version: commit 8b3eaa0a327). The logic file holds only the 10 sizes of this
category, use the fused problem type (Bias + ScaleAlphaVec, ActivationFuncCall true on every solution), and key
ExactLogic on [M, N, 1, K] only (no strides).

## 2026-12-14 update: LocalSplitU / LDSSegment fork retune, 1 of 10 sizes changed (`fused_ldaPadded/` logic + tuning)

- **Codegen**: develop 54619ebbb9a + #17758 (c126a266e51, pure-gemm bit) + #17665 (b3fecbcfaaa) + #17751 (501eecbbdac).
- **New forks** (appended to `tuning/<size>.yaml`, the previous full set is kept): LocalSplitU {1,2} (4-wave bases: MIWaveGroup halved, MIWaveTile
  doubled or kept; LSU2 + SourceSwap 0 needs StoreVectorWidth <= VectorWidthA -> SVW = VWA or SourceSwap 1) x (LDSSegmentInterleave,
  LDSSegmentBRotate) {(0,0),(1,0),(1,1)} (LSI1 also with the active tensor's VectorWidth = MIWaveTile) x ClusterDim [x ClusterAIDMapping {-1,-2}].
- **Method**: fused kernels benched as the pure problem (`PureGemmCall: [Pure]`), I$ rotation 16, RotatingBufferSize 384, LDA/LDB/LDC/LDD padded,
  MEAN; 3 interleaved confirm rounds vs the current winner, replace only with >= +0.5 % in every round (> +1 % if AssertFree0ElementMultiple > 1).
- **2016x6112x4608**: 39.573 -> 38.888 us (+1.76 %; rounds +2.0 / +1.2 / +2.2 %), %MAIDAS 92.7 % -> 94.3 %. Change: MIWaveGroup 2x2 -> 4x1
  (MIWaveTile 8x6 -> 4x12, same MT 256x192), LDSSegmentInterleave 0 -> 1 + LDSSegmentBRotate 1, VWA/SVW 8 -> 4, SourceSwap 1 -> 0, HalfPLR 1 -> 2,
  ClusterAIDMapping -2 -> -1, AssertFree0ElementMultiple 8 -> 1. WHY: 4x1 waves share B; LSI + B-rotate put the two B halves in different
  64 KB LDS segments so the 4 waves' B reads stop colliding. Validation: 20 PASSED, 0 FAILED. TensileCreateLibrary: 0 rejects.
- The other 9 sizes keep their winner (LSU2 forks were 5-11 % slower on M464 / M544; LSI forks within +-0.3 % elsewhere).
- Mean %MAIDAS (this confirm) 75.9 % -> 76.1 %.

## 2026-12-13 update: retune v3 on develop + full pure bit + #17665 + #17751, 4 of 10 sizes changed (`fused_ldaPadded/` logic + tuning)

- **Codegen**: develop 87bffb55637 + purebit_persistent (f0b6b87b448: pure-gemm kernarg bit in persistent / OutputPeerD / grouped / MBSK kernels)
  + #17665 (6f438b6525e, no DsSpread in loops without local-read prefetch) + #17751 (501eecbbdac, gfx1250 TDM prologue reorder).
- **Tuning in the delivered form**: FUSED kernels (Bias [s,B] + ScaleAlphaVec + hipblaslt_all, ActivationFuncCall true, CompactLoopStore true)
  benched as the pure problem (`PureGemmCall: [Pure]`), so the fused kernel's code size counts under I$ rotation 16 (RotatingBufferSize 384,
  LDA/LDB/LDC/LDD padded, MEAN of benchmarks 1..2). `tuning/<size>.yaml` = the full set as run: the previous full set + new forks on up to
  6 bases: ClusterDim x SourceSwap x StoreVectorWidth x {TDMStoreInst 0 + AdaptiveGemm 1/0, TDMStoreInst 1} (+ StoreRemap, ClusterAIDMapping),
  LDS knobs for category 2 (PrefetchLocalRead / HalfPLR / 1LDSBuffer / LdsPad / LdsBlockSizePerPad / TransposeLDS / LocalReadVectorWidth /
  DepthU / VectorWidthA), tile shapes for M832 / M608 / M720.
- **Selection**: 3 interleaved confirm rounds against the current winner (REF: the 12/11 update-2 pick where there is one, else update 1),
  >= +0.5 % in every round. Validation of the changed winners (fused EPI + NOEPI, all elements, real size + 1031/1032x517 at K and DU+1,
  LDA = K / padded): 0 FAILED. TensileCreateLibrary: 0 rejects; built kernel names equal the benched ones.
- Category geomean +0.61% vs REF; mean %MAIDAS 75.4% -> 75.8%.

### Results (GPU1, 2026-12-13; Tensile client, I$ rotation 16, fused kernel + pure problem, MEAN; + = faster)

| size (MxNxK) | MAIDAS us | REF | new winner | REF -> new us (gain; 3 rounds) | %MAIDAS | key change |
|---|---|---|---|---|---|---|
| 544x1728x7488 | 8.71 | RP | (keep) | 15.744 -> 15.744 (+0.00%; +0.0%, +0.0%, +0.0%) | 55.3% -> 55.3% | - |
| 464x1872x6736 | 7.99 | RD | T2629 | 12.645 -> 12.460 (+1.48%; +1.7%, +1.4%, +1.4%) | 63.2% -> 64.1% | LSI: 0->1; SIP: 1->0 |
| 7056x896x1248 | 7.25 | RD | T1441 | 11.507 -> 11.193 (+2.80%; +3.1%, +2.7%, +2.6%) | 63.0% -> 64.8% | CD: 4x4->4x2; HPLR: 0->1; LSI: 0->1; SS: 1->0; SVW: 4->8; SIP: 1->0 |
| 4176x4048x752 | 10.63 | RD | T243 | 16.174 -> 16.076 (+0.61%; +0.6%, +0.5%, +0.7%) | 65.7% -> 66.1% | HPLR: 1->2; PGL2: 0->2 |
| 3760x1168x2176 | 8.33 | RP | T993 | 11.867 -> 11.722 (+1.23%; +1.3%, +0.8%, +1.6%) | 70.2% -> 71.0% | CD: 4x4->4x2; LSI: 0->1; SS: 1->0; SVW: 4->8; MT [MIWT,MIWG]: 128x80x128 [4, 5, 2, 1]->128x160x128 [4, 5, 2, 2] |
| 2960x1792x8176 | 28.32 | RD | (keep) | 34.438 -> 34.438 (+0.00%; +0.0%, +0.0%, +0.0%) | 82.2% -> 82.2% | - |
| 1744x5376x4096 | 25.85 | RD | (keep) | 30.486 -> 30.486 (+0.00%; +0.0%, +0.0%, +0.0%) | 84.8% -> 84.8% | - |
| 6128x4784x3504 | 67.70 | RD | (keep) | 76.612 -> 76.612 (+0.00%; +0.0%, +0.0%, +0.0%) | 88.4% -> 88.4% | - |
| 6592x2592x3296 | 37.51 | RP | (keep) | 42.208 -> 42.208 (+0.00%; +0.0%, +0.0%, +0.0%) | 88.9% -> 88.9% | - |
| 2016x6112x4608 | 36.67 | RD | (keep) | 39.685 -> 39.685 (+0.00%; +0.0%, +0.0%, +0.0%) | 92.4% -> 92.4% | - |

## 2026-12-11 update 2: prologue-reorder codegen, 3 of 10 sizes changed (`fused_ldaPadded/` logic + tuning)

- **Codegen**: develop 67edf03bb1d + the NLL no-DsSpread fix + the gfx1250 TDM prologue reorder (branch users/mengzcai/prologue_c125:
  PrefetchGL2 address setup and LDS read/write address VALU emitted after the first TDM load; no dead WG-unit WGM / WGMXCC blocks in cluster
  kernels). On this codegen the 10 delivered 12/11 winners of this category are +1.16 % geomean faster than on develop + NLL fix (all 10 faster
  in 3/3 rounds; %MAIDAS 74.0 % -> 74.9 %, same method as below).
- **Candidates** (appended as an extra section to `tuning/<size>.yaml` of the changed sizes): 12 bases per size (12/11 winner, 12/04 winner,
  12/11 tuning top 10) x ClusterDim {own, 1x1, 2x2, 4x2, 4x4 (+2x1, 1x2, 4x1, 1x4 for category 1 / small grids)} x ClusterAIDMapping {-1, -2}.
- **Selection (delivered form)**: fused kernel + pure problem (`PureGemmCall: [Pure]`), I$ rotation 16, RotatingBufferSize 384, MEAN of
  benchmarks 1..4, 3 interleaved rounds against the 12/11 winner in the same client run; a candidate replaces it only with >= 0.5 % mean and all
  3 rounds > 0. Re-confirmed on the final codegen (numbers below). No size moves back to ClusterAIDMapping -2.
- `fused_ldaPadded/logic`: only the changed sizes' solutions replaced (same SolutionIndex), fused build state, name stamps / SolutionUID dropped,
  ActivationFuncCall true. TensileCreateLibrary: 0 rejects, 0 codegen failures; built kernel names equal the benched / validated ones.
- Validation (Tensile client, BoundsCheck GuardPageBack, all elements) of all 20 winners of categories 1-2 on the final codegen: fused EPI
  (bias + ScaleAlphaVec + relu, beta 1) and fused NOEPI (pure call) on the real size and 1031/1032x517 at K = real, DepthU+1, DepthU/2+3,
  LDA = K / padded: 0 FAILED (DID_NOT_SATISFY_ASSERTS only on the M = 1031 rows of the AF0EM>1 kernels of M1744 / M2016, as before).

### Results (GPU2, 2026-12-11; Tensile client, I$ rotation 16, fused kernel + pure problem, MEAN; + = faster)

| size (MxNxK) | MAIDAS us | 12/11 winner | new winner | 12/11 -> new us (gain; 3 rounds) | %MAIDAS | key change |
|---|---|---|---|---|---|---|
| 6592x2592x3296 | 37.51 | B1:N2:PGR2:PGL1s:PLB0:CD4x1 | T4:B1:N2:PGR2:PGL0:PLB0:CD4x1 | 42.798 -> 42.278 (+1.23%; +0.9%, +1.3%, +1.5%) | 87.6% -> 88.7% | PGL2: 1->0 |
| 3760x1168x2176 | 8.33 | W:N1:CD4x4:SS0:SVW8:SI1 | 12/04 winner (R1204) | 11.837 -> 11.731 (+0.90%; +0.8%, +1.0%, +1.0%) | 70.4% -> 71.0% | SS: 0->1; SVW: 8->4 (TDMStoreInst LDS pad 8->0) |
| 544x1728x7488 | 8.71 | RULER (12/04) | T7:F2472 | 15.901 -> 15.797 (+0.65%; +0.7%, +0.6%, +0.7%) | 54.8% -> 55.1% | LDSSegmentInterleave: 0->1; SIP: 1->0 |

The other 7 sizes keep the 12/11 winner.

## 2026-12-11 update 1: retune with I$ code-object rotation on develop + the NLL no-DsSpread fix (`fused_ldaPadded/` logic + tuning)

- **Codegen**: develop 4ee45ec3def + the NLL/NGLL no-DsSpread fix (ba6bba964c2, branch users/mengzcai/nll_no_dsspread_1210). develop already has
  TailFolding, persistent + TailFolding, the pure-GEMM runtime bit (#17324), SIP MODE, #16961, the TDMStoreInst LDS pad (#16679), #17184 and #17427.
  No other codegen change.
- **Setup**: LDA = LDB = ceil(K/128)*128 and LDC = LDD = ceil(M/128)*128 (256 B aligned D). Tensile client with **I$ code-object rotation**
  (IcacheRotateCopies 16: every launch runs from another copy of the code object, i.e. a new PC; no I$ flush anywhere), RotatingBufferSize 384.
  The client resolves each rotation copy's kernel handle on its first use inside the timed loop of benchmark 0, so benchmark 0 is always
  dropped (tuning: NumBenchmarks 3, confirm: 5; time = MEAN of the remaining benchmarks). Measured: benchmark 0 / mean(benchmarks 1..) is
  -0.13..+0.08 % (median per size), so the bias is small, but it is excluded anyway. GPU1 of g04-2; perf_setup_BPC21 was not applied after the
  last reboot, so compare only within a run (every run holds the RULER).
- **Tuning (winner selection)**: PURE kernels on the pure problem type, one client run per size. Candidates (`tuning/<size>.yaml`, 22963 fused
  groups in this category after the conversion): RULER (the 12/04 winner) + the full 12/04 candidate set + the 12/04 phase-2 candidates + new forks
  on up to 6 base structures: ClusterDim {1x1, 2x2, 4x2, 4x4} (+ 2x1/1x2/4x1/1x4 for category 1 and small grids) x SourceSwap {0, 1} x
  StoreVectorWidth {1, 2, 4, 8} x TDMStoreInst {0, 1} (TDMSI1 gets the #16679 LDS pad). Category 2 also: PrefetchGlobalRead {1, 2} x
  PrefetchGL2 {0, 1, 2} x TDMPlusLdsBuf {0, 1} x ClusterDim {own, 1x1, 2x2}; LSU2 with 128x64 / 64x128 / 128x128 tiles for M464 / M544;
  persistent DataParallel / StreamK and tiles with <= 512 WGs (256x320, 320x256, 256x288, 288x256) for M6128.
  TDMPlusLdsBuf 1 (third LDS buffer) is forced back to 0 by develop (Solution.py: unresolved cross-wave race), so no triple-buffer kernel exists.
  ActivationFuncCall true everywhere; no GlobalSplitU > 1, TDMSplit or 8-wave workgroups (old hang / launch rules).
- **Confirm**: RULER + the top 4 distinct kernels of the tuning run (+ the best new-fork kernel when within 5 %), 3 interleaved rounds
  (forward / reverse / forward order), each round (a) the PURE kernels on the pure problem and (b) the same groups as FUSED kernels
  (fused problem type, CompactLoopStore true, AFC1) called as the pure problem through BenchmarkFinalParameters `PureGemmCall: [Pure]`
  (PureGemmArgBit 1 checked; persistent kernels report capability 0 and run the full fused epilogue).
  A candidate replaces RULER only if the pure gain is >= 1 % on the 3-round mean with all 3 rounds > 0, **and** the fused gain is >= 0.5 %
  with all 3 rounds > 0 (the delivered kernel is the fused one). Among those the best pure mean wins.
- **This category: 3 of 10 sizes changed.** Mean %MAIDAS, fused kernel + pure problem: 73.9% -> 74.4%; pure kernel + pure problem: 72.4% -> 74.4%.
  Geomean gain vs the 12/04 winner: fused + pure +0.59%, pure + pure +2.65% (+ = faster).
- `fused_ldaPadded/logic`: the fused build state of each winner on this codegen (12/04 winners rebuilt where kept), name stamps / SolutionUID
  dropped, ActivationFuncCall true. TensileCreateLibrary on this tree: 0 rejects, 0 codegen failures; the built kernel names equal the benched ones.
  M4176 / M7056 keep the 12/04 fused replacement (winner + HalfPLR 1 / LDSSegmentInterleave 0): the winner's fused codegen still fails
  ("Failed to generate assembly").
- `fused_ldaPadded/tuning/<size>.yaml`: the full candidate config as run, converted to the fused problem type (CompactLoopStore true, AFC1, groups
  that became identical merged), with `PureGemmCall: [Pure]` so that a Tensile run benches the fused kernels as the pure problem, and the
  I$ rotation settings above. All files parse through Tensile's BenchmarkProcess.
- Validation of every changed winner (GPU1, Tensile client, BoundsCheck GuardPageBack, all elements): pure (beta 1), fused EPI (bias +
  ScaleAlphaVec + relu, beta 1) and fused NOEPI (pure call) on the real size and 1031/1032x517 at K = real K and DepthU+1, each with
  LDA = K / LDC = M and padded: 0 FAILED (DID_NOT_SATISFY_ASSERTS only on M = 1031 rows of AF0EM>1 kernels; their 1032 rows pass).

### Results (GPU1, 2026-12-11; Tensile client, I$ rotation 16, MEAN; + = faster)

| size (MxNxK) | MAIDAS us | 12/04 winner (RULER) | new winner | pure kernel + pure problem: RULER -> new us (gain; 3 rounds) | fused kernel + pure problem: RULER -> new us (gain; 3 rounds) | %MAIDAS fused+pure old -> new | key change |
|---|---|---|---|---|---|---|---|
| 464x1872x6736 | 7.99 | 64x64 CD4x4 SS1 SVW1 TDMSI1 | RULER (kept) | 12.680 -> 12.680 (+0.00%; +0.0%, +0.0%, +0.0%) | 12.807 -> 12.807 (+0.00%; +0.0%, +0.0%, +0.0%) | 62.4% -> 62.4% | - |
| 544x1728x7488 | 8.71 | 64x64 CD1x4 SS1 SVW1 TDMSI1 | RULER (kept) | 15.897 -> 15.897 (+0.00%; +0.0%, +0.0%, +0.0%) | 16.044 -> 16.044 (+0.00%; +0.0%, +0.0%, +0.0%) | 54.3% -> 54.3% | - |
| 1744x5376x4096 | 25.85 | 256x160 CD1x4 SS1 SVW8 TDMSI0 | RULER (kept) | 30.396 -> 30.396 (+0.00%; +0.0%, +0.0%, +0.0%) | 30.644 -> 30.644 (+0.00%; +0.0%, +0.0%, +0.0%) | 84.3% -> 84.3% | - |
| 2016x6112x4608 | 36.67 | 256x192 CD4x4 SS1 SVW8 TDMSI0 | F215 | 40.870 -> 40.382 (+1.21%; +1.1%, +1.4%, +1.1%) | 40.766 -> 39.760 (+2.53%; +1.6%, +4.5%, +1.5%) | 90.0% -> 92.2% | TDMSI: 0->1; CLS: 1->0; MIWT: 16x3/1x4->8x6/2x2 |
| 2960x1792x8176 | 28.32 | 192x112 CD4x4 SS0 SVW8 TDMSI1 | RULER (kept) | 34.881 -> 34.881 (+0.00%; +0.0%, +0.0%, +0.0%) | 35.230 -> 35.230 (+0.00%; +0.0%, +0.0%, +0.0%) | 80.4% -> 80.4% | - |
| 3760x1168x2176 | 8.33 | 128x80 CD4x4 SS1 SVW4 TDMSI1 | W:N1:CD4x4:SS0:SVW8:SI1 | 12.954 -> 11.848 (+9.34%; +9.5%, +9.4%, +9.1%) | 12.090 -> 11.924 (+1.39%; +1.5%, +1.1%, +1.6%) | 68.9% -> 69.8% | SS: 1->0; SVW: 4->8 |
| 4176x4048x752 | 10.63 | 256x320 CD2x2 SS1 SVW8 TDMSI0 | RULER (kept) | 18.051 -> 18.051 (+0.00%; +0.0%, +0.0%, +0.0%) | 16.214 -> 16.214 (+0.00%; +0.0%, +0.0%, +0.0%) | 65.6% -> 65.6% | - |
| 6128x4784x3504 | 67.70 | 256x256 CD4x4 SS1 SVW8 TDMSI0 | RULER (kept) | 77.331 -> 77.331 (+0.00%; +0.0%, +0.0%, +0.0%) | 78.035 -> 78.035 (+0.00%; +0.0%, +0.0%, +0.0%) | 86.8% -> 86.8% | - |
| 6592x2592x3296 | 37.51 | 256x288 CD4x1 SS1 SVW8 TDMSI1 | B1:N2:PGR2:PGL1s:PLB0:CD4x1 | 49.590 -> 42.235 (+17.42%; +18.1%, +16.6%, +17.6%) | 44.250 -> 43.394 (+1.97%; +1.9%, +1.8%, +2.3%) | 84.8% -> 86.4% | TDMSI: 1->0; CLS: 0->1; SIP: 0->1 |
| 7056x896x1248 | 7.25 | 128x224 CD4x4 SS1 SVW4 TDMSI1 | RULER (kept) | 11.360 -> 11.360 (+0.00%; +0.0%, +0.0%, +0.0%) | 11.767 -> 11.767 (+0.00%; +0.0%, +0.0%, +0.0%) | 61.6% -> 61.6% | - |

## 2026-12-04 update (superseded by the 2026-12-11 update above): phase-1 retune on develop + #17162 (`pure_LdaPadded/` and `fused_ldaPadded/` logic + tuning)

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
  This category: **2 of 10 sizes switched**, the rest keep the 11/27 winner.
- `pure_LdaPadded/logic`: the 10 winners, fused problem type, ActivationFuncCall true, ExactLogic [M, N, 1, K], same treatment as 11/27 (name stamps / SolutionUID dropped).
- `fused_ldaPadded/logic`: the same winners built as fused GEMM kernels (Bias [s, B] + ScaleAlphaVec + hipblaslt_all), CompactLoopStore 1, ActivationFuncCall true.
- `pure_LdaPadded/tuning/<size>.yaml`: the **full** phase-1 candidate config exactly as run (group 1 = RULER; header gives the counts).
  `fused_ldaPadded/tuning/<size>.yaml`: the same candidates converted to the fused problem type (CompactLoopStore true, ActivationFuncCall true; candidates that became identical are merged).

- **4176x4048x752 / 7056x896x1248**: the winner's codegen fails for the fused problem type on this tree (same develop SGPR-pool failure as 11/26).
  As on 11/26, both logic variants (the files are the fused problem type) use the replacement: 4176 HalfPLR 1, 7056 LDSSegmentInterleave 0.
  The pure-us column of these two rows is the winner itself; the fused-us column is the replacement. The replacement is group 1 of their fused tuning file.

### Results (GPU0, 2026-12-04)

- **confirm**: pure winner in the confirm run; gain vs the 11/27 winner (RULER) in the same run.
- **same-run pure / fused**: one Tensile client run per kernel, pure winner and fused kernel back to back in one GPU lock hold, 4 runs (f/r × 2), median;
  the fused kernel is called as the **pure GEMM problem** (bias / ScaleAlphaVec null, activation none, beta 0). +% = fused faster.
- **NA hipblaslt-bench**: two hipBLASLt builds of the same tree: NA pure = the pure winners in develop's pure-problem-type Equality file, NA fused = the fused logic of this directory; North-America OOB settings (trig_float, rotating 512, flush, per-size iters),
  cpp API (use_ext + use_ext_setproblem), LDA = LDB padded, pure problem; median of 2-4 interleaved passes. Every row ran the intended kernel (40/40 per library).

Category mean vs MAIDAS: confirm pure **72.6%**, fused (same-run, pure call) **72.1%**; fused vs pure geomean -2.20% (Tensile client), -1.19% (NA hipblaslt-bench).

| size (MxNxK) | LDA=LDB | sol | MAIDAS us | confirm pure us | vs 11/27 winner | confirm vs MAIDAS | same-run pure us | same-run fused us | fused vs pure | fused vs MAIDAS | NA pure us | NA fused us | winner | key parameters (fused kernel) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4176x4048x752 | 768 | 0 | 10.63 | 18.814 | +0.00% | 56.5% | 18.859 | 19.544 | -3.51% | 54.4% | 24.838 | 25.974 | 11/27 winner (kept) | MT256x320x128, CD2_2, TPSN, CLS1, SIP1, LSI1 |
| 464x1872x6736 | 6784 | 1 | 7.99 | 12.572 | +0.00% | 63.5% | 12.585 | 12.710 | -0.98% | 62.8% | 15.966 | 16.477 | 11/27 winner (kept) | MT64x64x512, CD4_4, TPSN, CLS1, SIP1, LSI0 |
| 7056x896x1248 | 1280 | 2 | 7.25 | 11.741 | +0.00% | 61.8% | 11.686 | 12.614 | -7.36% | 57.5% | 15.072 | 15.339 | 11/27 winner (kept) | MT128x224x128, CD4_4, TPSN, CLS1, SIP1, LSI0 |
| 2960x1792x8176 | 8192 | 3 | 28.32 | 35.557 | +0.00% | 79.6% | 34.882 | 35.518 | -1.79% | 79.7% | 41.846 | 42.137 | 11/27 winner (kept) | MT192x112x256, CD4_4, TPSN, CLS1, SIP1, LSI0 |
| 544x1728x7488 | 7552 | 4 | 8.71 | 15.612 | +0.00% | 55.8% | 15.704 | 15.824 | -0.76% | 55.0% | 19.561 | 20.211 | 11/27 winner (kept) | MT64x64x512, CD1_4, TPSN, CLS1, SIP1, LSI0 |
| 6128x4784x3504 | 3584 | 5 | 67.70 | 81.258 | +0.00% | 83.3% | 79.079 | 79.476 | -0.50% | 85.2% | 86.610 | 86.680 | 11/27 winner (kept) | MT256x256x64, CD4_4, TPSN, CLS1, SIP1, LSI1 |
| 6592x2592x3296 | 3328 | 6 | 37.51 | 43.375 | +1.67% | 86.5% | 42.167 | 42.738 | -1.34% | 87.8% | 51.601 | 50.564 | F278:SIP0 | MT256x288x128, CD4_1, TPSN, CLS1, SIP0, LSI1 |
| 1744x5376x4096 | 4096 | 7 | 25.85 | 31.588 | +0.00% | 81.8% | 30.517 | 30.751 | -0.76% | 84.1% | 36.927 | 36.933 | 11/27 winner (kept) | MT256x160x128, CD1_4, TPSN, CLS1, SIP1, LSI1 |
| 2016x6112x4608 | 4608 | 8 | 36.67 | 42.530 | +0.00% | 86.2% | 41.669 | 41.812 | -0.34% | 87.7% | 50.637 | 50.817 | 11/27 winner (kept) | MT256x192x128, CD4_4, TPSN, CLS1, SIP1, LSI0 |
| 3760x1168x2176 | 2176 | 9 | 8.33 | 11.742 | +3.26% | 70.9% | 11.837 | 12.389 | -4.46% | 67.2% | 15.948 | 15.981 | F108:SIP0 | MT128x80x128, CD4_4, TPSN, CLS1, SIP0, LSI0 |

### Checks (CPU unless stated)

- TensileCreateLibrary --architecture=gfx1250 on each logic file (develop 1904ba4513e + #17162), every reject logged: pure 0 rejects, 0 codegen failures, fused 0 rejects, 0 codegen failures.
- Built pure states = the kernels benched in the confirm (names compared); built pure vs fused states differ only in CompactLoopStore / ActivationFuncCall / derived keys (+ the 2 replacements).
- Tuning: all 20 yamls of this category parse through Tensile's BenchmarkProcess parameter check; expanded group counts = header counts (14356 pure, 14226 fused groups).
- Validation (GPU, Tensile client, BoundsCheck 3, all elements, seed 1, beta 1): pure, fused EPI (bias + ScaleAlphaVec + relu) and fused NOEPI on the real size (cat 4: M=4096) and 1031/1032x517 × K {real, DepthU+1}, LDA = K and padded: 276 PASSED, 0 FAILED, 24 DID_NOT_SATISFY_ASSERTS (1031-row edge of AssertFree0ElementMultiple > 1 kernels, by design; the 1032 rows pass).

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

Category mean vs MAIDAS: **78.3%** (over 8 sizes, without the replaced 4176/7056).
The 11/12 us comes from the 11/12 table below (GPU3, older develop, different run), so it is a reference only, not a same-run gain.
The retune itself switched a winner only when it was >= 1% faster than the incumbent in the same client run on all 4 runs (fwd / rev × 2).

| size (MxNxK) | LDA=LDB | sol | MAIDAS us | 11/12 us | new us | vs 11/12 | new vs MAIDAS | winner | kernel |
|---|---|---|---|---|---|---|---|---|---|
| 4176x4048x752 | 768 | 0 | 10.63 | 20.63 | - | - | - | replacement* | MT256x320x128, MIWT8_10, MIWG2_2, CD2_2, TPS None, SS1, VWA8, VWB1, HPLR1, LSI1, TDMSI0, AG1, PGL0 |
| 464x1872x6736 | 6784 | 1 | 7.99 | 16.27 | 12.60 | +29.2% | 63.4% | TF retune winner (fixfold 11/23) | MT64x64x512, MIWT4_4, MIWG1_1, CD4_4, TPS None, SS1, VWA1, VWB1, HPLR1, LSI0, TDMSI1, AG0, PGL2 |
| 7056x896x1248 | 1280 | 2 | 7.25 | 14.04 | - | - | - | replacement* | MT128x224x128, MIWT4_7, MIWG2_2, CD4_4, TPS None, SS1, VWA4, VWB1, HPLR0, LSI0, TDMSI1, AG0, PGL2 |
| 2960x1792x8176 | 8192 | 3 | 28.32 | 43.38 | 34.20 | +26.8% | 82.8% | TF retune winner (fixfold 11/23) | MT192x112x256, MIWT3_7, MIWG4_1, CD4_4, TPS None, SS0, VWA1, VWB1, HPLR0, LSI0, TDMSI1, AG0, PGL2 |
| 544x1728x7488 | 7552 | 4 | 8.71 | 17.94 | 15.63 | +14.8% | 55.7% | TF retune winner (fixfold 11/23) | MT64x64x512, MIWT4_4, MIWG1_1, CD1_4, TPS None, SS1, VWA1, VWB1, HPLR1, LSI0, TDMSI1, AG0, PGL1 |
| 6128x4784x3504 | 3584 | 5 | 67.70 | 83.53 | 78.21 | +6.8% | 86.6% | TF retune winner (fixfold 11/23) | MT256x256x64, MIWT8_8, MIWG2_2, CD4_4, TPS None, SS1, VWA8, VWB8, HPLR2, LSI1, TDMSI0, AG1, PGL1 |
| 6592x2592x3296 | 3328 | 6 | 37.51 | 50.36 | 40.45 | +24.5% | 92.7% | TF retune winner (fixfold 11/23) | MT256x288x128, MIWT8_9, MIWG2_2, CD4_1, TPS None, SS1, VWA8, VWB1, HPLR1, LSI1, TDMSI0, AG1, PGL1 |
| 1744x5376x4096 | 4096 | 7 | 25.85 | 32.44 | 29.87 | +8.6% | 86.5% | TF retune winner (fixfold 11/23) | MT256x160x128, MIWT8_5, MIWG2_2, CD1_4, TPS None, SS1, VWA8, VWB1, HPLR1, LSI1, TDMSI0, AG1, PGL2 |
| 2016x6112x4608 | 4608 | 8 | 36.67 | 46.22 | 41.14 | +12.3% | 89.1% | TF retune winner (fixfold 11/23) | MT256x192x128, MIWT16_3, MIWG1_4, CD4_4, TPS None, SS1, VWA8, VWB1, HPLR1, LSI0, TDMSI0, AG1, PGL1 |
| 3760x1168x2176 | 2176 | 9 | 8.33 | 12.19 | 12.04 | +1.2% | 69.2% | TF retune winner (fixfold 11/23) | MT128x80x128, MIWT4_5, MIWG2_1, CD4_4, TPS None, SS1, VWA4, VWB1, HPLR0, LSI0, TDMSI1, AG0, PGL2 |

- 6128x4784x3504: its 4 WaveTileContiguousA candidates (DU64, MT256x256x64) raise an illegal memory access on the GPU. They are **excluded** from the tuning yaml and from all benches.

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

Category mean vs MAIDAS: **71.8%**.

| size (MxNxK) | LDA=LDB | sol | MAIDAS us | us | vs MAIDAS | gflops | kernel |
|---|---|---|---|---|---|---|---|
| 4176x4048x752 | 768 | 0 | 10.63 | 19.768 | 53.8% | 1286108 | replacement* |
| 464x1872x6736 | 6784 | 1 | 7.99 | 12.785 | 62.5% | 915291 | retune winner + CompactLoopStore 1 |
| 7056x896x1248 | 1280 | 2 | 7.25 | 12.646 | 57.3% | 1247823 | replacement* |
| 2960x1792x8176 | 8192 | 3 | 28.32 | 35.215 | 80.4% | 2463064 | retune winner + CompactLoopStore 1 |
| 544x1728x7488 | 7552 | 4 | 8.71 | 15.868 | 54.9% | 887166 | retune winner + CompactLoopStore 1 |
| 6128x4784x3504 | 3584 | 5 | 67.70 | 79.916 | 84.7% | 2570796 | retune winner + CompactLoopStore 1 |
| 6592x2592x3296 | 3328 | 6 | 37.51 | 42.485 | 88.3% | 2651120 | retune winner + CompactLoopStore 1 |
| 1744x5376x4096 | 4096 | 7 | 25.85 | 30.933 | 83.6% | 2482972 | retune winner + CompactLoopStore 1 |
| 2016x6112x4608 | 4608 | 8 | 36.67 | 41.848 | 87.6% | 2713598 | retune winner + CompactLoopStore 1 |
| 3760x1168x2176 | 2176 | 9 | 8.33 | 12.799 | 65.1% | 1493340 | retune winner + CompactLoopStore 1 |

\* **4176x4048x752 and 7056x896x1248 — pending develop SGPR-pool fix.**

- The retune winners of these two sizes do not generate code as fused kernels on develop + #15133: `RegisterPool::removeFromCheckOut(64, GlobalReadIncsA/B) is not in Available state` in endSummation.
  - Both logic variants use the fused problem type, so both were affected. TensileCreateLibrary would fail on them.
- Both variants therefore use the fastest WA-free one-parameter change of the winner. Validated NOEPI / epilogue / NOEPI + beta 1, real size + edge sizes, LDA = K and padded.
- Numbers are GPU0, fused NOEPI, in the same flock hold as the scratch-workaround build of the winner, fwd / rev × 2:
  - 4176x4048x752: HalfPLR 0 -> 1 → 19.768 us vs 19.836 us for the winner built with the workaround (+0.14%).
  - 7056x896x1248: LDSSegmentInterleave 1 -> 0 → 12.646 us vs 12.290 us for the winner built with the workaround (-2.81%).
- Once develop fixes the SGPR pool, the retune winners (still candidates in the tuning files) can come back.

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
  EnqueuesPerSync 400 / NumWarmups 160 / NumBenchmarks 5, RotatingBufferSize 384.

## Results, pure GEMM, LDA/LDB padded (11/12 logic, superseded by the 2026-11-27 update above; Tensile client, GPU3, median of rounds 1+)

Category mean: gain vs previous **+5.4%**, vs MAIDAS **62.2% -> 64.9%**
(logic_1109a: 57.1%; 8 of 10 sizes have a new winner; vs MAIDAS = MAIDAS us / measured us).
Previous = winner of the previous pure padded logic of this directory; logic_1109a = previous logic kernel. All three
kernels of a size are measured in the same client run; if the previous winner measured faster it is kept.

| size (MxNxK) | LDA=LDB | sol | MAIDAS us | logic_1109a us | previous us | new us | gain vs previous | previous vs MAIDAS | new vs MAIDAS | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| 464x1872x6736 | 6784 | 1 | 7.99 | 17.38 | 17.38 | 16.27 | +6.8% | 46.0% | 49.1% | new |
| 544x1728x7488 | 7552 | 4 | 8.71 | 18.52 | 18.43 | 17.94 | +2.7% | 47.2% | 48.5% | new |
| 1744x5376x4096 | 4096 | 7 | 25.85 | 39.21 | 32.88 | 32.44 | +1.3% | 78.6% | 79.7% | new |
| 2016x6112x4608 | 4608 | 8 | 36.67 | 55.76 | 46.22 | 46.22 | +0.0% | 79.3% | 79.3% | previous kept |
| 2960x1792x8176 | 8192 | 3 | 28.32 | 53.07 | 46.15 | 43.38 | +6.4% | 61.4% | 65.3% | new |
| 3760x1168x2176 | 2176 | 9 | 8.33 | 12.24 | 12.19 | 12.19 | +0.0% | 68.3% | 68.3% | previous kept |
| 4176x4048x752 | 768 | 0 | 10.63 | 29.12 | 26.44 | 20.63 | +28.2% | 40.2% | 51.5% | new |
| 6128x4784x3504 | 3584 | 5 | 67.70 | 91.57 | 88.28 | 83.53 | +5.7% | 76.7% | 81.0% | new |
| 6592x2592x3296 | 3328 | 6 | 37.51 | 52.55 | 50.93 | 50.36 | +1.1% | 73.6% | 74.5% | new |
| 7056x896x1248 | 1280 | 2 | 7.25 | 16.74 | 14.33 | 14.04 | +2.1% | 50.6% | 51.6% | new |

## Results, fused GEMM, LDA = LDB = K (`fused_ldaK/`; Tensile client, GPU0 and GPU3 (column), median of rounds 1+)

Category mean: gain vs previous **+10.6%**, vs MAIDAS **51.6% -> 55.1%**
(9 of 10 sizes have a new winner; the others keep the previous winner).
Fused GEMM: Bias (f32) + ScaleAlphaVec, activation none, LDA = LDB = K, LDC = LDD = M. Previous = winner of the
earlier pure padded logic, measured in the same client run as the new winner; a size keeps the previous winner
when it measured faster. Rows marked GPU0 come from one bench of all sizes on GPU0; rows marked GPU3 are the sizes
whose winner was re-selected afterwards, re-measured on GPU3 (compare gains, not absolute us, across GPUs).

| size (MxNxK) | sol | GPU | MAIDAS us | previous us | new us | gain vs previous | previous vs MAIDAS | new vs MAIDAS | winner |
|---|---|---|---|---|---|---|---|---|---|
| 464x1872x6736 | 1 | GPU0 | 7.99 | 23.09 | 21.21 | +8.9% | 34.6% | 37.7% | new |
| 544x1728x7488 | 4 | GPU0 | 8.71 | 19.05 | 18.85 | +1.1% | 45.7% | 46.2% | new |
| 1744x5376x4096 | 7 | GPU3 | 25.85 | 33.56 | 33.51 | +0.1% | 77.0% | 77.1% | new |
| 2016x6112x4608 | 8 | GPU0 | 36.67 | 48.17 | 47.93 | +0.5% | 76.1% | 76.5% | new |
| 2960x1792x8176 | 3 | GPU0 | 28.32 | 68.86 | 68.86 | +0.0% | 41.1% | 41.1% | kept |
| 3760x1168x2176 | 9 | GPU3 | 8.33 | 13.30 | 13.27 | +0.2% | 62.6% | 62.7% | new |
| 4176x4048x752 | 0 | GPU0 | 10.63 | 34.56 | 24.64 | +40.3% | 30.8% | 43.2% | new |
| 6128x4784x3504 | 5 | GPU0 | 67.70 | 125.44 | 114.82 | +9.2% | 54.0% | 59.0% | new |
| 6592x2592x3296 | 6 | GPU0 | 37.51 | 55.83 | 54.93 | +1.6% | 67.2% | 68.3% | new |
| 7056x896x1248 | 2 | GPU0 | 7.25 | 26.82 | 18.56 | +44.5% | 27.0% | 39.1% | new |

## Winner key parameters, pure GEMM, LDA/LDB padded (11/12 logic, superseded)

| size | sol | kernel | winner |
|---|---|---|---|
| 464x1872x6736 | 1 | MT64x64x512, MIWT4_2, WG16_4_2, CD4_2, TPS None, SS1, VWA1, VWB1, SVW1, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA1024, PLR1, CLS0, AG0, PGL0, PAP0, WGM8 | new |
| 544x1728x7488 | 4 | MT64x64x512, MIWT4_2, WG16_4_2, CD1_4, TPS None, SS1, VWA1, VWB1, SVW1, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA1024, PLR1, CLS0, AG0, PGL0, PAP0, WGM8 | new |
| 1744x5376x4096 | 7 | MT256x160x128, MIWT8_5, WG32_4_1, CD1_4, TPS None, SS1, VWA8, VWB1, SVW8, HPLR1, LDSSI1, TDMIM1, LPA8, LBSPPA2048, PLR1, CLS1, AG1, PGL2, PAP0, WGM8 | new |
| 2016x6112x4608 | 8 | MT256x192x128, MIWT16_3, WG16_8_1, CD4_4, CAIDMn2, TPS None, SS1, VWA8, VWB1, SVW8, HPLR0, LDSSI0, TDMIM0, LPA4, LBSPPA1024, PLR1, CLS1, AG1, PGL0, PAP0, WGM8 | previous kept |
| 2960x1792x8176 | 3 | MT192x112x256, MIWT3_7, WG64_2_1, CD4_4, CAIDMn2, TPS None, SS0, VWA1, VWB1, SVW8, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA512, PLR1, CLS0, AG1, PGL0, PAP0, WGM1 | new |
| 3760x1168x2176 | 9 | MT128x160x128, MIWT4_5, WG32_4_1, CD4_4, TPS None, SS1, VWA4, VWB1, SVW4, HPLR1, LDSSI1, TDMIM0, LPA8, LBSPPA1024, PLR1, CLS1, AG1, PGL2, PAP0, WGM8 | previous kept |
| 4176x4048x752 | 0 | MT256x320x128, MIWT8_10, WG32_4_1, CD2_2, TPS None, SS1, VWA8, VWB2, SVW8, HPLR2, LDSSI1, TDMIM0, LPA4, LBSPPA1024, PLR1, CLS0, AG1, PGL0, PAP0, WGM8 | new |
| 6128x4784x3504 | 5 | MT256x160x128, MIWT8_5, WG32_4_1, CD4_4, CAIDMn2, TPS None, SS1, VWA8, VWB1, SVW8, HPLR0, LDSSI1, TDMIM1, LPA8, LBSPPA2048, PLR1, CLS1, AG1, PGL0, PAP0, WGM8 | new |
| 6592x2592x3296 | 6 | MT256x288x64, MIWT8_9, WG32_4_1, CD1_1, TPS None, SS1, VWA8, VWB1, SVW8, HPLR0, LDSSI1, TDMIM0, LPA8, LBSPPA1024, PLR1, CLS1, AG1, PGL0, PAP0, WGM8 | new |
| 7056x896x1248 | 2 | MT128x112x128, MIWT2_7, WG64_2_1, CD4_4, TPS None, SS1, VWA2, VWB1, SVW2, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA512, PLR1, CLS0, AG1, PGL0, PAP0, WGM8 | new |

## Winner key parameters, fused GEMM, LDA = LDB = K (`fused_ldaK/`)

| size | sol | kernel | winner |
|---|---|---|---|
| 464x1872x6736 | 1 | MT128x256x64, MIWT4_8, WG32_4_1, CD2_1, TPS StreamK, SS1, VWA4, VWB8, SVW4, HPLR0, LDSSI1, TDMIM0, LPA8, LBSPPA512, PLR1, CLS0, AG1, PGL0, PAP0, WGM8 | new |
| 544x1728x7488 | 4 | MT64x64x512, MIWT4_2, WG16_4_2, CD1_4, TPS None, SS1, VWA1, VWB1, SVW1, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA1024, PLR1, CLS0, AG0, PGL0, PAP0, WGM8 | new |
| 1744x5376x4096 | 7 | MT256x160x128, MIWT8_5, WG32_4_1, CD1_2, TPS None, SS1, VWA8, VWB1, SVW8, HPLR1, LDSSI1, TDMIM0, LPA4, LBSPPA1024, PLR1, CLS1, AG1, PGL2, PAP0, WGM8 | new |
| 2016x6112x4608 | 8 | MT256x192x128, MIWT16_3, WG16_8_1, CD4_4, CAIDMn2, TPS None, SS1, VWA8, VWB1, SVW8, HPLR1, LDSSI0, TDMIM1, LPA8, LBSPPA2048, PLR1, CLS1, AG1, PGL0, PAP0, WGM8 | new |
| 2960x1792x8176 | 3 | MT192x112x256, MIWT3_7, WG64_2_1, CD1_1, TPS None, SS1, VWA1, VWB1, SVW1, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA512, PLR1, CLS1, AG1, PGL0, PAP0, WGM8 | kept |
| 3760x1168x2176 | 9 | MT128x80x128, MIWT4_5, WG32_2_1, CD4_4, CAIDMn2, TPS None, SS1, VWA4, VWB1, SVW4, HPLR1, LDSSI0, TDMIM0, LPA8, LBSPPA1024, PLR1, CLS1, AG1, PGL2, PAP0, WGM8 | new |
| 4176x4048x752 | 0 | MT256x320x64, MIWT8_10, WG32_4_1, CD2_2, CAIDMn2, TPS None, SS1, VWA8, VWB2, SVW8, HPLR2, LDSSI1, TDMIM0, LPA8, LBSPPA1024, PLR1, CLS0, AG1, PGL0, PAP0, WGM8 | new |
| 6128x4784x3504 | 5 | MT256x256x64, MIWT8_8, WG32_4_1, CD4_4, CAIDMn2, TPS None, SS1, VWA8, VWB8, SVW8, HPLR0, LDSSI1, TDMIM0, LPA8, LBSPPA1024, PLR1, CLS1, AG1, PGL0, PAP0, WGM8 | new |
| 6592x2592x3296 | 6 | MT256x288x64, MIWT8_9, WG32_4_1, CD4_1, TPS None, SS1, VWA8, VWB1, SVW8, HPLR0, LDSSI1, TDMIM0, LPA8, LBSPPA1024, PLR1, CLS1, AG1, PGL0, PAP0, WGM4 | new |
| 7056x896x1248 | 2 | MT128x112x128, MIWT2_7, WG64_2_1, CD2_1, TPS DataParallel, SS1, VWA2, VWB1, SVW2, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA512, PLR1, CLS1, AG1, PGL0, PAP0, WGM16 | new |

## Requirements / notes

- gfx1250 (`Device 73f0`), Tensile with TDM (TDMInst 3), TDMIterateMode, LDSSegmentInterleave, HalfPLR, ClusterDim and
  AdaptiveGemm support. TensileCreateLibrary --architecture=gfx1250 on each logic file: 0 rejects.
- The two tables differ in LDA alignment (with LDA = K, K*2 bytes not a multiple of 128 makes TDM loads go
  indirect) and in the fused epilogue, so the two variants can pick different kernels for the same size.
- The tables come from different GPUs and runs (pure: GPU3; fused: GPU0, plus GPU3 rows where marked); compare gains
  within a row, not absolute us across tables.
- `pure_LdaPadded/logic/`: 2 solution(s) (2 size(s)) use TDMIterateMode 1, which sets
  AssertFree0ElementMultiple 8: they are only selected when M % 8 == 0 (true for these exact sizes).
- `fused_ldaK/logic/`: 1 solution(s) (1 size(s)) use TDMIterateMode 1, which sets
  AssertFree0ElementMultiple 8: they are only selected when M % 8 == 0 (true for these exact sizes).
