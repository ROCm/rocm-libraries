# OOB BBS TN exact tuning, category 1 (gfx1250, BF16 in/out, FP32 compute, TN)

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
- Category 1 also re-ran the full 12/13 candidate set on this codegen (#17665 keeps PLR >= 1 NLLs DsSpread, which cost the 12/13 M688 winner ~7 %).
- **688x768x912**: 5.137 -> 4.794 us (+7.15 %; rounds +6.9 / +7.7 / +6.9 %), %MAIDAS 48.1 % -> 51.5 %. Change: LocalSplitU 1 -> 2 (WorkGroup [32,1,2]),
  ClusterDim 4x2 -> 2x1, SourceSwap 0 -> 1, StoreVectorWidth 2 -> 1. WHY (inferred): same MT 64x48; LSU2 turns the 2-wave WG into 4 waves that split
  each k-tile, so twice the waves hide the LDS-read latency that #17665 leaves exposed in the PLR1 NLL; the partial sums are reduced in LDS. Validation (fused EPI + NOEPI,
  all elements): 20 PASSED, 0 FAILED. TensileCreateLibrary: 0 rejects.
- The other 9 sizes keep their winner (best candidates +0.5..+0.6 % mean but under +0.5 % in at least one round).
- Mean %MAIDAS (this confirm) 60.3 % -> 60.6 %.

## 2026-12-13 update: retune v3 on develop + full pure bit + #17665 + #17751, 8 of 10 sizes changed (`fused_ldaPadded/` logic + tuning)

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
- Category geomean +2.91% vs REF; mean %MAIDAS 58.7% -> 60.3%.

### Results (GPU1, 2026-12-13; Tensile client, I$ rotation 16, fused kernel + pure problem, MEAN; + = faster)

| size (MxNxK) | MAIDAS us | REF | new winner | REF -> new us (gain; 3 rounds) | %MAIDAS | key change |
|---|---|---|---|---|---|---|
| 688x768x912 | 2.47 | RD | B1:S:CD4x2:CA-1:SS0:SVW2:SR0:SI1:AG0 | 5.160 -> 5.100 (+1.18%; +1.0%, +1.1%, +1.5%) | 47.9% -> 48.4% | CD: 2x2->4x2; PGL2: 0->2; SVW: 8->2; SIP: 1->0 |
| 832x896x16 | 1.75 | RD | RD:H:MT128x16x32:WT4x1:WG2x1:VWA1:SS0:SVW8:SI1:CD4x1 | 3.687 -> 3.171 (+16.27%; +16.0%, +16.5%, +16.4%) | 47.5% -> 55.2% | AG: 1->0; SS: 1->0; SVW: 1->8; TDMSI: 0->1; VWB: 4->1; MT [MIWT,MIWG]: 32x128x32 [2, 4, 1, 2]->128x16x32 [4, 1, 2, 1] |
| 720x432x352 | 1.98 | RD | B1:S:CD4x2:CA-1:SS0:SVW4:SR0:SI0:AG1 | 3.596 -> 3.489 (+3.07%; +2.8%, +3.9%, +2.5%) | 55.1% -> 56.8% | CD: 4x1->4x2; PLR: 1->3; SS: 1->0; SVW: 1->4 |
| 576x208x736 | 2.05 | RP | B2:S:CD4x1:CA-1:SS0:SVW4:SR0:SI0:AG0 | 3.511 -> 3.469 (+1.21%; +0.9%, +1.6%, +1.1%) | 58.5% -> 59.2% | AG: 1->0; LSI: 0->1; SVW: 8->4; SIP: 1->0; MT [MIWT,MIWG]: 32x16x512 [1, 1, 2, 1]->32x32x512 [1, 1, 2, 2] |
| 256x224x144 | 1.70 | RD | T3908 | 2.823 -> 2.780 (+1.55%; +1.4%, +1.7%, +1.6%) | 60.1% -> 61.0% | SVW: 8->4; MT [MIWT,MIWG]: 64x16x256 [2, 1, 2, 1]->32x16x256 [1, 1, 2, 1] |
| 224x464x608 | 2.06 | RD | RD:S:CD4x1:CA-1:SS0:SVW4:SR0:SI0:AG0 | 3.462 -> 3.362 (+2.96%; +3.9%, +2.2%, +2.8%) | 59.6% -> 61.3% | AG: 1->0; CD: 4x2->4x1; SVW: 8->4 |
| 160x224x976 | 1.99 | RP | RD:S:CD4x1:CA-1:SS0:SVW4:SR0:SI0:AG0 | 3.236 -> 3.211 (+0.78%; +0.9%, +0.5%, +0.9%) | 61.6% -> 62.0% | AG: 1->0 |
| 608x432x32 | 1.86 | RP | RD:H:MT128x16x32:WT4x1:WG2x1:VWA2:SS0:SVW2:SI1:CD4x1 | 3.045 -> 2.954 (+3.07%; +3.3%, +2.9%, +3.1%) | 61.2% -> 63.1% | SVW: 8->2; SIP: 0->1; TDMSI: 0->1; VWA: 1->2; MT [MIWT,MIWG]: 32x16x32 [1, 1, 2, 1]->128x16x32 [4, 1, 2, 1] |
| 96x224x240 | 1.70 | RD | (keep) | 2.632 -> 2.632 (+0.00%; +0.0%, +0.0%, +0.0%) | 64.6% -> 64.6% | - |
| 656x112x32 | 1.91 | RD | (keep) | 2.699 -> 2.699 (+0.00%; +0.0%, +0.0%, +0.0%) | 70.9% -> 70.9% | - |

## 2026-12-11 update 2: prologue-reorder codegen, 3 of 10 sizes changed (`fused_ldaPadded/` logic + tuning)

- **Codegen**: develop 67edf03bb1d + the NLL no-DsSpread fix + the gfx1250 TDM prologue reorder (branch users/mengzcai/prologue_c125:
  PrefetchGL2 address setup and LDS read/write address VALU emitted after the first TDM load; no dead WG-unit WGM / WGMXCC blocks in cluster
  kernels). On this codegen the 10 delivered 12/11 winners of this category are +2.11 % geomean faster than on develop + NLL fix (all 10 faster
  in 3/3 rounds; %MAIDAS 57.7 % -> 58.9 %, same method as below).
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
| 576x208x736 | 2.05 | B2:N1:CD4x4:SS0:SVW4:SI0 | T2:CD4x1:CA-1 | 3.529 -> 3.485 (+1.26%; +1.4%, +1.0%, +1.4%) | 58.1% -> 58.8% | CD: 4x4->4x1; SVW: 4->8 |
| 608x432x32 | 1.86 | F26 | T4:CD4x1:CA-1 | 3.204 -> 3.042 (+5.31%; +5.5%, +5.1%, +5.3%) | 58.1% -> 61.1% | CD: 4x2->4x1; SS: 1->0; SVW: 1->8; SIP: 1->0 |
| 160x224x976 | 1.99 | RULER (12/04) | T1:W:N1:CD4x1:SS0:SVW4:SI0 | 3.210 -> 3.181 (+0.89%; +0.8%, +0.9%, +0.9%) | 62.0% -> 62.6% | SVW: 8->4 |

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
- **Tuning (winner selection)**: PURE kernels on the pure problem type, one client run per size. Candidates (`tuning/<size>.yaml`, 23042 fused
  groups in this category after the conversion): RULER (the 12/04 winner) + the full 12/04 candidate set + the 12/04 phase-2 candidates + new forks
  on up to 6 base structures: ClusterDim {1x1, 2x2, 4x2, 4x4} (+ 2x1/1x2/4x1/1x4 for category 1 and small grids) x SourceSwap {0, 1} x
  StoreVectorWidth {1, 2, 4, 8} x TDMStoreInst {0, 1} (TDMSI1 gets the #16679 LDS pad).
  ActivationFuncCall true everywhere; no GlobalSplitU > 1, TDMSplit or 8-wave workgroups (old hang / launch rules).
- **Confirm**: RULER + the top 4 distinct kernels of the tuning run (+ the best new-fork kernel when within 5 %), 3 interleaved rounds
  (forward / reverse / forward order), each round (a) the PURE kernels on the pure problem and (b) the same groups as FUSED kernels
  (fused problem type, CompactLoopStore true, AFC1) called as the pure problem through BenchmarkFinalParameters `PureGemmCall: [Pure]`
  (PureGemmArgBit 1 checked; persistent kernels report capability 0 and run the full fused epilogue).
  A candidate replaces RULER only if the pure gain is >= 1 % on the 3-round mean with all 3 rounds > 0, **and** the fused gain is >= 0.5 %
  with all 3 rounds > 0 (the delivered kernel is the fused one). Among those the best pure mean wins.
- **This category: 9 of 10 sizes changed.** Mean %MAIDAS, fused kernel + pure problem: 53.4% -> 57.7%; pure kernel + pure problem: 56.0% -> 59.6%.
  Geomean gain vs the 12/04 winner: fused + pure +8.11%, pure + pure +6.68% (+ = faster).
- `fused_ldaPadded/logic`: the fused build state of each winner on this codegen (12/04 winners rebuilt where kept), name stamps / SolutionUID
  dropped, ActivationFuncCall true. TensileCreateLibrary on this tree: 0 rejects, 0 codegen failures; the built kernel names equal the benched ones.
- `fused_ldaPadded/tuning/<size>.yaml`: the full candidate config as run, converted to the fused problem type (CompactLoopStore true, AFC1, groups
  that became identical merged), with `PureGemmCall: [Pure]` so that a Tensile run benches the fused kernels as the pure problem, and the
  I$ rotation settings above. All files parse through Tensile's BenchmarkProcess.
- Validation of every changed winner (GPU1, Tensile client, BoundsCheck GuardPageBack, all elements): pure (beta 1), fused EPI (bias +
  ScaleAlphaVec + relu, beta 1) and fused NOEPI (pure call) on the real size and 1031/1032x517 at K = real K and DepthU+1, each with
  LDA = K / LDC = M and padded: 0 FAILED (DID_NOT_SATISFY_ASSERTS only on M = 1031 rows of AF0EM>1 kernels; their 1032 rows pass).

### Results (GPU1, 2026-12-11; Tensile client, I$ rotation 16, MEAN; + = faster)

| size (MxNxK) | MAIDAS us | 12/04 winner (RULER) | new winner | pure kernel + pure problem: RULER -> new us (gain; 3 rounds) | fused kernel + pure problem: RULER -> new us (gain; 3 rounds) | %MAIDAS fused+pure old -> new | key change |
|---|---|---|---|---|---|---|---|
| 96x224x240 | 1.70 | 32x16 CD4x4 SS0 SVW-1 TDMSI0 | W:N1:CD4x1:SS0:SVW4:SI0 | 2.699 -> 2.662 (+1.39%; +2.3%, +1.2%, +0.7%) | 2.957 -> 2.696 (+9.66%; +18.5%, +3.8%, +6.8%) | 57.5% -> 63.0% | CD: 4x4->4x1; SVW: -1->4; CLS: 0->1 |
| 160x224x976 | 1.99 | 32x16 CD4x1 SS0 SVW-1 TDMSI0 | RULER (kept) | 3.169 -> 3.169 (+0.00%; +0.0%, +0.0%, +0.0%) | 3.227 -> 3.227 (+0.00%; +0.0%, +0.0%, +0.0%) | 61.7% -> 61.7% | - |
| 224x464x608 | 2.06 | 64x16 CD4x2 SS0 SVW8 TDMSI0 | F286 | 3.617 -> 3.384 (+6.90%; +7.2%, +7.3%, +6.2%) | 3.675 -> 3.424 (+7.33%; +7.4%, +7.5%, +7.1%) | 56.1% -> 60.2% | MT: 64x16->32x16; VWA: 2->1; MIWT: 2x1/2x1->1x1/2x1 |
| 256x224x144 | 1.70 | 32x16 CD4x1 SS1 SVW1 TDMSI0 | B3:N1:CD4x1:SS0:SVW8:SI0 | 2.846 -> 2.808 (+1.35%; +1.7%, +1.4%, +1.0%) | 3.054 -> 2.890 (+5.69%; +5.7%, +6.3%, +5.0%) | 55.5% -> 58.7% | MT: 32x16->64x16; DU: 128->256; SS: 1->0; SVW: 1->8; CLS: 0->1; SIP: 1->0; MIWT: 1x1/2x1->2x1/2x1 |
| 576x208x736 | 2.05 | 32x32 CD4x4 SS1 SVW1 TDMSI0 | B2:N1:CD4x4:SS0:SVW4:SI0 | 3.575 -> 3.513 (+1.75%; +1.1%, +2.7%, +1.4%) | 3.791 -> 3.588 (+5.68%; +5.2%, +5.9%, +5.9%) | 54.2% -> 57.3% | MT: 32x32->32x16; SS: 1->0; SVW: 1->4; CLS: 0->1; LSI: 1->0; MIWT: 1x1/2x2->1x1/2x1 |
| 608x432x32 | 1.86 | 16x128 CD4x4 SS1 SVW1 TDMSI0 | F26 | 3.701 -> 3.054 (+21.18%; +21.9%, +21.4%, +20.3%) | 3.827 -> 3.260 (+17.38%; +17.6%, +19.0%, +15.5%) | 48.7% -> 57.1% | MT: 16x128->32x16; CD: 4x4->4x2; VWB: 2->1; LSI: 1->0; MIWT: 1x2/1x4->1x1/2x1 |
| 656x112x32 | 1.91 | 192x16 CD4x1 SS1 SVW1 TDMSI0 | F556 | 3.072 -> 2.711 (+13.30%; +13.2%, +13.3%, +13.5%) | 3.275 -> 2.801 (+16.94%; +17.3%, +16.4%, +17.1%) | 58.4% -> 68.3% | MT: 192x16->32x16; SS: 1->0; SVW: 1->-1; VWA: 1->2; PLR: 1->0; WGM: 4->8; SIP: 1->0; MIWT: 3x1/4x1->2x1/1x1 |
| 688x768x912 | 2.47 | 32x48 CD1x4 SS1 SVW1 TDMSI0 | B1:N1:CD2x2:SS0:SVW8:SI1 | 5.225 -> 4.727 (+10.54%; +10.9%, +10.6%, +10.2%) | 5.338 -> 4.879 (+9.41%; +9.4%, +9.7%, +9.2%) | 46.3% -> 50.6% | MT: 32x48->64x48; DU: 256->512; CD: 1x4->2x2; SS: 1->0; SVW: 1->8; TDMSI: 0->1; MIWT: 1x3/2x1->2x3/2x1 |
| 720x432x352 | 1.98 | 64x16 CD4x1 SS1 SVW1 TDMSI0 | F1283 | 3.616 -> 3.496 (+3.44%; +3.3%, +3.6%, +3.4%) | 3.813 -> 3.690 (+3.33%; +3.3%, +3.2%, +3.5%) | 52.0% -> 53.7% | MT: 64x16->32x16; SIP: 1->0; MIWT: 2x1/2x1->1x1/2x1 |
| 832x896x16 | 1.75 | 16x128 CD4x1 SS1 SVW1 TDMSI0 | F750 | 3.887 -> 3.573 (+8.80%; +8.6%, +9.0%, +8.8%) | 3.999 -> 3.741 (+6.89%; +6.8%, +7.1%, +6.8%) | 43.8% -> 46.8% | MT: 16x128->32x128; SIP: 1->0; MIWT: 1x4/1x2->2x4/1x2 |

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
  This category: **1 of 10 sizes switched**, the rest keep the 11/27 winner.
- `pure_LdaPadded/logic`: the 10 winners, fused problem type, ActivationFuncCall true, ExactLogic [M, N, 1, K], same treatment as 11/27 (name stamps / SolutionUID dropped).
- `fused_ldaPadded/logic`: the same winners built as fused GEMM kernels (Bias [s, B] + ScaleAlphaVec + hipblaslt_all), CompactLoopStore 1, ActivationFuncCall true.
- `pure_LdaPadded/tuning/<size>.yaml`: the **full** phase-1 candidate config exactly as run (group 1 = RULER; header gives the counts).
  `fused_ldaPadded/tuning/<size>.yaml`: the same candidates converted to the fused problem type (CompactLoopStore true, ActivationFuncCall true; candidates that became identical are merged).

### Results (GPU0, 2026-12-04)

- **confirm**: pure winner in the confirm run; gain vs the 11/27 winner (RULER) in the same run.
- **same-run pure / fused**: one Tensile client run per kernel, pure winner and fused kernel back to back in one GPU lock hold, 4 runs (f/r × 2), median;
  the fused kernel is called as the **pure GEMM problem** (bias / ScaleAlphaVec null, activation none, beta 0). +% = fused faster. Category 1 was re-run with a warm-up client run in front of every pair (the first pass was noisy: pure 2.5-3.1 → 3.4-4.2 us).
- **NA hipblaslt-bench**: two hipBLASLt builds of the same tree: NA pure = the pure winners in develop's pure-problem-type Equality file, NA fused = the fused logic of this directory; North-America OOB settings (trig_float, rotating 512, flush, per-size iters),
  cpp API (use_ext + use_ext_setproblem), LDA = LDB padded, pure problem; median of 2-4 interleaved passes. Every row ran the intended kernel (40/40 per library).

Category mean vs MAIDAS: confirm pure **59.3%**, fused (same-run, pure call) **49.9%**; fused vs pure geomean -15.53% (Tensile client), -5.99% (NA hipblaslt-bench).

| size (MxNxK) | LDA=LDB | sol | MAIDAS us | confirm pure us | vs 11/27 winner | confirm vs MAIDAS | same-run pure us | same-run fused us | fused vs pure | fused vs MAIDAS | NA pure us | NA fused us | winner | key parameters (fused kernel) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 96x224x240 | 256 | 0 | 1.70 | 2.504 | +0.00% | 67.9% | 2.525 | 3.119 | -19.06% | 54.5% | 4.161 | 4.667 | 11/27 winner (kept) | MT32x16x256, CD4_4, TPSN, CLS1, SIP1, LSI0 |
| 256x224x144 | 256 | 1 | 1.70 | 2.679 | +0.00% | 63.3% | 2.676 | 3.356 | -20.27% | 50.5% | 4.248 | 4.749 | 11/27 winner (kept) | MT32x16x128, CD4_1, TPSN, CLS1, SIP1, LSI0 |
| 832x896x16 | 128 | 2 | 1.75 | 3.623 | +0.00% | 48.3% | 3.637 | 4.218 | -13.77% | 41.5% | 5.529 | 5.486 | 11/27 winner (kept) | MT16x128x32, CD4_1, TPSN, CLS1, SIP1, LSI0 |
| 688x768x912 | 1024 | 3 | 2.47 | 5.021 | +0.00% | 49.2% | 5.018 | 5.451 | -7.94% | 45.3% | 7.871 | 7.821 | 11/27 winner (kept) | MT32x48x256, CD1_4, TPSN, CLS1, SIP1, LSI0 |
| 608x432x32 | 128 | 4 | 1.86 | 3.174 | +0.00% | 58.7% | 3.201 | 3.978 | -19.53% | 46.8% | 5.416 | 5.672 | 11/27 winner (kept) | MT16x128x32, CD4_4, TPSN, CLS1, SIP1, LSI1 |
| 656x112x32 | 128 | 5 | 1.91 | 2.684 | +0.00% | 71.2% | 2.677 | 3.411 | -21.51% | 56.1% | 4.753 | 5.015 | 11/27 winner (kept) | MT192x16x32, CD4_1, TPSN, CLS1, SIP1, LSI0 |
| 160x224x976 | 1024 | 6 | 1.99 | 3.132 | +0.00% | 63.6% | 3.130 | 3.630 | -13.77% | 54.9% | 4.505 | 5.029 | 11/27 winner (kept) | MT32x16x512, CD4_1, TPSN, CLS1, SIP1, LSI0 |
| 720x432x352 | 384 | 7 | 1.98 | 3.741 | +0.00% | 53.0% | 3.743 | 4.185 | -10.56% | 47.4% | 5.672 | 6.013 | 11/27 winner (kept) | MT64x16x256, CD4_1, TPSN, CLS1, SIP1, LSI0 |
| 576x208x736 | 768 | 8 | 2.05 | 3.658 | +4.35% | 56.2% | 3.618 | 4.131 | -12.41% | 49.7% | 5.720 | 6.150 | F281 | MT32x32x512, CD4_4, TPSN, CLS1, SIP1, LSI1 |
| 224x464x608 | 640 | 9 | 2.06 | 3.361 | +0.00% | 61.3% | 3.359 | 3.968 | -15.37% | 51.9% | 5.677 | 6.056 | 11/27 winner (kept) | MT64x16x512, CD4_2, TPSN, CLS1, SIP1, LSI0 |

- Category 1: the fused kernels are 8-21 % slower than the pure winners when called as the pure problem (as on 11/27: no runtime pure bit, the store pass is picked in the epilogue).
  In the NA hipblaslt-bench the gap shrinks to about 6 %, because the per-call I-cache flush adds 1.5-2 us to every small GEMM.

### Checks (CPU unless stated)

- TensileCreateLibrary --architecture=gfx1250 on each logic file (develop 1904ba4513e + #17162), every reject logged: pure 0 rejects, 0 codegen failures, fused 0 rejects, 0 codegen failures.
- Built pure states = the kernels benched in the confirm (names compared); built pure vs fused states differ only in CompactLoopStore / ActivationFuncCall / derived keys (+ the 2 replacements).
- Tuning: all 20 yamls of this category parse through Tensile's BenchmarkProcess parameter check; expanded group counts = header counts (17692 pure, 17558 fused groups).
- Validation (GPU, Tensile client, BoundsCheck 3, all elements, seed 1, beta 1): pure, fused EPI (bias + ScaleAlphaVec + relu) and fused NOEPI on the real size (cat 4: M=4096) and 1031/1032x517 × K {real, DepthU+1}, LDA = K and padded: 300 PASSED, 0 FAILED.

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

Category mean vs MAIDAS: **59.1%**.
The 11/12 us comes from the 11/12 table below (GPU3, older develop, different run), so it is a reference only, not a same-run gain.
The retune itself switched a winner only when it was >= 1% faster than the incumbent in the same client run on all 4 runs (fwd / rev × 2).

| size (MxNxK) | LDA=LDB | sol | MAIDAS us | 11/12 us | new us | vs 11/12 | new vs MAIDAS | winner | kernel |
|---|---|---|---|---|---|---|---|---|---|
| 96x224x240 | 256 | 0 | 1.70 | 2.88 | 2.51 | +14.6% | 67.6% | TF retune winner (fixfold 11/23) | MT32x16x256, MIWT1_1, MIWG2_1, CD4_4, TPS None, SS0, VWA1, VWB1, HPLR0, LSI0, TDMSI0, AG1, PGL0 |
| 256x224x144 | 256 | 1 | 1.70 | 3.37 | 2.67 | +26.4% | 63.6% | TF retune winner (fixfold 11/23) | MT32x16x128, MIWT1_1, MIWG2_1, CD4_1, TPS None, SS1, VWA1, VWB1, HPLR0, LSI0, TDMSI0, AG1, PGL0 |
| 832x896x16 | 128 | 2 | 1.75 | 3.84 | 3.63 | +5.8% | 48.2% | TF retune winner (fixfold 11/23) | MT16x128x32, MIWT1_4, MIWG1_2, CD4_1, TPS None, SS1, VWA1, VWB4, HPLR0, LSI0, TDMSI0, AG1, PGL0 |
| 688x768x912 | 1024 | 3 | 2.47 | 5.89 | 5.00 | +17.8% | 49.4% | TF retune winner (fixfold 11/23) | MT32x48x256, MIWT1_3, MIWG2_1, CD1_4, TPS None, SS1, VWA1, VWB1, HPLR0, LSI0, TDMSI0, AG1, PGL0 |
| 608x432x32 | 128 | 4 | 1.86 | 3.27 | 3.20 | +2.0% | 58.1% | TF retune winner (fixfold 11/23) | MT16x128x32, MIWT1_2, MIWG1_4, CD4_4, TPS None, SS1, VWA1, VWB2, HPLR0, LSI1, TDMSI0, AG1, PGL0 |
| 656x112x32 | 128 | 5 | 1.91 | 2.67 | 2.67 | -0.0% | 71.6% | TF retune winner (fixfold 11/23) | MT192x16x32, MIWT3_1, MIWG4_1, CD4_1, TPS None, SS1, VWA1, VWB1, HPLR0, LSI0, TDMSI0, AG1, PGL0 |
| 160x224x976 | 1024 | 6 | 1.99 | 4.54 | 3.12 | +45.3% | 63.8% | TF retune winner (fixfold 11/23) | MT32x16x512, MIWT1_1, MIWG2_1, CD4_1, TPS None, SS0, VWA1, VWB1, HPLR0, LSI0, TDMSI0, AG1, PGL0 |
| 720x432x352 | 384 | 7 | 1.98 | 4.51 | 3.70 | +21.9% | 53.6% | TF retune winner (fixfold 11/23) | MT64x16x256, MIWT2_1, MIWG2_1, CD4_1, TPS None, SS1, VWA1, VWB1, HPLR0, LSI0, TDMSI0, AG1, PGL0 |
| 576x208x736 | 768 | 8 | 2.05 | 4.59 | 3.83 | +19.7% | 53.6% | TF retune winner (fixfold 11/23) | MT32x32x512, MIWT1_1, MIWG2_2, CD4_2, TPS None, SS1, VWA1, VWB1, HPLR0, LSI1, TDMSI0, AG0, PGL0 |
| 224x464x608 | 640 | 9 | 2.06 | 4.05 | 3.37 | +20.1% | 61.1% | TF retune winner (fixfold 11/23) | MT64x16x512, MIWT2_1, MIWG2_1, CD4_2, TPS None, SS0, VWA2, VWB1, HPLR0, LSI0, TDMSI0, AG1, PGL0 |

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

Category mean vs MAIDAS: **50.0%**.

| size (MxNxK) | LDA=LDB | sol | MAIDAS us | us | vs MAIDAS | gflops | kernel |
|---|---|---|---|---|---|---|---|
| 96x224x240 | 256 | 0 | 1.70 | 3.110 | 54.6% | 3318 | retune winner + CompactLoopStore 1 |
| 256x224x144 | 256 | 1 | 1.70 | 3.346 | 50.7% | 4935 | retune winner + CompactLoopStore 1 |
| 832x896x16 | 128 | 2 | 1.75 | 4.209 | 41.6% | 5668 | retune winner + CompactLoopStore 1 |
| 688x768x912 | 1024 | 3 | 2.47 | 5.426 | 45.5% | 177631 | retune winner + CompactLoopStore 1 |
| 608x432x32 | 128 | 4 | 1.86 | 3.951 | 47.2% | 4255 | retune winner + CompactLoopStore 1 |
| 656x112x32 | 128 | 5 | 1.91 | 3.413 | 56.0% | 1378 | retune winner + CompactLoopStore 1 |
| 160x224x976 | 1024 | 6 | 1.99 | 3.637 | 54.8% | 19236 | retune winner + CompactLoopStore 1 |
| 720x432x352 | 384 | 7 | 1.98 | 4.175 | 47.5% | 52452 | retune winner + CompactLoopStore 1 |
| 576x208x736 | 768 | 8 | 2.05 | 4.056 | 50.6% | 43475 | retune winner + CompactLoopStore 1 |
| 224x464x608 | 640 | 9 | 2.06 | 3.980 | 51.8% | 31753 | retune winner + CompactLoopStore 1 |

### Pure GEMM, LDA/LDB padded (`pure_LdaPadded/`; 11/12 description, see the 2026-11-27 update for the current files)

- `pure_LdaPadded/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: ExactLogic for the 10 sizes below, 10 solutions.
  Winners tuned as pure GEMM (no bias / ScaleAlphaVec / activation) with LDA = LDB = ceil(K/128)*128.
- `pure_LdaPadded/tuning/M<m>_N<n>_K<k>.yaml`: one Tensile tuning config per size with the full candidate search for that size
  (all tuning rounds merged into one file, including a ClusterDim / ClusterAIDMapping / WorkGroupMapping sweep in which
  cluster candidates use ClusterAIDMapping -2; identical solutions removed; the header comment lists the merged sets
  and the candidate count). Group 1 = winner, group 2 = previous logic kernel (logic_1109a).
  Category 1 candidates contain no StreamK; where the previous logic kernel is StreamK it is included only as a
  comparison ruler in a separate second BenchmarkProblems section.
  Pure GEMM, `Exact: [M, N, 1, K, M, M, LDA, LDB]` with LDA = LDB = ceil(K/128)*128,
  EnqueuesPerSync 1000 / NumWarmups 300 / NumBenchmarks 5, RotatingBufferSize 384.

### Fused GEMM, LDA = LDB = K (`fused_ldaK/`)

- `fused_ldaK/logic/gfx1250_Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs.yaml`: ExactLogic for the 10 sizes below, 10 solutions.
  Winners tuned as fused GEMM (Bias (f32) + ScaleAlphaVec, activation none) with unpadded leading dimensions.
- `fused_ldaK/tuning/M<m>_N<n>_K<k>.yaml`: one Tensile tuning config per size with the full candidate search of the
  fused retune for that size (all candidate sets merged into one file, including a ClusterDim sweep; identical
  solutions removed; the header comment gives the candidate count). Group 1 = winner of the pure padded logic
  (previous winner), group 2 = previous logic kernel (logic_1109a).
  Fused GEMM, Bias (f32) + ScaleAlphaVec, activation none, ActivationFuncCall true,
  `Exact: [M, N, 1, K, M, M, K, K]` (LDA = LDB = K, LDC = LDD = M),
  EnqueuesPerSync 1000 / NumWarmups 300 / NumBenchmarks 5, RotatingBufferSize 384.
  Category 1 candidates contain no StreamK; where the previous logic kernel is StreamK it is included only as a
  comparison ruler in a separate second BenchmarkProblems section.

## Results, pure GEMM, LDA/LDB padded (11/12 logic, superseded by the 2026-11-27 update above; Tensile client, GPU3, median of rounds 1+)

Category mean: gain vs previous **+1.4%**, vs MAIDAS **50.2% -> 50.9%**
(logic_1109a: 42.6%; 6 of 10 sizes have a new winner; vs MAIDAS = MAIDAS us / measured us).
Previous = winner of the previous pure padded logic of this directory; logic_1109a = previous logic kernel. All three
kernels of a size are measured in the same client run; if the previous winner measured faster it is kept.

| size (MxNxK) | LDA=LDB | sol | MAIDAS us | logic_1109a us | previous us | new us | gain vs previous | previous vs MAIDAS | new vs MAIDAS | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| 96x224x240 | 256 | 0 | 1.70 | 3.44 | 2.88 | 2.88 | +0.0% | 58.9% | 58.9% | previous kept |
| 160x224x976 | 1024 | 6 | 1.99 | 4.70 | 4.54 | 4.54 | +0.0% | 43.8% | 43.8% | same as previous |
| 224x464x608 | 640 | 9 | 2.06 | 5.02 | 4.05 | 4.05 | +0.0% | 50.9% | 50.9% | same as previous |
| 256x224x144 | 256 | 1 | 1.70 | 4.41 | 3.38 | 3.37 | +0.1% | 50.2% | 50.3% | new |
| 576x208x736 | 768 | 8 | 2.05 | 4.77 | 4.59 | 4.59 | +0.0% | 44.7% | 44.7% | same as previous |
| 608x432x32 | 128 | 4 | 1.86 | 3.94 | 3.38 | 3.27 | +3.4% | 55.1% | 57.0% | new |
| 656x112x32 | 128 | 5 | 1.91 | 3.20 | 2.68 | 2.67 | +0.6% | 71.4% | 71.8% | new |
| 688x768x912 | 1024 | 3 | 2.47 | 6.81 | 6.04 | 5.89 | +2.5% | 40.9% | 41.9% | new |
| 720x432x352 | 384 | 7 | 1.98 | 5.27 | 4.52 | 4.51 | +0.3% | 43.9% | 44.0% | new |
| 832x896x16 | 128 | 2 | 1.75 | 5.63 | 4.12 | 3.84 | +7.2% | 42.5% | 45.6% | new |

96x224x240 keeps the previous winner: its new candidate measured slower than the previous winner in a separate re-measurement.

## Results, fused GEMM, LDA = LDB = K (`fused_ldaK/`; Tensile client, GPU0 and GPU3 (column), median of rounds 1+)

Category mean: gain vs previous **+2.5%**, vs MAIDAS **40.7% -> 41.6%**
(3 of 10 sizes have a new winner; the others keep the previous winner).
Fused GEMM: Bias (f32) + ScaleAlphaVec, activation none, LDA = LDB = K, LDC = LDD = M. Previous = winner of the
earlier pure padded logic, measured in the same client run as the new winner; a size keeps the previous winner
when it measured faster. Rows marked GPU0 come from one bench of all sizes on GPU0; rows marked GPU3 are the sizes
whose winner was re-selected afterwards, re-measured on GPU3 (compare gains, not absolute us, across GPUs).

| size (MxNxK) | sol | GPU | MAIDAS us | previous us | new us | gain vs previous | previous vs MAIDAS | new vs MAIDAS | winner |
|---|---|---|---|---|---|---|---|---|---|
| 96x224x240 | 0 | GPU0 | 1.70 | 4.10 | 3.90 | +5.2% | 41.4% | 43.6% | new |
| 160x224x976 | 6 | GPU0 | 1.99 | 5.45 | 5.45 | +0.0% | 36.5% | 36.5% | kept |
| 224x464x608 | 9 | GPU0 | 2.06 | 4.95 | 4.95 | +0.0% | 41.6% | 41.6% | kept |
| 256x224x144 | 1 | GPU0 | 1.70 | 3.99 | 3.99 | +0.0% | 42.5% | 42.5% | kept |
| 576x208x736 | 8 | GPU3 | 2.05 | 5.45 | 5.45 | +0.0% | 37.7% | 37.7% | kept |
| 608x432x32 | 4 | GPU0 | 1.86 | 3.93 | 3.93 | +0.0% | 47.4% | 47.4% | kept |
| 656x112x32 | 5 | GPU0 | 1.91 | 3.98 | 3.68 | +8.2% | 48.0% | 52.0% | new |
| 688x768x912 | 3 | GPU0 | 2.47 | 7.68 | 6.90 | +11.3% | 32.1% | 35.8% | new |
| 720x432x352 | 7 | GPU0 | 1.98 | 4.95 | 4.95 | +0.0% | 40.0% | 40.0% | kept |
| 832x896x16 | 2 | GPU3 | 1.75 | 4.47 | 4.47 | +0.0% | 39.2% | 39.2% | kept |

## Winner key parameters, pure GEMM, LDA/LDB padded (11/12 logic, superseded)

| size | sol | kernel | winner |
|---|---|---|---|
| 96x224x240 | 0 | MT32x16x256, MIWT1_1, WG32_2_1, CD4_4, CAIDMn2, TPS None, SS1, VWA1, VWB1, SVW1, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA512, PLR1, CLS0, AG1, PGL0, PAP0, WGM4 | previous kept |
| 160x224x976 | 6 | MT16x16x512, MIWT1_1, WG16_2_1, CD4_2, TPS None, SS0, VWA1, VWB1, SVW8, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA1024, PLR1, CLS0, AG1, PGL0, PAP0, WGM8 | same as previous |
| 224x464x608 | 9 | MT64x16x256, MIWT2_1, WG32_2_1, CD4_2, TPS None, SS0, VWA2, VWB1, SVW8, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA1024, PLR1, CLS0, AG1, PGL0, PAP0, WGM8 | same as previous |
| 256x224x144 | 1 | MT32x16x128, MIWT2_1, WG16_2_1, CD4_2, TPS None, SS1, VWA2, VWB1, SVW2, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA512, PLR3, CLS0, AG1, PGL0, PAP0, WGM8 | new |
| 576x208x736 | 8 | MT32x32x256, MIWT1_1, WG32_4_1, CD4_2, TPS None, SS1, VWA1, VWB1, SVW1, HPLR0, LDSSI1, TDMIM0, LPA8, LBSPPA512, PLR3, CLS0, AG0, PGL0, PAP0, WGM8 | same as previous |
| 608x432x32 | 4 | MT16x128x32, MIWT1_2, WG16_8_1, CD4_4, TPS None, SS1, VWA1, VWB2, SVW1, HPLR0, LDSSI1, TDMIM0, LPA8, LBSPPA256, PLR0, CLS0, AG1, PGL0, PAP0, WGM8 | new |
| 656x112x32 | 5 | MT192x16x32, MIWT3_1, WG64_2_1, CD4_2, TPS None, SS1, VWA1, VWB1, SVW1, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA256, PLR0, CLS0, AG1, PGL0, PAP0, WGM8 | new |
| 688x768x912 | 3 | MT32x48x256, MIWT1_3, WG32_2_1, CD2_2, CAIDMn2, TPS None, SS1, VWA1, VWB1, SVW1, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA512, PLR1, CLS0, AG1, PGL0, PAP0, WGM1 | new |
| 720x432x352 | 7 | MT32x16x128, MIWT1_1, WG32_2_1, CD4_2, TPS None, SS1, VWA1, VWB1, SVW1, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA256, PLR3, CLS0, AG1, PGL0, PAP0, WGM8 | new |
| 832x896x16 | 2 | MT16x128x32, MIWT1_4, WG16_4_1, CD4_2, TPS None, SS1, VWA1, VWB4, SVW1, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA256, PLR0, CLS0, AG1, PGL0, PAP0, WGM8 | new |

## Winner key parameters, fused GEMM, LDA = LDB = K (`fused_ldaK/`)

| size | sol | kernel | winner |
|---|---|---|---|
| 96x224x240 | 0 | MT16x16x256, MIWT1_1, WG16_2_4, CD2_2, TPS None, SS1, VWA1, VWB1, SVW1, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA512, PLR1, CLS0, AG0, PGL0, PAP0, WGM4 | new |
| 160x224x976 | 6 | MT16x16x512, MIWT1_1, WG16_2_1, CD4_2, TPS None, SS0, VWA1, VWB1, SVW8, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA1024, PLR1, CLS0, AG1, PGL0, PAP0, WGM8 | kept |
| 224x464x608 | 9 | MT64x16x256, MIWT2_1, WG32_2_1, CD4_2, TPS None, SS0, VWA2, VWB1, SVW8, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA1024, PLR1, CLS0, AG1, PGL0, PAP0, WGM8 | kept |
| 256x224x144 | 1 | MT32x16x128, MIWT2_1, WG16_2_1, CD4_2, TPS None, SS0, VWA2, VWB1, SVW8, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA512, PLR1, CLS0, AG0, PGL0, PAP0, WGM4 | kept |
| 576x208x736 | 8 | MT32x32x256, MIWT1_1, WG32_4_1, CD4_2, TPS None, SS1, VWA1, VWB1, SVW1, HPLR0, LDSSI1, TDMIM0, LPA8, LBSPPA512, PLR3, CLS0, AG0, PGL0, PAP0, WGM8 | kept |
| 608x432x32 | 4 | MT32x16x32, MIWT1_1, WG32_2_1, CD2_2, TPS None, SS1, VWA1, VWB1, SVW1, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA256, PLR0, CLS0, AG0, PGL0, PAP0, WGM8 | kept |
| 656x112x32 | 5 | MT32x16x32, MIWT2_1, WG16_2_1, CD1_4, TPS None, SS1, VWA2, VWB1, SVW2, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA256, PLR0, CLS0, AG1, PGL0, PAP0, WGM4 | new |
| 688x768x912 | 3 | MT32x48x256, MIWT1_3, WG32_2_2, CD1_1, TPS None, SS1, VWA1, VWB1, SVW1, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA512, PLR1, CLS0, AG0, PGL0, PAP0, WGM8 | new |
| 720x432x352 | 7 | MT32x16x128, MIWT1_1, WG32_2_1, CD4_2, TPS None, SS1, VWA1, VWB1, SVW1, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA256, PLR2, CLS0, AG1, PGL0, PAP0, WGM8 | kept |
| 832x896x16 | 2 | MT16x64x32, MIWT1_4, WG16_2_1, CD2_2, TPS None, SS1, VWA1, VWB4, SVW1, HPLR0, LDSSI0, TDMIM0, LPA8, LBSPPA256, PLR0, CLS0, AG1, PGL0, PAP0, WGM8 | kept |

## Requirements / notes

- gfx1250 (`Device 73f0`), Tensile with TDM (TDMInst 3), TDMIterateMode, LDSSegmentInterleave, HalfPLR, ClusterDim and
  AdaptiveGemm support. TensileCreateLibrary --architecture=gfx1250 on each logic file: 0 rejects.
- The two tables differ in LDA alignment (with LDA = K, K*2 bytes not a multiple of 128 makes TDM loads go
  indirect) and in the fused epilogue, so the two variants can pick different kernels for the same size.
- The tables come from different GPUs and runs (pure: GPU3; fused: GPU0, plus GPU3 rows where marked); compare gains
  within a row, not absolute us across tables.
