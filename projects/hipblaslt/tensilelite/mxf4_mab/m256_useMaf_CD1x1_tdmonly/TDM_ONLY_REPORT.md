# TDM-only experiment: gfx1250 MXFP4 MAB, M=256 N=65536 K=65536

## Summary

We stripped the main loop of the `m256_useMaf_CD1x1` MAB kernel down to TDM loads, TDM descriptor math, L2 prefetch, barriers and loop control. Everything else in the loop was commented out: WMMA, LDS reads, `s_wait_dscnt`, and the LDS-read address VALU. We then benchmarked it against the unmodified kernel.

| M | N | K | TB/s best | avg | std | time min (us) | avg | std | GPU freq | FCLK min | GL2CLK min | TFLOPS best | avg | std | variant |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256 | 65536 | 65536 | 10.100 | 10.100 | 0.001 | 228.45 | 228.46 | 0.02 | 1.088 | 1.525 | 1.532 | 9626.0 | 9625.3 | 0.8 | orig |
| 256 | 65536 | 65536 | 13.037 | 12.980 | 0.040 | 176.99 | 177.76 | 0.55 | 1.798 | 1.785 | 1.868 | 12424.8 | 12370.7 | 38.3 | TDM-only (actual run) |
| 256 | 65536 | 65536 | *10.692* | *10.645* | *0.033* | *215.81* | *216.75* | *0.67* | *1.088* | *1.525* | *1.532* | *10189.9* | *10145.6* | *31.4* | *TDM-only, scaled to orig GL2CLK (estimate)* |

Clock columns are in GHz. The italic row is not a measurement. It is the TDM-only run with its time multiplied by GL2CLK<sub>TDM-only</sub> / GL2CLK<sub>orig</sub> = 1.868 / 1.532 = 1.219. TB/s and TFLOPS are divided by the same factor, and the clock columns are the original kernel's clocks, filled in as the assumption.

Takeaways:

- Even with no math at all, the loop only reaches **13.0 TB/s**, and that is with GL2CLK boosted to 1.868 GHz because WMMA power is gone. **The data-movement path, not WMMA, limits this kernel.**
- At the original kernel's GL2CLK, TDM-only would take about **216.7 µs**, versus 228.5 µs measured for the original. Compute, LDS reads and imperfect overlap cost only about **12 µs (5.4%)** on top of the copy time.
- Most of the 50 µs that TDM-only appears to save (about 39 µs) comes from higher clocks, not from removing work.

## 1. Baseline

| Item | Value |
|---|---|
| rocm-libraries commit | `83e10561a4e` |
| YAML | `tensilelite/Utilities/tensile_generator/perf_yamls/gfx1250/mab/eps5000/mxf4_tn_mab_m256_useMaf_CD1x1_eps5000.yaml` |
| Problem | M=256, N=65536, batch=1, K=65536, MXFP4 A/B (E8 scale, block 32), FP8 D, `Alik_Bljk` |
| Kernel | `Cijk_Alik_Bljk_F4F8S_MXAE8B32_MXBE8B32_BH_UserArgs_MT256x256x512_MI32x16x1_..._CAIDMn2_CD1_1_..._MIWT8_4_..._PGR2_..._WG64_2_1_...` |
| Client settings | EnqueuesPerSync 5000, NumWarmups 200, SyncsPerBenchmark 1, sleep-percent 300 |
| Main loop | `label_LoopBeginL` through `s_cbranch_scc0 label_LoopBeginL` (`.s` lines 3397–4980). Unrolled 3×; each sub-iteration has 128 WMMA, so 384 per loop. |

This folder was copied from the Tensile output for that YAML (`m256_useMaf_CD1x1_eps5000`, not committed). The copy left out `att_runs/`, and all absolute paths in `ClientParameters.ini` and `build/run.sh` were rewritten to point at this folder.

## 2. Procedure

### 2.1 Verify the assembler and linker invocation

These commands come from `tensilelite/Toolchain/Component.py`. The code object version (v5) was read from the original `.o`, whose `EI_ABIVERSION` is 3.

```bash
L=/opt/rocm/llvm/bin
$L/clang -x assembler --target=amdgcn-amd-amdhsa -mcode-object-version=5 -c \
    -mcpu=gfx1250 -mno-wavefrontsize64 kernel.s -o kernel.o
$L/clang --target=amdgcn-amd-amdhsa -Xlinker --build-id=sha1 kernel.o -o TensileLibrary_gfx1250.co
```

Reassembling the **unmodified** `.s` this way reproduced Tensile's `TensileLibrary_gfx1250.co` exactly: identical `.text`, `.rodata` (kernel descriptor) and metadata notes.

### 2.2 Edit the main loop

The edit is done by `experiment/make_tdmonly.py <in.s> <out.s>`. Only lines inside the main loop change; commented lines get a `// TDMONLY ` prefix, and line count is preserved.

| Kept | Commented out |
|---|---|
| `tensor_load_to_lds` (6: A + MXSA, ×3 sub-iterations) | `v_wmma_scale_f32_32x16x128_f4` (384) |
| All TDM descriptor SALU: address increment, tail-folding K/scale, wrap-iteration, last-iteration disable, paired-buffer swap, wave parity | `ds_load_b128` (420) |
| Loop counter, `s_cmp*`, `s_cbranch*` (3), labels | `s_wait_dscnt` (79) |
| `s_wait_tensorcnt` (3), `s_barrier_signal` / `s_barrier_wait` (6 each) | LDS-read address swap VALU: `v_xor_b32` "swap Red Blk" (12), `v_add_nc_u32` "+64K" (6) |
| L2 prefetch `global_prefetch_b8` / `flat_prefetch_b8` (18), their `v_add_co_u32` / `v_add_co_ci_u32` (36) and `s_cmov GL2PrefetchInc*` | `s_set_vgpr_msb` not needed by any kept instruction (414) |
| `s_wait_alu` (8), `s_nop` (1), 54 `s_set_vgpr_msb` | |

Result: 213 instructions kept, 901 commented out, 54 of 468 `s_set_vgpr_msb` kept.

Three correctness details:

1. **VGPR msb.** The prefetch address VGPRs live above v768, written as `v[vgprX-768]`, so they depend on `s_set_vgpr_msb`. For every kept VGPR instruction and every `s_cbranch`, the nearest preceding `s_set_vgpr_msb` is kept. The last one in the loop is also kept, for the loop back-edge and the post-loop code. A check confirmed that every kept VGPR instruction sees the same effective msb as in the original (0 mismatches).
2. **msb "previous" field.** Bits 15:8 of `s_set_vgpr_msb` record the previous msb value. These were recomputed for the kept sequence so it stays self-consistent.
3. **VALU→VMEM wait.** Kept `s_wait_alu depctr_va_vdst(N)` were changed to `depctr_va_vdst(0)` (5 instances). With fewer VALUs in flight, the original N would no longer guarantee that a prefetch sees its freshly updated address. SALU→TDM needs no wait; the prologue issues `tensor_load_to_lds` right after descriptor SALU writes.

The dropped instructions do not write SCC or VCC, so `s_cmp`→`s_cselect`/`s_cbranch` and `v_add_co`→`v_add_co_ci` pairs are unaffected.

### 2.3 Rebuild and verify

The `.s` was reassembled and relinked with the commands in Section 2.1 and installed into this folder. The originals are kept as `*.s.orig`, `*.o.orig` and `TensileLibrary_gfx1250.co.orig`.

Instruction counts in the whole code object (`llvm-objdump -d`):

| Instruction | orig | TDM-only |
|---|---|---|
| `v_wmma` | 416 | 32 (all outside the loop) |
| `ds_load` | 490 | 70 |
| `s_wait_dscnt` | 87 | 8 |
| `tensor_load_to_lds` | 10 | 10 |
| `s_wait_tensorcnt` | 5 | 5 |
| `global_prefetch` / `flat_prefetch` | 13 / 20 | 13 / 20 |
| `s_barrier_signal` | 7 | 7 |

The kernel descriptor (`.rodata`) is byte-identical to the original. Metadata differs only in the build ID.

### 2.4 Benchmark

- **Client:** `new_rel_build_mi450/tensilelite/client/tensilelite-client --config-file <ini>` for both variants. This is the same client binary benchmark-jichang uses.
- **Configs** (`experiment/ini/`):
  - `orig_val.ini`: original kernel, full validation. Run 1 only.
  - `orig_noval.ini`: original kernel, `num-elements-to-validate=0`. Runs 2–3.
  - `tdmonly_noval.ini`: TDM-only kernel, validation off. Runs 1–3. Its results are numerically meaningless.

  All three point at absolute paths on the original machine. The original kernel's code object is available here as `TensileLibrary_gfx1250.co.orig`.
- **Order:** orig ×3, then TDM-only ×3.
- **GPU:** GPU0, exclusive for the whole sequence, acquired through the `gpu-guard run --profile` FIFO queue. The script refuses to start if another user has KFD queues on GPU0. Scripts are in `experiment/bench/`.
- **PM logging:** each run has its own `agt_internal -unilog=PM -unilogallgroups -unilogperiod=50 -i=0` capture. Clocks are reduced with the benchmark-jichang `record-pm` logic (longest interval with average XCD busy ≥ 50%):
  - GPU freq = minimum Post Deep Sleep freq over all XCDs.
  - FCLK min / GL2CLK min = min(AID0, AID1).
  - Each is averaged over the 3 runs.
- **Metrics:** taken from the client CSV row. TB/s = `gbps-bandwidth` / 1000, time = `time-us`, TFLOPS = `gflops` / 1000.

Raw per-run values:

| run | time-us | gbps-bandwidth | validation |
|---|---|---|---|
| orig 1 | 228.491 | 10098.4 | PASSED |
| orig 2 | 228.450 | 10100.2 | NO_CHECK |
| orig 3 | 228.447 | 10100.3 | NO_CHECK |
| TDM-only 1 | 176.986 | 13037.1 | NO_CHECK |
| TDM-only 2 | 178.100 | 12955.6 | NO_CHECK |
| TDM-only 3 | 178.199 | 12948.4 | NO_CHECK |

The original result reproduces the earlier benchmark-jichang measurement of 228.6–228.8 µs.

## 3. Analysis

### 3.1 What the TB/s metric counts

`gbps-bandwidth` comes from `computeByteRWForGEMM()` in `client/src/BenchmarkTimer.cpp`. It counts each tensor once:

| Tensor | Formula | Bytes |
|---|---|---|
| A (FP4) | 256 × 65536 × 0.5 | 8,388,608 |
| B (FP4) | 65536 × 65536 × 0.5 | 2,147,483,648 |
| D (FP8) | 256 × 65536 × 1 | 16,777,216 |
| MXSA | 256 × 65536 / 32 | 524,288 |
| MXSB | 65536 × 65536 / 32 | 134,217,728 |
| **Total** | | **2,307,391,488** |

C is excluded because beta = 0. 2.307 GB / 228.491 µs = 10098.4 GB/s, which matches the client output.

The `mem-read-bytes` column comes from a separate static model (`staticPerformanceModel()`) and is **not** used for TB/s. For FP4 it under-counts by 2×, because `elementSize` (0.5) is divided by `packing` (2) again. It also omits MX scales.

### 3.2 What the hardware moves from L2 into LDS

MT0 = M = 256 and MT1 = 256, so there are 1 × 256 = 256 WGs, one per CU, each walking the full K. Each WG loads all of A, its own B tile, all of MXSA and its own MXSB tile: 8 MiB + 8 MiB + 512 KiB + 512 KiB = **17 MiB**. Over 256 WGs that is 4352 MiB ≈ **4.56 GB**, about 2× the metric's bytes. The extra half is A being re-loaded by every WG.

The kernel uses ClusterDim [1,1], so there is no TDM multicast. The "A" and "B" TDM descriptors share SGPRs (`.set sgprtdmBGroup0, sgprtdmAGroup0+0`), and even/odd waves issue the A/B loads by wave parity.

| Variant | L2→LDS throughput | Per GL2CLK | Per FCLK |
|---|---|---|---|
| orig | 4.56 GB / 228.46 µs ≈ 20.0 TB/s | ≈ 13.0 KB | ≈ 13.1 KB |
| TDM-only | 4.56 GB / 177.76 µs ≈ 25.7 TB/s | ≈ 13.7 KB | ≈ 14.4 KB |

Bytes moved per fabric/L2 clock are within 5–10% between the two variants. Removing all math mostly lets the clocks rise; it barely changes per-clock copy efficiency. This on-die traffic is derived from the tiling, not measured with PMC.

### 3.3 Time breakdown

The scaled row assumes copy time is proportional to 1/GL2CLK.

| Step | Time | Delta | Cause |
|---|---|---|---|
| 20 TB/s target | ~115 µs | | |
| TDM-only, boosted clocks (measured) | 177.8 µs | +63 µs | The L2→LDS path must move 2× the metric bytes (A re-loaded per WG) |
| TDM-only at orig GL2CLK (estimate) | ~216.7 µs | +39 µs | WMMA power lowers GL2CLK 1.868 → 1.532 and FCLK 1.785 → 1.525 GHz |
| orig (measured) | 228.5 µs | +12 µs | WMMA / LDS reads / barriers not fully overlapped with TDM |

This matches the earlier ATT analysis of the same kernel. The dominant bubble per loop is `s_wait_tensorcnt 2`, which waits for the A-tile TDM load.

## 4. Conclusions

1. With this tiling, the kernel is bound by L2→LDS data movement. Perfect compute/copy overlap would gain at most about 5% (about 10.6 TB/s).
2. Reaching higher TB/s requires reducing the on-die traffic, mainly A being re-loaded by all 256 WGs. Candidates:
   - TDM multicast of A along N, i.e. `ClusterDim: [[1, k]]`. `maskA` in `Components/ClusterLoad.py` spans `ClusterDim[1]` WGs along N.
   - A larger MT1.

   For reference, the same useMaf kernel with ClusterDim [4,4] runs at 5.49 TB/s (420 µs) on this problem, because M has only one WG row. So the cluster shape must match the problem.
3. WMMA power costs about 18% in GL2CLK/FCLK, and copy time follows the clock. Lower power or less data movement helps twice.

## 5. Caveats

- The scaled row assumes linear scaling with GL2CLK, which makes it an upper bound on time; the HBM-side portion does not scale with GL2CLK. Scaling by FCLK instead gives about 208.1 µs (11.09 TB/s).
- The GPU clock also rose (1.09 → 1.80 GHz) in the TDM-only run. Its effect on TDM issue and descriptor SALU is not separated out.
- It is unknown whether the re-loaded A hits in L2 or falls through to MALL.
- To measure instead of scale, rerun TDM-only with FCLK and GL2CLK locked near 1.53 GHz, or with power-only WMMA added back to pull clocks down.

## 6. Folder layout

| Path | Contents |
|---|---|
| `1_BenchmarkProblems/.../00_Final/caches/ec3755479d31/source/build_tmp/SOURCE/assembly/*.s` | TDM-only kernel source. `*.s.orig` is the original. |
| `.../assembly/*.o`, `*.o.orig` | Assembled objects |
| `.../source/library/gfx1250/TensileLibrary_gfx1250.co` | TDM-only code object. `*.co.orig` is the original. |
| `.../source/ClientParameters.ini`, `.../00_Final/build/run.sh` | Client config and run script for this folder |
| `experiment/make_tdmonly.py` | Loop-editing script |
| `experiment/ini/` | Exact client configs used for the benchmark |
| `experiment/bench/` | GPU0 gpu-guard pipeline and benchmark scripts, plus console log |
| `experiment/results/` | Result tables, `pm-summary.csv`, per-run client logs. Raw PM CSVs (34 MB) are not committed. |

Reproduce the TDM-only build from the original source:

```bash
S=1_BenchmarkProblems/Cijk_Alik_Bljk_F4F8S_MXAE8B32_MXBE8B32_BH_UserArgs_00_00/00_Final/caches/ec3755479d31/source
A=$S/build_tmp/SOURCE/assembly/Cijk_Alik_Bljk_F4F8S_MXAE8B32_MXBE8B32_BH_UserArMDRFh8MNsKA_e7P1W9AwczsB1I8rSHi9AVK7wH9377I=
python3 experiment/make_tdmonly.py "$A.s.orig" "$A.s"
/opt/rocm/llvm/bin/clang -x assembler --target=amdgcn-amd-amdhsa -mcode-object-version=5 -c \
    -mcpu=gfx1250 -mno-wavefrontsize64 "$A.s" -o "$A.o"
/opt/rocm/llvm/bin/clang --target=amdgcn-amd-amdhsa -Xlinker --build-id=sha1 "$A.o" \
    -o $S/library/gfx1250/TensileLibrary_gfx1250.co
```
