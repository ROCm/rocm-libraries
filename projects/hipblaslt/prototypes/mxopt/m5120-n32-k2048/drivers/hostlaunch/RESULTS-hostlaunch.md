# m5120-n32-k2048 through native hipBLASLt host launch

All 42 row/modes use AITER `hipb_mm(..., solution_index=N)` and native hipBLASLt workspace, argument packing, grid calculation and HIP launch. Exported symbols are preserved; separate normal code objects prevent distinct accepted source bytes sharing one symbol from being deduplicated. Actual capture module paths and code-object SHA256 values are checked against the normal-build manifest. Accepted source files and old medians remain unchanged.

Launch classifications: {'identical recorded fields': 42}. Binary identity: 42/42. Strict FP32/20-repeat determinism/300-stress/wrong-scale negative/head-tail guards: 42/42.

Control gate: PASS; None. Complete-chain three-order retiming: accepted. Earlier symbol-collapsed measurements are superseded and excluded.

| Control row/mode | Accepted µs | Native host µs | Δ µs | Tolerance µs | Result |
|---|---:|---:|---:|---:|---|
| row00-p1 | 6.5296 | 6.5108 | -0.0188 | 0.1306 | PASS |
| row00-p0 | 7.0189 | 6.9927 | -0.0262 | 0.1404 | PASS |
| row01-p1 | 7.3853 | 7.3507 | -0.0346 | 0.1477 | PASS |
| row01-p0 | 7.7473 | 7.6999 | -0.0474 | 0.1549 | PASS |
| row20-p1 | 4.2871 | 4.2811 | -0.0060 | 0.0857 | PASS |
| row20-p0 | 4.8865 | 4.8510 | -0.0356 | 0.0977 | PASS |

| Row | Mode | Solution index | Launch / strict | Accepted µs | Native chain µs | Δ µs | Host hacks |
|---:|---:|---:|---|---:|---:|---:|---|
| 0 tuned | 1 | 0 | identical recorded fields / PASS | 6.5296 | — | — | kernarg-preload-loads.host |
| 0 tuned | 0 | 1 | identical recorded fields / PASS | 7.0189 | — | — | kernarg-preload-loads.host |
| 1 base | 1 | 2 | identical recorded fields / PASS | 7.3853 | 7.3492 | -0.0361 | kernarg-preload-loads.host |
| 1 base | 0 | 3 | identical recorded fields / PASS | 7.7473 | 7.7095 | -0.0378 | kernarg-preload-loads.host |
| 2 miarchvgpr_generated | 1 | 4 | identical recorded fields / PASS | 7.3805 | 7.3470 | -0.0335 | kernarg-preload-loads.host |
| 2 miarchvgpr_generated | 0 | 5 | identical recorded fields / PASS | 7.7393 | 7.6883 | -0.0511 | kernarg-preload-loads.host |
| 3 specialized_generated | 1 | 6 | identical recorded fields / PASS | 6.8072 | 6.7687 | -0.0385 | kernarg-preload-loads.host |
| 3 specialized_generated | 0 | 7 | identical recorded fields / PASS | 7.3027 | 7.2564 | -0.0463 | kernarg-preload-loads.host |
| 4 unroll_generated | 1 | 8 | identical recorded fields / PASS | 6.8217 | 6.7699 | -0.0519 | kernarg-preload-loads.host |
| 4 unroll_generated | 0 | 9 | identical recorded fields / PASS | 7.2923 | 7.2436 | -0.0487 | kernarg-preload-loads.host |
| 5 core_ring_step | 1 | 10 | identical recorded fields / PASS | 5.9079 | 5.8922 | -0.0157 | kernarg-preload-loads.host |
| 5 core_ring_step | 0 | 11 | identical recorded fields / PASS | 6.3698 | 6.3504 | -0.0194 | kernarg-preload-loads.host |
| 6 core_s5120_c2_kpl | 1 | 12 | identical recorded fields / PASS | 5.5668 | 5.5496 | -0.0172 | kernarg-preload-loads.host |
| 6 core_s5120_c2_kpl | 0 | 13 | identical recorded fields / PASS | 6.0956 | 6.0601 | -0.0355 | kernarg-preload-loads.host |
| 7 core_s5120_c3_cs | 1 | 14 | identical recorded fields / PASS | 5.5168 | 5.4961 | -0.0207 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 7 core_s5120_c3_cs | 0 | 15 | identical recorded fields / PASS | 6.0291 | 5.9905 | -0.0386 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 8 core_s5120_c4_sp | 1 | 16 | identical recorded fields / PASS | 5.4825 | 5.4637 | -0.0188 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 8 core_s5120_c4_sp | 0 | 17 | identical recorded fields / PASS | 6.0013 | 5.9718 | -0.0295 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 9 core_preshuffle_lds | 1 | 18 | identical recorded fields / PASS | 5.9576 | 5.9224 | -0.0353 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 9 core_preshuffle_lds | 0 | 19 | identical recorded fields / PASS | 6.4738 | 6.4309 | -0.0429 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 10 core_register_weights | 1 | 20 | identical recorded fields / PASS | 5.1924 | 5.1857 | -0.0067 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 10 core_register_weights | 0 | 21 | identical recorded fields / PASS | 5.7181 | 5.6933 | -0.0248 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 11 store_hint | 1 | 22 | identical recorded fields / PASS | 5.1358 | 5.1283 | -0.0075 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 11 store_hint | 0 | 23 | identical recorded fields / PASS | 5.6620 | 5.6412 | -0.0208 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 12 activation_lookahead | 1 | 24 | identical recorded fields / PASS | 5.0344 | 5.0192 | -0.0152 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 12 activation_lookahead | 0 | 25 | identical recorded fields / PASS | 5.5684 | 5.5345 | -0.0338 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 13 mfma_interleave | 1 | 26 | identical recorded fields / PASS | 5.0266 | 5.0148 | -0.0118 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 13 mfma_interleave | 0 | 27 | identical recorded fields / PASS | 5.5601 | 5.5293 | -0.0308 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 14 cross_prefetch | 1 | 28 | identical recorded fields / PASS | 5.0317 | 5.0202 | -0.0115 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 14 cross_prefetch | 0 | 29 | identical recorded fields / PASS | 5.5335 | 5.5055 | -0.0280 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 15 aligned_scale_hoist | 1 | 30 | identical recorded fields / PASS | 5.0083 | 4.9963 | -0.0120 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 15 aligned_scale_hoist | 0 | 31 | identical recorded fields / PASS | 5.4949 | 5.4754 | -0.0195 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 16 specialized_epilogue | 1 | 32 | identical recorded fields / PASS | 4.8560 | 4.8416 | -0.0144 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 16 specialized_epilogue | 0 | 33 | identical recorded fields / PASS | 5.4152 | 5.3866 | -0.0286 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 17 entry_fill | 1 | 34 | identical recorded fields / PASS | 4.7665 | 4.7466 | -0.0199 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 17 entry_fill | 0 | 35 | identical recorded fields / PASS | 5.3157 | 5.2796 | -0.0361 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 18 weight_window | 1 | 36 | identical recorded fields / PASS | 4.3603 | 4.3508 | -0.0094 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 18 weight_window | 0 | 37 | identical recorded fields / PASS | 4.9130 | 4.8814 | -0.0315 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 19 epilogue_trim_final | 1 | 38 | identical recorded fields / PASS | 4.3146 | 4.3030 | -0.0116 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 19 epilogue_trim_final | 0 | 39 | identical recorded fields / PASS | 4.8974 | 4.8696 | -0.0278 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 20 accumulator_zero_init | 1 | 40 | identical recorded fields / PASS | 4.2871 | 4.2855 | -0.0016 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 20 accumulator_zero_init | 0 | 41 | identical recorded fields / PASS | 4.8865 | 4.8530 | -0.0335 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |

Every actual launch, full kernel-argument byte string, recorded field comparison, mapped native library list, strict checks and library source/code-object hash is in [results.json](results.json) and [library-manifest.json](library-manifest.json). Three paired orders use ≥400 MiB rotated inputs, HIP graph replay, same-process FlyDSL and an identical-copy control; the recorded graph node counts include the complete call. Detailed verified timing records are retained in `timing/`.

Host hacks:

- `AIHPBLAS-5999-compact-scales.host`: [commit 3f43f179e3e1](https://github.com/ROCm/rocm-libraries/commit/3f43f179e3e189d25857b4df3e617e8c77aa97d4).
- `kernarg-preload-loads.host`: [commit e1de3cfacd37](https://github.com/ROCm/rocm-libraries/commit/e1de3cfacd3732a26639c1410f6fabfe3841d0b8).
- `last-arrival-splitk.host`: [commit 70b82507d43e](https://github.com/ROCm/rocm-libraries/commit/70b82507d43ea73f63ac5c948b3b20fce3c7579d).
- `splitk-xcd-colocation.host`: [commit 65bb55327a8f](https://github.com/ROCm/rocm-libraries/commit/65bb55327a8fbe23a2f86579348999daee75b208).
- `weight-sharing-xcd-map.host`: [commit 9a0aad189ba6](https://github.com/ROCm/rocm-libraries/commit/9a0aad189ba6706340912ae1add069d5df946eff).
- `five-way-split-k.host`: [commit a4c3ef78d2d0](https://github.com/ROCm/rocm-libraries/commit/a4c3ef78d2d015f085fab278bc099f8c967e65ed).
- `xcd-grouping.host`: [commit 0fb8911c3a74](https://github.com/ROCm/rocm-libraries/commit/0fb8911c3a747ca840b4ee657453d7e9339395b4).

Static hazard evidence remains the accepted case-study evidence: final regeneration proves the same source bytes. The dynamic validation was repeated through native hipBLASLt. FP32 reference bounds are `abs(reference)*2^-7 + RMS(reference)*2^-10`, relative L2 <0.005, finite output, and zero elements outside the bound.
