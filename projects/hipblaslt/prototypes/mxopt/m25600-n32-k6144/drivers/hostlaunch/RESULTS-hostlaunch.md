# m25600-n32-k6144 through native hipBLASLt host launch

All 40 row/modes use AITER `hipb_mm(..., solution_index=N)` and native hipBLASLt workspace, argument packing, grid calculation and HIP launch. Exported symbols are preserved; separate normal code objects prevent distinct accepted source bytes sharing one symbol from being deduplicated. Actual capture module paths and code-object SHA256 values are checked against the normal-build manifest. Accepted source files and old medians remain unchanged.

Launch classifications: {'identical recorded fields': 40}. Binary identity: 40/40. Strict FP32/20-repeat determinism/300-stress/wrong-scale negative/head-tail guards: 40/40.

Control gate: BLOCKED; missing accepted medians or control reproduction miss; chain remains gated. Complete-chain three-order retiming: not accepted; no verified qualifying chain set. Earlier symbol-collapsed measurements are superseded and excluded.

| Control row/mode | Accepted µs | Native host µs | Δ µs | Tolerance µs | Result |
|---|---:|---:|---:|---:|---|
| row00-p1 | 29.6207 | 29.6724 | 0.0517 | 0.6785 | PASS |
| row00-p0 | — | 30.1324 | — | — | missing baseline |
| row01-p1 | 29.9182 | 30.1814 | 0.2632 | 0.6785 | PASS |
| row01-p0 | 30.2297 | 30.4692 | 0.2395 | 0.6785 | PASS |
| row19-p1 | 25.6897 | 25.0286 | -0.6610 | 0.6785 | PASS |
| row19-p0 | 25.6772 | 25.0200 | -0.6572 | 0.6785 | PASS |

| Row | Mode | Solution index | Launch / strict | Accepted µs | Native chain µs | Δ µs | Host hacks |
|---:|---:|---:|---|---:|---:|---:|---|
| 0 n25600_tuned | 1 | 0 | identical recorded fields / PASS | 29.6207 | — | — | kernarg-preload-loads.host |
| 0 n25600_tuned | 0 | 1 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host |
| 1 chain_base | 1 | 2 | identical recorded fields / PASS | 29.9182 | — | — | kernarg-preload-loads.host |
| 1 chain_base | 0 | 3 | identical recorded fields / PASS | 30.2297 | — | — | kernarg-preload-loads.host |
| 2 n25600_ring3 | 1 | 4 | identical recorded fields / PASS | 29.5897 | — | — | kernarg-preload-loads.host |
| 2 n25600_ring3 | 0 | 5 | identical recorded fields / PASS | 29.6927 | — | — | kernarg-preload-loads.host |
| 3 n25600_pre | 1 | 6 | identical recorded fields / PASS | 29.0872 | — | — | kernarg-preload-loads.host |
| 3 n25600_pre | 0 | 7 | identical recorded fields / PASS | 29.3832 | — | — | kernarg-preload-loads.host |
| 4 lds_k_loop_unroll4 | 1 | 8 | identical recorded fields / PASS | 28.9827 | — | — | kernarg-preload-loads.host |
| 4 lds_k_loop_unroll4 | 0 | 9 | identical recorded fields / PASS | 29.3109 | — | — | kernarg-preload-loads.host |
| 5 dtv_only | 1 | 10 | identical recorded fields / PASS | 28.7437 | — | — | kernarg-preload-loads.host |
| 5 dtv_only | 0 | 11 | identical recorded fields / PASS | 29.0392 | — | — | kernarg-preload-loads.host |
| 6 n25600_dtv3 | 1 | 12 | identical recorded fields / PASS | 28.8837 | — | — | kernarg-preload-loads.host |
| 6 n25600_dtv3 | 0 | 13 | identical recorded fields / PASS | 29.1737 | — | — | kernarg-preload-loads.host |
| 7 n25600_cs | 1 | 14 | identical recorded fields / PASS | 28.2302 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 7 n25600_cs | 0 | 15 | identical recorded fields / PASS | 28.5382 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 8 n25600_dec | 1 | 16 | identical recorded fields / PASS | 28.2451 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 8 n25600_dec | 0 | 17 | identical recorded fields / PASS | 28.5157 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 9 n25600_early | 1 | 18 | identical recorded fields / PASS | 27.3906 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 9 n25600_early | 0 | 19 | identical recorded fields / PASS | 27.6581 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 10 n25600_spre | 1 | 20 | identical recorded fields / PASS | 27.3912 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 10 n25600_spre | 0 | 21 | identical recorded fields / PASS | 27.6652 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 11 n25600_look | 1 | 22 | identical recorded fields / PASS | 27.2754 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 11 n25600_look | 0 | 23 | identical recorded fields / PASS | 27.4524 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 12 n25600_wide | 1 | 24 | identical recorded fields / PASS | 27.1907 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 12 n25600_wide | 0 | 25 | identical recorded fields / PASS | 27.4317 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 13 specialized_guarded_epilogue | 1 | 26 | identical recorded fields / PASS | 26.1177 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 13 specialized_guarded_epilogue | 0 | 27 | identical recorded fields / PASS | 26.0692 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 14 native_xcc8 | 1 | 28 | identical recorded fields / PASS | 26.0122 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 14 native_xcc8 | 0 | 29 | identical recorded fields / PASS | 25.9581 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 15 plain_output_store | 1 | 30 | identical recorded fields / PASS | 25.9612 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 15 plain_output_store | 0 | 31 | identical recorded fields / PASS | 25.9437 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 16 add_copy | 1 | 32 | identical recorded fields / PASS | 25.9010 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 16 add_copy | 0 | 33 | identical recorded fields / PASS | 25.9471 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 17 add_loadspread | 1 | 34 | identical recorded fields / PASS | 25.7187 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 17 add_loadspread | 0 | 35 | identical recorded fields / PASS | 25.7129 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 18 term_trim | 1 | 36 | identical recorded fields / PASS | 25.7071 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 18 term_trim | 0 | 37 | identical recorded fields / PASS | 25.7068 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 19 accumulator_zero_init | 1 | 38 | identical recorded fields / PASS | 25.6897 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 19 accumulator_zero_init | 0 | 39 | identical recorded fields / PASS | 25.6772 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |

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
