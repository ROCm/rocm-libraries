# m4096-n128-k1280 through native hipBLASLt host launch

All 42 row/modes use AITER `hipb_mm(..., solution_index=N)` and native hipBLASLt workspace, argument packing, grid calculation and HIP launch. Exported symbols are preserved; separate normal code objects prevent distinct accepted source bytes sharing one symbol from being deduplicated. Actual capture module paths and code-object SHA256 values are checked against the normal-build manifest. Accepted source files and old medians remain unchanged.

Launch classifications: {'identical recorded fields': 42}. Binary identity: 42/42. Strict FP32/20-repeat determinism/300-stress/wrong-scale negative/head-tail guards: 42/42.

Control gate: PASS; None. Complete-chain three-order retiming: accepted. Earlier symbol-collapsed measurements are superseded and excluded.

| Control row/mode | Accepted µs | Native host µs | Δ µs | Tolerance µs | Result |
|---|---:|---:|---:|---:|---|
| row00-p1 | 6.3464 | 6.3433 | -0.0032 | 0.1269 | PASS |
| row00-p0 | 6.7821 | 6.7720 | -0.0101 | 0.1356 | PASS |
| row01-p1 | 6.4869 | 6.4794 | -0.0075 | 0.1297 | PASS |
| row01-p0 | 6.9260 | 6.9085 | -0.0175 | 0.1385 | PASS |
| row20-p1 | 3.9301 | 3.9238 | -0.0062 | 0.0786 | PASS |
| row20-p0 | 4.6891 | 4.6664 | -0.0226 | 0.0938 | PASS |

| Row | Mode | Solution index | Launch / strict | Accepted µs | Native chain µs | Δ µs | Host hacks |
|---:|---:|---:|---|---:|---:|---:|---|
| 0 tuned | 1 | 0 | identical recorded fields / PASS | 6.3464 | — | — | kernarg-preload-loads.host |
| 0 tuned | 0 | 1 | identical recorded fields / PASS | 6.7821 | — | — | kernarg-preload-loads.host |
| 1 base | 1 | 2 | identical recorded fields / PASS | 6.4869 | 6.4876 | 0.0006 | kernarg-preload-loads.host |
| 1 base | 0 | 3 | identical recorded fields / PASS | 6.9260 | 6.9128 | -0.0132 | kernarg-preload-loads.host |
| 2 miarchvgpr_generated | 1 | 4 | identical recorded fields / PASS | 6.4839 | 6.4884 | 0.0046 | kernarg-preload-loads.host |
| 2 miarchvgpr_generated | 0 | 5 | identical recorded fields / PASS | 6.9046 | 6.8929 | -0.0117 | kernarg-preload-loads.host |
| 3 specialized_generated | 1 | 6 | identical recorded fields / PASS | 6.3687 | 6.3728 | 0.0041 | kernarg-preload-loads.host |
| 3 specialized_generated | 0 | 7 | identical recorded fields / PASS | 6.9237 | 6.9168 | -0.0069 | kernarg-preload-loads.host |
| 4 unroll_generated | 1 | 8 | identical recorded fields / PASS | 6.3663 | 6.3690 | 0.0027 | kernarg-preload-loads.host |
| 4 unroll_generated | 0 | 9 | identical recorded fields / PASS | 6.9327 | 6.9271 | -0.0056 | kernarg-preload-loads.host |
| 5 ring_step | 1 | 10 | identical recorded fields / PASS | 5.8596 | 5.8564 | -0.0032 | kernarg-preload-loads.host |
| 5 ring_step | 0 | 11 | identical recorded fields / PASS | 6.4334 | 6.4210 | -0.0124 | kernarg-preload-loads.host |
| 6 kernarg_loads | 1 | 12 | identical recorded fields / PASS | 5.4838 | 5.4780 | -0.0058 | kernarg-preload-loads.host |
| 6 kernarg_loads | 0 | 13 | identical recorded fields / PASS | 6.0873 | 6.0715 | -0.0158 | kernarg-preload-loads.host |
| 7 compact | 1 | 14 | identical recorded fields / PASS | 5.4563 | 5.4492 | -0.0071 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 7 compact | 0 | 15 | identical recorded fields / PASS | 6.0573 | 6.0438 | -0.0135 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 8 scales | 1 | 16 | identical recorded fields / PASS | 5.4336 | 5.4292 | -0.0045 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 8 scales | 0 | 17 | identical recorded fields / PASS | 6.0418 | 6.0281 | -0.0137 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 9 preshuffle_lds | 1 | 18 | identical recorded fields / PASS | 5.1980 | 5.1880 | -0.0100 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 9 preshuffle_lds | 0 | 19 | identical recorded fields / PASS | 5.8081 | 5.7848 | -0.0233 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 10 no_entry_register_weights | 1 | 20 | identical recorded fields / PASS | 4.5622 | 4.5555 | -0.0068 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 10 no_entry_register_weights | 0 | 21 | identical recorded fields / PASS | 5.1907 | 5.1802 | -0.0105 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 11 store_hint | 1 | 22 | identical recorded fields / PASS | 4.5131 | 4.5109 | -0.0022 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 11 store_hint | 0 | 23 | identical recorded fields / PASS | 5.1470 | 5.1379 | -0.0091 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 12 no_entry_activation | 1 | 24 | identical recorded fields / PASS | 4.4305 | 4.4264 | -0.0042 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 12 no_entry_activation | 0 | 25 | identical recorded fields / PASS | 5.0431 | 5.0364 | -0.0068 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 13 mfma_interleave | 1 | 26 | identical recorded fields / PASS | 4.4280 | 4.4247 | -0.0033 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 13 mfma_interleave | 0 | 27 | identical recorded fields / PASS | 5.0367 | 5.0325 | -0.0041 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 14 aligned_scale_hoist | 1 | 28 | identical recorded fields / PASS | 4.4119 | 4.4042 | -0.0077 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 14 aligned_scale_hoist | 0 | 29 | identical recorded fields / PASS | 5.0206 | 5.0226 | 0.0020 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 15 specialized_epilogue | 1 | 30 | identical recorded fields / PASS | 4.2798 | 4.2752 | -0.0046 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 15 specialized_epilogue | 0 | 31 | identical recorded fields / PASS | 4.9397 | 4.9387 | -0.0011 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 16 entry_fill | 1 | 32 | identical recorded fields / PASS | 4.2761 | 4.2769 | 0.0008 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 16 entry_fill | 0 | 33 | identical recorded fields / PASS | 4.9352 | 4.9276 | -0.0075 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 17 weight_window | 1 | 34 | identical recorded fields / PASS | 4.0424 | 4.0390 | -0.0034 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 17 weight_window | 0 | 35 | identical recorded fields / PASS | 4.6829 | 4.6771 | -0.0058 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 18 epilogue_trim_final | 1 | 36 | identical recorded fields / PASS | 3.9993 | 3.9975 | -0.0018 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 18 epilogue_trim_final | 0 | 37 | identical recorded fields / PASS | 4.6818 | 4.6778 | -0.0040 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 19 accumulator_zero_init | 1 | 38 | identical recorded fields / PASS | 4.0019 | 4.0015 | -0.0004 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 19 accumulator_zero_init | 0 | 39 | identical recorded fields / PASS | 4.6891 | 4.6776 | -0.0115 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 20 wide_store | 1 | 40 | identical recorded fields / PASS | 3.9301 | 3.9263 | -0.0037 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 20 wide_store | 0 | 41 | identical recorded fields / PASS | 4.6891 | 4.6789 | -0.0102 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |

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
