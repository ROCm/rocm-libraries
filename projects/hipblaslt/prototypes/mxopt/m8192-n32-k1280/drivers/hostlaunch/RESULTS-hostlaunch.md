# m8192-n32-k1280 through native hipBLASLt host launch

All 40 row/modes use AITER `hipb_mm(..., solution_index=N)` and native hipBLASLt workspace, argument packing, grid calculation and HIP launch. Exported symbols are preserved; separate normal code objects prevent distinct accepted source bytes sharing one symbol from being deduplicated. Actual capture module paths and code-object SHA256 values are checked against the normal-build manifest. Accepted source files and old medians remain unchanged.

Launch classifications: {'identical recorded fields': 40}. Binary identity: 40/40. Strict FP32/20-repeat determinism/300-stress/wrong-scale negative/head-tail guards: 40/40.

Control gate: BLOCKED; missing accepted medians or control reproduction miss; chain remains gated. Complete-chain three-order retiming: not accepted; no verified qualifying chain set. Earlier symbol-collapsed measurements are superseded and excluded.

| Control row/mode | Accepted µs | Native host µs | Δ µs | Tolerance µs | Result |
|---|---:|---:|---:|---:|---|
| row00-p1 | 6.0509 | 6.0760 | 0.0251 | 0.1529 | PASS |
| row00-p0 | — | 6.5164 | — | — | missing baseline |
| row01-p1 | 6.1364 | 6.1847 | 0.0483 | 0.1529 | PASS |
| row01-p0 | 6.4805 | 6.5406 | 0.0600 | 0.1529 | PASS |
| row19-p1 | 3.8415 | 3.8500 | 0.0086 | 0.1529 | PASS |
| row19-p0 | 4.3961 | 4.4016 | 0.0055 | 0.1529 | PASS |

| Row | Mode | Solution index | Launch / strict | Accepted µs | Native chain µs | Δ µs | Host hacks |
|---:|---:|---:|---|---:|---:|---:|---|
| 0 tuned | 1 | 0 | identical recorded fields / PASS | 6.0509 | — | — | kernarg-preload-loads.host |
| 0 tuned | 0 | 1 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host |
| 1 chain_base | 1 | 2 | identical recorded fields / PASS | 6.1364 | — | — | kernarg-preload-loads.host |
| 1 chain_base | 0 | 3 | identical recorded fields / PASS | 6.4805 | — | — | kernarg-preload-loads.host |
| 2 miarchvgpr_generated | 1 | 4 | identical recorded fields / PASS | 6.1150 | — | — | kernarg-preload-loads.host |
| 2 miarchvgpr_generated | 0 | 5 | identical recorded fields / PASS | 6.4850 | — | — | kernarg-preload-loads.host |
| 3 specialized_generated | 1 | 6 | identical recorded fields / PASS | 5.5571 | — | — | kernarg-preload-loads.host |
| 3 specialized_generated | 0 | 7 | identical recorded fields / PASS | 6.0574 | — | — | kernarg-preload-loads.host |
| 4 unroll_generated | 1 | 8 | identical recorded fields / PASS | 5.5493 | — | — | kernarg-preload-loads.host |
| 4 unroll_generated | 0 | 9 | identical recorded fields / PASS | 6.0283 | — | — | kernarg-preload-loads.host |
| 5 ring_step | 1 | 10 | identical recorded fields / PASS | 4.9400 | — | — | kernarg-preload-loads.host |
| 5 ring_step | 0 | 11 | identical recorded fields / PASS | 5.4208 | — | — | kernarg-preload-loads.host |
| 6 kernarg_loads | 1 | 12 | identical recorded fields / PASS | 4.7068 | — | — | kernarg-preload-loads.host |
| 6 kernarg_loads | 0 | 13 | identical recorded fields / PASS | 5.2374 | — | — | kernarg-preload-loads.host |
| 7 compact | 1 | 14 | identical recorded fields / PASS | 4.7034 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 7 compact | 0 | 15 | identical recorded fields / PASS | 5.2132 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 8 scales | 1 | 16 | identical recorded fields / PASS | 4.6917 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 8 scales | 0 | 17 | identical recorded fields / PASS | 5.2020 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 9 preshuffle_lds | 1 | 18 | identical recorded fields / PASS | 4.9124 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 9 preshuffle_lds | 0 | 19 | identical recorded fields / PASS | 5.4291 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 10 no_entry_register_weights | 1 | 20 | identical recorded fields / PASS | 4.3822 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 10 no_entry_register_weights | 0 | 21 | identical recorded fields / PASS | 4.8969 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 11 no_entry_activation | 1 | 22 | identical recorded fields / PASS | 4.3351 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 11 no_entry_activation | 0 | 23 | identical recorded fields / PASS | 4.8465 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 12 mfma_interleave | 1 | 24 | identical recorded fields / PASS | 4.3199 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 12 mfma_interleave | 0 | 25 | identical recorded fields / PASS | 4.8337 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 13 cross_prefetch | 1 | 26 | identical recorded fields / PASS | 4.3370 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 13 cross_prefetch | 0 | 27 | identical recorded fields / PASS | 4.8219 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 14 aligned_scale_hoist | 1 | 28 | identical recorded fields / PASS | 4.3113 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 14 aligned_scale_hoist | 0 | 29 | identical recorded fields / PASS | 4.7937 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 15 specialized_epilogue | 1 | 30 | identical recorded fields / PASS | 4.1501 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 15 specialized_epilogue | 0 | 31 | identical recorded fields / PASS | 4.7071 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 16 entry_fill | 1 | 32 | identical recorded fields / PASS | 4.2838 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 16 entry_fill | 0 | 33 | identical recorded fields / PASS | 4.8320 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 17 weight_window | 1 | 34 | identical recorded fields / PASS | 3.8702 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 17 weight_window | 0 | 35 | identical recorded fields / PASS | 4.4008 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 18 epilogue_trim_final | 1 | 36 | identical recorded fields / PASS | 3.8444 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 18 epilogue_trim_final | 0 | 37 | identical recorded fields / PASS | 4.3988 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 19 accumulator_zero_init | 1 | 38 | identical recorded fields / PASS | 3.8415 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 19 accumulator_zero_init | 0 | 39 | identical recorded fields / PASS | 4.3961 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |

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
