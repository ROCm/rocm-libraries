# m4096-n32-k1280 through native hipBLASLt host launch

All 44 row/modes use AITER `hipb_mm(..., solution_index=N)` and native hipBLASLt workspace, argument packing, grid calculation and HIP launch. Exported symbols are preserved; separate normal code objects prevent distinct accepted source bytes sharing one symbol from being deduplicated. Actual capture module paths and code-object SHA256 values are checked against the normal-build manifest. Accepted source files and old medians remain unchanged.

Launch classifications: {'identical recorded fields': 44}. Binary identity: 44/44. Strict FP32/20-repeat determinism/300-stress/wrong-scale negative/head-tail guards: 44/44.

Control gate: BLOCKED; missing accepted medians or control reproduction miss; chain remains gated. Complete-chain three-order retiming: not accepted; no verified qualifying chain set. Earlier symbol-collapsed measurements are superseded and excluded.

| Control row/mode | Accepted µs | Native host µs | Δ µs | Tolerance µs | Result |
|---|---:|---:|---:|---:|---|
| row00-p1 | 5.7178 | 5.7302 | 0.0124 | 0.1144 | PASS |
| row00-p0 | — | 6.0269 | — | — | missing baseline |
| row01-p1 | 5.9338 | 6.0052 | 0.0714 | 0.1187 | PASS |
| row01-p0 | 6.2867 | 6.3525 | 0.0658 | 0.1257 | PASS |
| row21-p1 | 3.0893 | 3.1153 | 0.0260 | 0.0618 | PASS |
| row21-p0 | 3.6451 | 3.6548 | 0.0097 | 0.0729 | PASS |

| Row | Mode | Solution index | Launch / strict | Accepted µs | Native chain µs | Δ µs | Host hacks |
|---:|---:|---:|---|---:|---:|---:|---|
| 0 tuned | 1 | 0 | identical recorded fields / PASS | 5.7178 | — | — | kernarg-preload-loads.host |
| 0 tuned | 0 | 1 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host |
| 1 chain_base | 1 | 2 | identical recorded fields / PASS | 5.9338 | — | — | kernarg-preload-loads.host |
| 1 chain_base | 0 | 3 | identical recorded fields / PASS | 6.2867 | — | — | kernarg-preload-loads.host |
| 2 miarchvgpr_generated | 1 | 4 | identical recorded fields / PASS | 5.9302 | — | — | kernarg-preload-loads.host |
| 2 miarchvgpr_generated | 0 | 5 | identical recorded fields / PASS | 6.2734 | — | — | kernarg-preload-loads.host |
| 3 specialized_generated | 1 | 6 | identical recorded fields / PASS | 5.3729 | — | — | kernarg-preload-loads.host |
| 3 specialized_generated | 0 | 7 | identical recorded fields / PASS | 5.8538 | — | — | kernarg-preload-loads.host |
| 4 unroll_generated | 1 | 8 | identical recorded fields / PASS | 5.3567 | — | — | kernarg-preload-loads.host |
| 4 unroll_generated | 0 | 9 | identical recorded fields / PASS | 5.8479 | — | — | kernarg-preload-loads.host |
| 5 ring_step | 1 | 10 | identical recorded fields / PASS | 4.5900 | — | — | kernarg-preload-loads.host |
| 5 ring_step | 0 | 11 | identical recorded fields / PASS | 5.0665 | — | — | kernarg-preload-loads.host |
| 6 kernarg_loads | 1 | 12 | identical recorded fields / PASS | 4.1621 | — | — | kernarg-preload-loads.host |
| 6 kernarg_loads | 0 | 13 | identical recorded fields / PASS | 4.7001 | — | — | kernarg-preload-loads.host |
| 7 compact | 1 | 14 | identical recorded fields / PASS | 4.1715 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 7 compact | 0 | 15 | identical recorded fields / PASS | 4.6937 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 8 scales | 1 | 16 | identical recorded fields / PASS | 4.1327 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 8 scales | 0 | 17 | identical recorded fields / PASS | 4.6587 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 9 no_entry_activation | 1 | 18 | identical recorded fields / PASS | 3.9531 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 9 no_entry_activation | 0 | 19 | identical recorded fields / PASS | 4.4660 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 10 no_entry_allcu | 1 | 20 | identical recorded fields / PASS | 4.0385 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 10 no_entry_allcu | 0 | 21 | identical recorded fields / PASS | 4.5493 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 11 onewave_store_hint | 1 | 22 | identical recorded fields / PASS | 3.8883 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 11 onewave_store_hint | 0 | 23 | identical recorded fields / PASS | 4.3957 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 12 preshuffle_lds | 1 | 24 | identical recorded fields / PASS | 3.9525 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 12 preshuffle_lds | 0 | 25 | identical recorded fields / PASS | 4.4932 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 13 no_entry_register_weights | 1 | 26 | identical recorded fields / PASS | 3.5805 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 13 no_entry_register_weights | 0 | 27 | identical recorded fields / PASS | 4.1098 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 14 mfma_interleave | 1 | 28 | identical recorded fields / PASS | 3.5662 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 14 mfma_interleave | 0 | 29 | identical recorded fields / PASS | 4.0943 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 15 cross_prefetch | 1 | 30 | identical recorded fields / PASS | 3.5747 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 15 cross_prefetch | 0 | 31 | identical recorded fields / PASS | 4.0785 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 16 aligned_scale_hoist | 1 | 32 | identical recorded fields / PASS | 3.5634 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 16 aligned_scale_hoist | 0 | 33 | identical recorded fields / PASS | 4.0690 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 17 specialized_epilogue | 1 | 34 | identical recorded fields / PASS | 3.4266 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 17 specialized_epilogue | 0 | 35 | identical recorded fields / PASS | 3.9693 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 18 entry_fill | 1 | 36 | identical recorded fields / PASS | 3.5920 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 18 entry_fill | 0 | 37 | identical recorded fields / PASS | 4.1321 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 19 weight_window | 1 | 38 | identical recorded fields / PASS | 3.1044 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 19 weight_window | 0 | 39 | identical recorded fields / PASS | 3.6455 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 20 epilogue_trim_final | 1 | 40 | identical recorded fields / PASS | 3.0949 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 20 epilogue_trim_final | 0 | 41 | identical recorded fields / PASS | 3.6434 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 21 accumulator_zero_init | 1 | 42 | identical recorded fields / PASS | 3.0893 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 21 accumulator_zero_init | 0 | 43 | identical recorded fields / PASS | 3.6451 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |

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
