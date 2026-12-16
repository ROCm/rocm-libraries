# m1152-n32-k5120-mt16x16 through native hipBLASLt host launch

All 18 row/modes use AITER `hipb_mm(..., solution_index=N)` and native hipBLASLt workspace, argument packing, grid calculation and HIP launch. Exported symbols are preserved; separate normal code objects prevent distinct accepted source bytes sharing one symbol from being deduplicated. Actual capture module paths and code-object SHA256 values are checked against the normal-build manifest. Accepted source files and old medians remain unchanged.

Launch classifications: {'identical recorded fields': 18}. Binary identity: 18/18. Strict FP32/20-repeat determinism/300-stress/wrong-scale negative/head-tail guards: 18/18.

Control gate: PASS; None. Complete-chain three-order retiming: accepted. Earlier symbol-collapsed measurements are superseded and excluded.

| Control row/mode | Accepted µs | Native host µs | Δ µs | Tolerance µs | Result |
|---|---:|---:|---:|---:|---|
| row00-p1 | 7.3847 | 7.4193 | 0.0346 | 0.1477 | PASS |
| row00-p0 | 7.6640 | 7.7002 | 0.0361 | 0.1533 | PASS |
| row01-p1 | 7.6389 | 7.6662 | 0.0273 | 0.1528 | PASS |
| row01-p0 | 7.6372 | 7.6672 | 0.0300 | 0.1527 | PASS |
| row08-p1 | 5.1966 | 5.1999 | 0.0033 | 0.1039 | PASS |
| row08-p0 | 5.1950 | 5.1995 | 0.0045 | 0.1039 | PASS |

| Row | Mode | Solution index | Launch / strict | Accepted µs | Native chain µs | Δ µs | Host hacks |
|---:|---:|---:|---|---:|---:|---:|---|
| 0 tuned | 1 | 0 | identical recorded fields / PASS | 7.3847 | — | — | kernarg-preload-loads.host |
| 0 tuned | 0 | 1 | identical recorded fields / PASS | 7.6640 | — | — | kernarg-preload-loads.host |
| 1 base | 1 | 2 | identical recorded fields / PASS | 7.6389 | 7.6587 | 0.0198 | kernarg-preload-loads.host |
| 1 base | 0 | 3 | identical recorded fields / PASS | 7.6372 | 7.6684 | 0.0312 | kernarg-preload-loads.host |
| 2 custom_store_epilogue | 1 | 4 | identical recorded fields / PASS | 7.0720 | 7.0998 | 0.0278 | kernarg-preload-loads.host |
| 2 custom_store_epilogue | 0 | 5 | identical recorded fields / PASS | 7.0696 | 7.0930 | 0.0235 | kernarg-preload-loads.host |
| 3 specialized_prologue | 1 | 6 | identical recorded fields / PASS | 6.5721 | 6.5908 | 0.0187 | kernarg-preload-loads.host |
| 3 specialized_prologue | 0 | 7 | identical recorded fields / PASS | 6.5701 | 6.6015 | 0.0313 | kernarg-preload-loads.host |
| 4 aihpblas5998_preshuffle | 1 | 8 | identical recorded fields / PASS | 5.7241 | 5.7487 | 0.0246 | kernarg-preload-loads.host |
| 4 aihpblas5998_preshuffle | 0 | 9 | identical recorded fields / PASS | 5.7246 | 5.7471 | 0.0225 | kernarg-preload-loads.host |
| 5 preshuffle_to_registers | 1 | 10 | identical recorded fields / PASS | 5.6766 | 5.6996 | 0.0230 | kernarg-preload-loads.host |
| 5 preshuffle_to_registers | 0 | 11 | identical recorded fields / PASS | 5.6743 | 5.6989 | 0.0246 | kernarg-preload-loads.host |
| 6 output_store_hint | 1 | 12 | identical recorded fields / PASS | 5.5491 | 5.5602 | 0.0111 | kernarg-preload-loads.host |
| 6 output_store_hint | 0 | 13 | identical recorded fields / PASS | 5.5448 | 5.5576 | 0.0128 | kernarg-preload-loads.host |
| 7 kernarg_preload_loads | 1 | 14 | identical recorded fields / PASS | 5.2720 | 5.2908 | 0.0188 | kernarg-preload-loads.host |
| 7 kernarg_preload_loads | 0 | 15 | identical recorded fields / PASS | 5.2680 | 5.2902 | 0.0222 | kernarg-preload-loads.host |
| 8 copy_issue_order | 1 | 16 | identical recorded fields / PASS | 5.1966 | 5.1992 | 0.0026 | kernarg-preload-loads.host |
| 8 copy_issue_order | 0 | 17 | identical recorded fields / PASS | 5.1950 | 5.2045 | 0.0095 | kernarg-preload-loads.host |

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
