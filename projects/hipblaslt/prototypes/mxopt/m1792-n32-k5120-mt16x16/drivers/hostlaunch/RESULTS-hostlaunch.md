# m1792-n32-k5120-mt16x16 through native hipBLASLt host launch

All 18 row/modes use AITER `hipb_mm(..., solution_index=N)` and native hipBLASLt workspace, argument packing, grid calculation and HIP launch. Exported symbols are preserved; separate normal code objects prevent distinct accepted source bytes sharing one symbol from being deduplicated. Actual capture module paths and code-object SHA256 values are checked against the normal-build manifest. Accepted source files and old medians remain unchanged.

Launch classifications: {'identical recorded fields': 18}. Binary identity: 18/18. Strict FP32/20-repeat determinism/300-stress/wrong-scale negative/head-tail guards: 18/18.

Control gate: PASS; None. Complete-chain three-order retiming: accepted. Earlier symbol-collapsed measurements are superseded and excluded.

| Control row/mode | Accepted µs | Native host µs | Δ µs | Tolerance µs | Result |
|---|---:|---:|---:|---:|---|
| row00-p1 | 7.5348 | 7.5619 | 0.0271 | 0.1507 | PASS |
| row00-p0 | 7.8161 | 7.8397 | 0.0236 | 0.1563 | PASS |
| row01-p1 | 7.7840 | 7.8157 | 0.0316 | 0.1557 | PASS |
| row01-p0 | 7.7873 | 7.8140 | 0.0267 | 0.1557 | PASS |
| row08-p1 | 5.2670 | 5.2893 | 0.0222 | 0.1053 | PASS |
| row08-p0 | 5.2581 | 5.2841 | 0.0260 | 0.1052 | PASS |

| Row | Mode | Solution index | Launch / strict | Accepted µs | Native chain µs | Δ µs | Host hacks |
|---:|---:|---:|---|---:|---:|---:|---|
| 0 tuned | 1 | 0 | identical recorded fields / PASS | 7.5348 | — | — | kernarg-preload-loads.host |
| 0 tuned | 0 | 1 | identical recorded fields / PASS | 7.8161 | — | — | kernarg-preload-loads.host |
| 1 base | 1 | 2 | identical recorded fields / PASS | 7.7840 | 7.8126 | 0.0286 | kernarg-preload-loads.host |
| 1 base | 0 | 3 | identical recorded fields / PASS | 7.7873 | 7.8144 | 0.0271 | kernarg-preload-loads.host |
| 2 custom_store_epilogue | 1 | 4 | identical recorded fields / PASS | 7.2217 | 7.2454 | 0.0236 | kernarg-preload-loads.host |
| 2 custom_store_epilogue | 0 | 5 | identical recorded fields / PASS | 7.2131 | 7.2408 | 0.0277 | kernarg-preload-loads.host |
| 3 specialized_prologue | 1 | 6 | identical recorded fields / PASS | 6.7152 | 6.7372 | 0.0220 | kernarg-preload-loads.host |
| 3 specialized_prologue | 0 | 7 | identical recorded fields / PASS | 6.7127 | 6.7381 | 0.0254 | kernarg-preload-loads.host |
| 4 aihpblas5998_preshuffle | 1 | 8 | identical recorded fields / PASS | 5.9024 | 5.9272 | 0.0248 | kernarg-preload-loads.host |
| 4 aihpblas5998_preshuffle | 0 | 9 | identical recorded fields / PASS | 5.9115 | 5.9298 | 0.0183 | kernarg-preload-loads.host |
| 5 preshuffle_to_registers | 1 | 10 | identical recorded fields / PASS | 5.8699 | 5.8959 | 0.0260 | kernarg-preload-loads.host |
| 5 preshuffle_to_registers | 0 | 11 | identical recorded fields / PASS | 5.8773 | 5.8987 | 0.0214 | kernarg-preload-loads.host |
| 6 output_store_hint | 1 | 12 | identical recorded fields / PASS | 5.7118 | 5.7379 | 0.0262 | kernarg-preload-loads.host |
| 6 output_store_hint | 0 | 13 | identical recorded fields / PASS | 5.7067 | 5.7368 | 0.0301 | kernarg-preload-loads.host |
| 7 kernarg_preload_loads | 1 | 14 | identical recorded fields / PASS | 5.4049 | 5.4331 | 0.0282 | kernarg-preload-loads.host |
| 7 kernarg_preload_loads | 0 | 15 | identical recorded fields / PASS | 5.3980 | 5.4361 | 0.0380 | kernarg-preload-loads.host |
| 8 copy_issue_order | 1 | 16 | identical recorded fields / PASS | 5.2670 | 5.2937 | 0.0267 | kernarg-preload-loads.host |
| 8 copy_issue_order | 0 | 17 | identical recorded fields / PASS | 5.2581 | 5.2874 | 0.0293 | kernarg-preload-loads.host |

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
