# m1792-n32-k5120 through native hipBLASLt host launch

All 40 row/modes use AITER `hipb_mm(..., solution_index=N)` and native hipBLASLt workspace, argument packing, grid calculation and HIP launch. Exported symbols are preserved; separate normal code objects prevent distinct accepted source bytes sharing one symbol from being deduplicated. Actual capture module paths and code-object SHA256 values are checked against the normal-build manifest. Accepted source files and old medians remain unchanged.

Launch classifications: {'identical recorded fields': 40}. Binary identity: 40/40. Strict FP32/20-repeat determinism/300-stress/wrong-scale negative/head-tail guards: 40/40.

Control gate: PASS; None. Complete-chain three-order retiming: accepted. Earlier symbol-collapsed measurements are superseded and excluded.

| Control row/mode | Accepted µs | Native host µs | Δ µs | Tolerance µs | Result |
|---|---:|---:|---:|---:|---|
| row00-p1 | 7.5294 | 7.5850 | 0.0555 | 0.2084 | PASS |
| row00-p0 | 7.8139 | 7.8593 | 0.0454 | 0.2084 | PASS |
| row01-p1 | 10.8465 | 10.8606 | 0.0141 | 0.2169 | PASS |
| row01-p0 | 10.6599 | 10.6667 | 0.0068 | 0.2132 | PASS |
| row19-p1 | 4.8676 | 4.8921 | 0.0245 | 0.2084 | PASS |
| row19-p0 | 4.8422 | 4.8764 | 0.0342 | 0.2084 | PASS |

| Row | Mode | Solution index | Launch / strict | Accepted µs | Native chain µs | Δ µs | Host hacks |
|---:|---:|---:|---|---:|---:|---:|---|
| 0 tuned | 1 | 0 | identical recorded fields / PASS | 7.5294 | — | — | kernarg-preload-loads.host |
| 0 tuned | 0 | 1 | identical recorded fields / PASS | 7.8139 | — | — | kernarg-preload-loads.host |
| 1 base | 1 | 2 | identical recorded fields / PASS | 10.8465 | 10.8819 | 0.0355 | kernarg-preload-loads.host, last-arrival-splitk.host |
| 1 base | 0 | 3 | identical recorded fields / PASS | 10.6599 | 10.6663 | 0.0064 | kernarg-preload-loads.host, last-arrival-splitk.host |
| 2 last-arrival-splitk | 1 | 4 | identical recorded fields / PASS | 8.8158 | 8.8325 | 0.0168 | kernarg-preload-loads.host, last-arrival-splitk.host |
| 2 last-arrival-splitk | 0 | 5 | identical recorded fields / PASS | 8.6194 | 8.6402 | 0.0208 | kernarg-preload-loads.host, last-arrival-splitk.host |
| 3 parallel-reload | 1 | 6 | identical recorded fields / PASS | 8.0650 | 8.0948 | 0.0299 | kernarg-preload-loads.host, last-arrival-splitk.host |
| 3 parallel-reload | 0 | 7 | identical recorded fields / PASS | 7.9028 | 7.9184 | 0.0156 | kernarg-preload-loads.host, last-arrival-splitk.host |
| 4 prologue-trim | 1 | 8 | identical recorded fields / PASS | 7.9534 | 7.9788 | 0.0255 | kernarg-preload-loads.host, last-arrival-splitk.host |
| 4 prologue-trim | 0 | 9 | identical recorded fields / PASS | 7.8346 | 7.8501 | 0.0155 | kernarg-preload-loads.host, last-arrival-splitk.host |
| 5 lds-ring | 1 | 10 | identical recorded fields / PASS | 8.1495 | 8.1515 | 0.0020 | kernarg-preload-loads.host, last-arrival-splitk.host |
| 5 lds-ring | 0 | 11 | identical recorded fields / PASS | 8.0207 | 8.0218 | 0.0011 | kernarg-preload-loads.host, last-arrival-splitk.host |
| 6 splitk-reducer-store | 1 | 12 | identical recorded fields / PASS | 8.0197 | 8.0322 | 0.0126 | kernarg-preload-loads.host, last-arrival-splitk.host |
| 6 splitk-reducer-store | 0 | 13 | identical recorded fields / PASS | 7.8113 | 7.8353 | 0.0240 | kernarg-preload-loads.host, last-arrival-splitk.host |
| 7 AIHPBLAS-5998-preshuffle | 1 | 14 | identical recorded fields / PASS | 7.8984 | 7.9482 | 0.0498 | kernarg-preload-loads.host, last-arrival-splitk.host |
| 7 AIHPBLAS-5998-preshuffle | 0 | 15 | identical recorded fields / PASS | 7.7124 | 7.7333 | 0.0209 | kernarg-preload-loads.host, last-arrival-splitk.host |
| 8 preshuffle-to-registers | 1 | 16 | identical recorded fields / PASS | 7.8325 | 7.8687 | 0.0362 | kernarg-preload-loads.host, last-arrival-splitk.host |
| 8 preshuffle-to-registers | 0 | 17 | identical recorded fields / PASS | 7.6281 | 7.6626 | 0.0345 | kernarg-preload-loads.host, last-arrival-splitk.host |
| 9 k-loop-unroll | 1 | 18 | identical recorded fields / PASS | 6.8376 | 6.8844 | 0.0469 | kernarg-preload-loads.host, last-arrival-splitk.host |
| 9 k-loop-unroll | 0 | 19 | identical recorded fields / PASS | 6.6265 | 6.6797 | 0.0532 | kernarg-preload-loads.host, last-arrival-splitk.host |
| 10 specialized-prologue | 1 | 20 | identical recorded fields / PASS | 6.1089 | 6.1559 | 0.0470 | kernarg-preload-loads.host, last-arrival-splitk.host |
| 10 specialized-prologue | 0 | 21 | identical recorded fields / PASS | 6.0469 | 6.0974 | 0.0506 | kernarg-preload-loads.host, last-arrival-splitk.host |
| 11 direct-epilogue-entry | 1 | 22 | identical recorded fields / PASS | 5.7223 | 5.7661 | 0.0438 | kernarg-preload-loads.host, last-arrival-splitk.host |
| 11 direct-epilogue-entry | 0 | 23 | identical recorded fields / PASS | 5.6949 | 5.7478 | 0.0530 | kernarg-preload-loads.host, last-arrival-splitk.host |
| 12 kernarg-preload-loads | 1 | 24 | identical recorded fields / PASS | 5.3459 | 5.4058 | 0.0599 | kernarg-preload-loads.host, last-arrival-splitk.host |
| 12 kernarg-preload-loads | 0 | 25 | identical recorded fields / PASS | 5.3302 | 5.3775 | 0.0474 | kernarg-preload-loads.host, last-arrival-splitk.host |
| 13 splitk-xcd-colocation | 1 | 26 | identical recorded fields / PASS | 5.2723 | 5.2896 | 0.0172 | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 13 splitk-xcd-colocation | 0 | 27 | identical recorded fields / PASS | 5.2533 | 5.2748 | 0.0216 | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 14 partial-store-scope | 1 | 28 | identical recorded fields / PASS | 4.9913 | 5.0234 | 0.0320 | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 14 partial-store-scope | 0 | 29 | identical recorded fields / PASS | 4.9817 | 5.0069 | 0.0252 | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 15 staged-packed-sum | 1 | 30 | identical recorded fields / PASS | 4.9197 | 4.9563 | 0.0365 | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 15 staged-packed-sum | 0 | 31 | identical recorded fields / PASS | 4.9064 | 4.9351 | 0.0287 | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 16 scale-preload | 1 | 32 | identical recorded fields / PASS | 4.9314 | 4.9544 | 0.0229 | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 16 scale-preload | 0 | 33 | identical recorded fields / PASS | 4.9225 | 4.9415 | 0.0190 | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 17 AIHPBLAS-5999-compact-scales | 1 | 34 | identical recorded fields / PASS | 4.9082 | 4.9350 | 0.0267 | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, AIHPBLAS-5999-compact-scales.host |
| 17 AIHPBLAS-5999-compact-scales | 0 | 35 | identical recorded fields / PASS | 4.8922 | 4.9171 | 0.0250 | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, AIHPBLAS-5999-compact-scales.host |
| 18 final-store-hint | 1 | 36 | identical recorded fields / PASS | 4.9354 | 4.9365 | 0.0012 | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, AIHPBLAS-5999-compact-scales.host |
| 18 final-store-hint | 0 | 37 | identical recorded fields / PASS | 4.9154 | 4.9166 | 0.0011 | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, AIHPBLAS-5999-compact-scales.host |
| 19 wide-output-store | 1 | 38 | identical recorded fields / PASS | 4.8676 | 4.8929 | 0.0252 | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, AIHPBLAS-5999-compact-scales.host |
| 19 wide-output-store | 0 | 39 | identical recorded fields / PASS | 4.8422 | 4.8747 | 0.0325 | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, AIHPBLAS-5999-compact-scales.host |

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
