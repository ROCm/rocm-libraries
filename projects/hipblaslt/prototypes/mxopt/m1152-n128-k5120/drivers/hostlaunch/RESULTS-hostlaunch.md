# m1152-n128-k5120 through native hipBLASLt host launch

All 60 row/modes use AITER `hipb_mm(..., solution_index=N)` and native hipBLASLt workspace, argument packing, grid calculation and HIP launch. Exported symbols are preserved; separate normal code objects prevent distinct accepted source bytes sharing one symbol from being deduplicated. Actual capture module paths and code-object SHA256 values are checked against the normal-build manifest. Accepted source files and old medians remain unchanged.

Launch classifications: {'identical recorded fields': 60}. Binary identity: 60/60. Strict FP32/20-repeat determinism/300-stress/wrong-scale negative/head-tail guards: 60/60.

Control gate: BLOCKED; missing accepted medians or control reproduction miss; chain remains gated. Complete-chain three-order retiming: not accepted; no verified qualifying chain set. Earlier symbol-collapsed measurements are superseded and excluded.

| Control row/mode | Accepted µs | Native host µs | Δ µs | Tolerance µs | Result |
|---|---:|---:|---:|---:|---|
| row00-p1 | 9.0026 | 9.0468 | 0.0442 | 0.1801 | PASS |
| row00-p0 | — | 9.4002 | — | — | missing baseline |
| row01-p1 | 13.7834 | 13.7390 | -0.0444 | 0.2757 | PASS |
| row01-p0 | 13.7790 | 13.7396 | -0.0394 | 0.2756 | PASS |
| row29-p1 | 5.3310 | 5.3516 | 0.0206 | 0.1066 | PASS |
| row29-p0 | 5.3325 | 5.3499 | 0.0174 | 0.1066 | PASS |

| Row | Mode | Solution index | Launch / strict | Accepted µs | Native chain µs | Δ µs | Host hacks |
|---:|---:|---:|---|---:|---:|---:|---|
| 0 tuned | 1 | 0 | identical recorded fields / PASS | 9.0026 | — | — | kernarg-preload-loads.host |
| 0 tuned | 0 | 1 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host |
| 1 base | 1 | 2 | identical recorded fields / PASS | 13.7834 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 1 base | 0 | 3 | identical recorded fields / PASS | 13.7790 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 2 last-arrival-splitk | 1 | 4 | identical recorded fields / PASS | 12.1792 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 2 last-arrival-splitk | 0 | 5 | identical recorded fields / PASS | 12.1733 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 3 lds-ring | 1 | 6 | identical recorded fields / PASS | 12.9335 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 3 lds-ring | 0 | 7 | identical recorded fields / PASS | 12.9358 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 4 prefetch-lookahead | 1 | 8 | identical recorded fields / PASS | 12.6420 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 4 prefetch-lookahead | 0 | 9 | identical recorded fields / PASS | 12.6452 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 5 parallel-reload | 1 | 10 | identical recorded fields / PASS | 12.1228 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 5 parallel-reload | 0 | 11 | identical recorded fields / PASS | 12.1379 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 6 prologue-trim | 1 | 12 | identical recorded fields / PASS | 12.0643 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 6 prologue-trim | 0 | 13 | identical recorded fields / PASS | 12.0622 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 7 splitk-reducer-store | 1 | 14 | identical recorded fields / PASS | 11.8838 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 7 splitk-reducer-store | 0 | 15 | identical recorded fields / PASS | 11.8809 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 8 arrival-signal | 1 | 16 | identical recorded fields / PASS | 11.5741 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 8 arrival-signal | 0 | 17 | identical recorded fields / PASS | 11.5856 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 9 early-partial-store | 1 | 18 | identical recorded fields / PASS | 11.1821 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 9 early-partial-store | 0 | 19 | identical recorded fields / PASS | 11.1721 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 10 AIHPBLAS-5998-preshuffle | 1 | 20 | identical recorded fields / PASS | 10.8802 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 10 AIHPBLAS-5998-preshuffle | 0 | 21 | identical recorded fields / PASS | 10.8805 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 11 specialized-prologue | 1 | 22 | identical recorded fields / PASS | 10.0425 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 11 specialized-prologue | 0 | 23 | identical recorded fields / PASS | 10.0384 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 12 early-weight-loads | 1 | 24 | identical recorded fields / PASS | 9.6769 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 12 early-weight-loads | 0 | 25 | identical recorded fields / PASS | 9.6724 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 13 splitk-xcd-colocation | 1 | 26 | identical recorded fields / PASS | 9.7619 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 13 splitk-xcd-colocation | 0 | 27 | identical recorded fields / PASS | 9.7600 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 14 k-loop-unroll | 1 | 28 | identical recorded fields / PASS | 7.7546 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 14 k-loop-unroll | 0 | 29 | identical recorded fields / PASS | 7.7544 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 15 direct-epilogue-entry | 1 | 30 | identical recorded fields / PASS | 7.5096 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 15 direct-epilogue-entry | 0 | 31 | identical recorded fields / PASS | 7.5070 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 16 per-tile-scale-distribution | 1 | 32 | identical recorded fields / PASS | 7.4595 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 16 per-tile-scale-distribution | 0 | 33 | identical recorded fields / PASS | 7.4673 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 17 partial-store-scope | 1 | 34 | identical recorded fields / PASS | 7.2963 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 17 partial-store-scope | 0 | 35 | identical recorded fields / PASS | 7.2906 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 18 kernarg-preload-loads | 1 | 36 | identical recorded fields / PASS | 7.2532 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 18 kernarg-preload-loads | 0 | 37 | identical recorded fields / PASS | 7.2468 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 19 entry-fill | 1 | 38 | identical recorded fields / PASS | 7.0341 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 19 entry-fill | 0 | 39 | identical recorded fields / PASS | 7.0010 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 20 scale-preload | 1 | 40 | identical recorded fields / PASS | 6.9591 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 20 scale-preload | 0 | 41 | identical recorded fields / PASS | 6.9564 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 21 staged-packed-sum | 1 | 42 | identical recorded fields / PASS | 6.8577 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 21 staged-packed-sum | 0 | 43 | identical recorded fields / PASS | 6.8894 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 22 own-partial-in-registers | 1 | 44 | identical recorded fields / PASS | 6.8424 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 22 own-partial-in-registers | 0 | 45 | identical recorded fields / PASS | 6.8323 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 23 weight-sharing-xcd-map | 1 | 46 | identical recorded fields / PASS | 6.7017 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, weight-sharing-xcd-map.host |
| 23 weight-sharing-xcd-map | 0 | 47 | identical recorded fields / PASS | 6.7003 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, weight-sharing-xcd-map.host |
| 24 wide-output-store | 1 | 48 | identical recorded fields / PASS | 6.5525 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, weight-sharing-xcd-map.host |
| 24 wide-output-store | 0 | 49 | identical recorded fields / PASS | 6.5731 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, weight-sharing-xcd-map.host |
| 25 data-flag-split-exchange | 1 | 50 | identical recorded fields / PASS | 5.8411 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, weight-sharing-xcd-map.host |
| 25 data-flag-split-exchange | 0 | 51 | identical recorded fields / PASS | 5.8423 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, weight-sharing-xcd-map.host |
| 26 five-way-split-k | 1 | 52 | identical recorded fields / PASS | 5.5266 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, weight-sharing-xcd-map.host, five-way-split-k.host |
| 26 five-way-split-k | 0 | 53 | identical recorded fields / PASS | 5.5258 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, weight-sharing-xcd-map.host, five-way-split-k.host |
| 27 output-store-hint | 1 | 54 | identical recorded fields / PASS | 5.3760 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, weight-sharing-xcd-map.host, five-way-split-k.host |
| 27 output-store-hint | 0 | 55 | identical recorded fields / PASS | 5.3779 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, weight-sharing-xcd-map.host, five-way-split-k.host |
| 28 epilogue-trim | 1 | 56 | identical recorded fields / PASS | 5.3570 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, weight-sharing-xcd-map.host, five-way-split-k.host |
| 28 epilogue-trim | 0 | 57 | identical recorded fields / PASS | 5.3673 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, weight-sharing-xcd-map.host, five-way-split-k.host |
| 29 pipelined-polls | 1 | 58 | identical recorded fields / PASS | 5.3310 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, weight-sharing-xcd-map.host, five-way-split-k.host |
| 29 pipelined-polls | 0 | 59 | identical recorded fields / PASS | 5.3325 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, weight-sharing-xcd-map.host, five-way-split-k.host |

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
