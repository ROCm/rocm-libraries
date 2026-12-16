# m1152-n32-k5120 through native hipBLASLt host launch

All 42 row/modes use AITER `hipb_mm(..., solution_index=N)` and native hipBLASLt workspace, argument packing, grid calculation and HIP launch. Exported symbols are preserved; separate normal code objects prevent distinct accepted source bytes sharing one symbol from being deduplicated. Actual capture module paths and code-object SHA256 values are checked against the normal-build manifest. Accepted source files and old medians remain unchanged.

Launch classifications: {'identical recorded fields': 42}. Binary identity: 42/42. Strict FP32/20-repeat determinism/300-stress/wrong-scale negative/head-tail guards: 42/42.

Control gate: BLOCKED; missing accepted medians or control reproduction miss; chain remains gated. Complete-chain three-order retiming: not accepted; no verified qualifying chain set. Earlier symbol-collapsed measurements are superseded and excluded.

| Control row/mode | Accepted µs | Native host µs | Δ µs | Tolerance µs | Result |
|---|---:|---:|---:|---:|---|
| row00-p1 | 7.4084 | 7.4050 | -0.0035 | 0.1517 | PASS |
| row00-p0 | 7.6861 | 7.6839 | -0.0022 | 0.1537 | PASS |
| row01-p1 | 10.4804 | 10.7387 | 0.2582 | 0.2096 | MISS |
| row01-p0 | 10.3488 | 10.5197 | 0.1709 | 0.2070 | PASS |
| row20-p1 | 4.4238 | 4.4280 | 0.0042 | 0.1517 | PASS |
| row20-p0 | 4.4457 | 4.4353 | -0.0104 | 0.1517 | PASS |

| Row | Mode | Solution index | Launch / strict | Accepted µs | Native chain µs | Δ µs | Host hacks |
|---:|---:|---:|---|---:|---:|---:|---|
| 0 tuned | 1 | 0 | identical recorded fields / PASS | 7.4084 | — | — | kernarg-preload-loads.host |
| 0 tuned | 0 | 1 | identical recorded fields / PASS | 7.6861 | — | — | kernarg-preload-loads.host |
| 1 base | 1 | 2 | identical recorded fields / PASS | 10.4804 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 1 base | 0 | 3 | identical recorded fields / PASS | 10.3488 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 2 last-arrival-splitk | 1 | 4 | identical recorded fields / PASS | 8.6022 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 2 last-arrival-splitk | 0 | 5 | identical recorded fields / PASS | 8.3886 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 3 parallel-reload | 1 | 6 | identical recorded fields / PASS | 7.8476 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 3 parallel-reload | 0 | 7 | identical recorded fields / PASS | 7.6865 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 4 prologue-trim | 1 | 8 | identical recorded fields / PASS | 7.7495 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 4 prologue-trim | 0 | 9 | identical recorded fields / PASS | 7.5973 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 5 lds-ring | 1 | 10 | identical recorded fields / PASS | 7.9305 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 5 lds-ring | 0 | 11 | identical recorded fields / PASS | 7.8113 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 6 splitk-reducer-store | 1 | 12 | identical recorded fields / PASS | 7.7830 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 6 splitk-reducer-store | 0 | 13 | identical recorded fields / PASS | 7.5670 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 7 AIHPBLAS-5998-preshuffle | 1 | 14 | identical recorded fields / PASS | 7.7057 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 7 AIHPBLAS-5998-preshuffle | 0 | 15 | identical recorded fields / PASS | 7.5000 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 8 preshuffle-to-registers | 1 | 16 | identical recorded fields / PASS | 7.6035 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 8 preshuffle-to-registers | 0 | 17 | identical recorded fields / PASS | 7.3964 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 9 k-loop-unroll | 1 | 18 | identical recorded fields / PASS | 6.5923 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 9 k-loop-unroll | 0 | 19 | identical recorded fields / PASS | 6.3849 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 10 specialized-prologue | 1 | 20 | identical recorded fields / PASS | 5.8603 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 10 specialized-prologue | 0 | 21 | identical recorded fields / PASS | 5.8069 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 11 direct-epilogue-entry | 1 | 22 | identical recorded fields / PASS | 5.4696 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 11 direct-epilogue-entry | 0 | 23 | identical recorded fields / PASS | 5.4565 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 12 kernarg-preload-loads | 1 | 24 | identical recorded fields / PASS | 5.0807 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 12 kernarg-preload-loads | 0 | 25 | identical recorded fields / PASS | 5.0457 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host |
| 13 splitk-xcd-colocation | 1 | 26 | identical recorded fields / PASS | 5.0135 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 13 splitk-xcd-colocation | 0 | 27 | identical recorded fields / PASS | 5.0039 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 14 partial-store-scope | 1 | 28 | identical recorded fields / PASS | 4.7109 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 14 partial-store-scope | 0 | 29 | identical recorded fields / PASS | 4.6904 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 15 staged-packed-sum | 1 | 30 | identical recorded fields / PASS | 4.6495 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 15 staged-packed-sum | 0 | 31 | identical recorded fields / PASS | 4.6126 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 16 scale-preload | 1 | 32 | identical recorded fields / PASS | 4.6132 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 16 scale-preload | 0 | 33 | identical recorded fields / PASS | 4.6003 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host |
| 17 AIHPBLAS-5999-compact-scales | 1 | 34 | identical recorded fields / PASS | 4.5969 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, AIHPBLAS-5999-compact-scales.host |
| 17 AIHPBLAS-5999-compact-scales | 0 | 35 | identical recorded fields / PASS | 4.5874 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, AIHPBLAS-5999-compact-scales.host |
| 18 five-way-split-k | 1 | 36 | identical recorded fields / PASS | 4.4434 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, five-way-split-k.host, AIHPBLAS-5999-compact-scales.host |
| 18 five-way-split-k | 0 | 37 | identical recorded fields / PASS | 4.4673 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, five-way-split-k.host, AIHPBLAS-5999-compact-scales.host |
| 19 final-store-hint | 1 | 38 | identical recorded fields / PASS | 4.4164 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, five-way-split-k.host, AIHPBLAS-5999-compact-scales.host |
| 19 final-store-hint | 0 | 39 | identical recorded fields / PASS | 4.4270 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, five-way-split-k.host, AIHPBLAS-5999-compact-scales.host |
| 20 wide-output-store | 1 | 40 | identical recorded fields / PASS | 4.4238 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, five-way-split-k.host, AIHPBLAS-5999-compact-scales.host |
| 20 wide-output-store | 0 | 41 | identical recorded fields / PASS | 4.4457 | — | — | kernarg-preload-loads.host, last-arrival-splitk.host, splitk-xcd-colocation.host, five-way-split-k.host, AIHPBLAS-5999-compact-scales.host |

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

The control gate was attempted three times on physical GPU6. Latest chain-base PLSIN1 is 10.7387µs versus accepted 10.4804µs (+2.464%, tolerance0.2096µs); PLSIN0 is 10.5197µs versus10.3488µs, but its three-order drift is2.270%. The first two sets also exceeded2% base-row drift. Tuned and final controls remain within tolerance. All compared launches/code-object hashes match and all strict checks pass. Each native call has exactly one graph kernel. Loaded SCLK medians overlap at2396–2401MHz and maximum board power is570–580W against1400W; this does not establish a clock/power cause. The base varies with the paired process/order, and the cause remains unresolved. Its whole chain is not retimed or accepted.
