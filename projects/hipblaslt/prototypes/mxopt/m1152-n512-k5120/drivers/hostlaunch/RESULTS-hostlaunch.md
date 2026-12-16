# m1152-n512-k5120 through native hipBLASLt host launch

All 46 row/modes use AITER `hipb_mm(..., solution_index=N)` and native hipBLASLt workspace, argument packing, grid calculation and HIP launch. Exported symbols are preserved; separate normal code objects prevent distinct accepted source bytes sharing one symbol from being deduplicated. Actual capture module paths and code-object SHA256 values are checked against the normal-build manifest. Accepted source files and old medians remain unchanged.

Launch classifications: {'identical recorded fields': 46}. Binary identity: 46/46. Strict FP32/20-repeat determinism/300-stress/wrong-scale negative/head-tail guards: 46/46.

Control gate: BLOCKED; missing accepted medians or control reproduction miss; chain remains gated. Complete-chain three-order retiming: not accepted; no verified qualifying chain set. Earlier symbol-collapsed measurements are superseded and excluded.

| Control row/mode | Accepted µs | Native host µs | Δ µs | Tolerance µs | Result |
|---|---:|---:|---:|---:|---|
| row00-p1 | 15.7343 | 15.7649 | 0.0306 | 0.3563 | PASS |
| row00-p0 | — | 15.7762 | — | — | missing baseline |
| row01-p1 | 17.1204 | 16.9976 | -0.1228 | 0.3563 | PASS |
| row01-p0 | 17.1202 | 16.9961 | -0.1242 | 0.3563 | PASS |
| row22-p1 | 10.3148 | 10.2633 | -0.0515 | 0.3563 | PASS |
| row22-p0 | 10.3044 | 10.2531 | -0.0513 | 0.3563 | PASS |

| Row | Mode | Solution index | Launch / strict | Accepted µs | Native chain µs | Δ µs | Host hacks |
|---:|---:|---:|---|---:|---:|---:|---|
| 0 tuned | 1 | 0 | identical recorded fields / PASS | 15.7343 | — | — | kernarg-preload-loads.host |
| 0 tuned | 0 | 1 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host |
| 1 base | 1 | 2 | identical recorded fields / PASS | 17.1204 | — | — | kernarg-preload-loads.host |
| 1 base | 0 | 3 | identical recorded fields / PASS | 17.1202 | — | — | kernarg-preload-loads.host |
| 2 preshuffle | 1 | 4 | identical recorded fields / PASS | 18.5110 | — | — | kernarg-preload-loads.host |
| 2 preshuffle | 0 | 5 | identical recorded fields / PASS | 18.5090 | — | — | kernarg-preload-loads.host |
| 3 registers | 1 | 6 | identical recorded fields / PASS | 16.7552 | — | — | kernarg-preload-loads.host |
| 3 registers | 0 | 7 | identical recorded fields / PASS | 16.7672 | — | — | kernarg-preload-loads.host |
| 4 custom | 1 | 8 | identical recorded fields / PASS | 16.1227 | — | — | kernarg-preload-loads.host |
| 4 custom | 0 | 9 | identical recorded fields / PASS | 16.1322 | — | — | kernarg-preload-loads.host |
| 5 ring | 1 | 10 | identical recorded fields / PASS | 15.3049 | — | — | kernarg-preload-loads.host |
| 5 ring | 0 | 11 | identical recorded fields / PASS | 15.3105 | — | — | kernarg-preload-loads.host |
| 6 prologue | 1 | 12 | identical recorded fields / PASS | 14.9850 | — | — | kernarg-preload-loads.host |
| 6 prologue | 0 | 13 | identical recorded fields / PASS | 14.9897 | — | — | kernarg-preload-loads.host |
| 7 whole | 1 | 14 | identical recorded fields / PASS | 14.8192 | — | — | kernarg-preload-loads.host |
| 7 whole | 0 | 15 | identical recorded fields / PASS | 14.8179 | — | — | kernarg-preload-loads.host |
| 8 decoupled | 1 | 16 | identical recorded fields / PASS | 14.6067 | — | — | kernarg-preload-loads.host |
| 8 decoupled | 0 | 17 | identical recorded fields / PASS | 14.6041 | — | — | kernarg-preload-loads.host |
| 9 special | 1 | 18 | identical recorded fields / PASS | 13.8447 | — | — | kernarg-preload-loads.host |
| 9 special | 0 | 19 | identical recorded fields / PASS | 13.8424 | — | — | kernarg-preload-loads.host |
| 10 direct | 1 | 20 | identical recorded fields / PASS | 13.7182 | — | — | kernarg-preload-loads.host |
| 10 direct | 0 | 21 | identical recorded fields / PASS | 13.7200 | — | — | kernarg-preload-loads.host |
| 11 scale | 1 | 22 | identical recorded fields / PASS | 13.1510 | — | — | kernarg-preload-loads.host |
| 11 scale | 0 | 23 | identical recorded fields / PASS | 13.1466 | — | — | kernarg-preload-loads.host |
| 12 coalesced | 1 | 24 | identical recorded fields / PASS | 12.8705 | — | — | kernarg-preload-loads.host |
| 12 coalesced | 0 | 25 | identical recorded fields / PASS | 12.8768 | — | — | kernarg-preload-loads.host |
| 13 depth | 1 | 26 | identical recorded fields / PASS | 11.9211 | — | — | kernarg-preload-loads.host |
| 13 depth | 0 | 27 | identical recorded fields / PASS | 11.9304 | — | — | kernarg-preload-loads.host |
| 14 lookahead | 1 | 28 | identical recorded fields / PASS | 11.7087 | — | — | kernarg-preload-loads.host |
| 14 lookahead | 0 | 29 | identical recorded fields / PASS | 11.7109 | — | — | kernarg-preload-loads.host |
| 15 trim | 1 | 30 | identical recorded fields / PASS | 11.6644 | — | — | kernarg-preload-loads.host |
| 15 trim | 0 | 31 | identical recorded fields / PASS | 11.6812 | — | — | kernarg-preload-loads.host |
| 16 nt | 1 | 32 | identical recorded fields / PASS | 11.6294 | — | — | kernarg-preload-loads.host |
| 16 nt | 0 | 33 | identical recorded fields / PASS | 11.6264 | — | — | kernarg-preload-loads.host |
| 17 grouped | 1 | 34 | identical recorded fields / PASS | 11.2670 | — | — | kernarg-preload-loads.host |
| 17 grouped | 0 | 35 | identical recorded fields / PASS | 11.2730 | — | — | kernarg-preload-loads.host |
| 18 xcc | 1 | 36 | identical recorded fields / PASS | 11.1539 | — | — | kernarg-preload-loads.host, xcd-grouping.host |
| 18 xcc | 0 | 37 | identical recorded fields / PASS | 11.1568 | — | — | kernarg-preload-loads.host, xcd-grouping.host |
| 19 wide | 1 | 38 | identical recorded fields / PASS | 10.5638 | — | — | kernarg-preload-loads.host, xcd-grouping.host |
| 19 wide | 0 | 39 | identical recorded fields / PASS | 10.5759 | — | — | kernarg-preload-loads.host, xcd-grouping.host |
| 20 compact | 1 | 40 | identical recorded fields / PASS | 10.4439 | — | — | kernarg-preload-loads.host, xcd-grouping.host, AIHPBLAS-5999-compact-scales.host |
| 20 compact | 0 | 41 | identical recorded fields / PASS | 10.4411 | — | — | kernarg-preload-loads.host, xcd-grouping.host, AIHPBLAS-5999-compact-scales.host |
| 21 copy | 1 | 42 | identical recorded fields / PASS | 10.3738 | — | — | kernarg-preload-loads.host, xcd-grouping.host, AIHPBLAS-5999-compact-scales.host |
| 21 copy | 0 | 43 | identical recorded fields / PASS | 10.3749 | — | — | kernarg-preload-loads.host, xcd-grouping.host, AIHPBLAS-5999-compact-scales.host |
| 22 setup | 1 | 44 | identical recorded fields / PASS | 10.3148 | — | — | kernarg-preload-loads.host, xcd-grouping.host, AIHPBLAS-5999-compact-scales.host |
| 22 setup | 0 | 45 | identical recorded fields / PASS | 10.3044 | — | — | kernarg-preload-loads.host, xcd-grouping.host, AIHPBLAS-5999-compact-scales.host |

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
