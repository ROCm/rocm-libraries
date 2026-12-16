# m1152-n2048-k5120 through native hipBLASLt host launch

All 52 row/modes use AITER `hipb_mm(..., solution_index=N)` and native hipBLASLt workspace, argument packing, grid calculation and HIP launch. Exported symbols are preserved; separate normal code objects prevent distinct accepted source bytes sharing one symbol from being deduplicated. Actual capture module paths and code-object SHA256 values are checked against the normal-build manifest. Accepted source files and old medians remain unchanged.

Launch classifications: {'identical recorded fields': 52}. Binary identity: 52/52. Strict FP32/20-repeat determinism/300-stress/wrong-scale negative/head-tail guards: 52/52.

Control gate: BLOCKED; missing accepted medians or control reproduction miss; chain remains gated. Complete-chain three-order retiming: not accepted; no verified qualifying chain set. Earlier symbol-collapsed measurements are superseded and excluded.

| Control row/mode | Accepted µs | Native host µs | Δ µs | Tolerance µs | Result |
|---|---:|---:|---:|---:|---|
| row00-p1 | 26.4317 | 26.4337 | 0.0020 | 0.5286 | PASS |
| row00-p0 | — | 27.1603 | — | — | missing baseline |
| row01-p1 | 26.4552 | 26.3276 | -0.1276 | 0.5291 | PASS |
| row01-p0 | — | 27.0741 | — | — | missing baseline |
| row25-p1 | 19.1387 | 18.9958 | -0.1429 | 0.3828 | PASS |
| row25-p0 | — | 18.9885 | — | — | missing baseline |

| Row | Mode | Solution index | Launch / strict | Accepted µs | Native chain µs | Δ µs | Host hacks |
|---:|---:|---:|---|---:|---:|---:|---|
| 0 tuned | 1 | 0 | identical recorded fields / PASS | 26.4317 | — | — | kernarg-preload-loads.host |
| 0 tuned | 0 | 1 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host |
| 1 chain_base | 1 | 2 | identical recorded fields / PASS | 26.4552 | — | — | kernarg-preload-loads.host |
| 1 chain_base | 0 | 3 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host |
| 2 preshuffle | 1 | 4 | identical recorded fields / PASS | 29.8221 | — | — | kernarg-preload-loads.host |
| 2 preshuffle | 0 | 5 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host |
| 3 registers | 1 | 6 | identical recorded fields / PASS | 24.4842 | — | — | kernarg-preload-loads.host |
| 3 registers | 0 | 7 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host |
| 4 wide | 1 | 8 | identical recorded fields / PASS | 24.5535 | — | — | kernarg-preload-loads.host |
| 4 wide | 0 | 9 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host |
| 5 whole_line | 1 | 10 | identical recorded fields / PASS | 24.7283 | — | — | kernarg-preload-loads.host |
| 5 whole_line | 0 | 11 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host |
| 6 decoupled | 1 | 12 | identical recorded fields / PASS | 30.6926 | — | — | kernarg-preload-loads.host |
| 6 decoupled | 0 | 13 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host |
| 7 lookahead | 1 | 14 | identical recorded fields / PASS | 25.3540 | — | — | kernarg-preload-loads.host |
| 7 lookahead | 0 | 15 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host |
| 8 scale_preload | 1 | 16 | identical recorded fields / PASS | 24.2118 | — | — | kernarg-preload-loads.host |
| 8 scale_preload | 0 | 17 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host |
| 9 ring_barrier | 1 | 18 | identical recorded fields / PASS | 23.0110 | — | — | kernarg-preload-loads.host |
| 9 ring_barrier | 0 | 19 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host |
| 10 specialized | 1 | 20 | identical recorded fields / PASS | 22.9274 | — | — | kernarg-preload-loads.host |
| 10 specialized | 0 | 21 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host |
| 11 early_weights | 1 | 22 | identical recorded fields / PASS | 21.9720 | — | — | kernarg-preload-loads.host |
| 11 early_weights | 0 | 23 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host |
| 12 prologue_trim | 1 | 24 | identical recorded fields / PASS | 21.3342 | — | — | kernarg-preload-loads.host |
| 12 prologue_trim | 0 | 25 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host |
| 13 ring | 1 | 26 | identical recorded fields / PASS | 21.9210 | — | — | kernarg-preload-loads.host |
| 13 ring | 0 | 27 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host |
| 14 activation_ahead | 1 | 28 | identical recorded fields / PASS | 21.2695 | — | — | kernarg-preload-loads.host |
| 14 activation_ahead | 0 | 29 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host |
| 15 wide_copies | 1 | 30 | identical recorded fields / PASS | 20.9855 | — | — | kernarg-preload-loads.host |
| 15 wide_copies | 0 | 31 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host |
| 16 copy_order | 1 | 32 | identical recorded fields / PASS | 20.9332 | — | — | kernarg-preload-loads.host |
| 16 copy_order | 0 | 33 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host |
| 17 compact | 1 | 34 | identical recorded fields / PASS | 20.9192 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 17 compact | 0 | 35 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 18 store_hint | 1 | 36 | identical recorded fields / PASS | 20.1447 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 18 store_hint | 0 | 37 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 19 spread_ahead | 1 | 38 | identical recorded fields / PASS | 20.0952 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 19 spread_ahead | 0 | 39 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 20 custom_store | 1 | 40 | identical recorded fields / PASS | 19.6762 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 20 custom_store | 0 | 41 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 21 direct_entry | 1 | 42 | identical recorded fields / PASS | 19.5027 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 21 direct_entry | 0 | 43 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 22 trim | 1 | 44 | identical recorded fields / PASS | 19.4449 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 22 trim | 0 | 45 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 23 acc_zero | 1 | 46 | identical recorded fields / PASS | 19.4376 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 23 acc_zero | 0 | 47 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 24 byte_scales | 1 | 48 | identical recorded fields / PASS | 19.2468 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 24 byte_scales | 0 | 49 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 25 cross_tile | 1 | 50 | identical recorded fields / PASS | 19.1387 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 25 cross_tile | 0 | 51 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |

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
