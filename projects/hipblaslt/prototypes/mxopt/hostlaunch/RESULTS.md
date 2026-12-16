# Native hipBLASLt host-launch results

484 accepted row/modes (242 rows, both PostLoopStoreInNll modes) were generated through normal TensileLite library creation and launched by AITER solution index. The brief’s 480 count is stale. No containers were used after the host-only instruction; the initial task-owned CPU container was stopped and removed. Physical GPUs 4–7 on smci355-ccs-aus-m13-29 were isolated per process. The shared CI ROCm prefix and task overlays were selected explicitly, and native mappings were verified.

Final generator roundtrip: 484/484 byte-identical. Actual binary identity: 484/484. Strict validation: 484/484. Classifications: {'identical recorded fields': 484}.

| Case | Row/modes | Matching launch | Strict PASS | Control gate | Three-order chain |
|---|---:|---:|---:|---|---|
| m1152-n128-k5120 | 60 | 60 | 60 | BLOCKED | gated |
| m1152-n2048-k5120 | 52 | 52 | 52 | BLOCKED | gated |
| m1152-n32-k5120 | 42 | 42 | 42 | BLOCKED | gated |
| m1152-n32-k5120-mt16x16 | 18 | 18 | 18 | PASS | accepted |
| m1152-n512-k5120 | 46 | 46 | 46 | BLOCKED | gated |
| m1792-n32-k5120 | 40 | 40 | 40 | PASS | accepted |
| m1792-n32-k5120-mt16x16 | 18 | 18 | 18 | PASS | accepted |
| m25600-n32-k6144 | 40 | 40 | 40 | BLOCKED | gated |
| m4096-n128-k1280 | 42 | 42 | 42 | PASS | accepted |
| m4096-n32-k1280 | 44 | 44 | 44 | BLOCKED | gated |
| m5120-n32-k2048 | 42 | 42 | 42 | PASS | accepted |
| m8192-n32-k1280 | 40 | 40 | 40 | BLOCKED | gated |

Distinct accepted sources can share an exported kernel symbol. Normal library creation originally collapsed these rows, so those earlier captures and timings are excluded. Final libraries build each distinct source in isolation through the normal writer/compiler and retain its unchanged code-object bytes. Only normal serialized placement changes; the host-only field selects the row’s code object and scopes the native function cache to `(code object, symbol)`. All grid, kernel arguments and workspace still come from hipBLASLt.

“Identical recorded fields” means kernel name, grid, block and every preserved launch-word/Stream-K/explicit argument field match. Raw pointers differ across processes. Full captured kernel-argument bytes are retained; historical records do not preserve every pointer or scalar in every case, so complete historical byte equality is not claimed.

Control medians missing from accepted results are reported as unavailable and keep the complete case gated. Current measurements cannot supply a previously accepted baseline. Control misses are recorded and investigated separately; no qualifying chain is accepted without all six controls.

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
# m25600-n32-k6144 through native hipBLASLt host launch

All 40 row/modes use AITER `hipb_mm(..., solution_index=N)` and native hipBLASLt workspace, argument packing, grid calculation and HIP launch. Exported symbols are preserved; separate normal code objects prevent distinct accepted source bytes sharing one symbol from being deduplicated. Actual capture module paths and code-object SHA256 values are checked against the normal-build manifest. Accepted source files and old medians remain unchanged.

Launch classifications: {'identical recorded fields': 40}. Binary identity: 40/40. Strict FP32/20-repeat determinism/300-stress/wrong-scale negative/head-tail guards: 40/40.

Control gate: BLOCKED; missing accepted medians or control reproduction miss; chain remains gated. Complete-chain three-order retiming: not accepted; no verified qualifying chain set. Earlier symbol-collapsed measurements are superseded and excluded.

| Control row/mode | Accepted µs | Native host µs | Δ µs | Tolerance µs | Result |
|---|---:|---:|---:|---:|---|
| row00-p1 | 29.6207 | 29.6724 | 0.0517 | 0.6785 | PASS |
| row00-p0 | — | 30.1324 | — | — | missing baseline |
| row01-p1 | 29.9182 | 30.1814 | 0.2632 | 0.6785 | PASS |
| row01-p0 | 30.2297 | 30.4692 | 0.2395 | 0.6785 | PASS |
| row19-p1 | 25.6897 | 25.0286 | -0.6610 | 0.6785 | PASS |
| row19-p0 | 25.6772 | 25.0200 | -0.6572 | 0.6785 | PASS |

| Row | Mode | Solution index | Launch / strict | Accepted µs | Native chain µs | Δ µs | Host hacks |
|---:|---:|---:|---|---:|---:|---:|---|
| 0 n25600_tuned | 1 | 0 | identical recorded fields / PASS | 29.6207 | — | — | kernarg-preload-loads.host |
| 0 n25600_tuned | 0 | 1 | identical recorded fields / PASS | — | — | — | kernarg-preload-loads.host |
| 1 chain_base | 1 | 2 | identical recorded fields / PASS | 29.9182 | — | — | kernarg-preload-loads.host |
| 1 chain_base | 0 | 3 | identical recorded fields / PASS | 30.2297 | — | — | kernarg-preload-loads.host |
| 2 n25600_ring3 | 1 | 4 | identical recorded fields / PASS | 29.5897 | — | — | kernarg-preload-loads.host |
| 2 n25600_ring3 | 0 | 5 | identical recorded fields / PASS | 29.6927 | — | — | kernarg-preload-loads.host |
| 3 n25600_pre | 1 | 6 | identical recorded fields / PASS | 29.0872 | — | — | kernarg-preload-loads.host |
| 3 n25600_pre | 0 | 7 | identical recorded fields / PASS | 29.3832 | — | — | kernarg-preload-loads.host |
| 4 lds_k_loop_unroll4 | 1 | 8 | identical recorded fields / PASS | 28.9827 | — | — | kernarg-preload-loads.host |
| 4 lds_k_loop_unroll4 | 0 | 9 | identical recorded fields / PASS | 29.3109 | — | — | kernarg-preload-loads.host |
| 5 dtv_only | 1 | 10 | identical recorded fields / PASS | 28.7437 | — | — | kernarg-preload-loads.host |
| 5 dtv_only | 0 | 11 | identical recorded fields / PASS | 29.0392 | — | — | kernarg-preload-loads.host |
| 6 n25600_dtv3 | 1 | 12 | identical recorded fields / PASS | 28.8837 | — | — | kernarg-preload-loads.host |
| 6 n25600_dtv3 | 0 | 13 | identical recorded fields / PASS | 29.1737 | — | — | kernarg-preload-loads.host |
| 7 n25600_cs | 1 | 14 | identical recorded fields / PASS | 28.2302 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 7 n25600_cs | 0 | 15 | identical recorded fields / PASS | 28.5382 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 8 n25600_dec | 1 | 16 | identical recorded fields / PASS | 28.2451 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 8 n25600_dec | 0 | 17 | identical recorded fields / PASS | 28.5157 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 9 n25600_early | 1 | 18 | identical recorded fields / PASS | 27.3906 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 9 n25600_early | 0 | 19 | identical recorded fields / PASS | 27.6581 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 10 n25600_spre | 1 | 20 | identical recorded fields / PASS | 27.3912 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 10 n25600_spre | 0 | 21 | identical recorded fields / PASS | 27.6652 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 11 n25600_look | 1 | 22 | identical recorded fields / PASS | 27.2754 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 11 n25600_look | 0 | 23 | identical recorded fields / PASS | 27.4524 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 12 n25600_wide | 1 | 24 | identical recorded fields / PASS | 27.1907 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 12 n25600_wide | 0 | 25 | identical recorded fields / PASS | 27.4317 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 13 specialized_guarded_epilogue | 1 | 26 | identical recorded fields / PASS | 26.1177 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 13 specialized_guarded_epilogue | 0 | 27 | identical recorded fields / PASS | 26.0692 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 14 native_xcc8 | 1 | 28 | identical recorded fields / PASS | 26.0122 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 14 native_xcc8 | 0 | 29 | identical recorded fields / PASS | 25.9581 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 15 plain_output_store | 1 | 30 | identical recorded fields / PASS | 25.9612 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 15 plain_output_store | 0 | 31 | identical recorded fields / PASS | 25.9437 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 16 add_copy | 1 | 32 | identical recorded fields / PASS | 25.9010 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 16 add_copy | 0 | 33 | identical recorded fields / PASS | 25.9471 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 17 add_loadspread | 1 | 34 | identical recorded fields / PASS | 25.7187 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 17 add_loadspread | 0 | 35 | identical recorded fields / PASS | 25.7129 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 18 term_trim | 1 | 36 | identical recorded fields / PASS | 25.7071 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 18 term_trim | 0 | 37 | identical recorded fields / PASS | 25.7068 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 19 accumulator_zero_init | 1 | 38 | identical recorded fields / PASS | 25.6897 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 19 accumulator_zero_init | 0 | 39 | identical recorded fields / PASS | 25.6772 | — | — | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |

Every actual launch, full kernel-argument byte string, recorded field comparison, mapped native library list, strict checks and library source/code-object hash is in [results.json](results.json) and [library-manifest.json](library-manifest.json). Three paired orders use ≥400 MiB rotated inputs, HIP graph replay, same-process FlyDSL and an identical-copy control; the recorded graph node counts include the complete call. Detailed verified timing records are retained in `timing/`.

Host hacks:

- `AIHPBLAS-5999-compact-scales.host`: [commit 3f43f179e3e1](https://github.com/ROCm/rocm-libraries/commit/3f43f179e3e189d25857b4df3e617e8c77aa97d4).
- `kernarg-preload-loads.host`: [commit e1de3cfacd37](https://github.com/ROCm/rocm-libraries/commit/e1de3cfacd3732a26639c1410f6fabfe3841d0b8).
- `last-arrival-splitk.host`: [commit 70b82507d43e](https://github.com/ROCm/rocm-libraries/commit/70b82507d43ea73f63ac5c948b3b20fce3c7579d).
- `splitk-xcd-colocation.host`: [commit 65bb55327a8f](https://github.com/ROCm/rocm-libraries/commit/65bb55327a8fbe23a2f86579348999daee75b208).
- `weight-sharing-xcd-map.host`: [commit 9a0aad189ba6](https://github.com/ROCm/rocm-libraries/commit/9a0aad189ba6706340912ae1add069d5df946eff).
- `five-way-split-k.host`: [commit a4c3ef78d2d0](https://github.com/ROCm/rocm-libraries/commit/a4c3ef78d2d015f085fab278bc099f8c967e65ed).
- `xcd-grouping.host`: [commit 0fb8911c3a74](https://github.com/ROCm/rocm-libraries/commit/0fb8911c3a747ca840b4ee657453d7e9339395b4).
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
# m5120-n32-k2048 through native hipBLASLt host launch

All 42 row/modes use AITER `hipb_mm(..., solution_index=N)` and native hipBLASLt workspace, argument packing, grid calculation and HIP launch. Exported symbols are preserved; separate normal code objects prevent distinct accepted source bytes sharing one symbol from being deduplicated. Actual capture module paths and code-object SHA256 values are checked against the normal-build manifest. Accepted source files and old medians remain unchanged.

Launch classifications: {'identical recorded fields': 42}. Binary identity: 42/42. Strict FP32/20-repeat determinism/300-stress/wrong-scale negative/head-tail guards: 42/42.

Control gate: PASS; None. Complete-chain three-order retiming: accepted. Earlier symbol-collapsed measurements are superseded and excluded.

| Control row/mode | Accepted µs | Native host µs | Δ µs | Tolerance µs | Result |
|---|---:|---:|---:|---:|---|
| row00-p1 | 6.5296 | 6.5108 | -0.0188 | 0.1306 | PASS |
| row00-p0 | 7.0189 | 6.9927 | -0.0262 | 0.1404 | PASS |
| row01-p1 | 7.3853 | 7.3507 | -0.0346 | 0.1477 | PASS |
| row01-p0 | 7.7473 | 7.6999 | -0.0474 | 0.1549 | PASS |
| row20-p1 | 4.2871 | 4.2811 | -0.0060 | 0.0857 | PASS |
| row20-p0 | 4.8865 | 4.8510 | -0.0356 | 0.0977 | PASS |

| Row | Mode | Solution index | Launch / strict | Accepted µs | Native chain µs | Δ µs | Host hacks |
|---:|---:|---:|---|---:|---:|---:|---|
| 0 tuned | 1 | 0 | identical recorded fields / PASS | 6.5296 | — | — | kernarg-preload-loads.host |
| 0 tuned | 0 | 1 | identical recorded fields / PASS | 7.0189 | — | — | kernarg-preload-loads.host |
| 1 base | 1 | 2 | identical recorded fields / PASS | 7.3853 | 7.3492 | -0.0361 | kernarg-preload-loads.host |
| 1 base | 0 | 3 | identical recorded fields / PASS | 7.7473 | 7.7095 | -0.0378 | kernarg-preload-loads.host |
| 2 miarchvgpr_generated | 1 | 4 | identical recorded fields / PASS | 7.3805 | 7.3470 | -0.0335 | kernarg-preload-loads.host |
| 2 miarchvgpr_generated | 0 | 5 | identical recorded fields / PASS | 7.7393 | 7.6883 | -0.0511 | kernarg-preload-loads.host |
| 3 specialized_generated | 1 | 6 | identical recorded fields / PASS | 6.8072 | 6.7687 | -0.0385 | kernarg-preload-loads.host |
| 3 specialized_generated | 0 | 7 | identical recorded fields / PASS | 7.3027 | 7.2564 | -0.0463 | kernarg-preload-loads.host |
| 4 unroll_generated | 1 | 8 | identical recorded fields / PASS | 6.8217 | 6.7699 | -0.0519 | kernarg-preload-loads.host |
| 4 unroll_generated | 0 | 9 | identical recorded fields / PASS | 7.2923 | 7.2436 | -0.0487 | kernarg-preload-loads.host |
| 5 core_ring_step | 1 | 10 | identical recorded fields / PASS | 5.9079 | 5.8922 | -0.0157 | kernarg-preload-loads.host |
| 5 core_ring_step | 0 | 11 | identical recorded fields / PASS | 6.3698 | 6.3504 | -0.0194 | kernarg-preload-loads.host |
| 6 core_s5120_c2_kpl | 1 | 12 | identical recorded fields / PASS | 5.5668 | 5.5496 | -0.0172 | kernarg-preload-loads.host |
| 6 core_s5120_c2_kpl | 0 | 13 | identical recorded fields / PASS | 6.0956 | 6.0601 | -0.0355 | kernarg-preload-loads.host |
| 7 core_s5120_c3_cs | 1 | 14 | identical recorded fields / PASS | 5.5168 | 5.4961 | -0.0207 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 7 core_s5120_c3_cs | 0 | 15 | identical recorded fields / PASS | 6.0291 | 5.9905 | -0.0386 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 8 core_s5120_c4_sp | 1 | 16 | identical recorded fields / PASS | 5.4825 | 5.4637 | -0.0188 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 8 core_s5120_c4_sp | 0 | 17 | identical recorded fields / PASS | 6.0013 | 5.9718 | -0.0295 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 9 core_preshuffle_lds | 1 | 18 | identical recorded fields / PASS | 5.9576 | 5.9224 | -0.0353 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 9 core_preshuffle_lds | 0 | 19 | identical recorded fields / PASS | 6.4738 | 6.4309 | -0.0429 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 10 core_register_weights | 1 | 20 | identical recorded fields / PASS | 5.1924 | 5.1857 | -0.0067 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 10 core_register_weights | 0 | 21 | identical recorded fields / PASS | 5.7181 | 5.6933 | -0.0248 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 11 store_hint | 1 | 22 | identical recorded fields / PASS | 5.1358 | 5.1283 | -0.0075 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 11 store_hint | 0 | 23 | identical recorded fields / PASS | 5.6620 | 5.6412 | -0.0208 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 12 activation_lookahead | 1 | 24 | identical recorded fields / PASS | 5.0344 | 5.0192 | -0.0152 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 12 activation_lookahead | 0 | 25 | identical recorded fields / PASS | 5.5684 | 5.5345 | -0.0338 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 13 mfma_interleave | 1 | 26 | identical recorded fields / PASS | 5.0266 | 5.0148 | -0.0118 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 13 mfma_interleave | 0 | 27 | identical recorded fields / PASS | 5.5601 | 5.5293 | -0.0308 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 14 cross_prefetch | 1 | 28 | identical recorded fields / PASS | 5.0317 | 5.0202 | -0.0115 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 14 cross_prefetch | 0 | 29 | identical recorded fields / PASS | 5.5335 | 5.5055 | -0.0280 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 15 aligned_scale_hoist | 1 | 30 | identical recorded fields / PASS | 5.0083 | 4.9963 | -0.0120 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 15 aligned_scale_hoist | 0 | 31 | identical recorded fields / PASS | 5.4949 | 5.4754 | -0.0195 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 16 specialized_epilogue | 1 | 32 | identical recorded fields / PASS | 4.8560 | 4.8416 | -0.0144 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 16 specialized_epilogue | 0 | 33 | identical recorded fields / PASS | 5.4152 | 5.3866 | -0.0286 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 17 entry_fill | 1 | 34 | identical recorded fields / PASS | 4.7665 | 4.7466 | -0.0199 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 17 entry_fill | 0 | 35 | identical recorded fields / PASS | 5.3157 | 5.2796 | -0.0361 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 18 weight_window | 1 | 36 | identical recorded fields / PASS | 4.3603 | 4.3508 | -0.0094 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 18 weight_window | 0 | 37 | identical recorded fields / PASS | 4.9130 | 4.8814 | -0.0315 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 19 epilogue_trim_final | 1 | 38 | identical recorded fields / PASS | 4.3146 | 4.3030 | -0.0116 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 19 epilogue_trim_final | 0 | 39 | identical recorded fields / PASS | 4.8974 | 4.8696 | -0.0278 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 20 accumulator_zero_init | 1 | 40 | identical recorded fields / PASS | 4.2871 | 4.2855 | -0.0016 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |
| 20 accumulator_zero_init | 0 | 41 | identical recorded fields / PASS | 4.8865 | 4.8530 | -0.0335 | kernarg-preload-loads.host, AIHPBLAS-5999-compact-scales.host |

Every actual launch, full kernel-argument byte string, recorded field comparison, mapped native library list, strict checks and library source/code-object hash is in [results.json](results.json) and [library-manifest.json](library-manifest.json). Three paired orders use ≥400 MiB rotated inputs, HIP graph replay, same-process FlyDSL and an identical-copy control; the recorded graph node counts include the complete call. Detailed verified timing records are retained in `timing/`.

Host hacks:

- `AIHPBLAS-5999-compact-scales.host`: [commit 3f43f179e3e1](https://github.com/ROCm/rocm-libraries/commit/3f43f179e3e189d25857b4df3e617e8c77aa97d4).
- `kernarg-preload-loads.host`: [commit e1de3cfacd37](https://github.com/ROCm/rocm-libraries/commit/e1de3cfacd3732a26639c1410f6fabfe3841d0b8).
- `last-arrival-splitk.host`: [commit 70b82507d43e](https://github.com/ROCm/rocm-libraries/commit/70b82507d43ea73f63ac5c948b3b20fce3c7579d).
- `splitk-xcd-colocation.host`: [commit 65bb55327a8f](https://github.com/ROCm/rocm-libraries/commit/65bb55327a8fbe23a2f86579348999daee75b208).
- `weight-sharing-xcd-map.host`: [commit 9a0aad189ba6](https://github.com/ROCm/rocm-libraries/commit/9a0aad189ba6706340912ae1add069d5df946eff).
- `five-way-split-k.host`: [commit a4c3ef78d2d0](https://github.com/ROCm/rocm-libraries/commit/a4c3ef78d2d015f085fab278bc099f8c967e65ed).
- `xcd-grouping.host`: [commit 0fb8911c3a74](https://github.com/ROCm/rocm-libraries/commit/0fb8911c3a747ca840b4ee657453d7e9339395b4).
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

Mechanical `round8/gencheck.py` on the unchanged accepted artifacts:9 PASS;3 FAIL at pre-existing tuned→base row1 transitions reporting0 changes (m4096-n32-k1280, m8192-n32-k1280, m1152-n2048-k5120). Accepted rows were not rewritten. This is separate from the final normal-generation484/484 hash PASS; no device generator hack was changed, so changed-device-hack prefix checks are inapplicable. All MxOpts-off rows are included in the full hash comparison.

Final control outcome: five complete chains accepted; six cases lack current accepted PLSIN0 control medians and remain gated; M1152-N32-K5120 remains gated by base-row reproduction/drift after three attempts. All484 launches and strict validations PASS. Initial symbol-collapsed measurements and the overlapping N512 retry control set are superseded; the final N512 control set was run alone onGPU5. Native host builds v1/v2 are identified separately by source/file hashes; v2 changes only the N512 padding gate and was used only for that case. The shared ROCm installation was never modified.

Unresolved M1152-N32-K5120 control: latest base PLSIN1 is10.7387µs versus10.4804µs accepted (+2.464%), and base PLSIN0 has2.270% three-order drift. Three sets were attempted onGPU6. Tuned/final reproduce; matching source/code-object hashes and one native graph kernel per call are verified. Loaded SCLK medians2396–2401MHz and max power570–580W against1400W do not establish a clock/power cause. Full-chain retiming remains gated.
