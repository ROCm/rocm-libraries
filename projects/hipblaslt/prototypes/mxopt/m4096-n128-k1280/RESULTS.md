# m4096-n128-k1280: full-chain paired m13 measurements

Every primary timing in results.json and this table comes from one complete three-order paired set on physical GPU4 of smci355-ccs-aus-m13-29, including every row from tuned through the final, both PLSIN modes, default and FlyDSL. Every step delta is the median of the within-order differences against the preceding row; tuned compares with default.

| Row | PLSIN1 µs | Paired Δ previous µs | PLSIN0 µs | Paired Δ previous µs |
|---|---:|---:|---:|---:|
| default | 9.629273 | — | 9.629273 | — |
| tuned | 6.346422 | -3.279318 | 6.782051 | -2.840516 |
| base | 6.486936 | +0.141584 | 6.926003 | +0.143951 |
| miarchvgpr_generated | 6.483851 | -0.003085 | 6.904581 | -0.021422 |
| specialized-prologue | 6.368663 | -0.115188 | 6.923677 | +0.019788 |
| k-loop-unroll | 6.366336 | -0.004838 | 6.932691 | +0.006300 |
| lds-ring | 5.859647 | -0.504079 | 6.433439 | -0.501040 |
| kernarg-preload-loads | 5.483755 | -0.378040 | 6.087274 | -0.344741 |
| AIHPBLAS-5999-compact-scales | 5.456292 | -0.027790 | 6.057311 | -0.030377 |
| scale-preload | 5.433619 | -0.022423 | 6.041797 | -0.015505 |
| AIHPBLAS-5998-preshuffle | 5.198015 | -0.234402 | 5.808122 | -0.233684 |
| preshuffle-to-registers | 4.562222 | -0.636516 | 5.190673 | -0.616946 |
| store_hint | 4.513137 | -0.048363 | 5.146967 | -0.044649 |
| activation-lookahead | 4.430514 | -0.082850 | 5.043144 | -0.103169 |
| mfma-lds-interleave | 4.428036 | -0.002750 | 5.036652 | -0.007453 |
| aligned-scale-reads | 4.411909 | -0.016163 | 5.020580 | -0.014838 |
| specialized-epilogue | 4.279781 | -0.132301 | 4.939741 | -0.080373 |
| entry-fill | 4.276052 | -0.003729 | 4.935167 | -0.004990 |
| prefetch-lookahead | 4.042398 | -0.235327 | 4.682865 | -0.251876 |
| epilogue-trim | 3.999284 | -0.042775 | 4.681752 | -0.000825 |
| accumulator-zero-init | 4.001874 | +0.002725 | 4.689140 | +0.006587 |
| wide-output-store | 3.930061 | -0.071813 | 4.689052 | -0.000088 |

FlyDSL 4.855307µs; noise 0.022491µs (maximum paired spread and duplicate-control gap); 80 distinct slots, at least 413.281MiB rotated; graph-event; maximum board power 791.0W of 1400.0W. Quantization and layout preparation are outside every timed call. Strict checks during timing and every per-kernel 2% drift gate pass. Existing generation, full strict/determinism/stress, guards, negative and hazard evidence remains applicable because kernel bytes are unchanged.

The accumulator-zero-init row remains immediately after epilogue-trim; its bytes restore the old combined epilogue row. The complete SHA256-verified CI 49362767512 attempt2 prefix, clean AITER 78f41670, TheRock Torch 2.16 and FlyDSL 0.4.0 are unchanged. Exact software hashes and launch arguments are retained in drivers/review1-full-20261215/timing. Previous partial measurements are archived under drivers and are not used in any primary row or delta. Run drivers/review1-full-20261215/verify.py for CPU-only source, timing, pairing, drift and artifact checks.
