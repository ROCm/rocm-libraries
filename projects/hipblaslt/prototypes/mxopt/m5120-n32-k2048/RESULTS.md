# m5120-n32-k2048: full-chain paired m13 measurements

Every primary timing in results.json and this table comes from one complete three-order paired set on physical GPU5 of smci355-ccs-aus-m13-29, including every row from tuned through the final, both PLSIN modes, default and FlyDSL. Every step delta is the median of the within-order differences against the preceding row; tuned compares with default.

| Row | PLSIN1 µs | Paired Δ previous µs | PLSIN0 µs | Paired Δ previous µs |
|---|---:|---:|---:|---:|
| default | 11.287406 | — | 11.287406 | — |
| tuned | 6.529564 | -4.760319 | 7.018916 | -4.268490 |
| base | 7.385268 | +0.858181 | 7.747291 | +0.725604 |
| miarchvgpr_generated | 7.380517 | -0.002993 | 7.739342 | -0.007949 |
| specialized-prologue | 6.807165 | -0.573352 | 7.302742 | -0.431002 |
| k-loop-unroll | 6.821737 | +0.012651 | 7.292272 | -0.006650 |
| lds-ring | 5.907934 | -0.921530 | 6.369784 | -0.923164 |
| kernarg-preload-loads | 5.566782 | -0.338477 | 6.095590 | -0.274676 |
| AIHPBLAS-5999-compact-scales | 5.516780 | -0.052176 | 6.029109 | -0.066826 |
| scale-preload | 5.482457 | -0.034080 | 6.001282 | -0.025587 |
| AIHPBLAS-5998-preshuffle | 5.957608 | +0.476477 | 6.473787 | +0.470639 |
| preshuffle-to-registers | 5.192381 | -0.766355 | 5.718105 | -0.758377 |
| store_hint | 5.135805 | -0.057399 | 5.662007 | -0.055499 |
| activation-lookahead | 5.034353 | -0.099502 | 5.568380 | -0.093627 |
| mfma-lds-interleave | 5.026577 | -0.007775 | 5.560106 | -0.008274 |
| cross-tile-lds-prefetch | 5.031728 | +0.005825 | 5.533481 | -0.025851 |
| aligned-scale-reads | 5.008278 | -0.026925 | 5.494880 | -0.037000 |
| specialized-epilogue | 4.856002 | -0.152276 | 5.415155 | -0.081151 |
| entry-fill | 4.766477 | -0.084326 | 5.315730 | -0.099174 |
| prefetch-lookahead | 4.360274 | -0.402228 | 4.912977 | -0.395578 |
| epilogue-trim | 4.314625 | -0.045649 | 4.897377 | -0.012800 |
| accumulator-zero-init | 4.287149 | -0.026924 | 4.886528 | -0.010849 |

FlyDSL 4.433245µs; noise 0.060874µs (maximum paired spread and duplicate-control gap); 40 distinct slots, at least 402.969MiB rotated; graph-event; maximum board power 726.0W of 1400.0W. Quantization and layout preparation are outside every timed call. Strict checks during timing and every per-kernel 2% drift gate pass. Existing generation, full strict/determinism/stress, guards, negative and hazard evidence remains applicable because kernel bytes are unchanged.

The accumulator-zero-init row remains immediately after epilogue-trim; its bytes restore the old combined epilogue row. The complete SHA256-verified CI 49362767512 attempt2 prefix, clean AITER 78f41670, TheRock Torch 2.16 and FlyDSL 0.4.0 are unchanged. Exact software hashes and launch arguments are retained in drivers/review1-full-20261215/timing. Previous partial measurements are archived under drivers and are not used in any primary row or delta. Run drivers/review1-full-20261215/verify.py for CPU-only source, timing, pairing, drift and artifact checks.
