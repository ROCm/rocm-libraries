# m25600-n32-k6144: accumulator initialization split

The epilogue-trim row retains explicit accumulator clears. The new accumulator-zero-init row immediately after it uses literal-zero C for the first K tile MFMAs and removes those clears. Every subsequent accepted row includes the new MxOpts entry. The new zero-init row reproduces the old epilogue-trim assembly byte for byte in both PLSIN modes; all other accepted kernels remain byte-identical.

The measurements use physical GPU2 on m13-29, the complete CI49362767512 attempt2 prefix, AITER78f41670, TheRock Torch2.16 and FlyDSL0.4.0. Three paired orders include default/tuned/FlyDSL, both PLSIN modes, every tail row and the pre-trim control. Timer: sustained3s; 4 independent slots; noise 0.112758µs. Quantization and layout preparation are outside each timed call.

| Row | PLSIN 1 µs | Paired Δ previous µs | PLSIN 0 µs | Paired Δ previous µs |
|---|---:|---:|---:|---:|
| Pre-trim control | 25.155124 | — | 25.137624 | — |
| epilogue-trim | 25.089599 | -0.020523 | 25.151356 | -0.003243 |
| accumulator-zero-init | 25.108625 | -0.012989 | 25.141613 | -0.005488 |

Default 38.126662µs; tuned PLSIN1 29.992124µs / PLSIN0 30.290630µs; FlyDSL 25.860624µs. Earlier full-chain timings in results.json are explicitly historical and are not combined with the new paired set; their original results and prose are preserved in drivers/alignment-20261215/historical-results.json and historical-RESULTS.md.

Strict FP32 on every slot,20-repeat determinism,300 stress launches, wrong-scale negative, head/tail guards and static hazards pass in both PLSIN modes. Every source and launch setting, validation result and accepted paired order is retained under drivers/alignment-20261215. CI attempt2 changed84 archives after the original handoff; runtime.json records current library hashes.
