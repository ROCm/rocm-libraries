# m4096-n32-k1280: tile-search tuned row and accepted chain

Dimensions are hipBLASLt descriptor M/N/K; PyTorch computes Y[N,M] = X[N,K] @ W[M,K].T. The default and every chain row from base onward retain their mxopt-v16 measurements and source bytes. The new tuned comparator is followed by the explicit Chain base: the previous tuned configuration that starts this accepted chain. Its v16 source, configuration, and timing are preserved. Tuned timings and paired comparisons come from the tilesearch m13-29 paired run for 4096_32_1280 on physical GPU5.

Best stock develop configuration from the tile search: MT32x16, MIWaveTile2x1, MIWaveGroup1x1, DU256, PGR2, LSU1, StreamK/grid256; ActivationFuncCall off, no MxOpts.

| Row | PLSIN1 µs | Δ previous µs | Comparison source |
|---|---:|---:|---|
| default | 8.541501 | — | mxopt-v16 chain run |
| tuned | 5.717830 | -2.854312 | tile-search paired Δ versus tile-search default |
| Chain base | 5.933812 | +0.215981 | cross-run median difference versus new tuned |
| miarchvgpr_generated | 5.930185 | -0.007036 | mxopt-v16 chain paired comparison |
| specialized_generated | 5.372895 | -0.551372 | mxopt-v16 chain paired comparison |
| unroll_generated | 5.356657 | -0.016238 | mxopt-v16 chain paired comparison |
| ring_step | 4.589961 | -0.763583 | mxopt-v16 chain paired comparison |
| kernarg_loads | 4.162125 | -0.427327 | mxopt-v16 chain paired comparison |
| compact | 4.171525 | +0.009400 | mxopt-v16 chain paired comparison |
| scales | 4.132679 | -0.038809 | mxopt-v16 chain paired comparison |
| no_entry_activation | 3.953098 | -0.179581 | mxopt-v16 chain paired comparison |
| no_entry_allcu | 4.038508 | +0.084322 | mxopt-v16 chain paired comparison |
| onewave_store_hint | 3.888336 | -0.150172 | mxopt-v16 chain paired comparison |
| preshuffle_lds | 3.952511 | +0.064176 | mxopt-v16 chain paired comparison |
| no_entry_register_weights | 3.580547 | -0.372592 | mxopt-v16 chain paired comparison |
| mfma_interleave | 3.566234 | -0.014062 | mxopt-v16 chain paired comparison |
| cross_prefetch | 3.574672 | +0.008188 | mxopt-v16 chain paired comparison |
| aligned_scale_hoist | 3.563396 | -0.013212 | mxopt-v16 chain paired comparison |
| specialized_epilogue | 3.426646 | -0.135601 | mxopt-v16 chain paired comparison |
| entry_fill | 3.592021 | +0.164688 | mxopt-v16 chain paired comparison |
| weight_window | 3.104361 | -0.488633 | mxopt-v16 chain paired comparison |
| epilogue_trim_final | 3.094943 | -0.009438 | mxopt-v16 chain paired comparison |
| accumulator_zero_init | 3.089268 | -0.006088 | mxopt-v16 chain paired comparison |

Tile-search default 8.578183 µs, FlyDSL 3.488294 µs; new tuned paired Δ versus default -2.854312 µs, versus FlyDSL +2.229537 µs, versus tile-search old tuned -0.250472 µs. Tile-search noise 0.016587 µs. The default displayed in the table remains the chain-run default and is not the baseline for the tuned row’s paired delta.

Chain-run FlyDSL 3.479271 µs; final paired Δ versus FlyDSL -0.389229 µs; chain-run noise 0.022250 µs. The base row’s previous-row delta is base median minus new tuned median across these two runs. Original previous-row comparisons are archived explicitly. Every later comparison retains its v16 value.

Both tuned sources match the tile-search assembly byte-for-byte and regenerate with stock develop 9e4b647c6c8197473d3f0ebf4e3ffae66becb370 and the unchanged accepted generator. PLSIN0 passed full validation but has no paired timing in tile search; its new tuned median and base comparison are unavailable. Existing PLSIN0 chain measurements remain preserved. All 472 accepted row/mode sources regenerate and assemble identically.

[Paired samples, validation, GPU gates, hazard findings, exact configuration, harness sources, regeneration identity, and historical v16 data](drivers/tilesearch-tunedrows-20261215/). Static findings remain warnings despite empirical validation passes. GPU timing stopped at the coordinator’s scope change; this integration used only CPU work.

The Chain base is the exact v16 starting kernel: Tuned parameter baseline: MatrixInstruction=[16, 16, 128, 1, 1, 1, 2, 2, 1], DepthU=256, TileProcessingStrategy=StreamK. Its delta versus the new tuned comparator is a cross-run median difference. The following row and all later rows retain their complete original v16 data, including same-run paired deltas. Original runtime labels in paired evidence continue to identify this base by its original label.

The Chain base is required by k-loop-unroll. The tuned MT32x16, MIWaveTile2x1, MIWaveGroup1x1 configuration is rejected by the k-loop-unroll exact-geometry validator; the original chain base uses MT32x32, MIWaveTile1x2, MIWaveGroup2x1. Both PostLoopStoreInNll requests were tested on the tuned parameters; the original accepted chain regenerates and assembles byte-identically. This is a generation dependency, so no replacement chain was timed. CPU evidence: [base-dependency.json](drivers/basereq/base-dependency.json). The recorded base minus tuned median difference is +0.215981 µs; the case noise is 0.022250 µs.
