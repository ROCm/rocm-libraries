# m8192-n32-k1280: tile-search tuned row and accepted chain

Dimensions are hipBLASLt descriptor M/N/K; PyTorch computes Y[N,M] = X[N,K] @ W[M,K].T. The default and every chain row from base onward retain their mxopt-v16 measurements and source bytes. The new tuned comparator is followed by the explicit Chain base: the previous tuned configuration that starts this accepted chain. Its v16 source, configuration, and timing are preserved. Tuned timings and paired comparisons come from the tilesearch m13-29 paired run for 8192_32_1280 on physical GPU7.

Best stock develop configuration from the tile search: MT32x32, MIWaveTile2x2, MIWaveGroup1x1, DU256, PGR2, LSU1, StreamK/grid256; ActivationFuncCall off, no MxOpts.

| Row | PLSIN1 µs | Δ previous µs | Comparison source |
|---|---:|---:|---|
| default | 8.609174 | — | mxopt-v16 chain run |
| tuned | 6.050858 | -2.560462 | tile-search paired Δ versus tile-search default |
| Chain base | 6.136436 | +0.085578 | cross-run median difference versus new tuned |
| miarchvgpr_generated | 6.114960 | +0.007374 | mxopt-v16 chain paired comparison |
| specialized_generated | 5.557133 | -0.557827 | mxopt-v16 chain paired comparison |
| unroll_generated | 5.549259 | -0.007875 | mxopt-v16 chain paired comparison |
| ring_step | 4.939954 | -0.592878 | mxopt-v16 chain paired comparison |
| kernarg_loads | 4.706777 | -0.231901 | mxopt-v16 chain paired comparison |
| compact | 4.703434 | -0.004618 | mxopt-v16 chain paired comparison |
| scales | 4.691668 | -0.013176 | mxopt-v16 chain paired comparison |
| preshuffle_lds | 4.912354 | +0.220686 | mxopt-v16 chain paired comparison |
| no_entry_register_weights | 4.382250 | -0.529652 | mxopt-v16 chain paired comparison |
| no_entry_activation | 4.335126 | -0.047576 | mxopt-v16 chain paired comparison |
| mfma_interleave | 4.319926 | -0.013100 | mxopt-v16 chain paired comparison |
| cross_prefetch | 4.337027 | +0.015800 | mxopt-v16 chain paired comparison |
| aligned_scale_hoist | 4.311326 | -0.025701 | mxopt-v16 chain paired comparison |
| specialized_epilogue | 4.150074 | -0.160602 | mxopt-v16 chain paired comparison |
| entry_fill | 4.283827 | +0.133002 | mxopt-v16 chain paired comparison |
| weight_window | 3.870172 | -0.414827 | mxopt-v16 chain paired comparison |
| epilogue_trim_final | 3.844398 | -0.026275 | mxopt-v16 chain paired comparison |
| accumulator_zero_init | 3.841473 | -0.002925 | mxopt-v16 chain paired comparison |

Tile-search default 8.613021 µs, FlyDSL 4.110397 µs; new tuned paired Δ versus default -2.560462 µs, versus FlyDSL +1.940461 µs, versus tile-search old tuned -0.070002 µs. Tile-search noise 0.061501 µs. The default displayed in the table remains the chain-run default and is not the baseline for the tuned row’s paired delta.

Chain-run FlyDSL 4.124524 µs; final paired Δ versus FlyDSL -0.281226 µs; chain-run noise 0.152893 µs. The base row’s previous-row delta is base median minus new tuned median across these two runs. Original previous-row comparisons are archived explicitly. Every later comparison retains its v16 value.

Both tuned sources match the tile-search assembly byte-for-byte and regenerate with stock develop 9e4b647c6c8197473d3f0ebf4e3ffae66becb370 and the unchanged accepted generator. PLSIN0 passed full validation but has no paired timing in tile search; its new tuned median and base comparison are unavailable. Existing PLSIN0 chain measurements remain preserved. All 472 accepted row/mode sources regenerate and assemble identically.

[Paired samples, validation, GPU gates, hazard findings, exact configuration, harness sources, regeneration identity, and historical v16 data](drivers/tilesearch-tunedrows-20261215/). Static findings remain warnings despite empirical validation passes. GPU timing stopped at the coordinator’s scope change; this integration used only CPU work.

The Chain base is the exact v16 starting kernel: Tuned parameter baseline: MatrixInstruction=[16, 16, 128, 1, 1, 1, 2, 2, 1], DepthU=256, TileProcessingStrategy=StreamK. Its delta versus the new tuned comparator is a cross-run median difference. The following row and all later rows retain their complete original v16 data, including same-run paired deltas. Original runtime labels in paired evidence continue to identify this base by its original label.

The Chain base is required by k-loop-unroll. Although both configurations have MT32x32, the tuned MIWaveTile2x2, MIWaveGroup1x1 configuration is rejected by the k-loop-unroll exact-geometry validator; the chain requires MIWaveTile1x2, MIWaveGroup2x1. Both PostLoopStoreInNll requests were tested on the tuned parameters; the original accepted chain regenerates and assembles byte-identically. This is a generation dependency, so no replacement chain was timed. CPU evidence: [base-dependency.json](drivers/basereq/base-dependency.json). The recorded base minus tuned median difference is +0.085578 µs; the case noise is 0.152893 µs.
