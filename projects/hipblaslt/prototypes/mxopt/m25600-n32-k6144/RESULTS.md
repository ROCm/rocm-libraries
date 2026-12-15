# m25600-n32-k6144: tile-search tuned row and accepted chain

Dimensions are hipBLASLt descriptor M/N/K; PyTorch computes Y[N,M] = X[N,K] @ W[M,K].T. The default and every chain row from base onward retain their mxopt-v16 measurements and source bytes. The new tuned comparator is followed by the explicit Chain base: the previous tuned configuration that starts this accepted chain. Its v16 source, configuration, and timing are preserved. Tuned timings and paired comparisons come from the tilesearch m13-29 paired run for 25600_32_6144 on physical GPU4.

Best stock develop configuration from the tile search: MT128x32, MIWaveTile4x2, MIWaveGroup2x1, DU256, PGR2, LSU1, StreamK/grid200; ActivationFuncCall off, no MxOpts.

| Row | PLSIN1 µs | Δ previous µs | Comparison source |
|---|---:|---:|---|
| default | 38.037725 | — | mxopt-v16 chain run |
| n25600_tuned | 29.620700 | -8.600030 | tile-search paired Δ versus tile-search default |
| Chain base | 29.918174 | +0.297475 | cross-run median difference versus new tuned |
| n25600_ring3 | 29.589650 | -0.328524 | mxopt-v16 chain paired comparison |
| n25600_pre | 29.087175 | -0.474501 | mxopt-v16 chain paired comparison |
| lds_k_loop_unroll4 | 28.982675 | -0.067487 | mxopt-v16 chain paired comparison |
| dtv_only | 28.743662 | -0.278527 | mxopt-v16 chain paired comparison |
| n25600_dtv3 | 28.883675 | +0.166513 | mxopt-v16 chain paired comparison |
| n25600_cs | 28.230175 | -0.640486 | mxopt-v16 chain paired comparison |
| n25600_dec | 28.245150 | -0.003487 | mxopt-v16 chain paired comparison |
| n25600_early | 27.390650 | -0.854500 | mxopt-v16 chain paired comparison |
| n25600_spre | 27.391151 | +0.026500 | mxopt-v16 chain paired comparison |
| n25600_look | 27.275406 | -0.110020 | mxopt-v16 chain paired comparison |
| n25600_wide | 27.190661 | -0.092500 | mxopt-v16 chain paired comparison |
| specialized_guarded_epilogue | 26.117663 | -1.083244 | mxopt-v16 chain paired comparison |
| native_xcc8 | 26.012151 | -0.105512 | mxopt-v16 chain paired comparison |
| plain_output_store | 25.961150 | -0.043002 | mxopt-v16 chain paired comparison |
| add_copy | 25.900963 | -0.060187 | mxopt-v16 chain paired comparison |
| add_loadspread | 25.718650 | -0.189513 | mxopt-v16 chain paired comparison |
| term_trim | 25.707144 | -0.011506 | mxopt-v16 chain paired comparison |
| accumulator_zero_init | 25.689663 | -0.016006 | mxopt-v16 chain paired comparison |

Tile-search default 38.249238 µs, FlyDSL 26.044676 µs; new tuned paired Δ versus default -8.600030 µs, versus FlyDSL +3.576024 µs, versus tile-search old tuned -0.401981 µs. Tile-search noise 0.054988 µs. The default displayed in the table remains the chain-run default and is not the baseline for the tuned row’s paired delta.

Chain-run FlyDSL 25.961149 µs; final paired Δ versus FlyDSL -0.266987 µs; chain-run noise 0.678501 µs. The base row’s previous-row delta is base median minus new tuned median across these two runs. Original previous-row comparisons are archived explicitly. Every later comparison retains its v16 value.

Both tuned sources match the tile-search assembly byte-for-byte and regenerate with stock develop 9e4b647c6c8197473d3f0ebf4e3ffae66becb370 and the unchanged accepted generator. PLSIN0 passed full validation but has no paired timing in tile search; its new tuned median and base comparison are unavailable. Existing PLSIN0 chain measurements remain preserved. All 472 accepted row/mode sources regenerate and assemble identically.

[Paired samples, validation, GPU gates, hazard findings, exact configuration, harness sources, regeneration identity, and historical v16 data](drivers/tilesearch-tunedrows-20261215/). Static findings remain warnings despite empirical validation passes. GPU timing stopped at the coordinator’s scope change; this integration used only CPU work.

The Chain base is the exact v16 starting kernel: tuned-kernels: recovered MT128x32x256, PGR2 configuration regenerated with develop PostLoopStoreInNll=1 Its delta versus the new tuned comparator is a cross-run median difference. The following row and all later rows retain their complete original v16 data, including same-run paired deltas. Original runtime labels in paired evidence continue to identify this base by its original label.

The Chain base is required by lds-ring. The first lds-ring.mt128 row cannot be generated on the tuned MIWaveTile4x2, MIWaveGroup2x1 configuration: the writer reports error 8, not enough LDS space. The MT128 ring gate requires the original MIWaveTile2x2, MIWaveGroup4x1 geometry. Both PostLoopStoreInNll requests were tested on the tuned parameters; the original accepted chain regenerates and assembles byte-identically. This is a generation dependency, so no replacement chain was timed. CPU evidence: [base-dependency.json](drivers/basereq/base-dependency.json). The recorded base minus tuned median difference is +0.297475 µs; the case noise is 0.678501 µs.
