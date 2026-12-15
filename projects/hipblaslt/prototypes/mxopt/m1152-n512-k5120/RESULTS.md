# m1152-n512-k5120: tile-search tuned row and accepted chain

Dimensions are hipBLASLt descriptor M/N/K; PyTorch computes Y[N,M] = X[N,K] @ W[M,K].T. The default and every chain row from base onward retain their mxopt-v16 measurements and source bytes. Only the tuned source and its measurements change. Tuned timings and paired comparisons come from the tilesearch m13-29 paired run for 1152_512_5120 on physical GPU2.

Best stock develop configuration from the tile search: MT64x32, MIWaveTile4x2, MIWaveGroup1x1, DU256, PGR2, LSU1, None/grid288; ActivationFuncCall off, no MxOpts.

| Row | PLSIN1 µs | Δ previous µs | Comparison source |
|---|---:|---:|---|
| default | 17.919862 | — | mxopt-v16 chain run |
| tuned | 15.734330 | -8.826254 | tile-search paired Δ versus tile-search default |
| base | 17.120426 | +1.386096 | cross-run median difference versus new tuned |
| preshuffle | 18.511043 | +1.389114 | mxopt-v16 chain paired comparison |
| registers | 16.755167 | -1.755876 | mxopt-v16 chain paired comparison |
| custom | 16.122704 | -0.640864 | mxopt-v16 chain paired comparison |
| ring | 15.304948 | -0.811373 | mxopt-v16 chain paired comparison |
| prologue | 14.984976 | -0.319972 | mxopt-v16 chain paired comparison |
| whole | 14.819188 | -0.160674 | mxopt-v16 chain paired comparison |
| decoupled | 14.606666 | -0.217636 | mxopt-v16 chain paired comparison |
| special | 13.844686 | -0.761980 | mxopt-v16 chain paired comparison |
| direct | 13.718201 | -0.126371 | mxopt-v16 chain paired comparison |
| scale | 13.151045 | -0.567270 | mxopt-v16 chain paired comparison |
| coalesced | 12.870461 | -0.291247 | mxopt-v16 chain paired comparison |
| depth | 11.921107 | -0.948516 | mxopt-v16 chain paired comparison |
| lookahead | 11.708739 | -0.220571 | mxopt-v16 chain paired comparison |
| trim | 11.664359 | -0.025857 | mxopt-v16 chain paired comparison |
| nt | 11.629392 | -0.046573 | mxopt-v16 chain paired comparison |
| grouped | 11.266989 | -0.361369 | mxopt-v16 chain paired comparison |
| xcc | 11.153921 | -0.120635 | mxopt-v16 chain paired comparison |
| wide | 10.563774 | -0.590147 | mxopt-v16 chain paired comparison |
| compact | 10.443915 | -0.120280 | mxopt-v16 chain paired comparison |
| copy | 10.373844 | -0.066039 | mxopt-v16 chain paired comparison |
| setup | 10.314783 | -0.059061 | mxopt-v16 chain paired comparison |

Tile-search default 24.549410 µs, FlyDSL 11.986999 µs; new tuned paired Δ versus default -8.826254 µs, versus FlyDSL +3.752563 µs, versus tile-search old tuned -0.657878 µs. Tile-search noise 0.056017 µs. The default displayed in the table remains the chain-run default and is not the baseline for the tuned row’s paired delta.

Chain-run FlyDSL 12.126796 µs; final paired Δ versus FlyDSL -1.812013 µs; chain-run noise 0.356260 µs. The base row’s previous-row delta is base median minus new tuned median across these two runs. Original previous-row comparisons are archived explicitly. Every later comparison retains its v16 value.

Both tuned sources match the tile-search assembly byte-for-byte and regenerate with stock develop 9e4b647c6c8197473d3f0ebf4e3ffae66becb370 and the unchanged accepted generator. PLSIN0 passed full validation but has no paired timing in tile search; its new tuned median and base comparison are unavailable. Existing PLSIN0 chain measurements remain preserved. All 472 accepted row/mode sources regenerate and assemble identically.

[Paired samples, validation, GPU gates, hazard findings, exact configuration, harness sources, regeneration identity, and historical v16 data](drivers/tilesearch-tunedrows-20261215/). Static findings remain warnings despite empirical validation passes. GPU timing stopped at the coordinator’s scope change; this integration used only CPU work.
