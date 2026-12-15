# m1152-n128-k5120: tile-search tuned row and accepted chain

Dimensions are hipBLASLt descriptor M/N/K; PyTorch computes Y[N,M] = X[N,K] @ W[M,K].T. The default and every chain row from base onward retain their mxopt-v16 measurements and source bytes. Only the tuned source and its measurements change. Tuned timings and paired comparisons come from the tilesearch m13-29 paired run for 1152_128_5120 on physical GPU3.

Best stock develop configuration from the tile search: MT16x32, MIWaveTile1x2, MIWaveGroup1x1, DU512, PGR2, LSU1, StreamK/grid288; ActivationFuncCall off, no MxOpts.

| Row | PLSIN1 µs | Δ previous µs | Comparison source |
|---|---:|---:|---|
| default | 17.810334 | — | mxopt-v16 chain run |
| tuned | 9.002601 | -8.802343 | tile-search paired Δ versus tile-search default |
| base | 13.783391 | +4.780790 | cross-run median difference versus new tuned |
| last-arrival-splitk | 12.179171 | -1.600736 | mxopt-v16 chain paired comparison |
| lds-ring | 12.933483 | +0.765493 | mxopt-v16 chain paired comparison |
| prefetch-lookahead | 12.642020 | -0.290380 | mxopt-v16 chain paired comparison |
| parallel-reload | 12.122764 | -0.521967 | mxopt-v16 chain paired comparison |
| prologue-trim | 12.064314 | -0.060016 | mxopt-v16 chain paired comparison |
| splitk-reducer-store | 11.883782 | -0.187097 | mxopt-v16 chain paired comparison |
| arrival-signal | 11.574090 | -0.304284 | mxopt-v16 chain paired comparison |
| early-partial-store | 11.182055 | -0.392034 | mxopt-v16 chain paired comparison |
| AIHPBLAS-5998-preshuffle | 10.880235 | -0.293307 | mxopt-v16 chain paired comparison |
| specialized-prologue | 10.042541 | -0.864283 | mxopt-v16 chain paired comparison |
| early-weight-loads | 9.676887 | -0.339064 | mxopt-v16 chain paired comparison |
| splitk-xcd-colocation | 9.761920 | +0.085033 | mxopt-v16 chain paired comparison |
| k-loop-unroll | 7.754564 | -2.026066 | mxopt-v16 chain paired comparison |
| direct-epilogue-entry | 7.509577 | -0.216689 | mxopt-v16 chain paired comparison |
| per-tile-scale-distribution | 7.459486 | -0.063423 | mxopt-v16 chain paired comparison |
| partial-store-scope | 7.296311 | -0.181771 | mxopt-v16 chain paired comparison |
| kernarg-preload-loads | 7.253220 | -0.019747 | mxopt-v16 chain paired comparison |
| entry-fill | 7.034104 | -0.217591 | mxopt-v16 chain paired comparison |
| scale-preload | 6.959055 | -0.079485 | mxopt-v16 chain paired comparison |
| staged-packed-sum | 6.857726 | -0.101329 | mxopt-v16 chain paired comparison |
| own-partial-in-registers | 6.842448 | -0.015230 | mxopt-v16 chain paired comparison |
| weight-sharing-xcd-map | 6.701741 | -0.148000 | mxopt-v16 chain paired comparison |
| wide-output-store | 6.552522 | -0.151580 | mxopt-v16 chain paired comparison |
| data-flag-split-exchange | 5.841061 | -0.714774 | mxopt-v16 chain paired comparison |
| five-way-split-k | 5.526589 | -0.314472 | mxopt-v16 chain paired comparison |
| output-store-hint | 5.376024 | -0.149377 | mxopt-v16 chain paired comparison |
| epilogue-trim | 5.357024 | -0.017891 | mxopt-v16 chain paired comparison |
| pipelined-polls | 5.330976 | -0.026048 | mxopt-v16 chain paired comparison |

Tile-search default 17.804773 µs, FlyDSL 7.719947 µs; new tuned paired Δ versus default -8.802343 µs, versus FlyDSL +1.296617 µs, versus tile-search old tuned -1.237454 µs. Tile-search noise 0.032614 µs. The default displayed in the table remains the chain-run default and is not the baseline for the tuned row’s paired delta.

Chain-run FlyDSL 7.779927 µs; final paired Δ versus FlyDSL -2.452588 µs; chain-run noise 0.037267 µs. The base row’s previous-row delta is base median minus new tuned median across these two runs. Original previous-row comparisons are archived explicitly. Every later comparison retains its v16 value.

Both tuned sources match the tile-search assembly byte-for-byte and regenerate with stock develop 9e4b647c6c8197473d3f0ebf4e3ffae66becb370 and the unchanged accepted generator. PLSIN0 passed full validation but has no paired timing in tile search; its new tuned median and base comparison are unavailable. Existing PLSIN0 chain measurements remain preserved. All 472 accepted row/mode sources regenerate and assemble identically.

[Paired samples, validation, GPU gates, hazard findings, exact configuration, harness sources, regeneration identity, and historical v16 data](drivers/tilesearch-tunedrows-20261215/). Static findings remain warnings despite empirical validation passes. GPU timing stopped at the coordinator’s scope change; this integration used only CPU work.
