# m1152-n2048-k5120: tile-search tuned row and accepted chain

Dimensions are hipBLASLt descriptor M/N/K; PyTorch computes Y[N,M] = X[N,K] @ W[M,K].T. The default and every chain row from base onward retain their mxopt-v16 measurements and source bytes. The new tuned comparator is followed by the explicit Chain base: the previous tuned configuration that starts this accepted chain. Its v16 source, configuration, and timing are preserved. Tuned timings and paired comparisons come from the tilesearch m13-29 paired run for 1152_2048_5120 on physical GPU6.

Best stock develop configuration from the tile search: MT128x96, MIWaveTile2x6, MIWaveGroup4x1, DU128, PGR2, LSU1, StreamK/grid198; ActivationFuncCall off, no MxOpts.

| Row | PLSIN1 µs | Δ previous µs | Comparison source |
|---|---:|---:|---|
| default | 26.981526 | — | mxopt-v16 chain run |
| tuned | 27.651761 | +0.510112 | tile-search paired Δ versus tile-search default |
| Chain base | 26.455219 | -1.196542 | cross-run median difference versus new tuned |
| preshuffle | 29.822142 | +3.386896 | mxopt-v16 chain paired comparison |
| registers | 24.484195 | -5.357921 | mxopt-v16 chain paired comparison |
| wide | 24.553454 | +0.069259 | mxopt-v16 chain paired comparison |
| whole_line | 24.728267 | +0.175542 | mxopt-v16 chain paired comparison |
| decoupled | 30.692571 | +5.966418 | mxopt-v16 chain paired comparison |
| lookahead | 25.353964 | -5.335125 | mxopt-v16 chain paired comparison |
| scale_preload | 24.211798 | -1.109472 | mxopt-v16 chain paired comparison |
| ring_barrier | 23.011025 | -1.205744 | mxopt-v16 chain paired comparison |
| specialized | 22.927399 | -0.078656 | mxopt-v16 chain paired comparison |
| early_weights | 21.972006 | -0.955584 | mxopt-v16 chain paired comparison |
| prologue_trim | 21.334227 | -0.628699 | mxopt-v16 chain paired comparison |
| ring | 21.921011 | +0.575159 | mxopt-v16 chain paired comparison |
| activation_ahead | 21.269457 | -0.672854 | mxopt-v16 chain paired comparison |
| wide_copies | 20.985502 | -0.276619 | mxopt-v16 chain paired comparison |
| copy_order | 20.933223 | -0.043461 | mxopt-v16 chain paired comparison |
| compact | 20.919223 | -0.014000 | mxopt-v16 chain paired comparison |
| store_hint | 20.144683 | -0.745590 | mxopt-v16 chain paired comparison |
| spread_ahead | 20.095213 | -0.059616 | mxopt-v16 chain paired comparison |
| custom_store | 19.676247 | -0.419465 | mxopt-v16 chain paired comparison |
| direct_entry | 19.502669 | -0.155770 | mxopt-v16 chain paired comparison |
| trim | 19.444859 | -0.060394 | mxopt-v16 chain paired comparison |
| acc_zero | 19.437593 | +0.006024 | mxopt-v16 chain paired comparison |
| byte_scales | 19.246781 | -0.200813 | mxopt-v16 chain paired comparison |
| cross_tile | 19.138741 | -0.129117 | mxopt-v16 chain paired comparison |

Tile-search default 27.152105 µs, FlyDSL 22.183716 µs; new tuned paired Δ versus default +0.510112 µs, versus FlyDSL +5.467348 µs, versus tile-search old tuned -0.506904 µs. Tile-search noise 0.035998 µs. The default displayed in the table remains the chain-run default and is not the baseline for the tuned row’s paired delta.

Chain-run FlyDSL 22.147704 µs; final paired Δ versus FlyDSL -3.024275 µs; chain-run noise 0.177103 µs. The base row’s previous-row delta is base median minus new tuned median across these two runs. Original previous-row comparisons are archived explicitly. Every later comparison retains its v16 value.

Both tuned sources match the tile-search assembly byte-for-byte and regenerate with stock develop 9e4b647c6c8197473d3f0ebf4e3ffae66becb370 and the unchanged accepted generator. PLSIN0 passed full validation but has no paired timing in tile search; its new tuned median and base comparison are unavailable. Existing PLSIN0 chain measurements remain preserved. All 472 accepted row/mode sources regenerate and assemble identically.

[Paired samples, validation, GPU gates, hazard findings, exact configuration, harness sources, regeneration identity, and historical v16 data](drivers/tilesearch-tunedrows-20261215/). Static findings remain warnings despite empirical validation passes. GPU timing stopped at the coordinator’s scope change; this integration used only CPU work.

The Chain base is the exact v16 starting kernel: Existing MT128x96x256 parameters, four waves, PGR2, PLR0, static grid198, inline activation. Its delta versus the new tuned comparator is a cross-run median difference. The following row and all later rows retain their complete original v16 data, including same-run paired deltas. Original runtime labels in paired evidence continue to identify this base by its original label.
