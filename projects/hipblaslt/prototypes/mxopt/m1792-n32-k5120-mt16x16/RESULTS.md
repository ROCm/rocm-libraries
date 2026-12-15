# m1792-n32-k5120-mt16x16: stock tuned row and full-chain paired measurements

Every row below comes from the same complete 3-order paired set on physical GPU3 of smci355-ccs-aus-m13-29.cs-aus.dcgpu. Dimensions are hipBLASLt descriptor M/N/K; PyTorch computes Y[N,M] = X[N,K] @ W[M,K].T. The tuned row is the best stock develop configuration established by the finite tile search. All later chain kernels and configurations remain exactly as accepted at mxopt-v16.

Best stock develop configuration from the tile search: MT16x16, MIWaveTile1x1, MIWaveGroup1x1, DU1024, PGR2, LSU1, StreamK/grid224; ActivationFuncCall off, no MxOpts.

| Row | PLSIN1 µs | Paired Δ previous µs | PLSIN0 µs | Paired Δ previous µs |
|---|---:|---:|---:|---:|
| default | 15.607702 | — | 15.607702 | — |
| tuned | 7.534812 | -8.072429 | 7.816123 | -7.793485 |
| base | 7.785539 | +0.257432 | 7.790577 | -0.026378 |
| custom_store_epilogue | 7.216787 | -0.569255 | 7.219864 | -0.570203 |
| specialized_prologue | 6.717201 | -0.499084 | 6.723882 | -0.495982 |
| aihpblas5998_preshuffle | 5.904668 | -0.822263 | 5.903477 | -0.821072 |
| preshuffle_to_registers | 5.861350 | -0.043318 | 5.861179 | -0.042298 |
| output_store_hint | 5.706342 | -0.150918 | 5.710209 | -0.152623 |
| kernarg_preload_loads | 5.400541 | -0.309891 | 5.398229 | -0.311980 |
| copy_issue_order | 5.281164 | -0.122043 | 5.277251 | -0.122623 |

FlyDSL 5.839011 µs; final paired Δ versus FlyDSL -0.562866 µs; noise 0.034073 µs (maximum paired spread versus new tuned and duplicate gap). 45 distinct slots rotate at least 400.781 MiB. Timer: standard; maximum board power 661.0 W. Quantization and layout preparation are outside every timed call; required per-call resets are included. Each accepted order passed every kernel’s 2% drift gate and the foreign-activity gate.

The prior tuned source was remeasured in this set: PLSIN1 10.256614 µs, PLSIN0 10.714280 µs. New versus old tuned paired Δ (PLSIN1): -2.727024 µs. The first chain step now compares against the new tuned kernel.

Both new tuned sources regenerate byte-identically from unmodified develop 9e4b647c6c8197473d3f0ebf4e3ffae66becb370, with no MxOpts and ActivationFuncCall off. Every accepted row in both PLSIN modes regenerates byte-identically using the unchanged mxopt-v16 generator. Every timed source passed strict FP32 on every slot, 20-repeat bitwise determinism, 300 stress launches, wrong-scale negative controls, and head/tail guards. Static scanner findings are retained; these empirical passes do not clear all static warnings.

Runtime: complete SHA256-verified CI run 49362767512 attempt2 prefix at /opt/rocm, clean AITER 78f416704fa989cc9db3765bcdccc10f89e8afb8, TheRock Torch 2.16.0a0+rocm10.3.0a20261127 and FlyDSL 0.4.0. [Exact manifests, raw paired samples, launch settings, validation, source identity, and frozen historical v16 results](drivers/tunedrows-20261215/). Historical hand comparisons remain in that explicitly historical file and are excluded from current tables.
