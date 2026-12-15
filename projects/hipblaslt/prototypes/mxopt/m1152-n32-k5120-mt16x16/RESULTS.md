# m1152-n32-k5120-mt16x16: stock tuned row and full-chain paired measurements

Every row below comes from the same complete 3-order paired set on physical GPU2 of smci355-ccs-aus-m13-29.cs-aus.dcgpu. Dimensions are hipBLASLt descriptor M/N/K; PyTorch computes Y[N,M] = X[N,K] @ W[M,K].T. The tuned row is the best stock develop configuration established by the finite tile search. All later chain kernels and configurations remain exactly as accepted at mxopt-v16.

Best stock develop configuration from the tile search: MT16x16, MIWaveTile1x1, MIWaveGroup1x1, DU1024, PGR2, LSU1, StreamK/grid144; ActivationFuncCall off, no MxOpts.

| Row | PLSIN1 µs | Paired Δ previous µs | PLSIN0 µs | Paired Δ previous µs |
|---|---:|---:|---:|---:|
| default | 15.559831 | — | 15.559831 | — |
| tuned | 7.384726 | -8.178320 | 7.664015 | -7.895816 |
| base | 7.631985 | +0.247716 | 7.633872 | -0.030143 |
| custom_store_epilogue | 7.054411 | -0.570103 | 7.066796 | -0.566374 |
| specialized_prologue | 6.561708 | -0.493858 | 6.559294 | -0.508203 |
| aihpblas5998_preshuffle | 5.721031 | -0.840686 | 5.714274 | -0.847992 |
| preshuffle_to_registers | 5.671960 | -0.050500 | 5.673447 | -0.040827 |
| output_store_hint | 5.548260 | -0.120828 | 5.547574 | -0.121202 |
| kernarg_preload_loads | 5.269872 | -0.278773 | 5.269473 | -0.278138 |
| copy_issue_order | 5.205915 | -0.064757 | 5.201930 | -0.068644 |

FlyDSL 5.402159 µs; final paired Δ versus FlyDSL -0.195502 µs; noise 0.055003 µs (maximum paired spread versus new tuned and duplicate gap). 70 distinct slots rotate at least 404.688 MiB. Timer: standard; maximum board power 595.0 W. Quantization and layout preparation are outside every timed call; required per-call resets are included. Each accepted order passed every kernel’s 2% drift gate and the foreign-activity gate.

The prior tuned source was remeasured in this set: PLSIN1 10.141829 µs, PLSIN0 10.613145 µs. New versus old tuned paired Δ (PLSIN1): -2.760317 µs. The first chain step now compares against the new tuned kernel.

Both new tuned sources regenerate byte-identically from unmodified develop 9e4b647c6c8197473d3f0ebf4e3ffae66becb370, with no MxOpts and ActivationFuncCall off. Every accepted row in both PLSIN modes regenerates byte-identically using the unchanged mxopt-v16 generator. Every timed source passed strict FP32 on every slot, 20-repeat bitwise determinism, 300 stress launches, wrong-scale negative controls, and head/tail guards. Static scanner findings are retained; these empirical passes do not clear all static warnings.

Runtime: complete SHA256-verified CI run 49362767512 attempt2 prefix at /opt/rocm, clean AITER 78f416704fa989cc9db3765bcdccc10f89e8afb8, TheRock Torch 2.16.0a0+rocm10.3.0a20261127 and FlyDSL 0.4.0. [Exact manifests, raw paired samples, launch settings, validation, source identity, and frozen historical v16 results](drivers/tunedrows-20261215/). Historical hand comparisons remain in that explicitly historical file and are excluded from current tables.
