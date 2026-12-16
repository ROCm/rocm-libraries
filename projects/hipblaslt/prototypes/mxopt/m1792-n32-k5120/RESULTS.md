# m1792-n32-k5120 corrected review1 results

Compact scales remain after scale-preload. Their final paired cost is within measured noise.

The tuned row and both mode records, including source, config, timing and default/FlyDSL comparisons, are restored exactly from mxopt-v21. Its current corrected replay is separate evidence. Later rows and their deltas come from one complete corrected comparison on physical GPU 5.

| PLSIN mode | Old final (us) | Compact final trial (us) | Compact − old paired Δ (us) | Paired spread (us) |
|---|---:|---:|---:|---:|
| 1 | 4.886137 | 4.867648 | -0.017800 | 0.021889 |
| 0 | 4.873249 | 4.842227 | -0.028964 | 0.036599 |

FlyDSL is 5.835920 us; identical-copy gap is 0.134557 us. Each paired Δ is the median of within-process differences across three complete paired orders.

The compact row requires the accepted last-arrival reducer, register-delivered preshuffled weights, LDS ring, k-loop-unroll and scale-preload. Every later row is regenerated on the compact parent; accepted kernel files remain byte-identical to provisional v22.

The stock tuned kernel uses MT16×16, DepthU1024, uniform=false and accepted StreamK grid 224. The earlier reconstructed physical/ABI grid was four times larger (896); corrected replay returns to the accepted roughly 7.4–7.5us range.

All old/compact rows pass strict FP32 on every rotated slot,20-repeat bitwise determinism,300 stress launches, wrong-scale negative and head/tail guards in both PLSIN modes. Timing uses 45 slots,30 samples,4 alternating passes,2*S calls and5 graph replays. Maximum complete-cohort median drift is 1.390% and maximum board power is 682W. Full calls remain in the graph: old/new/default have one kernel, FlyDSL one kernel plus its included memset.

PyTorch Y[N,M]=X[N,K]@W[M,K].T; descriptor M is output features,N is tokens,K is input features. Old scales retain their expanded layout; compact trials use row-major SW[M/32,K/32],160 bytes per row. Activation scales are unchanged.

Source base is mxopt-v22 c3fd2b1acff929aa6d8a56854bfcaacdb5077b80. The immutable executed generator snapshot 42452f8afb0a207639fa10eb11f65962802a0dd3 and v22 have identical Tensile subtree 7f4a6b8638d8a3fd07745c121cb69862cc449634. No generator changes. Accepted config regeneration/hash/assembly and mechanical checks pass. See [drivers/review1-20261216](drivers/review1-20261216/) for exact historical tuned references, current paired raw data, validation, launch manifests, resource/source identity, runtime helpers and generation audits.
