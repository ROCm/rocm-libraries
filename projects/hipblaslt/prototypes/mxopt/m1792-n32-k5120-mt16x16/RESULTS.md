# m1792-n32-k5120-mt16x16 corrected review1 results

Compact scales are rejected. The corrected launch exposes a final cost beyond paired noise, so the accepted chain is restored to exact v21 kernel bytes.

The tuned row and both mode records, including source, config, timing and default/FlyDSL comparisons, are restored exactly from mxopt-v21. Its current corrected replay is separate evidence. Later rows and their deltas come from one complete corrected comparison on physical GPU 5.

| PLSIN mode | Old final (us) | Compact final trial (us) | Compact − old paired Δ (us) | Paired spread (us) |
|---|---:|---:|---:|---:|
| 1 | 5.267029 | 5.450473 | +0.180667 | 0.033201 |
| 0 | 5.258116 | 5.438984 | +0.185890 | 0.012933 |

FlyDSL is 5.817869 us; identical-copy gap is 0.008125 us. Each paired Δ is the median of within-process differences across three complete paired orders.

MT16 passes kernel info1=1073807361 (0x40010001). The earlier harness passed 65537, which failed exact early-weight-preload and prologue-trim gates and selected generic paths. Corrected grid 224, block64, info0=1, no StreamK fields, expanded SW and preshuffled W match v21. Compiled old hsaco hashes, layout, temporary-buffer policy, argument patches, input rotation, fixture and lab hashes match v21. Standard graph capture is unchanged. The corrected old final reproduces v21; compact after preshuffle-to-registers and the identical end trial both lose beyond noise.

The stock tuned kernel uses MT16×16, DepthU1024, uniform=false and accepted StreamK grid 224. The earlier reconstructed physical/ABI grid was four times larger (896); corrected replay returns to the accepted roughly 7.4–7.5us range.

All old/compact rows pass strict FP32 on every rotated slot,20-repeat bitwise determinism,300 stress launches, wrong-scale negative and head/tail guards in both PLSIN modes. Timing uses 45 slots,30 samples,4 alternating passes,2*S calls and5 graph replays. Maximum complete-cohort median drift is 0.284% and maximum board power is 709W. Full calls remain in the graph: old/new/default have one kernel, FlyDSL one kernel plus its included memset.

PyTorch Y[N,M]=X[N,K]@W[M,K].T; descriptor M is output features,N is tokens,K is input features. Old scales retain their expanded layout; compact trials use row-major SW[M/32,K/32],160 bytes per row. Activation scales are unchanged.

Source base is mxopt-v22 c3fd2b1acff929aa6d8a56854bfcaacdb5077b80. The immutable executed generator snapshot 42452f8afb0a207639fa10eb11f65962802a0dd3 and v22 have identical Tensile subtree 7f4a6b8638d8a3fd07745c121cb69862cc449634. No generator changes. Accepted config regeneration/hash/assembly and mechanical checks pass. See [drivers/review1-20261216](drivers/review1-20261216/) for exact historical tuned references, current paired raw data, validation, launch manifests, resource/source identity, runtime helpers and generation audits.
