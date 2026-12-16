# m1152-n32-k5120 compact weight scales

Compact weight scales are placed after `scale-preload`. The final paired change is +0.0067us (PLSIN1) and +0.0066us (PLSIN0), with spreads 0.0202/0.0595us and identical-copy gap 0.1562us.

HipBLASLt descriptor dimensions are output features M=1152, tokens N=32, input features K=5120. PyTorch computes Y[N,M] = X[N,K] @ W[M,K].T. Compact weight scales are row-major SW[M/32,K/32] with 160 bytes per scale row. Activation scale tensors are unchanged. The exact native-owner hooks retain internal MXBlockFreeA=1; the new suffix implements the compact external contract directly.

The implementation requires `last-arrival-splitk`, `lds-ring`, `k-loop-unroll`, `scale-preload`, `preshuffle-to-registers`. All later rows are regenerated with the compact entry active. Before the selected position, the original kernels are byte-identical.

The complete old/new chain, live default and FlyDSL are measured together in 3 processes on physical GPU4 with 70 rotated slots. The standard timer uses 30 event samples and four alternating passes. All kernel times pass the 2% cross-process drift gate. Maximum board power was 594.0W. Final compact latency is 4.430855768067496us; FlyDSL is 5.381475942475456us.

Every old and supported compact row passes strict FP32 on every slot, 20-repeat bitwise determinism, 300 stress launches, head/tail input guards and wrong-scale negative checks in both PLSIN modes. Full paired data and validation evidence are in [drivers/fmtall-20261215](drivers/fmtall-20261215/). Source: `42452f8afb0a207639fa10eb11f65962802a0dd3`; parent: `mxopt-v20 a501e17107bc3e1a45a29cd669caae43edb8a4b1`. The per-case results commit changes artifacts only. Historical hand measurements remain identified as historical.
