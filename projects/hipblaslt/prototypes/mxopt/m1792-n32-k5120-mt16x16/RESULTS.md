# m1792-n32-k5120-mt16x16 compact weight scales

Compact weight scales are placed after `preshuffle_to_registers`. The final paired change is -0.0080us (PLSIN1) and -0.0044us (PLSIN0), with spreads 0.0086/0.0087us and identical-copy gap 0.0069us.

HipBLASLt descriptor dimensions are output features M=1792, tokens N=32, input features K=5120. PyTorch computes Y[N,M] = X[N,K] @ W[M,K].T. Compact weight scales are row-major SW[M/32,K/32] with 160 bytes per scale row. Activation scale tensors are unchanged. The exact native-owner hooks retain internal MXBlockFreeA=1; the new suffix implements the compact external contract directly.

The implementation requires `preshuffle-to-registers`. All later rows are regenerated with the compact entry active. Before the selected position, the original kernels are byte-identical.

The complete old/new chain, live default and FlyDSL are measured together in 3 processes on physical GPU6 with 45 rotated slots. The standard timer uses 30 event samples and four alternating passes. All kernel times pass the 2% cross-process drift gate. Maximum board power was 671.0W. Final compact latency is 5.644098917643229us; FlyDSL is 5.844275421566433us.

Every old and supported compact row passes strict FP32 on every slot, 20-repeat bitwise determinism, 300 stress launches, head/tail input guards and wrong-scale negative checks in both PLSIN modes. Full paired data and validation evidence are in [drivers/fmtall-20261215](drivers/fmtall-20261215/). Source: `42452f8afb0a207639fa10eb11f65962802a0dd3`; parent: `mxopt-v20 a501e17107bc3e1a45a29cd669caae43edb8a4b1`. The per-case results commit changes artifacts only. Historical hand measurements remain identified as historical.
