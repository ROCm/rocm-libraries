# Develop MXFP8 case study: m5120-n32-k2048

All 40 row/modes use develop-generated kernels and the unchanged code candidate `ac7625164ced8ea56839ad20a742314c04d36c7c`. Row order, opt names, params and prerequisite annotations match mxopt-v10. The default is plain AITER hipb_mm using develop9e4 CI49362767512 at /opt/rocm. Existing three-order paired measurements are used unchanged; no new GPU run was needed.

Descriptor M/N/K = 5120/32/2048; PyTorch X[N,K] @ W[M,K].T. Physical GPU4, 40 rotating slots, at least400MiB input rotation; standard windows. FlyDSL 4.5012µs and develop default 11.2947µs. Independent stock develop tuned controls are 6.5488/7.0395µs in PLSIN1/0. All rows pass strict FP32,20 determinism repeats,300 stress launches, wrong-scale negative and head/tail guards.

results.json follows GENCONTRACT, with rows for PLSIN1 and complete rows_by_plsin for both modes. All kernel links retain the literal {TAG} placeholder. Source SHA256 values match the measured variants; per-order samples, gates, full validation, configs, default metadata/disassembly, hazards and prefix proofs are under drivers/. The develop source changes relative to branch are intentional; all-off output and code-prefix checks remain identical.

| PLSIN | Row | Opt / parameter | Develop µs | Paired Δ previous µs | Δ previous % | Paired Δ FlyDSL µs | Paired Δ branch µs | Noise µs |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | tuned | {"DepthU": 512, "MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 1, 1]} | 6.5429 | -4.7466 | -42.0245 | +2.0478 | -0.0018 | 0.0225 |
| 1 | base | {"DepthU": 256, "MatrixInstruction": [16, 16, 128, 1, 1, 1, 2, 2, 1]} | 7.3990 | +0.8561 | +13.0849 | +2.8994 | +0.0007 | 0.0200 |
| 1 | miarchvgpr_generated | {"MIArchVgpr": true} | 7.4016 | +0.0026 | +0.0355 | +2.9040 | +0.0095 | 0.0200 |
| 1 | specialized_generated | specialized-prologue | 6.8182 | -0.5815 | -7.8561 | +2.3225 | -0.0093 | 0.0200 |
| 1 | unroll_generated | k-loop-unroll4 | 6.8332 | +0.0150 | +0.2200 | +2.3378 | -0.0029 | 0.0223 |
| 1 | core_ring_step | lds-ring | 5.9354 | -0.9017 | -13.1952 | +1.4380 | +0.0127 | 0.0200 |
| 1 | core_s5120_c2_kpl | kernarg-preload-loads | 5.6087 | -0.3251 | -5.4773 | +1.1116 | +0.0091 | 0.0200 |
| 1 | core_s5120_c3_cs | AIHPBLAS-5999-compact-scales | 5.5592 | -0.0470 | -0.8371 | +1.0647 | +0.0015 | 0.0200 |
| 1 | core_s5120_c4_sp | scale-preload | 5.5285 | -0.0310 | -0.5576 | +1.0340 | +0.0003 | 0.0200 |
| 1 | core_preshuffle_lds | AIHPBLAS-5998-preshuffle | 5.9978 | +0.4642 | +8.3969 | +1.4983 | +0.0024 | 0.0200 |
| 1 | core_register_weights | preshuffle-to-registers | 5.2259 | -0.7744 | -12.9111 | +0.7247 | +0.0001 | 0.0200 |
| 1 | store_hint | {"NonTemporalD": 0} | 5.1597 | -0.0651 | -1.2462 | +0.6596 | -0.0005 | 0.0200 |
| 1 | activation_lookahead | activation-lookahead | 5.0578 | -0.1019 | -1.9740 | +0.5552 | -0.0006 | 0.0200 |
| 1 | mfma_interleave | mfma-lds-interleave | 5.0529 | -0.0049 | -0.0974 | +0.5511 | +0.0011 | 0.0200 |
| 1 | cross_prefetch | cross-tile-lds-prefetch | 5.0582 | +0.0051 | +0.1008 | +0.5571 | -0.0019 | 0.0200 |
| 1 | aligned_scale_hoist | aligned-scale-reads | 5.0324 | -0.0277 | -0.5480 | +0.5292 | -0.0002 | 0.0200 |
| 1 | specialized_epilogue | specialized-epilogue | 4.8787 | -0.1538 | -3.0558 | +0.3754 | -0.0020 | 0.0200 |
| 1 | entry_fill | entry-fill | 4.7930 | -0.0866 | -1.7745 | +0.2924 | -0.0023 | 0.0200 |
| 1 | weight_window | prefetch-lookahead | 4.4511 | -0.3411 | -7.1162 | -0.0523 | +0.0022 | 0.0227 |
| 1 | epilogue_trim_final | epilogue-trim | 4.3750 | -0.0762 | -1.7109 | -0.1265 | +0.0032 | 0.0200 |
| 0 | tuned | {"DepthU": 512, "MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 1, 1]} | 7.0348 | -4.2547 | -37.6696 | +2.5353 | +0.0209 | 0.0293 |
| 0 | base | {"DepthU": 256, "MatrixInstruction": [16, 16, 128, 1, 1, 1, 2, 2, 1]} | 7.7520 | +0.7172 | +10.1955 | +3.2495 | +0.0088 | 0.0348 |
| 0 | miarchvgpr_generated | {"MIArchVgpr": true} | 7.7526 | -0.0107 | -0.1383 | +3.2581 | +0.0093 | 0.0493 |
| 0 | specialized_generated | specialized-prologue | 7.3232 | -0.4300 | -5.5461 | +2.8281 | +0.0125 | 0.0437 |
| 0 | unroll_generated | k-loop-unroll4 | 7.3120 | -0.0112 | -0.1530 | +2.8086 | +0.0086 | 0.0326 |
| 0 | core_ring_step | lds-ring | 6.4064 | -0.9032 | -12.3528 | +1.9054 | +0.0023 | 0.0200 |
| 0 | core_s5120_c2_kpl | kernarg-preload-loads | 6.1404 | -0.2653 | -4.1408 | +1.6444 | +0.0059 | 0.0200 |
| 0 | core_s5120_c3_cs | AIHPBLAS-5999-compact-scales | 6.0746 | -0.0687 | -1.1184 | +1.5753 | +0.0079 | 0.0200 |
| 0 | core_s5120_c4_sp | scale-preload | 6.0508 | -0.0206 | -0.3399 | +1.5547 | +0.0097 | 0.0200 |
| 0 | core_preshuffle_lds | AIHPBLAS-5998-preshuffle | 6.5099 | +0.4573 | +7.5569 | +2.0119 | +0.0077 | 0.0200 |
| 0 | core_register_weights | preshuffle-to-registers | 5.7470 | -0.7605 | -11.6820 | +1.2442 | +0.0118 | 0.0200 |
| 0 | store_hint | {"NonTemporalD": 0} | 5.6820 | -0.0660 | -1.1489 | +1.1855 | +0.0104 | 0.0200 |
| 0 | activation_lookahead | activation-lookahead | 5.5945 | -0.0870 | -1.5316 | +1.0934 | +0.0070 | 0.0200 |
| 0 | mfma_interleave | mfma-lds-interleave | 5.5868 | -0.0086 | -0.1542 | +1.0835 | +0.0059 | 0.0200 |
| 0 | cross_prefetch | cross-tile-lds-prefetch | 5.5621 | -0.0272 | -0.4873 | +1.0588 | +0.0056 | 0.0200 |
| 0 | aligned_scale_hoist | aligned-scale-reads | 5.5190 | -0.0414 | -0.7452 | +1.0157 | +0.0046 | 0.0200 |
| 0 | specialized_epilogue | specialized-epilogue | 5.4437 | -0.0758 | -1.3735 | +0.9404 | +0.0176 | 0.0200 |
| 0 | entry_fill | entry-fill | 5.3466 | -0.0986 | -1.8104 | +0.8461 | +0.0026 | 0.0200 |
| 0 | weight_window | prefetch-lookahead | 5.0025 | -0.3413 | -6.3836 | +0.4991 | +0.0180 | 0.0236 |
| 0 | epilogue_trim_final | epilogue-trim | 4.9757 | -0.0324 | -0.6477 | +0.4724 | +0.0003 | 0.0200 |
