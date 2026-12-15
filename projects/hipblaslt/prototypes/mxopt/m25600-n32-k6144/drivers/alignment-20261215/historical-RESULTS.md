# Develop MXFP8 case study: m25600-n32-k6144

All 36 row/modes use develop-generated kernels and the unchanged code candidate `ac7625164ced8ea56839ad20a742314c04d36c7c`. Row order, opt names, params and prerequisite annotations match mxopt-v10. The default is plain AITER hipb_mm using develop9e4 CI49362767512 at /opt/rocm. Existing three-order paired measurements are used unchanged; no new GPU run was needed.

Descriptor M/N/K = 25600/32/6144; PyTorch X[N,K] @ W[M,K].T. Physical GPU5, 4 rotating slots, at least400MiB input rotation; sustained3s windows. FlyDSL 26.0622µs and develop default 38.3493µs. Independent stock develop tuned controls are 30.3392/30.6220µs in PLSIN1/0. All rows pass strict FP32,20 determinism repeats,300 stress launches, wrong-scale negative and head/tail guards.

results.json follows GENCONTRACT, with rows for PLSIN1 and complete rows_by_plsin for both modes. All kernel links retain the literal {TAG} placeholder. Source SHA256 values match the measured variants; per-order samples, gates, full validation, configs, default metadata/disassembly, hazards and prefix proofs are under drivers/. The develop source changes relative to branch are intentional; all-off output and code-prefix checks remain identical.

| PLSIN | Row | Opt / parameter | Develop µs | Paired Δ previous µs | Δ previous % | Paired Δ FlyDSL µs | Paired Δ branch µs | Noise µs |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | n25600_tuned | {"MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 4, 1], "DepthU": 256, "PrefetchGlobalRead": 2} | 30.2952 | -8.0326 | -20.9459 | +4.2570 | -0.0140 | 0.0655 |
| 1 | n25600_ring3 | lds-ring | 30.0718 | -0.2855 | -0.9424 | +3.9475 | -0.0315 | 0.1735 |
| 1 | n25600_pre | AIHPBLAS-5998-preshuffle | 29.4113 | -0.6350 | -2.1117 | +3.3125 | +0.0120 | 0.1310 |
| 1 | lds_k_loop_unroll4 | k-loop-unroll4 | 29.2987 | -0.1125 | -0.3825 | +3.2005 | -0.0010 | 0.1402 |
| 1 | dtv_only | preshuffle-to-registers | 29.0277 | -0.2695 | -0.9198 | +2.9310 | -0.0115 | 0.0878 |
| 1 | n25600_dtv3 | prefetch-lookahead | 29.1178 | +0.0900 | +0.3101 | +3.0213 | +0.0345 | 0.0358 |
| 1 | n25600_cs | AIHPBLAS-5999-compact-scales | 28.3717 | -0.7430 | -2.5517 | +2.2920 | +0.0080 | 0.1176 |
| 1 | n25600_dec | decoupled-weight-waits | 28.3658 | +0.0020 | +0.0070 | +2.2940 | -0.0205 | 0.0685 |
| 1 | n25600_early | prologue-trim | 27.6644 | -0.7255 | -2.5577 | +1.5905 | -0.0190 | 0.0850 |
| 1 | n25600_spre | scale-preload | 27.7122 | +0.0520 | +0.1879 | +1.6425 | +0.0102 | 0.0335 |
| 1 | n25600_look | activation-lookahead | 27.6342 | -0.0636 | -0.2297 | +1.5863 | +0.0042 | 0.0263 |
| 1 | n25600_wide | whole-line-output-store | 27.4278 | -0.1906 | -0.6897 | +1.3985 | +0.0070 | 0.0602 |
| 1 | specialized_guarded_epilogue | specialized-prologue | 26.1837 | -1.2570 | -4.5830 | +0.1215 | +0.0005 | 0.0945 |
| 1 | native_xcc8 | {"WorkGroupMappingXCC": 8} | 26.1252 | -0.0600 | -0.2292 | +0.0630 | +0.0095 | 0.0510 |
| 1 | plain_output_store | {"NonTemporalD": 0} | 25.9920 | -0.1210 | -0.4631 | -0.0703 | -0.0087 | 0.0383 |
| 1 | add_copy | copy-issue-order | 25.7810 | -0.2088 | -0.8032 | -0.2870 | +0.0037 | 0.0368 |
| 1 | add_loadspread | load-spread | 25.3442 | -0.4368 | -1.6941 | -0.7235 | -0.0055 | 0.0232 |
| 1 | term_trim | epilogue-trim | 25.3415 | -0.0155 | -0.0612 | -0.7390 | -0.0010 | 0.0308 |
| 0 | n25600_tuned | {"MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 4, 1], "DepthU": 256, "PrefetchGlobalRead": 2} | 30.6248 | -7.7276 | -20.1505 | +4.5465 | -0.0440 | 0.0435 |
| 0 | n25600_ring3 | lds-ring | 30.1057 | -0.5208 | -1.7004 | +4.0233 | -0.0182 | 0.0693 |
| 0 | n25600_pre | AIHPBLAS-5998-preshuffle | 29.7177 | -0.3880 | -1.2888 | +3.6290 | +0.0150 | 0.0520 |
| 0 | lds_k_loop_unroll4 | k-loop-unroll4 | 29.6227 | -0.0950 | -0.3196 | +3.5198 | +0.0019 | 0.0542 |
| 0 | dtv_only | preshuffle-to-registers | 29.3677 | -0.2665 | -0.8996 | +3.2531 | -0.0200 | 0.0679 |
| 0 | n25600_dtv3 | prefetch-lookahead | 29.4157 | +0.0495 | +0.1685 | +3.3350 | +0.0225 | 0.0641 |
| 0 | n25600_cs | AIHPBLAS-5999-compact-scales | 28.6502 | -0.7670 | -2.6074 | +2.5775 | +0.0050 | 0.0685 |
| 0 | n25600_dec | decoupled-weight-waits | 28.6530 | +0.0045 | +0.0157 | +2.5820 | +0.0172 | 0.0297 |
| 0 | n25600_early | prologue-trim | 27.8268 | -0.8263 | -2.8836 | +1.7975 | -0.0090 | 0.1057 |
| 0 | n25600_spre | scale-preload | 27.8797 | +0.0530 | +0.1904 | +1.8505 | +0.0025 | 0.0208 |
| 0 | n25600_look | activation-lookahead | 27.6920 | -0.1716 | -0.6153 | +1.6628 | +0.0023 | 0.0337 |
| 0 | n25600_wide | whole-line-output-store | 27.6193 | -0.0654 | -0.2363 | +1.5900 | -0.0175 | 0.0200 |
| 0 | specialized_guarded_epilogue | specialized-prologue | 26.1897 | -1.4470 | -5.2392 | +0.1275 | -0.0015 | 0.1196 |
| 0 | native_xcc8 | {"WorkGroupMappingXCC": 8} | 26.0922 | -0.1035 | -0.3953 | +0.0240 | -0.0015 | 0.0597 |
| 0 | plain_output_store | {"NonTemporalD": 0} | 26.0052 | -0.0850 | -0.3258 | -0.0570 | +0.0167 | 0.0215 |
| 0 | add_copy | copy-issue-order | 25.8477 | -0.1595 | -0.6133 | -0.2445 | +0.0015 | 0.0455 |
| 0 | add_loadspread | load-spread | 25.3697 | -0.4739 | -1.8336 | -0.7185 | +0.0040 | 0.0200 |
| 0 | term_trim | epilogue-trim | 25.3262 | -0.0176 | -0.0692 | -0.7360 | +0.0079 | 0.0471 |
