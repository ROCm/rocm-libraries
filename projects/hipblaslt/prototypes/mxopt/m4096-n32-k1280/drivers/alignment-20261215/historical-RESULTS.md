# Develop MXFP8 case study: m4096-n32-k1280

All 40 row/modes use develop-generated kernels and the unchanged code candidate `ac7625164ced8ea56839ad20a742314c04d36c7c`. Row order, opt names, params and prerequisite annotations match mxopt-v10. The default is plain AITER hipb_mm using develop9e4 CI49362767512 at /opt/rocm. Existing three-order paired measurements are used unchanged; no new GPU run was needed.

Descriptor M/N/K = 4096/32/1280; PyTorch X[N,K] @ W[M,K].T. Physical GPU4, 80 rotating slots, at least400MiB input rotation; standard windows. FlyDSL 3.5085µs and develop default 8.5901µs. Independent stock develop tuned controls are 5.9750/6.3225µs in PLSIN1/0. All rows pass strict FP32,20 determinism repeats,300 stress launches, wrong-scale negative and head/tail guards.

results.json follows GENCONTRACT, with rows for PLSIN1 and complete rows_by_plsin for both modes. All kernel links retain the literal {TAG} placeholder. Source SHA256 values match the measured variants; per-order samples, gates, full validation, configs, default metadata/disassembly, hazards and prefix proofs are under drivers/. The develop source changes relative to branch are intentional; all-off output and code-prefix checks remain identical.

| PLSIN | Row | Opt / parameter | Develop µs | Paired Δ previous µs | Δ previous % | Paired Δ FlyDSL µs | Paired Δ branch µs | Noise µs |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | tuned | null | 5.9709 | -2.6207 | -30.5089 | +2.4606 | -0.0080 | 0.0200 |
| 1 | miarchvgpr_generated | {"MIArchVgpr": true} | 5.9699 | +0.0040 | +0.0674 | +2.4646 | -0.0095 | 0.0200 |
| 1 | specialized_generated | specialized-prologue | 5.4250 | -0.5449 | -9.1269 | +1.9165 | +0.0091 | 0.0200 |
| 1 | unroll_generated | k-loop-unroll4 | 5.4016 | -0.0222 | -0.4094 | +1.8931 | +0.0166 | 0.0200 |
| 1 | ring_step | lds-ring | 4.6460 | -0.7609 | -14.0864 | +1.1376 | +0.0023 | 0.0200 |
| 1 | kernarg_loads | kernarg-preload-loads | 4.2183 | -0.4245 | -9.1363 | +0.7099 | +0.0014 | 0.0200 |
| 1 | compact | AIHPBLAS-5999-compact-scales | 4.2236 | +0.0020 | +0.0483 | +0.7191 | -0.0042 | 0.0200 |
| 1 | scales | scale-preload | 4.1825 | -0.0412 | -0.9753 | +0.6779 | -0.0008 | 0.0200 |
| 1 | no_entry_activation | activation-lookahead | 3.9994 | -0.1847 | -4.4164 | +0.4948 | +0.0000 | 0.0200 |
| 1 | no_entry_allcu | {"MIWaveGroup": [1, 1]} | 4.1039 | +0.1045 | +2.6136 | +0.5957 | +0.0022 | 0.0200 |
| 1 | onewave_store_hint | {"NonTemporalD": 0} | 3.9198 | -0.1824 | -4.4444 | +0.4120 | +0.0033 | 0.0200 |
| 1 | preshuffle_lds | AIHPBLAS-5998-preshuffle | 3.9884 | +0.0686 | +1.7502 | +0.4811 | +0.0005 | 0.0200 |
| 1 | no_entry_register_weights | preshuffle-to-registers | 3.6169 | -0.3719 | -9.3236 | +0.1084 | +0.0041 | 0.0200 |
| 1 | mfma_interleave | mfma-lds-interleave | 3.5990 | -0.0175 | -0.4838 | +0.0918 | +0.0002 | 0.0200 |
| 1 | cross_prefetch | cross-tile-lds-prefetch | 3.6080 | +0.0090 | +0.2500 | +0.1001 | +0.0014 | 0.0200 |
| 1 | aligned_scale_hoist | aligned-scale-reads | 3.5947 | -0.0116 | -0.3218 | +0.0898 | -0.0004 | 0.0200 |
| 1 | specialized_epilogue | specialized-epilogue | 3.4581 | -0.1399 | -3.8922 | -0.0504 | +0.0001 | 0.0200 |
| 1 | entry_fill | entry-fill | 3.6363 | +0.1782 | +5.1521 | +0.1278 | -0.0061 | 0.0200 |
| 1 | weight_window | prefetch-lookahead | 3.1305 | -0.5059 | -13.9127 | -0.3781 | +0.0012 | 0.0200 |
| 1 | epilogue_trim_final | epilogue-trim | 3.1137 | -0.0166 | -0.5307 | -0.3942 | -0.0008 | 0.0200 |
| 0 | tuned | null | 6.3238 | -2.2679 | -26.4012 | +2.8142 | +0.0150 | 0.0200 |
| 0 | miarchvgpr_generated | {"MIArchVgpr": true} | 6.3144 | -0.0106 | -0.1680 | +2.8059 | -0.0013 | 0.0200 |
| 0 | specialized_generated | specialized-prologue | 5.8942 | -0.4146 | -6.5652 | +2.3897 | +0.0080 | 0.0214 |
| 0 | unroll_generated | k-loop-unroll4 | 5.8841 | -0.0083 | -0.1400 | +2.3796 | +0.0020 | 0.0200 |
| 0 | ring_step | lds-ring | 5.1170 | -0.7671 | -13.0362 | +1.6073 | +0.0139 | 0.0316 |
| 0 | kernarg_loads | kernarg-preload-loads | 4.7542 | -0.3616 | -7.0659 | +1.2457 | +0.0159 | 0.0218 |
| 0 | compact | AIHPBLAS-5999-compact-scales | 4.7460 | -0.0045 | -0.0951 | +1.2369 | +0.0087 | 0.0200 |
| 0 | scales | scale-preload | 4.7120 | -0.0325 | -0.6849 | +1.2075 | +0.0104 | 0.0200 |
| 0 | no_entry_activation | activation-lookahead | 4.5050 | -0.2070 | -4.3940 | +0.9979 | +0.0052 | 0.0200 |
| 0 | no_entry_allcu | {"MIWaveGroup": [1, 1]} | 4.6123 | +0.1043 | +2.3146 | +1.1009 | -0.0017 | 0.0200 |
| 0 | onewave_store_hint | {"NonTemporalD": 0} | 4.4260 | -0.1867 | -4.0474 | +0.9175 | -0.0028 | 0.0200 |
| 0 | preshuffle_lds | AIHPBLAS-5998-preshuffle | 4.5245 | +0.0986 | +2.2266 | +1.0161 | -0.0040 | 0.0200 |
| 0 | no_entry_register_weights | preshuffle-to-registers | 4.1474 | -0.3756 | -8.3015 | +0.6420 | +0.0038 | 0.0200 |
| 0 | mfma_interleave | mfma-lds-interleave | 4.1292 | -0.0182 | -0.4394 | +0.6235 | +0.0029 | 0.0200 |
| 0 | cross_prefetch | cross-tile-lds-prefetch | 4.1079 | -0.0197 | -0.4759 | +0.6020 | +0.0013 | 0.0200 |
| 0 | aligned_scale_hoist | aligned-scale-reads | 4.1007 | -0.0100 | -0.2431 | +0.5907 | +0.0017 | 0.0200 |
| 0 | specialized_epilogue | specialized-epilogue | 4.0027 | -0.0982 | -2.3941 | +0.4926 | -0.0005 | 0.0200 |
| 0 | entry_fill | entry-fill | 4.1741 | +0.1739 | +4.3455 | +0.6696 | +0.0015 | 0.0200 |
| 0 | weight_window | prefetch-lookahead | 3.6616 | -0.5124 | -12.2768 | +0.1521 | +0.0026 | 0.0200 |
| 0 | epilogue_trim_final | epilogue-trim | 3.6688 | +0.0060 | +0.1632 | +0.1573 | +0.0016 | 0.0200 |
