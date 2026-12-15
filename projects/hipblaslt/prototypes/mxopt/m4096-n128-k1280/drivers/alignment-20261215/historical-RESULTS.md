# Develop MXFP8 case study: m4096-n128-k1280

All 40 row/modes use develop-generated kernels and the unchanged code candidate `ac7625164ced8ea56839ad20a742314c04d36c7c`. Row order, opt names, params and prerequisite annotations match mxopt-v10. The default is plain AITER hipb_mm using develop9e4 CI49362767512 at /opt/rocm. Existing three-order paired measurements are used unchanged; no new GPU run was needed.

Descriptor M/N/K = 4096/128/1280; PyTorch X[N,K] @ W[M,K].T. Physical GPU4, 80 rotating slots, at least400MiB input rotation; standard windows. FlyDSL 4.8848µs and develop default 9.6534µs. Independent stock develop tuned controls are 6.3503/6.7907µs in PLSIN1/0. All rows pass strict FP32,20 determinism repeats,300 stress launches, wrong-scale negative and head/tail guards.

results.json follows GENCONTRACT, with rows for PLSIN1 and complete rows_by_plsin for both modes. All kernel links retain the literal {TAG} placeholder. Source SHA256 values match the measured variants; per-order samples, gates, full validation, configs, default metadata/disassembly, hazards and prefix proofs are under drivers/. The develop source changes relative to branch are intentional; all-off output and code-prefix checks remain identical.

| PLSIN | Row | Opt / parameter | Develop µs | Paired Δ previous µs | Δ previous % | Paired Δ FlyDSL µs | Paired Δ branch µs | Noise µs |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | tuned | null | 6.3549 | -3.2997 | -34.1814 | +1.4697 | +0.0024 | 0.0200 |
| 1 | base | {"MIWaveTile": [1, 4], "MIWaveGroup": [2, 1]} | 6.5074 | +0.1525 | +2.3989 | +1.6222 | +0.0031 | 0.0200 |
| 1 | miarchvgpr_generated | {"MIArchVgpr": true} | 6.5050 | -0.0014 | -0.0211 | +1.6197 | +0.0020 | 0.0200 |
| 1 | specialized_generated | specialized-prologue | 6.3950 | -0.1100 | -1.6904 | +1.5141 | -0.0007 | 0.0200 |
| 1 | unroll_generated | k-loop-unroll4 | 6.3883 | -0.0123 | -0.1920 | +1.5035 | -0.0156 | 0.0200 |
| 1 | ring_step | lds-ring | 5.8949 | -0.4937 | -7.7278 | +1.0101 | -0.0079 | 0.0200 |
| 1 | kernarg_loads | kernarg-preload-loads | 5.5241 | -0.3708 | -6.2896 | +0.6393 | +0.0101 | 0.0200 |
| 1 | compact | AIHPBLAS-5999-compact-scales | 5.4978 | -0.0246 | -0.4457 | +0.6127 | -0.0008 | 0.0200 |
| 1 | scales | scale-preload | 5.4800 | -0.0181 | -0.3288 | +0.5952 | -0.0010 | 0.0200 |
| 1 | preshuffle_lds | AIHPBLAS-5998-preshuffle | 5.2395 | -0.2425 | -4.4245 | +0.3547 | -0.0006 | 0.0200 |
| 1 | no_entry_register_weights | preshuffle-to-registers | 4.6104 | -0.6274 | -11.9748 | -0.2704 | +0.0012 | 0.0200 |
| 1 | store_hint | {"NonTemporalD": 0} | 4.5570 | -0.0530 | -1.1501 | -0.3278 | +0.0003 | 0.0200 |
| 1 | no_entry_activation | activation-lookahead | 4.4670 | -0.0893 | -1.9591 | -0.4182 | +0.0021 | 0.0200 |
| 1 | mfma_interleave | mfma-lds-interleave | 4.4668 | -0.0031 | -0.0685 | -0.4184 | +0.0002 | 0.0200 |
| 1 | aligned_scale_hoist | aligned-scale-reads | 4.4467 | -0.0175 | -0.3929 | -0.4385 | -0.0008 | 0.0200 |
| 1 | specialized_epilogue | specialized-epilogue | 4.3182 | -0.1306 | -2.9366 | -0.5671 | +0.0010 | 0.0200 |
| 1 | entry_fill | entry-fill | 4.3008 | -0.0169 | -0.3906 | -0.5844 | -0.0001 | 0.0200 |
| 1 | weight_window | prefetch-lookahead | 4.0916 | -0.2092 | -4.8642 | -0.7936 | -0.0004 | 0.0200 |
| 1 | epilogue_trim_final | epilogue-trim | 4.0557 | -0.0373 | -0.9110 | -0.8279 | +0.0014 | 0.0200 |
| 1 | wide_store | wide-output-store | 3.9716 | -0.0826 | -2.0365 | -0.9103 | -0.0000 | 0.0200 |
| 0 | tuned | null | 6.7968 | -2.8628 | -29.6554 | +1.9115 | +0.0007 | 0.0200 |
| 0 | base | {"MIWaveTile": [1, 4], "MIWaveGroup": [2, 1]} | 6.9430 | +0.1523 | +2.2408 | +2.0578 | -0.0158 | 0.0200 |
| 0 | miarchvgpr_generated | {"MIArchVgpr": true} | 6.9274 | -0.0174 | -0.2508 | +2.0422 | -0.0223 | 0.0200 |
| 0 | specialized_generated | specialized-prologue | 6.9492 | +0.0182 | +0.2627 | +2.0675 | -0.0234 | 0.0279 |
| 0 | unroll_generated | k-loop-unroll4 | 6.9636 | +0.0144 | +0.2067 | +2.0828 | -0.0177 | 0.0234 |
| 0 | ring_step | lds-ring | 6.4658 | -0.4955 | -7.1150 | +1.5806 | -0.0151 | 0.0200 |
| 0 | kernarg_loads | kernarg-preload-loads | 6.1311 | -0.3335 | -5.1585 | +1.2463 | -0.0279 | 0.0200 |
| 0 | compact | AIHPBLAS-5999-compact-scales | 6.1001 | -0.0312 | -0.5083 | +1.2153 | -0.0427 | 0.0200 |
| 0 | scales | scale-preload | 6.0845 | -0.0151 | -0.2474 | +1.1997 | -0.0024 | 0.0200 |
| 0 | preshuffle_lds | AIHPBLAS-5998-preshuffle | 5.8538 | -0.2337 | -3.8410 | +0.9690 | -0.0253 | 0.0200 |
| 0 | no_entry_register_weights | preshuffle-to-registers | 5.2470 | -0.6034 | -10.3072 | +0.3618 | -0.0409 | 0.0200 |
| 0 | store_hint | {"NonTemporalD": 0} | 5.2007 | -0.0462 | -0.8807 | +0.3155 | -0.0031 | 0.0200 |
| 0 | no_entry_activation | activation-lookahead | 5.0952 | -0.1058 | -2.0349 | +0.2100 | -0.0057 | 0.0200 |
| 0 | mfma_interleave | mfma-lds-interleave | 5.0886 | -0.0048 | -0.0945 | +0.2037 | -0.0055 | 0.0200 |
| 0 | aligned_scale_hoist | aligned-scale-reads | 5.0759 | -0.0149 | -0.2929 | +0.1906 | +0.0004 | 0.0200 |
| 0 | specialized_epilogue | specialized-epilogue | 4.9940 | -0.0819 | -1.6135 | +0.1087 | +0.0028 | 0.0200 |
| 0 | entry_fill | entry-fill | 4.9630 | -0.0273 | -0.5459 | +0.0782 | +0.0006 | 0.0200 |
| 0 | weight_window | prefetch-lookahead | 4.7476 | -0.2151 | -4.3333 | -0.1369 | -0.0062 | 0.0200 |
| 0 | epilogue_trim_final | epilogue-trim | 4.7527 | +0.0052 | +0.1090 | -0.1317 | -0.0062 | 0.0200 |
| 0 | wide_store | wide-output-store | 4.7472 | -0.0046 | -0.0976 | -0.1336 | -0.0061 | 0.0200 |
