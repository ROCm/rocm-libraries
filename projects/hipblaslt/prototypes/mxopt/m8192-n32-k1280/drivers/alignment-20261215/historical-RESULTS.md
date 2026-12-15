# Develop MXFP8 case study: m8192-n32-k1280

All 36 row/modes use develop-generated kernels and the unchanged code candidate `ac7625164ced8ea56839ad20a742314c04d36c7c`. Row order, opt names, params and prerequisite annotations match mxopt-v10. The default is plain AITER hipb_mm using develop9e4 CI49362767512 at /opt/rocm. Existing three-order paired measurements are used unchanged; no new GPU run was needed.

Descriptor M/N/K = 8192/32/1280; PyTorch X[N,K] @ W[M,K].T. Physical GPU5, 40 rotating slots, at least400MiB input rotation; standard windows. FlyDSL 4.1550µs and develop default 8.6574µs. Independent stock develop tuned controls are 6.1656/6.5333µs in PLSIN1/0. All rows pass strict FP32,20 determinism repeats,300 stress launches, wrong-scale negative and head/tail guards.

results.json follows GENCONTRACT, with rows for PLSIN1 and complete rows_by_plsin for both modes. All kernel links retain the literal {TAG} placeholder. Source SHA256 values match the measured variants; per-order samples, gates, full validation, configs, default metadata/disassembly, hazards and prefix proofs are under drivers/. The develop source changes relative to branch are intentional; all-off output and code-prefix checks remain identical.

| PLSIN | Row | Opt / parameter | Develop µs | Paired Δ previous µs | Δ previous % | Paired Δ FlyDSL µs | Paired Δ branch µs | Noise µs |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | tuned | null | 6.1899 | -2.4734 | -28.5701 | +2.0276 | +0.0214 | 0.1112 |
| 1 | miarchvgpr_generated | {"MIArchVgpr": true} | 6.2043 | +0.0144 | +0.2318 | +2.0462 | -0.0001 | 0.1532 |
| 1 | specialized_generated | specialized-prologue | 5.6518 | -0.5728 | -9.2324 | +1.4968 | +0.0262 | 0.0855 |
| 1 | unroll_generated | k-loop-unroll4 | 5.5612 | -0.0985 | -1.7421 | +1.4099 | -0.0235 | 0.1667 |
| 1 | ring_step | lds-ring | 4.9834 | -0.5720 | -10.2851 | +0.8322 | -0.0090 | 0.0700 |
| 1 | kernarg_loads | kernarg-preload-loads | 4.7537 | -0.2297 | -4.6093 | +0.6025 | -0.0018 | 0.0577 |
| 1 | compact | AIHPBLAS-5999-compact-scales | 4.7649 | +0.0121 | +0.2535 | +0.6099 | +0.0033 | 0.0200 |
| 1 | scales | scale-preload | 4.7518 | -0.0131 | -0.2744 | +0.5968 | -0.0010 | 0.0200 |
| 1 | preshuffle_lds | AIHPBLAS-5998-preshuffle | 4.9492 | +0.1985 | +4.1774 | +0.7968 | -0.0010 | 0.0200 |
| 1 | no_entry_register_weights | preshuffle-to-registers | 4.4226 | -0.5266 | -10.6407 | +0.2660 | +0.0003 | 0.0200 |
| 1 | no_entry_activation | activation-lookahead | 4.3701 | -0.0525 | -1.1865 | +0.2146 | -0.0021 | 0.0200 |
| 1 | mfma_interleave | mfma-lds-interleave | 4.3602 | -0.0099 | -0.2265 | +0.2034 | +0.0024 | 0.0200 |
| 1 | cross_prefetch | cross-tile-lds-prefetch | 4.3720 | +0.0149 | +0.3423 | +0.2170 | +0.0008 | 0.0200 |
| 1 | aligned_scale_hoist | aligned-scale-reads | 4.3482 | -0.0271 | -0.6204 | +0.1969 | +0.0025 | 0.0200 |
| 1 | specialized_epilogue | specialized-epilogue | 4.1890 | -0.1592 | -3.6619 | +0.0377 | -0.0005 | 0.0200 |
| 1 | entry_fill | entry-fill | 4.3175 | +0.1334 | +3.1840 | +0.1625 | -0.0014 | 0.0202 |
| 1 | weight_window | prefetch-lookahead | 3.8941 | -0.4227 | -9.7899 | -0.2609 | -0.0034 | 0.0200 |
| 1 | epilogue_trim_final | epilogue-trim | 3.8714 | -0.0290 | -0.7434 | -0.2830 | +0.0005 | 0.0200 |
| 0 | tuned | null | 6.5137 | -2.1420 | -24.7420 | +2.3531 | -0.0390 | 0.0946 |
| 0 | miarchvgpr_generated | {"MIArchVgpr": true} | 6.4956 | -0.0088 | -0.1347 | +2.3443 | -0.0000 | 0.1025 |
| 0 | specialized_generated | specialized-prologue | 6.0852 | -0.4104 | -6.3174 | +1.9340 | -0.0019 | 0.1289 |
| 0 | unroll_generated | k-loop-unroll4 | 6.0826 | -0.0188 | -0.3085 | +1.9203 | +0.0202 | 0.1133 |
| 0 | ring_step | lds-ring | 5.4915 | -0.5961 | -9.7997 | +1.3365 | +0.0215 | 0.0522 |
| 0 | kernarg_loads | kernarg-preload-loads | 5.2878 | -0.1992 | -3.6265 | +1.1366 | +0.0119 | 0.0200 |
| 0 | compact | AIHPBLAS-5999-compact-scales | 5.2783 | -0.0122 | -0.2312 | +1.1233 | +0.0063 | 0.0200 |
| 0 | scales | scale-preload | 5.2666 | -0.0125 | -0.2373 | +1.1116 | +0.0089 | 0.0200 |
| 0 | preshuffle_lds | AIHPBLAS-5998-preshuffle | 5.4763 | +0.2116 | +4.0178 | +1.3213 | +0.0063 | 0.0200 |
| 0 | no_entry_register_weights | preshuffle-to-registers | 4.9374 | -0.5395 | -9.8508 | +0.7819 | +0.0053 | 0.0200 |
| 0 | no_entry_activation | activation-lookahead | 4.8886 | -0.0488 | -0.9889 | +0.7316 | +0.0065 | 0.0200 |
| 0 | mfma_interleave | mfma-lds-interleave | 4.8716 | -0.0150 | -0.3063 | +0.7166 | +0.0065 | 0.0200 |
| 0 | cross_prefetch | cross-tile-lds-prefetch | 4.8642 | -0.0146 | -0.2997 | +0.7092 | +0.0034 | 0.0200 |
| 0 | aligned_scale_hoist | aligned-scale-reads | 4.8314 | -0.0261 | -0.5360 | +0.6801 | -0.0041 | 0.0200 |
| 0 | specialized_epilogue | specialized-epilogue | 4.7425 | -0.0891 | -1.8437 | +0.5875 | +0.0028 | 0.0200 |
| 0 | entry_fill | entry-fill | 4.8783 | +0.1361 | +2.8698 | +0.7233 | -0.0143 | 0.0200 |
| 0 | weight_window | prefetch-lookahead | 4.4353 | -0.4464 | -9.1498 | +0.2841 | +0.0030 | 0.0200 |
| 0 | epilogue_trim_final | epilogue-trim | 4.4340 | +0.0013 | +0.0299 | +0.2789 | +0.0018 | 0.0200 |
