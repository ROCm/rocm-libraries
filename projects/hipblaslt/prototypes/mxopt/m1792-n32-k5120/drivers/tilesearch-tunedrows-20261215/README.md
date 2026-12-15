Dimensions are hipBLASLt descriptor M/N/K; PyTorch computes Y[N,M] = X[N,K] @ W[M,K].T. The default and every chain row from base onward retain their mxopt-v16 measurements and source bytes. Only the tuned source and its measurements change. Tuned timings and paired comparisons come from the tilesearch m13-29 paired run for 1792_32_5120 on physical GPU6.


The raw three-order tile-search timings contain their own default and FlyDSL controls. The chain table deliberately retains its v16 default and chain measurements. Historical data is preserved in historical-v16-results.json.gz. PLSIN0 validation is available, but its new tuned timing is not measured.

One earlier tile-search timing-wrapper source snapshot (SHA256 c02c7b065749beff4a2d6eaa0f250b18d126a7fa062d9bb06b9d8d596fc796e6) is unavailable, as documented by tile search. Its raw samples, checks, gates, and recorded source hash survive; exact reproduction of that wrapper is limited. All kernel source bytes and generator identity checks pass. See harness-source-inventory.json.
