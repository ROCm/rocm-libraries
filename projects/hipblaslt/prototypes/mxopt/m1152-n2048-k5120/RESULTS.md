# m1152-n2048-k5120: stock tuned configuration and accepted chain

Dimensions are hipBLASLt descriptor M/N/K; PyTorch computes Y[N,M] = X[N,K] @ W[M,K].T. Default and tuned use the fresh basereq m13-29 paired run on physical GPU2. Chain base and every subsequent kernel, per-order median and paired comparison retain their original accepted chain run; only the base-to-tuned cross-run median comparison is recomputed.

Tuned stock configuration: MT128x96, MIWaveTile2x6, MIWaveGroup4x1, DU128, PGR2, StreamK/grid198; fastest validated stock re-search configuration, with uniform summation enabled and native kernel info1=8196.

The old tile-search winner used MT128x96 and omitted the shipped default’s MT96x128 geometry. It also used kernel info1=0 and uniform summation disabled; the native default capture uses info1=8196 and uniform summation enabled (MagicShiftItersPerTile=536870917). UniformSummationOrder changes launch fields without changing the emitted assembly. The re-search includes MT96x128 with four wave decompositions, DU128/256/512, PGR1/2, grids192/198/128/256, the old winner and the shipped activation settings. All successful sources regenerate byte-identically with clean stock develop 9e4b647c6c8197473d3f0ebf4e3ffae66becb370 in both PLSIN modes.

| Row | PLSIN1 µs | Δ previous µs | Comparison source |
|---|---:|---:|---|
| default | 26.843290 | — | basereq paired run |
| tuned | 26.431716 | -0.414380 | basereq paired versus fresh default |
| chain_base | 26.455219 | +0.023503 | cross-run median difference versus tuned |
| preshuffle | 29.822142 | +3.386896 | original accepted chain paired comparison |
| registers | 24.484195 | -5.357921 | original accepted chain paired comparison |
| wide | 24.553454 | +0.069259 | original accepted chain paired comparison |
| whole_line | 24.728267 | +0.175542 | original accepted chain paired comparison |
| decoupled | 30.692571 | +5.966418 | original accepted chain paired comparison |
| lookahead | 25.353964 | -5.335125 | original accepted chain paired comparison |
| scale_preload | 24.211798 | -1.109472 | original accepted chain paired comparison |
| ring_barrier | 23.011025 | -1.205744 | original accepted chain paired comparison |
| specialized | 22.927399 | -0.078656 | original accepted chain paired comparison |
| early_weights | 21.972006 | -0.955584 | original accepted chain paired comparison |
| prologue_trim | 21.334227 | -0.628699 | original accepted chain paired comparison |
| ring | 21.921011 | +0.575159 | original accepted chain paired comparison |
| activation_ahead | 21.269457 | -0.672854 | original accepted chain paired comparison |
| wide_copies | 20.985502 | -0.276619 | original accepted chain paired comparison |
| copy_order | 20.933223 | -0.043461 | original accepted chain paired comparison |
| compact | 20.919223 | -0.014000 | original accepted chain paired comparison |
| store_hint | 20.144683 | -0.745590 | original accepted chain paired comparison |
| spread_ahead | 20.095213 | -0.059616 | original accepted chain paired comparison |
| custom_store | 19.676247 | -0.419465 | original accepted chain paired comparison |
| direct_entry | 19.502669 | -0.155770 | original accepted chain paired comparison |
| trim | 19.444859 | -0.060394 | original accepted chain paired comparison |
| acc_zero | 19.437593 | +0.006024 | original accepted chain paired comparison |
| byte_scales | 19.246781 | -0.200813 | original accepted chain paired comparison |
| cross_tile | 19.138741 | -0.129117 | original accepted chain paired comparison |

The fresh tuned/default paired Δ is -0.414380 µs; tuned/FlyDSL paired Δ is +4.410746 µs. The chain-run FlyDSL remains 22.147704 µs and the chain’s final paired Δ remains -3.024275 µs. These two comparison sets retain their own controls.

Validation: 3 accepted rotated paired orders, standard timer, 63 distinct-address input slots, 20-repeat determinism, 300 stress launches, strict FP32 on every slot, wrong-scale negative controls and head/tail guards in both PLSIN modes. Maximum board power 1248.0 W; duplicate-copy noise 0.114839 µs. Static source scans and their findings are retained. PLSIN0 is validated without a new timing claim.

The selected tuned stock launch is measured independently in each paired process alongside the native default. The generated shipped-default comparator has the same instruction prefix and descriptor as the installed library kernel, apart from 132 zero padding bytes. The selected MT128x96 kernel is distinct from that MT96x128 default.

Exact configurations, generation ledgers, screened and paired raw data, validation, gates, scanner results, current harness sources and source identity are in [drivers/basereq](drivers/basereq). The previous comparator data is preserved in historical-comparators.json.gz. No generator change or accepted downstream kernel change is made.

The selected stock kernel retains the previous MT128x96/grid198 assembly byte-for-byte in both modes. The performance correction is its launch: kernel info1 changes from 0 to 8196 and uniform summation changes from disabled to enabled. The expanded search includes the native default MT96x128 and its exact launch as a comparator, but the corrected MT128x96 launch has the lowest fully validated median in the final paired set. Existing tuned source URLs are reused; no assembly file is added or edited. This finite search establishes the best tested configuration, not a global optimum.

Independent physical-GPU3 confirmation: the same corrected MT128x96/grid198/info1=8196/uniform=true stock launch measures 26.465983 µs versus native default 27.006036 µs, paired Δ -0.512765 µs; paired spread 0.139328 µs and duplicate noise 0.062528 µs. All finalists pass both PLSIN modes and three rotated paired orders, maximum power 1221.0 W. Its timing set has its own buffers and controls and corroborates the GPU2 selection; the integrated row keeps the complete GPU2 timing set. Evidence: drivers/basereq/gpu3-paired-summary.json and gpu3-raw/.

Both private GPU containers are stopped and GPUs2/3 released at 2026-12-15T23:16:28.428383+00:00, with zero activity and no running processes. No remaining GPU work. Cleanup evidence is drivers/basereq/cleanup.json.
