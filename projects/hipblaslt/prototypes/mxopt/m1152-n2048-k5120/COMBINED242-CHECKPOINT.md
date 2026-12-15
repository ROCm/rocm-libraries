# Complete DEVELOP paired chain

Source43a7e3d16b001c6274ca765496dd697e419e482f; mxopt-v13/develop9e4b647c6c8; handcf889a9b. Descriptor M=1152, N=2048, K=5120. Three gated sustained orders, 26 rotated slots, physicalGPU4. Final 19.138741 µs; paired hand gap +0.384771 µs. Absolute hand median 18.729121 µs; differences are medians of paired differences, so subtracting separate medians need not reproduce the paired gap.

| Row | Mechanism | Generated µs | Paired step µs | Hand step µs | Hand | Hand µs | Paired hand gap µs |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| 0 tuned | existing parameters | 26.455219 | -0.560546 | — | n2048b-original-chain_base | 26.843397 | -0.388178 |
| 1 preshuffle | AIHPBLAS-5998-preshuffle | 29.822142 | +3.386896 | +3.263842 | preshuffle_lds | 30.107248 | -0.295502 |
| 2 registers | preshuffle-to-registers | 24.484195 | -5.357921 | -4.318437 | n2048b-original-chain_Pdtv | 25.769981 | -1.291861 |
| 3 wide | wide-output-store | 24.553454 | +0.069259 | -0.183548 | n2048b-original-chain_Px4 | 25.582890 | -1.017780 |
| 4 whole_line | whole-line-output-store | 24.728267 | +0.175542 | -0.155002 | n2048b-final1_ds | 25.427888 | -0.712425 |
| 5 decoupled | decoupled-weight-waits | 30.692571 | +5.966418 | +3.637775 | decoupled_barriers | 29.059696 | +1.629392 |
| 6 lookahead | prefetch-lookahead | 25.353964 | -5.335125 | -6.423107 | n2048b-final1_e2t | 22.636590 | +2.699256 |
| 7 scale_preload | scale-preload | 24.211798 | -1.109472 | -0.626155 | n2048b-final1_e2d | 22.010435 | +2.213140 |
| 8 ring_barrier | ring-barrier-removal | 23.011025 | -1.205744 | +0.008110 | n2048b-final1_e2d | 22.018544 | +0.987510 |
| 9 specialized | specialized-prologue | 22.927399 | -0.078656 | -1.146783 | n2048b-final1_e3ws | 20.871762 | +2.058474 |
| 10 early_weights | early-weight-loads | 21.972006 | -0.955584 | +0.011820 | n2048b-final1_e3ws | 20.883582 | +1.088424 |
| 11 prologue_trim | prologue-trim | 21.334227 | -0.628699 | +0.004872 | n2048b-final1_e3ws | 20.888454 | +0.457503 |
| 12 ring | lds-ring | 21.921011 | +0.575159 | -0.208273 | rotgap-timex1-chain-n2048_b2 | 20.691829 | +1.252512 |
| 13 activation_ahead | activation-lookahead | 21.269457 | -0.672854 | +0.013511 | rotgap-timex1-chain-n2048_b2 | 20.677894 | +0.590775 |
| 14 wide_copies | wide-row-activation-copies | 20.985502 | -0.276619 | -0.586777 | widerow-JN-fwd_w1_fixed | 20.070606 | +0.910930 |
| 15 copy_order | copy-issue-order | 20.933223 | -0.043461 | -0.113813 | widerow-JN-fwd_w1f_fixed | 19.951289 | +0.963666 |
| 16 compact | AIHPBLAS-5999-compact-scales | 20.919223 | -0.014000 | -0.209271 | widerow-JN-fwd_w1fc_fixed | 19.774516 | +1.153295 |
| 17 store_hint | existing parameters | 20.144683 | -0.745590 | -0.502228 | nt2048-r1-2048_5120_1152_nt_fixed | 19.272288 | +0.902817 |
| 18 spread_ahead | load-spread | 20.095213 | -0.059616 | -0.039675 | final_load_spread_fixed | 19.228126 | +0.867087 |
| 19 custom_store | custom-store-epilogue | 19.676247 | -0.419465 | -0.199156 | lean_reload_aligned | 19.028971 | +0.637046 |
| 20 direct_entry | direct-epilogue-entry | 19.502669 | -0.155770 | -0.139884 | direct_entry_aligned | 18.891167 | +0.620352 |
| 21 trim | epilogue-trim | 19.444859 | -0.060394 | -0.064190 | direct_entry_trim_aligned | 18.828010 | +0.624148 |
| 22 acc_zero | accumulator-zero-init | 19.437593 | +0.006024 | -0.005002 | direct_entry_trim_aligned | 18.827067 | +0.641851 |
| 23 byte_scales | byte-scale-reads | 19.246781 | -0.200813 | -0.064854 | direct_entry_trim_byte | 18.732661 | +0.514120 |
| 24 cross_tile | cross-tile-lds-prefetch | 19.138741 | -0.129117 | -0.003540 | direct_entry_trim_byte | 18.729121 | +0.384771 |

Default 26.981526 µs; FlyDSL 22.147704 µs; paired final − FlyDSL -3.024275 µs. Identical-copy maximum difference 0.011702 µs. All79 callables pass validation and launch-count checks. Full records: drivers/evidence/remote-results/combined242*.json and validation/combined242*.json. Attribution: REVIEW3-RESPONSE.md.
