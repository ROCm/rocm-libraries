# AICK-2733 Step-0 summary

Provenance: gfx950, 256 CUs, one process per run on one node, interleaved rotated rounds, every timed launch gated against an fp32 reference (max_abs <= 4e-2, rel_l2 <= 1e-2). Compiler: torch-bundled COMGR, LLVM 22, ROCKE_LLVM_FLAVOR=llvm22, ROCKE_BACKEND=python. Raw records: step0_raw.jsonl, flydsl042_raw.jsonl.

Screened (S=8192, warmup 3, 10 iterations): S0-a: 28 (0 gate failures), S0-b: 71 (0 gate failures), S0-c: 45 (0 gate failures), S0-d: 13 (0 gate failures)
; refused at spec build: 3; statically spilling: 28.

- refused `u2d_transposed32_nw4_mw32_t1xb:P`: PinRefused: pinned spec_id 'gfx950_u2d_transposed32_nw4_mw32_t1xb_llvm' refused the request: attention_gfx950_u2d_transposed32_nw4_mw32_t1xb_llvm: use_k_single_buffer requires block_m <= tile_size (Q must fit in the sing
- refused `u2d_transposed32_nw4_mw32_t4xb:-use_k_single_buffer`: PinRefused: pinned spec_id 'gfx950_u2d_transposed32_nw4_mw32_t4xb_llvm' refused the request: attention_gfx950_u2d_transposed32_nw4_mw32_t4xb_llvm: estimated LDS 196608 B exceeds the gfx950 163840 B LDS budget; codegen wo
- refused `u2d_narrow_nw8_mw16_t2xb:use_softmax_mfma_interleave=1`: PinRefused: pinned spec_id 'gfx950_u2d_narrow_nw8_mw16_t2xb_llvm' refused the request: attention_gfx950_u2d_narrow_nw8_mw16_t2xb_llvm: estimated LDS 165888 B exceeds the gfx950 163840 B LDS budget; codegen would fail

## Finals at S = 8192 (7 rounds, warmup 10, 50 iterations per measurement)

| arm | kind | median TF/s | spread | min ms | max ms | x P | VGPR spill |
|---|---|---:|---:|---:|---:|---:|---:|
| `FlyDSL 0.3.0` | flydsl | 952.9 | 0.014 | 2.299 | 2.331 | 2.19 | - |
| `dense_persist_widedma:waves_per_eu=1` | dense | 939.0 | 0.005 | 2.339 | 2.351 | 2.16 | 0 |
| `dense_persist_widedma:default` | dense | 937.6 | 0.005 | 2.341 | 2.353 | 2.16 | 0 |
| `FlyDSL 0.4.2 (separate process)` | flydsl | 928.4 | 0.012 | 2.359 | 2.387 | 2.14 | - |
| `dense_persist:pv_sched_group_template=False` | dense | 888.2 | 0.004 | 2.473 | 2.483 | 2.04 | 0 |
| `dense_grid/paged:default` | dense | 772.2 | 0.100 | 2.836 | 3.121 | 1.78 | 0 |
| `u2d_transposed32_nw4_mw32_t2xb:kq_lds_pad_halves=16,use_kq_lds_pad=1,use_mask_phase_split=1,use_q_direct_reg=1,use_qblock_reverse=1` | 2d | 709.2 | 0.006 | 3.092 | 3.109 | 1.63 | 0 |
| `u2d_transposed32_nw4_mw32_t1xb:kq_lds_pad_halves=16,use_kq_lds_pad=1,use_mask_phase_split=1,use_q_direct_reg=1,use_qblock_reverse=1` | 2d | 679.4 | 0.002 | 3.232 | 3.239 | 1.56 | n/a |
| `u2d_transposed32_nw4_mw32_t1xb:kq_lds_pad_halves=16,use_kq_lds_pad=1,use_mask_phase_split=1,use_q_direct_reg=1,use_qblock_reverse=1,waves_per_eu=3` | 2d | 677.7 | 0.006 | 3.243 | 3.260 | 1.56 | n/a |
| `u2d_transposed32_nw4_mw32_t2xb:kq_lds_pad_halves=16,use_kq_lds_pad=1,use_mask_phase_split=1,use_q_direct_reg=1` | 2d | 672.3 | 0.008 | 3.261 | 3.286 | 1.55 | 0 |
| `u2d_transposed32_nw4_mw32_t2xb:kq_lds_pad_halves=16,use_kq_lds_pad=1,use_q_direct_reg=1,use_qblock_reverse=1` | 2d | 662.5 | 0.002 | 3.316 | 3.323 | 1.52 | 0 |
| `u2d_transposed32_nw4_mw32_t2xb:kq_lds_pad_halves=16,softmax_interleave_groups=8,softmax_interleave_mode=2,use_kq_lds_pad=1,use_mask_phase_split=1,use_q_direct_reg=1,use_qblock_reverse=1` | 2d | 646.5 | 0.005 | 3.396 | 3.414 | 1.49 | 5 |
| `u2d_transposed32_nw4_mw32_t2xb:kq_lds_pad_halves=16,softmax_interleave_groups=4,softmax_interleave_mode=2,use_early_v_schedule=0,use_fast_paged_kv_desc=0,use_kq_lds_pad=1,use_mask_phase_split=1,use_mfma32_skip_legacy_qreg=0,use_q_direct_reg=1,use_qblock_reverse=1,use_register_pv=0,use_sched_barrier=0,use_v_double_buffer=0` | 2d | 646.0 | 0.005 | 3.395 | 3.411 | 1.49 | 5 |
| `AOTriton` | aotriton | 473.0 | 0.001 | 4.648 | 4.654 | 1.09 | - |
| `u2d_transposed32_nw4_mw32_t2xb:P` | 2d | 434.4 | 0.004 | 5.056 | 5.075 | 1.00 | 0 |

## Finals at S = 4096 (5 rounds, warmup 10, 50 iterations per measurement)

| arm | kind | median TF/s | spread | min ms | max ms | x P | VGPR spill |
|---|---|---:|---:|---:|---:|---:|---:|
| `dense_persist_widedma:waves_per_eu=1` | dense | 866.5 | 0.006 | 0.633 | 0.636 | 2.14 | 0 |
| `dense_persist_widedma:default` | dense | 864.8 | 0.006 | 0.633 | 0.636 | 2.13 | 0 |
| `dense_persist:pv_sched_group_template=False` | dense | 820.5 | 0.009 | 0.669 | 0.675 | 2.02 | 0 |
| `FlyDSL 0.3.0` | flydsl | 775.0 | 0.008 | 0.707 | 0.713 | 1.91 | - |
| `FlyDSL 0.4.2 (separate process)` | flydsl | 750.6 | 0.007 | 0.732 | 0.737 | 1.85 | - |
| `u2d_transposed32_nw4_mw32_t2xb:kq_lds_pad_halves=16,use_kq_lds_pad=1,use_mask_phase_split=1,use_q_direct_reg=1,use_qblock_reverse=1` | 2d | 672.3 | 0.005 | 0.817 | 0.820 | 1.66 | 0 |
| `u2d_transposed32_nw4_mw32_t1xb:kq_lds_pad_halves=16,use_kq_lds_pad=1,use_mask_phase_split=1,use_q_direct_reg=1,use_qblock_reverse=1,waves_per_eu=3` | 2d | 659.7 | 0.005 | 0.830 | 0.834 | 1.63 | n/a |
| `dense_grid/paged:default` | dense | 647.3 | 0.005 | 0.846 | 0.850 | 1.60 | 0 |
| `u2d_transposed32_nw4_mw32_t1xb:kq_lds_pad_halves=16,use_kq_lds_pad=1,use_mask_phase_split=1,use_q_direct_reg=1,use_qblock_reverse=1` | 2d | 640.8 | 0.003 | 0.857 | 0.859 | 1.58 | n/a |
| `u2d_transposed32_nw4_mw32_t2xb:kq_lds_pad_halves=16,use_kq_lds_pad=1,use_mask_phase_split=1,use_q_direct_reg=1` | 2d | 633.1 | 0.006 | 0.865 | 0.870 | 1.56 | 0 |
| `u2d_transposed32_nw4_mw32_t2xb:kq_lds_pad_halves=16,use_kq_lds_pad=1,use_q_direct_reg=1,use_qblock_reverse=1` | 2d | 631.9 | 0.006 | 0.868 | 0.873 | 1.56 | 0 |
| `u2d_transposed32_nw4_mw32_t2xb:kq_lds_pad_halves=16,softmax_interleave_groups=4,softmax_interleave_mode=2,use_early_v_schedule=0,use_fast_paged_kv_desc=0,use_kq_lds_pad=1,use_mask_phase_split=1,use_mfma32_skip_legacy_qreg=0,use_q_direct_reg=1,use_qblock_reverse=1,use_register_pv=0,use_sched_barrier=0,use_v_double_buffer=0` | 2d | 605.5 | 0.004 | 0.906 | 0.910 | 1.49 | 5 |
| `u2d_transposed32_nw4_mw32_t2xb:kq_lds_pad_halves=16,softmax_interleave_groups=8,softmax_interleave_mode=2,use_kq_lds_pad=1,use_mask_phase_split=1,use_q_direct_reg=1,use_qblock_reverse=1` | 2d | 603.6 | 0.005 | 0.908 | 0.912 | 1.49 | 5 |
| `u2d_transposed32_nw4_mw32_t2xb:P` | 2d | 405.6 | 0.001 | 1.355 | 1.357 | 1.00 | 0 |
| `AOTriton` | aotriton | 362.0 | 0.002 | 1.518 | 1.520 | 0.89 | - |

## Decision rules (plan section 5.2, applied mechanically at S = 8192)

- R0 (2D lever win): C2D = 709.2 TF/s (`u2d_transposed32_nw4_mw32_t2xb:kq_lds_pad_halves=16,use_kq_lds_pad=1,use_mask_phase_split=1,use_q_direct_reg=1,use_qblock_reverse=1`) vs P = 434.4: YES (median ratio 1.63, C2D max ms 3.109 < P min ms 5.056).
- R1 (vehicle): CDc = 939.0 (`dense_persist_widedma:waves_per_eu=1`), CDp = 772.2 (paged dense grid), 1.25 x C2D = 886.4 -> vehicle = dense.
- R2 (structural gap survives Step 0): best = 939.0 vs 0.90 x F = 857.6 (F = FlyDSL 0.3.0 measured in the same process, 952.9; FlyDSL 0.4.2 in a separate process on the same node: 928.4) -> NO.
- R3 (measure the prototype): skip: no structural gap survives Step 0 at the pinned point.
