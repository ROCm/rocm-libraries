	.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
	.amdhsa_code_object_version 4
	.text
	.protected	wvSplitKrc_vllm_bf16_tn_n32_k256 ; -- Begin function wvSplitKrc_vllm_bf16_tn_n32_k256
	.globl	wvSplitKrc_vllm_bf16_tn_n32_k256
	.p2align	8
	.type	wvSplitKrc_vllm_bf16_tn_n32_k256,@function
wvSplitKrc_vllm_bf16_tn_n32_k256:       ; @wvSplitKrc_vllm_bf16_tn_n32_k256
; %bb.0:
	s_load_dwordx2 s[18:19], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	s_add_i32 s4, s19, 31
	s_ashr_i32 s5, s4, 31
	s_lshr_b32 s5, s5, 27
	s_add_i32 s4, s4, s5
	s_and_b32 s12, s4, 0xffffffe0
	v_cvt_f32_u32_e32 v1, s12
	s_lshr_b32 s4, s4, 5
	s_mul_i32 s3, s4, s3
	s_sub_i32 s4, 0, s12
	v_rcp_iflag_f32_e32 v1, v1
	s_add_i32 s3, s3, s2
	s_lshl_b32 s3, s3, 5
	v_mul_f32_e32 v1, 0x4f7ffffe, v1
	v_cvt_u32_f32_e32 v1, v1
	s_nop 0
	v_readfirstlane_b32 s2, v1
	s_mul_i32 s4, s4, s2
	s_mul_hi_u32 s4, s2, s4
	s_add_i32 s4, s2, s4
	s_mul_hi_u32 s2, s3, s4
	s_mul_i32 s5, s2, s12
	s_sub_i32 s5, s3, s5
	s_add_i32 s6, s2, 1
	s_sub_i32 s7, s5, s12
	s_cmp_ge_u32 s5, s12
	s_cselect_b32 s2, s6, s2
	s_cselect_b32 s5, s7, s5
	s_add_i32 s6, s2, 1
	s_cmp_ge_u32 s5, s12
	s_cselect_b32 s20, s6, s2
	s_lshl_b32 s2, s20, 8
	s_cmp_ge_u32 s2, s18
	s_cbranch_scc1 .LBB0_59
; %bb.1:
	v_bfe_u32 v21, v0, 10, 10
	v_lshlrev_b32_e32 v1, 3, v21
	v_and_or_b32 v1, v1, 16, s3
	v_mad_u64_u32 v[2:3], s[4:5], v1, s4, 0
	v_lshrrev_b32_e32 v2, 1, v21
	v_mul_u32_u24_e32 v23, 0x2100, v2
	v_mul_lo_u32 v2, v3, s12
	s_load_dwordx8 s[4:11], s[0:1], 0x40
	v_sub_u32_e32 v1, v1, v2
	v_subrev_u32_e32 v2, s12, v1
	v_cmp_le_u32_e32 vcc, s12, v1
	v_and_b32_e32 v20, 0x3ff, v0
	s_mov_b32 s16, s19
	v_cndmask_b32_e32 v1, v1, v2, vcc
	v_subrev_u32_e32 v2, s12, v1
	v_cmp_le_u32_e32 vcc, s12, v1
	s_cmpk_lg_i32 s2, 0xff00
	v_lshrrev_b32_e32 v24, 1, v20
	v_cndmask_b32_e32 v22, v1, v2, vcc
	s_cbranch_scc0 .LBB0_15
; %bb.2:
	s_load_dwordx4 s[12:15], s[0:1], 0x8
	v_lshlrev_b32_e32 v35, 3, v20
	v_and_b32_e32 v0, 0xf8, v35
	v_and_b32_e32 v25, 1, v21
	v_or_b32_e32 v27, s2, v0
	s_waitcnt lgkmcnt(0)
	s_add_i32 s11, s18, -8
	v_lshrrev_b32_e32 v0, 4, v20
	v_min_u32_e32 v16, s11, v27
	v_mov_b32_e32 v17, 0
	v_or_b32_e32 v14, v22, v25
	v_and_b32_e32 v29, 62, v0
	v_lshl_add_u64 v[4:5], v[16:17], 1, s[12:13]
	s_add_i32 s12, s19, -1
	v_add_u32_e32 v0, v14, v29
	v_min_u32_e32 v3, s12, v0
	v_mad_u64_u32 v[0:1], s[2:3], v3, s5, 0
	s_ashr_i32 s13, s5, 31
	v_mov_b32_e32 v2, v1
	v_mad_u64_u32 v[2:3], s[2:3], v3, s13, v[2:3]
	v_mov_b32_e32 v1, v2
	v_add_u32_e32 v28, 4, v29
	v_lshl_add_u64 v[6:7], v[0:1], 1, v[4:5]
	v_add_u32_e32 v0, v14, v28
	v_min_u32_e32 v3, s12, v0
	v_mad_u64_u32 v[0:1], s[2:3], v3, s5, 0
	v_mov_b32_e32 v2, v1
	v_mad_u64_u32 v[2:3], s[2:3], v3, s13, v[2:3]
	v_mov_b32_e32 v1, v2
	v_add_u32_e32 v30, 8, v29
	v_lshl_add_u64 v[12:13], v[0:1], 1, v[4:5]
	global_load_dwordx4 v[8:11], v[6:7], off nt
	global_load_dwordx4 v[0:3], v[12:13], off nt
	v_add_u32_e32 v6, v14, v30
	v_min_u32_e32 v13, s12, v6
	v_mad_u64_u32 v[6:7], s[2:3], v13, s5, 0
	v_mov_b32_e32 v12, v7
	v_mad_u64_u32 v[12:13], s[2:3], v13, s13, v[12:13]
	v_mov_b32_e32 v7, v12
	v_add_u32_e32 v31, 12, v29
	v_lshl_add_u64 v[18:19], v[6:7], 1, v[4:5]
	v_add_u32_e32 v6, v14, v31
	v_min_u32_e32 v13, s12, v6
	v_mad_u64_u32 v[6:7], s[2:3], v13, s5, 0
	v_mov_b32_e32 v12, v7
	v_mad_u64_u32 v[12:13], s[2:3], v13, s13, v[12:13]
	v_mov_b32_e32 v7, v12
	v_lshl_add_u64 v[32:33], v[6:7], 1, v[4:5]
	global_load_dwordx4 v[12:15], v[18:19], off nt
	global_load_dwordx4 v[4:7], v[32:33], off nt
	s_lshl_b32 s2, s6, 1
	s_or_b32 s2, s2, s14
	s_and_b32 s2, s2, 15
	s_cmp_lg_u32 s2, 0
	s_cselect_b64 s[12:13], -1, 0
	s_add_i32 s2, s4, -1
	s_mul_i32 s5, s6, s2
	v_lshrrev_b32_e32 v26, 1, v20
	v_and_b32_e32 v32, 3, v21
	s_movk_i32 s2, 0x1f0
	v_and_or_b32 v18, v26, s2, v32
	v_mul_lo_u32 v34, s6, v18
	s_add_i32 s5, s5, s11
	v_add_u32_e32 v18, v16, v34
	v_min_u32_e32 v18, s5, v18
	v_mov_b32_e32 v19, v17
	v_mul_u32_u24_e32 v32, 0x410, v32
	v_lshl_add_u64 v[18:19], v[18:19], 1, s[14:15]
	s_and_b64 vcc, exec, s[12:13]
	v_lshl_add_u32 v33, v35, 1, v32
	s_cbranch_vccz .LBB0_32
; %bb.3:
	global_load_dwordx4 v[36:39], v[18:19], off
	s_waitcnt vmcnt(0)
	ds_write_b128 v33, v[36:39] offset:16896
	s_cbranch_execnz .LBB0_5
.LBB0_4:
	v_add_u32_e32 v17, 0x4200, v32
	s_nop 0
	v_readfirstlane_b32 s2, v17
	s_mov_b32 m0, s2
	s_nop 0
	global_load_lds_dwordx4 v[18:19], off
.LBB0_5:
	s_lshl_b32 s6, s6, 2
	v_add_u32_e32 v17, s6, v34
	v_add_u32_e32 v18, v16, v17
	v_min_u32_e32 v18, s5, v18
	v_mov_b32_e32 v19, 0
	v_cndmask_b32_e64 v34, 0, 1, s[12:13]
	v_cmp_ne_u32_e64 s[2:3], 1, v34
	s_andn2_b64 vcc, exec, s[12:13]
	v_lshl_add_u64 v[18:19], v[18:19], 1, s[14:15]
	s_cbranch_vccnz .LBB0_33
; %bb.6:
	global_load_dwordx4 v[34:37], v[18:19], off
	s_waitcnt vmcnt(0)
	ds_write_b128 v33, v[34:37] offset:21056
	s_cbranch_execnz .LBB0_8
.LBB0_7:
	v_add_u32_e32 v34, 0x5240, v32
	s_nop 0
	v_readfirstlane_b32 s11, v34
	s_mov_b32 m0, s11
	s_nop 0
	global_load_lds_dwordx4 v[18:19], off
.LBB0_8:
	v_add_u32_e32 v17, s6, v17
	v_add_u32_e32 v18, v16, v17
	v_min_u32_e32 v18, s5, v18
	v_mov_b32_e32 v19, 0
	s_and_b64 vcc, exec, s[2:3]
	v_lshl_add_u64 v[18:19], v[18:19], 1, s[14:15]
	s_cbranch_vccnz .LBB0_34
; %bb.9:
	global_load_dwordx4 v[34:37], v[18:19], off
	s_waitcnt vmcnt(0)
	ds_write_b128 v33, v[34:37] offset:25216
	s_cbranch_execnz .LBB0_11
.LBB0_10:
	v_add_u32_e32 v34, 0x6280, v32
	s_nop 0
	v_readfirstlane_b32 s11, v34
	s_mov_b32 m0, s11
	s_nop 0
	global_load_lds_dwordx4 v[18:19], off
.LBB0_11:
	v_add3_u32 v16, v17, s6, v16
	v_min_u32_e32 v16, s5, v16
	v_mov_b32_e32 v17, 0
	s_and_b64 vcc, exec, s[2:3]
	v_lshl_add_u64 v[16:17], v[16:17], 1, s[14:15]
	s_cbranch_vccnz .LBB0_35
; %bb.12:
	global_load_dwordx4 v[34:37], v[16:17], off
	s_waitcnt vmcnt(0)
	ds_write_b128 v33, v[34:37] offset:29376
	s_cbranch_execnz .LBB0_14
.LBB0_13:
	v_add_u32_e32 v18, 0x72c0, v32
	s_nop 0
	v_readfirstlane_b32 s2, v18
	s_mov_b32 m0, s2
	s_nop 0
	global_load_lds_dwordx4 v[16:17], off
.LBB0_14:
	v_lshlrev_b32_e32 v16, 4, v20
	v_and_b32_e32 v16, 0x1f0, v16
	v_add_u32_e32 v16, v23, v16
	v_or_b32_e32 v17, v29, v25
	v_cmp_gt_u32_e32 vcc, s18, v27
	s_movk_i32 s2, 0x210
	v_mad_u32_u24 v17, v17, s2, v16
	s_waitcnt vmcnt(0)
	v_cndmask_b32_e32 v11, 0, v11, vcc
	v_cndmask_b32_e32 v10, 0, v10, vcc
	v_cndmask_b32_e32 v9, 0, v9, vcc
	v_cndmask_b32_e32 v8, 0, v8, vcc
	ds_write_b128 v17, v[8:11]
	v_or_b32_e32 v8, v28, v25
	v_cndmask_b32_e32 v3, 0, v3, vcc
	v_cndmask_b32_e32 v2, 0, v2, vcc
	v_cndmask_b32_e32 v1, 0, v1, vcc
	v_cndmask_b32_e32 v0, 0, v0, vcc
	v_mad_u32_u24 v8, v8, s2, v16
	ds_write_b128 v8, v[0:3]
	v_or_b32_e32 v8, v30, v25
	v_cndmask_b32_e32 v3, 0, v15, vcc
	v_cndmask_b32_e32 v2, 0, v14, vcc
	v_cndmask_b32_e32 v1, 0, v13, vcc
	v_cndmask_b32_e32 v0, 0, v12, vcc
	v_mad_u32_u24 v8, v8, s2, v16
	ds_write_b128 v8, v[0:3]
	v_or_b32_e32 v8, v31, v25
	v_cndmask_b32_e32 v3, 0, v7, vcc
	v_cndmask_b32_e32 v2, 0, v6, vcc
	v_cndmask_b32_e32 v1, 0, v5, vcc
	v_cndmask_b32_e32 v0, 0, v4, vcc
	v_mad_u32_u24 v4, v8, s2, v16
	ds_write_b128 v4, v[0:3]
	s_branch .LBB0_17
.LBB0_15:
                                        ; implicit-def: $vgpr26
	s_cbranch_execz .LBB0_17
; %bb.16:
	v_mov_b32_e32 v26, v24
.LBB0_17:
	v_and_b32_e32 v18, 15, v20
	v_and_b32_e32 v0, 0x1f8, v26
	v_lshlrev_b32_e32 v2, 9, v21
	v_mul_u32_u24_e32 v1, 0x410, v18
	v_and_b32_e32 v2, 0x200, v2
	v_lshlrev_b32_e32 v0, 1, v0
	v_add3_u32 v19, v1, v2, v0
	;;#ASMSTART
	s_waitcnt 0
	;;#ASMEND
	s_waitcnt lgkmcnt(0)
	s_barrier
	ds_read_b128 v[0:3], v19 offset:16896
	v_lshrrev_b32_e32 v8, 2, v20
	v_and_b32_e32 v9, 0xfc, v8
	v_mul_u32_u24_e32 v4, 0x210, v18
	v_lshlrev_b32_e32 v5, 2, v9
	v_add3_u32 v23, v23, v4, v5
	ds_read_b128 v[4:7], v19 offset:16960
	ds_read_b128 v[10:13], v23
	ds_read_b128 v[14:17], v23 offset:64
	s_waitcnt lgkmcnt(1)
	v_mfma_f32_16x16x32_bf16 a[0:3], v[0:3], v[10:13], 0
	ds_read_b128 v[0:3], v19 offset:17024
	ds_read_b128 v[10:13], v19 offset:17088
	s_waitcnt lgkmcnt(2)
	v_mfma_f32_16x16x32_bf16 a[0:3], v[4:7], v[14:17], a[0:3]
	ds_read_b128 v[4:7], v23 offset:128
	ds_read_b128 v[14:17], v23 offset:192
	s_waitcnt lgkmcnt(1)
	v_mfma_f32_16x16x32_bf16 a[0:3], v[0:3], v[4:7], a[0:3]
	ds_read_b128 v[0:3], v19 offset:17152
	ds_read_b128 v[4:7], v19 offset:17216
	s_waitcnt lgkmcnt(2)
	v_mfma_f32_16x16x32_bf16 a[0:3], v[10:13], v[14:17], a[0:3]
	ds_read_b128 v[10:13], v23 offset:256
	ds_read_b128 v[14:17], v23 offset:320
	s_waitcnt lgkmcnt(1)
	v_mfma_f32_16x16x32_bf16 a[0:3], v[0:3], v[10:13], a[0:3]
	ds_read_b128 v[0:3], v19 offset:17280
	ds_read_b128 v[10:13], v19 offset:17344
	s_waitcnt lgkmcnt(2)
	v_mfma_f32_16x16x32_bf16 a[0:3], v[4:7], v[14:17], a[0:3]
	ds_read_b128 v[4:7], v23 offset:384
	ds_read_b128 v[14:17], v23 offset:448
	s_waitcnt lgkmcnt(1)
	v_mfma_f32_16x16x32_bf16 a[0:3], v[0:3], v[4:7], a[0:3]
	v_or_b32_e32 v0, v22, v18
	v_cmp_gt_u32_e32 vcc, s19, v0
	s_waitcnt lgkmcnt(0)
	v_mfma_f32_16x16x32_bf16 a[0:3], v[10:13], v[14:17], a[0:3]
	s_and_saveexec_b64 s[2:3], vcc
	s_cbranch_execz .LBB0_59
; %bb.18:
	s_load_dwordx4 s[12:15], s[0:1], 0x30
	s_add_i32 s2, s18, 0xff
	s_ashr_i32 s3, s2, 31
	s_lshr_b32 s3, s3, 24
	v_lshlrev_b32_e32 v4, 2, v21
	s_add_i32 s2, s2, s3
	v_and_b32_e32 v4, 4, v4
	s_ashr_i32 s17, s19, 31
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v2, s14
	v_mov_b32_e32 v3, s15
	s_ashr_i32 s5, s2, 8
	v_and_b32_e32 v1, 63, v20
	v_mul_lo_u32 v4, s19, v4
	s_lshl_b64 s[14:15], s[16:17], 5
	s_lshr_b64 s[2:3], s[16:17], 27
	v_add_lshl_u32 v1, v4, v1, 2
	s_mul_i32 s2, s2, s20
	s_mul_hi_u32 s3, s14, s20
	v_lshl_add_u32 v4, v22, 4, v1
	s_add_i32 s3, s3, s2
	s_mul_i32 s2, s14, s20
	v_lshlrev_b32_e32 v1, 4, v21
	s_lshl_b64 s[2:3], s[2:3], 2
	v_and_b32_e32 v10, 16, v1
	s_add_u32 s2, s12, s2
	v_add_u32_e32 v12, v9, v10
	v_ashrrev_i32_e32 v5, 31, v4
	s_addc_u32 s3, s13, s3
	v_mul_lo_u32 v1, s19, v12
	v_lshl_add_u64 v[6:7], v[4:5], 2, s[2:3]
	v_ashrrev_i32_e32 v1, 2, v1
	global_store_dwordx2 v[6:7], a[0:1], off sc1
	global_store_dwordx2 v[6:7], a[2:3], off offset:8 sc1
	v_add_u32_e32 v6, v0, v1
	v_ashrrev_i32_e32 v7, 31, v6
	v_lshl_add_u64 v[2:3], v[6:7], 2, v[2:3]
	v_mov_b32_e32 v1, 1
	;;#ASMSTART
	s_waitcnt vmcnt(0)
	;;#ASMEND
	global_atomic_add v1, v[2:3], v1, off sc0
	s_barrier
	s_waitcnt vmcnt(0)
	v_add_u32_e32 v1, 1, v1
	v_cmp_eq_u32_e32 vcc, s5, v1
	s_and_b64 exec, exec, vcc
	s_cbranch_execz .LBB0_59
; %bb.19:
	s_load_dwordx2 s[20:21], s[0:1], 0x28
	s_min_u32 s6, s5, 40
	s_add_i32 s2, s18, 0x1fe
	s_cmpk_gt_u32 s2, 0x1fe
	v_mov_b32_e32 v11, 0
	s_cselect_b64 s[18:19], -1, 0
	s_cmpk_lt_u32 s2, 0x1ff
	v_lshlrev_b32_e32 v13, 10, v21
	global_store_dword v[2:3], v11, off
	s_cbranch_scc1 .LBB0_26
; %bb.20:
	s_max_u32 s11, s6, 1
	v_lshlrev_b32_e32 v1, 10, v21
	s_cmp_lt_u32 s5, 8
	s_mov_b32 s24, 0
	s_cbranch_scc1 .LBB0_23
; %bb.21:
	s_lshl_b32 s22, s11, 12
	v_lshl_add_u64 v[2:3], v[4:5], 2, s[12:13]
	s_lshl_b64 s[2:3], s[16:17], 10
	s_and_b32 s25, s22, 0x38000
	s_lshl_b64 s[22:23], s[16:17], 7
	s_and_b32 s24, s11, 56
	s_mov_b32 s26, 0
.LBB0_22:                               ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v16, s26, v1
	v_add_u32_e32 v17, 0x1000, v16
	v_readfirstlane_b32 s27, v16
	v_add_u32_e32 v18, 0x2000, v16
	v_readfirstlane_b32 s28, v17
	s_mov_b32 m0, s27
	v_lshl_add_u64 v[6:7], v[2:3], 0, s[22:23]
	v_add_u32_e32 v19, 0x3000, v16
	v_readfirstlane_b32 s29, v18
	global_load_lds_dwordx4 v[2:3], off
	s_mov_b32 m0, s28
	v_lshl_add_u64 v[14:15], v[6:7], 0, s[22:23]
	v_add_u32_e32 v22, 0x4000, v16
	v_readfirstlane_b32 s30, v19
	global_load_lds_dwordx4 v[6:7], off
	s_mov_b32 m0, s29
	v_add_u32_e32 v23, 0x5000, v16
	v_add_u32_e32 v24, 0x6000, v16
	v_add_u32_e32 v25, 0x7000, v16
	v_lshl_add_u64 v[16:17], v[14:15], 0, s[22:23]
	v_readfirstlane_b32 s31, v22
	global_load_lds_dwordx4 v[14:15], off
	s_mov_b32 m0, s30
	v_readfirstlane_b32 s33, v23
	v_lshl_add_u64 v[18:19], v[16:17], 0, s[22:23]
	global_load_lds_dwordx4 v[16:17], off
	s_mov_b32 m0, s31
	v_readfirstlane_b32 s34, v24
	v_lshl_add_u64 v[6:7], v[18:19], 0, s[22:23]
	global_load_lds_dwordx4 v[18:19], off
	s_mov_b32 m0, s33
	v_readfirstlane_b32 s35, v25
	v_lshl_add_u64 v[14:15], v[6:7], 0, s[22:23]
	global_load_lds_dwordx4 v[6:7], off
	s_mov_b32 m0, s34
	v_lshl_add_u64 v[16:17], v[14:15], 0, s[22:23]
	global_load_lds_dwordx4 v[14:15], off
	s_mov_b32 m0, s35
	s_add_i32 s26, s26, 0x8000
	global_load_lds_dwordx4 v[16:17], off
	s_cmp_lg_u32 s25, s26
	v_lshl_add_u64 v[2:3], v[2:3], 0, s[2:3]
	s_cbranch_scc1 .LBB0_22
.LBB0_23:
	s_and_b32 s11, s11, 7
	s_cmp_eq_u32 s11, 0
	s_cbranch_scc1 .LBB0_26
; %bb.24:
	s_mul_hi_i32 s3, s16, s24
	s_mul_i32 s2, s16, s24
	s_lshl_b64 s[2:3], s[2:3], 7
	s_add_u32 s2, s12, s2
	s_addc_u32 s3, s13, s3
	v_lshl_add_u32 v1, s24, 12, v1
	v_lshl_add_u64 v[2:3], v[4:5], 2, s[2:3]
	s_lshl_b64 s[2:3], s[16:17], 7
.LBB0_25:                               ; =>This Inner Loop Header: Depth=1
	v_readfirstlane_b32 s16, v1
	s_mov_b32 m0, s16
	s_add_i32 s11, s11, -1
	global_load_lds_dwordx4 v[2:3], off
	v_add_u32_e32 v1, 0x1000, v1
	s_cmp_lg_u32 s11, 0
	v_lshl_add_u64 v[2:3], v[2:3], 0, s[2:3]
	s_cbranch_scc1 .LBB0_25
.LBB0_26:
	s_waitcnt lgkmcnt(0)
	s_cmp_eq_u64 s[20:21], 0
	s_cselect_b64 s[2:3], -1, 0
	s_and_b64 vcc, exec, s[2:3]
	v_ashrrev_i32_e32 v1, 31, v0
	s_cbranch_vccnz .LBB0_28
; %bb.27:
	v_lshl_add_u64 v[2:3], v[0:1], 1, s[20:21]
	global_load_ushort v2, v[2:3], off
	s_waitcnt vmcnt(0)
	v_lshlrev_b32_e32 v11, 16, v2
.LBB0_28:
	;;#ASMSTART
	s_waitcnt vmcnt(0)
	;;#ASMEND
	s_andn2_b64 vcc, exec, s[18:19]
	s_cbranch_vccnz .LBB0_36
; %bb.29:
	v_lshlrev_b32_e32 v2, 10, v21
	v_mov_b32_e32 v6, 0
	v_lshl_add_u32 v14, v20, 4, v2
	s_max_u32 s11, s6, 1
	v_mov_b32_e32 v7, v6
	v_mov_b32_e32 v2, v6
	v_mov_b32_e32 v3, v6
.LBB0_30:                               ; =>This Inner Loop Header: Depth=1
	ds_read_b128 v[16:19], v14
	s_add_i32 s11, s11, -1
	v_add_u32_e32 v14, 0x1000, v14
	s_cmp_lg_u32 s11, 0
	s_waitcnt lgkmcnt(0)
	v_pk_add_f32 v[2:3], v[2:3], v[18:19]
	v_pk_add_f32 v[6:7], v[6:7], v[16:17]
	s_cbranch_scc1 .LBB0_30
; %bb.31:
	s_cmp_lt_u32 s5, 41
	s_cbranch_scc0 .LBB0_37
	s_branch .LBB0_43
.LBB0_32:
	s_branch .LBB0_4
.LBB0_33:
	s_branch .LBB0_7
.LBB0_34:
	s_branch .LBB0_10
.LBB0_35:
	s_branch .LBB0_13
.LBB0_36:
	v_mov_b32_e32 v6, 0
	v_mov_b32_e32 v7, v6
	v_mov_b32_e32 v2, v6
	v_mov_b32_e32 v3, v6
	s_cmp_lt_u32 s5, 41
	s_cbranch_scc1 .LBB0_43
.LBB0_37:
	v_lshl_add_u64 v[4:5], v[4:5], 2, s[12:13]
	v_lshl_add_u32 v14, v20, 4, v13
	s_sub_i32 s11, s5, s6
	s_mov_b32 s12, s6
.LBB0_38:                               ; =>This Loop Header: Depth=1
                                        ;     Child Loop BB0_39 Depth 2
                                        ;     Child Loop BB0_41 Depth 2
	s_min_u32 s13, s5, s11
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	v_med3_u32 v15, s13, 1, 40
	s_mov_b32 s16, 0
	v_readfirstlane_b32 s13, v15
	v_mov_b32_e32 v15, v13
.LBB0_39:                               ;   Parent Loop BB0_38 Depth=1
                                        ; =>  This Inner Loop Header: Depth=2
	s_add_i32 s17, s12, s16
	s_mul_i32 s19, s15, s17
	s_mul_hi_u32 s21, s14, s17
	v_readfirstlane_b32 s20, v15
	s_mul_i32 s18, s14, s17
	s_add_i32 s19, s21, s19
	v_lshl_add_u64 v[16:17], s[18:19], 2, v[4:5]
	s_mov_b32 m0, s20
	s_add_i32 s16, s16, 1
	global_load_lds_dwordx4 v[16:17], off
	s_cmp_lg_u32 s13, s16
	v_add_u32_e32 v15, 0x1000, v15
	s_cbranch_scc1 .LBB0_39
; %bb.40:                               ;   in Loop: Header=BB0_38 Depth=1
	;;#ASMSTART
	s_waitcnt vmcnt(0)
	;;#ASMEND
	v_mov_b32_e32 v15, v14
.LBB0_41:                               ;   Parent Loop BB0_38 Depth=1
                                        ; =>  This Inner Loop Header: Depth=2
	ds_read_b128 v[16:19], v15
	s_add_i32 s13, s13, -1
	v_add_u32_e32 v15, 0x1000, v15
	s_cmp_lg_u32 s13, 0
	s_waitcnt lgkmcnt(0)
	v_pk_add_f32 v[2:3], v[2:3], v[18:19]
	v_pk_add_f32 v[6:7], v[6:7], v[16:17]
	s_cbranch_scc1 .LBB0_41
; %bb.42:                               ;   in Loop: Header=BB0_38 Depth=1
	s_add_i32 s12, s12, s6
	s_sub_i32 s11, s11, s6
	s_cmp_ge_u32 s12, s5
	s_cbranch_scc0 .LBB0_38
.LBB0_43:
	s_load_dwordx4 s[12:15], s[0:1], 0x18
	; sched_barrier mask(0x00000000)
	v_cmp_neq_f32_e64 s[0:1], s10, 0
	v_lshlrev_b64 v[0:1], 1, v[0:1]
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[4:5], s[12:13], 0, v[0:1]
	v_cndmask_b32_e64 v13, 0, 1, s[0:1]
	v_lshl_add_u64 v[0:1], s[14:15], 0, v[0:1]
	v_cmp_gt_i32_e32 vcc, s4, v12
	v_cmp_ne_u32_e64 s[0:1], 1, v13
	s_and_saveexec_b64 s[12:13], vcc
	s_cbranch_execz .LBB0_47
; %bb.44:
	s_and_b64 vcc, exec, s[0:1]
	v_mul_f32_e32 v6, s9, v6
	s_cbranch_vccnz .LBB0_46
; %bb.45:
	v_mad_i64_i32 v[14:15], s[14:15], s7, v12, 0
	v_lshl_add_u64 v[14:15], v[14:15], 1, v[4:5]
	global_load_ushort v13, v[14:15], off
	s_waitcnt vmcnt(0)
	v_lshlrev_b32_e32 v13, 16, v13
	v_mul_f32_e32 v13, s10, v13
	v_add_f32_e32 v6, v6, v13
.LBB0_46:
	v_add_f32_e32 v13, v11, v6
	v_cndmask_b32_e64 v6, v13, v6, s[2:3]
	v_mad_i64_i32 v[12:13], s[14:15], v12, s8, 0
	v_cvt_pk_bf16_f32 v6, v6, s0
	v_lshl_add_u64 v[12:13], v[12:13], 1, v[0:1]
	global_store_short v[12:13], v6, off
.LBB0_47:
	s_or_b64 exec, exec, s[12:13]
	v_add3_u32 v6, v10, v9, 1
	v_cmp_gt_i32_e32 vcc, s4, v6
	s_and_saveexec_b64 s[12:13], vcc
	s_cbranch_execz .LBB0_51
; %bb.48:
	s_and_b64 vcc, exec, s[0:1]
	v_mul_f32_e32 v7, s9, v7
	s_cbranch_vccnz .LBB0_50
; %bb.49:
	v_mad_i64_i32 v[12:13], s[14:15], s7, v6, 0
	v_lshl_add_u64 v[12:13], v[12:13], 1, v[4:5]
	global_load_ushort v12, v[12:13], off
	s_waitcnt vmcnt(0)
	v_lshlrev_b32_e32 v12, 16, v12
	v_mul_f32_e32 v12, s10, v12
	v_add_f32_e32 v7, v7, v12
.LBB0_50:
	v_add_f32_e32 v12, v11, v7
	v_cndmask_b32_e64 v7, v12, v7, s[2:3]
	v_cvt_pk_bf16_f32 v12, v7, s0
	v_mad_i64_i32 v[6:7], s[14:15], v6, s8, 0
	v_lshl_add_u64 v[6:7], v[6:7], 1, v[0:1]
	global_store_short v[6:7], v12, off
.LBB0_51:
	s_or_b64 exec, exec, s[12:13]
	v_add3_u32 v6, v10, v9, 2
	v_cmp_gt_i32_e32 vcc, s4, v6
	s_and_saveexec_b64 s[12:13], vcc
	s_cbranch_execz .LBB0_55
; %bb.52:
	s_and_b64 vcc, exec, s[0:1]
	v_mul_f32_e32 v2, s9, v2
	s_cbranch_vccnz .LBB0_54
; %bb.53:
	v_mad_i64_i32 v[12:13], s[14:15], s7, v6, 0
	v_lshl_add_u64 v[12:13], v[12:13], 1, v[4:5]
	global_load_ushort v7, v[12:13], off
	s_waitcnt vmcnt(0)
	v_lshlrev_b32_e32 v7, 16, v7
	v_mul_f32_e32 v7, s10, v7
	v_add_f32_e32 v2, v2, v7
.LBB0_54:
	v_add_f32_e32 v7, v11, v2
	v_cndmask_b32_e64 v2, v7, v2, s[2:3]
	v_mad_i64_i32 v[6:7], s[14:15], v6, s8, 0
	v_cvt_pk_bf16_f32 v2, v2, s0
	v_lshl_add_u64 v[6:7], v[6:7], 1, v[0:1]
	global_store_short v[6:7], v2, off
.LBB0_55:
	s_or_b64 exec, exec, s[12:13]
	v_or_b32_e32 v2, 3, v8
	v_add_u32_e32 v2, v2, v10
	v_cmp_gt_i32_e32 vcc, s4, v2
	s_and_b64 exec, exec, vcc
	s_cbranch_execz .LBB0_59
; %bb.56:
	s_and_b64 vcc, exec, s[0:1]
	v_mul_f32_e32 v3, s9, v3
	s_cbranch_vccnz .LBB0_58
; %bb.57:
	v_mad_i64_i32 v[6:7], s[0:1], s7, v2, 0
	v_lshl_add_u64 v[4:5], v[6:7], 1, v[4:5]
	global_load_ushort v4, v[4:5], off
	s_waitcnt vmcnt(0)
	v_lshlrev_b32_e32 v4, 16, v4
	v_mul_f32_e32 v4, s10, v4
	v_add_f32_e32 v3, v3, v4
.LBB0_58:
	v_add_f32_e32 v4, v11, v3
	v_cndmask_b32_e64 v3, v4, v3, s[2:3]
	v_cvt_pk_bf16_f32 v4, v3, s0
	v_mad_i64_i32 v[2:3], s[0:1], v2, s8, 0
	v_lshl_add_u64 v[0:1], v[2:3], 1, v[0:1]
	global_store_short v[0:1], v4, off
.LBB0_59:
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel wvSplitKrc_vllm_bf16_tn_n32_k256
		.amdhsa_group_segment_fixed_size 163840
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 92
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 1
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 1
		.amdhsa_next_free_vgpr 257
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 40
		.amdhsa_reserve_vcc 1
		.amdhsa_reserve_xnack_mask 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.text
.Lfunc_end0:
	.size	wvSplitKrc_vllm_bf16_tn_n32_k256, .Lfunc_end0-wvSplitKrc_vllm_bf16_tn_n32_k256
                                        ; -- End function
	.set wvSplitKrc_vllm_bf16_tn_n32_k256.num_vgpr, 40
	.set wvSplitKrc_vllm_bf16_tn_n32_k256.num_agpr, 4
	.set wvSplitKrc_vllm_bf16_tn_n32_k256.numbered_sgpr, 36
	.set wvSplitKrc_vllm_bf16_tn_n32_k256.num_named_barrier, 0
	.set wvSplitKrc_vllm_bf16_tn_n32_k256.private_seg_size, 0
	.set wvSplitKrc_vllm_bf16_tn_n32_k256.uses_vcc, 1
	.set wvSplitKrc_vllm_bf16_tn_n32_k256.uses_flat_scratch, 0
	.set wvSplitKrc_vllm_bf16_tn_n32_k256.has_dyn_sized_stack, 0
	.set wvSplitKrc_vllm_bf16_tn_n32_k256.has_recursion, 0
	.set wvSplitKrc_vllm_bf16_tn_n32_k256.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 3164
; TotalNumSgprs: 42
; NumVgprs: 40
; NumAgprs: 4
; TotalNumVgprs: 44
; ScratchSize: 0
; MemoryBound: 1
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 163840 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 32
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 257
; AccumOffset: 40
; Occupancy: 1
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 1
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 9
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.text
	.p2alignl 6, 3212836864
	.fill 256, 4, 3212836864
	.section	.AMDGPU.gpr_maximums,"",@progbits
	.set amdgpu.max_num_vgpr, 0
	.set amdgpu.max_num_agpr, 0
	.set amdgpu.max_num_sgpr, 0
	.text
	.type	__hip_cuid_76c61677385018fb,@object ; @__hip_cuid_76c61677385018fb
	.section	.bss,"aw",@nobits
	.globl	__hip_cuid_76c61677385018fb
__hip_cuid_76c61677385018fb:
	.byte	0                               ; 0x0
	.size	__hip_cuid_76c61677385018fb, 1

	.ident	"AMD clang version 22.0.0git (https://github.com/RadeonOpenCompute/llvm-project roc-7.2.4 26084 f58b06dce1f9c15707c5f808fd002e18c2accf7e)"
	.section	".note.GNU-stack","",@progbits
	.addrsig
	.addrsig_sym __hip_cuid_76c61677385018fb
	.amdgpu_metadata
---
custom.config:
  Source:
    Origin: vllm
    Repository: "https://github.com/vllm-project/vllm"
  Version: 79ad9928c7e2765a35ee1cc3eb845935c1766245
  Features:
    SupportsUserArgs: false
    SupportsBias: true
    SupportsActivation: false
    SupportsScaleAlpha: false
    SupportsGSU: false
  InternalSupportParams:
    KernArgsVersion: 0
  ProblemType:
    OperationType: GEMM
    DataType: b
    DestDataType: b
    ComputeDataType: s
    HighPrecisionAccumulate: True
    TransposeA: True
    TransposeB: False
    UseBeta: True
    Batched: True
    UseBias: 1
    BiasSrc: D
    BiasDataTypeList: ['b']
    Activation: False
    UseScaleAlphaVec: 0
  CustomKernel:
    args: [ { type: int32, semantic: SizeSum },
            { type: int32, semantic: SizeFree0 },
            { type: address, semantic: AddressA },
            { type: address, semantic: AddressB },
            { type: address, semantic: AddressC },
            { type: address, semantic: AddressD },
            { type: address, semantic: AddressBias },
            { type: address, semantic: AddressWorkspace },
            { type: address, semantic: AddressSynchronizer },
            { type: int32, semantic: SizeFree1 },
            { type: int32, semantic: StrideA0 },
            { type: int32, semantic: StrideB0 },
            { type: int32, semantic: StrideC0 },
            { type: int32, semantic: StrideD0 },
            { type: float32, semantic: Alpha },
            { type: float32, semantic: Beta } ]
    macrotile: [32, 32, 256]
    threads: [64, 4, 1]
    grid: [TilesX, TilesK, One]
    workspaceType: TilesKPartials
    workspaceSizePerElemC: 4
    uniformSummationOrder: true
  MatrixInstruction: [16, 16, 32, 1]
  EnableMatrixInstruction: True
  MIWaveTile: [1, 1]
  AssertFree0ElementMultiple: 16
  AssertSummationElementMultiple: 8
  AssertSizeEqual: { 2: 1 }
  AssertSizeLessThan: { 0: 51201, 1: 33 }
  AssertStrideAEqual: { 0: 1 }
  AssertStrideBEqual: { 0: 1 }
  AssertStrideCEqual: { 0: 1 }
  AssertStrideDEqual: { 0: 1 }
  StaggerU: 0
  WavefrontSize: 64
amdhsa.kernels:
  - .agpr_count:     4
    .args:
      - .offset:         0
        .size:           4
        .value_kind:     by_value
      - .offset:         4
        .size:           4
        .value_kind:     by_value
      - .actual_access:  read_only
        .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         32
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         40
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         48
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         56
        .size:           8
        .value_kind:     global_buffer
      - .offset:         64
        .size:           4
        .value_kind:     by_value
      - .offset:         68
        .size:           4
        .value_kind:     by_value
      - .offset:         72
        .size:           4
        .value_kind:     by_value
      - .offset:         76
        .size:           4
        .value_kind:     by_value
      - .offset:         80
        .size:           4
        .value_kind:     by_value
      - .offset:         84
        .size:           4
        .value_kind:     by_value
      - .offset:         88
        .size:           4
        .value_kind:     by_value
    .group_segment_fixed_size: 163840
    .kernarg_segment_align: 8
    .kernarg_segment_size: 92
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           wvSplitKrc_vllm_bf16_tn_n32_k256
    .private_segment_fixed_size: 0
    .sgpr_count:     42
    .sgpr_spill_count: 0
    .symbol:         wvSplitKrc_vllm_bf16_tn_n32_k256.kd
    .vgpr_count:     44
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   amdgcn-amd-amdhsa--gfx950
amdhsa.version:
  - 1
  - 1
...

	.end_amdgpu_metadata
