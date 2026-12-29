	.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
	.amdhsa_code_object_version 4
	.text
	.protected	wvSplitK_vllm_bf16_tn_n2_y2u2_gfx942 ; -- Begin function wvSplitK_vllm_bf16_tn_n2_y2u2_gfx942
	.globl	wvSplitK_vllm_bf16_tn_n2_y2u2_gfx942
	.p2align	8
	.type	wvSplitK_vllm_bf16_tn_n2_y2u2_gfx942,@function
wvSplitK_vllm_bf16_tn_n2_y2u2_gfx942:   ; @wvSplitK_vllm_bf16_tn_n2_y2u2_gfx942
	.cfi_startproc
; %bb.55:
	s_load_dwordx2 s[2:3], s[0:1], 0x0
	s_load_dwordx8 s[4:11], s[0:1], 0x8
	s_load_dwordx4 s[12:15], s[0:1], 0x28
	s_waitcnt lgkmcnt(0)
	s_branch .LBB0_0
	.p2align	8
; %bb.56:
.LBB0_0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_lshl_b32 s9, s8, 5
	s_mov_b32 s38, s11
	s_abs_i32 s11, s9
	v_cvt_f32_u32_e32 v1, s11
	s_sub_i32 s18, 0, s11
	s_add_i32 s20, s3, -1
	s_add_i32 s17, s20, s9
	v_rcp_f32_e32 v1, v1
	s_xor_b32 s9, s17, s9
	s_abs_i32 s17, s17
	s_ashr_i32 s9, s9, 31
	v_mul_f32_e32 v1, 0x4f7ffffe, v1
	v_cvt_u32_f32_e32 v1, v1
	s_mov_b32 s58, 0
	v_readfirstlane_b32 s19, v1
	s_mul_i32 s18, s18, s19
	s_mul_hi_u32 s18, s19, s18
	s_add_i32 s19, s19, s18
	s_mul_hi_u32 s18, s17, s19
	s_mul_i32 s19, s18, s11
	s_sub_i32 s17, s17, s19
	s_add_i32 s19, s18, 1
	s_sub_i32 s21, s17, s11
	s_cmp_ge_u32 s17, s11
	s_cselect_b32 s18, s19, s18
	s_cselect_b32 s17, s21, s17
	s_add_i32 s19, s18, 1
	s_cmp_ge_u32 s17, s11
	s_cselect_b32 s11, s19, s18
	s_xor_b32 s11, s11, s9
	s_sub_i32 s9, s11, s9
	s_lshl_b32 s33, s8, 1
	s_mul_i32 s9, s9, s33
	s_abs_i32 s8, s9
	v_cvt_f32_u32_e32 v1, s8
	s_sub_i32 s17, 0, s8
	s_add_i32 s11, s20, s9
	s_xor_b32 s9, s11, s9
	v_rcp_f32_e32 v1, v1
	s_abs_i32 s11, s11
	s_ashr_i32 s9, s9, 31
	v_mul_f32_e32 v1, 0x4f7ffffe, v1
	v_cvt_u32_f32_e32 v1, v1
	s_nop 0
	v_readfirstlane_b32 s18, v1
	s_mul_i32 s17, s17, s18
	s_mul_hi_u32 s17, s18, s17
	s_add_i32 s18, s18, s17
	s_mul_hi_u32 s17, s11, s18
	s_mul_i32 s18, s17, s8
	s_sub_i32 s11, s11, s18
	s_add_i32 s18, s17, 1
	s_sub_i32 s19, s11, s8
	s_cmp_ge_u32 s11, s8
	s_cselect_b32 s17, s18, s17
	s_cselect_b32 s11, s19, s11
	s_add_i32 s18, s17, 1
	s_cmp_ge_u32 s11, s8
	s_cselect_b32 s8, s18, s17
	s_xor_b32 s8, s8, s9
	s_sub_i32 s8, s8, s9
	s_max_i32 s11, s8, 4
	s_mul_i32 s16, s16, s11
	s_lshl_b32 s21, s16, 1
	s_cmp_ge_i32 s21, s3
	s_mul_i32 s33, s33, s11
	s_cbranch_scc1 .LBB0_2
; %bb.1:
	s_abs_i32 s8, s33
	v_cvt_f32_u32_e32 v1, s8
	s_not_b32 s9, s21
	s_sub_i32 s16, 0, s8
	s_add_i32 s9, s3, s9
	v_rcp_f32_e32 v1, v1
	s_add_i32 s9, s9, s33
	s_xor_b32 s17, s9, s33
	s_abs_i32 s9, s9
	v_mul_f32_e32 v1, 0x4f7ffffe, v1
	v_cvt_u32_f32_e32 v1, v1
	s_ashr_i32 s17, s17, 31
	v_readfirstlane_b32 s18, v1
	s_mul_i32 s16, s16, s18
	s_mul_hi_u32 s16, s18, s16
	s_add_i32 s18, s18, s16
	s_mul_hi_u32 s16, s9, s18
	s_mul_i32 s18, s16, s8
	s_sub_i32 s9, s9, s18
	s_add_i32 s19, s16, 1
	s_sub_i32 s18, s9, s8
	s_cmp_ge_u32 s9, s8
	s_cselect_b32 s16, s19, s16
	s_cselect_b32 s9, s18, s9
	s_add_i32 s18, s16, 1
	s_cmp_ge_u32 s9, s8
	s_cselect_b32 s8, s18, s16
	s_xor_b32 s8, s8, s17
	s_sub_i32 s58, s8, s17
.LBB0_2:
	s_cmpk_gt_i32 s2, 0x4000
	s_cselect_b64 s[22:23], -1, 0
	v_and_b32_e32 v3, 0x3ff, v0
	v_bfe_u32 v2, v0, 10, 10
	s_movk_i32 s8, 0x4000
	s_and_b64 vcc, exec, s[22:23]
	s_cbranch_vccnz .LBB0_9
; %bb.3:
	v_lshlrev_b32_e32 v0, 9, v2
	v_lshl_add_u32 v4, v3, 3, v0
	v_cmp_gt_u32_e32 vcc, s8, v4
	s_and_saveexec_b64 s[8:9], vcc
	s_cbranch_execz .LBB0_8
; %bb.4:
	s_ashr_i32 s39, s38, 31
	v_lshlrev_b32_e32 v0, 1, v4
	v_mov_b32_e32 v1, 0
	v_lshlrev_b32_e32 v5, 4, v3
	v_lshl_add_u64 v[0:1], s[6:7], 0, v[0:1]
	s_lshl_b64 s[16:17], s[38:39], 1
	v_lshl_add_u32 v5, v2, 10, v5
	s_mov_b64 s[18:19], 0
	s_mov_b64 s[24:25], 0x4000
	s_movk_i32 s30, 0x1fff
                                        ; implicit-def: $sgpr26_sgpr27
	s_branch .LBB0_6
.LBB0_5:                                ;   in Loop: Header=BB0_6 Depth=1
	s_or_b64 exec, exec, s[28:29]
	s_and_b64 s[28:29], exec, s[26:27]
	s_or_b64 s[18:19], s[28:29], s[18:19]
	s_andn2_b64 exec, exec, s[18:19]
	s_cbranch_execz .LBB0_8
.LBB0_6:                                ; =>This Inner Loop Header: Depth=1
	v_cmp_gt_i32_e32 vcc, s2, v4
	s_or_b64 s[26:27], s[26:27], exec
	s_and_saveexec_b64 s[28:29], vcc
	s_cbranch_execz .LBB0_5
; %bb.7:                                ;   in Loop: Header=BB0_6 Depth=1
	v_lshl_add_u64 v[6:7], v[0:1], 0, s[16:17]
	global_load_dwordx4 v[8:11], v[0:1], off
	global_load_dwordx4 v[12:15], v[6:7], off
	v_cmp_lt_u32_e32 vcc, s30, v4
	v_add_u32_e32 v6, 0x2000, v4
	s_andn2_b64 s[26:27], s[26:27], exec
	s_and_b64 s[34:35], vcc, exec
	v_lshl_add_u64 v[0:1], v[0:1], 0, s[24:25]
	s_or_b64 s[26:27], s[26:27], s[34:35]
	v_mov_b32_e32 v4, v6
	s_waitcnt vmcnt(1)
	ds_write_b128 v5, v[8:11]
	s_waitcnt vmcnt(0)
	ds_write_b128 v5, v[12:15] offset:32768
	v_add_u32_e32 v5, 0x4000, v5
	s_branch .LBB0_5
.LBB0_8:
	s_or_b64 exec, exec, s[8:9]
	s_waitcnt lgkmcnt(0)
	s_barrier
.LBB0_9:
	s_cmp_lt_i32 s58, 1
	s_cbranch_scc1 .LBB0_54
; %bb.10:
	s_load_dwordx4 s[16:19], s[0:1], 0x38
	v_cmp_gt_u32_e32 vcc, s11, v2
	s_ashr_i32 s11, s10, 31
	s_cmp_gt_i32 s2, 0
	s_cselect_b64 s[26:27], -1, 0
	s_waitcnt lgkmcnt(0)
	s_ashr_i32 s37, s18, 31
	s_mov_b32 s36, s18
	v_lshlrev_b32_e32 v77, 3, v3
	s_ashr_i32 s39, s38, 31
	s_ashr_i32 s41, s19, 31
	s_mov_b32 s40, s19
	s_lshl_b64 s[18:19], s[36:37], 1
	v_lshl_add_u32 v78, v2, 9, v77
	s_add_u32 s18, s12, s18
	v_mov_b32_e32 v0, 0
	v_lshlrev_b32_e32 v52, 4, v3
	s_addc_u32 s19, s13, s19
	s_lshl_b64 s[36:37], s[40:41], 1
	v_lshlrev_b32_e32 v4, 1, v78
	v_mov_b32_e32 v5, v0
	v_mov_b32_e32 v53, v0
	v_lshl_add_u32 v76, v2, 1, s21
	s_movk_i32 s0, 0x4000
	s_add_u32 s36, s14, s36
	v_lshl_add_u64 v[54:55], s[6:7], 0, v[4:5]
	v_lshl_add_u64 v[56:57], s[4:5], 0, v[52:53]
	s_mov_b64 s[6:7], 0x400
	s_mov_b32 s25, 0
	v_cmp_gt_u32_e64 s[0:1], s0, v78
	v_cmp_eq_u32_e64 s[8:9], 63, v3
	v_cmp_eq_f32_e64 s[28:29], s16, 0
	v_cmp_neq_f32_e64 s[30:31], s17, 0
	v_cmp_eq_f32_e64 s[34:35], s17, 0
	s_addc_u32 s37, s15, s37
	s_lshl_b64 s[38:39], s[38:39], 1
	v_lshl_add_u32 v79, v2, 10, v52
	s_lshl_b64 s[40:41], s[10:11], 1
	s_ashr_i32 s21, s20, 31
	v_lshl_add_u64 v[58:59], v[56:57], 0, s[6:7]
	v_add_u32_e32 v60, 1, v76
	s_mov_b64 s[42:43], 0x4000
	s_movk_i32 s11, 0x1fff
	s_mov_b64 s[44:45], 0x800
	s_mov_b64 s[46:47], 0x8000
	s_movk_i32 s59, 0x7fff
	v_mov_b32_e32 v62, v76
	s_mov_b32 s60, 0
	s_branch .LBB0_13
.LBB0_11:                               ;   in Loop: Header=BB0_13 Depth=1
	v_bfe_u32 v2, v1, 16, 1
	v_add3_u32 v2, v2, v1, s59
	v_or_b32_e32 v3, 0x400000, v1
	v_cmp_u_f32_e64 s[6:7], v1, v1
	s_nop 1
	v_cndmask_b32_e64 v1, v2, v3, s[6:7]
	v_lshl_add_u64 v[2:3], v[64:65], 1, s[36:37]
	global_store_short_d16_hi v[2:3], v1, off offset:2
.LBB0_12:                               ;   in Loop: Header=BB0_13 Depth=1
	s_or_b64 exec, exec, s[50:51]
	s_add_i32 s60, s60, 1
	v_add_u32_e32 v62, s33, v62
	s_cmp_eq_u32 s60, s58
	v_add_u32_e32 v60, s33, v60
	s_cbranch_scc1 .LBB0_54
.LBB0_13:                               ; =>This Loop Header: Depth=1
                                        ;     Child Loop BB0_17 Depth 2
                                        ;       Child Loop BB0_21 Depth 3
                                        ;       Child Loop BB0_27 Depth 3
	s_mul_i32 s6, s60, s33
	v_add_u32_e32 v64, s6, v76
	v_cmp_gt_i32_e64 s[6:7], s3, v64
	s_and_b64 s[48:49], vcc, s[6:7]
	s_and_b64 s[6:7], s[26:27], exec
	s_cselect_b32 s6, 1, 0
	s_cmp_lg_u32 s6, 1
	v_or_b32_e32 v53, 1, v64
	s_cbranch_scc1 .LBB0_33
; %bb.14:                               ;   in Loop: Header=BB0_13 Depth=1
	v_ashrrev_i32_e32 v63, 31, v62
	v_mov_b32_e32 v1, s20
	v_cmp_gt_i64_e64 s[6:7], s[20:21], v[62:63]
	v_mov_b32_e32 v3, s21
	v_ashrrev_i32_e32 v61, 31, v60
	v_cndmask_b32_e64 v2, v1, v62, s[6:7]
	v_cndmask_b32_e64 v4, v3, v63, s[6:7]
	v_mad_u64_u32 v[66:67], s[6:7], s40, v2, v[56:57]
	v_cmp_gt_i64_e64 s[6:7], s[20:21], v[60:61]
	v_mul_lo_u32 v5, s41, v2
	v_mul_lo_u32 v4, s40, v4
	v_cndmask_b32_e64 v1, v1, v60, s[6:7]
	v_cndmask_b32_e64 v2, v3, v61, s[6:7]
	v_mul_lo_u32 v2, s40, v2
	v_mul_lo_u32 v3, s41, v1
	v_mad_u64_u32 v[68:69], s[6:7], s40, v1, v[58:59]
	v_min_i32_e32 v1, s20, v64
	v_add3_u32 v69, v3, v69, v2
	v_mad_i64_i32 v[2:3], s[6:7], v1, s10, 0
	v_min_i32_e32 v1, s20, v53
	v_lshl_add_u64 v[70:71], v[2:3], 1, s[4:5]
	v_mad_i64_i32 v[2:3], s[6:7], v1, s10, 0
	v_lshl_add_u64 v[72:73], v[2:3], 1, s[4:5]
	v_mov_b32_e32 v1, v0
	v_mov_b32_e32 v2, v0
	v_mov_b32_e32 v3, v0
	v_add3_u32 v67, v5, v67, v4
	s_mov_b32 s24, 0
	v_mov_b64_e32 v[74:75], v[54:55]
	v_mov_b64_e32 v[18:19], v[2:3]
	v_mov_b64_e32 v[16:17], v[0:1]
	v_mov_b64_e32 v[14:15], v[2:3]
	v_mov_b64_e32 v[12:13], v[0:1]
	v_mov_b64_e32 v[10:11], v[2:3]
	v_mov_b64_e32 v[8:9], v[0:1]
	v_mov_b64_e32 v[6:7], v[2:3]
	v_mov_b64_e32 v[4:5], v[0:1]
	s_branch .LBB0_17
.LBB0_15:                               ;   in Loop: Header=BB0_17 Depth=2
	s_or_b64 exec, exec, s[52:53]
	s_waitcnt vmcnt(1) lgkmcnt(1)
	v_mfma_f32_4x4x4_16b_bf16 v[16:19], v[24:25], v[28:29], v[16:19]
	s_waitcnt vmcnt(0)
	v_mfma_f32_4x4x4_16b_bf16 v[12:15], v[24:25], v[36:37], v[12:15]
	s_waitcnt lgkmcnt(0)
	v_mfma_f32_4x4x4_16b_bf16 v[8:11], v[32:33], v[28:29], v[8:11]
	v_mfma_f32_4x4x4_16b_bf16 v[2:5], v[32:33], v[36:37], v[4:7]
	v_mfma_f32_4x4x4_16b_bf16 v[16:19], v[26:27], v[30:31], v[16:19]
	v_mfma_f32_4x4x4_16b_bf16 v[12:15], v[26:27], v[38:39], v[12:15]
	v_mfma_f32_4x4x4_16b_bf16 v[8:11], v[34:35], v[30:31], v[8:11]
	v_mfma_f32_4x4x4_16b_bf16 v[2:5], v[34:35], v[38:39], v[2:5]
	v_mfma_f32_4x4x4_16b_bf16 v[16:19], v[20:21], v[40:41], v[16:19]
	v_mfma_f32_4x4x4_16b_bf16 v[12:15], v[20:21], v[48:49], v[12:15]
	v_mfma_f32_4x4x4_16b_bf16 v[6:9], v[44:45], v[40:41], v[8:11]
	v_mfma_f32_4x4x4_16b_bf16 v[2:5], v[44:45], v[48:49], v[2:5]
	v_mfma_f32_4x4x4_16b_bf16 v[16:19], v[22:23], v[42:43], v[16:19]
	v_mfma_f32_4x4x4_16b_bf16 v[12:15], v[22:23], v[50:51], v[12:15]
	v_mfma_f32_4x4x4_16b_bf16 v[8:11], v[46:47], v[42:43], v[6:9]
	v_mfma_f32_4x4x4_16b_bf16 v[4:7], v[46:47], v[50:51], v[2:5]
.LBB0_16:                               ;   in Loop: Header=BB0_17 Depth=2
	s_or_b64 exec, exec, s[50:51]
	s_addk_i32 s24, 0x4000
	v_lshl_add_u64 v[74:75], v[74:75], 0, s[46:47]
	v_lshl_add_u64 v[66:67], v[66:67], 0, s[46:47]
	s_cmp_ge_i32 s24, s2
	v_lshl_add_u64 v[68:69], v[68:69], 0, s[46:47]
	s_cbranch_scc1 .LBB0_34
.LBB0_17:                               ;   Parent Loop BB0_13 Depth=1
                                        ; =>  This Loop Header: Depth=2
                                        ;       Child Loop BB0_21 Depth 3
                                        ;       Child Loop BB0_27 Depth 3
	s_and_b64 s[6:7], exec, s[22:23]
	s_cselect_b32 s6, 1, 0
	s_cmp_lg_u32 s6, 1
	s_cbranch_scc1 .LBB0_24
; %bb.18:                               ;   in Loop: Header=BB0_17 Depth=2
	s_barrier
	s_and_saveexec_b64 s[50:51], s[0:1]
	s_cbranch_execz .LBB0_23
; %bb.19:                               ;   in Loop: Header=BB0_17 Depth=2
	s_mov_b64 s[52:53], 0
	v_mov_b32_e32 v1, v79
	v_mov_b64_e32 v[2:3], v[74:75]
	v_mov_b32_e32 v20, v78
                                        ; implicit-def: $sgpr54_sgpr55
	s_branch .LBB0_21
.LBB0_20:                               ;   in Loop: Header=BB0_21 Depth=3
	s_or_b64 exec, exec, s[56:57]
	s_and_b64 s[6:7], exec, s[54:55]
	s_or_b64 s[52:53], s[6:7], s[52:53]
	s_andn2_b64 exec, exec, s[52:53]
	s_cbranch_execz .LBB0_23
.LBB0_21:                               ;   Parent Loop BB0_13 Depth=1
                                        ;     Parent Loop BB0_17 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	v_add_u32_e32 v21, s24, v20
	v_cmp_gt_i32_e64 s[6:7], s2, v21
	s_or_b64 s[54:55], s[54:55], exec
	s_and_saveexec_b64 s[56:57], s[6:7]
	s_cbranch_execz .LBB0_20
; %bb.22:                               ;   in Loop: Header=BB0_21 Depth=3
	v_lshl_add_u64 v[22:23], v[2:3], 0, s[38:39]
	global_load_dwordx4 v[24:27], v[2:3], off
	global_load_dwordx4 v[28:31], v[22:23], off
	v_cmp_lt_u32_e64 s[6:7], s11, v20
	v_add_u32_e32 v21, 0x2000, v20
	s_andn2_b64 s[54:55], s[54:55], exec
	s_and_b64 s[6:7], s[6:7], exec
	v_lshl_add_u64 v[2:3], v[2:3], 0, s[42:43]
	s_or_b64 s[54:55], s[54:55], s[6:7]
	v_mov_b32_e32 v20, v21
	s_waitcnt vmcnt(1)
	ds_write_b128 v1, v[24:27]
	s_waitcnt vmcnt(0)
	ds_write_b128 v1, v[28:31] offset:32768
	v_add_u32_e32 v1, 0x4000, v1
	s_branch .LBB0_20
.LBB0_23:                               ;   in Loop: Header=BB0_17 Depth=2
	s_or_b64 exec, exec, s[50:51]
	s_waitcnt lgkmcnt(0)
	s_barrier
.LBB0_24:                               ;   in Loop: Header=BB0_17 Depth=2
	s_and_saveexec_b64 s[50:51], s[48:49]
	s_cbranch_execz .LBB0_16
; %bb.25:                               ;   in Loop: Header=BB0_17 Depth=2
	s_sub_i32 s6, s2, s24
	s_min_i32 s54, s6, 0x4000
	s_ashr_i32 s7, s54, 31
	s_lshr_b32 s7, s7, 22
	s_add_i32 s7, s54, s7
	s_and_b32 s52, s7, 0xfffffc00
	s_cmpk_lt_i32 s6, 0x400
	s_cbranch_scc1 .LBB0_28
; %bb.26:                               ;   in Loop: Header=BB0_17 Depth=2
	s_mov_b32 s6, 0
	v_mov_b64_e32 v[2:3], v[68:69]
	v_mov_b64_e32 v[20:21], v[66:67]
	v_mov_b32_e32 v1, v52
.LBB0_27:                               ;   Parent Loop BB0_13 Depth=1
                                        ;     Parent Loop BB0_17 Depth=2
                                        ; =>    This Inner Loop Header: Depth=3
	global_load_dwordx4 v[22:25], v[20:21], off nt
	global_load_dwordx4 v[26:29], v[2:3], off offset:-1024 nt
	global_load_dwordx4 v[30:33], v[20:21], off offset:1024 nt
	global_load_dwordx4 v[34:37], v[2:3], off nt
	ds_read_b128 v[46:49], v1 offset:32768
	ds_read_b128 v[80:83], v1 offset:33792
	ds_read_b128 v[38:41], v1
	ds_read_b128 v[42:45], v1 offset:1024
	s_addk_i32 s6, 0x400
	v_add_u32_e32 v1, 0x800, v1
	v_lshl_add_u64 v[20:21], v[20:21], 0, s[44:45]
	s_cmp_ge_i32 s6, s52
	v_lshl_add_u64 v[2:3], v[2:3], 0, s[44:45]
	s_waitcnt vmcnt(3) lgkmcnt(1)
	v_mfma_f32_4x4x4_16b_bf16 v[16:19], v[38:39], v[22:23], v[16:19]
	s_waitcnt vmcnt(2)
	v_mfma_f32_4x4x4_16b_bf16 v[12:15], v[38:39], v[26:27], v[12:15]
	v_mfma_f32_4x4x4_16b_bf16 v[8:11], v[46:47], v[22:23], v[8:11]
	v_mfma_f32_4x4x4_16b_bf16 v[4:7], v[46:47], v[26:27], v[4:7]
	v_mfma_f32_4x4x4_16b_bf16 v[16:19], v[40:41], v[24:25], v[16:19]
	v_mfma_f32_4x4x4_16b_bf16 v[12:15], v[40:41], v[28:29], v[12:15]
	v_mfma_f32_4x4x4_16b_bf16 v[8:11], v[48:49], v[24:25], v[8:11]
	v_mfma_f32_4x4x4_16b_bf16 v[4:7], v[48:49], v[28:29], v[4:7]
	s_waitcnt vmcnt(1) lgkmcnt(0)
	v_mfma_f32_4x4x4_16b_bf16 v[16:19], v[42:43], v[30:31], v[16:19]
	s_waitcnt vmcnt(0)
	v_mfma_f32_4x4x4_16b_bf16 v[12:15], v[42:43], v[34:35], v[12:15]
	v_mfma_f32_4x4x4_16b_bf16 v[8:11], v[80:81], v[30:31], v[8:11]
	v_mfma_f32_4x4x4_16b_bf16 v[4:7], v[80:81], v[34:35], v[4:7]
	v_mfma_f32_4x4x4_16b_bf16 v[16:19], v[44:45], v[32:33], v[16:19]
	v_mfma_f32_4x4x4_16b_bf16 v[12:15], v[44:45], v[36:37], v[12:15]
	v_mfma_f32_4x4x4_16b_bf16 v[8:11], v[82:83], v[32:33], v[8:11]
	v_mfma_f32_4x4x4_16b_bf16 v[4:7], v[82:83], v[36:37], v[4:7]
	s_cbranch_scc0 .LBB0_27
.LBB0_28:                               ;   in Loop: Header=BB0_17 Depth=2
	s_cmp_lt_i32 s52, s54
	s_cbranch_scc0 .LBB0_16
; %bb.29:                               ;   in Loop: Header=BB0_17 Depth=2
	v_add_u32_e32 v2, s52, v77
	v_cmp_gt_i32_e64 s[6:7], s54, v2
	v_mov_b32_e32 v20, 0
	v_ashrrev_i32_e32 v3, 31, v2
	v_lshl_add_u32 v1, s52, 1, v52
	v_mov_b32_e32 v24, 0
	v_mov_b32_e32 v25, 0
	v_mov_b32_e32 v26, 0
	v_mov_b32_e32 v27, 0
	v_mov_b32_e32 v32, 0
	v_mov_b32_e32 v33, 0
	v_mov_b32_e32 v34, 0
	v_mov_b32_e32 v35, 0
	v_mov_b32_e32 v28, 0
	v_mov_b32_e32 v29, 0
	v_mov_b32_e32 v30, 0
	v_mov_b32_e32 v31, 0
	v_mov_b32_e32 v36, 0
	v_mov_b32_e32 v37, 0
	v_mov_b32_e32 v38, 0
	v_mov_b32_e32 v39, 0
	s_and_saveexec_b64 s[52:53], s[6:7]
	s_cbranch_execz .LBB0_31
; %bb.30:                               ;   in Loop: Header=BB0_17 Depth=2
	s_lshl_b64 s[6:7], s[24:25], 1
	v_lshl_add_u64 v[22:23], v[70:71], 0, s[6:7]
	v_lshlrev_b64 v[24:25], 1, v[2:3]
	v_lshl_add_u64 v[22:23], v[22:23], 0, v[24:25]
	v_lshl_add_u64 v[26:27], v[72:73], 0, s[6:7]
	v_lshl_add_u64 v[24:25], v[26:27], 0, v[24:25]
	global_load_dwordx4 v[28:31], v[22:23], off nt
	global_load_dwordx4 v[36:39], v[24:25], off nt
	ds_read_b128 v[24:27], v1
	ds_read_b128 v[32:35], v1 offset:32768
.LBB0_31:                               ;   in Loop: Header=BB0_17 Depth=2
	s_or_b64 exec, exec, s[52:53]
	v_add_u32_e32 v21, 0x200, v2
	v_cmp_gt_i32_e64 s[6:7], s54, v21
	v_mov_b32_e32 v21, 0
	v_mov_b32_e32 v22, 0
	v_mov_b32_e32 v23, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v40, 0
	v_mov_b32_e32 v41, 0
	v_mov_b32_e32 v42, 0
	v_mov_b32_e32 v43, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	s_and_saveexec_b64 s[52:53], s[6:7]
	s_cbranch_execz .LBB0_15
; %bb.32:                               ;   in Loop: Header=BB0_17 Depth=2
	s_lshl_b64 s[6:7], s[24:25], 1
	v_lshl_add_u64 v[20:21], v[70:71], 0, s[6:7]
	v_lshlrev_b64 v[2:3], 1, v[2:3]
	v_lshl_add_u64 v[20:21], v[20:21], 0, v[2:3]
	v_lshl_add_u64 v[22:23], v[72:73], 0, s[6:7]
	v_lshl_add_u64 v[2:3], v[22:23], 0, v[2:3]
	global_load_dwordx4 v[40:43], v[20:21], off offset:1024 nt
	global_load_dwordx4 v[48:51], v[2:3], off offset:1024 nt
	ds_read_b128 v[20:23], v1 offset:1024
	ds_read_b128 v[44:47], v1 offset:33792
	s_branch .LBB0_15
.LBB0_33:                               ;   in Loop: Header=BB0_13 Depth=1
	v_mov_b32_e32 v1, v0
	v_mov_b32_e32 v2, v0
	v_mov_b32_e32 v3, v0
	v_mov_b64_e32 v[6:7], v[2:3]
	v_mov_b64_e32 v[4:5], v[0:1]
	v_mov_b64_e32 v[10:11], v[2:3]
	v_mov_b64_e32 v[8:9], v[0:1]
	v_mov_b64_e32 v[14:15], v[2:3]
	v_mov_b64_e32 v[12:13], v[0:1]
	v_mov_b64_e32 v[18:19], v[2:3]
	v_mov_b64_e32 v[16:17], v[0:1]
.LBB0_34:                               ;   in Loop: Header=BB0_13 Depth=1
	s_and_saveexec_b64 s[50:51], s[48:49]
	s_cbranch_execz .LBB0_12
; %bb.35:                               ;   in Loop: Header=BB0_13 Depth=1
	v_add_f32_dpp v1, v17, v16 row_shl:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_add_f32_dpp v1, v18, v1 row_shl:2 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_add_f32_dpp v1, v19, v1 row_shl:3 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_add_f32_dpp v1, v1, v1 row_shl:4 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_add_f32_dpp v1, v1, v1 row_shl:8 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_mov_b32_dpp v1, v1 row_shr:15 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_add_f32_dpp v1, v1, v1 row_bcast:15 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_mov_b32_dpp v2, v1 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_and_saveexec_b64 s[48:49], s[8:9]
	s_cbranch_execz .LBB0_39
; %bb.36:                               ;   in Loop: Header=BB0_13 Depth=1
	v_add_f32_e32 v1, v1, v2
	s_and_b64 s[6:7], s[30:31], exec
	v_mul_f32_e32 v1, s16, v1
	s_cselect_b32 s6, 1, 0
	v_ashrrev_i32_e32 v65, 31, v64
	s_cmp_lg_u32 s6, 1
	v_cndmask_b32_e64 v1, v1, 0, s[28:29]
	s_cbranch_scc1 .LBB0_38
; %bb.37:                               ;   in Loop: Header=BB0_13 Depth=1
	v_lshl_add_u64 v[2:3], v[64:65], 1, s[12:13]
	global_load_ushort v2, v[2:3], off
	s_waitcnt vmcnt(0)
	v_lshlrev_b32_e32 v2, 16, v2
	v_mul_f32_e32 v2, s17, v2
	v_add_f32_e32 v1, v1, v2
.LBB0_38:                               ;   in Loop: Header=BB0_13 Depth=1
	v_bfe_u32 v2, v1, 16, 1
	v_add3_u32 v2, v2, v1, s59
	v_or_b32_e32 v3, 0x400000, v1
	v_cmp_u_f32_e64 s[6:7], v1, v1
	s_nop 1
	v_cndmask_b32_e64 v1, v2, v3, s[6:7]
	v_lshl_add_u64 v[2:3], v[64:65], 1, s[14:15]
	global_store_short_d16_hi v[2:3], v1, off
.LBB0_39:                               ;   in Loop: Header=BB0_13 Depth=1
	s_or_b64 exec, exec, s[48:49]
	v_add_f32_dpp v1, v13, v12 row_shl:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
	v_cmp_gt_i32_e64 s[6:7], s3, v53
	s_and_b64 s[48:49], s[8:9], s[6:7]
	v_add_f32_dpp v1, v14, v1 row_shl:2 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_add_f32_dpp v1, v15, v1 row_shl:3 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_add_f32_dpp v1, v1, v1 row_shl:4 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_add_f32_dpp v1, v1, v1 row_shl:8 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_mov_b32_dpp v1, v1 row_shr:15 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_add_f32_dpp v1, v1, v1 row_bcast:15 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_mov_b32_dpp v2, v1 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_and_saveexec_b64 s[52:53], s[48:49]
	s_cbranch_execz .LBB0_45
; %bb.40:                               ;   in Loop: Header=BB0_13 Depth=1
	s_and_b64 s[6:7], s[34:35], exec
	s_cselect_b32 s6, 1, 0
	s_cmp_lg_u32 s6, 1
	s_mov_b64 s[6:7], -1
	s_cbranch_scc1 .LBB0_42
; %bb.41:                               ;   in Loop: Header=BB0_13 Depth=1
	v_ashrrev_i32_e32 v65, 31, v64
	s_mov_b64 s[6:7], 0
.LBB0_42:                               ;   in Loop: Header=BB0_13 Depth=1
	v_add_f32_e32 v1, v1, v2
	s_and_b64 s[6:7], s[6:7], exec
	v_mul_f32_e32 v1, s16, v1
	s_cselect_b32 s6, 1, 0
	s_cmp_lg_u32 s6, 1
	v_cndmask_b32_e64 v1, v1, 0, s[28:29]
	s_cbranch_scc1 .LBB0_44
; %bb.43:                               ;   in Loop: Header=BB0_13 Depth=1
	v_ashrrev_i32_e32 v65, 31, v64
	v_lshl_add_u64 v[2:3], v[64:65], 1, s[12:13]
	global_load_ushort v2, v[2:3], off offset:2
	s_waitcnt vmcnt(0)
	v_lshlrev_b32_e32 v2, 16, v2
	v_mul_f32_e32 v2, s17, v2
	v_add_f32_e32 v1, v1, v2
.LBB0_44:                               ;   in Loop: Header=BB0_13 Depth=1
	v_bfe_u32 v2, v1, 16, 1
	v_add3_u32 v2, v2, v1, s59
	v_or_b32_e32 v3, 0x400000, v1
	v_cmp_u_f32_e64 s[6:7], v1, v1
	s_nop 1
	v_cndmask_b32_e64 v1, v2, v3, s[6:7]
	v_lshl_add_u64 v[2:3], v[64:65], 1, s[14:15]
	global_store_short_d16_hi v[2:3], v1, off offset:2
.LBB0_45:                               ;   in Loop: Header=BB0_13 Depth=1
	s_or_b64 exec, exec, s[52:53]
	v_add_f32_dpp v1, v9, v8 row_shl:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_add_f32_dpp v1, v10, v1 row_shl:2 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_add_f32_dpp v1, v11, v1 row_shl:3 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_add_f32_dpp v1, v1, v1 row_shl:4 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_add_f32_dpp v1, v1, v1 row_shl:8 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_mov_b32_dpp v1, v1 row_shr:15 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_add_f32_dpp v1, v1, v1 row_bcast:15 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_mov_b32_dpp v2, v1 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_and_saveexec_b64 s[52:53], s[8:9]
	s_cbranch_execz .LBB0_49
; %bb.46:                               ;   in Loop: Header=BB0_13 Depth=1
	v_add_f32_e32 v1, v1, v2
	s_and_b64 s[6:7], s[30:31], exec
	v_mul_f32_e32 v1, s16, v1
	s_cselect_b32 s6, 1, 0
	v_ashrrev_i32_e32 v65, 31, v64
	s_cmp_lg_u32 s6, 1
	v_cndmask_b32_e64 v1, v1, 0, s[28:29]
	s_cbranch_scc1 .LBB0_48
; %bb.47:                               ;   in Loop: Header=BB0_13 Depth=1
	v_lshl_add_u64 v[2:3], v[64:65], 1, s[18:19]
	global_load_ushort v2, v[2:3], off
	s_waitcnt vmcnt(0)
	v_lshlrev_b32_e32 v2, 16, v2
	v_mul_f32_e32 v2, s17, v2
	v_add_f32_e32 v1, v1, v2
.LBB0_48:                               ;   in Loop: Header=BB0_13 Depth=1
	v_bfe_u32 v2, v1, 16, 1
	v_add3_u32 v2, v2, v1, s59
	v_or_b32_e32 v3, 0x400000, v1
	v_cmp_u_f32_e64 s[6:7], v1, v1
	s_nop 1
	v_cndmask_b32_e64 v1, v2, v3, s[6:7]
	v_lshl_add_u64 v[2:3], v[64:65], 1, s[36:37]
	global_store_short_d16_hi v[2:3], v1, off
.LBB0_49:                               ;   in Loop: Header=BB0_13 Depth=1
	s_or_b64 exec, exec, s[52:53]
	v_add_f32_dpp v1, v5, v4 row_shl:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_add_f32_dpp v1, v6, v1 row_shl:2 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_add_f32_dpp v1, v7, v1 row_shl:3 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_add_f32_dpp v1, v1, v1 row_shl:4 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_add_f32_dpp v1, v1, v1 row_shl:8 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_mov_b32_dpp v1, v1 row_shr:15 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_add_f32_dpp v1, v1, v1 row_bcast:15 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_nop 1
	v_mov_b32_dpp v2, v1 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1
	s_and_b64 exec, exec, s[48:49]
	s_cbranch_execz .LBB0_12
; %bb.50:                               ;   in Loop: Header=BB0_13 Depth=1
	s_and_b64 s[6:7], s[34:35], exec
	s_cselect_b32 s6, 1, 0
	s_cmp_lg_u32 s6, 1
	s_mov_b64 s[6:7], -1
	s_cbranch_scc1 .LBB0_52
; %bb.51:                               ;   in Loop: Header=BB0_13 Depth=1
	v_ashrrev_i32_e32 v65, 31, v64
	s_mov_b64 s[6:7], 0
.LBB0_52:                               ;   in Loop: Header=BB0_13 Depth=1
	v_add_f32_e32 v1, v1, v2
	s_and_b64 s[6:7], s[6:7], exec
	v_mul_f32_e32 v1, s16, v1
	s_cselect_b32 s6, 1, 0
	s_cmp_lg_u32 s6, 1
	v_cndmask_b32_e64 v1, v1, 0, s[28:29]
	s_cbranch_scc1 .LBB0_11
; %bb.53:                               ;   in Loop: Header=BB0_13 Depth=1
	v_ashrrev_i32_e32 v65, 31, v64
	v_lshl_add_u64 v[2:3], v[64:65], 1, s[18:19]
	global_load_ushort v2, v[2:3], off offset:2
	s_waitcnt vmcnt(0)
	v_lshlrev_b32_e32 v2, 16, v2
	v_mul_f32_e32 v2, s17, v2
	v_add_f32_e32 v1, v1, v2
	s_branch .LBB0_11
.LBB0_54:
	s_endpgm
.Lfunc_end0:
	.size	wvSplitK_vllm_bf16_tn_n2_y2u2_gfx942, .Lfunc_end0-wvSplitK_vllm_bf16_tn_n2_y2u2_gfx942
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel wvSplitK_vllm_bf16_tn_n2_y2u2_gfx942
		.amdhsa_group_segment_fixed_size 65536
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 72
		.amdhsa_user_sgpr_count 16
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 14
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 1
		.amdhsa_next_free_vgpr 97
		.amdhsa_next_free_sgpr 96
		.amdhsa_accum_offset 84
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
                                        ; -- End function
	.set .LwvSplitK_vllm_bf16_tn_n2_y2u2_gfx942.num_vgpr, 84
	.set .LwvSplitK_vllm_bf16_tn_n2_y2u2_gfx942.num_agpr, 0
	.set .LwvSplitK_vllm_bf16_tn_n2_y2u2_gfx942.numbered_sgpr, 61
	.set .LwvSplitK_vllm_bf16_tn_n2_y2u2_gfx942.num_named_barrier, 0
	.set .LwvSplitK_vllm_bf16_tn_n2_y2u2_gfx942.private_seg_size, 0
	.set .LwvSplitK_vllm_bf16_tn_n2_y2u2_gfx942.uses_vcc, 1
	.set .LwvSplitK_vllm_bf16_tn_n2_y2u2_gfx942.uses_flat_scratch, 0
	.set .LwvSplitK_vllm_bf16_tn_n2_y2u2_gfx942.has_dyn_sized_stack, 0
	.set .LwvSplitK_vllm_bf16_tn_n2_y2u2_gfx942.has_recursion, 0
	.set .LwvSplitK_vllm_bf16_tn_n2_y2u2_gfx942.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 3564
; TotalNumSgprs: 67
; NumVgprs: 84
; NumAgprs: 0
; TotalNumVgprs: 84
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 65536 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 12
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 97
; AccumOffset: 84
; Occupancy: 4
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 16
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 1
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 20
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.text
	.p2alignl 6, 3212836864
	.fill 256, 4, 3212836864
	.section	.AMDGPU.gpr_maximums,"",@progbits
	.set amdgpu.max_num_vgpr, 0
	.set amdgpu.max_num_agpr, 0
	.set amdgpu.max_num_sgpr, 0
	.set amdgpu.max_num_named_barrier, 0
	.text
	.type	__hip_cuid_ac649c77c1c4a16d,@object ; @__hip_cuid_ac649c77c1c4a16d
	.section	.bss,"aw",@nobits
	.globl	__hip_cuid_ac649c77c1c4a16d
__hip_cuid_ac649c77c1c4a16d:
	.byte	0                               ; 0x0
	.size	__hip_cuid_ac649c77c1c4a16d, 1

	.ident	"AMD clang version 24.0.0git (https://github.com/ROCm/llvm-project.git d6f6cb691863e9258034ab48c1dfce21689d5606)"
	.section	".note.GNU-stack","",@progbits
	.addrsig
	.addrsig_sym __hip_cuid_ac649c77c1c4a16d
	.amdgpu_metadata
---
custom.config:
  Source:
    Origin: vllm
    Repository: "https://github.com/vllm-project/vllm"
  Version: 7e8f855cd08588859790d3ba0ae602149aad6999
  Features:
    SupportsUserArgs: false
    SupportsBias: false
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
    UseBias: 0
    Activation: False
    UseScaleAlphaVec: 0
  CustomKernel:
    args: [ { type: int32, semantic: SizeSum },
            { type: int32, semantic: SizeFree0 },
            { type: address, semantic: AddressA },
            { type: address, semantic: AddressB },
            { type: int32, semantic: ComputeUnits },
            { type: int32, semantic: SizeFree1 },
            { type: int32, semantic: StrideA0 },
            { type: int32, semantic: StrideB0 },
            { type: address, semantic: AddressC },
            { type: address, semantic: AddressD },
            { type: float32, semantic: Alpha },
            { type: float32, semantic: Beta },
            { type: int32, semantic: StrideC0 },
            { type: int32, semantic: StrideD0 } ]
    macrotile: [64, 16, 8]
    threads: [64, 16, 1]
    grid: [ComputeUnits, One, One]
    uniformSummationOrder: true
  MatrixInstruction: [16, 16, 16, 1]
  EnableMatrixInstruction: True
  MIWaveTile: [1, 1]
  AssertSummationElementMultiple: 8
  AssertSizeEqual: { 1: 2, 2: 1 }
  AssertStrideAEqual: { 0: 1 }
  AssertStrideBEqual: { 0: 1 }
  AssertStrideCEqual: { 0: 1 }
  AssertStrideDEqual: { 0: 1 }
  StaggerU: 0
  WavefrontSize: 64
amdhsa.kernels:
  - .agpr_count:     0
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
      - .actual_access:  read_only
        .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     by_value
      - .offset:         36
        .size:           4
        .value_kind:     by_value
      - .address_space:  global
        .offset:         40
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         48
        .size:           8
        .value_kind:     global_buffer
      - .offset:         56
        .size:           4
        .value_kind:     by_value
      - .offset:         60
        .size:           4
        .value_kind:     by_value
      - .offset:         64
        .size:           4
        .value_kind:     by_value
      - .offset:         68
        .size:           4
        .value_kind:     by_value
    .group_segment_fixed_size: 65536
    .kernarg_segment_align: 8
    .kernarg_segment_size: 72
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 1024
    .name:           wvSplitK_vllm_bf16_tn_n2_y2u2_gfx942
    .private_segment_fixed_size: 0
    .sgpr_count:     67
    .sgpr_spill_count: 0
    .symbol:         wvSplitK_vllm_bf16_tn_n2_y2u2_gfx942.kd
    .vgpr_count:     84
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   amdgcn-amd-amdhsa--gfx942
amdhsa.version:
  - 1
  - 1
...

	.end_amdgpu_metadata
