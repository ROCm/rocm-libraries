	.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
	.amdhsa_code_object_version 4
	.text
	.protected	wvSplitKrc_vllm_bf16_tn_n16_k512 ; -- Begin function wvSplitKrc_vllm_bf16_tn_n16_k512
	.globl	wvSplitKrc_vllm_bf16_tn_n16_k512
	.p2align	8
	.type	wvSplitKrc_vllm_bf16_tn_n16_k512,@function
wvSplitKrc_vllm_bf16_tn_n16_k512:       ; @wvSplitKrc_vllm_bf16_tn_n16_k512
; %bb.0:
	s_load_dwordx2 s[18:19], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	s_add_i32 s4, s19, 63
	s_ashr_i32 s5, s4, 31
	s_lshr_b32 s5, s5, 26
	s_add_i32 s4, s4, s5
	s_and_b32 s12, s4, 0xffffffc0
	v_cvt_f32_u32_e32 v1, s12
	s_lshr_b32 s4, s4, 6
	s_mul_i32 s3, s4, s3
	s_sub_i32 s4, 0, s12
	v_rcp_iflag_f32_e32 v1, v1
	s_add_i32 s3, s3, s2
	s_lshl_b32 s3, s3, 6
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
	s_lshl_b32 s2, s20, 9
	s_cmp_ge_u32 s2, s18
	s_cbranch_scc1 .LBB0_59
; %bb.1:
	v_bfe_u32 v69, v0, 10, 10
	v_lshlrev_b32_e32 v1, 4, v69
	v_and_or_b32 v1, v1, 48, s3
	v_mad_u64_u32 v[2:3], s[4:5], v1, s4, 0
	v_mul_lo_u32 v2, v3, s12
	s_load_dwordx8 s[4:11], s[0:1], 0x40
	v_sub_u32_e32 v1, v1, v2
	v_subrev_u32_e32 v2, s12, v1
	v_cmp_le_u32_e32 vcc, s12, v1
	v_and_b32_e32 v68, 0x3ff, v0
	s_mov_b32 s16, s19
	v_cndmask_b32_e32 v1, v1, v2, vcc
	v_subrev_u32_e32 v2, s12, v1
	v_cmp_le_u32_e32 vcc, s12, v1
	v_mul_u32_u24_e32 v71, 0x4100, v69
	s_cmpk_lg_i32 s2, 0xfe00
	v_cndmask_b32_e32 v70, v1, v2, vcc
	v_lshrrev_b32_e32 v72, 2, v68
	s_cbranch_scc0 .LBB0_15
; %bb.2:
	s_load_dwordx4 s[12:15], s[0:1], 0x8
	v_lshlrev_b32_e32 v79, 3, v68
	v_and_b32_e32 v0, 0x1f8, v79
	v_lshrrev_b32_e32 v74, 6, v68
	v_or_b32_e32 v73, s2, v0
	s_add_i32 s2, s18, -8
	v_or_b32_e32 v62, v70, v74
	s_add_i32 s3, s19, -1
	v_min_u32_e32 v64, s2, v73
	v_mov_b32_e32 v65, 0
	v_min_u32_e32 v3, s3, v62
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[52:53], v[64:65], 1, s[12:13]
	v_mad_u64_u32 v[0:1], s[12:13], v3, s5, 0
	s_ashr_i32 s11, s5, 31
	v_mov_b32_e32 v2, v1
	v_mad_u64_u32 v[2:3], s[12:13], v3, s11, v[2:3]
	v_mov_b32_e32 v1, v2
	v_lshl_add_u64 v[4:5], v[0:1], 1, v[52:53]
	v_add_u32_e32 v0, 1, v62
	v_min_u32_e32 v3, s3, v0
	v_mad_u64_u32 v[0:1], s[12:13], v3, s5, 0
	v_mov_b32_e32 v2, v1
	v_mad_u64_u32 v[2:3], s[12:13], v3, s11, v[2:3]
	v_mov_b32_e32 v1, v2
	v_lshl_add_u64 v[6:7], v[0:1], 1, v[52:53]
	global_load_dwordx4 v[8:11], v[4:5], off nt
	global_load_dwordx4 v[0:3], v[6:7], off nt
	v_add_u32_e32 v4, 2, v62
	v_min_u32_e32 v7, s3, v4
	v_mad_u64_u32 v[4:5], s[12:13], v7, s5, 0
	v_mov_b32_e32 v6, v5
	v_mad_u64_u32 v[6:7], s[12:13], v7, s11, v[6:7]
	v_mov_b32_e32 v5, v6
	v_lshl_add_u64 v[12:13], v[4:5], 1, v[52:53]
	v_add_u32_e32 v4, 3, v62
	v_min_u32_e32 v7, s3, v4
	v_mad_u64_u32 v[4:5], s[12:13], v7, s5, 0
	v_mov_b32_e32 v6, v5
	v_mad_u64_u32 v[6:7], s[12:13], v7, s11, v[6:7]
	v_mov_b32_e32 v5, v6
	v_lshl_add_u64 v[14:15], v[4:5], 1, v[52:53]
	global_load_dwordx4 v[16:19], v[12:13], off nt
	global_load_dwordx4 v[4:7], v[14:15], off nt
	v_add_u32_e32 v12, 4, v62
	v_min_u32_e32 v15, s3, v12
	v_mad_u64_u32 v[12:13], s[12:13], v15, s5, 0
	v_mov_b32_e32 v14, v13
	v_mad_u64_u32 v[14:15], s[12:13], v15, s11, v[14:15]
	v_mov_b32_e32 v13, v14
	v_lshl_add_u64 v[20:21], v[12:13], 1, v[52:53]
	v_add_u32_e32 v12, 5, v62
	v_min_u32_e32 v15, s3, v12
	v_mad_u64_u32 v[12:13], s[12:13], v15, s5, 0
	v_mov_b32_e32 v14, v13
	v_mad_u64_u32 v[14:15], s[12:13], v15, s11, v[14:15]
	v_mov_b32_e32 v13, v14
	v_lshl_add_u64 v[22:23], v[12:13], 1, v[52:53]
	global_load_dwordx4 v[24:27], v[20:21], off nt
	global_load_dwordx4 v[12:15], v[22:23], off nt
	v_add_u32_e32 v20, 6, v62
	v_min_u32_e32 v23, s3, v20
	v_mad_u64_u32 v[20:21], s[12:13], v23, s5, 0
	v_mov_b32_e32 v22, v21
	v_mad_u64_u32 v[22:23], s[12:13], v23, s11, v[22:23]
	v_mov_b32_e32 v21, v22
	v_lshl_add_u64 v[28:29], v[20:21], 1, v[52:53]
	v_add_u32_e32 v20, 7, v62
	v_min_u32_e32 v23, s3, v20
	v_mad_u64_u32 v[20:21], s[12:13], v23, s5, 0
	v_mov_b32_e32 v22, v21
	v_mad_u64_u32 v[22:23], s[12:13], v23, s11, v[22:23]
	v_mov_b32_e32 v21, v22
	v_lshl_add_u64 v[30:31], v[20:21], 1, v[52:53]
	global_load_dwordx4 v[32:35], v[28:29], off nt
	global_load_dwordx4 v[20:23], v[30:31], off nt
	v_add_u32_e32 v28, 8, v62
	v_min_u32_e32 v31, s3, v28
	v_mad_u64_u32 v[28:29], s[12:13], v31, s5, 0
	v_mov_b32_e32 v30, v29
	v_mad_u64_u32 v[30:31], s[12:13], v31, s11, v[30:31]
	v_mov_b32_e32 v29, v30
	v_lshl_add_u64 v[36:37], v[28:29], 1, v[52:53]
	v_add_u32_e32 v28, 9, v62
	v_min_u32_e32 v31, s3, v28
	v_mad_u64_u32 v[28:29], s[12:13], v31, s5, 0
	v_mov_b32_e32 v30, v29
	v_mad_u64_u32 v[30:31], s[12:13], v31, s11, v[30:31]
	v_mov_b32_e32 v29, v30
	v_lshl_add_u64 v[38:39], v[28:29], 1, v[52:53]
	global_load_dwordx4 v[40:43], v[36:37], off nt
	global_load_dwordx4 v[28:31], v[38:39], off nt
	v_add_u32_e32 v36, 10, v62
	v_min_u32_e32 v39, s3, v36
	v_mad_u64_u32 v[36:37], s[12:13], v39, s5, 0
	v_mov_b32_e32 v38, v37
	v_mad_u64_u32 v[38:39], s[12:13], v39, s11, v[38:39]
	v_mov_b32_e32 v37, v38
	v_lshl_add_u64 v[44:45], v[36:37], 1, v[52:53]
	v_add_u32_e32 v36, 11, v62
	v_min_u32_e32 v39, s3, v36
	v_mad_u64_u32 v[36:37], s[12:13], v39, s5, 0
	v_mov_b32_e32 v38, v37
	v_mad_u64_u32 v[38:39], s[12:13], v39, s11, v[38:39]
	v_mov_b32_e32 v37, v38
	v_lshl_add_u64 v[46:47], v[36:37], 1, v[52:53]
	global_load_dwordx4 v[48:51], v[44:45], off nt
	global_load_dwordx4 v[36:39], v[46:47], off nt
	v_add_u32_e32 v44, 12, v62
	v_min_u32_e32 v47, s3, v44
	v_mad_u64_u32 v[44:45], s[12:13], v47, s5, 0
	v_mov_b32_e32 v46, v45
	v_mad_u64_u32 v[46:47], s[12:13], v47, s11, v[46:47]
	v_mov_b32_e32 v45, v46
	v_lshl_add_u64 v[54:55], v[44:45], 1, v[52:53]
	v_add_u32_e32 v44, 13, v62
	v_min_u32_e32 v47, s3, v44
	v_mad_u64_u32 v[44:45], s[12:13], v47, s5, 0
	v_mov_b32_e32 v46, v45
	v_mad_u64_u32 v[46:47], s[12:13], v47, s11, v[46:47]
	v_mov_b32_e32 v45, v46
	v_lshl_add_u64 v[60:61], v[44:45], 1, v[52:53]
	global_load_dwordx4 v[56:59], v[54:55], off nt
	global_load_dwordx4 v[44:47], v[60:61], off nt
	v_add_u32_e32 v54, 14, v62
	v_min_u32_e32 v61, s3, v54
	v_mad_u64_u32 v[54:55], s[12:13], v61, s5, 0
	v_mov_b32_e32 v60, v55
	v_mad_u64_u32 v[60:61], s[12:13], v61, s11, v[60:61]
	v_mov_b32_e32 v55, v60
	v_lshl_add_u64 v[66:67], v[54:55], 1, v[52:53]
	v_add_u32_e32 v54, 15, v62
	v_min_u32_e32 v61, s3, v54
	v_mad_u64_u32 v[54:55], s[12:13], v61, s5, 0
	v_mov_b32_e32 v60, v55
	v_mad_u64_u32 v[60:61], s[12:13], v61, s11, v[60:61]
	v_mov_b32_e32 v55, v60
	v_lshl_add_u64 v[76:77], v[54:55], 1, v[52:53]
	global_load_dwordx4 v[60:63], v[66:67], off nt
	global_load_dwordx4 v[52:55], v[76:77], off nt
	s_lshl_b32 s3, s6, 1
	s_or_b32 s3, s3, s14
	s_and_b32 s3, s3, 15
	s_cmp_lg_u32 s3, 0
	s_cselect_b64 s[12:13], -1, 0
	s_add_i32 s3, s4, -1
	s_mul_i32 s5, s6, s3
	s_add_i32 s5, s5, s2
	v_lshrrev_b32_e32 v75, 2, v68
	v_and_b32_e32 v76, 3, v69
	s_movk_i32 s2, 0xf0
	v_and_or_b32 v66, v75, s2, v76
	v_mul_lo_u32 v78, s6, v66
	v_add_u32_e32 v66, v64, v78
	v_mov_b32_e32 v67, v65
	s_movk_i32 s2, 0x410
	v_mov_b32_e32 v65, 0x10400
	v_min_u32_e32 v66, s5, v66
	v_mad_u32_u24 v76, v76, s2, v65
	v_lshl_add_u64 v[66:67], v[66:67], 1, s[14:15]
	s_and_b64 vcc, exec, s[12:13]
	v_lshl_add_u32 v77, v79, 1, v76
	s_cbranch_vccz .LBB0_32
; %bb.3:
	global_load_dwordx4 v[80:83], v[66:67], off
	s_waitcnt vmcnt(0)
	ds_write_b128 v77, v[80:83]
	s_cbranch_execnz .LBB0_5
.LBB0_4:
	v_readfirstlane_b32 s2, v76
	s_mov_b32 m0, s2
	s_nop 0
	global_load_lds_dwordx4 v[66:67], off
.LBB0_5:
	s_lshl_b32 s6, s6, 2
	v_add_u32_e32 v65, s6, v78
	v_add_u32_e32 v66, v64, v65
	v_min_u32_e32 v66, s5, v66
	v_mov_b32_e32 v67, 0
	v_cndmask_b32_e64 v78, 0, 1, s[12:13]
	v_cmp_ne_u32_e64 s[2:3], 1, v78
	s_andn2_b64 vcc, exec, s[12:13]
	v_lshl_add_u64 v[66:67], v[66:67], 1, s[14:15]
	s_cbranch_vccnz .LBB0_33
; %bb.6:
	global_load_dwordx4 v[78:81], v[66:67], off
	s_waitcnt vmcnt(0)
	ds_write_b128 v77, v[78:81] offset:4160
	s_cbranch_execnz .LBB0_8
.LBB0_7:
	v_add_u32_e32 v78, 0x1040, v76
	s_nop 0
	v_readfirstlane_b32 s11, v78
	s_mov_b32 m0, s11
	s_nop 0
	global_load_lds_dwordx4 v[66:67], off
.LBB0_8:
	v_add_u32_e32 v65, s6, v65
	v_add_u32_e32 v66, v64, v65
	v_min_u32_e32 v66, s5, v66
	v_mov_b32_e32 v67, 0
	s_and_b64 vcc, exec, s[2:3]
	v_lshl_add_u64 v[66:67], v[66:67], 1, s[14:15]
	s_cbranch_vccnz .LBB0_34
; %bb.9:
	global_load_dwordx4 v[78:81], v[66:67], off
	s_waitcnt vmcnt(0)
	ds_write_b128 v77, v[78:81] offset:8320
	s_cbranch_execnz .LBB0_11
.LBB0_10:
	v_add_u32_e32 v78, 0x2080, v76
	s_nop 0
	v_readfirstlane_b32 s11, v78
	s_mov_b32 m0, s11
	s_nop 0
	global_load_lds_dwordx4 v[66:67], off
.LBB0_11:
	v_add3_u32 v64, v65, s6, v64
	v_min_u32_e32 v64, s5, v64
	v_mov_b32_e32 v65, 0
	s_and_b64 vcc, exec, s[2:3]
	v_lshl_add_u64 v[64:65], v[64:65], 1, s[14:15]
	s_cbranch_vccnz .LBB0_35
; %bb.12:
	global_load_dwordx4 v[78:81], v[64:65], off
	s_waitcnt vmcnt(0)
	ds_write_b128 v77, v[78:81] offset:12480
	s_cbranch_execnz .LBB0_14
.LBB0_13:
	v_add_u32_e32 v66, 0x30c0, v76
	s_nop 0
	v_readfirstlane_b32 s2, v66
	s_mov_b32 m0, s2
	s_nop 0
	global_load_lds_dwordx4 v[64:65], off
.LBB0_14:
	v_lshlrev_b32_e32 v64, 4, v68
	v_and_b32_e32 v64, 0x3f0, v64
	v_cmp_gt_u32_e32 vcc, s18, v73
	v_mul_u32_u24_e32 v65, 0x410, v74
	v_add3_u32 v64, v71, v64, v65
	s_waitcnt vmcnt(0)
	v_cndmask_b32_e32 v3, 0, v3, vcc
	v_cndmask_b32_e32 v2, 0, v2, vcc
	v_cndmask_b32_e32 v1, 0, v1, vcc
	v_cndmask_b32_e32 v0, 0, v0, vcc
	ds_write_b128 v64, v[0:3] offset:1040
	v_cndmask_b32_e32 v3, 0, v19, vcc
	v_cndmask_b32_e32 v2, 0, v18, vcc
	v_cndmask_b32_e32 v1, 0, v17, vcc
	v_cndmask_b32_e32 v0, 0, v16, vcc
	ds_write_b128 v64, v[0:3] offset:2080
	v_cndmask_b32_e32 v3, 0, v7, vcc
	v_cndmask_b32_e32 v2, 0, v6, vcc
	v_cndmask_b32_e32 v1, 0, v5, vcc
	v_cndmask_b32_e32 v0, 0, v4, vcc
	ds_write_b128 v64, v[0:3] offset:3120
	v_cndmask_b32_e32 v3, 0, v27, vcc
	v_cndmask_b32_e32 v2, 0, v26, vcc
	v_cndmask_b32_e32 v1, 0, v25, vcc
	v_cndmask_b32_e32 v0, 0, v24, vcc
	ds_write_b128 v64, v[0:3] offset:4160
	v_cndmask_b32_e32 v3, 0, v15, vcc
	v_cndmask_b32_e32 v2, 0, v14, vcc
	v_cndmask_b32_e32 v1, 0, v13, vcc
	v_cndmask_b32_e32 v0, 0, v12, vcc
	ds_write_b128 v64, v[0:3] offset:5200
	v_cndmask_b32_e32 v3, 0, v35, vcc
	v_cndmask_b32_e32 v2, 0, v34, vcc
	v_cndmask_b32_e32 v1, 0, v33, vcc
	v_cndmask_b32_e32 v0, 0, v32, vcc
	ds_write_b128 v64, v[0:3] offset:6240
	v_cndmask_b32_e32 v3, 0, v23, vcc
	v_cndmask_b32_e32 v2, 0, v22, vcc
	v_cndmask_b32_e32 v1, 0, v21, vcc
	v_cndmask_b32_e32 v0, 0, v20, vcc
	ds_write_b128 v64, v[0:3] offset:7280
	v_cndmask_b32_e32 v3, 0, v43, vcc
	v_cndmask_b32_e32 v2, 0, v42, vcc
	v_cndmask_b32_e32 v1, 0, v41, vcc
	v_cndmask_b32_e32 v0, 0, v40, vcc
	ds_write_b128 v64, v[0:3] offset:8320
	v_cndmask_b32_e32 v3, 0, v31, vcc
	v_cndmask_b32_e32 v2, 0, v30, vcc
	v_cndmask_b32_e32 v1, 0, v29, vcc
	v_cndmask_b32_e32 v0, 0, v28, vcc
	ds_write_b128 v64, v[0:3] offset:9360
	v_cndmask_b32_e32 v3, 0, v51, vcc
	v_cndmask_b32_e32 v2, 0, v50, vcc
	v_cndmask_b32_e32 v1, 0, v49, vcc
	v_cndmask_b32_e32 v0, 0, v48, vcc
	ds_write_b128 v64, v[0:3] offset:10400
	v_cndmask_b32_e32 v3, 0, v39, vcc
	v_cndmask_b32_e32 v2, 0, v38, vcc
	v_cndmask_b32_e32 v1, 0, v37, vcc
	v_cndmask_b32_e32 v0, 0, v36, vcc
	ds_write_b128 v64, v[0:3] offset:11440
	v_cndmask_b32_e32 v3, 0, v59, vcc
	v_cndmask_b32_e32 v2, 0, v58, vcc
	v_cndmask_b32_e32 v1, 0, v57, vcc
	v_cndmask_b32_e32 v0, 0, v56, vcc
	ds_write_b128 v64, v[0:3] offset:12480
	v_cndmask_b32_e32 v3, 0, v47, vcc
	v_cndmask_b32_e32 v2, 0, v46, vcc
	v_cndmask_b32_e32 v1, 0, v45, vcc
	v_cndmask_b32_e32 v0, 0, v44, vcc
	ds_write_b128 v64, v[0:3] offset:13520
	v_cndmask_b32_e32 v3, 0, v63, vcc
	v_cndmask_b32_e32 v2, 0, v62, vcc
	v_cndmask_b32_e32 v1, 0, v61, vcc
	v_cndmask_b32_e32 v0, 0, v60, vcc
	v_cndmask_b32_e32 v11, 0, v11, vcc
	v_cndmask_b32_e32 v10, 0, v10, vcc
	v_cndmask_b32_e32 v9, 0, v9, vcc
	v_cndmask_b32_e32 v8, 0, v8, vcc
	ds_write_b128 v64, v[0:3] offset:14560
	v_cndmask_b32_e32 v3, 0, v55, vcc
	v_cndmask_b32_e32 v2, 0, v54, vcc
	v_cndmask_b32_e32 v1, 0, v53, vcc
	v_cndmask_b32_e32 v0, 0, v52, vcc
	ds_write_b128 v64, v[8:11]
	ds_write_b128 v64, v[0:3] offset:15600
	s_branch .LBB0_17
.LBB0_15:
                                        ; implicit-def: $vgpr75
	s_cbranch_execz .LBB0_17
; %bb.16:
	v_mov_b32_e32 v75, v72
.LBB0_17:
	v_and_b32_e32 v9, 15, v68
	v_mul_u32_u24_e32 v4, 0x410, v9
	v_and_b32_e32 v0, 0x3f0, v68
	s_mov_b32 s2, 0x10400
	v_add3_u32 v18, v4, v0, s2
	;;#ASMSTART
	s_waitcnt 0
	;;#ASMEND
	s_waitcnt lgkmcnt(0)
	s_barrier
	ds_read_b128 v[0:3], v18
	v_and_b32_e32 v8, 0xfc, v75
	v_lshlrev_b32_e32 v5, 2, v8
	v_add3_u32 v19, v71, v4, v5
	ds_read_b128 v[4:7], v18 offset:64
	ds_read_b128 v[10:13], v19
	ds_read_b128 v[14:17], v19 offset:64
	s_waitcnt lgkmcnt(1)
	v_mfma_f32_16x16x32_bf16 a[0:3], v[0:3], v[10:13], 0
	ds_read_b128 v[0:3], v18 offset:128
	ds_read_b128 v[10:13], v18 offset:192
	s_waitcnt lgkmcnt(2)
	v_mfma_f32_16x16x32_bf16 a[0:3], v[4:7], v[14:17], a[0:3]
	ds_read_b128 v[4:7], v19 offset:128
	ds_read_b128 v[14:17], v19 offset:192
	s_waitcnt lgkmcnt(1)
	v_mfma_f32_16x16x32_bf16 a[0:3], v[0:3], v[4:7], a[0:3]
	ds_read_b128 v[0:3], v18 offset:256
	ds_read_b128 v[4:7], v18 offset:320
	s_waitcnt lgkmcnt(2)
	v_mfma_f32_16x16x32_bf16 a[0:3], v[10:13], v[14:17], a[0:3]
	ds_read_b128 v[10:13], v19 offset:256
	ds_read_b128 v[14:17], v19 offset:320
	s_waitcnt lgkmcnt(1)
	v_mfma_f32_16x16x32_bf16 a[0:3], v[0:3], v[10:13], a[0:3]
	ds_read_b128 v[0:3], v18 offset:384
	ds_read_b128 v[10:13], v18 offset:448
	s_waitcnt lgkmcnt(2)
	v_mfma_f32_16x16x32_bf16 a[0:3], v[4:7], v[14:17], a[0:3]
	ds_read_b128 v[4:7], v19 offset:384
	ds_read_b128 v[14:17], v19 offset:448
	s_waitcnt lgkmcnt(1)
	v_mfma_f32_16x16x32_bf16 a[0:3], v[0:3], v[4:7], a[0:3]
	ds_read_b128 v[0:3], v18 offset:512
	ds_read_b128 v[4:7], v18 offset:576
	s_waitcnt lgkmcnt(2)
	v_mfma_f32_16x16x32_bf16 a[0:3], v[10:13], v[14:17], a[0:3]
	ds_read_b128 v[10:13], v19 offset:512
	ds_read_b128 v[14:17], v19 offset:576
	s_waitcnt lgkmcnt(1)
	v_mfma_f32_16x16x32_bf16 a[0:3], v[0:3], v[10:13], a[0:3]
	ds_read_b128 v[0:3], v18 offset:640
	ds_read_b128 v[10:13], v18 offset:704
	s_waitcnt lgkmcnt(2)
	v_mfma_f32_16x16x32_bf16 a[0:3], v[4:7], v[14:17], a[0:3]
	ds_read_b128 v[4:7], v19 offset:640
	ds_read_b128 v[14:17], v19 offset:704
	s_waitcnt lgkmcnt(1)
	v_mfma_f32_16x16x32_bf16 a[0:3], v[0:3], v[4:7], a[0:3]
	ds_read_b128 v[0:3], v18 offset:768
	ds_read_b128 v[4:7], v18 offset:832
	s_waitcnt lgkmcnt(2)
	v_mfma_f32_16x16x32_bf16 a[0:3], v[10:13], v[14:17], a[0:3]
	ds_read_b128 v[10:13], v19 offset:768
	ds_read_b128 v[14:17], v19 offset:832
	s_waitcnt lgkmcnt(1)
	v_mfma_f32_16x16x32_bf16 a[0:3], v[0:3], v[10:13], a[0:3]
	ds_read_b128 v[0:3], v18 offset:896
	ds_read_b128 v[10:13], v18 offset:960
	s_waitcnt lgkmcnt(2)
	v_mfma_f32_16x16x32_bf16 a[0:3], v[4:7], v[14:17], a[0:3]
	ds_read_b128 v[4:7], v19 offset:896
	ds_read_b128 v[14:17], v19 offset:960
	s_waitcnt lgkmcnt(1)
	v_mfma_f32_16x16x32_bf16 a[0:3], v[0:3], v[4:7], a[0:3]
	v_or_b32_e32 v0, v70, v9
	v_cmp_gt_u32_e32 vcc, s19, v0
	s_waitcnt lgkmcnt(0)
	v_mfma_f32_16x16x32_bf16 a[0:3], v[10:13], v[14:17], a[0:3]
	s_and_saveexec_b64 s[2:3], vcc
	s_cbranch_execz .LBB0_59
; %bb.18:
	s_load_dwordx4 s[12:15], s[0:1], 0x30
	s_add_i32 s2, s18, 0x1ff
	s_ashr_i32 s3, s2, 31
	s_lshr_b32 s3, s3, 23
	s_add_i32 s2, s2, s3
	s_ashr_i32 s17, s19, 31
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v2, s14
	v_mov_b32_e32 v3, s15
	s_ashr_i32 s5, s2, 9
	s_lshl_b64 s[14:15], s[16:17], 4
	s_lshr_b64 s[2:3], s[16:17], 28
	s_mul_i32 s2, s2, s20
	s_mul_hi_u32 s3, s14, s20
	v_lshlrev_b32_e32 v1, 2, v68
	s_add_i32 s3, s3, s2
	s_mul_i32 s2, s14, s20
	v_and_b32_e32 v1, 0xfc, v1
	s_lshl_b64 s[2:3], s[2:3], 2
	v_lshl_or_b32 v4, v70, 4, v1
	s_add_u32 s2, s12, s2
	v_ashrrev_i32_e32 v5, 31, v4
	s_addc_u32 s3, s13, s3
	v_mul_lo_u32 v1, v8, s19
	v_lshl_add_u64 v[6:7], v[4:5], 2, s[2:3]
	v_ashrrev_i32_e32 v1, 2, v1
	global_store_dwordx2 v[6:7], a[0:1], off sc1
	global_store_dwordx2 v[6:7], a[2:3], off offset:8 sc1
	v_add_u32_e32 v6, v1, v0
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
	s_add_i32 s2, s18, 0x3fe
	s_cmpk_gt_u32 s2, 0x3fe
	v_mov_b32_e32 v9, 0
	s_cselect_b64 s[18:19], -1, 0
	s_cmpk_lt_u32 s2, 0x3ff
	v_lshlrev_b32_e32 v10, 10, v69
	global_store_dword v[2:3], v9, off
	s_cbranch_scc1 .LBB0_26
; %bb.20:
	s_max_u32 s11, s6, 1
	v_lshlrev_b32_e32 v1, 10, v69
	s_cmp_lt_u32 s5, 8
	s_mov_b32 s24, 0
	s_cbranch_scc1 .LBB0_23
; %bb.21:
	s_lshl_b32 s22, s11, 12
	v_lshl_add_u64 v[2:3], v[4:5], 2, s[12:13]
	s_lshl_b64 s[2:3], s[16:17], 9
	s_and_b32 s25, s22, 0x38000
	s_lshl_b64 s[22:23], s[16:17], 6
	s_and_b32 s24, s11, 56
	s_mov_b32 s26, 0
.LBB0_22:                               ; =>This Inner Loop Header: Depth=1
	v_add_u32_e32 v11, s26, v1
	v_add_u32_e32 v14, 0x1000, v11
	v_readfirstlane_b32 s27, v11
	v_add_u32_e32 v15, 0x2000, v11
	v_readfirstlane_b32 s28, v14
	s_mov_b32 m0, s27
	v_lshl_add_u64 v[6:7], v[2:3], 0, s[22:23]
	v_add_u32_e32 v16, 0x3000, v11
	v_readfirstlane_b32 s29, v15
	global_load_lds_dwordx4 v[2:3], off
	s_mov_b32 m0, s28
	v_lshl_add_u64 v[12:13], v[6:7], 0, s[22:23]
	v_add_u32_e32 v17, 0x4000, v11
	v_readfirstlane_b32 s30, v16
	global_load_lds_dwordx4 v[6:7], off
	s_mov_b32 m0, s29
	v_add_u32_e32 v18, 0x5000, v11
	v_lshl_add_u64 v[14:15], v[12:13], 0, s[22:23]
	v_readfirstlane_b32 s31, v17
	global_load_lds_dwordx4 v[12:13], off
	s_mov_b32 m0, s30
	v_add_u32_e32 v19, 0x6000, v11
	v_readfirstlane_b32 s33, v18
	v_lshl_add_u64 v[16:17], v[14:15], 0, s[22:23]
	global_load_lds_dwordx4 v[14:15], off
	s_mov_b32 m0, s31
	v_add_u32_e32 v11, 0x7000, v11
	v_readfirstlane_b32 s34, v19
	v_lshl_add_u64 v[6:7], v[16:17], 0, s[22:23]
	global_load_lds_dwordx4 v[16:17], off
	s_mov_b32 m0, s33
	v_readfirstlane_b32 s35, v11
	v_lshl_add_u64 v[12:13], v[6:7], 0, s[22:23]
	global_load_lds_dwordx4 v[6:7], off
	s_mov_b32 m0, s34
	v_lshl_add_u64 v[14:15], v[12:13], 0, s[22:23]
	global_load_lds_dwordx4 v[12:13], off
	s_mov_b32 m0, s35
	s_add_i32 s26, s26, 0x8000
	global_load_lds_dwordx4 v[14:15], off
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
	s_lshl_b64 s[2:3], s[2:3], 6
	s_add_u32 s2, s12, s2
	s_addc_u32 s3, s13, s3
	v_lshl_add_u32 v1, s24, 12, v1
	v_lshl_add_u64 v[2:3], v[4:5], 2, s[2:3]
	s_lshl_b64 s[2:3], s[16:17], 6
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
	v_lshlrev_b32_e32 v9, 16, v2
.LBB0_28:
	;;#ASMSTART
	s_waitcnt vmcnt(0)
	;;#ASMEND
	s_andn2_b64 vcc, exec, s[18:19]
	s_cbranch_vccnz .LBB0_36
; %bb.29:
	v_lshlrev_b32_e32 v2, 10, v69
	v_mov_b32_e32 v6, 0
	v_lshl_add_u32 v11, v68, 4, v2
	s_max_u32 s11, s6, 1
	v_mov_b32_e32 v7, v6
	v_mov_b32_e32 v2, v6
	v_mov_b32_e32 v3, v6
.LBB0_30:                               ; =>This Inner Loop Header: Depth=1
	ds_read_b128 v[12:15], v11
	s_add_i32 s11, s11, -1
	v_add_u32_e32 v11, 0x1000, v11
	s_cmp_lg_u32 s11, 0
	s_waitcnt lgkmcnt(0)
	v_pk_add_f32 v[2:3], v[2:3], v[14:15]
	v_pk_add_f32 v[6:7], v[6:7], v[12:13]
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
	v_lshl_add_u32 v11, v68, 4, v10
	s_sub_i32 s11, s5, s6
	s_mov_b32 s12, s6
.LBB0_38:                               ; =>This Loop Header: Depth=1
                                        ;     Child Loop BB0_39 Depth 2
                                        ;     Child Loop BB0_41 Depth 2
	s_min_u32 s13, s5, s11
	;;#ASMSTART
	s_waitcnt lgkmcnt(0)
	;;#ASMEND
	v_med3_u32 v12, s13, 1, 40
	s_mov_b32 s16, 0
	v_readfirstlane_b32 s13, v12
	v_mov_b32_e32 v12, v10
.LBB0_39:                               ;   Parent Loop BB0_38 Depth=1
                                        ; =>  This Inner Loop Header: Depth=2
	s_add_i32 s17, s12, s16
	s_mul_i32 s19, s15, s17
	s_mul_hi_u32 s21, s14, s17
	v_readfirstlane_b32 s20, v12
	s_mul_i32 s18, s14, s17
	s_add_i32 s19, s21, s19
	v_lshl_add_u64 v[14:15], s[18:19], 2, v[4:5]
	s_mov_b32 m0, s20
	s_add_i32 s16, s16, 1
	global_load_lds_dwordx4 v[14:15], off
	s_cmp_lg_u32 s13, s16
	v_add_u32_e32 v12, 0x1000, v12
	s_cbranch_scc1 .LBB0_39
; %bb.40:                               ;   in Loop: Header=BB0_38 Depth=1
	;;#ASMSTART
	s_waitcnt vmcnt(0)
	;;#ASMEND
	v_mov_b32_e32 v12, v11
.LBB0_41:                               ;   Parent Loop BB0_38 Depth=1
                                        ; =>  This Inner Loop Header: Depth=2
	ds_read_b128 v[14:17], v12
	s_add_i32 s13, s13, -1
	v_add_u32_e32 v12, 0x1000, v12
	s_cmp_lg_u32 s13, 0
	s_waitcnt lgkmcnt(0)
	v_pk_add_f32 v[2:3], v[2:3], v[16:17]
	v_pk_add_f32 v[6:7], v[6:7], v[14:15]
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
	v_cndmask_b32_e64 v10, 0, 1, s[0:1]
	v_lshl_add_u64 v[0:1], s[14:15], 0, v[0:1]
	v_cmp_gt_i32_e32 vcc, s4, v8
	v_cmp_ne_u32_e64 s[0:1], 1, v10
	s_and_saveexec_b64 s[12:13], vcc
	s_cbranch_execz .LBB0_47
; %bb.44:
	s_and_b64 vcc, exec, s[0:1]
	v_mul_f32_e32 v6, s9, v6
	s_cbranch_vccnz .LBB0_46
; %bb.45:
	v_mad_i64_i32 v[10:11], s[14:15], v8, s7, 0
	v_lshl_add_u64 v[10:11], v[10:11], 1, v[4:5]
	global_load_ushort v10, v[10:11], off
	s_waitcnt vmcnt(0)
	v_lshlrev_b32_e32 v10, 16, v10
	v_mul_f32_e32 v10, s10, v10
	v_add_f32_e32 v6, v6, v10
.LBB0_46:
	v_add_f32_e32 v10, v9, v6
	v_cndmask_b32_e64 v6, v10, v6, s[2:3]
	v_mad_i64_i32 v[10:11], s[14:15], v8, s8, 0
	v_cvt_pk_bf16_f32 v6, v6, s0
	v_lshl_add_u64 v[10:11], v[10:11], 1, v[0:1]
	global_store_short v[10:11], v6, off
.LBB0_47:
	s_or_b64 exec, exec, s[12:13]
	v_or_b32_e32 v6, 1, v8
	v_cmp_gt_i32_e32 vcc, s4, v6
	s_and_saveexec_b64 s[12:13], vcc
	s_cbranch_execz .LBB0_51
; %bb.48:
	s_and_b64 vcc, exec, s[0:1]
	v_mul_f32_e32 v7, s9, v7
	s_cbranch_vccnz .LBB0_50
; %bb.49:
	v_mad_i64_i32 v[10:11], s[14:15], v6, s7, 0
	v_lshl_add_u64 v[10:11], v[10:11], 1, v[4:5]
	global_load_ushort v10, v[10:11], off
	s_waitcnt vmcnt(0)
	v_lshlrev_b32_e32 v10, 16, v10
	v_mul_f32_e32 v10, s10, v10
	v_add_f32_e32 v7, v7, v10
.LBB0_50:
	v_add_f32_e32 v10, v9, v7
	v_cndmask_b32_e64 v7, v10, v7, s[2:3]
	v_cvt_pk_bf16_f32 v10, v7, s0
	v_mad_i64_i32 v[6:7], s[14:15], v6, s8, 0
	v_lshl_add_u64 v[6:7], v[6:7], 1, v[0:1]
	global_store_short v[6:7], v10, off
.LBB0_51:
	s_or_b64 exec, exec, s[12:13]
	v_or_b32_e32 v6, 2, v8
	v_cmp_gt_i32_e32 vcc, s4, v6
	s_and_saveexec_b64 s[12:13], vcc
	s_cbranch_execz .LBB0_55
; %bb.52:
	s_and_b64 vcc, exec, s[0:1]
	v_mul_f32_e32 v2, s9, v2
	s_cbranch_vccnz .LBB0_54
; %bb.53:
	v_mad_i64_i32 v[10:11], s[14:15], v6, s7, 0
	v_lshl_add_u64 v[10:11], v[10:11], 1, v[4:5]
	global_load_ushort v7, v[10:11], off
	s_waitcnt vmcnt(0)
	v_lshlrev_b32_e32 v7, 16, v7
	v_mul_f32_e32 v7, s10, v7
	v_add_f32_e32 v2, v2, v7
.LBB0_54:
	v_add_f32_e32 v7, v9, v2
	v_cndmask_b32_e64 v2, v7, v2, s[2:3]
	v_mad_i64_i32 v[6:7], s[14:15], v6, s8, 0
	v_cvt_pk_bf16_f32 v2, v2, s0
	v_lshl_add_u64 v[6:7], v[6:7], 1, v[0:1]
	global_store_short v[6:7], v2, off
.LBB0_55:
	s_or_b64 exec, exec, s[12:13]
	v_or_b32_e32 v2, 3, v8
	v_cmp_gt_i32_e32 vcc, s4, v2
	s_and_b64 exec, exec, vcc
	s_cbranch_execz .LBB0_59
; %bb.56:
	s_and_b64 vcc, exec, s[0:1]
	v_mul_f32_e32 v3, s9, v3
	s_cbranch_vccnz .LBB0_58
; %bb.57:
	v_mad_i64_i32 v[6:7], s[0:1], v2, s7, 0
	v_lshl_add_u64 v[4:5], v[6:7], 1, v[4:5]
	global_load_ushort v4, v[4:5], off
	s_waitcnt vmcnt(0)
	v_lshlrev_b32_e32 v4, 16, v4
	v_mul_f32_e32 v4, s10, v4
	v_add_f32_e32 v3, v3, v4
.LBB0_58:
	v_add_f32_e32 v4, v9, v3
	v_cndmask_b32_e64 v3, v4, v3, s[2:3]
	v_cvt_pk_bf16_f32 v4, v3, s0
	v_mad_i64_i32 v[2:3], s[0:1], v2, s8, 0
	v_lshl_add_u64 v[0:1], v[2:3], 1, v[0:1]
	global_store_short v[0:1], v4, off
.LBB0_59:
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel wvSplitKrc_vllm_bf16_tn_n16_k512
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
.Lfunc_end0:
	.size	wvSplitKrc_vllm_bf16_tn_n16_k512, .Lfunc_end0-wvSplitKrc_vllm_bf16_tn_n16_k512
                                        ; -- End function
	.set wvSplitKrc_vllm_bf16_tn_n16_k512.num_vgpr, 84
	.set wvSplitKrc_vllm_bf16_tn_n16_k512.num_agpr, 4
	.set wvSplitKrc_vllm_bf16_tn_n16_k512.numbered_sgpr, 36
	.set wvSplitKrc_vllm_bf16_tn_n16_k512.num_named_barrier, 0
	.set wvSplitKrc_vllm_bf16_tn_n16_k512.private_seg_size, 0
	.set wvSplitKrc_vllm_bf16_tn_n16_k512.uses_vcc, 1
	.set wvSplitKrc_vllm_bf16_tn_n16_k512.uses_flat_scratch, 0
	.set wvSplitKrc_vllm_bf16_tn_n16_k512.has_dyn_sized_stack, 0
	.set wvSplitKrc_vllm_bf16_tn_n16_k512.has_recursion, 0
	.set wvSplitKrc_vllm_bf16_tn_n16_k512.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 4124
; TotalNumSgprs: 42
; NumVgprs: 84
; NumAgprs: 4
; TotalNumVgprs: 88
; ScratchSize: 0
; MemoryBound: 1
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 163840 bytes/workgroup (compile time only)
; SGPRBlocks: 12
; VGPRBlocks: 32
; NumSGPRsForWavesPerEU: 102
; NumVGPRsForWavesPerEU: 257
; AccumOffset: 84
; Occupancy: 1
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 1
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
	.text
	.type	__hip_cuid_c2f148b94de1262e,@object ; @__hip_cuid_c2f148b94de1262e
	.section	.bss,"aw",@nobits
	.globl	__hip_cuid_c2f148b94de1262e
__hip_cuid_c2f148b94de1262e:
	.byte	0                               ; 0x0
	.size	__hip_cuid_c2f148b94de1262e, 1

	.ident	"AMD clang version 22.0.0git (https://github.com/RadeonOpenCompute/llvm-project roc-7.2.4 26084 f58b06dce1f9c15707c5f808fd002e18c2accf7e)"
	.section	".note.GNU-stack","",@progbits
	.addrsig
	.addrsig_sym __hip_cuid_c2f148b94de1262e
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
    macrotile: [64, 16, 512]
    threads: [64, 4, 1]
    grid: [TilesX, TilesK, One]
    workspaceType: TilesKPartials
    workspaceSizePerElemC: 4
    uniformSummationOrder: true
  MatrixInstruction: [16, 16, 32, 1]
  EnableMatrixInstruction: True
  MIWaveTile: [2, 1]
  AssertFree0ElementMultiple: 16
  AssertSummationElementMultiple: 8
  AssertSizeEqual: { 2: 1 }
  AssertSizeLessThan: { 0: 102401, 1: 17 }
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
    .name:           wvSplitKrc_vllm_bf16_tn_n16_k512
    .private_segment_fixed_size: 0
    .sgpr_count:     42
    .sgpr_spill_count: 0
    .symbol:         wvSplitKrc_vllm_bf16_tn_n16_k512.kd
    .vgpr_count:     88
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   amdgcn-amd-amdhsa--gfx950
amdhsa.version:
  - 1
  - 1
...

	.end_amdgpu_metadata
