; Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
; SPDX-License-Identifier: MIT
;
; Fixture of benchmarks.common.conv_health.allocation (tests/test_conv_instance_allocation.py).
;
; A sampled gfx950 dgrad implicit-GEMM kernel (K-outer LDS, uniform-K decode,
; cshuffle epilogue), lowered at the llvm22 flavor and reduced with llvm-reduce
; while one compiler build kept spilling a piece of a split scalar register
; tuple and reloading lanes it never stored. It is not a kernel any more: it
; compiles, and nothing should launch it. The compiler builds that lose lanes
; in it are recorded in conv_instance_allocation_validated.json; every build
; spills and reloads scalar tuples in it, which is what the planted-fault
; validation needs.
source_filename = "conv_allocation_fixture_gfx950_dgrad.ll"
target datalayout = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"

@smem_pool.rocke_bench_igemm_dgrad_N2H16W14C32_K48Y1X1_t128x32x32_w1x1_a16x16x32_compv4_cshuffle_kouter_ukd = internal unnamed_addr addrspace(3) global [12800 x i8] poison, align 16

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 1024) i32 @llvm.amdgcn.workitem.id.x() #0

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.amdgcn.workgroup.id.x() #0

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.amdgcn.workgroup.id.y() #0

; Function Attrs: convergent nocallback nofree nounwind willreturn
declare void @llvm.amdgcn.s.barrier() #1

; Function Attrs: convergent nocallback nofree nosync nounwind willreturn memory(none)
declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.f16(<8 x half>, <8 x half>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #2

; Function Attrs: convergent nocallback nofree nounwind willreturn
declare void @llvm.amdgcn.sched.group.barrier(i32 immarg, i32 immarg, i32 immarg) #1

; Function Attrs: nocallback nofree nosync nounwind willreturn
declare void @llvm.amdgcn.s.setprio(i16 immarg) #3

; Function Attrs: nocallback nofree nounwind willreturn
declare void @llvm.amdgcn.s.waitcnt(i32 immarg) #4

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p1(ptr addrspace(1) readnone, i16, i64, i32) #0

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: read)
declare <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) readonly captures(none), i32, i32, i32 immarg) #5

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: write)
declare void @llvm.amdgcn.raw.ptr.buffer.store.v4i32(<4 x i32>, ptr addrspace(8) writeonly captures(none), i32, i32, i32 immarg) #6

define amdgpu_kernel void @rocke_bench_igemm_dgrad_N2H16W14C32_K48Y1X1_t128x32x32_w1x1_a16x16x32_compv4_cshuffle_kouter_ukd(ptr addrspace(1) %dY, ptr addrspace(1) %W, ptr addrspace(1) %dX, i32 %dY_bytes, i32 %W_bytes, i32 %dX_bytes, i32 %p_N, i32 %p_Hi, i32 %p_Wi, i32 %p_C, i32 %p_K, i32 %p_Y, i32 %p_X, i32 %p_sH, i32 %p_sW, i32 %p_pH, i32 %p_pW, i32 %p_dH, i32 %p_dW, i32 %p_groups, i32 %p_Ho, i32 %p_Wo, i32 %p_cpg, i32 %p_kpg, i32 %p_dg_M, i32 %p_dg_N, i32 %p_dg_K, i32 %p_dY_stride_n, i32 %p_dY_stride_ho, i32 %p_dY_stride_wo, i32 %p_W_stride_k, i32 %p_W_stride_y, i32 %p_W_stride_x, i32 %p_dX_stride_n, i32 %p_dX_stride_hi, i32 %p_dX_stride_wi, i32 %p_magic_m_Hi_mult, i32 %p_magic_m_Hi_shift, i32 %p_magic_m_Wi_mult, i32 %p_magic_m_Wi_shift, i32 %p_num_pid_m, i32 %p_num_pid_n, ptr addrspace(1) %sub_gemm_buf, i32 %num_sub_gemms) #7 {
entry:
  br label %for.header.1

for.header.1:                                     ; preds = %entry
  br i1 false, label %for.body.2, label %for.exit.4

for.body.2:                                       ; preds = %for.header.1
  ret void

for.exit.4:                                       ; preds = %for.header.1
  %gep.6 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 3
  %gl_74 = load i32, ptr addrspace(1) %gep.6, align 4
  %gep.7 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 4
  %gl_79 = load i32, ptr addrspace(1) %gep.7, align 4
  %gep.8 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 5
  %gl_84 = load i32, ptr addrspace(1) %gep.8, align 4
  %gep.9 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 6
  %gl_89 = load i32, ptr addrspace(1) %gep.9, align 4
  %gep.10 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 7
  %gl_94 = load i32, ptr addrspace(1) %gep.10, align 4
  %gep.11 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 8
  %gl_99 = load i32, ptr addrspace(1) %gep.11, align 4
  %gep.12 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 9
  %gl_104 = load i32, ptr addrspace(1) %gep.12, align 4
  %gep.13 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 10
  %gl_109 = load i32, ptr addrspace(1) %gep.13, align 4
  %gep.14 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 11
  %gl_114 = load i32, ptr addrspace(1) %gep.14, align 4
  %gep.15 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 12
  %gl_119 = load i32, ptr addrspace(1) %gep.15, align 4
  %gep.16 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 13
  %gl_124 = load i32, ptr addrspace(1) %gep.16, align 4
  %gep.17 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 14
  %gl_129 = load i32, ptr addrspace(1) %gep.17, align 4
  %gep.18 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 15
  %gl_134 = load i32, ptr addrspace(1) %gep.18, align 4
  %gep.19 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 16
  %gl_139 = load i32, ptr addrspace(1) %gep.19, align 4
  %gep.20 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 17
  %gl_144 = load i32, ptr addrspace(1) %gep.20, align 4
  %gep.21 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 18
  %gl_149 = load i32, ptr addrspace(1) %gep.21, align 4
  %gep.22 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 19
  %gl_154 = load i32, ptr addrspace(1) %gep.22, align 4
  %gep.23 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 20
  %gl_159 = load i32, ptr addrspace(1) %gep.23, align 4
  %mul_161 = mul i32 %num_sub_gemms, 22
  %gep.24 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 %mul_161
  %gl_167 = load i32, ptr addrspace(1) %gep.24, align 4
  %add_169 = add i32 %mul_161, 1
  %gep.25 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 %add_169
  %gl_170 = load i32, ptr addrspace(1) %gep.25, align 4
  %add_172 = add nsw i32 %mul_161, 2
  %gep.26 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 %add_172
  %gl_173 = load i32, ptr addrspace(1) %gep.26, align 4
  %add_175 = add nsw i32 %mul_161, 3
  %gep.27 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 %add_175
  %gl_176 = load i32, ptr addrspace(1) %gep.27, align 4
  %add_178 = add nsw i32 %mul_161, 4
  %gep.28 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 %add_178
  %gl_179 = load i32, ptr addrspace(1) %gep.28, align 4
  %add_181 = add nsw i32 %mul_161, 5
  %gep.29 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 %add_181
  %gl_182 = load i32, ptr addrspace(1) %gep.29, align 4
  %add_184 = add nsw i32 %mul_161, 6
  %gep.30 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 %add_184
  %gl_185 = load i32, ptr addrspace(1) %gep.30, align 4
  %add_187 = add nsw i32 %mul_161, 7
  %gep.31 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 %add_187
  %gl_188 = load i32, ptr addrspace(1) %gep.31, align 4
  %tid_198 = call i32 @llvm.amdgcn.workitem.id.x()
  %mul_217 = mul i32 %gl_84, %gl_89
  %nb64.32 = zext i32 %dY_bytes to i64
  %rsrc_221 = call ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p1(ptr addrspace(1) %dY, i16 0, i64 %nb64.32, i32 159744)
  %nb64.33 = zext i32 %W_bytes to i64
  %rsrc_223 = call ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p1(ptr addrspace(1) %W, i16 0, i64 %nb64.33, i32 159744)
  br i1 false, label %if.then.5, label %if.end.6

if.then.5:                                        ; preds = %for.exit.4
  br label %if.end.6

if.end.6:                                         ; preds = %if.then.5, %for.exit.4
  %mul_738 = mul i32 %p_Wo, %p_K
  %mul_739 = mul i32 %gl_114, %mul_738
  %mul_740 = mul i32 %gl_119, %p_K
  %mul_741 = mul i32 %p_X, %p_C
  %mul_742 = mul i32 %p_Y, %mul_741
  %eq_743 = icmp eq i32 %gl_109, 1
  %eq_744 = icmp eq i32 %gl_104, 1
  %and_745 = and i1 %eq_743, %eq_744
  %lt_748 = icmp slt i32 0, %gl_79
  %sel_750 = select i1 %lt_748, i32 %gl_79, i32 0
  %div_751 = sdiv i32 %sel_750, 32
  %mul_752 = mul i32 %div_751, 32
  %sel_754 = select i1 %and_745, i32 %mul_752, i32 0
  br label %for.header.7

for.header.7:                                     ; preds = %for.latch.9, %if.end.6
  %k0 = phi i32 [ 0, %if.end.6 ], [ %iv.next.for.header.7, %for.latch.9 ]
  %uk_k = phi i32 [ 0, %if.end.6 ], [ %sel_1242, %for.latch.9 ]
  %uk_x = phi i32 [ 0, %if.end.6 ], [ %sel_1246, %for.latch.9 ]
  %uk_y = phi i32 [ 0, %if.end.6 ], [ %add_1248, %for.latch.9 ]
  %cmp.123 = icmp slt i32 %k0, %sel_754
  br i1 %cmp.123, label %for.body.8, label %for.exit.10

for.body.8:                                       ; preds = %for.header.7
  %mul_775 = mul i32 %uk_y, %gl_114
  %mul_776 = mul i32 %uk_x, %gl_119
  %sub_777 = sub i32 0, %mul_775
  %sub_778 = sub i32 %p_Ho, %mul_775
  %sub_779 = sub i32 0, %mul_776
  %sub_780 = sub i32 %p_Wo, %mul_776
  %mul_781 = mul i32 %uk_y, %mul_739
  %add_782 = add i32 %uk_k, %mul_781
  %mul_783 = mul i32 %uk_x, %mul_740
  %add_784 = add i32 %add_782, %mul_783
  %mul_785 = mul i32 %uk_y, %gl_124
  %add_786 = add i32 %mul_785, %gl_129
  %mul_787 = mul i32 %uk_x, %gl_134
  %add_788 = add i32 %mul_787, %gl_139
  %mul_791 = mul i32 %add_788, %p_C
  %lt_794 = icmp slt i32 %add_786, %p_Y
  %lt_795 = icmp slt i32 %add_788, %p_X
  %and_796 = and i1 %lt_794, %lt_795
  %div_843 = sdiv i32 %tid_198, 4
  %mod_844 = srem i32 %tid_198, 4
  %mul_845 = mul i32 %mod_844, 8
  %za64.133 = zext i32 %div_843 to i64
  %zb64.134 = zext i32 %gl_179 to i64
  %prod64.135 = mul i64 %za64.133, %zb64.134
  %hi64.136 = lshr i64 %prod64.135, 32
  %umh_847 = trunc i64 %hi64.136 to i32
  %add_848 = add i32 %umh_847, %div_843
  %lshr_849 = lshr i32 %add_848, %gl_182
  %mul_850 = mul i32 %lshr_849, %mul_217
  %sub_851 = sub i32 %div_843, %mul_850
  %za64.137 = zext i32 %sub_851 to i64
  %zb64.138 = zext i32 %gl_185 to i64
  %prod64.139 = mul i64 %za64.137, %zb64.138
  %hi64.140 = lshr i64 %prod64.139, 32
  %umh_852 = trunc i64 %hi64.140 to i32
  %add_853 = add i32 %umh_852, %sub_851
  %lshr_854 = lshr i32 %add_853, %gl_188
  %mul_855 = mul i32 %lshr_854, %gl_89
  %sub_856 = sub i32 %sub_851, %mul_855
  %add_857 = add i32 %lshr_854, %gl_94
  %add_858 = add i32 %sub_856, %gl_99
  %ge_859 = icmp sge i32 %add_857, %sub_777
  %lt_860 = icmp slt i32 %add_857, %sub_778
  %and_861 = and i1 %ge_859, %lt_860
  %ge_862 = icmp sge i32 %add_858, %sub_779
  %lt_863 = icmp slt i32 %add_858, %sub_780
  %and_864 = and i1 %ge_862, %lt_863
  %and_865 = and i1 %and_861, %and_864
  %mul_866 = mul i32 %lshr_849, %p_Ho
  %add_867 = add i32 %mul_866, %add_857
  %mul_868 = mul i32 %add_867, %mul_738
  %mul_869 = mul i32 %add_858, %p_K
  %add_870 = add i32 %mul_868, %mul_869
  %add_871 = add i32 %add_870, %mul_845
  %add_872 = add i32 %add_871, %add_784
  %sel_873 = select i1 %and_865, i32 %add_872, i32 0
  %mul_874 = mul i32 %sel_873, 2
  %sel_875 = select i1 %and_865, i32 %mul_874, i32 2147483647
  %blv4.141 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_875, i32 0, i32 0)
  %bl8_876 = bitcast <4 x i32> %blv4.141 to <8 x half>
  %add_879 = add i32 128, %tid_198
  %div_880 = sdiv i32 %add_879, 4
  %mod_881 = srem i32 %add_879, 4
  %mul_882 = mul i32 %mod_881, 8
  %za64.142 = zext i32 %div_880 to i64
  %zb64.143 = zext i32 %gl_179 to i64
  %prod64.144 = mul i64 %za64.142, %zb64.143
  %hi64.145 = lshr i64 %prod64.144, 32
  %umh_884 = trunc i64 %hi64.145 to i32
  %add_885 = add i32 %umh_884, %div_880
  %lshr_886 = lshr i32 %add_885, %gl_182
  %mul_887 = mul i32 %lshr_886, %mul_217
  %sub_888 = sub i32 %div_880, %mul_887
  %za64.146 = zext i32 %sub_888 to i64
  %zb64.147 = zext i32 %gl_185 to i64
  %prod64.148 = mul i64 %za64.146, %zb64.147
  %hi64.149 = lshr i64 %prod64.148, 32
  %umh_889 = trunc i64 %hi64.149 to i32
  %add_890 = add i32 %umh_889, %sub_888
  %lshr_891 = lshr i32 %add_890, %gl_188
  %mul_892 = mul i32 %lshr_891, %gl_89
  %sub_893 = sub i32 %sub_888, %mul_892
  %add_894 = add i32 %lshr_891, %gl_94
  %add_895 = add i32 %sub_893, %gl_99
  %ge_896 = icmp sge i32 %add_894, %sub_777
  %lt_897 = icmp slt i32 %add_894, %sub_778
  %and_898 = and i1 %ge_896, %lt_897
  %ge_899 = icmp sge i32 %add_895, %sub_779
  %lt_900 = icmp slt i32 %add_895, %sub_780
  %and_901 = and i1 %ge_899, %lt_900
  %and_902 = and i1 %and_898, %and_901
  %mul_903 = mul i32 %lshr_886, %p_Ho
  %add_904 = add i32 %mul_903, %add_894
  %mul_905 = mul i32 %add_904, %mul_738
  %mul_906 = mul i32 %add_895, %p_K
  %add_907 = add i32 %mul_905, %mul_906
  %add_908 = add i32 %add_907, %mul_882
  %add_909 = add i32 %add_908, %add_784
  %sel_910 = select i1 %and_902, i32 %add_909, i32 0
  %mul_911 = mul i32 %sel_910, 2
  %sel_912 = select i1 %and_902, i32 %mul_911, i32 2147483647
  %blv4.150 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_912, i32 0, i32 0)
  %bl8_913 = bitcast <4 x i32> %blv4.150 to <8 x half>
  %add_916 = add i32 192, %tid_198
  %div_917 = sdiv i32 %add_916, 4
  %za64.151 = zext i32 %div_917 to i64
  %zb64.152 = zext i32 %gl_179 to i64
  %prod64.153 = mul i64 %za64.151, %zb64.152
  %hi64.154 = lshr i64 %prod64.153, 32
  %umh_921 = trunc i64 %hi64.154 to i32
  %add_922 = add i32 %umh_921, %div_917
  %lshr_923 = lshr i32 %add_922, %gl_182
  %mul_924 = mul i32 %lshr_923, %mul_217
  %sub_925 = sub i32 %div_917, %mul_924
  %za64.155 = zext i32 %sub_925 to i64
  %zb64.156 = zext i32 %gl_185 to i64
  %prod64.157 = mul i64 %za64.155, %zb64.156
  %hi64.158 = lshr i64 %prod64.157, 32
  %umh_926 = trunc i64 %hi64.158 to i32
  %add_927 = add i32 %umh_926, %sub_925
  %lshr_928 = lshr i32 %add_927, %gl_188
  %mul_929 = mul i32 %lshr_928, %gl_89
  %sub_930 = sub i32 %sub_925, %mul_929
  %add_931 = add i32 %lshr_928, %gl_94
  %add_932 = add i32 %sub_930, %gl_99
  %ge_933 = icmp sge i32 %add_931, %sub_777
  %lt_934 = icmp slt i32 %add_931, %sub_778
  %and_935 = and i1 %ge_933, %lt_934
  %ge_936 = icmp sge i32 %add_932, %sub_779
  %lt_937 = icmp slt i32 %add_932, %sub_780
  %and_938 = and i1 %ge_936, %lt_937
  %and_939 = and i1 %and_935, %and_938
  %sel_949 = select i1 %and_939, i32 0, i32 2147483647
  %blv4.159 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_949, i32 0, i32 0)
  %bl8_950 = bitcast <4 x i32> %blv4.159 to <8 x half>
  %add_953 = add i32 256, %tid_198
  %div_954 = sdiv i32 %add_953, 4
  %ge_970 = icmp sge i32 %gl_94, %sub_777
  %lt_971 = icmp slt i32 %gl_94, %sub_778
  %and_972 = and i1 %ge_970, %lt_971
  %ge_973 = icmp sge i32 %gl_99, %sub_779
  %lt_974 = icmp slt i32 %gl_99, %sub_780
  %and_975 = and i1 %ge_973, %lt_974
  %and_976 = and i1 %and_972, %and_975
  %sel_986 = select i1 %and_976, i32 0, i32 2147483647
  %blv4.168 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_986, i32 0, i32 0)
  %bl8_987 = bitcast <4 x i32> %blv4.168 to <8 x half>
  %add_990 = add i32 320, %tid_198
  %div_991 = sdiv i32 %add_990, 4
  %za64.169 = zext i32 %div_991 to i64
  %zb64.170 = zext i32 %gl_179 to i64
  %prod64.171 = mul i64 %za64.169, %zb64.170
  %hi64.172 = lshr i64 %prod64.171, 32
  %umh_995 = trunc i64 %hi64.172 to i32
  %add_996 = add i32 %umh_995, %div_991
  %lshr_997 = lshr i32 %add_996, %gl_182
  %mul_998 = mul i32 %lshr_997, %mul_217
  %sub_999 = sub i32 %div_991, %mul_998
  %za64.173 = zext i32 %sub_999 to i64
  %zb64.174 = zext i32 %gl_185 to i64
  %prod64.175 = mul i64 %za64.173, %zb64.174
  %hi64.176 = lshr i64 %prod64.175, 32
  %umh_1000 = trunc i64 %hi64.176 to i32
  %add_1001 = add i32 %umh_1000, %sub_999
  %lshr_1002 = lshr i32 %add_1001, %gl_188
  %mul_1003 = mul i32 %lshr_1002, %gl_89
  %sub_1004 = sub i32 %sub_999, %mul_1003
  %add_1005 = add i32 %lshr_1002, %gl_94
  %add_1006 = add i32 %sub_1004, %gl_99
  %ge_1007 = icmp sge i32 %add_1005, %sub_777
  %lt_1008 = icmp slt i32 %add_1005, %sub_778
  %and_1009 = and i1 %ge_1007, %lt_1008
  %ge_1010 = icmp sge i32 %add_1006, %sub_779
  %lt_1011 = icmp slt i32 %add_1006, %sub_780
  %and_1012 = and i1 %ge_1010, %lt_1011
  %and_1013 = and i1 %and_1009, %and_1012
  %sel_1023 = select i1 %and_1013, i32 0, i32 2147483647
  %blv4.177 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_1023, i32 0, i32 0)
  %bl8_1024 = bitcast <4 x i32> %blv4.177 to <8 x half>
  %add_1027 = add i32 384, %tid_198
  %div_1028 = sdiv i32 %add_1027, 4
  %lshr_1039 = lshr i32 %div_1028, %gl_188
  %mul_1040 = mul i32 %lshr_1039, %gl_89
  %sub_1041 = sub i32 %div_1028, %mul_1040
  %add_1042 = add i32 %lshr_1039, %gl_94
  %add_1043 = add i32 %sub_1041, %gl_99
  %ge_1044 = icmp sge i32 %add_1042, %sub_777
  %lt_1045 = icmp slt i32 %add_1042, %sub_778
  %and_1046 = and i1 %ge_1044, %lt_1045
  %ge_1047 = icmp sge i32 %add_1043, %sub_779
  %lt_1048 = icmp slt i32 %add_1043, %sub_780
  %and_1049 = and i1 %ge_1047, %lt_1048
  %and_1050 = and i1 %and_1046, %and_1049
  %sel_1060 = select i1 %and_1050, i32 0, i32 2147483647
  %blv4.186 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_1060, i32 0, i32 0)
  %bl8_1061 = bitcast <4 x i32> %blv4.186 to <8 x half>
  %add_1064 = add i32 448, %tid_198
  %div_1065 = sdiv i32 %add_1064, 4
  %lshr_1076 = lshr i32 %div_1065, %gl_188
  %add_1079 = add i32 %lshr_1076, %gl_94
  %add_1080 = add i32 %div_1065, %gl_99
  %ge_1081 = icmp sge i32 %add_1079, %sub_777
  %lt_1082 = icmp slt i32 %add_1079, %sub_778
  %and_1083 = and i1 %ge_1081, %lt_1082
  %ge_1084 = icmp sge i32 %add_1080, %sub_779
  %lt_1085 = icmp slt i32 %add_1080, %sub_780
  %and_1086 = and i1 %ge_1084, %lt_1085
  %and_1087 = and i1 %and_1083, %and_1086
  %sel_1097 = select i1 %and_1087, i32 0, i32 2147483647
  %blv4.195 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_1097, i32 0, i32 0)
  %bl8_1098 = bitcast <4 x i32> %blv4.195 to <8 x half>
  %div_1108 = sdiv i32 %tid_198, 4
  %mod_1109 = srem i32 %tid_198, 4
  %mul_1110 = mul i32 %mod_1109, 8
  %mul_1112 = mul i32 %div_1108, %mul_742
  %add_1113 = add i32 %mul_1112, %mul_1110
  %add_1114 = add i32 %add_1113, %mul_791
  %sel_1115 = select i1 %and_796, i32 %add_1114, i32 0
  %mul_1116 = mul i32 %sel_1115, 2
  %sel_1117 = select i1 %and_796, i32 %mul_1116, i32 2147483647
  %blv4.196 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_223, i32 %sel_1117, i32 0, i32 0)
  %bl8_1118 = bitcast <4 x i32> %blv4.196 to <8 x half>
  store <8 x half> %bl8_876, ptr addrspace(3) null, align 16
  %gep.200 = getelementptr [128 x [40 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W14C32_K48Y1X1_t128x32x32_w1x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_880, i32 %mul_882
  store <8 x half> %bl8_913, ptr addrspace(3) %gep.200, align 16
  %gep.201 = getelementptr [128 x [40 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W14C32_K48Y1X1_t128x32x32_w1x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_917, i32 0
  store <8 x half> %bl8_950, ptr addrspace(3) %gep.201, align 16
  %gep.202 = getelementptr [128 x [40 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W14C32_K48Y1X1_t128x32x32_w1x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_954, i32 0
  store <8 x half> %bl8_987, ptr addrspace(3) %gep.202, align 16
  %gep.203 = getelementptr [128 x [40 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W14C32_K48Y1X1_t128x32x32_w1x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_991, i32 0
  store <8 x half> %bl8_1024, ptr addrspace(3) %gep.203, align 16
  %gep.204 = getelementptr [128 x [40 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W14C32_K48Y1X1_t128x32x32_w1x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_1028, i32 0
  store <8 x half> %bl8_1061, ptr addrspace(3) %gep.204, align 16
  %gep.205 = getelementptr [128 x [40 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W14C32_K48Y1X1_t128x32x32_w1x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_1065, i32 0
  store <8 x half> %bl8_1098, ptr addrspace(3) %gep.205, align 16
  %gep.207 = getelementptr [32 x [40 x half]], ptr addrspace(3) getelementptr inbounds nuw (i8, ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W14C32_K48Y1X1_t128x32x32_w1x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 10240), i32 0, i32 %div_1108, i32 %mul_1110
  store <8 x half> %bl8_1118, ptr addrspace(3) %gep.207, align 16
  store <8 x half> zeroinitializer, ptr addrspace(3) getelementptr inbounds nuw (i8, ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W14C32_K48Y1X1_t128x32x32_w1x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 10240), align 16
  call void @llvm.amdgcn.s.waitcnt(i32 112)
  %add_1240 = add i32 %uk_k, 32
  %ge_1241 = icmp sge i32 %add_1240, %p_K
  %sel_1242 = select i1 %ge_1241, i32 0, i32 %add_1240
  %sel_1243 = select i1 %ge_1241, i32 1, i32 0
  %add_1244 = add i32 %uk_x, %sel_1243
  %ge_1245 = icmp sge i32 %add_1244, %gl_109
  %sel_1246 = select i1 %ge_1245, i32 0, i32 %add_1244
  %sel_1247 = select i1 %ge_1245, i32 1, i32 0
  %add_1248 = add i32 %uk_y, %sel_1247
  br label %for.latch.9

for.latch.9:                                      ; preds = %for.body.8
  %iv.next.for.header.7 = add i32 %k0, 32
  br label %for.header.7

for.exit.10:                                      ; preds = %for.header.7
  br label %for.header.11

for.header.11:                                    ; preds = %for.latch.13, %for.exit.10
  %k1 = phi i32 [ %sel_754, %for.exit.10 ], [ %iv.next.for.header.11, %for.latch.13 ]
  %cmp.255 = icmp slt i32 %k1, %gl_79
  br i1 %cmp.255, label %for.body.12, label %for.exit.14

for.body.12:                                      ; preds = %for.header.11
  %za64.292 = zext i32 %k1 to i64
  %zb64.293 = zext i32 %gl_167 to i64
  %prod64.294 = mul i64 %za64.292, %zb64.293
  %hi64.295 = lshr i64 %prod64.294, 32
  %umh_1381 = trunc i64 %hi64.295 to i32
  %add_1382 = add i32 %umh_1381, %k1
  %lshr_1383 = lshr i32 %add_1382, %gl_170
  %mul_1384 = mul i32 %lshr_1383, %p_K
  %sub_1385 = sub i32 %k1, %mul_1384
  %za64.296 = zext i32 %lshr_1383 to i64
  %zb64.297 = zext i32 %gl_173 to i64
  %prod64.298 = mul i64 %za64.296, %zb64.297
  %hi64.299 = lshr i64 %prod64.298, 32
  %umh_1386 = trunc i64 %hi64.299 to i32
  %add_1387 = add i32 %umh_1386, %lshr_1383
  %lshr_1388 = lshr i32 %add_1387, %gl_176
  %mul_1389 = mul i32 %lshr_1388, %gl_109
  %sub_1390 = sub i32 %lshr_1383, %mul_1389
  %mul_1402 = mul i32 %lshr_1388, %gl_114
  %mul_1405 = mul i32 %sub_1390, %gl_119
  %add_1406 = add i32 %gl_99, %mul_1405
  %ult_1407 = icmp ult i32 %mul_1402, %p_Ho
  %ult_1408 = icmp ult i32 %add_1406, %p_Wo
  %lt_1409 = icmp slt i32 %sub_1385, %p_K
  %and_1410 = and i1 %ult_1407, %ult_1408
  %and_1411 = and i1 %and_1410, %lt_1409
  %mul_1414 = mul i32 %p_Wo, %p_K
  %mul_1415 = mul i32 %mul_1402, %mul_1414
  %mul_1416 = mul i32 %add_1406, %p_K
  %add_1417 = add i32 %mul_1416, %sub_1385
  %add_1418 = add i32 %mul_1415, %add_1417
  %sel_1420 = select i1 %and_1411, i32 %add_1418, i32 0
  %mul_1421 = mul i32 %sel_1420, 2
  %sel_1422 = select i1 %and_1411, i32 %mul_1421, i32 2147483647
  %blv4.308 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_1422, i32 0, i32 0)
  %bl8_1423 = bitcast <4 x i32> %blv4.308 to <8 x half>
  store <8 x half> %bl8_1423, ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W14C32_K48Y1X1_t128x32x32_w1x1_a16x16x32_compv4_cshuffle_kouter_ukd, align 16
  %add_1426 = add i32 192, %tid_198
  %div_1427 = sdiv i32 %add_1426, 4
  %mod_1428 = srem i32 %add_1426, 4
  %mul_1429 = mul i32 %mod_1428, 8
  %add_1431 = add i32 %k1, %mul_1429
  %za64.310 = zext i32 %add_1431 to i64
  %zb64.311 = zext i32 %gl_167 to i64
  %prod64.312 = mul i64 %za64.310, %zb64.311
  %hi64.313 = lshr i64 %prod64.312, 32
  %umh_1432 = trunc i64 %hi64.313 to i32
  %add_1433 = add i32 %umh_1432, %add_1431
  %lshr_1434 = lshr i32 %add_1433, %gl_170
  %mul_1435 = mul i32 %lshr_1434, %p_K
  %sub_1436 = sub i32 %add_1431, %mul_1435
  %za64.314 = zext i32 %lshr_1434 to i64
  %zb64.315 = zext i32 %gl_173 to i64
  %prod64.316 = mul i64 %za64.314, %zb64.315
  %hi64.317 = lshr i64 %prod64.316, 32
  %umh_1437 = trunc i64 %hi64.317 to i32
  %add_1438 = add i32 %umh_1437, %lshr_1434
  %lshr_1439 = lshr i32 %add_1438, %gl_176
  %mul_1440 = mul i32 %lshr_1439, %gl_109
  %sub_1441 = sub i32 %lshr_1434, %mul_1440
  %za64.318 = zext i32 %div_1427 to i64
  %zb64.319 = zext i32 %gl_179 to i64
  %prod64.320 = mul i64 %za64.318, %zb64.319
  %hi64.321 = lshr i64 %prod64.320, 32
  %umh_1442 = trunc i64 %hi64.321 to i32
  %add_1443 = add i32 %umh_1442, %div_1427
  %lshr_1444 = lshr i32 %add_1443, %gl_182
  %mul_1445 = mul i32 %lshr_1444, %mul_217
  %sub_1446 = sub i32 %div_1427, %mul_1445
  %za64.322 = zext i32 %sub_1446 to i64
  %zb64.323 = zext i32 %gl_185 to i64
  %prod64.324 = mul i64 %za64.322, %zb64.323
  %hi64.325 = lshr i64 %prod64.324, 32
  %umh_1447 = trunc i64 %hi64.325 to i32
  %add_1448 = add i32 %umh_1447, %sub_1446
  %lshr_1449 = lshr i32 %add_1448, %gl_188
  %add_1452 = add i32 %lshr_1449, %gl_94
  %mul_1453 = mul i32 %lshr_1439, %gl_114
  %add_1454 = add i32 %add_1452, %mul_1453
  %mul_1456 = mul i32 %sub_1441, %gl_119
  %add_1457 = add i32 %gl_99, %mul_1456
  %ult_1458 = icmp ult i32 %add_1454, %p_Ho
  %ult_1459 = icmp ult i32 %add_1457, %p_Wo
  %lt_1460 = icmp slt i32 %sub_1436, %p_K
  %and_1461 = and i1 %ult_1458, %ult_1459
  %and_1462 = and i1 %and_1461, %lt_1460
  %sel_1473 = select i1 %and_1462, i32 0, i32 2147483647
  %blv4.326 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_1473, i32 0, i32 0)
  %bl8_1474 = bitcast <4 x i32> %blv4.326 to <8 x half>
  %gep.327 = getelementptr [128 x [40 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W14C32_K48Y1X1_t128x32x32_w1x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_1427, i32 %mul_1429
  store <8 x half> %bl8_1474, ptr addrspace(3) %gep.327, align 16
  %add_1477 = add i32 256, %tid_198
  %div_1478 = sdiv i32 %add_1477, 4
  %gep.345 = getelementptr [128 x [40 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W14C32_K48Y1X1_t128x32x32_w1x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_1478, i32 0
  store <8 x half> zeroinitializer, ptr addrspace(3) %gep.345, align 16
  store <8 x half> zeroinitializer, ptr addrspace(3) null, align 16
  %add_1579 = add i32 384, %tid_198
  %div_1580 = sdiv i32 %add_1579, 4
  %mod_1581 = srem i32 %add_1579, 4
  %mul_1582 = mul i32 %mod_1581, 8
  %add_1584 = add i32 %k1, %mul_1582
  %za64.364 = zext i32 %add_1584 to i64
  %zb64.365 = zext i32 %gl_167 to i64
  %prod64.366 = mul i64 %za64.364, %zb64.365
  %hi64.367 = lshr i64 %prod64.366, 32
  %umh_1585 = trunc i64 %hi64.367 to i32
  %add_1586 = add i32 %umh_1585, %add_1584
  %lshr_1587 = lshr i32 %add_1586, %gl_170
  %lshr_1592 = lshr i32 %lshr_1587, %gl_176
  %mul_1593 = mul i32 %lshr_1592, %gl_109
  %sub_1594 = sub i32 %lshr_1587, %mul_1593
  %mul_1609 = mul i32 %sub_1594, %gl_119
  %ult_1611 = icmp ult i32 0, %p_Ho
  %ult_1612 = icmp ult i32 %mul_1609, %p_Wo
  %lt_1613 = icmp slt i32 0, %p_K
  %and_1614 = and i1 %ult_1611, %ult_1612
  %and_1615 = and i1 %and_1614, %lt_1613
  %sel_1626 = select i1 %and_1615, i32 0, i32 2147483647
  %blv4.380 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_1626, i32 0, i32 0)
  %bl8_1627 = bitcast <4 x i32> %blv4.380 to <8 x half>
  %gep.381 = getelementptr [128 x [40 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W14C32_K48Y1X1_t128x32x32_w1x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_1580, i32 %mul_1582
  store <8 x half> %bl8_1627, ptr addrspace(3) %gep.381, align 16
  %div_1688 = sdiv i32 %tid_198, 4
  %add_1692 = add i32 %k1, %div_1688
  %za64.400 = zext i32 %add_1692 to i64
  %zb64.401 = zext i32 %gl_167 to i64
  %prod64.402 = mul i64 %za64.400, %zb64.401
  %hi64.403 = lshr i64 %prod64.402, 32
  %umh_1693 = trunc i64 %hi64.403 to i32
  %add_1694 = add i32 %umh_1693, %add_1692
  %lshr_1695 = lshr i32 %add_1694, %gl_170
  %mul_1696 = mul i32 %lshr_1695, %p_K
  %sub_1697 = sub i32 %add_1692, %mul_1696
  %za64.404 = zext i32 %lshr_1695 to i64
  %zb64.405 = zext i32 %gl_173 to i64
  %prod64.406 = mul i64 %za64.404, %zb64.405
  %hi64.407 = lshr i64 %prod64.406, 32
  %umh_1698 = trunc i64 %hi64.407 to i32
  %add_1699 = add i32 %umh_1698, %lshr_1695
  %lshr_1700 = lshr i32 %add_1699, %gl_176
  %mul_1701 = mul i32 %lshr_1700, %gl_109
  %sub_1702 = sub i32 %lshr_1695, %mul_1701
  %mul_1703 = mul i32 %lshr_1700, %gl_124
  %add_1704 = add i32 %mul_1703, %gl_129
  %mul_1705 = mul i32 %sub_1702, %gl_134
  %add_1706 = add i32 %mul_1705, %gl_139
  %lt_1707 = icmp slt i32 %add_1704, %p_Y
  %lt_1708 = icmp slt i32 %add_1706, %p_X
  %and_1709 = and i1 %lt_1707, %lt_1708
  %lt_1710 = icmp slt i32 %sub_1697, %p_K
  %and_1711 = and i1 %and_1709, %lt_1710
  %sel_1721 = select i1 %and_1711, i32 0, i32 2147483647
  %blv4.408 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_223, i32 %sel_1721, i32 0, i32 0)
  %bl8_1722 = bitcast <4 x i32> %blv4.408 to <8 x half>
  %gep.410 = getelementptr [32 x [40 x half]], ptr addrspace(3) null, i32 0, i32 %div_1688, i32 0
  store <8 x half> %bl8_1722, ptr addrspace(3) %gep.410, align 16
  %add_1725 = add i32 64, %tid_198
  %div_1726 = sdiv i32 %add_1725, 4
  %add_1730 = add i32 %k1, %div_1726
  %za64.411 = zext i32 %add_1730 to i64
  %zb64.412 = zext i32 %gl_167 to i64
  %prod64.413 = mul i64 %za64.411, %zb64.412
  %hi64.414 = lshr i64 %prod64.413, 32
  %umh_1731 = trunc i64 %hi64.414 to i32
  %add_1732 = add i32 %umh_1731, %add_1730
  %lshr_1733 = lshr i32 %add_1732, %gl_170
  %mul_1734 = mul i32 %lshr_1733, %p_K
  %sub_1735 = sub i32 %add_1730, %mul_1734
  %mul_1743 = mul i32 %lshr_1733, %gl_134
  %add_1744 = add i32 %mul_1743, %gl_139
  %lt_1745 = icmp slt i32 0, %p_Y
  %lt_1746 = icmp slt i32 %add_1744, %p_X
  %and_1747 = and i1 %lt_1745, %lt_1746
  %lt_1748 = icmp slt i32 %sub_1735, %p_K
  %and_1749 = and i1 %and_1747, %lt_1748
  %sel_1759 = select i1 %and_1749, i32 0, i32 2147483647
  %blv4.419 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_223, i32 %sel_1759, i32 0, i32 0)
  %bl8_1760 = bitcast <4 x i32> %blv4.419 to <8 x half>
  %gep.420 = getelementptr [32 x [40 x half]], ptr addrspace(3) null, i32 0, i32 %div_1726, i32 0
  store <8 x half> %bl8_1760, ptr addrspace(3) %gep.420, align 16
  br label %for.latch.13

for.latch.13:                                     ; preds = %for.body.12
  %iv.next.for.header.11 = add i32 %k1, 32
  br label %for.header.11

for.exit.14:                                      ; preds = %for.header.11
  %add_2773 = add i32 256, %tid_198
  %div_2774 = sdiv i32 %add_2773, 4
  %mod_2775 = srem i32 %add_2773, 4
  %mul_2777 = mul i32 %mod_2775, 8
  %lt_2780 = icmp slt i32 %div_2774, %gl_74
  %le_2783 = icmp sle i32 0, %p_cpg
  %and_2784 = and i1 %lt_2780, %le_2783
  %lshr_2793 = lshr i32 %div_2774, %gl_188
  %mul_2794 = mul i32 %lshr_2793, %gl_89
  %sub_2795 = sub i32 %div_2774, %mul_2794
  %mul_2796 = mul i32 %lshr_2793, %gl_144
  %add_2797 = add i32 %mul_2796, %gl_149
  %mul_2798 = mul i32 %sub_2795, %gl_154
  %add_2799 = add i32 %mul_2798, %gl_159
  %ult_2800 = icmp ult i32 %add_2797, %p_Hi
  %ult_2801 = icmp ult i32 %add_2799, %p_Wi
  %and_2802 = and i1 %ult_2800, %ult_2801
  %and_2809 = and i1 %and_2784, %and_2802
  %sel_2811 = select i1 %and_2809, i32 0, i32 2147483647
  %smem.base.579 = getelementptr [128 x [32 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W14C32_K48Y1X1_t128x32x32_w1x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_2774, i32 %mul_2777
  %av8_2812 = load <8 x half>, ptr addrspace(3) %smem.base.579, align 16
  %bsbc.580 = bitcast <8 x half> %av8_2812 to <4 x i32>
  call void @llvm.amdgcn.raw.ptr.buffer.store.v4i32(<4 x i32> %bsbc.580, ptr addrspace(8) null, i32 %sel_2811, i32 0, i32 0)
  ret void

; uselistorder directives
  uselistorder i32 %gl_79, { 2, 0, 1 }
  uselistorder i32 %gl_94, { 2, 3, 4, 5, 1, 0, 6, 7, 8 }
  uselistorder i32 %gl_99, { 0, 1, 4, 5, 6, 3, 2, 7, 8, 9 }
  uselistorder i32 %mul_161, { 7, 6, 5, 4, 3, 2, 1, 0 }
  uselistorder i32 %tid_198, { 5, 6, 0, 7, 8, 9, 2, 1, 10, 11, 12, 13, 14, 15, 4, 3 }
  uselistorder i32 %sel_754, { 1, 0 }
  uselistorder i32 %div_843, { 2, 1, 0 }
  uselistorder i32 %div_880, { 3, 2, 1, 0 }
  uselistorder i32 %div_917, { 3, 2, 1, 0 }
  uselistorder i32 %div_991, { 3, 2, 1, 0 }
  uselistorder i32 %div_1028, { 2, 1, 0 }
  uselistorder i32 %div_1065, { 2, 0, 1 }
  uselistorder i32 %mul_1110, { 1, 0 }
  uselistorder i32 %k1, { 3, 4, 5, 6, 7, 2, 1, 0, 8 }
  uselistorder i32 %div_1427, { 3, 2, 1, 0 }
  uselistorder i32 %lshr_1587, { 1, 0 }
  uselistorder i32 %div_2774, { 3, 1, 0, 2 }
}

; Function Attrs: convergent nocallback nofree nounwind willreturn memory(argmem: read)
declare <4 x i16> @llvm.amdgcn.ds.read.tr16.b64.v4i16(ptr addrspace(3) captures(none)) #8

; uselistorder directives
uselistorder ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W14C32_K48Y1X1_t128x32x32_w1x1_a16x16x32_compv4_cshuffle_kouter_ukd, { 2, 3, 4, 5, 0, 1, 6, 7, 8, 9, 10, 11 }

attributes #0 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #1 = { convergent nocallback nofree nounwind willreturn }
attributes #2 = { convergent nocallback nofree nosync nounwind willreturn memory(none) }
attributes #3 = { nocallback nofree nosync nounwind willreturn }
attributes #4 = { nocallback nofree nounwind willreturn }
attributes #5 = { nocallback nofree nosync nounwind willreturn memory(argmem: read) }
attributes #6 = { nocallback nofree nosync nounwind willreturn memory(argmem: write) }
attributes #7 = { "amdgpu-flat-work-group-size"="64,64" }
attributes #8 = { convergent nocallback nofree nounwind willreturn memory(argmem: read) }
