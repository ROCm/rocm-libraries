; Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
; SPDX-License-Identifier: MIT
;
; Fixture of benchmarks.common.conv_health.allocation (tests/test_conv_instance_allocation.py).
;
; A second sampled gfx950 dgrad implicit-GEMM kernel (K-outer LDS, uniform-K
; decode, cshuffle epilogue, two waves per block), lowered at the llvm22 flavor
; and reduced with llvm-reduce while a later compiler build than the first
; fixture's kept spilling a piece of a split scalar register tuple and
; reloading lanes it never stored. It is not a kernel any more: it compiles,
; and nothing should launch it. The compiler builds that lose lanes in it are
; recorded in conv_instance_allocation_validated.json.
source_filename = "conv_allocation_fixture_gfx950_dgrad_w2x1.ll"
target datalayout = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"

@smem_pool.rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd = internal unnamed_addr addrspace(3) global [39936 x i8] poison, align 16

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

define amdgpu_kernel void @rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd(ptr addrspace(1) %dY, ptr addrspace(1) %W, ptr addrspace(1) %dX, i32 %dY_bytes, i32 %W_bytes, i32 %dX_bytes, i32 %p_N, i32 %p_Hi, i32 %p_Wi, i32 %p_C, i32 %p_K, i32 %p_Y, i32 %p_X, i32 %p_sH, i32 %p_sW, i32 %p_pH, i32 %p_pW, i32 %p_dH, i32 %p_dW, i32 %p_groups, i32 %p_Ho, i32 %p_Wo, i32 %p_cpg, i32 %p_kpg, i32 %p_dg_M, i32 %p_dg_N, i32 %p_dg_K, i32 %p_dY_stride_n, i32 %p_dY_stride_ho, i32 %p_dY_stride_wo, i32 %p_W_stride_k, i32 %p_W_stride_y, i32 %p_W_stride_x, i32 %p_dX_stride_n, i32 %p_dX_stride_hi, i32 %p_dX_stride_wi, i32 %p_magic_m_Hi_mult, i32 %p_magic_m_Hi_shift, i32 %p_magic_m_Wi_mult, i32 %p_magic_m_Wi_shift, i32 %p_num_pid_m, i32 %p_num_pid_n, ptr addrspace(1) %sub_gemm_buf, i32 %num_sub_gemms) #7 {
entry:
  br label %for.header.1

for.header.1:                                     ; preds = %entry
  br i1 false, label %for.body.2, label %for.exit.4

for.body.2:                                       ; preds = %for.header.1
  ret void

for.exit.4:                                       ; preds = %for.header.1
  %gl_59 = load i32, ptr addrspace(1) null, align 4
  %gep.5 = getelementptr i32, ptr addrspace(1) %sub_gemm_buf, i32 2
  %gl_69 = load i32, ptr addrspace(1) %gep.5, align 4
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
  %gl_149 = load i32, ptr addrspace(1) null, align 4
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
  %sub_189 = sub i32 0, %gl_59
  %div_190 = sdiv i32 %sub_189, %gl_69
  %mod_191 = srem i32 %sub_189, %gl_69
  %tid_198 = call i32 @llvm.amdgcn.workitem.id.x()
  %mul_210 = mul i32 %div_190, 256
  %mul_212 = mul i32 %mod_191, 16
  %mul_217 = mul i32 %gl_84, %gl_89
  %nb64.32 = zext i32 %dY_bytes to i64
  %rsrc_221 = call ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p1(ptr addrspace(1) %dY, i16 0, i64 %nb64.32, i32 159744)
  %nb64.33 = zext i32 %W_bytes to i64
  %rsrc_223 = call ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p1(ptr addrspace(1) %W, i16 0, i64 %nb64.33, i32 159744)
  %nb64.34 = zext i32 %dX_bytes to i64
  %rsrc_225 = call ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p1(ptr addrspace(1) %dX, i16 0, i64 %nb64.34, i32 159744)
  br label %if.end.6

if.end.6:                                         ; preds = %for.exit.4
  %mod_496 = srem i32 %p_K, 64
  %eq_497 = icmp eq i32 %mod_496, 0
  %mul_502 = mul i32 %p_Wo, %p_K
  %mul_503 = mul i32 %gl_114, %mul_502
  %mul_504 = mul i32 %gl_119, %p_K
  %eq_507 = icmp eq i32 %gl_109, 1
  %eq_508 = icmp eq i32 %gl_104, 1
  %and_509 = and i1 %eq_507, %eq_508
  %lt_512 = icmp slt i32 0, %gl_79
  %sel_514 = select i1 %lt_512, i32 %gl_79, i32 0
  %div_515 = sdiv i32 %sel_514, 64
  %mul_516 = mul i32 %div_515, 64
  %sel_518 = select i1 %and_509, i32 %mul_516, i32 0
  %sel_519 = select i1 %eq_497, i32 %gl_79, i32 %sel_518
  br label %for.header.7

for.header.7:                                     ; preds = %for.latch.9, %if.end.6
  %k0 = phi i32 [ 0, %if.end.6 ], [ %iv.next.for.header.7, %for.latch.9 ]
  %uk_k = phi i32 [ 0, %if.end.6 ], [ %sel_1316, %for.latch.9 ]
  %uk_x = phi i32 [ 0, %if.end.6 ], [ %sel_1320, %for.latch.9 ]
  %uk_y = phi i32 [ 0, %if.end.6 ], [ %add_1322, %for.latch.9 ]
  %cmp.79 = icmp slt i32 %k0, %sel_519
  br i1 %cmp.79, label %for.body.8, label %for.exit.10

for.body.8:                                       ; preds = %for.header.7
  %mul_531 = mul i32 %uk_y, %gl_114
  %mul_532 = mul i32 %uk_x, %gl_119
  %sub_533 = sub i32 0, %mul_531
  %sub_534 = sub i32 %p_Ho, %mul_531
  %sub_535 = sub i32 0, %mul_532
  %sub_536 = sub i32 %p_Wo, %mul_532
  %mul_537 = mul i32 %uk_y, %mul_503
  %add_538 = add i32 %uk_k, %mul_537
  %mul_539 = mul i32 %uk_x, %mul_504
  %add_540 = add i32 %add_538, %mul_539
  %mul_541 = mul i32 %uk_y, %gl_124
  %add_542 = add i32 %mul_541, %gl_129
  %lt_550 = icmp slt i32 %add_542, %p_Y
  %lt_551 = icmp slt i32 0, %p_X
  %and_552 = and i1 %lt_550, %lt_551
  %mod_563 = srem i32 %tid_198, 8
  %mul_564 = mul i32 %mod_563, 8
  %ge_578 = icmp sge i32 %gl_94, %sub_533
  %lt_579 = icmp slt i32 %gl_94, %sub_534
  %and_580 = and i1 %ge_578, %lt_579
  %ge_581 = icmp sge i32 %gl_99, %sub_535
  %lt_582 = icmp slt i32 %gl_99, %sub_536
  %and_583 = and i1 %ge_581, %lt_582
  %and_584 = and i1 %and_580, %and_583
  %add_591 = add i32 %mul_564, %add_540
  %sel_592 = select i1 %and_584, i32 %add_591, i32 0
  %mul_593 = mul i32 %sel_592, 2
  %sel_594 = select i1 %and_584, i32 %mul_593, i32 2147483647
  %blv4.88 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_594, i32 0, i32 0)
  %bl8_595 = bitcast <4 x i32> %blv4.88 to <8 x half>
  %add_598 = add i32 128, %tid_198
  %div_599 = sdiv i32 %add_598, 8
  %add_635 = add i32 256, %tid_198
  %div_636 = sdiv i32 %add_635, 8
  %add_639 = add i32 %mul_210, %div_636
  %add_650 = add i32 %add_639, %gl_94
  %add_651 = add i32 %add_639, %gl_99
  %ge_652 = icmp sge i32 %add_650, %sub_533
  %lt_653 = icmp slt i32 %add_650, %sub_534
  %and_654 = and i1 %ge_652, %lt_653
  %ge_655 = icmp sge i32 %add_651, %sub_535
  %lt_656 = icmp slt i32 %add_651, %sub_536
  %and_657 = and i1 %ge_655, %lt_656
  %and_658 = and i1 %and_654, %and_657
  %mul_662 = mul i32 %add_651, %p_K
  %add_665 = add i32 %mul_662, %add_540
  %sel_666 = select i1 %and_658, i32 %add_665, i32 0
  %mul_667 = mul i32 %sel_666, 2
  %sel_668 = select i1 %and_658, i32 %mul_667, i32 2147483647
  %blv4.106 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_668, i32 0, i32 0)
  %bl8_669 = bitcast <4 x i32> %blv4.106 to <8 x half>
  %add_672 = add i32 384, %tid_198
  %div_673 = sdiv i32 %add_672, 8
  %add_676 = add i32 %mul_210, %div_673
  %add_687 = add i32 %add_676, %gl_94
  %add_688 = add i32 %add_676, %gl_99
  %ge_689 = icmp sge i32 %add_687, %sub_533
  %lt_690 = icmp slt i32 %add_687, %sub_534
  %and_691 = and i1 %ge_689, %lt_690
  %ge_692 = icmp sge i32 %add_688, %sub_535
  %lt_693 = icmp slt i32 %add_688, %sub_536
  %and_694 = and i1 %ge_692, %lt_693
  %and_695 = and i1 %and_691, %and_694
  %sel_703 = select i1 %and_695, i32 %add_540, i32 0
  %mul_704 = mul i32 %sel_703, 2
  %sel_705 = select i1 %and_695, i32 %mul_704, i32 2147483647
  %blv4.115 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_705, i32 0, i32 0)
  %bl8_706 = bitcast <4 x i32> %blv4.115 to <8 x half>
  %add_709 = add i32 512, %tid_198
  %div_710 = sdiv i32 %add_709, 8
  %add_713 = add i32 %mul_210, %div_710
  %add_724 = add i32 %add_713, %gl_94
  %add_725 = add i32 %add_713, %gl_99
  %ge_726 = icmp sge i32 %add_724, %sub_533
  %lt_727 = icmp slt i32 %add_724, %sub_534
  %and_728 = and i1 %ge_726, %lt_727
  %ge_729 = icmp sge i32 %add_725, %sub_535
  %lt_730 = icmp slt i32 %add_725, %sub_536
  %and_731 = and i1 %ge_729, %lt_730
  %and_732 = and i1 %and_728, %and_731
  %sel_740 = select i1 %and_732, i32 %add_540, i32 0
  %mul_741 = mul i32 %sel_740, 2
  %sel_742 = select i1 %and_732, i32 %mul_741, i32 2147483647
  %blv4.124 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_742, i32 0, i32 0)
  %bl8_743 = bitcast <4 x i32> %blv4.124 to <8 x half>
  %add_783 = add i32 768, %tid_198
  %div_784 = sdiv i32 %add_783, 8
  %add_787 = add i32 %mul_210, %div_784
  %add_798 = add i32 %add_787, %gl_94
  %add_799 = add i32 %add_787, %gl_99
  %ge_800 = icmp sge i32 %add_798, %sub_533
  %lt_801 = icmp slt i32 %add_798, %sub_534
  %and_802 = and i1 %ge_800, %lt_801
  %ge_803 = icmp sge i32 %add_799, %sub_535
  %lt_804 = icmp slt i32 %add_799, %sub_536
  %and_805 = and i1 %ge_803, %lt_804
  %and_806 = and i1 %and_802, %and_805
  %sel_816 = select i1 %and_806, i32 0, i32 2147483647
  %blv4.142 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_816, i32 0, i32 0)
  %bl8_817 = bitcast <4 x i32> %blv4.142 to <8 x half>
  %add_820 = add i32 896, %tid_198
  %div_821 = sdiv i32 %add_820, 8
  %add_824 = add i32 %mul_210, %div_821
  %add_835 = add i32 %add_824, %gl_94
  %add_836 = add i32 %add_824, %gl_99
  %ge_837 = icmp sge i32 %add_835, %sub_533
  %lt_838 = icmp slt i32 %add_835, %sub_534
  %and_839 = and i1 %ge_837, %lt_838
  %ge_840 = icmp sge i32 %add_836, %sub_535
  %lt_841 = icmp slt i32 %add_836, %sub_536
  %and_842 = and i1 %ge_840, %lt_841
  %and_843 = and i1 %and_839, %and_842
  %sel_853 = select i1 %and_843, i32 0, i32 2147483647
  %blv4.151 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_853, i32 0, i32 0)
  %bl8_854 = bitcast <4 x i32> %blv4.151 to <8 x half>
  %add_857 = add i32 1024, %tid_198
  %div_858 = sdiv i32 %add_857, 8
  %add_861 = add i32 %mul_210, %div_858
  %add_872 = add i32 %add_861, %gl_94
  %add_873 = add i32 %add_861, %gl_99
  %ge_874 = icmp sge i32 %add_872, %sub_533
  %lt_875 = icmp slt i32 %add_872, %sub_534
  %and_876 = and i1 %ge_874, %lt_875
  %ge_877 = icmp sge i32 %add_873, %sub_535
  %lt_878 = icmp slt i32 %add_873, %sub_536
  %and_879 = and i1 %ge_877, %lt_878
  %and_880 = and i1 %and_876, %and_879
  %sel_890 = select i1 %and_880, i32 0, i32 2147483647
  %blv4.160 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_890, i32 0, i32 0)
  %bl8_891 = bitcast <4 x i32> %blv4.160 to <8 x half>
  %add_894 = add i32 1152, %tid_198
  %div_895 = sdiv i32 %add_894, 8
  %add_898 = add i32 %mul_210, %div_895
  %add_909 = add i32 %add_898, %gl_94
  %add_910 = add i32 %add_898, %gl_99
  %ge_911 = icmp sge i32 %add_909, %sub_533
  %lt_912 = icmp slt i32 %add_909, %sub_534
  %and_913 = and i1 %ge_911, %lt_912
  %ge_914 = icmp sge i32 %add_910, %sub_535
  %lt_915 = icmp slt i32 %add_910, %sub_536
  %and_916 = and i1 %ge_914, %lt_915
  %and_917 = and i1 %and_913, %and_916
  %sel_927 = select i1 %and_917, i32 0, i32 2147483647
  %blv4.169 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_927, i32 0, i32 0)
  %bl8_928 = bitcast <4 x i32> %blv4.169 to <8 x half>
  %add_931 = add i32 1280, %tid_198
  %div_932 = sdiv i32 %add_931, 8
  %add_935 = add i32 %mul_210, %div_932
  %add_946 = add i32 %add_935, %gl_94
  %add_947 = add i32 %add_935, %gl_99
  %ge_948 = icmp sge i32 %add_946, %sub_533
  %lt_949 = icmp slt i32 %add_946, %sub_534
  %and_950 = and i1 %ge_948, %lt_949
  %ge_951 = icmp sge i32 %add_947, %sub_535
  %lt_952 = icmp slt i32 %add_947, %sub_536
  %and_953 = and i1 %ge_951, %lt_952
  %and_954 = and i1 %and_950, %and_953
  %sel_964 = select i1 %and_954, i32 0, i32 2147483647
  %blv4.178 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_964, i32 0, i32 0)
  %bl8_965 = bitcast <4 x i32> %blv4.178 to <8 x half>
  %add_968 = add i32 1408, %tid_198
  %div_969 = sdiv i32 %add_968, 8
  %add_972 = add i32 %mul_210, %div_969
  %add_983 = add i32 %add_972, %gl_94
  %add_984 = add i32 %add_972, %gl_99
  %ge_985 = icmp sge i32 %add_983, %sub_533
  %lt_986 = icmp slt i32 %add_983, %sub_534
  %and_987 = and i1 %ge_985, %lt_986
  %ge_988 = icmp sge i32 %add_984, %sub_535
  %lt_989 = icmp slt i32 %add_984, %sub_536
  %and_990 = and i1 %ge_988, %lt_989
  %and_991 = and i1 %and_987, %and_990
  %sel_1001 = select i1 %and_991, i32 0, i32 2147483647
  %blv4.187 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_1001, i32 0, i32 0)
  %bl8_1002 = bitcast <4 x i32> %blv4.187 to <8 x half>
  %div_1006 = sdiv i32 %tid_198, 8
  %add_1009 = add i32 %mul_210, %div_1006
  %add_1020 = add i32 %add_1009, %gl_94
  %add_1021 = add i32 %add_1009, %gl_99
  %ge_1022 = icmp sge i32 %add_1020, %sub_533
  %lt_1023 = icmp slt i32 %add_1020, %sub_534
  %and_1024 = and i1 %ge_1022, %lt_1023
  %ge_1025 = icmp sge i32 %add_1021, %sub_535
  %lt_1026 = icmp slt i32 %add_1021, %sub_536
  %and_1027 = and i1 %ge_1025, %lt_1026
  %and_1028 = and i1 %and_1024, %and_1027
  %sel_1038 = select i1 %and_1028, i32 0, i32 2147483647
  %blv4.196 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_1038, i32 0, i32 0)
  %bl8_1039 = bitcast <4 x i32> %blv4.196 to <8 x half>
  %sel_1169 = select i1 %and_552, i32 0, i32 2147483647
  %blv4.224 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_223, i32 %sel_1169, i32 0, i32 0)
  %bl8_1170 = bitcast <4 x i32> %blv4.224 to <8 x half>
  %gep.225 = getelementptr [256 x [72 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 0, i32 %mul_564
  store <8 x half> %bl8_595, ptr addrspace(3) %gep.225, align 16
  %gep.226 = getelementptr [256 x [72 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_599, i32 0
  store <8 x half> zeroinitializer, ptr addrspace(3) %gep.226, align 16
  %gep.227 = getelementptr [256 x [72 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_636, i32 0
  store <8 x half> %bl8_669, ptr addrspace(3) %gep.227, align 16
  %gep.228 = getelementptr [256 x [72 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_673, i32 0
  store <8 x half> %bl8_706, ptr addrspace(3) %gep.228, align 16
  %gep.229 = getelementptr [256 x [72 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_710, i32 0
  store <8 x half> %bl8_743, ptr addrspace(3) %gep.229, align 16
  store <8 x half> zeroinitializer, ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd, align 16
  %gep.231 = getelementptr [256 x [72 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_784, i32 0
  store <8 x half> %bl8_817, ptr addrspace(3) %gep.231, align 16
  %gep.232 = getelementptr [256 x [72 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_821, i32 0
  store <8 x half> %bl8_854, ptr addrspace(3) %gep.232, align 16
  %gep.233 = getelementptr [256 x [72 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_858, i32 0
  store <8 x half> %bl8_891, ptr addrspace(3) %gep.233, align 16
  %gep.234 = getelementptr [256 x [72 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_895, i32 0
  store <8 x half> %bl8_928, ptr addrspace(3) %gep.234, align 16
  %gep.235 = getelementptr [256 x [72 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_932, i32 0
  store <8 x half> %bl8_965, ptr addrspace(3) %gep.235, align 16
  %gep.236 = getelementptr [256 x [72 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_969, i32 0
  store <8 x half> %bl8_1002, ptr addrspace(3) %gep.236, align 16
  %gep.237 = getelementptr [256 x [72 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_1006, i32 0
  store <8 x half> %bl8_1039, ptr addrspace(3) %gep.237, align 16
  store <8 x half> %bl8_1170, ptr addrspace(3) null, align 16
  call void @llvm.amdgcn.s.waitcnt(i32 112)
  %add_1314 = add i32 %uk_k, 64
  %ge_1315 = icmp sge i32 %add_1314, %p_K
  %sel_1316 = select i1 %ge_1315, i32 0, i32 %add_1314
  %sel_1317 = select i1 %ge_1315, i32 1, i32 0
  %add_1318 = add i32 %uk_x, %sel_1317
  %ge_1319 = icmp sge i32 %add_1318, %gl_109
  %sel_1320 = select i1 %ge_1319, i32 0, i32 %add_1318
  %sel_1321 = select i1 %ge_1319, i32 1, i32 0
  %add_1322 = add i32 %uk_y, %sel_1321
  br label %for.latch.9

for.latch.9:                                      ; preds = %for.body.8
  %iv.next.for.header.7 = add i32 %k0, 64
  br label %for.header.7

for.exit.10:                                      ; preds = %for.header.7
  br label %for.header.11

for.header.11:                                    ; preds = %for.latch.13, %for.exit.10
  %k1 = phi i32 [ %sel_519, %for.exit.10 ], [ 0, %for.latch.13 ]
  %cmp.297 = icmp slt i32 %k1, %gl_79
  br i1 %cmp.297, label %for.body.12, label %for.exit.14

for.body.12:                                      ; preds = %for.header.11
  %div_1340 = sdiv i32 %tid_198, 8
  %mod_1341 = srem i32 %tid_198, 8
  %mul_1342 = mul i32 %mod_1341, 8
  %add_1343 = add i32 %mul_210, %div_1340
  %add_1344 = add i32 %k1, %mul_1342
  %za64.298 = zext i32 %add_1344 to i64
  %zb64.299 = zext i32 %gl_167 to i64
  %prod64.300 = mul i64 %za64.298, %zb64.299
  %hi64.301 = lshr i64 %prod64.300, 32
  %umh_1345 = trunc i64 %hi64.301 to i32
  %add_1346 = add i32 %umh_1345, %add_1344
  %lshr_1347 = lshr i32 %add_1346, %gl_170
  %mul_1348 = mul i32 %lshr_1347, %p_K
  %sub_1349 = sub i32 %add_1344, %mul_1348
  %za64.302 = zext i32 %lshr_1347 to i64
  %zb64.303 = zext i32 %gl_173 to i64
  %prod64.304 = mul i64 %za64.302, %zb64.303
  %hi64.305 = lshr i64 %prod64.304, 32
  %umh_1350 = trunc i64 %hi64.305 to i32
  %add_1351 = add i32 %umh_1350, %lshr_1347
  %lshr_1352 = lshr i32 %add_1351, %gl_176
  %mul_1353 = mul i32 %lshr_1352, %gl_109
  %sub_1354 = sub i32 %lshr_1347, %mul_1353
  %add_1365 = add i32 %add_1343, %gl_94
  %mul_1366 = mul i32 %lshr_1352, %gl_114
  %add_1367 = add i32 %add_1365, %mul_1366
  %add_1368 = add i32 %add_1343, %gl_99
  %mul_1369 = mul i32 %sub_1354, %gl_119
  %add_1370 = add i32 %add_1368, %mul_1369
  %ult_1371 = icmp ult i32 %add_1367, %p_Ho
  %ult_1372 = icmp ult i32 %add_1370, %p_Wo
  %lt_1373 = icmp slt i32 %sub_1349, %p_K
  %and_1374 = and i1 %ult_1371, %ult_1372
  %and_1375 = and i1 %and_1374, %lt_1373
  %sel_1386 = select i1 %and_1375, i32 0, i32 2147483647
  %blv4.314 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_1386, i32 0, i32 0)
  %bl8_1387 = bitcast <4 x i32> %blv4.314 to <8 x half>
  %gep.315 = getelementptr [256 x [72 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_1340, i32 %mul_1342
  store <8 x half> %bl8_1387, ptr addrspace(3) %gep.315, align 16
  %add_1390 = add i32 128, %tid_198
  %div_1391 = sdiv i32 %add_1390, 8
  %mod_1392 = srem i32 %add_1390, 8
  %mul_1393 = mul i32 %mod_1392, 8
  %add_1394 = add i32 %mul_210, %div_1391
  %add_1395 = add i32 %k1, %mul_1393
  %za64.316 = zext i32 %add_1395 to i64
  %zb64.317 = zext i32 %gl_167 to i64
  %prod64.318 = mul i64 %za64.316, %zb64.317
  %hi64.319 = lshr i64 %prod64.318, 32
  %umh_1396 = trunc i64 %hi64.319 to i32
  %add_1397 = add i32 %umh_1396, %add_1395
  %lshr_1398 = lshr i32 %add_1397, %gl_170
  %mul_1399 = mul i32 %lshr_1398, %p_K
  %sub_1400 = sub i32 %add_1395, %mul_1399
  %za64.320 = zext i32 %lshr_1398 to i64
  %zb64.321 = zext i32 %gl_173 to i64
  %prod64.322 = mul i64 %za64.320, %zb64.321
  %hi64.323 = lshr i64 %prod64.322, 32
  %umh_1401 = trunc i64 %hi64.323 to i32
  %add_1402 = add i32 %umh_1401, %lshr_1398
  %lshr_1403 = lshr i32 %add_1402, %gl_176
  %mul_1404 = mul i32 %lshr_1403, %gl_109
  %sub_1405 = sub i32 %lshr_1398, %mul_1404
  %add_1416 = add i32 %add_1394, %gl_94
  %mul_1417 = mul i32 %lshr_1403, %gl_114
  %add_1418 = add i32 %add_1416, %mul_1417
  %add_1419 = add i32 %add_1394, %gl_99
  %mul_1420 = mul i32 %sub_1405, %gl_119
  %add_1421 = add i32 %add_1419, %mul_1420
  %ult_1422 = icmp ult i32 %add_1418, %p_Ho
  %ult_1423 = icmp ult i32 %add_1421, %p_Wo
  %lt_1424 = icmp slt i32 %sub_1400, %p_K
  %and_1425 = and i1 %ult_1422, %ult_1423
  %and_1426 = and i1 %and_1425, %lt_1424
  %mul_1431 = mul i32 %add_1421, %p_K
  %add_1432 = add i32 %mul_1431, %sub_1400
  %sel_1435 = select i1 %and_1426, i32 %add_1432, i32 0
  %mul_1436 = mul i32 %sel_1435, 2
  %sel_1437 = select i1 %and_1426, i32 %mul_1436, i32 2147483647
  %blv4.332 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_1437, i32 0, i32 0)
  %bl8_1438 = bitcast <4 x i32> %blv4.332 to <8 x half>
  %gep.333 = getelementptr [256 x [72 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_1391, i32 %mul_1393
  store <8 x half> %bl8_1438, ptr addrspace(3) %gep.333, align 16
  %add_1441 = add i32 256, %tid_198
  %div_1442 = sdiv i32 %add_1441, 8
  %mod_1443 = srem i32 %add_1441, 8
  %mul_1444 = mul i32 %mod_1443, 8
  %add_1445 = add i32 %mul_210, %div_1442
  %add_1446 = add i32 %k1, %mul_1444
  %za64.334 = zext i32 %add_1446 to i64
  %zb64.335 = zext i32 %gl_167 to i64
  %prod64.336 = mul i64 %za64.334, %zb64.335
  %hi64.337 = lshr i64 %prod64.336, 32
  %umh_1447 = trunc i64 %hi64.337 to i32
  %add_1448 = add i32 %umh_1447, %add_1446
  %lshr_1449 = lshr i32 %add_1448, %gl_170
  %za64.338 = zext i32 %lshr_1449 to i64
  %zb64.339 = zext i32 %gl_173 to i64
  %prod64.340 = mul i64 %za64.338, %zb64.339
  %hi64.341 = lshr i64 %prod64.340, 32
  %umh_1452 = trunc i64 %hi64.341 to i32
  %add_1453 = add i32 %umh_1452, %lshr_1449
  %lshr_1454 = lshr i32 %add_1453, %gl_176
  %mul_1455 = mul i32 %lshr_1454, %gl_109
  %sub_1456 = sub i32 %lshr_1449, %mul_1455
  %mul_1468 = mul i32 %lshr_1454, %gl_114
  %add_1470 = add i32 %add_1445, %gl_99
  %mul_1471 = mul i32 %sub_1456, %gl_119
  %add_1472 = add i32 %add_1470, %mul_1471
  %ult_1473 = icmp ult i32 %mul_1468, %p_Ho
  %ult_1474 = icmp ult i32 %add_1472, %p_Wo
  %lt_1475 = icmp slt i32 0, %p_K
  %and_1476 = and i1 %ult_1473, %ult_1474
  %and_1477 = and i1 %and_1476, %lt_1475
  %sel_1488 = select i1 %and_1477, i32 0, i32 2147483647
  %blv4.350 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_1488, i32 0, i32 0)
  %bl8_1489 = bitcast <4 x i32> %blv4.350 to <8 x half>
  %gep.351 = getelementptr [256 x [72 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_1442, i32 %mul_1444
  store <8 x half> %bl8_1489, ptr addrspace(3) %gep.351, align 16
  %add_1492 = add i32 384, %tid_198
  %div_1493 = sdiv i32 %add_1492, 8
  %mod_1494 = srem i32 %add_1492, 8
  %mul_1495 = mul i32 %mod_1494, 8
  %add_1496 = add i32 %mul_210, %div_1493
  %add_1497 = add i32 %k1, %mul_1495
  %za64.352 = zext i32 %add_1497 to i64
  %zb64.353 = zext i32 %gl_167 to i64
  %prod64.354 = mul i64 %za64.352, %zb64.353
  %hi64.355 = lshr i64 %prod64.354, 32
  %umh_1498 = trunc i64 %hi64.355 to i32
  %add_1499 = add i32 %umh_1498, %add_1497
  %lshr_1500 = lshr i32 %add_1499, %gl_170
  %add_1518 = add i32 %add_1496, %gl_94
  %add_1521 = add i32 %add_1496, %gl_99
  %mul_1522 = mul i32 %lshr_1500, %gl_119
  %add_1523 = add i32 %add_1521, %mul_1522
  %ult_1524 = icmp ult i32 %add_1518, %p_Ho
  %ult_1525 = icmp ult i32 %add_1523, %p_Wo
  %lt_1526 = icmp slt i32 %add_1497, %p_K
  %and_1527 = and i1 %ult_1524, %ult_1525
  %and_1528 = and i1 %and_1527, %lt_1526
  %sel_1539 = select i1 %and_1528, i32 0, i32 2147483647
  %blv4.368 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_1539, i32 0, i32 0)
  %bl8_1540 = bitcast <4 x i32> %blv4.368 to <8 x half>
  %gep.369 = getelementptr [256 x [72 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_1493, i32 %mul_1495
  store <8 x half> %bl8_1540, ptr addrspace(3) %gep.369, align 16
  %add_1543 = add i32 512, %tid_198
  %div_1544 = sdiv i32 %add_1543, 8
  %mod_1545 = srem i32 %add_1543, 8
  %mul_1546 = mul i32 %mod_1545, 8
  %add_1548 = add i32 %k1, %mul_1546
  %lshr_1551 = lshr i32 %add_1548, %gl_170
  %mul_1552 = mul i32 %lshr_1551, %p_K
  %sub_1553 = sub i32 %add_1548, %mul_1552
  %mul_1573 = mul i32 %lshr_1551, %gl_119
  %add_1574 = add i32 %gl_99, %mul_1573
  %ult_1575 = icmp ult i32 0, %p_Ho
  %ult_1576 = icmp ult i32 %add_1574, %p_Wo
  %lt_1577 = icmp slt i32 %sub_1553, %p_K
  %and_1578 = and i1 %ult_1575, %ult_1576
  %and_1579 = and i1 %and_1578, %lt_1577
  %sel_1590 = select i1 %and_1579, i32 0, i32 2147483647
  %blv4.386 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_1590, i32 0, i32 0)
  %bl8_1591 = bitcast <4 x i32> %blv4.386 to <8 x half>
  %gep.387 = getelementptr [256 x [72 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_1544, i32 %mul_1546
  store <8 x half> %bl8_1591, ptr addrspace(3) %gep.387, align 16
  store <8 x half> zeroinitializer, ptr addrspace(3) null, align 16
  %add_1645 = add i32 768, %tid_198
  %div_1646 = sdiv i32 %add_1645, 8
  %mod_1647 = srem i32 %add_1645, 8
  %mul_1648 = mul i32 %mod_1647, 8
  %add_1649 = add i32 %mul_210, %div_1646
  %add_1650 = add i32 %k1, %mul_1648
  %lshr_1653 = lshr i32 %add_1650, %gl_170
  %za64.410 = zext i32 %lshr_1653 to i64
  %zb64.411 = zext i32 %gl_173 to i64
  %prod64.412 = mul i64 %za64.410, %zb64.411
  %hi64.413 = lshr i64 %prod64.412, 32
  %umh_1656 = trunc i64 %hi64.413 to i32
  %add_1657 = add i32 %umh_1656, %lshr_1653
  %lshr_1658 = lshr i32 %add_1657, %gl_176
  %mul_1664 = mul i32 %add_1649, %mul_217
  %sub_1665 = sub i32 %add_1649, %mul_1664
  %mul_1672 = mul i32 %lshr_1658, %gl_114
  %add_1673 = add i32 %gl_94, %mul_1672
  %add_1674 = add i32 %sub_1665, %gl_99
  %ult_1677 = icmp ult i32 %add_1673, %p_Ho
  %ult_1678 = icmp ult i32 %add_1674, %p_Wo
  %lt_1679 = icmp slt i32 %add_1650, %p_K
  %and_1680 = and i1 %ult_1677, %ult_1678
  %and_1681 = and i1 %and_1680, %lt_1679
  %mul_1682 = mul i32 %add_1649, %p_Ho
  %add_1683 = add i32 %mul_1682, %add_1673
  %mul_1684 = mul i32 %p_Wo, %p_K
  %mul_1685 = mul i32 %add_1683, %mul_1684
  %mul_1686 = mul i32 %add_1674, %p_K
  %add_1687 = add i32 %mul_1686, %add_1650
  %add_1688 = add i32 %mul_1685, %add_1687
  %sel_1690 = select i1 %and_1681, i32 %add_1688, i32 0
  %mul_1691 = mul i32 %sel_1690, 2
  %sel_1692 = select i1 %and_1681, i32 %mul_1691, i32 2147483647
  %blv4.422 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_1692, i32 0, i32 0)
  %bl8_1693 = bitcast <4 x i32> %blv4.422 to <8 x half>
  %gep.423 = getelementptr [256 x [72 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_1646, i32 %mul_1648
  store <8 x half> %bl8_1693, ptr addrspace(3) %gep.423, align 16
  %mod_1698 = srem i32 %tid_198, 8
  %mul_1699 = mul i32 %mod_1698, 8
  %add_1701 = add i32 %k1, %mul_1699
  %za64.424 = zext i32 %add_1701 to i64
  %zb64.425 = zext i32 %gl_167 to i64
  %prod64.426 = mul i64 %za64.424, %zb64.425
  %hi64.427 = lshr i64 %prod64.426, 32
  %umh_1702 = trunc i64 %hi64.427 to i32
  %add_1703 = add i32 %umh_1702, %add_1701
  %lshr_1704 = lshr i32 %add_1703, %gl_170
  %mul_1705 = mul i32 %lshr_1704, %p_K
  %sub_1706 = sub i32 %add_1701, %mul_1705
  %za64.428 = zext i32 %lshr_1704 to i64
  %zb64.429 = zext i32 %gl_173 to i64
  %prod64.430 = mul i64 %za64.428, %zb64.429
  %hi64.431 = lshr i64 %prod64.430, 32
  %umh_1707 = trunc i64 %hi64.431 to i32
  %add_1708 = add i32 %umh_1707, %lshr_1704
  %lshr_1709 = lshr i32 %add_1708, %gl_176
  %mul_1710 = mul i32 %lshr_1709, %gl_109
  %sub_1711 = sub i32 %lshr_1704, %mul_1710
  %add_1722 = add i32 %mul_210, %gl_94
  %mul_1723 = mul i32 %lshr_1709, %gl_114
  %add_1724 = add i32 %add_1722, %mul_1723
  %add_1725 = add i32 %mul_210, %gl_99
  %mul_1726 = mul i32 %sub_1711, %gl_119
  %add_1727 = add i32 %add_1725, %mul_1726
  %ult_1728 = icmp ult i32 %add_1724, %p_Ho
  %ult_1729 = icmp ult i32 %add_1727, %p_Wo
  %lt_1730 = icmp slt i32 %sub_1706, %p_K
  %and_1731 = and i1 %ult_1728, %ult_1729
  %and_1732 = and i1 %and_1731, %lt_1730
  %sel_1743 = select i1 %and_1732, i32 0, i32 2147483647
  %blv4.440 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_1743, i32 0, i32 0)
  %bl8_1744 = bitcast <4 x i32> %blv4.440 to <8 x half>
  %gep.441 = getelementptr [256 x [72 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 0, i32 %mul_1699
  store <8 x half> %bl8_1744, ptr addrspace(3) %gep.441, align 16
  %add_1747 = add i32 1024, %tid_198
  %div_1748 = sdiv i32 %add_1747, 8
  %mod_1749 = srem i32 %add_1747, 8
  %mul_1750 = mul i32 %mod_1749, 8
  %add_1752 = add i32 %k1, %mul_1750
  %za64.442 = zext i32 %add_1752 to i64
  %zb64.443 = zext i32 %gl_167 to i64
  %prod64.444 = mul i64 %za64.442, %zb64.443
  %hi64.445 = lshr i64 %prod64.444, 32
  %umh_1753 = trunc i64 %hi64.445 to i32
  %add_1754 = add i32 %umh_1753, %add_1752
  %lshr_1755 = lshr i32 %add_1754, %gl_170
  %mul_1756 = mul i32 %lshr_1755, %p_K
  %sub_1757 = sub i32 %add_1752, %mul_1756
  %za64.446 = zext i32 %lshr_1755 to i64
  %zb64.447 = zext i32 %gl_173 to i64
  %prod64.448 = mul i64 %za64.446, %zb64.447
  %hi64.449 = lshr i64 %prod64.448, 32
  %umh_1758 = trunc i64 %hi64.449 to i32
  %add_1759 = add i32 %umh_1758, %lshr_1755
  %lshr_1760 = lshr i32 %add_1759, %gl_176
  %mul_1761 = mul i32 %lshr_1760, %gl_109
  %sub_1762 = sub i32 %lshr_1755, %mul_1761
  %mul_1774 = mul i32 %lshr_1760, %gl_114
  %add_1775 = add i32 %gl_94, %mul_1774
  %mul_1777 = mul i32 %sub_1762, %gl_119
  %add_1778 = add i32 %gl_99, %mul_1777
  %ult_1779 = icmp ult i32 %add_1775, %p_Ho
  %ult_1780 = icmp ult i32 %add_1778, %p_Wo
  %lt_1781 = icmp slt i32 %sub_1757, %p_K
  %and_1782 = and i1 %ult_1779, %ult_1780
  %and_1783 = and i1 %and_1782, %lt_1781
  %sel_1794 = select i1 %and_1783, i32 0, i32 2147483647
  %blv4.458 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_221, i32 %sel_1794, i32 0, i32 0)
  %bl8_1795 = bitcast <4 x i32> %blv4.458 to <8 x half>
  %gep.459 = getelementptr [256 x [72 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_1748, i32 %mul_1750
  store <8 x half> %bl8_1795, ptr addrspace(3) %gep.459, align 16
  %div_2162 = sdiv i32 %tid_198, 2
  %add_2166 = add i32 %k1, %div_2162
  %za64.586 = zext i32 %add_2166 to i64
  %zb64.587 = zext i32 %gl_167 to i64
  %prod64.588 = mul i64 %za64.586, %zb64.587
  %hi64.589 = lshr i64 %prod64.588, 32
  %umh_2167 = trunc i64 %hi64.589 to i32
  %add_2168 = add i32 %umh_2167, %add_2166
  %lshr_2169 = lshr i32 %add_2168, %gl_170
  %mul_2170 = mul i32 %lshr_2169, %p_K
  %sub_2171 = sub i32 %add_2166, %mul_2170
  %za64.590 = zext i32 %lshr_2169 to i64
  %zb64.591 = zext i32 %gl_173 to i64
  %prod64.592 = mul i64 %za64.590, %zb64.591
  %hi64.593 = lshr i64 %prod64.592, 32
  %umh_2172 = trunc i64 %hi64.593 to i32
  %add_2173 = add i32 %umh_2172, %lshr_2169
  %lshr_2174 = lshr i32 %add_2173, %gl_176
  %mul_2175 = mul i32 %lshr_2174, %gl_109
  %sub_2176 = sub i32 %lshr_2169, %mul_2175
  %mul_2177 = mul i32 %lshr_2174, %gl_124
  %add_2178 = add i32 %mul_2177, %gl_129
  %mul_2179 = mul i32 %sub_2176, %gl_134
  %lt_2181 = icmp slt i32 %add_2178, %p_Y
  %lt_2182 = icmp slt i32 %mul_2179, %p_X
  %and_2183 = and i1 %lt_2181, %lt_2182
  %lt_2184 = icmp slt i32 %sub_2171, %p_K
  %and_2185 = and i1 %and_2183, %lt_2184
  %mul_2186 = mul i32 %sub_2171, %p_Y
  %add_2187 = add i32 %mul_2186, %add_2178
  %mul_2188 = mul i32 %add_2187, %p_X
  %add_2189 = add i32 %mul_2188, %mul_2179
  %mul_2190 = mul i32 %add_2189, %p_C
  %add_2191 = add i32 %mul_2190, %mul_212
  %sel_2193 = select i1 %and_2185, i32 %add_2191, i32 0
  %mul_2194 = mul i32 %sel_2193, 2
  %sel_2195 = select i1 %and_2185, i32 %mul_2194, i32 2147483647
  %blv4.594 = call <4 x i32> @llvm.amdgcn.raw.ptr.buffer.load.v4i32(ptr addrspace(8) %rsrc_223, i32 %sel_2195, i32 0, i32 0)
  %bl8_2196 = bitcast <4 x i32> %blv4.594 to <8 x half>
  %gep.596 = getelementptr [64 x [24 x half]], ptr addrspace(3) null, i32 0, i32 %div_2162, i32 0
  store <8 x half> %bl8_2196, ptr addrspace(3) %gep.596, align 16
  call void @llvm.amdgcn.s.waitcnt(i32 112)
  br label %for.latch.13

for.latch.13:                                     ; preds = %for.body.12
  br label %for.header.11

for.exit.14:                                      ; preds = %for.header.11
  %div_2714 = sdiv i32 %tid_198, 2
  %mod_2715 = srem i32 %tid_198, 2
  %mul_2717 = mul i32 %mod_2715, 8
  %add_2719 = add i32 %mul_212, %mul_2717
  %lt_2720 = icmp slt i32 0, %gl_74
  %add_2722 = add i32 %add_2719, 8
  %le_2723 = icmp sle i32 %add_2722, %p_cpg
  %and_2724 = and i1 %lt_2720, %le_2723
  %ult_2740 = icmp ult i32 %gl_149, %p_Hi
  %ult_2741 = icmp ult i32 %gl_159, %p_Wi
  %and_2742 = and i1 %ult_2740, %ult_2741
  %and_2749 = and i1 %and_2724, %and_2742
  %sel_2751 = select i1 %and_2749, i32 0, i32 2147483647
  %smem.base.691 = getelementptr [256 x [16 x half]], ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd, i32 0, i32 %div_2714, i32 %mul_2717
  %av8_2752 = load <8 x half>, ptr addrspace(3) %smem.base.691, align 16
  %bsbc.692 = bitcast <8 x half> %av8_2752 to <4 x i32>
  call void @llvm.amdgcn.raw.ptr.buffer.store.v4i32(<4 x i32> %bsbc.692, ptr addrspace(8) %rsrc_225, i32 %sel_2751, i32 0, i32 0)
  ret void

; uselistorder directives
  uselistorder i32 %gl_79, { 2, 3, 0, 1 }
  uselistorder i32 %gl_94, { 0, 4, 1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 3, 2 }
  uselistorder i32 %gl_99, { 0, 4, 5, 1, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 3, 2 }
  uselistorder i32 %mul_161, { 3, 2, 1, 0 }
  uselistorder i32 %tid_198, { 1, 0, 2, 8, 3, 9, 10, 11, 12, 13, 5, 4, 6, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 7 }
  uselistorder i32 %mul_212, { 1, 0 }
  uselistorder i32 %mul_564, { 1, 0 }
  uselistorder i32 %add_1548, { 1, 0 }
  uselistorder i32 %add_1649, { 1, 2, 0 }
  uselistorder i32 %add_1650, { 1, 0, 2 }
  uselistorder i32 %add_1674, { 1, 0 }
  uselistorder i32 %mul_2179, { 1, 0 }
}

; Function Attrs: convergent nocallback nofree nounwind willreturn memory(argmem: read)
declare <4 x i16> @llvm.amdgcn.ds.read.tr16.b64.v4i16(ptr addrspace(3) captures(none)) #8

; uselistorder directives
uselistorder ptr addrspace(3) @smem_pool.rocke_bench_igemm_dgrad_N2H16W16C32_K32Y3X3_t256x16x64_w2x1_a16x16x32_compv4_cshuffle_kouter_ukd, { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 0, 17, 18, 19, 20, 21 }

attributes #0 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #1 = { convergent nocallback nofree nounwind willreturn }
attributes #2 = { convergent nocallback nofree nosync nounwind willreturn memory(none) }
attributes #3 = { nocallback nofree nosync nounwind willreturn }
attributes #4 = { nocallback nofree nounwind willreturn }
attributes #5 = { nocallback nofree nosync nounwind willreturn memory(argmem: read) }
attributes #6 = { nocallback nofree nosync nounwind willreturn memory(argmem: write) }
attributes #7 = { "amdgpu-flat-work-group-size"="64,128" }
attributes #8 = { convergent nocallback nofree nounwind willreturn memory(argmem: read) }
