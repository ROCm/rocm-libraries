# RUN: %stinkytofu-opt --arch gfx1250 %s -O0 --emit-asm
#
# The input of optimization_pipeline_fmha_minimal_o0.s without --optimization-pipeline: the
# full gfx1250 pipeline. InsertInitialUnclausedVmemPass adds the entry prologue,
# StinkyRemoveNopPass removes the authored v_nop, AsmMovePropagationPass rewrites the read of
# s21 to s23 and erases the dead s_mov_b32, SetMatrixReusePass marks the shared B matrix for
# reuse, and InsertCoexecHazardPass puts four v_nop between the second WMMA and the v_add_f32
# reading its result. optimization_pipeline_empty_o0.s gives the same with an empty
# --optimization-pipeline=.
#
# CHECK: optimization_pipeline:
# CHECK-NEXT: s_mov_b64 s[64:65], 0
# CHECK-NEXT: v_nop
# CHECK-NEXT: global_prefetch_b8 v0, s[64:65]
# CHECK-NEXT: s_add_u32 s30, s23, s24
# CHECK-NEXT: s_mov_b32 s21, s26
# CHECK: v_wmma_f32_16x16x32_bf16 v[64:71], v[72:79], v[80:87], v[64:71] matrix_b_reuse
# CHECK-NEXT: v_wmma_f32_16x16x32_bf16 v[88:95], v[96:103], v[80:87], v[88:95]
# CHECK-NEXT: v_nop
# CHECK-NEXT: v_nop
# CHECK-NEXT: v_nop
# CHECK-NEXT: v_nop
# CHECK-NEXT: v_add_f32 v100, v88, v89
# CHECK-NEXT: s_endpgm

.amdgcn_target "amdgcn-amd-amdhsa--gfx1250"
.text

optimization_pipeline:
    s_mov_b32 s21, s23
    v_nop
    s_add_u32 s30, s21, s24
    s_mov_b32 s21, s26
    v_wmma_f32_16x16x32_bf16 v[64:71], v[72:79], v[80:87], v[64:71]
    v_wmma_f32_16x16x32_bf16 v[88:95], v[96:103], v[80:87], v[88:95]
    v_add_f32 v100, v88, v89
    s_endpgm
