# RUN: %stinkytofu-opt --arch gfx1250 %s -O0 --optimization-pipeline= --emit-asm
#
# An empty --optimization-pipeline= is OptimizationPipeline's default: the full gfx1250
# pipeline, as optimization_pipeline_default_o0.s runs it without the flag (entry prologue,
# the authored v_nop and s_mov_b32 s21, s23 gone, four v_nop between the second WMMA and its
# reader).
#
# CHECK: optimization_pipeline:
# CHECK-NEXT: s_mov_b64 s[64:65], 0
# CHECK-NEXT: v_nop
# CHECK-NEXT: global_prefetch_b8 v0, s[64:65]
# CHECK-NEXT: s_add_u32 s30, s23, s24
# CHECK: v_wmma_f32_16x16x32_bf16 v[88:95], v[96:103], v[80:87], v[88:95]
# CHECK-NEXT: v_nop
# CHECK-NEXT: v_nop
# CHECK-NEXT: v_nop
# CHECK-NEXT: v_nop
# CHECK-NEXT: v_add_f32 v100, v88, v89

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
