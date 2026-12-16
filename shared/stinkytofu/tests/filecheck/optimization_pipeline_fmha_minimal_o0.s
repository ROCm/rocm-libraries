# RUN: %stinkytofu-opt --arch gfx1250 %s -O0 --keep-authored=nop,mov,reuse --optimization-pipeline=fmha-minimal --emit-asm
#
# --optimization-pipeline sets ModuleOptions.OptimizationPipeline. fmha-minimal runs only
# VRegPlacementPass and InsertVgprMsbPass (optimization_pipeline_fmha_minimal_passes.s), so
# unlike the full pipeline on the same input (optimization_pipeline_default_o0.s) it adds no
# entry prologue (InsertInitialUnclausedVmemPass) and no v_nop between the second WMMA and the
# v_add_f32 reading its result (InsertCoexecHazardPass). The authored instructions stay as
# written; InsertVgprMsbPass may add an s_set_vgpr_msb before the WMMAs, depending on the VGPR
# MSB mode the host's toolchain reports. The run is not refused: under fmha-minimal the tool
# does not set RequiresXCntForVolatileVMEM and EnableXnackReplay, which it sets for gfx1250
# otherwise.
#
# CHECK-NOT: global_prefetch_b8
# CHECK: optimization_pipeline:
# CHECK-NEXT: s_mov_b32 s21, s23
# CHECK-NEXT: v_nop
# CHECK-NEXT: s_add_u32 s30, s21, s24
# CHECK-NEXT: s_mov_b32 s21, s26
# CHECK-NOT: global_prefetch_b8
# CHECK: v_wmma_f32_16x16x32_bf16 v[64:71], v[72:79], v[80:87], v[64:71]
# CHECK-NEXT: v_wmma_f32_16x16x32_bf16 v[88:95], v[96:103], v[80:87], v[88:95]
# CHECK-NEXT: v_add_f32 v100, v88, v89
# CHECK-NEXT: s_endpgm
# CHECK-NOT: global_prefetch_b8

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
