# RUN: %stinkytofu-opt --arch gfx1250 %s -O0 --keep-authored=nop,mov,reuse --optimization-pipeline=fmha-minimal --time-passes --emit-asm 2>&1
#
# The --time-passes report (stderr) of fmha-minimal has exactly two rows: VRegPlacementPass and
# InsertVgprMsbPass, which reports itself as "Insert VGPR MSB". Rows are sorted by self time,
# so either may come first; a pass has one row however often it runs.
#
# CHECK: ===== StinkyTofu pass timing
# CHECK-NEXT: self(s)
# CHECK-NEXT: {{  (Insert VGPR MSB|VRegPlacementPass)$}}
# CHECK-NEXT: {{  (Insert VGPR MSB|VRegPlacementPass)$}}
# CHECK-NEXT: {{^ *[0-9.]+  total$}}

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
