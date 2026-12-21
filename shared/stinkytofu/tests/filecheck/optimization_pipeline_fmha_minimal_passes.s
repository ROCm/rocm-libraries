# RUN: %stinkytofu-opt --arch gfx1250 %s -O0 --optimization-pipeline=fmha-minimal --time-passes --emit-asm 2>&1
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
    s_endpgm
