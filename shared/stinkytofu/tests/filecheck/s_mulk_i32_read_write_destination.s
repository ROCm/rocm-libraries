# RUN: %stinkytofu-opt --arch gfx1250 %s --from-label r_start --to-label r_end --AsmMovePropagationPass --emit-asm
#
# s_mulk_i32 computes sdst = sdst * simm16, so its destination is also a source.
# AsmMovePropagationPass must keep the move that sets s25 before the multiply; with
# a write-only destination it saw s25 redefined with no use in between and erased
# the move, so the multiply started from an older s25.
#
# CHECK: r_start:
# CHECK-NEXT: s_mov_b32 s25, s24
# CHECK-NEXT: s_mulk_i32 s25, 3
# CHECK-NEXT: s_mov_b32 s0, s25

.amdgcn_target "amdgcn-amd-amdhsa--gfx1250"
.text
r_start:
s_mov_b32 s25, s24
s_mulk_i32 s25, 3
s_mov_b32 s0, s25
r_end:
s_endpgm
