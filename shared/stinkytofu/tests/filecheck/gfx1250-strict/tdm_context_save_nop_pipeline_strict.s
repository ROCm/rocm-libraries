# RUN: %stinkytofu-opt --arch gfx1250-strict %s -O0 --emit-asm --TileA0=128 --TileB0=128 --TileM0=64 --NumWaves=4
#
# The v_nop after every tensor instruction is needed on the whole gfx12.5 family, so the
# gfx1250-strict stepping's pipeline adds it too. -O0 here (no scheduler, the path TensileLite
# takes for ScheduleIterAlg other than 4); ../tdm_context_save_nop_pipeline.s runs -O3.
#
# CHECK: tensor_load_to_lds s[0:3], s[4:11]
# CHECK-NEXT: v_nop
# CHECK-NEXT: s_mov_b32 s20, 1
# CHECK: tensor_load_to_lds s[12:15], s[16:23]
# CHECK-NEXT: v_nop
# CHECK-NEXT: tensor_store_from_lds s[24:27], s[28:35]
# CHECK-NEXT: v_nop
# CHECK-NEXT: s_wait_tensorcnt 0
# CHECK: s_endpgm

.amdgcn_target "amdgcn-amd-amdhsa--gfx1250-strict"
.text

tensor_load_to_lds s[0:3], s[4:11]
s_mov_b32 s20, 1
tensor_load_to_lds s[12:15], s[16:23]
tensor_store_from_lds s[24:27], s[28:35]
s_wait_tensorcnt 0
v_add_f32 v0, v1, v2
s_endpgm
