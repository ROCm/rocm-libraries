# RUN: %stinkytofu-opt --arch gfx1250 %s -O3 --emit-asm --TileA0=128 --TileB0=128 --TileM0=64 --NumWaves=4
#
# The gfx1250 backend pipeline puts a v_nop directly after every tensor_load_to_lds and
# tensor_store_from_lds, after every pass that inserts instructions, so the emitted assembly
# keeps each pair together. This file runs -O3; the gfx1250-strict copy runs -O0. InsertTDMContextSaveNopPass_test.stir covers the
# pass's cases; this test covers its place in the pipeline. The tile flags are only there
# because the backend rejects a zeroed tile config.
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

.amdgcn_target "amdgcn-amd-amdhsa--gfx1250"
.text

tensor_load_to_lds s[0:3], s[4:11]
s_mov_b32 s20, 1
tensor_load_to_lds s[12:15], s[16:23]
tensor_store_from_lds s[24:27], s[28:35]
s_wait_tensorcnt 0
v_add_f32 v0, v1, v2
s_endpgm
