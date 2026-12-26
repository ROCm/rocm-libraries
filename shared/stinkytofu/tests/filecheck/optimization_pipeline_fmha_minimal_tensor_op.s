# RUN: %stinkytofu-opt --arch gfx1250 %s -O0 --optimization-pipeline=fmha-minimal --emit-asm
#
# fmha-minimal does not run InsertTensorOpVNopPass, so the v_nop after a tensor op is the
# producer's. The tool does not set RequiresVNopAfterTensorOp under fmha-minimal, which refuses
# it, so the run is not refused (a refused run aborts with nothing on stdout), and no v_nop is
# placed after the tensor ops. With the option set, InsertTensorOpVNopPass places one after each
# (insert_tensor_op_vnop.stir).
#
# CHECK-NOT: v_nop
# CHECK: optimization_pipeline:
# CHECK-NEXT: tensor_load_to_lds s[0:3], s[4:11]
# CHECK-NEXT: s_mov_b32 s40, s41
# CHECK-NEXT: tensor_load_to_lds s[12:15], s[16:23]
# CHECK-NEXT: s_endpgm
# CHECK-NOT: v_nop

.amdgcn_target "amdgcn-amd-amdhsa--gfx1250"
.text

optimization_pipeline:
    tensor_load_to_lds s[0:3], s[4:11]
    s_mov_b32 s40, s41
    tensor_load_to_lds s[12:15], s[16:23]
    s_endpgm
