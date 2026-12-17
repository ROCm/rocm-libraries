# RUN: %stinkytofu-opt --arch gfx1250 %s --from-label r_start --to-label r_end --AccumulateInstructionSizeDebugPass --emit-asm 2>&1
#
# The raw assembly parser keeps a bare vcc_lo as a LiteralString. Size costing
# still reads it as VCC: v_cndmask_b32, v_add_co_ci_u32 and v_subrev_co_ci_u32
# with VCC select / carry-in and carry-out keep the 4-byte VOP2 form
# (llvm-mc: _e32), and a scalar select or carry takes the 8-byte VOP3 form.
#
# CHECK: size=4 bytes
# CHECK-SAME: "st.v_subrev_co_ci_u32"(v1, v2, vcc_lo)
# CHECK: size=4 bytes
# CHECK-SAME: "st.v_add_co_ci_u32"(v1, v2, vcc_lo)
# CHECK: size=4 bytes
# CHECK-SAME: "st.v_cndmask_b32"(v1, v2, vcc_lo)
# CHECK: size=8 bytes
# CHECK-SAME: "st.v_subrev_co_ci_u32"(v1, v2, s3)
# CHECK: size=8 bytes
# CHECK-SAME: v0, s6 = "st.v_subrev_co_ci_u32"(v1, v2, vcc_lo)
# CHECK: size=8 bytes
# CHECK-SAME: "st.v_cndmask_b32"(v1, v2, s3)
# CHECK: total size = 36 bytes

.amdgcn_target "amdgcn-amd-amdhsa--gfx1250"
.text
r_start:
v_subrev_co_ci_u32 v0, vcc_lo, v1, v2, vcc_lo
v_add_co_ci_u32 v0, vcc_lo, v1, v2, vcc_lo
v_cndmask_b32 v0, v1, v2, vcc_lo
v_subrev_co_ci_u32 v0, vcc_lo, v1, v2, s3
v_subrev_co_ci_u32 v0, s6, v1, v2, vcc_lo
v_cndmask_b32 v0, v1, v2, s3
r_end:
s_endpgm
