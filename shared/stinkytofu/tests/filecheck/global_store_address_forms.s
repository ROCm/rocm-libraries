# RUN: %stinkytofu-opt --arch gfx1250 %s --from-label r_start --to-label r_end --StinkyIRVerifierPass --emit-asm 2>&1
#
# global_store_b16 / b32 / d16_hi_b16 take a 64-bit vaddr with saddr off, or a 32-bit
# vaddr offset from an SGPR-pair saddr. The raw parser types both forms with the same
# descriptor, and the verifier takes the vaddr width from saddr, so both pass and
# print unchanged.
#
# CHECK-NOT: validation failed
# CHECK: r_start:
# CHECK-NEXT: global_store_b16 v3, v1, s[2:3]
# CHECK-NEXT: global_store_b16 v[2:3], v1, off
# CHECK-NEXT: global_store_b32 v3, v1, s[2:3] offset:16
# CHECK-NEXT: global_store_b32 v[2:3], v1, off offset:16
# CHECK-NEXT: global_store_d16_hi_b16 v3, v1, s[2:3]
# CHECK-NEXT: global_store_d16_hi_b16 v[2:3], v1, off

.amdgcn_target "amdgcn-amd-amdhsa--gfx1250"
.text
r_start:
global_store_b16 v3, v1, s[2:3]
global_store_b16 v[2:3], v1, off
global_store_b32 v3, v1, s[2:3] offset:16
global_store_b32 v[2:3], v1, off offset:16
global_store_d16_hi_b16 v3, v1, s[2:3]
global_store_d16_hi_b16 v[2:3], v1, off
r_end:
s_endpgm
