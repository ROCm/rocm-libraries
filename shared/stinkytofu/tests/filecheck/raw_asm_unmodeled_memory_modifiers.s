# RUN: %stinkytofu-opt --arch gfx1250 %s --emit-asm
#
# The typed GLOBAL and SMEM modifiers model only offset / th / scope (GLOBAL) and
# offset / glc / nv (SMEM). A line with any other cache-policy token (scale_offset,
# nv on a global access, scope on a scalar load) must round-trip verbatim as
# TEXTBLOCK instead of being re-emitted without that token, which would change its
# instruction words. Offset-only lines stay typed and print as before.
#
# CHECK: global_load_b32 v5, v1, s[2:3] offset:32 scale_offset
# CHECK-NEXT: global_store_b32 v[2:3], v0, off nv
# CHECK-NEXT: s_load_b96 s[20:22], s[2:3], s0 scope:SCOPE_SYS
# CHECK-NEXT: s_load_b32 s4, s[2:3], s0 offset:0x10 scale_offset nv
# CHECK-NEXT: global_load_b32 v5, v1, s[2:3] offset:32
# CHECK-NEXT: s_load_b96 s[20:22], s[2:3], 0x10 nv

.amdgcn_target "amdgcn-amd-amdhsa--gfx1250"
.text
global_load_b32 v5, v1, s[2:3] offset:32 scale_offset
global_store_b32 v[2:3], v0, off nv
s_load_b96 s[20:22], s[2:3], s0 scope:SCOPE_SYS
s_load_b32 s4, s[2:3], s0 offset:0x10 scale_offset nv
global_load_b32 v5, v1, s[2:3] offset:32
s_load_b96 s[20:22], s[2:3], 0x10 nv
