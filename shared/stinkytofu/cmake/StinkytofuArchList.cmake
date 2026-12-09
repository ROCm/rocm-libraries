# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# StinkyTofu Architecture List
# This file defines all supported architectures

# What "all" means: Gfx1250, Gfx1250v0 and Gfx1251. Gfx1250 (v1) and Gfx1250v0 (v0) are two
# steppings of the same chip: they report the same {12,5,0} ISA triple but are distinct GfxArchID
# identities. They ship together in one library so a single binary can serve both steppings, with
# the identity (not the triple) selecting the per-arch cost table. Gfx1251 has its own {12,5,1}
# triple and shares the gfx1250 pipeline. A build that wants a subset can still ask for it by name
# via -DSTINKYTOFU_ARCHS_TO_BUILD=Gfx1250 (or =Gfx1250v0, =Gfx1251).
set(STINKYTOFU_ALL_ARCHS
    Gfx1250
    Gfx1250v0
    Gfx1251
)
