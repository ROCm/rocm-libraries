# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# The norm family's one pack (docs/jitkc-engines.md, "Shared family code"): jitkcEnginePackNorm()
# (JitkcNormPack.cpp) and every norm engine's host code. Each engine declares itself with
# hkp_jitkc_engine() in the hkp_engine.cmake of its own directory.
hkp_jitkc_pack(
    PACK Norm
    SOURCES JitkcNormPack.cpp
            rmsnorm/JitkcRmsNorm.cpp)
