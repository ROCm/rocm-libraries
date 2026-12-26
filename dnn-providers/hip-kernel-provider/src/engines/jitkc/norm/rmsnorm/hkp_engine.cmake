# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# jitkc:rmsnorm (DESIGN.md beside this file), registered as docs/jitkc-engines.md describes.
# The knob vectors whose tuning knobs are at their defaults (one per dtype) ship as prebuilt objects
# for every arch the build and jitkc share; every other shipped vector ships as a JIT entry, compiled
# at plan build. A fused plan, or an arch with no object, compiles at plan build too. Its lanes run
# the RMSNorm and fused RMSNorm+pointwise bundles. Its host code (JitkcRmsNorm.cpp) is in the norm
# family's pack (../hkp_engine.cmake).
hkp_jitkc_engine(
    NAME rmsnorm
    DESCRIPTOR kernels/rmsnorm/rmsnorm.jitkcd.json
    AOT_SELECT defaults
    ARTIFACT_FIELDS ON
    ARCHS ALL
    BUNDLES RMSNorm RMSNormPointwise
    CATEGORIES jitkc_rmsnorm_test_categories_integration.yaml)
