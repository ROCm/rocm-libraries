# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
# Proof project for cmake/Jitkc.cmake: two AOT catalogs (rownorm, vadd) built at build time from copies of the
# kernels (KERNELS_DIR), so run.py can touch one and check that only its catalog recompiles.
# - rownorm: every shipped vector compiled, with the jitkc_artifact / jitkc_descriptor fields and the bundle.
# - vadd: --aot-select defaults without the fields: one AOT vector per dtype, the rest as JIT UKDs, on a
#   processor and a generic target.
# - vaddcat: a vadd copy with a catalog file and an imported module (run.py writes them), so its rule depends on
#   both through jitkc's depfile only.
# - vaddjit: vadd again with AOT_SELECT none: JIT UKDs only, no object, no verify test.
# All write their manifests outside the descriptor trees; all but vaddjit register jitkc_aot_verify_<NAME> (VERIFY).
# Configure with -DJITKC=<path to jitkc> -DKERNELS_DIR=<copied kernels dir>.
cmake_minimum_required(VERSION 3.25)
project(jitkc_cmake_aot LANGUAGES NONE)
enable_testing()
include(${CMAKE_CURRENT_LIST_DIR}/../../cmake/Jitkc.cmake)
jitkc_add_aot_catalog(NAME aot_rownorm DESCRIPTOR ${KERNELS_DIR}/rownorm/rownorm.jitkcd.json
                    ARCHS gfx1151 gfx942 OUTPUT_DIR aot/rownorm MANIFEST stamps/rownorm.manifest.json
                    VERIFY JITKC ${JITKC})
jitkc_add_aot_catalog(NAME aot_vadd DESCRIPTOR ${KERNELS_DIR}/vadd/vadd.jitkcd.json
                    ARCHS gfx1151 gfx11-generic OUTPUT_DIR aot/vadd MANIFEST stamps/vadd.manifest.json
                    AOT_SELECT defaults ARTIFACT_FIELDS OFF VERIFY JITKC ${JITKC})
jitkc_add_aot_catalog(NAME aot_vaddcat DESCRIPTOR ${KERNELS_DIR}/vaddcat/vadd.jitkcd.json
                    ARCHS gfx1151 OUTPUT_DIR aot/vaddcat MANIFEST stamps/vaddcat.manifest.json
                    VERIFY JITKC ${JITKC})
jitkc_add_aot_catalog(NAME jit_vadd DESCRIPTOR ${KERNELS_DIR}/vadd/vadd.jitkcd.json
                    ARCHS gfx1151 gfx942 OUTPUT_DIR aot/vaddjit MANIFEST stamps/vaddjit.manifest.json
                    AOT_SELECT none JITKC ${JITKC})
