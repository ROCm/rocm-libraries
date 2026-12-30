###############################################################################
 #
 # MIT License
 #
 # Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 #
 # Permission is hereby granted, free of charge, to any person obtaining a copy
 # of this software and associated documentation files (the "Software"), to deal
 # in the Software without restriction, including without limitation the rights
 # to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 # copies of the Software, and to permit persons to whom the Software is
 # furnished to do so, subject to the following conditions:
 #
 # The above copyright notice and this permission notice shall be included in
 # all copies or substantial portions of the Software.
 #
 # THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 # IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 # FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 # AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 # LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 # OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 # SOFTWARE.
 #
 ###############################################################################

# Compile-time checks that must build.
#
# Each source becomes an object library in the default build, so a regression
# fails the build. Nothing runs and nothing is installed.

# Mixed fp8 x bf8 mma_sync is supported on gfx942 (float8_fnuz_t x bfloat8_fnuz_t),
# gfx950, gfx1200 and gfx1201 (float8_t x bfloat8_t).
# The kernels have no architecture guard, so the host pass compiles them as well.
# Targets without these fp8 formats correctly reject mixed fp8 in their device
# pass, so they are removed from this source.
set(ROCWMMA_MIXED_FP8_TARGETS ${GPU_TARGETS})
list(FILTER ROCWMMA_MIXED_FP8_TARGETS INCLUDE REGEX "^gfx(942|950|120[01])")
if(ROCWMMA_MIXED_FP8_TARGETS)
    set(ROCWMMA_MIXED_FP8_SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/mixed_fp8_mma.cpp)
    add_library(mixed_fp8_mma_builds OBJECT ${ROCWMMA_MIXED_FP8_SOURCE})
    target_link_libraries(mixed_fp8_mma_builds PRIVATE rocwmma)

    # Source options follow the --offload-arch options of hip::device.
    set(ROCWMMA_MIXED_FP8_EXCLUDED_TARGETS ${GPU_TARGETS})
    list(REMOVE_ITEM ROCWMMA_MIXED_FP8_EXCLUDED_TARGETS ${ROCWMMA_MIXED_FP8_TARGETS})
    list(TRANSFORM ROCWMMA_MIXED_FP8_EXCLUDED_TARGETS PREPEND "--no-offload-arch=")
    set_source_files_properties(${ROCWMMA_MIXED_FP8_SOURCE}
                                PROPERTIES COMPILE_OPTIONS "${ROCWMMA_MIXED_FP8_EXCLUDED_TARGETS}")
else()
    message(STATUS "rocWMMA: skipping mixed_fp8_mma_builds; GPU_TARGETS must include gfx942, gfx950, gfx1200 or gfx1201")
endif()

# Explicit instantiations of the MFMA backend for 16-bit accumulators on gfx9.
# Other targets compile an empty file.
add_library(mfma_impl_instantiation_builds OBJECT
            ${CMAKE_CURRENT_SOURCE_DIR}/mfma_impl_instantiation.cpp)
target_link_libraries(mfma_impl_instantiation_builds PRIVATE rocwmma)
# fp8 fragments guarded by ROCWMMA_FP8 and ROCWMMA_FP8_FNUZ build for all GPU_TARGETS.
add_library(fp8_guarded_all_targets_builds OBJECT ${CMAKE_CURRENT_SOURCE_DIR}/fp8_guarded_all_targets.cpp)
target_link_libraries(fp8_guarded_all_targets_builds PRIVATE rocwmma)
