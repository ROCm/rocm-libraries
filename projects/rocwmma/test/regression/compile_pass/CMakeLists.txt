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

# Mixed float8_t x bfloat8_t mma_sync is supported on gfx1200 and gfx1201.
# The kernel has no architecture guard, so the host pass compiles it as well.
# The other targets correctly reject mixed fp8 in their device pass, so they
# are removed from this source.
set(ROCWMMA_MIXED_FP8_TARGETS ${GPU_TARGETS})
list(FILTER ROCWMMA_MIXED_FP8_TARGETS INCLUDE REGEX "^gfx120[01]")
if(ROCWMMA_MIXED_FP8_TARGETS)
    set(ROCWMMA_MIXED_FP8_SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/mixed_fp8_wmma.cpp)
    add_library(mixed_fp8_wmma_builds OBJECT ${ROCWMMA_MIXED_FP8_SOURCE})
    target_link_libraries(mixed_fp8_wmma_builds PRIVATE rocwmma)

    # Source options follow the --offload-arch options of hip::device.
    set(ROCWMMA_MIXED_FP8_EXCLUDED_TARGETS ${GPU_TARGETS})
    list(REMOVE_ITEM ROCWMMA_MIXED_FP8_EXCLUDED_TARGETS ${ROCWMMA_MIXED_FP8_TARGETS})
    list(TRANSFORM ROCWMMA_MIXED_FP8_EXCLUDED_TARGETS PREPEND "--no-offload-arch=")
    set_source_files_properties(${ROCWMMA_MIXED_FP8_SOURCE}
                                PROPERTIES COMPILE_OPTIONS "${ROCWMMA_MIXED_FP8_EXCLUDED_TARGETS}")
else()
    message(STATUS "rocWMMA: skipping mixed_fp8_wmma_builds; GPU_TARGETS must include gfx1200 or gfx1201")
endif()

# fp8 fragments guarded by ROCWMMA_FP8 and ROCWMMA_FP8_FNUZ build for all GPU_TARGETS.
add_library(fp8_guarded_all_targets_builds OBJECT ${CMAKE_CURRENT_SOURCE_DIR}/fp8_guarded_all_targets.cpp)
target_link_libraries(fp8_guarded_all_targets_builds PRIVATE rocwmma)
