# ##############################################################################
#
# Copyright (C) 2025 Advanced Micro Devices, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# ##############################################################################

# Base architectures - used when "all" is specified for GPU_TARGETS
set(BASE_ARCHITECTURES "")

# All supported architectures including xnack variants - used for validation of GPU_TARGETS
set(SUPPORTED_ARCHITECTURES "")

if(NOT BUILD_ADDRESS_SANITIZER)
    list(APPEND BASE_ARCHITECTURES
        "gfx803"
        "gfx900"
        "gfx90c"
        "gfx906"
        "gfx908"
        "gfx90a"
        "gfx942"
        "gfx950"
        "gfx1010"
        "gfx1011"
        "gfx1012"
        "gfx1030"
        "gfx1031"
        "gfx1032"
        "gfx1033"
        "gfx1034"
        "gfx1035"
        "gfx1036"
        "gfx1100"
        "gfx1101"
        "gfx1102"
        "gfx1103"
        "gfx1150"
        "gfx1151"
        "gfx1152"
        "gfx1153"
        "gfx1170"
        "gfx1171"
        "gfx1200"
        "gfx1201"
        "gfx1250"
        "gfx1250-strict;gfx1310-strict"
        "gfx1251;gfx1310")

    set(SUPPORTED_ARCHITECTURES ${BASE_ARCHITECTURES})
    list(APPEND SUPPORTED_ARCHITECTURES
        "gfx906:xnack+"
        "gfx906:xnack-"
        "gfx908:xnack+"
        "gfx908:xnack-"
        "gfx90a:xnack+"
        "gfx90a:xnack-"
        "gfx942:xnack+"
        "gfx942:xnack-"
        "gfx950:xnack+"
        "gfx950:xnack-")
else()
    # For address sanitizer builds, base and supported are the same
    list(APPEND BASE_ARCHITECTURES
        "gfx908:xnack+"
        "gfx90a:xnack+"
        "gfx942:xnack+"
        "gfx950:xnack+")
    set(SUPPORTED_ARCHITECTURES ${BASE_ARCHITECTURES})
endif()

function(tensile_validate_gpu_targets targets)
    set(supported_list ${SUPPORTED_ARCHITECTURES})
    set(target_list ${targets})

    string(REGEX REPLACE ";" " " supported_flat "${supported_list}")
    string(REGEX REPLACE " +" ";" supported_list "${supported_flat}")

    string(REGEX REPLACE ";" " " target_flat "${target_list}")
    string(REGEX REPLACE " +" ";" target_list "${target_flat}")

    foreach(target IN LISTS target_list)
        # Targets in ROCBLAS_TENSILE_ARCH_SKIPLIST are never built by Tensile, so they
        # need not be supported (matched on the part before ':', like rocBLAS does).
        string(REGEX REPLACE ":.*$" "" target_base "${target}")
        set(skipped FALSE)
        foreach(pat IN LISTS ROCBLAS_TENSILE_ARCH_SKIPLIST)
            string(STRIP "${pat}" pat)
            string(REGEX REPLACE ":.*$" "" pat_base "${pat}")
            if(NOT pat_base STREQUAL "" AND target_base STREQUAL pat_base)
                set(skipped TRUE)
                break()
            endif()
        endforeach()
        if(skipped)
            continue()
        endif()
        list(FIND supported_list "${target}" idx)
        if(idx EQUAL -1)
            message(FATAL_ERROR "Unsupported GPU target: ${target}\nSupported targets are: ${supported_list}")
        endif()
    endforeach()
endfunction()

function(tensile_get_base_architectures output_var)
    set(${output_var} ${BASE_ARCHITECTURES} PARENT_SCOPE)
endfunction()

function(tensile_get_supported_architectures output_var)
    set(${output_var} ${SUPPORTED_ARCHITECTURES} PARENT_SCOPE)
endfunction()
