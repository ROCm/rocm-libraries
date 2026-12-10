# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

include(hipblaslt_codegen)

set(TENSILELITE_BUILD_PARALLEL_LEVEL "" CACHE STRING "Number of CPU cores to use for building device libraries (will use nproc if unset).")
set(TENSILELITE_KEEP_BUILD_TMP OFF CACHE STRING "Keep temporary build directory for device libraries (turning this ON  bloat the build size).")
set(TENSILELITE_ASM_DEBUG "" CACHE STRING "Keep debug information for built code objects.")
set(TENSILELITE_LOGIC_FILTER "" CACHE STRING "Cutomsized logic filter, default is *, i.e. all logics.")
set(TENSILELITE_NO_COMPRESS "" CACHE STRING "Do not compress device code object files.")
set(TENSILELITE_EXPERIMENTAL "" CACHE STRING "Process experimental logic files.")
set(TENSILELITE_ENABLE_ASM_COMMENTS OFF CACHE STRING "Turn on asm comments when building gemm libraries.")
set(TENSILELITE_OFFLOADBUNDLER "" CACHE STRING "Path to clang-offload-bundler.")
set(TENSILELITE_EMIT_OCCUPANCY_PROBE OFF CACHE STRING "Emit the CU-occupancy probe in StreamK hybrid kernels.")
mark_as_advanced(
    TENSILELITE_BUILD_PARALLEL_LEVEL
    TENSILELITE_KEEP_BUILD_TMP
    TENSILELITE_ASM_DEBUG
    TENSILELITE_LOGIC_FILTER
    TENSILELITE_NO_COMPRESS
    TENSILELITE_EXPERIMENTAL
    TENSILELITE_ENABLE_ASM_COMMENTS
    TENSILELITE_OFFLOADBUNDLER
    TENSILELITE_EMIT_OCCUPANCY_PROBE
)

set(HIPBLASLT_LIBLOGIC_PATH "" CACHE STRING "Path to library logic files (will use 'library' if unset).")
set(HIPBLASLT_TENSILE_LIBPATH "${hipblaslt_BINARY_DIR}/Tensile" CACHE STRING "Path to output the device gemm libraries.")

if(NOT HIPBLASLT_LIBLOGIC_PATH)
    set(HIPBLASLT_LIBLOGIC_PATH "${hipblaslt_SOURCE_DIR}/library")
endif()
if(NOT HIPBLASLT_CODEGEN_ROOT)
    set(HIPBLASLT_CODEGEN_ROOT "${hipblaslt_SOURCE_DIR}/tensilelite")
endif()

set(_codegen_host_sanitizer_args "")
if(HIPBLASLT_ENABLE_ASAN
        OR THEROCK_SANITIZER STREQUAL "ASAN"
        OR THEROCK_SANITIZER STREQUAL "HOST_ASAN")
    list(APPEND _codegen_host_sanitizer_args HOST_ASAN)
elseif(HIPBLASLT_ENABLE_TSAN OR THEROCK_SANITIZER STREQUAL "TSAN")
    list(APPEND _codegen_host_sanitizer_args HOST_TSAN)
endif()

set(_codegen_product_args "")
if(HIPBLASLT_ENABLE_ASAN)
    list(APPEND _codegen_product_args ASAN "${HIPBLASLT_ENABLE_ASAN}")
endif()
if(HIPBLASLT_ENABLE_YAML)
    list(APPEND _codegen_product_args YAML_FORMAT "${HIPBLASLT_ENABLE_YAML}")
endif()
if(NOT DEFINED HIPBLASLT_ENABLE_LAZY_LOAD OR NOT HIPBLASLT_ENABLE_LAZY_LOAD)
    list(APPEND _codegen_product_args LAZY_LOAD "${HIPBLASLT_ENABLE_LAZY_LOAD}")
endif()

create_device_library(
    TARGET tensilelite-device-libraries
    LOGIC_PATH "${HIPBLASLT_LIBLOGIC_PATH}"
    OUTPUT_DIR "${HIPBLASLT_TENSILE_LIBPATH}"
    # The unstripped targets: TensileCreateLibrary keys its capability overrides
    # on the xnack suffix, which GPU_TARGETS has had removed for hip::device.
    ARCHES ${TENSILELITE_GPU_TARGETS}
    ${_codegen_host_sanitizer_args}
    ${_codegen_product_args}
)

if(ORIGAMI_ENABLE_NN OR ORIGAMI_ENABLE_OLC)
    include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/OrigamiNNWeights.cmake)
    # Downloaded models live in shared/origami/data/nn/<backend>/<arch>/: TileWright with
    # ORIGAMI_ENABLE_NN, Origami Learned Correction (OLC) with ORIGAMI_ENABLE_OLC.
    get_filename_component(_origami_nn_root
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../shared/origami/data/nn" ABSOLUTE)
    set(_origami_nn_backends "")
    if(ORIGAMI_ENABLE_NN)
        list(APPEND _origami_nn_backends tilewright)
    endif()
    if(ORIGAMI_ENABLE_OLC)
        list(APPEND _origami_nn_backends olc)
    endif()
    foreach(_arch IN LISTS GPU_TARGETS)
        list(TRANSFORM _origami_nn_backends
             REPLACE "^(.+)$" "${_origami_nn_root}/\\1/${_arch}" OUTPUT_VARIABLE _origami_nn_srcs)
        origami_nn_colocate_weights(
            "${_arch}"
            "${_origami_nn_srcs}"
            "${HIPBLASLT_TENSILE_LIBPATH}"
            tensilelite-device-libraries)
    endforeach()
endif()

# Every OLC model is checked against the kernel library this build made (the manifest diff
# hipBLASLt runs at load, and the share of the model's candidates it was trained on), on the
# host, without a device. A library change that needs a retrain is a warning, because OLC is off
# unless HIPBLASLT_ORIGAMI_OLC=1; with HIPBLASLT_OLC_LIBRARY_CHECK_STRICT it fails the build.
# A filtered or custom device library (TENSILELITE_LOGIC_FILTER, HIPBLASLT_LIBLOGIC_PATH) is not
# the one the models were trained on and may leave their rows out, so it is not checked.
if(ORIGAMI_ENABLE_OLC AND TARGET origami-olc-library-check AND NOT CMAKE_CROSSCOMPILING
   AND NOT TENSILELITE_LOGIC_FILTER
   AND HIPBLASLT_LIBLOGIC_PATH STREQUAL "${hipblaslt_SOURCE_DIR}/library")
    set(_origami_olc_check_mode "")
    if(HIPBLASLT_OLC_LIBRARY_CHECK_STRICT)
        set(_origami_olc_check_mode "--strict")
    endif()
    foreach(_arch IN LISTS GPU_TARGETS)
        if(NOT EXISTS "${_origami_nn_root}/olc/${_arch}/origami_nn_index")
            continue()
        endif()
        add_custom_target(origami-olc-library-check-${_arch} ALL
            COMMAND origami-olc-library-check
                "${HIPBLASLT_TENSILE_LIBPATH}/library/${_arch}" "${_arch}"
                ${_origami_olc_check_mode}
            COMMENT "Checking the OLC models against the ${_arch} kernel library"
            VERBATIM
        )
        add_dependencies(origami-olc-library-check-${_arch}
            tensilelite-device-libraries origami-nn-colocate-${_arch})
    endforeach()
endif()

if(HIPBLASLT_ENABLE_EXTOPS)
    add_subdirectory(extops)
endif()
if(HIPBLASLT_ENABLE_MATRIX_TRANSFORM)
    add_subdirectory(matrix-transform)
endif()
