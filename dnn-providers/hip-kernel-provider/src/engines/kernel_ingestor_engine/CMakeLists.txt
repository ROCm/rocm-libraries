# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# The plugin resolves kpack descriptors, which read their kernel code from an archive on
# disk, so nothing is embedded there -- except the HipMlops bundles below. The unit-test binary resolves both kinds: it reads
# kpack descriptors from a staged archive, and for embedded_source descriptors it links
# this engine statically and embeds its own copy of the kernel sources.

target_sources(hip_kernel_provider_impl PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/IngestorPacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/IngestorPlanCapture.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/IngestorPlanRestore.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/KernelIngestorEngine.cpp
    # Pointwise, BatchnormInferencePointwise and Conv descriptors are test fixtures under
    # test_descriptors/; a Pointwise
    # bundle also sits in descriptor-packaging/examples/descriptors, where the superbuild CI
    # lane points the production source root. Gfx950AttentionDense, Gfx950AttentionUnified2D,
    # Gfx950AttentionUnified3D, Gfx942AttentionUnified2D, Gfx942AttentionDense,
    # Gfx950ConvFwdAot, Gfx950ConvDgradAot, Gfx1250ConvDgradAot and AttentionGeneralBwd ship
    # from descriptors/; the two dense attention engines share AttentionDenseNative.cpp, the
    # two dgrad engines ConvDgradAotNative.cpp.
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/PointwiseNative.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/StandalonePointwiseNative.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/BatchnormInferencePointwiseNative.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/ConvNative.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/AttentionDenseNative.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/Gfx950AttentionDenseNative.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/Gfx942AttentionUnified3dNative.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/AttentionGeneralBwdNative.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/Gfx950AttentionUnified2DNative.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/Gfx950AttentionUnified3DNative.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/Gfx942AttentionUnified2DNative.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/Gfx950ConvFwdNative.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/Gfx942AttentionDenseNative.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/Gfx1151WmmaAttentionNative.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/ConvDgradAotNative.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/serialization/IngestorPlanHeader.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/serialization/IngestorPlanCodec.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/StandalonePointwiseV2Native.cpp
)

# serialization/ingestor_plan_generated.h is committed, and the build compiles against it.
# When HIPKERNELPROVIDER_GENERATE_SERIALIZE_HEADERS is ON, the build regenerates it from the
# schema with the flags in serialization/flatc_flags.txt.
# The build finds flatc in this order: flatbuffers::flatc, flatc, the
# FLATBUFFERS_FLATC_EXECUTABLE variables, and then a search beside the FlatBuffers package.
# An imported target is visible in the directory that imports it and in its subdirectories.
# A standalone build imports FlatBuffers in the provider root.
# Thus flatbuffers::flatc is visible in this directory.
# A superbuild imports FlatBuffers in a sibling directory.
# Thus flatbuffers::flatc is not visible in this directory.
# With the option ON, a missing flatc is a configure error.
# With the option ON, a flatc version that is not the expected FlatBuffers version is a
# configure error.
block()
    set(HKP_INGESTOR_PLAN_SCHEMA "${CMAKE_CURRENT_SOURCE_DIR}/serialization/ingestor_plan.fbs")
    set(HKP_INGESTOR_PLAN_HEADER
        "${CMAKE_CURRENT_SOURCE_DIR}/serialization/ingestor_plan_generated.h"
    )
    set(HKP_FLATC_FLAGS_FILE "${CMAKE_CURRENT_SOURCE_DIR}/serialization/flatc_flags.txt")

    set(_hkp_flatc_command "")
    set(_hkp_flatc_dependency "")
    if(TARGET flatbuffers::flatc)
        set(_hkp_flatc_command "$<TARGET_FILE:flatbuffers::flatc>")
        set(_hkp_flatc_dependency flatbuffers::flatc)
    elseif(TARGET flatc)
        set(_hkp_flatc_command "$<TARGET_FILE:flatc>")
        set(_hkp_flatc_dependency flatc)
    else()
        foreach(_hkp_candidate IN ITEMS FLATBUFFERS_FLATC_EXECUTABLE FlatBuffers_FLATC_EXECUTABLE
                                        flatbuffers_FLATC_EXECUTABLE)
            if(DEFINED ${_hkp_candidate} AND NOT "${${_hkp_candidate}}" STREQUAL "")
                set(_hkp_flatc_command "${${_hkp_candidate}}")
                break()
            endif()
        endforeach()
        if(_hkp_flatc_command STREQUAL "")
            set(_hkp_flatc_hints "")
            if(DEFINED flatbuffers_DIR)
                get_filename_component(
                    _hkp_flatbuffers_prefix "${flatbuffers_DIR}/../../.." ABSOLUTE
                )
                list(APPEND _hkp_flatc_hints "${_hkp_flatbuffers_prefix}/bin")
            endif()
            find_program(_hkp_flatc_program NAMES flatc HINTS ${_hkp_flatc_hints} NO_CACHE)
            if(_hkp_flatc_program)
                set(_hkp_flatc_command "${_hkp_flatc_program}")
            endif()
        endif()
    endif()

    if(NOT HIPKERNELPROVIDER_GENERATE_SERIALIZE_HEADERS)
        message(STATUS
            "hip-kernel-provider: HIPKERNELPROVIDER_GENERATE_SERIALIZE_HEADERS is OFF, using the "
            "committed ${HKP_INGESTOR_PLAN_HEADER} as-is. Edits to "
            "${HKP_INGESTOR_PLAN_SCHEMA} will not reach the build."
        )
    else()
        if(_hkp_flatc_command STREQUAL "")
            message(FATAL_ERROR
                "hip-kernel-provider: HIPKERNELPROVIDER_GENERATE_SERIALIZE_HEADERS is ON but the "
                "FlatBuffers compiler (flatc) could not be found. Install flatc alongside the "
                "FlatBuffers package or set FLATBUFFERS_FLATC_EXECUTABLE. Without it "
                "${HKP_INGESTOR_PLAN_HEADER} cannot be regenerated and would go stale against "
                "${HKP_INGESTOR_PLAN_SCHEMA}. Set the option OFF to build against the committed "
                "header deliberately."
            )
        endif()
        # An in-tree flatc builds from the same source as the FlatBuffers library.
        set(_hkp_flatc_in_tree FALSE)
        if(NOT _hkp_flatc_dependency STREQUAL "")
            get_target_property(_hkp_flatc_imported ${_hkp_flatc_dependency} IMPORTED)
            if(NOT _hkp_flatc_imported)
                set(_hkp_flatc_in_tree TRUE)
            endif()
        endif()

        if(_hkp_flatc_in_tree)
            message(VERBOSE
                "hip-kernel-provider: flatc is built in this tree, so its version is not checked."
            )
        else()
            if(NOT _hkp_flatc_dependency STREQUAL "")
                get_target_property(_hkp_flatc_path ${_hkp_flatc_dependency} LOCATION)
            else()
                set(_hkp_flatc_path "${_hkp_flatc_command}")
            endif()

            if(DEFINED flatbuffers_VERSION)
                set(_hkp_expected_flatc_version "${flatbuffers_VERSION}")
                set(_hkp_expected_flatc_version_source flatbuffers_VERSION)
            elseif(DEFINED HIPDNN_FLATBUFFERS_VERSION)
                set(_hkp_expected_flatc_version "${HIPDNN_FLATBUFFERS_VERSION}")
                set(_hkp_expected_flatc_version_source HIPDNN_FLATBUFFERS_VERSION)
            else()
                message(FATAL_ERROR
                    "hip-kernel-provider: HIPKERNELPROVIDER_GENERATE_SERIALIZE_HEADERS is ON but "
                    "the expected FlatBuffers version could not be determined: flatbuffers_VERSION "
                    "and HIPDNN_FLATBUFFERS_VERSION are both undefined. The version of flatc "
                    "${_hkp_flatc_path} cannot be checked, so ${HKP_INGESTOR_PLAN_HEADER} could "
                    "be regenerated with a different FlatBuffers version. Set the option OFF to "
                    "build against the committed header deliberately."
                )
            endif()

            execute_process(
                COMMAND "${_hkp_flatc_path}" --version
                OUTPUT_VARIABLE _hkp_flatc_version_output
                ERROR_VARIABLE _hkp_flatc_version_error
                RESULT_VARIABLE _hkp_flatc_version_result
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_STRIP_TRAILING_WHITESPACE
            )
            set(_hkp_flatc_version "")
            if(_hkp_flatc_version_result EQUAL 0)
                if(_hkp_flatc_version_output MATCHES "([0-9]+\\.[0-9]+\\.[0-9]+)")
                    set(_hkp_flatc_version "${CMAKE_MATCH_1}")
                endif()
            endif()
            if(_hkp_flatc_version STREQUAL "")
                message(FATAL_ERROR
                    "hip-kernel-provider: HIPKERNELPROVIDER_GENERATE_SERIALIZE_HEADERS is ON but "
                    "flatc ${_hkp_flatc_path} did not report a version. The expected FlatBuffers "
                    "version is ${_hkp_expected_flatc_version}. flatc --version gave exit status "
                    "\"${_hkp_flatc_version_result}\", output \"${_hkp_flatc_version_output}\" and "
                    "error output \"${_hkp_flatc_version_error}\". Set the option OFF to build "
                    "against the committed header deliberately."
                )
            endif()
            if(NOT _hkp_flatc_version VERSION_EQUAL _hkp_expected_flatc_version)
                message(FATAL_ERROR
                    "hip-kernel-provider: HIPKERNELPROVIDER_GENERATE_SERIALIZE_HEADERS is ON but "
                    "flatc ${_hkp_flatc_path} reports FlatBuffers version ${_hkp_flatc_version}, "
                    "and the expected version is ${_hkp_expected_flatc_version} (from "
                    "${_hkp_expected_flatc_version_source}). A different flatc version can "
                    "generate a different ${HKP_INGESTOR_PLAN_HEADER}. Use the flatc of the "
                    "expected version, or set the option OFF to build against the committed "
                    "header deliberately."
                )
            endif()
            message(VERBOSE
                "hip-kernel-provider: flatc ${_hkp_flatc_path} reports FlatBuffers version "
                "${_hkp_flatc_version}; the expected version is ${_hkp_expected_flatc_version} "
                "(from ${_hkp_expected_flatc_version_source})."
            )
        endif()

        file(STRINGS "${HKP_FLATC_FLAGS_FILE}" _hkp_flatc_flag_lines)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${HKP_FLATC_FLAGS_FILE}")
        set(_hkp_flatc_flags "")
        foreach(_hkp_line IN LISTS _hkp_flatc_flag_lines)
            string(STRIP "${_hkp_line}" _hkp_stripped)
            if(_hkp_stripped STREQUAL "" OR _hkp_stripped MATCHES "^#")
                continue()
            endif()
            list(APPEND _hkp_flatc_flags "${_hkp_stripped}")
        endforeach()

        add_custom_command(
            OUTPUT "${HKP_INGESTOR_PLAN_HEADER}"
            COMMAND "${_hkp_flatc_command}" --cpp ${_hkp_flatc_flags}
                    -o "${CMAKE_CURRENT_SOURCE_DIR}/serialization"
                    "${HKP_INGESTOR_PLAN_SCHEMA}"
            DEPENDS "${HKP_INGESTOR_PLAN_SCHEMA}" "${HKP_FLATC_FLAGS_FILE}" ${_hkp_flatc_dependency}
            COMMENT "Generating ingestor_plan_generated.h"
            VERBATIM
        )
        add_custom_target(hkp_generate_ingestor_plan_header
            DEPENDS "${HKP_INGESTOR_PLAN_HEADER}"
            COMMENT "Checking ingestor_plan_generated.h"
        )
        add_dependencies(hip_kernel_provider_impl hkp_generate_ingestor_plan_header)
    endif()
endblock()

# Sources above are entirely inside `#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR`; the
# definition must reach this object library, not only the static library tests link.
target_compile_definitions(hip_kernel_provider_impl PUBLIC HIPDNN_ENABLE_KERNEL_INGESTOR=1)

if(HIPKERNELPROVIDER_ENABLE_JITKC)
    # jitkc: kernels shipped prebuilt or compiled at plan build from descriptor + kernel files.
    target_sources(hip_kernel_provider_impl PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/JitkcKernelCode.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/JitkcEnginePacks.cpp)
    # The jitkc engines' packs (hkp_jitkc_pack in each engine's hkp_engine.cmake, read by
    # hkp_add_jitkc_aot: HKP_JITKC_PACKS, in label order): their host code builds into this
    # library, and JitkcEnginePacks.inc, generated here with one
    # HKP_JITKC_ENGINE_PACK(<Pack>, "<label>") line per pack, lists them for JitkcEnginePacks.cpp
    # and the registration test. Each pack's sources get its label as HKP_JITKC_PACK_LABEL.
    # Nothing is checked in; with no engine the list is empty.
    set(_jitkc_packs_inc "")
    foreach(_pack IN LISTS HKP_JITKC_PACKS)
        string(APPEND _jitkc_packs_inc
            "HKP_JITKC_ENGINE_PACK(${_pack}, \"${HKP_JITKC_PACK_LABEL_${_pack}}\")\n")
        target_sources(hip_kernel_provider_impl PRIVATE ${HKP_JITKC_PACK_SOURCES_${_pack}})
        set_property(SOURCE ${HKP_JITKC_PACK_SOURCES_${_pack}}
            TARGET_DIRECTORY hip_kernel_provider_impl APPEND PROPERTY
            COMPILE_DEFINITIONS "HKP_JITKC_PACK_LABEL=\"${HKP_JITKC_PACK_LABEL_${_pack}}\"")
        if(HKP_JITKC_PACK_INCLUDE_DIRS_${_pack})
            target_include_directories(hip_kernel_provider_impl PUBLIC
                ${HKP_JITKC_PACK_INCLUDE_DIRS_${_pack}})
        endif()
    endforeach()
    set(_jitkc_generated "${CMAKE_CURRENT_BINARY_DIR}/jitkc_generated")
    # Written through a copy so an unchanged list leaves the file (and its users) untouched.
    file(WRITE "${_jitkc_generated}/JitkcEnginePacks.inc.in" "${_jitkc_packs_inc}")
    configure_file("${_jitkc_generated}/JitkcEnginePacks.inc.in"
        "${_jitkc_generated}/JitkcEnginePacks.inc" COPYONLY)
    # PUBLIC: the unit tests include JitkcEnginePacks.hpp too.
    target_include_directories(hip_kernel_provider_impl PUBLIC "${_jitkc_generated}")
    target_compile_definitions(hip_kernel_provider_impl PUBLIC HIPDNN_ENGINE_JITKC=1)
    target_link_libraries(hip_kernel_provider_impl PUBLIC jitkc_client)
    # JIT compiles always run in jitkc-worker, found beside the plugin; without it a compile fails
    # ("JIT unavailable") and the engine declines. The client links no LLVM.
    add_dependencies(hip_kernel_provider_impl jitkc-worker)
endif()

# The FlyDSL pack rides its own gate on top of the ingestor's: the ACTIVE variable, not
# the option (see its definition in the provider's CMakeLists.txt). It holds whenever the
# production root has FlyDSL content, not only when this build packs objects for one of
# its targets: the seams are host code, shipped from one shard of a multi-arch build to
# every architecture. With no objects for the device, no descriptor names them, so the
# engines simply do not appear.
if(HIPKERNELPROVIDER_FLYDSL_ACTIVE)
    target_sources(hip_kernel_provider_impl PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/FlydslRmsNormNative.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/FlydslRmsNormBwdNative.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/FlydslSdpaRdnaNative.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/FlydslSdpaRdnaDecodeNative.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/FlydslSdpaAiwNative.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/FlydslSdpaCdnaNative.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/FlydslSdpaCdnaDualwaveNative.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/FlydslSdpaCdnaDecodeNative.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/FlydslSdpaDropoutMaskNative.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/FlydslSdpaHeadPadNative.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/FlydslSdpaBwdMergedNative.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/FlydslSdpaBwdSplitNative.cpp
    )
    target_compile_definitions(hip_kernel_provider_impl PUBLIC HIPDNN_ENGINE_FLYDSL=1)
endif()

# The HIP MLOps operations (ALMIOPEN-3066), one engine per primary operation: their pack
# (packs/hip_mlops/HipMlopsNative.cpp) and the per-family applicability checks, compile options
# and launches it shares (packs/hip_mlops/<family>/). Unlike every other production pack their
# descriptors are shipped direct-load bundles, so the plugin compiles their kernels from
# embedded source: each is registered under the `source_file` its descriptor names, relative
# to that engine's folder, which hkp_verify_embedded_sources() checks. The headers they include
# resolve by bare name. The kernel sources sit beside the descriptors of the engine that serves
# each (descriptors/HipMlops/<engine>/kernels/), and the headers those share under include/.
set(HKP_HIP_MLOPS_INGESTOR_DIR "${CMAKE_CURRENT_SOURCE_DIR}/descriptors/HipMlops")
target_sources(hip_kernel_provider_impl PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/HipMlopsNative.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/ApplicabilityChecks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/resample/ResampleApplicabilityChecks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/resample/ResampleFwdKernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/resample/ResampleBwdKernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/layernorm/LayernormApplicabilityChecks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/layernorm/LayernormFwdKernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/layernorm/LayernormBwdKernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/layernorm/LayernormUtilities.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/rmsnorm/RMSnormApplicabilityChecks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/rmsnorm/RMSnormFwdKernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/rmsnorm/RMSnormBwdKernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/batchnorm/BatchnormApplicabilityChecks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/batchnorm/BatchnormFwdInferenceKernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/batchnorm/BatchnormFwdInferenceWithVarianceKernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/batchnorm/BatchnormFwdTrainingKernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/batchnorm/BatchnormBwdKernel.cpp
)
include("${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/KernelEmbedding.cmake")
add_kernels_for_embedding(
    TARGET hip_kernel_provider_impl
    FILES "${HKP_HIP_MLOPS_INGESTOR_DIR}/resample_fwd/kernels/ResampleFwd.cpp"
          "${HKP_HIP_MLOPS_INGESTOR_DIR}/resample_bwd/kernels/ResampleBwd.cpp"
          "${HKP_HIP_MLOPS_INGESTOR_DIR}/layernorm_fwd/kernels/LayernormFwd.cpp"
          "${HKP_HIP_MLOPS_INGESTOR_DIR}/layernorm_bwd/kernels/LayernormBwd.cpp"
          "${HKP_HIP_MLOPS_INGESTOR_DIR}/include/layernorm/LayernormCommon.hpp"
          "${HKP_HIP_MLOPS_INGESTOR_DIR}/rms_norm_fwd/kernels/RMSNormFwd.cpp"
          "${HKP_HIP_MLOPS_INGESTOR_DIR}/rms_norm_bwd/kernels/RMSNormBwd.cpp"
          "${HKP_HIP_MLOPS_INGESTOR_DIR}/batchnorm_inference/kernels/BatchNormFwdInferSpatial.cpp"
          "${HKP_HIP_MLOPS_INGESTOR_DIR}/batchnorm_training/kernels/BatchNormFwdTrainSpatial.cpp"
          "${HKP_HIP_MLOPS_INGESTOR_DIR}/batchnorm_backward/kernels/BatchNormBwdSpatial.cpp"
          "${HKP_HIP_MLOPS_INGESTOR_DIR}/include/batchnorm/Configuration.hpp"
          "${HKP_HIP_MLOPS_INGESTOR_DIR}/include/batchnorm/BatchnormFunctions.hpp"
          "${HKP_HIP_MLOPS_INGESTOR_DIR}/include/batchnorm/ReductionFunctions.hpp"
          "${HKP_HIP_MLOPS_INGESTOR_DIR}/include/batchnorm/StaticUnroll.hpp"
          "${HKP_HIP_MLOPS_INGESTOR_DIR}/include/types/VectorTypes.hpp"
          "${HKP_HIP_MLOPS_INGESTOR_DIR}/include/common/FixedWidthTypes.hpp"
          "${HKP_HIP_MLOPS_INGESTOR_DIR}/include/common/TypeTraits.hpp"
          "${HKP_HIP_MLOPS_INGESTOR_DIR}/include/common/HipKernelActivation.hpp"
          "${HKP_HIP_MLOPS_INGESTOR_DIR}/include/common/HipKernelMath.hpp"
    KEYS kernels/ResampleFwd.cpp
         kernels/ResampleBwd.cpp
         kernels/LayernormFwd.cpp
         kernels/LayernormBwd.cpp
         LayernormCommon.hpp
         kernels/RMSNormFwd.cpp
         kernels/RMSNormBwd.cpp
         kernels/BatchNormFwdInferSpatial.cpp
         kernels/BatchNormFwdTrainSpatial.cpp
         kernels/BatchNormBwdSpatial.cpp
         Configuration.hpp
         BatchnormFunctions.hpp
         ReductionFunctions.hpp
         StaticUnroll.hpp
         VectorTypes.hpp
         FixedWidthTypes.hpp
         TypeTraits.hpp
         HipKernelActivation.hpp
         HipKernelMath.hpp
)
