# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

include_guard(GLOBAL)

# TheRock configures hipBLASLt and hipSPARSELt separately and does not yet hand
# hipBLASLt's canonical TensileLite wheel to hipSPARSELt by default. Accept an
# explicit wheel or build an equivalent wheel from the shared source and the
# staged producer's metadata. Both paths use the same ROCm identity check.
#
# Sets ${out_selection} to the generator's wheel selection arguments and
# ${out_identity} to the ROCm identity (empty for a development build).
function(hipsparselt_select_staged_tensilelite_wheel tensilelite_root metadata out_selection out_identity)
    file(READ "${metadata}" _producer)
    string(JSON _producer_identity ERROR_VARIABLE _no_identity GET "${_producer}" rocm_identity)
    if(_no_identity)
        set(_producer_identity "")
    endif()

    # TODO: once TheRock forwards THEROCK_PACKAGE_VERSION to hipSPARSELt, remove
    # the fallback to the producer's identity and require it as hipBLASLt does.
    if(THEROCK_PACKAGE_VERSION STREQUAL "git" OR THEROCK_PACKAGE_VERSION STREQUAL "ADHOCBUILD")
        set(_identity "")
    elseif(DEFINED THEROCK_PACKAGE_VERSION AND NOT THEROCK_PACKAGE_VERSION STREQUAL "")
        string(STRIP "${THEROCK_PACKAGE_VERSION}" _identity)
        string(TOLOWER "${_identity}" _identity)
        if(_identity STREQUAL "")
            message(FATAL_ERROR "hipSPARSELt received a blank THEROCK_PACKAGE_VERSION.")
        endif()
    else()
        set(_identity "${_producer_identity}")
    endif()
    if(NOT _identity STREQUAL _producer_identity)
        message(FATAL_ERROR
            "hipSPARSELt's ROCm identity does not match the staged hipBLASLt producer.\n"
            "  hipBLASLt: '${_producer_identity}'\n"
            "  hipSPARSELt THEROCK_PACKAGE_VERSION: '${THEROCK_PACKAGE_VERSION}'")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${metadata}")
    set(${out_identity} "${_identity}" PARENT_SCOPE)

    if(TENSILELITE_GENERATOR_WHEEL)
        # The generator validates the explicit artifact against the producer;
        # it does not depend on the revision of the consumer's checkout.
        set(${out_selection} WHEEL "${TENSILELITE_GENERATOR_WHEEL}" PARENT_SCOPE)
        return()
    endif()

    string(JSON _producer_version GET "${_producer}" distribution_version)
    string(JSON _producer_revision GET "${_producer}" source_revision)
    set(_command "${Python3_EXECUTABLE}" -B "${tensilelite_root}/release_metadata.py" metadata)
    if(_identity)
        list(APPEND _command --rocm-identity "${_identity}")
    endif()
    if(TENSILELITE_SOURCE_REVISION)
        set(_command "${CMAKE_COMMAND}" -E env
            "TENSILELITE_SOURCE_REVISION=${TENSILELITE_SOURCE_REVISION}" ${_command})
    endif()
    execute_process(COMMAND ${_command}
        OUTPUT_VARIABLE _local OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY)
    string(JSON _local_version GET "${_local}" distribution_version)
    string(JSON _local_revision GET "${_local}" source_revision)
    if(NOT _local_version STREQUAL _producer_version
            OR NOT _local_revision STREQUAL _producer_revision)
        message(FATAL_ERROR
            "hipSPARSELt's TensileLite does not match the staged hipBLASLt producer.\n"
            "  hipBLASLt: ${_producer_version}, source ${_producer_revision}\n"
            "  hipSPARSELt: ${_local_version}, source ${_local_revision}\n"
            "Build both from the same rocm-libraries checkout and THEROCK_PACKAGE_VERSION.")
    endif()
    cmake_path(GET tensilelite_root PARENT_PATH _hipblaslt_source)
    include("${_hipblaslt_source}/cmake/TensileLiteWheel.cmake")
    hipblaslt_add_tensilelite_release_wheel("${tensilelite_root}" METADATA "${metadata}")
    set(${out_selection} WHEEL_MANIFEST "${TENSILELITE_CANONICAL_WHEEL_MANIFEST}" PARENT_SCOPE)
endfunction()
