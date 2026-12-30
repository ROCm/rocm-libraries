# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT



target_sources(hipblaslt
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/Debug.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/handle.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/OnlineTuner.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/rocblaslt_adaptive_sm_controller.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/rocblaslt_auxiliary.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/rocblaslt_grouped_matmul.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/rocblaslt_mat.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/status.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/tensile_host.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/UserDrivenTuningParser.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/utility.cpp"
)

target_sources(hipblaslt
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/rocblaslt_transform.cpp"
)

if(HIPBLASLT_ENABLE_LOCAL_KERNELS)
    target_sources(hipblaslt
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/local_kernel_store.cpp"
    )
endif()
target_include_directories(hipblaslt PRIVATE "${PROJECT_SOURCE_DIR}/device-library")
target_include_directories(hipblaslt PRIVATE
    "${PROJECT_SOURCE_DIR}/library/src/amd_detail/rocblaslt/src/fp_emulation/include"
)
# hipblaslt itself is compiled as HIP. The rocRoller ranker includes C++20
# headers, so it is a separate C++ library and hipblaslt only calls it.
if(WIN32)
    # No Windows GPU target has checked-in rocRoller kernels, so the tiles this
    # ranker returns would have nothing to run. Build one that returns none.
    add_library(hipblaslt-rocroller-selection STATIC
        "${CMAKE_CURRENT_SOURCE_DIR}/rocroller_selected_windows.cpp")
else()
    add_library(hipblaslt-rocroller-selection STATIC
        "${CMAKE_CURRENT_SOURCE_DIR}/rocroller_selected.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/rocroller/solution_selection.cpp")
endif()
target_compile_features(hipblaslt-rocroller-selection PRIVATE cxx_std_20)
set_target_properties(hipblaslt-rocroller-selection PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(hipblaslt-rocroller-selection
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/rocroller/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../include"
        "${PROJECT_SOURCE_DIR}/library/include"
        "${PROJECT_BINARY_DIR}/library/include")
# No rocRoller include directory, and so no libfmt either: the ranker describes a
# kernel in the types hipBLASLt already uses for one -- hipDataType and the
# scaling format on RocblasltContractionProblem -- and names nothing of
# rocRoller's. That is what lets a checkout without shared/rocroller build this
# target.
target_compile_definitions(hipblaslt-rocroller-selection PRIVATE
    __HIP_PLATFORM_AMD__)
target_link_libraries(hipblaslt-rocroller-selection PRIVATE
    roc::origami-headers
    hip::host
    roc::hipblas-common)
target_link_libraries(hipblaslt PRIVATE hipblaslt-rocroller-selection roc::origami)

add_subdirectory(fp_emulation)

# Keep the host-only store independent of Python and of the device library build.
block()
    set(table "${PROJECT_SOURCE_DIR}/tensilelite/tensilelite/Kintsugi/tunable_parameters.json")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${table}")
    file(READ "${table}" document)
    string(JSON schema GET "${document}" schema)
    string(JSON parameter_count LENGTH "${document}" parameters)
    if(NOT schema STREQUAL "kintsugi.tunable-parameters/1" OR parameter_count EQUAL 0)
        message(FATAL_ERROR "Expected a non-empty kintsugi.tunable-parameters/1 table in ${table}")
    endif()

    math(EXPR last "${parameter_count} - 1")
    set(columns "")
    set(descriptors "")
    set(support_fields "")
    set(tuning_fields "")
    set(problem_setters "")
    foreach(index RANGE ${last})
        string(JSON entry GET "${document}" parameters ${index})
        string(JSON name GET "${entry}" name)
        string(JSON column GET "${entry}" cache_column)
        string(JSON minimum GET "${entry}" range 0)
        string(JSON maximum GET "${entry}" range 1)
        string(JSON field GET "${entry}" runtime tuning_field)
        string(JSON setter GET "${entry}" runtime problem_setter)
        string(JSON support GET "${entry}" runtime support_field)

        if(column STREQUAL "" OR column IN_LIST columns OR minimum LESS 1 OR maximum LESS minimum)
            message(FATAL_ERROR "Invalid cache column or override range for ${name} in ${table}")
        endif()
        list(APPEND columns "${column}")

        string(APPEND descriptors "        {\"${name}\", \"${column}\", ${minimum}, ${maximum}},\n")
        string(APPEND support_fields "            args.${support},\n")
        string(APPEND tuning_fields "            tuning.${field} = valueFor(${index});\n")
        string(APPEND problem_setters "            params.${setter}(valueFor(${index}));\n")
    endforeach()
    configure_file(include/TuningParameters.hpp.in include/TuningParameters.hpp @ONLY)
endblock()

# The tuning file's row format and store. A library of its own so the
# host-only tests can link it without the rest of hipBLASLt or a device.
add_library(hipblaslt-tuning-store STATIC)
target_sources(hipblaslt-tuning-store
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/TuningCacheStore.cpp"
)
set_target_properties(hipblaslt-tuning-store
    PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
)
target_compile_features(hipblaslt-tuning-store PUBLIC cxx_std_17)
target_compile_definitions(hipblaslt-tuning-store PRIVATE ROCM_USE_FLOAT16)
# TensileLite's headers, not tensilelite-host itself: the store calls nothing in
# it, and linking it would bring the solution library and HIP's device runtime.
target_include_directories(hipblaslt-tuning-store
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
        $<BUILD_INTERFACE:$<TARGET_PROPERTY:tensilelite-host,INTERFACE_INCLUDE_DIRECTORIES>>
    PRIVATE
        "${PROJECT_SOURCE_DIR}/library/src/amd_detail/include"
        "${PROJECT_SOURCE_DIR}/library/src/amd_detail/rocblaslt/include"
        "${PROJECT_BINARY_DIR}/library/include"
        "${PROJECT_SOURCE_DIR}/library/include"
)
target_link_libraries(hipblaslt-tuning-store
    PUBLIC
        $<BUILD_INTERFACE:rocisa::rocisa-cpp>
    PRIVATE
        roc::${hipblas_target}
        hip::host
)
if(HIPBLASLT_ENABLE_COVERAGE)
    target_compile_options(hipblaslt-tuning-store PRIVATE -g -O0 -fprofile-instr-generate -fcoverage-mapping)
    target_link_options(hipblaslt-tuning-store PUBLIC -fprofile-instr-generate)
endif()
if(HIPBLASLT_ENABLE_ASAN OR HIPBLASLT_ENABLE_TSAN)
    hipblaslt_target_configure_sanitizers(hipblaslt-tuning-store PUBLIC)
endif()
target_link_libraries(hipblaslt PRIVATE hipblaslt-tuning-store)

if(NOT BUILD_SHARED_LIBS)
    install(TARGETS hipblaslt-tuning-store
        EXPORT hipblaslt-targets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT devel)
endif()

if(HIPBLASLT_ENABLE_ROCROLLER)
    add_subdirectory(rocroller)
endif()
