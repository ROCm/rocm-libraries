# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

add_executable(hipsparse-bench)

target_sources(hipsparse-bench PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/client.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/hipsparse_arguments_config.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/hipsparse_bench.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/hipsparse_bench_app.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/hipsparse_bench_cmdlines.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/hipsparse_routine.cpp"
)

target_compile_options(hipsparse-bench PRIVATE -Wall)

if(NOT HIPSPARSE_ENABLE_HOST)
    target_include_directories(hipsparse-bench PRIVATE "${hipsparse_INCLUDE_DIRS}/hipsparse")
endif()

target_link_libraries(hipsparse-bench PRIVATE hipsparse::clients-common)

# Ensure pthread is linked on Unix platforms
if(NOT WIN32)
    target_link_libraries(hipsparse-bench PRIVATE pthread)
endif()

if(HIPSPARSE_ENABLE_OPENMP)
    target_link_libraries(hipsparse-bench PRIVATE OpenMP::OpenMP_CXX)
endif()

if(HIPSPARSE_ENABLE_CUDA)
    target_compile_definitions(hipsparse-bench PRIVATE __HIP_PLATFORM_NVIDIA__)
    target_link_libraries(hipsparse-bench PRIVATE CUDA::cudart CUDA::cuda_driver)
endif()

# Set output directory - Jenkins expects clients/staging
set_target_properties(hipsparse-bench PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/clients/staging"
)

if(HIPSPARSE_BUILD_TESTING OR BUILD_TESTING)
    # Exercise the actual sweep expansion and benchmark dispatch, neither of
    # which is linked into hipsparse-test. The first sample is always valid.
    function(hipsparse_test_preflight name diagnostic)
        add_test(NAME hipsparse-bench-preflight-${name} COMMAND hipsparse-bench ${ARGN})
        set_tests_properties(hipsparse-bench-preflight-${name} PROPERTIES
            PASS_REGULAR_EXPRESSION "${diagnostic}"
            FAIL_REGULAR_EXPRESSION "start benchmarking;hipsparse_bench error:"
        )
    endfunction()

    hipsparse_test_preflight(mixed-types "Unsupported type combination for csrmm: .*a_type=f16_r"
        -f csrmm --bench-x --a_type f32_r f16_r)
    hipsparse_test_preflight(unused-option "Option --orderC is not supported for sddmm_csr.*--orderA, --orderB"
        --bench-x -f csrmm sddmm_csr --orderC 0)
    # The generic I/J/T dispatcher accepts i64, but legacy routines require i32.
    hipsparse_test_preflight(legacy-index "Unsupported type combination for gtsv2: index_type_I=i64"
        -f gtsv2 --bench-x --indextype s d)
    if(HIPSPARSE_ENABLE_CUDA)
        foreach(routine IN ITEMS doti csr2csc csr2hyb hyb2csr)
            hipsparse_test_preflight(backend-${routine} "Unsupported routine for this backend: ${routine}"
                --bench-x -f csrmm ${routine})
        endforeach()
    else()
        hipsparse_test_preflight(real-only "Unsupported type combination for roti: .*compute_type=f32_c"
            -f roti --bench-x --precision s c)
    endif()

    add_test(NAME hipsparse-bench-sddmm-csr-help COMMAND hipsparse-bench -h --function=sddmm_csr)
    set_tests_properties(hipsparse-bench-sddmm-csr-help PROPERTIES
        PASS_REGULAR_EXPRESSION "--indexbaseC.*--orderA.*--orderB.*--sddmm_alg"
        FAIL_REGULAR_EXPRESSION "--orderC;--x_type;--y_type;--sizennz;--spmm_alg;Query device"
    )
    add_test(NAME hipsparse-bench-csrmv-help COMMAND hipsparse-bench -f csrmv --help)
    set_tests_properties(hipsparse-bench-csrmv-help PROPERTIES
        PASS_REGULAR_EXPRESSION "--x_type.*--y_type.*--indexbaseA.*--spmv_alg.*--call_preprocess"
        FAIL_REGULAR_EXPRESSION "--b_type;--orderB;--slice_size;--graph_test;--sizennz;Query device"
    )
endif()

rocm_install(TARGETS hipsparse-bench COMPONENT benchmarks)
