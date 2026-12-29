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
    function(hipsparse_test_bench name pass_regex fail_regex)
        add_test(NAME hipsparse-bench-${name} COMMAND hipsparse-bench ${ARGN})
        set_tests_properties(hipsparse-bench-${name} PROPERTIES
            LABELS "standard;pr"
            PASS_REGULAR_EXPRESSION "${pass_regex}"
            FAIL_REGULAR_EXPRESSION "${fail_regex}"
        )
        # The installed CTest file uses positional add_test and relocatable paths.
        string(JOIN " " args ${ARGN})
        string(CONCAT installed_test
            "add_test(hipsparse-bench-${name} ../hipsparse-bench${CMAKE_EXECUTABLE_SUFFIX} ${args})\n"
            "set_tests_properties(hipsparse-bench-${name} PROPERTIES LABELS \"standard;pr\" "
            "PASS_REGULAR_EXPRESSION [[${pass_regex}]] "
            "FAIL_REGULAR_EXPRESSION [[${fail_regex}]])\n")
        set_property(GLOBAL APPEND_STRING PROPERTY HIPSPARSE_INSTALLED_BENCH_TESTS "${installed_test}")
    endfunction()

    function(hipsparse_test_bench_script name script)
        add_test(NAME hipsparse-bench-${name}
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../tests/${script}"
                    "$<TARGET_FILE:hipsparse-bench>" ${ARGN})
        set_tests_properties(hipsparse-bench-${name} PROPERTIES LABELS "standard;pr")

        string(JOIN "]] [[" args ${ARGN})
        string(CONCAT installed_test
            "add_test(hipsparse-bench-${name} python3 ${script} "
            "../hipsparse-bench${CMAKE_EXECUTABLE_SUFFIX} [[${args}]])\n"
            "set_tests_properties(hipsparse-bench-${name} PROPERTIES LABELS \"standard;pr\")\n")
        set_property(GLOBAL APPEND_STRING PROPERTY HIPSPARSE_INSTALLED_BENCH_TESTS "${installed_test}")
    endfunction()

    # PASS_REGULAR_EXPRESSION ignores exit status. Check rejection and output together.
    function(hipsparse_test_preflight name diagnostic)
        hipsparse_test_bench_script(preflight-${name} check_bench_failure.py "${diagnostic}" ${ARGN})
    endfunction()

    hipsparse_test_bench_script(preflight-matrix test_bench_sweeps.py SweepTest.test_matrix_preflight)
    hipsparse_test_preflight(csr2hyb-width "--ell_width 2 exceeds the ELL width limit of 1"
        -f csr2hyb -m 51 -n 26 --hybpart 1 --bench-x --ell_width 1 2)
    hipsparse_test_preflight(compress-tol "--tol.*non-negative value"
        -f csr2csr_compress --bench-x --tol 0 -1)
    hipsparse_test_preflight(compress-toli "--toli.*zero for a real compute type"
        -f csr2csr_compress --bench-x --toli 0 1)
    hipsparse_test_preflight(compress-alphai "Option --alphai is not supported for csr2csr_compress"
        -f csr2csr_compress -r c --bench-x --alphai 0 1)
    hipsparse_test_preflight(mixed-types "Unsupported type combination for csrmm: .*a_type=f16_r"
        -f csrmm --bench-x --a_type f32_r f16_r)
    hipsparse_test_preflight(unused-option "Option --orderC is not supported for sddmm_csr.*--orderA, --orderB"
        --bench-x -f csrmm sddmm_csr --orderC 0)
    # The generic I/J/T dispatcher accepts i64, but legacy routines require i32.
    hipsparse_test_preflight(legacy-index "Unsupported type combination for gtsv2: index_type_I=i64"
        -f gtsv2 --bench-x --indextype s d)
    hipsparse_test_preflight(gtsv-rows "at least 2 for gtsv2"
        -f gtsv2 --bench-x -m 128 0)
    hipsparse_test_preflight(gtsv-stride "--ld_multiplier_A.*--batch_count to fit in an int"
        -f gtsv2_strided_batch -m 128 --batch_count 2 --bench-x --ld_multiplier_A 1 8388608)
    hipsparse_test_preflight(gpsv-rows "at least 3 for gpsv_interleaved_batch"
        -f gpsv_interleaved_batch --bench-x -m 128 2)
    hipsparse_test_preflight(rectangular-solve "csrsm requires a square matrix"
        -f csrsm --bench-x -n 128 64)
    hipsparse_test_preflight(sell-slice "at most --sizem for sellmv"
        -f sellmv -m 128 --bench-x --slice_size 64 256)
    hipsparse_test_preflight(unsupported-graph "--graph_test is not supported for csrsv"
        -f csrsv --bench-x --graph_test 1)
    hipsparse_test_preflight(duplicate-count "Duplicate option --bench-n"
        --bench-x -m 10 20 --bench-n 1 --bench-n 0)
    hipsparse_test_preflight(duplicate-output "Duplicate option --bench-o"
        --bench-x -m 10 20 --bench-o a.json --bench-o b.json)
    hipsparse_test_preflight(duplicate-axis "Duplicate option --bench-x"
        --bench-x -m 10 20 --bench-x -n 10 20)
    hipsparse_test_preflight(duplicate-std "Duplicate option --bench-std"
        -f axpyi --bench-x -n 32 64 --bench-std --bench-std)
    hipsparse_test_preflight(duplicate-no-rawdata "Duplicate option --bench-no-rawdata"
        --bench-no-rawdata -f axpyi --bench-x -n 32 64 --bench-no-rawdata)
    hipsparse_test_preflight(duplicate-axis-alias "Duplicate option --sizen"
        -f axpyi --bench-x -n 32 64 --sizen=128)
    hipsparse_test_preflight(real-only "Unsupported type combination for roti: .*compute_type=f32_c"
        -f roti --bench-x --precision s c)
    foreach(operand IN ITEMS A B)
        hipsparse_test_preflight(sddmm-transpose${operand}
            "Invalid value for --transpose${operand}.*N or T for sddmm_csr"
            -f sddmm_csr --bench-x --transpose${operand} N C)
        hipsparse_test_preflight(bsrsm2-transpose${operand}
            "Invalid value for --transpose${operand}.*N or T for bsrsm2"
            -f bsrsm2 --bench-x --transpose${operand} N C)
    endforeach()
    hipsparse_test_preflight(bsrmm-transposeA "Invalid value for --transposeA.*N for bsrmm"
        -f bsrmm --bench-x --transposeA N T)
    hipsparse_test_preflight(bsrmm-transposeB "Invalid value for --transposeB.*N or T for bsrmm"
        -f bsrmm --bench-x --transposeB N C)
    # Even when the routine is unavailable, the second sample must fail argument validation.
    hipsparse_test_preflight(csrgemm-transposeB "Invalid value for --transposeB.*N for csrgemm"
        -f csrgemm --bench-x --transposeB N T)

    if(HIPSPARSE_ENABLE_HIP)
        # A wider C must keep its own storage size when the solver initializes B.
        hipsparse_test_bench(csrsm-padded-output
            "yes +csrsm" "returned without recording a timing result"
            -f csrsm -m 64 -n 64 -k 8 --diag U --ld_multiplier_B 2 --ld_multiplier_C 3 -v 1 -i 1)
        hipsparse_test_bench_script(gtsv-stride test_bench_sweeps.py SweepTest.test_gtsv_stride)
        hipsparse_test_bench_script(matrix-width test_bench_sweeps.py SweepTest.test_matrix_width)
        hipsparse_test_bench_script(json-output test_bench_sweeps.py SweepTest.test_json_output)
        # Dispatch checks that the timing counter advances even when verification is skipped.
        # At 2% density a generated 2x2 matrix has no entries, hence a missing diagonal.
        hipsparse_test_bench(csrilu02-zero-pivot
            "skipped +csrilu02" "returned without recording a timing result"
            -f csrilu02 -m 2 -v 1 -i 1)
        # One nonempty diagonal block ensures a numerical rather than structural zero pivot.
        hipsparse_test_bench(bsrilu02-zero-boost
            "skipped +bsrilu02" "returned without recording a timing result"
            -f bsrilu02 -m 50 --blockdim 50 --numericboost 1 --boosttol 10 --boostval 0 -v 1 -i 1)
        hipsparse_test_bench(csr2csr-compress-empty
            "yes +csr2csr_compress" "returned without recording a timing result"
            -f csr2csr_compress --tol 1e9 -v 1 -i 1)
        hipsparse_test_bench(csr2hyb-zero-rows
            "yes +csr2hyb" "returned without recording a timing result"
            -f csr2hyb -m 0 -v 1 -i 1)
        hipsparse_test_bench(csr2hyb-zero-columns
            "yes +csr2hyb" "returned without recording a timing result"
            -f csr2hyb -n 0 --hybpart 1 --ell_width 3 -v 1 -i 1)
    endif()

    if(HIPSPARSE_ENABLE_CUDA)
        foreach(routine IN ITEMS doti csr2csc csr2hyb hyb2csr sddmm_coo sddmm_csc)
            hipsparse_test_preflight(backend-${routine} "Unsupported routine for this backend: ${routine}"
                --bench-x -f csrmm ${routine})
        endforeach()
        hipsparse_test_preflight(cuda-graph "graph_test 1 is not supported on this backend"
            -f csrmm --bench-x --graph_test 0 1)
        hipsparse_test_preflight(cuda-csr-order "csrmm requires matching"
            -f csrmm --bench-x --orderB 1 0)
        foreach(routine IN ITEMS cscmm coomm)
            hipsparse_test_preflight(cuda-${routine}-order "${routine} requires column-major"
                -f ${routine} --bench-x --orderB 1 0)
        endforeach()
        hipsparse_test_preflight(cuda-gtsv-alg "--gtsv_alg 3 is not supported on CUDA"
            -f gtsv_interleaved_batch --bench-x --gtsv_alg 0 3)
        hipsparse_test_preflight(cuda-gpsv-alg "--gpsv_alg 1 is not supported on CUDA"
            -f gpsv_interleaved_batch --bench-x --gpsv_alg 0 1)
    endif()

    hipsparse_test_bench_script(unknown-function-help check_bench_failure.py
        "Invalid value for --function: 'bad'"
        -f bad --help)
    hipsparse_test_bench_script(unknown-sweep-function-help check_bench_failure.py
        "Invalid value for --function: 'bad'"
        -h --bench-x -f csrmv bad)
    hipsparse_test_bench_script(unsupported-option-help check_bench_failure.py
        "Option --orderC is not supported for sddmm_csr"
        --help -f sddmm_csr --orderC 0)
    hipsparse_test_bench(sddmm-csr-help
        "--indexbaseC.*--orderA.*--orderB.*--sddmm_alg"
        "--orderC;--x_type;--y_type;--sizennz;--spmm_alg;Query device"
        -h --function=sddmm_csr)
    hipsparse_test_bench(csrmv-help
        "--x_type.*--y_type.*--indexbaseA.*--spmv_alg.*--call_preprocess"
        "--b_type;--orderB;--slice_size;--graph_test;--sizennz;Query device"
        -f csrmv --help)
endif()

rocm_install(TARGETS hipsparse-bench COMPONENT benchmarks)
