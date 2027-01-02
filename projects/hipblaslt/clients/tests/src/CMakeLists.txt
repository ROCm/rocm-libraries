# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

target_sources(hipblaslt-test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/hipblaslt_gtest_main.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/hipblaslt_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/client_handle_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/handle_lifecycle_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/hip_buffer_transfer_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/device_vector_guard_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/caching_library_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/get_all_algos_search_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/concurrent_handles_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/contraction_problem_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/hip_solution_adapter_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/long_path_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/secure_env_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/mx_scale_format_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/gfx950_mx_scale_layout_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/adaptive_sm_count_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/efficiency_monitor_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/matmul_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/device_scalar_alpha_ext_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/partitioned_gemm_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/math_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/scale_buffer_size_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/auxiliary_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/check_numerics_flag_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/heuristic_workspace_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/heuristic_large_lda_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/grouped_matmul_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/data_type_names_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/benchmark_stats_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/benchmark_collective_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/candidate_search_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/candidate_preparation_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/hostnumerics_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/hip_buffer_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/matrix_transform_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/hipblaslt_gtest_ext_op.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/error_paths_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/matmul_desc_recycle_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/utility_helpers_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/experimental_api_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/experimental_api_off_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/experimental/contract_partitioned_gemm_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/experimental/contract_gemm_a2a_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/experimental/contract_gemm_a2a_deferred_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/streamk5_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/streamk_multistream_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/streamk_null_stream_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/synchronizer_size_check_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/fast_accum_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/row_uniformity_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/solution_index_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/algo_order_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/solution_uid_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/contraction_problem_update_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/tuning_cache_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/tuning_store_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/tuning_tune_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/tuning_scratch_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/ulp_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/arguments_a2a_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/unit_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/algo_errors_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/null_algo_matmul_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/row_order_matmul_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/device_validation_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/periodic_validation_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/relaunch_compare_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/host_memory_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/maf_init_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/uniform_check_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/w4a16_layout_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/fp_emulation_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/fp6_tile128x4_args_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/handwritten_algo_reuse_gtest.cpp
)

# fp_emulation_gtest.cpp needs the rocblaslt-private emulation.hpp
# (and its rocblaslt.h dependency).  Scope those include dirs to this one source:
# rocblaslt/src/include also contains a utility.hpp that would otherwise shadow
# clients/common/include/utility.hpp for every other test source.
#
# hipblaslt-test is defined in clients/CMakeLists.txt, so the source-file
# property must be set in that target's directory scope - hence TARGET_DIRECTORY
# (a plain set_source_files_properties here would be silently ignored).
set_source_files_properties(
    ${CMAKE_CURRENT_SOURCE_DIR}/fp_emulation_gtest.cpp
    TARGET_DIRECTORY hipblaslt-test
    PROPERTIES INCLUDE_DIRECTORIES
        "${PROJECT_SOURCE_DIR}/library/src/amd_detail/rocblaslt/include;${PROJECT_SOURCE_DIR}/library/src/amd_detail/rocblaslt/src/include;${PROJECT_SOURCE_DIR}/library/src/amd_detail/rocblaslt/src/fp_emulation/include"
)

# Only a lazy-loading library ships a SolutionUID map; any other build must have one.
if(HIPBLASLT_ENABLE_DEVICE AND DEFINED HIPBLASLT_ENABLE_LAZY_LOAD AND NOT HIPBLASLT_ENABLE_LAZY_LOAD)
    target_compile_definitions(hipblaslt-test PRIVATE HIPBLASLT_TEST_NO_UID_MAP)
endif()

if(NOT WIN32)
    target_sources(hipblaslt-test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/multi_gpu_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/cotenant_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/fused_a2a_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/debug_env_matmul_gtest.cpp
    )
    # A filtered or custom device library may leave out the fused kernels.
    if(HIPBLASLT_ENABLE_DEVICE AND NOT TENSILELITE_LOGIC_FILTER AND NOT HIPBLASLT_LIBLOGIC_PATH)
        target_compile_definitions(hipblaslt-test PRIVATE HIPBLASLT_TEST_FULL_DEVICE_LIBRARY)
    endif()
    # Host only: GPU targets lack the check. Trap mode needs no sanitizer runtime.
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set_source_files_properties(
            ${CMAKE_CURRENT_SOURCE_DIR}/experimental/contract_gemm_a2a_gtest.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/experimental/contract_gemm_a2a_deferred_gtest.cpp
            TARGET_DIRECTORY hipblaslt-test
            PROPERTIES COMPILE_OPTIONS
                "-Xarch_host;-fsanitize=enum;-Xarch_host;-fsanitize-trap=enum"
        )
    endif()
endif()

# The online tuner's unit tests, against a private copy of the tuner; a shared
# libhipblaslt exports neither. Coverage and static builds link the library's
# own objects, where the copies would clash, so they leave these cases out.
if(HIPBLASLT_BUILD_SHARED_LIBS AND NOT HIPBLASLT_ENABLE_COVERAGE)
    target_sources(hipblaslt-test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/online_tuner_test.cpp
        ${PROJECT_SOURCE_DIR}/library/src/amd_detail/rocblaslt/src/OnlineTuner.cpp
    )
endif()

if(HIPBLASLT_ENABLE_A2A_SDMA_CLIENTS)
    target_sources(hipblaslt-test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/fused_a2a_multiprocess_gtest.cpp
    )
endif()

# The registration tests run their DISABLED_ workers in child processes,
# because registered kernels are process-global. The cases that need code
# objects built for another architecture, or with stand-in kernels, compile
# them with hiprtc, so it is required rather than letting those cases lapse.
if(HIPBLASLT_ENABLE_LOCAL_KERNELS)
    target_sources(hipblaslt-test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/local_kernel_library_gtest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/local_kernel_register_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/local_kernel_persist_test.cpp
    )
    if(HIPBLASLT_ENABLE_LOCAL_KERNEL_TEST)
        target_compile_definitions(hipblaslt-test PRIVATE HIPBLASLT_ENABLE_LOCAL_KERNEL_TEST)
    endif()
    find_package(hiprtc CONFIG REQUIRED)
    target_link_libraries(hipblaslt-test PRIVATE hiprtc::hiprtc)
    if(NOT HIPBLASLT_ENABLE_YAML)
        target_link_libraries(hipblaslt-test PRIVATE ${hipblaslt_msgpack_target})
    endif()
endif()

# NOTE: secure_env_gtest.cpp (ROCM-26729) intentionally includes the header-only
# rocblaslt_secure_env.hpp by relative path rather than via a target include
# directory. Adding the internal rocblaslt/src/include dir to hipblaslt-test
# shadows the clients' own "utility.hpp" with the library's internal one and
# breaks the build of unrelated test sources, so it must not be added here.
