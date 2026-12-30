# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

target_sources(hipblaslt-clients-common
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/singletons.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/hipblaslt_bench_options.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/utility.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/efficiency_monitor.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/cblas_interface.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/argument_model.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/benchmark_json.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/hipblaslt_parse_data.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/hipblaslt_arguments.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/hipblaslt_random.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/hipblaslt_init_device.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/fast_check.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/relaunch_compare.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/host_memory.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/uniform_check.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/solution_index_case.cpp"
)

if(HIPBLASLT_ENABLE_BLIS)
    target_sources(hipblaslt-clients-common
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/blis_interface.cpp"
    )
endif()

if(amd_smi_FOUND)
    # PUBLIC: efficiency_monitor.hpp includes <amd_smi/amdsmi.h> directly, so
    # consumers like hipblaslt-bench need the include path propagated too.
    target_link_libraries(hipblaslt-clients-common PUBLIC amd_smi)
endif()
