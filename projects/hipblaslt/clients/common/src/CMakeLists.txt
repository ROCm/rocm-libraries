# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

target_sources(hipblaslt-clients-common
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/singletons.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/hipblaslt_bench_options.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/utility.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/efficiency_monitor.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/hostnumerics/DataInitialization.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/hostnumerics/MatmulReference.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/hostnumerics/MatmulValidation.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/MatmulPreparation.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/DeviceHpl.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/MatmulProblem.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/argument_model.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/hipblaslt_parse_data.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/hipblaslt_arguments.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/device_validation.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/relaunch_compare.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/host_memory.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/uniform_check.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/w4a16_datagen.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/solution_index_case.cpp"
)

if(amd_smi_FOUND)
    # PUBLIC: efficiency_monitor.hpp includes <amd_smi/amdsmi.h> directly, so
    # consumers like hipblaslt-bench need the include path propagated too.
    target_link_libraries(hipblaslt-clients-common PUBLIC amd_smi)
endif()
