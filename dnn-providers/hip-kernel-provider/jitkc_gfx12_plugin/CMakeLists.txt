cmake_minimum_required(VERSION 3.25)
project(jitkc_gfx12_hipdnn_plugin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(ROCM_DEVEL "$ENV{ROCM_PATH}" CACHE PATH "ROCm devel root")
set(JITKC_INC  "${CMAKE_CURRENT_SOURCE_DIR}/../jitkc/include" CACHE PATH "jitkc include dir")
set(JITKC_LIB  "" CACHE FILEPATH "Path to jitkc import/shared library")

add_compile_definitions(__HIP_PLATFORM_AMD__ WIN32_LEAN_AND_MEAN NOMINMAX)

add_library(jitkc_gfx12_engine_plugin SHARED
    src/PluginMain.cpp
)

get_filename_component(JITKC_KERNELS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../jitkc/kernels" ABSOLUTE)
target_compile_definitions(jitkc_gfx12_engine_plugin PRIVATE JITKC_DEFAULT_KERNELS_DIR="${JITKC_KERNELS_DIR}")

target_include_directories(jitkc_gfx12_engine_plugin PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${JITKC_INC}"
    "${ROCM_DEVEL}/include"
    "${ROCM_DEVEL}/include/hipdnn/plugin_sdk"
    "${ROCM_DEVEL}/include/hipdnn/flatbuffers_sdk"
    "${ROCM_DEVEL}/include/hipdnn/data_sdk"
)

target_link_libraries(jitkc_gfx12_engine_plugin PRIVATE
    "${JITKC_LIB}"
    "${ROCM_DEVEL}/lib/amdhip64.lib"
)

add_executable(hipdnn_plugin_bench
    bench/hipdnn_plugin_bench.cpp
)

target_include_directories(hipdnn_plugin_bench PRIVATE
    "${ROCM_DEVEL}/include"
    "${ROCM_DEVEL}/include/hipdnn/frontend"
    "${ROCM_DEVEL}/include/hipdnn/backend"
    "${ROCM_DEVEL}/include/hipdnn/flatbuffers_sdk"
    "${ROCM_DEVEL}/include/hipdnn/data_sdk"
)

target_link_libraries(hipdnn_plugin_bench PRIVATE
    "${ROCM_DEVEL}/lib/hipdnn_backend.lib"
    "${ROCM_DEVEL}/lib/amdhip64.lib"
)
