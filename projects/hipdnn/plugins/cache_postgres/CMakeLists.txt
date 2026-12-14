# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

add_library(hipdnn_cache_postgres SHARED PostgresCachePlugin.cpp)

target_include_directories(hipdnn_cache_postgres SYSTEM PRIVATE ${HIPDNN_LIBPQ_INCLUDE_DIR})
target_link_libraries(
    hipdnn_cache_postgres PRIVATE hipdnn_data_sdk hipdnn_plugin_sdk ${HIPDNN_LIBPQ_LIBRARY}
                                  Threads::Threads
)
target_compile_options(
    hipdnn_cache_postgres PRIVATE ${HIPDNN_WARNING_COMPILE_OPTIONS} ${HIPDNN_NO_RTTI_OPTIONS}
)
target_compile_definitions(hipdnn_cache_postgres PRIVATE HIPDNN_COMPONENT_NAME="hipdnn_cache_postgres")

if(NOT WIN32)
    target_link_libraries(hipdnn_cache_postgres PRIVATE "-Xlinker --exclude-libs=ALL")
endif()

set_target_properties(
    hipdnn_cache_postgres
    PROPERTIES
        CXX_VISIBILITY_PRESET hidden
        LIBRARY_OUTPUT_DIRECTORY "${HIPDNN_BUILD_PLUGIN_CACHE_DIR}"
        RUNTIME_OUTPUT_DIRECTORY "${HIPDNN_BUILD_PLUGIN_CACHE_DIR}"
        ARCHIVE_OUTPUT_DIRECTORY "${HIPDNN_BUILD_PLUGIN_CACHE_DIR}"
        THEROCK_INSTALL_RPATH_ORIGIN "${HIPDNN_RELATIVE_INSTALL_PLUGIN_CACHE_DIR}"
)

clang_tidy_check(hipdnn_cache_postgres)

install(
    TARGETS hipdnn_cache_postgres
    LIBRARY DESTINATION "${HIPDNN_RELATIVE_INSTALL_PLUGIN_CACHE_DIR}" COMPONENT Runtime
    RUNTIME DESTINATION "${HIPDNN_RELATIVE_INSTALL_PLUGIN_CACHE_DIR}" COMPONENT Runtime
)
