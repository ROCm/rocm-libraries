# ########################################################################
# Copyright 2024-2026 Advanced Micro Devices, Inc.
# ########################################################################

function(add_hipstdpar_test TEST TEST_TYPE INTERPOSE_ALLOC)
    set(TEST_SOURCE "test_${TEST}.cpp")
    if(USE_HIPCXX)
        set_source_files_properties(${TEST_SOURCE} PROPERTIES LANGUAGE HIP)
    endif()
    if(ARGC GREATER 3)
        set(INTERPOSE_VERSION "${ARGV3}")
        if(NOT INTERPOSE_ALLOC OR ARGC GREATER 4 OR NOT INTERPOSE_VERSION STREQUAL "v0")
            message(FATAL_ERROR "add_hipstdpar_test(${TEST}): the only supported interposer version is v0, which requires INTERPOSE_ALLOC")
        endif()
        set(TEST_TARGET "${TEST}_${INTERPOSE_VERSION}_${TEST_TYPE}.hip")
    else()
        set(INTERPOSE_VERSION "")
        set(TEST_TARGET "${TEST}_${TEST_TYPE}.hip")
    endif()

    # Each test calls rocthrust_test::warn_on_xnack_config_mismatch() at the top
    # of main() (see ../xnack_config_check.hpp), which needs the compiled target list.
    add_executable(${TEST_TARGET} ${TEST_SOURCE})
    target_compile_definitions(${TEST_TARGET} PRIVATE ${ROCTHRUST_XNACK_CONFIG_CHECK_DEFINITIONS})
    target_compile_options(${TEST_TARGET} PRIVATE ${COMPILE_OPTIONS})
    target_compile_options(${TEST_TARGET}
        PRIVATE
            --hipstdpar
            --hipstdpar-path=${HIPSTDPAR_LOCATION}
            --hipstdpar-thrust-path=${THRUST_LOCATION}
    )
    if(INTERPOSE_ALLOC)
        target_compile_options(${TEST_TARGET}
            PRIVATE
                --hipstdpar-interpose-alloc
        )
        if(INTERPOSE_VERSION STREQUAL "v0")
            target_compile_options(${TEST_TARGET}
                PRIVATE
                    -U__HIPSTDPAR_INTERPOSE_ALLOC_V1__
            )
        endif()
    endif()
    # The compiler driver adds the --hipstdpar-*-path directories with -idirafter,
    # after the ROCm include directory, so on their own they lose to any thrust/
    # and rocprim/ headers installed there. Put the in-tree rocThrust headers
    # first as system include directories instead; the driver's later duplicate
    # is then dropped. (A plain -I would not work: when a directory is also a
    # system include directory, clang drops the -I copy.) THRUST_BINARY_LOCATION
    # holds the generated thrust/rocthrust_version.hpp.
    target_include_directories(${TEST_TARGET} SYSTEM BEFORE PRIVATE ${THRUST_LOCATION} ${THRUST_BINARY_LOCATION})
    # The rocThrust headers require libhipcxx. Its include directory can hold
    # installed copies of thrust/ and rocprim/ too, so it must come after the
    # in-tree rocThrust headers. Linking libhipcxx::libhipcxx would add it with
    # -I, which clang searches before every -isystem directory, so add its
    # include directories as system directories after the one above instead.
    target_include_directories(${TEST_TARGET} SYSTEM PRIVATE
        $<TARGET_PROPERTY:libhipcxx::libhipcxx,INTERFACE_INCLUDE_DIRECTORIES>
    )
    target_link_libraries(${TEST_TARGET}
        PRIVATE
            --hipstdpar
            Threads::Threads
            # Header-only rocPRIM (no hip::device)
            roc::rocprim
    )

    if(TARGET TBB::tbb OR TARGET tbb)
        target_link_libraries(${TEST_TARGET}
            PRIVATE
                TBB::tbb
        )
    endif()

    if (NOT WIN32)
      foreach(gpu_target ${GPU_TARGETS})
          target_link_libraries(${TEST_TARGET}
              PRIVATE
                  --offload-arch=${gpu_target}
          )
      endforeach()
    endif()
    set_target_properties(${TEST_TARGET}
        PROPERTIES
            # NOTE(hipccl3): PROJECT_BINARY_DIR, not CMAKE_BINARY_DIR - see
            # ../CMakeLists.txt for why.
            RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/test/hipstdpar"
    )
    if(AMDGPU_TEST_TARGETS)
    foreach(AMDGPU_TARGET IN LISTS AMDGPU_TEST_TARGETS)
        add_test("${AMDGPU_TARGET}-${TEST_TARGET}" ${TEST_TARGET})
        set_tests_properties("${AMDGPU_TARGET}-${TEST_TARGET}"
            PROPERTIES
                RESOURCE_GROUPS "1,${AMDGPU_TARGET}:1"
                LABELS "hip;${AMDGPU_TARGET}"
        )
    endforeach()
    else()
        add_relative_test(${TEST_TARGET} ${TEST_TARGET} ${DEFAULT_GPU_RESOURCE})
        set_tests_properties(${TEST_TARGET}
            PROPERTIES
                RESOURCE_GROUPS "1,${DEFAULT_GPU_RESOURCE}:1"
                LABELS "hip"
        )
    endif()

    rocm_install(TARGETS ${TEST_TARGET} COMPONENT tests)
    if (WIN32 AND NOT DEFINED DLLS_COPIED)
      set(DLLS_COPIED "YES")
      set(DLLS_COPIED ${DLLS_COPIED} PARENT_SCOPE)
      # for now adding in all .dll as dependency chain is not cmake based on win32
      file( GLOB third_party_dlls
            LIST_DIRECTORIES ON
            CONFIGURE_DEPENDS
            ${HIP_DIR}/bin/*.dll
            ${CMAKE_SOURCE_DIR}/rtest.*
      )
      foreach( file_i ${third_party_dlls})
        add_custom_command( TARGET ${TEST_TARGET} POST_BUILD COMMAND ${CMAKE_COMMAND} ARGS -E copy_if_different ${file_i} ${PROJECT_BINARY_DIR}/test )
      endforeach( file_i )
    endif()
endfunction()

# Make sure that hipstdpar tests are compiled for C++17, without changing the global state
set(ROCTHRUST_CMAKE_CXX_STANDARD ${CMAKE_CXX_STANDARD})
set(CMAKE_CXX_STANDARD 17)

# Dependencies
find_package(Threads REQUIRED)

# Define where to find rocThrust and hipstdpar headers (rocPRIM comes from roc::rocprim)
set(THRUST_LOCATION ${PROJECT_SOURCE_DIR})
set(THRUST_BINARY_LOCATION ${PROJECT_BINARY_DIR}/thrust/include)
set(HIPSTDPAR_LOCATION ${THRUST_LOCATION}/thrust/system/hip/hipstdpar)

# Add tests
add_hipstdpar_test("algorithms" "compile" OFF)
add_hipstdpar_test("calloc" "run" ON)
add_hipstdpar_test("calloc" "run" ON "v0")
add_hipstdpar_test("interpose" "run" ON)
add_hipstdpar_test("interpose" "run" ON "v0")
add_hipstdpar_test("realloc" "run" ON)
add_hipstdpar_test("realloc" "run" ON "v0")
add_hipstdpar_test("zero_size_alloc" "run" ON)
add_hipstdpar_test("zero_size_alloc" "run" ON "v0")

# Restore global state
set(CMAKE_CXX_STANDARD ${ROCTHRUST_CMAKE_CXX_STANDARD})
