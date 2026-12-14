# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

add_executable(hipblaslt-bench)
add_library(hipblaslt-clients-common STATIC)

target_include_directories(hipblaslt-clients-common
    PRIVATE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../tensilelite/client>
)

target_include_directories(hipblaslt-clients-common
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/common/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../tensilelite/include>
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/library/src/amd_detail/include>
)

if(HIPBLASLT_ENABLE_COVERAGE)
    target_include_directories(hipblaslt-clients-common
        PUBLIC
            ${PROJECT_SOURCE_DIR}/library/src/amd_detail
            ${PROJECT_SOURCE_DIR}/library/src/amd_detail/rocblaslt/src/include
            ${PROJECT_SOURCE_DIR}/library/src/amd_detail/rocblaslt/include
            ${PROJECT_SOURCE_DIR}/library/src/amd_detail/rocblaslt/src/rocroller/include
            ${PROJECT_SOURCE_DIR}/tensilelite/rocisa
            ${PROJECT_SOURCE_DIR}/../../shared/origami/include
    )
endif()

add_library(hipblaslt::hipblaslt-clients-common ALIAS hipblaslt-clients-common)

if(HIPBLASLT_ENABLE_BLIS)
    target_link_libraries(hipblaslt-clients-common PUBLIC BLIS::BLIS)
    target_compile_definitions(hipblaslt-clients-common PUBLIC HIPBLASLT_ENABLE_BLIS)
endif()

# LAPACK_LIBRARIES is a plain Fortran static library. With gfortran this has
# always linked cleanly, but with LLVM Flang (see invoke's Fortran-compiler
# auto-detection) the CHARACTER-argument routines it uses (e.g. zlange/clange/
# dlange) pull in Flang runtime symbols (e.g. _FortranACharacterCompareScalar1)
# that amdclang++ never links automatically, since Fortran isn't the link
# driver for these C++/HIP targets. Search every root we can derive for the
# selected Flang install (resolving symlinks, since invoke may hand us e.g.
# /opt/rocm/bin/amdflang -> .../llvm/bin/flang-N), plus HIP_CLANG_ROOT, for
# either the older split FortranRuntime+FortranDecimal or the newer merged
# flang_rt.runtime. Prefer linking the absolute path find_library resolves:
# amdclang++ isn't always installed under the same directory as flang (e.g.
# .../bin/amdclang++ vs .../llvm/bin/flang), so its default linker search
# doesn't reliably cover the runtime's directory, and a bare -l name can fail
# to link even though the file exists (see git history for a CI regression
# from trying that). Only fall back to linking by bare name when we can't
# resolve any absolute path at all, on the chance amdclang++'s default search
# happens to cover a packaging layout our probe above can't find (this is
# what several of Math CI's precheckin images need). This mirrors the
# approach used in hipsparselt's clients. Leave the working gfortran path
# untouched.
set(HIPBLASLT_FORTRAN_RUNTIME_LIBRARIES)
if(CMAKE_Fortran_COMPILER_ID MATCHES "Flang")
    get_filename_component(_hipblaslt_fortran_real "${CMAKE_Fortran_COMPILER}" REALPATH)
    get_filename_component(_hipblaslt_fortran_bin_dir "${_hipblaslt_fortran_real}" DIRECTORY)
    get_filename_component(_hipblaslt_fortran_root_dir "${_hipblaslt_fortran_bin_dir}" DIRECTORY)
    set(_hipblaslt_fortran_search_dirs "${_hipblaslt_fortran_root_dir}/lib")
    if(HIP_CLANG_ROOT)
        list(APPEND _hipblaslt_fortran_search_dirs "${HIP_CLANG_ROOT}/lib")
    endif()
    find_library(HIPBLASLT_FORTRANRUNTIME_LIBRARY NAMES FortranRuntime
        PATHS ${_hipblaslt_fortran_search_dirs} NO_DEFAULT_PATH)
    if(HIPBLASLT_FORTRANRUNTIME_LIBRARY)
        find_library(HIPBLASLT_FORTRANDECIMAL_LIBRARY NAMES FortranDecimal
            PATHS ${_hipblaslt_fortran_search_dirs} NO_DEFAULT_PATH)
        if(HIPBLASLT_FORTRANDECIMAL_LIBRARY)
            set(HIPBLASLT_FORTRAN_RUNTIME_LIBRARIES
                ${HIPBLASLT_FORTRANRUNTIME_LIBRARY} ${HIPBLASLT_FORTRANDECIMAL_LIBRARY})
        else()
            set(HIPBLASLT_FORTRAN_RUNTIME_LIBRARIES -lFortranRuntime -lFortranDecimal)
        endif()
    else()
        # Newer LLVM Flang releases merged FortranRuntime/FortranDecimal into
        # a single flang_rt.runtime library.
        find_library(HIPBLASLT_FLANGRT_LIBRARY NAMES flang_rt.runtime
            PATHS ${_hipblaslt_fortran_search_dirs} NO_DEFAULT_PATH)
        if(HIPBLASLT_FLANGRT_LIBRARY)
            set(HIPBLASLT_FORTRAN_RUNTIME_LIBRARIES ${HIPBLASLT_FLANGRT_LIBRARY})
        else()
            set(HIPBLASLT_FORTRAN_RUNTIME_LIBRARIES -lflang_rt.runtime)
        endif()
    endif()
    unset(_hipblaslt_fortran_real)
    unset(_hipblaslt_fortran_bin_dir)
    unset(_hipblaslt_fortran_root_dir)
    unset(_hipblaslt_fortran_search_dirs)
endif()

# The experimental target: testing_matmul.hpp runs --partitions through the experimental
# PartitionedGemm, so the bench and the tests opt in.
target_link_libraries(hipblaslt-clients-common
    PUBLIC
        roc::hipblaslt_experimental
        hipblaslt-benchmark
        OpenMP::OpenMP_CXX
        ${LAPACK_LIBRARIES}
        ${HIPBLASLT_FORTRAN_RUNTIME_LIBRARIES}
    PRIVATE
        hip::device
        roc::tensilelite-host
)

if(HIPBLASLT_ENABLE_MXDATAGENERATOR)
    # PUBLIC because public headers such as testing_matmul.hpp guard
    # `<mxDataGen.hpp>` on `HIPBLASLT_ENABLE_MXDATAGENERATOR`, so downstream
    # targets (hipblaslt-test, hipblaslt-bench, ...) need to see the macro,
    # the include path, and the C++20 floor all the way through.
    target_link_libraries(hipblaslt-clients-common PUBLIC hipblaslt::mxdatagen)
endif()

if(HIPBLASLT_ENABLE_ROCROLLER)
    target_compile_definitions(hipblaslt-clients-common PRIVATE HIPBLASLT_USE_ROCROLLER)
endif()


if(HIPBLASLT_ENABLE_ASAN)
    hipblaslt_target_configure_sanitizers(hipblaslt-clients-common PUBLIC)
endif()

target_link_libraries(hipblaslt-bench
    PRIVATE
        hip::device
        hipblaslt::hipblaslt-clients-common
        OpenMP::OpenMP_CXX
)

target_include_directories(hipblaslt-bench PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/bench/include")

if(HIPBLASLT_ENABLE_OPENMP)
    target_link_libraries(hipblaslt-bench PRIVATE OpenMP::OpenMP_CXX)
endif()

# `clients/common/CMakeLists.txt` itself only declares the mxdatagen helper
# (which the project root already added when needed); the `include` and
# `src` subdirectories populate hipblaslt-clients-common's sources, so they
# are added directly here, avoiding a second `add_subdirectory(common)` that
# would clash with the root-level one.
add_subdirectory(common/include)
add_subdirectory(common/src)
add_subdirectory(bench)

add_executable(hipblaslt-api-overhead "${CMAKE_CURRENT_SOURCE_DIR}/bench/src/client_api_overhead.cpp")
target_link_libraries(hipblaslt-api-overhead PRIVATE hipblaslt-clients-common hip::device)
target_include_directories(hipblaslt-api-overhead PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/samples/common")

add_executable(hipblaslt-bench-groupedgemm-fixed-mk "${CMAKE_CURRENT_SOURCE_DIR}/bench/src/client_groupedgemm_fixed_mk.cpp")
target_link_libraries(hipblaslt-bench-groupedgemm-fixed-mk PRIVATE hipblaslt-clients-common hip::device)

add_executable(hipblaslt-bench-extop-layernorm "${CMAKE_CURRENT_SOURCE_DIR}/bench/src/client_extop_layernorm.cpp")
target_link_libraries(hipblaslt-bench-extop-layernorm PRIVATE hipblaslt-clients-common hip::device)

add_executable(hipblaslt-bench-extop-matrixtransform "${CMAKE_CURRENT_SOURCE_DIR}/bench/src/client_extop_matrixtransform.cpp")
target_link_libraries(hipblaslt-bench-extop-matrixtransform PRIVATE hipblaslt-clients-common hip::device)

add_executable(hipblaslt-bench-extop-softmax "${CMAKE_CURRENT_SOURCE_DIR}/bench/src/client_extop_softmax.cpp")
target_link_libraries(hipblaslt-bench-extop-softmax PRIVATE hipblaslt-clients-common hip::device)

add_executable(hipblaslt-bench-extop-amax "${CMAKE_CURRENT_SOURCE_DIR}/bench/src/client_extop_amax.cpp")
target_link_libraries(hipblaslt-bench-extop-amax PRIVATE hipblaslt-clients-common hip::device)

if(HIPBLASLT_ENABLE_A2A_SDMA_CLIENTS)
    find_package(NUMA REQUIRED)
    find_package(hsa-runtime64 REQUIRED)
    find_package(hsakmt REQUIRED)

    include(HsakmtLinkInterface)
    hipblaslt_sanitize_hsakmt_link_interface()

    # samples/30_hipblaslt_a2a_sdma reuses these targets and this variable from
    # the enclosing scope.
    set(HIPBLASLT_SDMA_QUEUE_INCLUDE_DIR
        "${CMAKE_CURRENT_SOURCE_DIR}/../tensilelite/client/include")

    add_executable(hipblaslt-bench-a2a "${CMAKE_CURRENT_SOURCE_DIR}/bench/src/client_a2a.cpp")
    target_link_libraries(hipblaslt-bench-a2a
        PRIVATE hipblaslt-clients-common hip::device
                hsakmt::hsakmt hsa-runtime64::hsa-runtime64)
    target_include_directories(hipblaslt-bench-a2a
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/bench/include"
                "${HIPBLASLT_SDMA_QUEUE_INCLUDE_DIR}")

    configure_file("${CMAKE_CURRENT_SOURCE_DIR}/scripts/a2a/hipblaslt-bench-a2a-launch" "${CMAKE_CURRENT_BINARY_DIR}/hipblaslt-bench-a2a-launch" COPYONLY)
endif()

# CU-contention cotenant kernel, run by the clients/scripts/cotenant launcher.
# POSIX-only (unistd.h, pause(), getpid()), so it is not built on Windows.
if(NOT WIN32)
    add_executable(hipblaslt-cotenant-kernel "${CMAKE_CURRENT_SOURCE_DIR}/bench/src/client_cotenant_kernel.cpp")
    target_link_libraries(hipblaslt-cotenant-kernel PRIVATE hip::device)
    target_include_directories(hipblaslt-cotenant-kernel PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/common/include")
    target_compile_features(hipblaslt-cotenant-kernel PRIVATE cxx_std_17)
endif()

if(HIPBLASLT_ENABLE_YAML)
    find_package(LLVM REQUIRED)
    add_executable(hipblaslt-sequence "${CMAKE_CURRENT_SOURCE_DIR}/bench/src/client_sequence.cpp")
    target_link_libraries(hipblaslt-sequence PRIVATE hipblaslt-clients-common hip::device)
    target_link_libraries(hipblaslt-sequence PRIVATE LLVMObjectYAML)
    target_include_directories(hipblaslt-sequence PRIVATE ${LLVM_INCLUDE_DIRS})
endif()
if(BUILD_TESTING OR HIPBLASLT_BUILD_TESTING)
    find_package(GTest CONFIG REQUIRED)
    add_executable(hipblaslt-test)
    if(amd_smi_FOUND)
        target_link_libraries(hipblaslt-test PRIVATE amd_smi)
    endif()
    target_link_libraries(hipblaslt-test
        PRIVATE
            hip::device
            hipblaslt::hipblaslt-clients-common
            hipblaslt-tuning-store
            roc::tensilelite-host
            GTest::gtest
            OpenMP::OpenMP_CXX
            ${CMAKE_DL_LIBS}
    )
    target_compile_definitions(hipblaslt-test PRIVATE GOOGLE_TEST)
    if(HIPBLASLT_ENABLE_A2A_SDMA_CLIENTS)
        target_include_directories(hipblaslt-test
            PRIVATE "${HIPBLASLT_SDMA_QUEUE_INCLUDE_DIR}")
        target_link_libraries(hipblaslt-test
            PRIVATE hsakmt::hsakmt hsa-runtime64::hsa-runtime64)
        target_compile_definitions(hipblaslt-test PRIVATE HIPBLASLT_ENABLE_A2A_SDMA_CLIENTS)
    endif()
    if(HIPBLASLT_ENABLE_ROCROLLER)
        target_compile_definitions(hipblaslt-test PRIVATE HIPBLASLT_USE_ROCROLLER)
    endif()
    if(HIPBLASLT_ENABLE_COVERAGE)
        target_compile_definitions(hipblaslt-test PRIVATE CODE_COVERAGE)
        # Test sources include library headers, so they emit their own copies of the
        # library's inline functions. The linker keeps one copy per function; unless the
        # test copies are instrumented too, the library's calls to it can go uncounted.
        # Optimization stays on here because these sources hold the CPU reference math.
        target_compile_options(hipblaslt-test PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-Xarch_host -fprofile-instr-generate>"
            "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-Xarch_host -fcoverage-mapping>"
        )
        # For coverage testing, link against hipblaslt's object files to access internal symbols
        # This ensures we test the real library code, not stubs
        target_link_libraries(hipblaslt-test PRIVATE
            $<TARGET_OBJECTS:hipblaslt>
            roc::tensilelite-host
            ${CMAKE_DL_LIBS}
        )
        # Add roctracer if HIPBLASLT_ENABLE_MARKER is enabled
        if(HIPBLASLT_ENABLE_MARKER)
            target_link_libraries(hipblaslt-test PRIVATE ${rocTracer})
        endif()
        # Add msgpack if not using YAML
        if(NOT HIPBLASLT_ENABLE_YAML)
            target_link_libraries(hipblaslt-test PRIVATE ${hipblaslt_msgpack_target})
        endif()
        # Add rocroller dependencies if enabled
        if(HIPBLASLT_ENABLE_ROCROLLER)
            target_link_libraries(hipblaslt-test PRIVATE
                $<TARGET_OBJECTS:hipblaslt-rocroller>
                roc::rocroller
            )
        endif()
    endif()

    # Pull in the fixed-point emulation (FP32/FP64) object files directly
    # (same objects the hipblaslt shared library is built from) so the test
    # can call the internal entry points without them being exported from the
    # release ABI.
    if(HIPBLASLT_ENABLE_HOST)
        target_link_libraries(hipblaslt-test PRIVATE hipblaslt-fixed-point-emulation)
    endif()
    # The tuning file's row format and store, tested on their own: no device,
    # no solution library and no test hooks, so they run wherever the tests
    # build. CI runs the same cases inside hipblaslt-test. Don't register this
    # binary with ctest: TheRock shards hipBLASLt by ctest entry and by gtest
    # case at once, and a second entry makes some cases of both binaries run
    # on no shard.
    add_executable(hipblaslt-test-tuning-store
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/src/tuning_store_test.cpp")
    target_include_directories(hipblaslt-test-tuning-store
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/common/include")
    target_link_libraries(hipblaslt-test-tuning-store
        PRIVATE
            hipblaslt-tuning-store
            GTest::gtest
            GTest::gtest_main
    )

    # Let the Hybrid regression override the HIP XCD query in its child process.
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND HIPBLASLT_BUILD_SHARED_LIBS)
        include(CheckLinkerFlag)
        check_linker_flag(CXX "LINKER:--export-dynamic-symbol=hipDeviceGetAttribute"
            HIPBLASLT_TEST_CAN_EXPORT_XCD_QUERY)
        if(HIPBLASLT_TEST_CAN_EXPORT_XCD_QUERY)
            set_property(SOURCE tests/src/matmul_gtest.cpp APPEND PROPERTY
                COMPILE_DEFINITIONS HIPBLASLT_TEST_XCD_OVERRIDE)
            target_link_options(hipblaslt-test PRIVATE
                "LINKER:--export-dynamic-symbol=hipDeviceGetAttribute")
        endif()
    endif()

    # Fault injection for hipblasLtCreate and hipblasLtDestroy. The binary defines
    # its own hipMalloc, hipFree and other HIP functions, which a shared
    # libhipblaslt binds to ahead of libamdhip64's, so it must stay out of
    # hipblaslt-test. HandleLifecycle.smoke_FaultInjection runs it from
    # hipblaslt-test's directory, so it isn't registered with ctest either (see
    # hipblaslt-test-tuning-store above).
    if(NOT WIN32 AND HIPBLASLT_BUILD_SHARED_LIBS)
        add_executable(hipblaslt-test-handle-faults
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/src/handle_faults_test.cpp")
        target_link_libraries(hipblaslt-test-handle-faults
            PRIVATE
                roc::hipblaslt
                hip::host
                GTest::gtest
                ${CMAKE_DL_LIBS}
        )
        # For hip_owners.hpp, which the owner cases test directly.
        target_include_directories(hipblaslt-test-handle-faults
            PRIVATE "${PROJECT_SOURCE_DIR}/library/src/amd_detail/rocblaslt/src/include")
        set_target_properties(hipblaslt-test-handle-faults PROPERTIES ENABLE_EXPORTS ON)
        hipblaslt_target_configure_sanitizers(hipblaslt-test-handle-faults PRIVATE)
        target_compile_definitions(hipblaslt-test PRIVATE HIPBLASLT_HANDLE_FAULTS_HELPER)
        add_dependencies(hipblaslt-test hipblaslt-test-handle-faults)
    endif()

    add_subdirectory(tests)
endif()
if(HIPBLASLT_ENABLE_SAMPLES)
    add_subdirectory(samples)
endif()

configure_file("${CMAKE_CURRENT_SOURCE_DIR}/tests/hipblaslt_gentest.py" "${CMAKE_CURRENT_BINARY_DIR}/hipblaslt_gentest.py" COPYONLY)
configure_file("${CMAKE_CURRENT_SOURCE_DIR}/tests/data/hipblaslt_common.yaml" "${CMAKE_CURRENT_BINARY_DIR}/hipblaslt_common.yaml" COPYONLY)
configure_file("${CMAKE_CURRENT_SOURCE_DIR}/tests/data/hipblaslt_template.yaml" "${CMAKE_CURRENT_BINARY_DIR}/hipblaslt_template.yaml" COPYONLY)
configure_file("${CMAKE_CURRENT_SOURCE_DIR}/bench/sequence.yaml" "${CMAKE_CURRENT_BINARY_DIR}/sequence.yaml" COPYONLY)
if(NOT WIN32)
    # Place the launcher next to the built kernel so it auto-finds the binary in
    # the build tree (matching the installed bin/ layout) without --binary.
    configure_file("${CMAKE_CURRENT_SOURCE_DIR}/scripts/cotenant/hipblaslt-cotenant" "${CMAKE_CURRENT_BINARY_DIR}/hipblaslt-cotenant" COPYONLY)
endif()
