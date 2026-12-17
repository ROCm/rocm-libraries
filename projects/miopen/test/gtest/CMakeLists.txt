find_package(GTest REQUIRED)

include(GoogleTest)

if(MIOPEN_USE_HIPBLASLT)
  find_package(hipblaslt REQUIRED PATHS /opt/rocm $ENV{HIP_PATH})
endif()

if(MIOPEN_USE_ROCBLAS)
  find_package(rocblas REQUIRED PATHS /opt/rocm $ENV{HIP_PATH})
endif()

set(SOURCES
    gtest_common.cpp
    log.cpp
    platform.cpp
    conv_common.cpp
    unit_conv_solver.cpp
    )


# We use a special entry point for HIP backend testing so we can detect and flag any HIP errors that tests don't
# clean up themselves
if(MIOPEN_BACKEND_HIP)
  list(APPEND SOURCES main_hip.cpp)
endif()

# Add files to SKIP_TESTS when ASAN packaging is enabled.  These are temporary until a fix is found for
# the hang that occurs with CK kernels.
if(THEROCK_SANITIZER STREQUAL "ASAN")
    # Disable tests that currently hang or crash under ASAN with CK kernels.
    list(APPEND SKIP_TESTS
        group_conv_tf32_reuse_test.cpp
        group_conv3d_bwd.cpp
        group_conv3d_fwd.cpp
        group_conv3d_wrw.cpp
        miopendriver_conv2d_trans.cpp
        miopendriver_conv_immed.cpp
        miopendriver_regression_half_gfx9.cpp
        unit_conv_solver_ConvCkGroupedConvFwd.cpp
        unit_conv_solver_ConvDepthwiseBwdData2D_test.cpp
        unit_conv_solver_ConvHipImplicitGemm3DGroupBwdXdlops.cpp
        unit_conv_solver_ConvHipImplicitGemm3DGroupFwdXdlops.cpp
        unit_conv_solver_ConvHipImplicitGemm3DGroupWrwXdlops.cpp
        unit_conv_solver_ConvHipImplicitGemmGroupBwdXdlops.cpp
        unit_conv_solver_ConvHipImplicitGemmGroupWrwXdlops.cpp
    )
    # Disable tests that are inert on gfx942 configuration (unsupported arch or
    # test_drive<> framework disabled).  These did not actually launch CK kernels
    # during gfx942 testing but are kept skipped pending more extensive testing.
    list(APPEND SKIP_TESTS
        conv_hip_igemm_xdlops.cpp
        conv_igemm_mlir_xdlops_bwd_wrw.cpp
        conv_igemm_mlir_xdlops_fwd.cpp
        smoke_solver_ConvAsmImplicitGemmGTCDynamicXdlopsNHWC_bf16.cpp
        smoke_solver_ConvAsmImplicitGemmGTCDynamicXdlopsNHWC_fp32_fp16.cpp
        unit_conv_solver_ConvHipImplicitGemmBwdDataV4R1Xdlops.cpp
        unit_conv_solver_ConvHipImplicitGemmForwardV4R4Xdlops.cpp
        unit_conv_solver_ConvHipImplicitGemmForwardV4R4Xdlops_Padded_Gemm.cpp
        unit_conv_solver_ConvHipImplicitGemmForwardV4R5Xdlops.cpp
        unit_conv_solver_ConvHipImplicitGemmWrwV4R4Xdlops.cpp
        unit_conv_solver_ConvHipImplicitGemmWrwV4R4Xdlops_Padded_Gemm.cpp
    )
    # temporarily disable due to test failures
    list(APPEND SKIP_TESTS unit_conv_solver_ConvWinoRageRxS.cpp)
    # temporarily disable: LeakSanitizer reports a memory leak at exit
    # (assertions pass but the process leaks).
    list(APPEND SKIP_TESTS find_2_conv.cpp)
    # temporarily disable: these fail under ASan even when run individually
    # on gfx942.
    list(APPEND SKIP_TESTS
        miopendriver_gemm.cpp
        miopendriver_regression_half.cpp
        unit_conv_solver_ConvDepthwiseFwd3D.cpp
    )
endif()

# Tests for the hipDNN forwarding wrapper. Built into their own lightweight binary
# (miopen_wrapper_gtest) in combined builds (MIOPEN_TEST_DISCRETE=OFF) and as discrete
# binaries in discrete builds, only when MIOPEN_ENABLE_HIPDNN_WRAPPER=ON. Kept out of
# miopen_gtest so wrapper-OFF and wrapper-ON miopen_gtest binaries stay identical and
# forwarding parity runs do not pay monolithic miopen_gtest startup overhead.
set(MIOPEN_WRAPPER_TESTS
    hipdnn_erase_outside_lock.cpp
    hipdnn_lru_cache.cpp
    hipdnn_output_hash.cpp
    hipdnn_reentry.cpp
    hipdnn_shim_batchnorm.cpp
    hipdnn_shim_conv.cpp
    hipdnn_shim_conv_gaps.cpp
    hipdnn_shim_conv_settings.cpp
    hipdnn_shim_conv_translation.cpp
    version_api.cpp
    wrapper_routing.cpp
)

# Exclude wrapper tests from the main TESTS list when the wrapper is off, and in combined
# builds where miopen_wrapper_gtest compiles them instead of miopen_gtest.
if(NOT MIOPEN_ENABLE_HIPDNN_WRAPPER OR NOT MIOPEN_TEST_DISCRETE)
    list(APPEND SKIP_TESTS ${MIOPEN_WRAPPER_TESTS})
endif()

# Append a pattern to the accumulated gtest negative (exclusion) filter.
function(add_gtest_negative_filter NEGATIVE_FILTER_TO_ADD)
    set (TMP_FILTER ${MIOPEN_GTEST_FILTER_NEGATIVE})

    if (NOT TMP_FILTER )
        set (TMP_FILTER "-")
    else()
        set (TMP_FILTER "${TMP_FILTER}:")
    endif()
    set (TMP_FILTER ${TMP_FILTER}${NEGATIVE_FILTER_TO_ADD})

    set (MIOPEN_GTEST_FILTER_NEGATIVE ${TMP_FILTER} PARENT_SCOPE)
endfunction()

# Configure a gtest executable with the compile definitions, includes and link libraries
# shared by miopen_gtest, discrete test binaries and miopen_wrapper_gtest.
function(miopen_configure_gtest_target TEST_NAME TEST_CPP)
  # cmake-lint: disable=R0912,R0915
  message("Adding Test: " ${TEST_NAME} " : " ${TEST_CPP})
  add_executable(${TEST_NAME} ${TEST_CPP})
  if(WIN32)
    target_compile_definitions(${TEST_NAME} PRIVATE NOMINMAX)
  endif()
  if(MIOPEN_ENABLE_HIPDNN_WRAPPER)
    # Tests that assert on logged/traced API names need to know which library
    # layout they are running against: when MIOpen is built as a public wrapper
    # over a private implementation, the public entry points are renamed with an
    # _impl suffix and MIOPEN_LOG_FUNCTION runs inside the renamed definition,
    # so the logged name carries that suffix.
    target_compile_definitions(${TEST_NAME} PRIVATE MIOPEN_ENABLE_HIPDNN_WRAPPER)
    # src/private is deliberately not on the include path: the wrapper tests that need its
    # headers reach them by relative path. Adding it would also expose miopen_private_rename.h,
    # which rewrites the public miopenFoo names to their _impl form -- a name collision
    # waiting to happen in tests that have no business seeing it.
  endif()

  add_dependencies(miopen-tests ${TEST_NAME})
  add_dependencies(miopen-check ${TEST_NAME})

  target_compile_options(${TEST_NAME} PRIVATE -Wno-global-constructors -Wno-undef)
  target_include_directories(${TEST_NAME} PRIVATE ../ ../../src/kernels)

  if(MIOPEN_USE_HIPCONV)
    target_compile_definitions(${TEST_NAME} PRIVATE MIOPEN_USE_HIPCONV=1)
  endif()

  target_link_libraries(${TEST_NAME} miopen_gtest_common)
  if(MIOPEN_ENABLE_AI_KERNEL_TUNING)
    target_link_libraries(${TEST_NAME} frugally-deep::fdeep Eigen3::Eigen)
  endif()

  # Need to add hipblaslt since tests directly use gemm_v2.cpp
  if(hipblaslt_FOUND)
    target_link_libraries( ${TEST_NAME} roc::hipblaslt )
  endif()
  # Need to add rocBLAS since static builds of MIOpen require rocBLAS linkage
  if(rocblas_FOUND)
    target_link_libraries( ${TEST_NAME} $<BUILD_INTERFACE:roc::rocblas> )
  endif()

  # Workaround : change in rocm-cmake was causing linking error so had to add ${CMAKE_DL_LIBS}
  #               We can remove ${CMAKE_DL_LIBS} once root cause is identified.
  # MIOpen_with_plugins ensures CK plugin .so's are built alongside the test
  target_link_libraries(${TEST_NAME} ${CMAKE_DL_LIBS} GTest::gtest GTest::gtest_main GTest::gmock MIOpen_with_plugins hip::host )
  if(NOT MIOPEN_EMBED_DB STREQUAL "")
      target_link_libraries(${TEST_NAME} $<BUILD_INTERFACE:miopen_data>)
  endif()

  # CK setup for any test target that compiles CK-including sources. This must
  # be applied to every test executable so the test objects use the same CK
  # macro set as MIOpen and the CK plugins.
  if(MIOPEN_USE_COMPOSABLEKERNEL)
    if(MIOPEN_BUILD_CK)
      # The include directories also don't propagate correctly when using the
      # non-aliased targets. Manually including them fixes this for inline builds.
      target_include_directories(${TEST_NAME} SYSTEM PRIVATE
          ${MIOPEN_CK_INCLUDE_DIR}
          ${MIOPEN_CK_BUILD_INCLUDE_DIR}
          ${MIOPEN_CK_LIBRARY_INCLUDE_DIR}
      )
    else()
      # While building on TheRock we are missing CK include headers; pull them in
      # via the utility component (needed by CK utility gtests).
      if(NOT TARGET composable_kernel::utility)
        find_package(composable_kernel 1.0.0 REQUIRED COMPONENTS utility)
      endif()
      target_link_libraries(${TEST_NAME} composable_kernel::utility)
    endif()
    miopen_apply_ck_compile_definitions(${TEST_NAME})
  endif()

  target_link_libraries(${TEST_NAME} BZip2::BZip2)
  if(WIN32)
    # Refer to https://en.cppreference.com/w/cpp/language/types for details.
    target_compile_options(${TEST_NAME} PRIVATE $<BUILD_INTERFACE:$<$<CXX_COMPILER_ID:Clang>:-U__LP64__>>)
  endif()
  if(HAS_LIB_STD_FILESYSTEM)
    target_link_libraries(${TEST_NAME} stdc++fs)
  endif()
endfunction()

# Build a gtest executable and register its (optionally sharded) ctest entries.
function(add_gtest TEST_NAME TEST_CPP)
  # cmake-lint: disable=R0912,R0915
  miopen_configure_gtest_target(${TEST_NAME} "${TEST_CPP}")
  if(MIOPEN_ENABLE_HIPDNN_WRAPPER AND MIOPEN_TEST_DISCRETE AND TEST_CPP IN_LIST MIOPEN_WRAPPER_TESTS)
    target_link_libraries(${TEST_NAME} miopen_wrapper_gtest_common)
  endif()

  if(MIOPEN_TEST_DISCRETE)
    string(CONCAT TEST_ENVIRONMENT_VARIABLES
    "ENVIRONMENT;MIOPEN_USER_DB_PATH=${CMAKE_CURRENT_BINARY_DIR};"
    "ENVIRONMENT;MIOPEN_INVOKED_FROM_CTEST=1;")

    set(MIOPEN_GTEST_PREFIX)
    set(MIOPEN_GTEST_FILTER_NEGATIVE)

    if (MIOPEN_TEST_ALL)
      set(MIOPEN_GTEST_PREFIX "")
    else()
      set(MIOPEN_GTEST_PREFIX "Quick")
    endif()

    # The hipDNN wrapper's host-only unit tests are plain TEST()s with no instantiation prefix,
    # so a Smoke prefix would leave these binaries with no tests.
    if("${TEST_NAME}" STREQUAL "test_hipdnn_lru_cache"
       OR "${TEST_NAME}" STREQUAL "test_hipdnn_output_hash"
       OR "${TEST_NAME}" STREQUAL "test_wrapper_routing")
      set(MIOPEN_GTEST_PREFIX "")
    endif()

    if (NOT MIOPEN_TEST_DBSYNC)
        add_gtest_negative_filter("*DBSync*")
    endif()

    if (NOT MIOPEN_TEST_DEEPBENCH)
        add_gtest_negative_filter("*DeepBench*")
    endif()

    if (NOT MIOPEN_TEST_CONV)
        add_gtest_negative_filter("*MIOpenTestConv*")
    endif()

    if(MIOPEN_NO_GPU)
        add_gtest_negative_filter("*GPU*")
    endif()

    # NONE datatype is explicitly enabled for all the state, all the NONE tests take 4 seconds to complete.
    set(MIOPEN_GTEST_FILTER "${MIOPEN_GTEST_PREFIX}*${MIOPEN_GTEST_SUFFIX}*:${MIOPEN_GTEST_PREFIX}*NONE*${MIOPEN_GTEST_FILTER_NEGATIVE}")

    #it prints the message only once
    set(TMPFNAME _dummy_static_variable_${name})
    if (NOT COMMAND ${TMPFNAME})
      message(STATUS "MIOPEN_GTEST_FILTER ${MIOPEN_GTEST_FILTER}")
      # Define a function so next time it will exist
      function(${TMPFNAME})
      endfunction()
    endif()

    # Enable CMake to discover the test binary
    # Note: Due to the following cmake issue with gtest_discover_tests https://gitlab.kitware.com/cmake/cmake/-/issues/17812 you cannot pass PROPERTIES as a list.
    #       To work around this limitation, we are passing the environment variables in the format ENVIRONMENT;value1=${value1};ENVIRONMENT;value2=${value2}.
    # bn tests are run sequentially since running tests in parallel was causing large tensor case fail with insufficient memory error.
    if("${TEST_NAME}" STREQUAL "test_bn_bwd_serial_run" OR "${TEST_NAME}" STREQUAL "test_bn_fwd_train_serial_run" OR "${TEST_NAME}" STREQUAL "test_bn_infer_serial_run" OR "${TEST_NAME}" STREQUAL "test_hip_graph_exist")
      gtest_discover_tests(${TEST_NAME} DISCOVERY_TIMEOUT 300 DISCOVERY_MODE PRE_TEST WORKING_DIRECTORY ${KERNELS_BINARY_DIR} PROPERTIES RUN_SERIAL TRUE ${TEST_ENVIRONMENT_VARIABLES} TEST_FILTER "${MIOPEN_GTEST_FILTER}")
    else()
      gtest_discover_tests(${TEST_NAME} DISCOVERY_TIMEOUT 300 DISCOVERY_MODE PRE_TEST WORKING_DIRECTORY ${KERNELS_BINARY_DIR} PROPERTIES ${TEST_ENVIRONMENT_VARIABLES} TEST_FILTER "${MIOPEN_GTEST_FILTER}")
    endif()
  else()
    set(MIOPEN_GTEST_PREFIX)
    set(MIOPEN_GTEST_FILTER_NEGATIVE)

    if (MIOPEN_TEST_ALL)
      set(MIOPEN_GTEST_PREFIX "")
    else()
      set(MIOPEN_GTEST_PREFIX "Quick")
    endif()

    if (NOT MIOPEN_TEST_DBSYNC)
        add_gtest_negative_filter("*DBSync*")
    endif()

    if (NOT MIOPEN_TEST_DEEPBENCH)
        add_gtest_negative_filter("*DeepBench*")
    endif()

    if (NOT MIOPEN_TEST_CONV)
        add_gtest_negative_filter("*MIOpenTestConv*")
    endif()

    if(MIOPEN_NO_GPU)
        add_gtest_negative_filter("*GPU*")
    endif()

    if(MIOPEN_TEST_GFX115X)
        add_gtest_negative_filter("Comprehensive/GPU_BNFWDTrainLargeFusedActivation2D_FP32.BnV2LargeFWD_TrainCKfp32Activation/NCHW_BNSpatial_testBNAPIV1_Dim_2_test_id_32") # Temporarily disabled until gfx1151 CI nodes have fw 31 or higher installed
        add_gtest_negative_filter("Comprehensive/GPU_BNFWDTrainLarge2D_FP32.BnV2LargeFWD_TrainCKfp32/NCHW_BNSpatial_testBNAPIV2_Dim_2_test_id_64") # Temporarily disabled until gfx1151 CI nodes have fw 31 or higher installed
        add_gtest_negative_filter("*SerialRun3D*") # These FP32 SerialRun3D tests use so much memory that they have a risk of timing out the machine during tests
    endif()

    # Excluded from MIOpen CI: the FP32 case OOMs when shards run concurrently on a single GPU.
    add_gtest_negative_filter("*UnitTestConvSolver*LargeStride*")

    # HipGraphExist OOMs (LLVM JIT) when shards share one GPU; filtered here, re-added below as RUN_SERIAL.
    add_gtest_negative_filter("*HipGraphExist*")

    # when building the single gtest, add them in a sharded manner
    # loop over GTEST_PARALLEL_LEVEL
    set(MIOPEN_GTEST_FILTER "${MIOPEN_GTEST_PREFIX}*${MIOPEN_GTEST_SUFFIX}*:${MIOPEN_GTEST_PREFIX}*NONE*${MIOPEN_GTEST_FILTER_NEGATIVE}")

    message(STATUS "MIOPEN_GTEST_FILTER ${MIOPEN_GTEST_FILTER}")

    # cmake-lint: disable=E1120
    foreach(i RANGE 1 ${GTEST_PARALLEL_LEVEL})
      math(EXPR SHARD_INDEX "${i} - 1")
      add_test(NAME ${TEST_NAME}_shard${i}
        COMMAND ${TEST_NAME}
          --gtest_filter=${MIOPEN_GTEST_FILTER}
          --gtest_output=xml:${PROJECT_BINARY_DIR}/test_results/${TEST_NAME}_shard${i}.xml
        WORKING_DIRECTORY "${KERNELS_BINARY_DIR}"
      )
      set_tests_properties(${TEST_NAME}_shard${i} PROPERTIES
        ENVIRONMENT "MIOPEN_USER_DB_PATH=${CMAKE_CURRENT_BINARY_DIR};MIOPEN_INVOKED_FROM_CTEST=1;GTEST_TOTAL_SHARDS=${GTEST_PARALLEL_LEVEL};GTEST_SHARD_INDEX=${SHARD_INDEX}"
      )
    endforeach()

    # HipGraphExist was filtered out of the shards above (LLVM JIT OOM under concurrent GPU memory
    # pressure). Register it as a single RUN_SERIAL entry so ctest runs it alone, never alongside
    # another test on the GPU. Skipped when there is no GPU, since these are *GPU* tests.
    if(NOT MIOPEN_NO_GPU)
      add_test(NAME ${TEST_NAME}_hip_graph_serial
        COMMAND ${TEST_NAME}
          --gtest_filter=*HipGraphExist*
          --gtest_output=xml:${PROJECT_BINARY_DIR}/test_results/${TEST_NAME}_shard_hip_graph_serial.xml
        WORKING_DIRECTORY "${KERNELS_BINARY_DIR}"
      )
      set_tests_properties(${TEST_NAME}_hip_graph_serial PROPERTIES
        RUN_SERIAL TRUE
        ENVIRONMENT "MIOPEN_USER_DB_PATH=${CMAKE_CURRENT_BINARY_DIR};MIOPEN_INVOKED_FROM_CTEST=1"
      )
    endif()

  endif()

  # Among discrete binaries only the hipdnn_shim_*.cpp files have shim tests; any other
  # would replay nothing, which the comparison rejects. Combined builds register parity
  # suites against miopen_wrapper_gtest via wrapper_test_categories.yaml below.
  if(MIOPEN_ENABLE_HIPDNN_WRAPPER AND NOT MIOPEN_NO_GPU AND MIOPEN_TEST_DISCRETE AND TEST_CPP MATCHES "^hipdnn_shim_")
    miopen_forwarding_parity_entry(BUILD ${TEST_NAME}
      "${TEST_NAME}_forwarding_parity" "forwarding_parity;${MIOPEN_FORWARDING_PARITY_TIER_LABELS}")
  endif()
endfunction()

file(GLOB TESTS *.cpp)
# Remove files that do not contain tests
foreach(SOURCE ${SOURCES})
    list(REMOVE_ITEM TESTS ${CMAKE_CURRENT_SOURCE_DIR}/${SOURCE})
endforeach()

foreach(SOURCE ${SKIP_TESTS})
    list(REMOVE_ITEM TESTS ${CMAKE_CURRENT_SOURCE_DIR}/${SOURCE})
endforeach()

# Common static library speeds up test assembly.
# Otherwise, all files in ${SOURCES} are rebuilt for each test.
add_library(miopen_gtest_common STATIC ${SOURCES})
target_include_directories(miopen_gtest_common PRIVATE ../ ../../src/kernels)
target_link_libraries(miopen_gtest_common PRIVATE GTest::gtest GTest::gmock MIOpen)

if(WIN32)
  # Refer to https://en.cppreference.com/w/cpp/language/types for details.
  target_compile_options(miopen_gtest_common PRIVATE $<BUILD_INTERFACE:$<$<CXX_COMPILER_ID:Clang>:-U__LP64__>>)
endif()

# libMIOpen.so does not export the routing seam's symbols, so wrapper tests cannot link
# against them. Compile the seam into a wrapper-only static library instead, keeping
# miopen_gtest free of hipdnn_frontend_dynamic and private wrapper sources.
#
# Each wrapper test executable therefore carries its own copy of the seam, with its own
# GetForwardingMode() cache. These tests cover the seam's logic, not whether the wrapper
# stubs actually consult it.
#
# No include directory is needed: routing.cpp includes its own header by relative path,
# and adding src/private here would expose miopen_private_rename.h to test sources.
#
# hipdnn_graph.cpp (with the hipdnn_types.cpp it uses) comes along because routing.cpp
# asks it whether hipDNN is available before reporting a route. The test binary's copy
# answers that question and serves the last-error unit tests in wrapper_routing.cpp. The
# forwarding the shim tests exercise happens inside libMIOpen.so, against its own copy.
if(MIOPEN_ENABLE_HIPDNN_WRAPPER)
  if(NOT TARGET hipdnn_frontend_dynamic)
    find_package(hipdnn_frontend REQUIRED)
  endif()
  add_library(miopen_wrapper_gtest_common STATIC
    ${PROJECT_SOURCE_DIR}/src/private/routing.cpp
    ${PROJECT_SOURCE_DIR}/src/private/hipdnn_graph.cpp
    ${PROJECT_SOURCE_DIR}/src/private/hipdnn_types.cpp)
  target_link_libraries(miopen_wrapper_gtest_common PUBLIC hipdnn_frontend_dynamic)
  target_link_libraries(miopen_wrapper_gtest_common PRIVATE MIOpen)
  if(WIN32)
    # Refer to https://en.cppreference.com/w/cpp/language/types for details.
    target_compile_options(miopen_wrapper_gtest_common PRIVATE $<BUILD_INTERFACE:$<$<CXX_COMPILER_ID:Clang>:-U__LP64__>>)
  endif()
endif()

# Registers one forwarding parity entry. MODE is BUILD for non-tiered build-tree entries
# (`miopen-check` and discrete `test_hipdnn_shim_*`) or INSTALL for the temporary legacy
# bridge in bin/MIOpen/CTestTestfile.cmake.
function(miopen_forwarding_parity_entry MODE BINARY_NAME ENTRY_NAME LABELS)
  # Shard variables pinned: a sharded CI run exports them, and a legacy bridge replay
  # honouring them would compare only one shard's slice of the shim surface.
  set(PARITY_ENVIRONMENT "MIOPEN_INVOKED_FROM_CTEST=1;GTEST_TOTAL_SHARDS=1;GTEST_SHARD_INDEX=0")
  if(MODE STREQUAL "BUILD")
    add_test(NAME ${ENTRY_NAME}
      COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/script/run_forwarding_parity.py
        --gtest $<TARGET_FILE:${BINARY_NAME}>
        --filter ${MIOPEN_FORWARDING_PARITY_FILTER}
        --output-dir ${PROJECT_BINARY_DIR}/test_results
        --lib-dir $<TARGET_FILE_DIR:MIOpen>
        --known-divergences ${CMAKE_CURRENT_SOURCE_DIR}/known_forwarding_divergences.txt
      WORKING_DIRECTORY "${KERNELS_BINARY_DIR}"
    )
    # RUN_SERIAL: unlike the shard entries, nothing else keeps this one off a busy GPU.
    set_tests_properties(${ENTRY_NAME} PROPERTIES
      RUN_SERIAL TRUE
      TIMEOUT ${MIOPEN_FORWARDING_PARITY_TIMEOUT}
      ENVIRONMENT "${PARITY_ENVIRONMENT}"
    )
    if(LABELS)
      set_tests_properties(${ENTRY_NAME} PROPERTIES LABELS "${LABELS}")
    endif()
  elseif(MODE STREQUAL "INSTALL")
    # No --output-dir, --lib-dir or --known-divergences: the script's defaults fit the
    # installed layout. A bare interpreter name: the configure machine's path may not exist
    # where the package is tested.
    file(APPEND "${INSTALL_TEST_FILE}"
"add_test(${ENTRY_NAME} ${MIOPEN_INSTALLED_TEST_PYTHON} \"../${MIOPEN_WRAPPER_TESTS_SUBDIR}/run_forwarding_parity.py\" \"--gtest\" \"../${BINARY_NAME}${CMAKE_EXECUTABLE_SUFFIX}\" \"--filter\" \"${MIOPEN_FORWARDING_PARITY_FILTER}\")
set_tests_properties(${ENTRY_NAME} PROPERTIES RUN_SERIAL TRUE TIMEOUT ${MIOPEN_FORWARDING_PARITY_TIMEOUT} LABELS \"${LABELS}\" ENVIRONMENT \"${PARITY_ENVIRONMENT}\")

")
  else()
    message(FATAL_ERROR "miopen_forwarding_parity_entry: MODE must be BUILD or INSTALL, not '${MODE}'")
  endif()
endfunction()

# Temporary blackout-free rollout bridge helper: registers one bare entry plus one per
# ex_gpu_* label from test_categories.yaml in bin/MIOpen/CTestTestfile.cmake, pointing
# at miopen_wrapper_gtest while TheRock's miopen job still owns wrapper coverage.
function(miopen_legacy_forwarding_parity_entries BINARY_NAME ENTRY_PREFIX)
  miopen_forwarding_parity_entry(INSTALL ${BINARY_NAME}
    "${ENTRY_PREFIX}_forwarding_parity" "forwarding_parity;${MIOPEN_FORWARDING_PARITY_TIER_LABELS}")
  foreach(PARITY_GPU_LABEL ${MIOPEN_FORWARDING_PARITY_GPU_LABELS})
    miopen_forwarding_parity_entry(INSTALL ${BINARY_NAME}
      "${ENTRY_PREFIX}_forwarding_parity_${PARITY_GPU_LABEL}"
      "${MIOPEN_FORWARDING_PARITY_TIER_LABELS};${PARITY_GPU_LABEL}")
  endforeach()
endfunction()

# Registers a fast wrapper check in the build tree (bare, plus one entry per ex_gpu_*
# label in GPU_LABELS when the wrapper YAML declares architecture exclusions).
function(miopen_add_wrapper_check NAME)
  cmake_parse_arguments(CHECK "" "" "GPU_LABELS;COMMAND;ENVIRONMENT;ENVIRONMENT_MODIFICATION;PROPERTIES" ${ARGN})
  foreach(CHECK_GPU_LABEL "" ${CHECK_GPU_LABELS})
    set(CHECK_ENTRY_NAME ${NAME})
    set(CHECK_LABELS ${MIOPEN_WRAPPER_CHECK_TIER_LABELS})
    if(CHECK_GPU_LABEL)
      string(APPEND CHECK_ENTRY_NAME "_${CHECK_GPU_LABEL}")
      list(APPEND CHECK_LABELS ${CHECK_GPU_LABEL})
    endif()
    add_test(NAME ${CHECK_ENTRY_NAME} COMMAND ${CHECK_COMMAND})
    set_tests_properties(${CHECK_ENTRY_NAME} PROPERTIES LABELS "${CHECK_LABELS}" TIMEOUT 300)
    if(CHECK_ENVIRONMENT)
      set_tests_properties(${CHECK_ENTRY_NAME} PROPERTIES ENVIRONMENT "${CHECK_ENVIRONMENT}")
    endif()
    if(CHECK_ENVIRONMENT_MODIFICATION)
      set_tests_properties(${CHECK_ENTRY_NAME} PROPERTIES
        ENVIRONMENT_MODIFICATION "${CHECK_ENVIRONMENT_MODIFICATION}")
    endif()
    if(CHECK_PROPERTIES)
      set_tests_properties(${CHECK_ENTRY_NAME} PROPERTIES ${CHECK_PROPERTIES})
    endif()
  endforeach()
endfunction()

# Appends a fast wrapper check to TARGET_INSTALL_FILE, bare plus one entry per label in
# GPU_LABELS, carrying BASE_LABELS (plus the arch label). COMMAND_TEXT and EXTRA_PROPERTIES
# carry their own quoting. The program is the Python interpreter unless a seventh argument
# names another one.
function(miopen_append_installed_wrapper_check TARGET_INSTALL_FILE GPU_LABELS BASE_LABELS NAME COMMAND_TEXT EXTRA_PROPERTIES)
  set(CHECK_PROGRAM ${MIOPEN_INSTALLED_TEST_PYTHON})
  if(ARGC GREATER 6)
    set(CHECK_PROGRAM "${ARGV6}")
  endif()
  foreach(CHECK_GPU_LABEL "" ${GPU_LABELS})
    set(CHECK_ENTRY_NAME ${NAME})
    set(CHECK_LABELS ${BASE_LABELS})
    if(CHECK_GPU_LABEL)
      string(APPEND CHECK_ENTRY_NAME "_${CHECK_GPU_LABEL}")
      list(APPEND CHECK_LABELS ${CHECK_GPU_LABEL})
    endif()
    file(APPEND "${TARGET_INSTALL_FILE}"
"add_test(${CHECK_ENTRY_NAME} ${CHECK_PROGRAM} ${COMMAND_TEXT})
set_tests_properties(${CHECK_ENTRY_NAME} PROPERTIES TIMEOUT 300 LABELS \"${CHECK_LABELS}\"${EXTRA_PROPERTIES})

")
  endforeach()
endfunction()

# Set before the test executables are registered, because add_gtest() uses all of it.
# test/gtest/README.md describes the harness and why it is set up this way.
if(MIOPEN_ENABLE_HIPDNN_WRAPPER)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)

  # The name the installed test list runs scripts with. A standard Windows Python install
  # provides python and py but not python3.
  if(WIN32)
    set(MIOPEN_INSTALLED_TEST_PYTHON python)
  else()
    set(MIOPEN_INSTALLED_TEST_PYTHON python3)
  endif()

  # Every packaged flag-ON test file except miopen_gtest installs in this folder, so
  # packagers can keep the fake hipDNN backend out of runtime packages with one path
  # pattern. TheRock's ml-libs/artifact-miopen.toml names it; change both together.
  set(MIOPEN_WRAPPER_TESTS_SUBDIR miopen_wrapper_tests)

  set(MIOPEN_FORWARDING_PARITY_FILTER "*HipdnnShim*" CACHE STRING
    "gtest filter for non-tiered parity entries (miopen-check, discrete test_hipdnn_shim_*, and legacy bridge); tiered *_suite entries use wrapper_test_categories.yaml")
  set(MIOPEN_FORWARDING_PARITY_TIMEOUT 3600 CACHE STRING
    "Timeout in seconds for non-tiered parity entries (miopen-check, discrete test_hipdnn_shim_*, and legacy bridge); tiered *_suite entries use wrapper_test_categories.yaml")
  mark_as_advanced(MIOPEN_FORWARDING_PARITY_FILTER MIOPEN_FORWARDING_PARITY_TIMEOUT)

  # The tiers of TIER_ORDER in shared/ctest/parse_ctest_categories.py. Not ffm-quick/ffm-full,
  # which run a fixed list of patterns on a tight time budget.
  set(MIOPEN_FORWARDING_PARITY_TIER_LABELS "quick;standard;comprehensive;full")
  set(MIOPEN_WRAPPER_CHECK_TIER_LABELS "${MIOPEN_FORWARDING_PARITY_TIER_LABELS};wrapper")

  set(MIOPEN_TEST_CATEGORIES_PARSER "${ROCM_LIBRARIES_ROOT}/shared/ctest/parse_test_categories.py")
  set(MIOPEN_WRAPPER_TEST_CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/wrapper_test_categories.yaml")
  set(MIOPEN_TEST_CATEGORIES_YAML "${MIOPEN_WRAPPER_TEST_CATEGORIES_YAML}")
  include(${CMAKE_CURRENT_SOURCE_DIR}/ForwardingParityGpuLabels.cmake)
  set(MIOPEN_WRAPPER_GPU_LABELS "${MIOPEN_FORWARDING_PARITY_GPU_LABELS}")

  # Temporary blackout-free rollout bridge: read ex_gpu_* labels from test_categories.yaml
  # for the legacy entries kept in bin/MIOpen/CTestTestfile.cmake until TheRock's
  # miopen-wrapper job is live.
  set(MIOPEN_TEST_CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/test_categories.yaml")
  include(${CMAKE_CURRENT_SOURCE_DIR}/ForwardingParityGpuLabels.cmake)

  # ENVIRONMENT_MODIFICATION rather than ENVIRONMENT, so each directory is joined with the
  # platform's path separator. No bytecode: the imported modules sit in the source tree.
  add_test(NAME test_forwarding_parity_scripts
    COMMAND ${Python3_EXECUTABLE} -m unittest -v
            test_compare_forwarding_runs
            test_run_forwarding_parity
            test_forwarding_parity_gpu_labels
            test_check_wrapper_registration
            test_check_wrapper_abi
            test_miopen_wrapper_libs
            test_check_bare_link
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(test_forwarding_parity_scripts PROPERTIES
    LABELS "${MIOPEN_FORWARDING_PARITY_TIER_LABELS}"
    TIMEOUT 300
    ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1"
    ENVIRONMENT_MODIFICATION
      "PYTHONPATH=path_list_prepend:${CMAKE_CURRENT_SOURCE_DIR};PYTHONPATH=path_list_prepend:${PROJECT_SOURCE_DIR}/script")

  # The plugins sit beside libMIOpen in the build tree, so a build that makes plugin targets
  # must also contain them here; --require-plugins turns a missing one into a failure rather
  # than a skipped check. The packaged entry below leaves it off: an installed test layout
  # may carry no plugin. ck_impl makes no targets when no GPU target has CK support.
  set(MIOPEN_WRAPPER_ABI_CHECK_PLUGIN_ARGS)
  if(MIOPEN_USE_COMPOSABLEKERNEL)
    get_property(MIOPEN_CK_PLUGIN_TARGETS DIRECTORY ${PROJECT_SOURCE_DIR}/src/ck_impl
      PROPERTY BUILDSYSTEM_TARGETS)
    if(MIOPEN_CK_PLUGIN_TARGETS)
      set(MIOPEN_WRAPPER_ABI_CHECK_PLUGIN_ARGS --require-plugins)
    endif()
  endif()

  miopen_add_wrapper_check(wrapper_abi_check
    GPU_LABELS ${MIOPEN_WRAPPER_GPU_LABELS}
    COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/script/check_wrapper_abi.py
      --lib-dir $<TARGET_FILE_DIR:MIOpen>
      ${MIOPEN_WRAPPER_ABI_CHECK_PLUGIN_ARGS}
      --baseline ${PROJECT_SOURCE_DIR}/test/public_abi/public_symbols.baseline
      --wrapper-only ${PROJECT_SOURCE_DIR}/test/public_abi/wrapper_only_symbols.txt
      --public-header ${PROJECT_SOURCE_DIR}/include/miopen/miopen.h
  )

  # Links against a bare -lMIOpen, like a pkg-config user or a configure-time probe,
  # and fails if the wrapper lacks a baseline symbol. SKIP_RETURN_CODE: the script
  # exits 77 where it cannot apply (Windows).
  miopen_add_wrapper_check(wrapper_bare_link_check
    GPU_LABELS ${MIOPEN_WRAPPER_GPU_LABELS}
    COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/script/check_bare_link.py
      --lib-dir $<TARGET_FILE_DIR:MIOpen>
      --baseline ${PROJECT_SOURCE_DIR}/test/public_abi/public_symbols.baseline
      --compiler ${CMAKE_CXX_COMPILER}
    PROPERTIES SKIP_RETURN_CODE 77
  )

  # A backend that hipDNN loads and then refuses. It has the real backend's file name, so it
  # gets its own directory. MODULE, not SHARED: on Windows a SHARED library's DLL ignores the
  # LIBRARY output and install directories and lands next to MIOpen.dll. hipDNN looks there
  # before anywhere but HIPDNN_BACKEND_LIBRARY_PATH, so every other test would load the fake.
  # On Windows a MODULE also gets an import library (and .exp) named hipdnn_backend. In a tree
  # shared with hipDNN it would replace the real backend's, so it goes in the DLL's directory.
  add_library(fake_hipdnn_backend MODULE forwarding_failure/fake_hipdnn_backend.cpp)
  set_target_properties(fake_hipdnn_backend PROPERTIES
    OUTPUT_NAME hipdnn_backend
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/fake_hipdnn_backend"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/fake_hipdnn_backend")
  add_dependencies(miopen-tests fake_hipdnn_backend)
  add_dependencies(miopen-check fake_hipdnn_backend)

  # A backend hipDNN accepts whose hipdnnDestroy calls miopenDestroy. MODULE, with its import
  # library in its own directory, for the same reasons as the fake above. It needs no install
  # RPATH: its one library dependency is MIOpen (hipdnn_frontend_dynamic is header-only), and
  # only the probe loads it, after MIOpen is already in the process. TheRock's RPATH pass
  # skips MODULE targets, so THEROCK_INSTALL_RPATH_ORIGIN would not be read here anyway.
  add_library(reentrant_hipdnn_backend MODULE forwarding_failure/reentrant_hipdnn_backend.cpp)
  target_link_libraries(reentrant_hipdnn_backend PRIVATE MIOpen hipdnn_frontend_dynamic)
  set_target_properties(reentrant_hipdnn_backend PROPERTIES
    OUTPUT_NAME hipdnn_backend
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/reentrant_hipdnn_backend"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/reentrant_hipdnn_backend")
  add_dependencies(miopen-tests reentrant_hipdnn_backend)
  add_dependencies(miopen-check reentrant_hipdnn_backend)

  add_executable(forwarding_failure_probe forwarding_failure/forwarding_failure_probe.cpp)
  target_link_libraries(forwarding_failure_probe PRIVATE MIOpen)
  # TheRock sets an executable's install RPATH as if it were in bin/. This one is a folder
  # deeper, so it would otherwise look in bin/lib.
  set_target_properties(forwarding_failure_probe PROPERTIES
    THEROCK_INSTALL_RPATH_ORIGIN "${CMAKE_INSTALL_BINDIR}/${MIOPEN_WRAPPER_TESTS_SUBDIR}")
  add_dependencies(miopen-tests forwarding_failure_probe)
  add_dependencies(miopen-check forwarding_failure_probe)

  miopen_add_wrapper_check(forwarding_failure_modes
    GPU_LABELS ${MIOPEN_WRAPPER_GPU_LABELS}
    COMMAND ${Python3_EXECUTABLE} -m unittest -v test_forwarding_failure_modes
    ENVIRONMENT
      "PYTHONDONTWRITEBYTECODE=1;MIOPEN_FAILURE_PROBE=$<TARGET_FILE:forwarding_failure_probe>;MIOPEN_FAKE_HIPDNN_BACKEND=${CMAKE_CURRENT_BINARY_DIR}/fake_hipdnn_backend;MIOPEN_REENTRANT_HIPDNN_BACKEND=${CMAKE_CURRENT_BINARY_DIR}/reentrant_hipdnn_backend"
    ENVIRONMENT_MODIFICATION
      "PYTHONPATH=path_list_prepend:${PROJECT_SOURCE_DIR}/script")

  # Tests of the dispatch macro's re-entry check. They need forwarding on from the first
  # call and skip otherwise. gtest exits 0 when every test skips, or when the filter matches
  # no test (a renamed fixture), so both fail the entry: a stray MIOPEN_DISABLE_HIPDNN_FOR
  # or a rename would otherwise leave an entry that checks nothing.
  if(MIOPEN_TEST_DISCRETE)
    set(MIOPEN_WRAPPER_ROUTING_TEST test_wrapper_routing)
  else()
    set(MIOPEN_WRAPPER_ROUTING_TEST miopen_wrapper_gtest)
  endif()
  miopen_add_wrapper_check(wrapper_reentry_macro
    GPU_LABELS ${MIOPEN_WRAPPER_GPU_LABELS}
    COMMAND $<TARGET_FILE:${MIOPEN_WRAPPER_ROUTING_TEST}> --gtest_filter=Quick/CPU_WrapperRoutingReentryMacro_NONE.*
    ENVIRONMENT "MIOPEN_HIPDNN_FORWARDING=1;GTEST_TOTAL_SHARDS=1;GTEST_SHARD_INDEX=0"
    ENVIRONMENT_MODIFICATION "MIOPEN_DISABLE_HIPDNN_FOR=unset:"
    PROPERTIES FAIL_REGULAR_EXPRESSION "\\[  SKIPPED \\]|Running 0 tests")
endif()

if( MIOPEN_TEST_DISCRETE )
  foreach(TEST ${TESTS})
    get_filename_component(BASE_NAME ${TEST} NAME_WE)
    add_gtest(test_${BASE_NAME} ${BASE_NAME}.cpp)
  endforeach()

else()
  foreach(TEST ${TESTS})
    get_filename_component(BASE_NAME ${TEST} NAME)
    list(APPEND TESTS_CPP ${BASE_NAME})
  endforeach()

  add_gtest(miopen_gtest "${TESTS_CPP}")
  # CK include dirs / utility linkage / compile definitions for miopen_gtest
  # are applied inside add_gtest() (shared with discrete test executables).

  add_custom_command(
    OUTPUT test_list
    COMMAND miopen_gtest --gtest_list_tests > test_list
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/check_names.py --list test_list
    DEPENDS miopen_gtest ${CMAKE_CURRENT_SOURCE_DIR}/check_names.py
    COMMENT "Checking test names"
    VERBATIM
  )

  add_custom_target(
    miopen_gtest_check
    DEPENDS test_list
    COMMENT "Checking gtest test names"
  )

  if(MIOPEN_ENABLE_HIPDNN_WRAPPER)
    miopen_configure_gtest_target(miopen_wrapper_gtest "${MIOPEN_WRAPPER_TESTS}")
    target_link_libraries(miopen_wrapper_gtest miopen_wrapper_gtest_common)

    add_custom_command(
      OUTPUT wrapper_test_list
      COMMAND miopen_wrapper_gtest --gtest_list_tests > wrapper_test_list
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_names.py --list wrapper_test_list
      DEPENDS miopen_wrapper_gtest ${CMAKE_CURRENT_SOURCE_DIR}/check_names.py
      COMMENT "Checking wrapper gtest test names"
      VERBATIM
    )

    add_custom_target(
      miopen_wrapper_gtest_check
      DEPENDS wrapper_test_list
      COMMENT "Checking wrapper gtest test names"
    )

    # Host/CPU unit tests compiled into miopen_wrapper_gtest (kept out of miopen_gtest).
    # Excludes CPU_WrapperRoutingReentryMacro_NONE, which wrapper_reentry_macro runs with
    # MIOPEN_HIPDNN_FORWARDING=1.
    miopen_add_wrapper_check(wrapper_unit_tests
      GPU_LABELS ${MIOPEN_WRAPPER_GPU_LABELS}
      COMMAND $<TARGET_FILE:miopen_wrapper_gtest>
        "--gtest_filter=Quick/CPU_*:-*WrapperRoutingReentryMacro*"
      ENVIRONMENT "MIOPEN_INVOKED_FROM_CTEST=1;GTEST_TOTAL_SHARDS=1;GTEST_SHARD_INDEX=0"
      PROPERTIES FAIL_REGULAR_EXPRESSION "\\[  SKIPPED \\]|Running 0 tests")
  endif()

  if( NOT ENABLE_ASAN_PACKAGING )
    install(TARGETS miopen_gtest
        PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE
        DESTINATION ${CMAKE_INSTALL_BINDIR}
        COMPONENT clients)
    if(MIOPEN_ENABLE_HIPDNN_WRAPPER)
      install(TARGETS miopen_wrapper_gtest
          PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE
          DESTINATION ${CMAKE_INSTALL_BINDIR}
          COMPONENT clients)
    endif()
    # GPU-free dbsync (StaticFDBSync) rocjitsu runner. Ships in the MIOpen dist so TheRock's
    # `miopen-dbsync` test component can invoke it from share/miopen/bin/ (pulled via the --miopen
    # artifact) and run dbsync GPU-free on a CPU runner. See the script header for the mechanism.
    install(FILES dbsync/run_dbsync_rocjitsu.py
        PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE
        DESTINATION ${DATA_INSTALL_DIR}/bin
        COMPONENT clients)
    # Golden-vector fixtures read by CPU_LgbmForest_NONE and CPU_LgbmPcfgForest_NONE through
    # GetSystemDbPath(). The installed tests look in <prefix>/share/miopen/db, next to the model
    # assets, and fail when a fixture is missing, so they ship with miopen_gtest.
    if(MIOPEN_ENABLE_AI_IMMED_MODE_FALLBACK)
      install(FILES
          ${PROJECT_SOURCE_DIR}/src/kernels/lgbm_rank_golden.json
          ${PROJECT_SOURCE_DIR}/src/kernels/lgbm_pcfg_golden.json
          DESTINATION ${DATABASE_INSTALL_DIR}
          COMPONENT clients)
    endif()
  endif()
endif()

message(STATUS "gtest env: MIOPEN_USER_DB_PATH=${CMAKE_CURRENT_BINARY_DIR}")
message(STATUS "gtest env: MIOPEN_TEST_COMPOSABLEKERNEL=${MIOPEN_TEST_COMPOSABLEKERNEL}")

# Create install-time test file for distribution
set(INSTALL_TEST_FILE "${CMAKE_CURRENT_BINARY_DIR}/install_CTestTestfile.cmake")
file(WRITE "${INSTALL_TEST_FILE}"
[=[
# This is a test file generated by MIOpen for install time.
# Tests are defined with relative paths to work in the installed location.
]=]
)

#Enable the test categories in test_categories.yaml
include(${ROCM_LIBRARIES_ROOT}/shared/ctest/TestCategories.cmake)
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_categories.yaml")
        message(STATUS "YAML-based test categorization")
        apply_test_category_labels(miopen_gtest "${CMAKE_CURRENT_SOURCE_DIR}/test_categories.yaml" "${KERNELS_BINARY_DIR}" "${INSTALL_TEST_FILE}")
else()
        message(STATUS "No test categorization (YAML missing)")
endif()

# Dedicated installed test list for TheRock's miopen-wrapper job (bin/MIOpenWrapper/).
# Populated from wrapper_test_categories.yaml (4-tier forwarding parity against
# miopen_wrapper_gtest) plus the 5 fast wrapper checks. No MIOPEN_NO_GPU condition for the
# install file: packages are often built without a GPU and tested elsewhere.
if(MIOPEN_ENABLE_HIPDNN_WRAPPER AND NOT MIOPEN_TEST_DISCRETE)
  set(INSTALL_WRAPPER_TEST_FILE "${CMAKE_CURRENT_BINARY_DIR}/install_wrapper_CTestTestfile.cmake")
  file(WRITE "${INSTALL_WRAPPER_TEST_FILE}"
[=[
# This is a test file generated by MIOpen for install time (hipDNN wrapper tests).
# Tests are defined with relative paths to work in the installed location.
]=]
  )

  set(MIOPEN_WRAPPER_PARITY_BUILD_ARGS
    "${PROJECT_SOURCE_DIR}/script/run_forwarding_parity.py"
    "--gtest" "$<TARGET_FILE:miopen_wrapper_gtest>"
    "--output-dir" "${PROJECT_BINARY_DIR}/test_results"
    "--lib-dir" "$<TARGET_FILE_DIR:MIOpen>"
    "--known-divergences" "${CMAKE_CURRENT_SOURCE_DIR}/known_forwarding_divergences.txt"
  )
  set(MIOPEN_WRAPPER_PARITY_INSTALL_ARGS
    "../${MIOPEN_WRAPPER_TESTS_SUBDIR}/run_forwarding_parity.py"
    "--gtest" "../miopen_wrapper_gtest${CMAKE_EXECUTABLE_SUFFIX}"
  )

  if(NOT MIOPEN_NO_GPU)
    apply_test_category_labels(
      Python3::Interpreter
      "${MIOPEN_WRAPPER_TEST_CATEGORIES_YAML}"
      "${KERNELS_BINARY_DIR}"
      INSTALL_TEST_FILE "${INSTALL_WRAPPER_TEST_FILE}"
      TEST_NAME_PREFIX "miopen_wrapper_gtest_forwarding_parity"
      INSTALL_EXECUTABLE "${MIOPEN_INSTALLED_TEST_PYTHON}"
      COMMAND_ARGS ${MIOPEN_WRAPPER_PARITY_BUILD_ARGS}
      INSTALL_COMMAND_ARGS ${MIOPEN_WRAPPER_PARITY_INSTALL_ARGS}
      ENVIRONMENT "MIOPEN_INVOKED_FROM_CTEST=1"
    )
    # Build-tree-only non-_suite parity entry so `miopen-check` (which excludes `.*_suite`)
    # still exercises forwarding parity and honors MIOPEN_FORWARDING_PARITY_FILTER/TIMEOUT.
    # Unlabelled so `ctest -L <tier>` and `ctest -L forwarding_parity` select only the
    # tiered `*_suite` entry.
    miopen_forwarding_parity_entry(BUILD miopen_wrapper_gtest
      "miopen_wrapper_gtest_forwarding_parity" "")
  else()
    # Build machine has no GPU, so register no GPU parity entries in the build tree, but
    # still generate the packaged bin/MIOpenWrapper/CTestTestfile.cmake for GPU test runners.
    execute_process(
      COMMAND ${Python3_EXECUTABLE} "${MIOPEN_TEST_CATEGORIES_PARSER}"
        --test-name-prefix miopen_wrapper_gtest_forwarding_parity
        --install-executable "${MIOPEN_INSTALLED_TEST_PYTHON}"
        --install-command-arg=../${MIOPEN_WRAPPER_TESTS_SUBDIR}/run_forwarding_parity.py
        --install-command-arg=--gtest
        --install-command-arg=../miopen_wrapper_gtest${CMAKE_EXECUTABLE_SUFFIX}
        --environment MIOPEN_INVOKED_FROM_CTEST=1
        "${MIOPEN_WRAPPER_TEST_CATEGORIES_YAML}"
        Python3::Interpreter
        "${KERNELS_BINARY_DIR}"
        "${INSTALL_WRAPPER_TEST_FILE}"
      OUTPUT_QUIET
      ERROR_VARIABLE MIOPEN_WRAPPER_CAT_PARSE_ERROR
      RESULT_VARIABLE MIOPEN_WRAPPER_CAT_PARSE_RESULT
    )
    if(NOT MIOPEN_WRAPPER_CAT_PARSE_RESULT EQUAL 0)
      message(FATAL_ERROR
        "Failed to parse ${MIOPEN_WRAPPER_TEST_CATEGORIES_YAML}: ${MIOPEN_WRAPPER_CAT_PARSE_ERROR}")
    endif()
    unset(MIOPEN_WRAPPER_CAT_PARSE_ERROR)
    unset(MIOPEN_WRAPPER_CAT_PARSE_RESULT)
  endif()

  # For any ex_gpu_<arch> declared in wrapper_test_categories.yaml that only targets a
  # subset of tiers (e.g. standard only), emit fallback per-arch parity entries for the
  # unaffected tiers so TheRock's `-L ^<tier>$ -L ^ex_gpu_<arch>$` always runs parity
  # alongside the five fast checks.
  if(MIOPEN_WRAPPER_GPU_LABELS)
    set(_wrapper_fallback_args
      --emit-fallbacks
      --prefix miopen_wrapper_gtest_forwarding_parity
      --labels "${MIOPEN_WRAPPER_GPU_LABELS}"
      --install-file "${INSTALL_WRAPPER_TEST_FILE}"
    )
    if(NOT MIOPEN_NO_GPU)
      set(_wrapper_fallback_cmake "${CMAKE_CURRENT_BINARY_DIR}/wrapper_parity_fallbacks.cmake")
      list(APPEND _wrapper_fallback_args
        --build-in "${CMAKE_CURRENT_BINARY_DIR}/test_categories.cmake"
        --build-out "${_wrapper_fallback_cmake}"
      )
    endif()
    execute_process(
      COMMAND ${Python3_EXECUTABLE}
        "${CMAKE_CURRENT_SOURCE_DIR}/forwarding_parity_gpu_labels.py"
        ${_wrapper_fallback_args}
      ERROR_VARIABLE _wrapper_fallback_error
      RESULT_VARIABLE _wrapper_fallback_result
    )
    if(NOT _wrapper_fallback_result EQUAL 0)
      message(FATAL_ERROR
        "Failed to emit wrapper parity fallbacks: ${_wrapper_fallback_error}")
    endif()
    if(NOT MIOPEN_NO_GPU)
      include("${_wrapper_fallback_cmake}")
    endif()
    unset(_wrapper_fallback_args)
    unset(_wrapper_fallback_cmake)
    unset(_wrapper_fallback_error)
    unset(_wrapper_fallback_result)
  endif()

  # Mark every generated parity suite RUN_SERIAL (exclusive GPU access) and SKIP_RETURN_CODE 77
  # (clean skip on an excess or all-skipped shard when sharded). Attach `forwarding_parity`
  # only to the bare full suite (not YAML full.labels) so future `exclude_gpu` suites cannot
  # inherit it and `ctest -L forwarding_parity` always replays the full surface once.
  file(READ "${INSTALL_WRAPPER_TEST_FILE}" _wrapper_install_ctest_text)
  string(REGEX MATCHALL "add_test\\(miopen_wrapper_gtest_forwarding_parity_[^ \r\n]+"
    _wrapper_parity_matches "${_wrapper_install_ctest_text}")
  foreach(_match IN LISTS _wrapper_parity_matches)
    string(REGEX REPLACE "^add_test\\(" "" _parity_test_name "${_match}")
    if(NOT MIOPEN_NO_GPU)
      set_tests_properties(${_parity_test_name} PROPERTIES RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
    endif()
    file(APPEND "${INSTALL_WRAPPER_TEST_FILE}"
      "set_tests_properties(${_parity_test_name} PROPERTIES RUN_SERIAL TRUE SKIP_RETURN_CODE 77)\n\n")
  endforeach()
  if(NOT MIOPEN_NO_GPU)
    set_tests_properties(miopen_wrapper_gtest_forwarding_parity_full_suite PROPERTIES
      LABELS "full;weekly;all;wrapper;forwarding_parity")
  endif()
  file(APPEND "${INSTALL_WRAPPER_TEST_FILE}"
    "set_tests_properties(miopen_wrapper_gtest_forwarding_parity_full_suite PROPERTIES LABELS \"full;weekly;all;wrapper;forwarding_parity\")\n\n")
  unset(_wrapper_install_ctest_text)
  unset(_wrapper_parity_matches)
  unset(_match)
  unset(_parity_test_name)

  # Append the 5 fast wrapper checks to bin/MIOpenWrapper/CTestTestfile.cmake.
  miopen_append_installed_wrapper_check(
    "${INSTALL_WRAPPER_TEST_FILE}" "${MIOPEN_WRAPPER_GPU_LABELS}"
    "${MIOPEN_WRAPPER_CHECK_TIER_LABELS}"
    wrapper_unit_tests
    "\"--gtest_filter=Quick/CPU_*:-*WrapperRoutingReentryMacro*\""
    " ENVIRONMENT \"MIOPEN_INVOKED_FROM_CTEST=1;GTEST_TOTAL_SHARDS=1;GTEST_SHARD_INDEX=0\" FAIL_REGULAR_EXPRESSION \"\\\\[  SKIPPED \\\\]|Running 0 tests\""
    "../miopen_wrapper_gtest${CMAKE_EXECUTABLE_SUFFIX}")
  miopen_append_installed_wrapper_check(
    "${INSTALL_WRAPPER_TEST_FILE}" "${MIOPEN_WRAPPER_GPU_LABELS}"
    "${MIOPEN_WRAPPER_CHECK_TIER_LABELS}"
    wrapper_abi_check
    "\"../${MIOPEN_WRAPPER_TESTS_SUBDIR}/check_wrapper_abi.py\" \"--baseline\" \"../${MIOPEN_WRAPPER_TESTS_SUBDIR}/public_symbols.baseline\" \"--wrapper-only\" \"../${MIOPEN_WRAPPER_TESTS_SUBDIR}/wrapper_only_symbols.txt\""
    "")
  miopen_append_installed_wrapper_check(
    "${INSTALL_WRAPPER_TEST_FILE}" "${MIOPEN_WRAPPER_GPU_LABELS}"
    "${MIOPEN_WRAPPER_CHECK_TIER_LABELS}"
    wrapper_bare_link_check
    "\"../${MIOPEN_WRAPPER_TESTS_SUBDIR}/check_bare_link.py\" \"--baseline\" \"../${MIOPEN_WRAPPER_TESTS_SUBDIR}/public_symbols.baseline\""
    " SKIP_RETURN_CODE 77")
  miopen_append_installed_wrapper_check(
    "${INSTALL_WRAPPER_TEST_FILE}" "${MIOPEN_WRAPPER_GPU_LABELS}"
    "${MIOPEN_WRAPPER_CHECK_TIER_LABELS}"
    forwarding_failure_modes
    "\"../${MIOPEN_WRAPPER_TESTS_SUBDIR}/test_forwarding_failure_modes.py\" \"-v\""
    " ENVIRONMENT \"PYTHONDONTWRITEBYTECODE=1;MIOPEN_FAILURE_PROBE=../${MIOPEN_WRAPPER_TESTS_SUBDIR}/forwarding_failure_probe${CMAKE_EXECUTABLE_SUFFIX};MIOPEN_FAKE_HIPDNN_BACKEND=../${MIOPEN_WRAPPER_TESTS_SUBDIR}/fake_hipdnn_backend;MIOPEN_REENTRANT_HIPDNN_BACKEND=../${MIOPEN_WRAPPER_TESTS_SUBDIR}/reentrant_hipdnn_backend\"")
  miopen_append_installed_wrapper_check(
    "${INSTALL_WRAPPER_TEST_FILE}" "${MIOPEN_WRAPPER_GPU_LABELS}"
    "${MIOPEN_WRAPPER_CHECK_TIER_LABELS}"
    wrapper_reentry_macro
    "\"--gtest_filter=Quick/CPU_WrapperRoutingReentryMacro_NONE.*\""
    " ENVIRONMENT \"MIOPEN_HIPDNN_FORWARDING=1;GTEST_TOTAL_SHARDS=1;GTEST_SHARD_INDEX=0\" ENVIRONMENT_MODIFICATION \"MIOPEN_DISABLE_HIPDNN_FOR=unset:\" FAIL_REGULAR_EXPRESSION \"\\\\[  SKIPPED \\\\]|Running 0 tests\""
    "../miopen_wrapper_gtest${CMAKE_EXECUTABLE_SUFFIX}")
endif()

# Temporary blackout-free rollout bridge: keep legacy wrapper entries in
# bin/MIOpen/CTestTestfile.cmake pointing at ../miopen_wrapper_gtest until TheRock's
# miopen-wrapper job is live, then remove this block and ForwardingParityGpuLabels.cmake
# in the cleanup PR.
if(MIOPEN_ENABLE_HIPDNN_WRAPPER AND NOT MIOPEN_TEST_DISCRETE)
  miopen_legacy_forwarding_parity_entries(miopen_wrapper_gtest miopen_gtest)
  miopen_append_installed_wrapper_check(
    "${INSTALL_TEST_FILE}" "${MIOPEN_FORWARDING_PARITY_GPU_LABELS}"
    "${MIOPEN_FORWARDING_PARITY_TIER_LABELS}"
    wrapper_unit_tests
    "\"--gtest_filter=Quick/CPU_*:-*WrapperRoutingReentryMacro*\""
    " ENVIRONMENT \"MIOPEN_INVOKED_FROM_CTEST=1;GTEST_TOTAL_SHARDS=1;GTEST_SHARD_INDEX=0\" FAIL_REGULAR_EXPRESSION \"\\\\[  SKIPPED \\\\]|Running 0 tests\""
    "../miopen_wrapper_gtest${CMAKE_EXECUTABLE_SUFFIX}")
endif()

if(MIOPEN_ENABLE_HIPDNN_WRAPPER)
  miopen_append_installed_wrapper_check(
    "${INSTALL_TEST_FILE}" "${MIOPEN_FORWARDING_PARITY_GPU_LABELS}"
    "${MIOPEN_FORWARDING_PARITY_TIER_LABELS}"
    wrapper_abi_check
    "\"../${MIOPEN_WRAPPER_TESTS_SUBDIR}/check_wrapper_abi.py\" \"--baseline\" \"../${MIOPEN_WRAPPER_TESTS_SUBDIR}/public_symbols.baseline\" \"--wrapper-only\" \"../${MIOPEN_WRAPPER_TESTS_SUBDIR}/wrapper_only_symbols.txt\""
    "")
  # No --compiler: the package has none to name, so the script looks for one and skips
  # (exit 77) where there is none.
  miopen_append_installed_wrapper_check(
    "${INSTALL_TEST_FILE}" "${MIOPEN_FORWARDING_PARITY_GPU_LABELS}"
    "${MIOPEN_FORWARDING_PARITY_TIER_LABELS}"
    wrapper_bare_link_check
    "\"../${MIOPEN_WRAPPER_TESTS_SUBDIR}/check_bare_link.py\" \"--baseline\" \"../${MIOPEN_WRAPPER_TESTS_SUBDIR}/public_symbols.baseline\""
    " SKIP_RETURN_CODE 77")
endif()

if(MIOPEN_ENABLE_HIPDNN_WRAPPER AND NOT MIOPEN_TEST_DISCRETE)
  miopen_append_installed_wrapper_check(
    "${INSTALL_TEST_FILE}" "${MIOPEN_FORWARDING_PARITY_GPU_LABELS}"
    "${MIOPEN_FORWARDING_PARITY_TIER_LABELS}"
    forwarding_failure_modes
    "\"../${MIOPEN_WRAPPER_TESTS_SUBDIR}/test_forwarding_failure_modes.py\" \"-v\""
    " ENVIRONMENT \"PYTHONDONTWRITEBYTECODE=1;MIOPEN_FAILURE_PROBE=../${MIOPEN_WRAPPER_TESTS_SUBDIR}/forwarding_failure_probe${CMAKE_EXECUTABLE_SUFFIX};MIOPEN_FAKE_HIPDNN_BACKEND=../${MIOPEN_WRAPPER_TESTS_SUBDIR}/fake_hipdnn_backend;MIOPEN_REENTRANT_HIPDNN_BACKEND=../${MIOPEN_WRAPPER_TESTS_SUBDIR}/reentrant_hipdnn_backend\"")
  miopen_append_installed_wrapper_check(
    "${INSTALL_TEST_FILE}" "${MIOPEN_FORWARDING_PARITY_GPU_LABELS}"
    "${MIOPEN_FORWARDING_PARITY_TIER_LABELS}"
    wrapper_reentry_macro
    "\"--gtest_filter=Quick/CPU_WrapperRoutingReentryMacro_NONE.*\""
    " ENVIRONMENT \"MIOPEN_HIPDNN_FORWARDING=1;GTEST_TOTAL_SHARDS=1;GTEST_SHARD_INDEX=0\" ENVIRONMENT_MODIFICATION \"MIOPEN_DISABLE_HIPDNN_FOR=unset:\" FAIL_REGULAR_EXPRESSION \"\\\\[  SKIPPED \\\\]|Running 0 tests\""
    "../miopen_wrapper_gtest${CMAKE_EXECUTABLE_SUFFIX}")
endif()

# Install CTestTestfile.cmake to bin/MIOpen/ subdirectory (and bin/MIOpenWrapper/ when the
# wrapper is on) for TheRock distribution.
if( NOT ENABLE_ASAN_PACKAGING )
  install(
      FILES "${INSTALL_TEST_FILE}"
      DESTINATION "${CMAKE_INSTALL_BINDIR}/${PROJECT_NAME}"
      COMPONENT tests
      RENAME "CTestTestfile.cmake"
  )
  if(MIOPEN_ENABLE_HIPDNN_WRAPPER AND NOT MIOPEN_TEST_DISCRETE)
    install(
        FILES "${INSTALL_WRAPPER_TEST_FILE}"
        DESTINATION "${CMAKE_INSTALL_BINDIR}/MIOpenWrapper"
        COMPONENT tests
        RENAME "CTestTestfile.cmake"
    )
  endif()

  # NOT MIOPEN_TEST_DISCRETE is for the parity scripts; a discrete build installs nothing
  # from this directory anyway, so it does not take the ABI check's files away.
  if(MIOPEN_ENABLE_HIPDNN_WRAPPER AND NOT MIOPEN_TEST_DISCRETE)
    set(MIOPEN_WRAPPER_TESTS_INSTALL_DIR "${CMAKE_INSTALL_BINDIR}/${MIOPEN_WRAPPER_TESTS_SUBDIR}")
    install(
        PROGRAMS
          "${PROJECT_SOURCE_DIR}/script/check_wrapper_abi.py"
          "${PROJECT_SOURCE_DIR}/script/check_bare_link.py"
          "${PROJECT_SOURCE_DIR}/script/check_public_abi.py"
          "${PROJECT_SOURCE_DIR}/script/miopen_wrapper_libs.py"
          "${PROJECT_SOURCE_DIR}/script/run_forwarding_parity.py"
          "${PROJECT_SOURCE_DIR}/script/compare_forwarding_runs.py"
          "${PROJECT_SOURCE_DIR}/script/test_forwarding_failure_modes.py"
        DESTINATION ${MIOPEN_WRAPPER_TESTS_INSTALL_DIR}
        COMPONENT tests
    )
    install(
        FILES
          "${PROJECT_SOURCE_DIR}/test/public_abi/public_symbols.baseline"
          "${PROJECT_SOURCE_DIR}/test/public_abi/wrapper_only_symbols.txt"
          "${CMAKE_CURRENT_SOURCE_DIR}/known_forwarding_divergences.txt"
        DESTINATION ${MIOPEN_WRAPPER_TESTS_INSTALL_DIR}
        COMPONENT tests
    )
    install(TARGETS forwarding_failure_probe
        DESTINATION ${MIOPEN_WRAPPER_TESTS_INSTALL_DIR}
        COMPONENT tests
    )
    install(TARGETS fake_hipdnn_backend
        LIBRARY DESTINATION ${MIOPEN_WRAPPER_TESTS_INSTALL_DIR}/fake_hipdnn_backend
        COMPONENT tests
    )
    install(TARGETS reentrant_hipdnn_backend
        LIBRARY DESTINATION ${MIOPEN_WRAPPER_TESTS_INSTALL_DIR}/reentrant_hipdnn_backend
        COMPONENT tests
    )
  endif()
endif()
