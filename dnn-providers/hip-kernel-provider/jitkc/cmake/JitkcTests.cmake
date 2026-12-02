# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
# CTest registration for jitkc (included from the top-level CMakeLists.txt). Labels:
#   nogpu   runs on a GPU-less box (CPU only): the gate is `ctest -L nogpu`
#   gpu     needs a HIP device; wrapped in `flock /tmp/jitkc-gpu.lock` (RESOURCE_LOCK gpu as well); without
#           flock(1) (Windows) in tools/gpu_lock.py on JITKC_GPU_LOCK (default <TEMP>/jitkc-gpu.lock)
#   slow    > ~30 s; `ctest -L nogpu -LE slow` is the quick loop
#   worker  the compile-worker suite (tests/worker)
#   kb      KB drift checks (also `ninja jitkc_check_kb`)
# Every test here uses jitkc's own test kernels (tests/kernels) and passes with no kernel tree present. A
# kernel tree registers its own tests.
# jitkc_gpu_test, jitkc_linux_only_test and jitkc_add_kernel_tests come from cmake/JitkcTesting.cmake.
# Run: ctest --test-dir BUILD -L nogpu --output-on-failure   (kb/policy/testing.md); GPU: -L '^gpu$'
# (-L is a regex: plain `gpu` also matches `nogpu`)
# Windows: every test is registered. The few that need Linux (jitkc_linux_only_test below) report
# "skipped: Linux-only (<reason>)" and count as skipped, not failed.
enable_testing()

set(_B ${CMAKE_CURRENT_SOURCE_DIR})
set(_K ${_B}/tests/kernels)

# ---- nogpu ------------------------------------------------------------------------------------------
if(Python3_FOUND)
  set(_py ${Python3_EXECUTABLE})
  add_test(NAME jitkc_check_kb COMMAND ${_py} ${_B}/kb/tools/check_kb.py)
  set_tests_properties(jitkc_check_kb PROPERTIES LABELS "nogpu;kb" TIMEOUT 120)

  add_test(NAME jitkc_check_diagnostics COMMAND ${_py} ${_B}/tests/diagnostics/check_diagnostics.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_check_diagnostics PROPERTIES LABELS "nogpu" TIMEOUT 600)

  add_test(NAME jitkc_check_descriptor COMMAND ${_py} ${_B}/tests/diagnostics/check_descriptor.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_check_descriptor PROPERTIES LABELS "nogpu" TIMEOUT 300)

  # The fuzz harness isolates each input in a child under RLIMIT_AS and reads its pipes with select().
  set(_fuzz_why "fuzz.py's harness: RLIMIT_AS memory cap and select() on pipes")
  jitkc_linux_only_test(jitkc_robust_regressions "${_fuzz_why}" ${_py} ${_B}/tests/robust/fuzz.py ${CMAKE_BINARY_DIR} --regressions)
  set_tests_properties(jitkc_robust_regressions PROPERTIES LABELS "nogpu;slow" TIMEOUT 1800)
  jitkc_linux_only_test(jitkc_intrinsic_matrix "${_fuzz_why}" ${_py} ${_B}/tests/robust/fuzz.py ${CMAKE_BINARY_DIR} --intrinsic-matrix)
  set_tests_properties(jitkc_intrinsic_matrix PROPERTIES LABELS "nogpu" TIMEOUT 600)
  # LLVM options never outlive the compile that set them; comgr's environment is pinned in the worker.
  add_test(NAME jitkc_llvm_option_isolation COMMAND ${_py} ${_B}/tests/robust/llvm_options.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_llvm_option_isolation PROPERTIES LABELS "nogpu;worker" TIMEOUT 900)
  add_test(NAME jitkc_comgr_environment COMMAND ${_py} ${_B}/tests/robust/comgr_env.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_comgr_environment PROPERTIES LABELS "nogpu;worker" TIMEOUT 900)
  add_test(NAME jitkc_determinism COMMAND ${_py} ${_B}/tests/robust/determinism.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_determinism PROPERTIES LABELS "nogpu;slow" TIMEOUT 3600)

  # The boundary rules of docs/design.md section 3, with no allowed violations.
  add_test(NAME jitkc_check_boundaries COMMAND ${_py} ${_B}/tools/check_boundaries.py ${_B})
  set_tests_properties(jitkc_check_boundaries PROPERTIES LABELS "nogpu" TIMEOUT 300)

  add_test(NAME jitkc_resource_budgets COMMAND ${_py} ${_B}/tools/golden.py check ${CMAKE_BINARY_DIR} ${_K})
  set_tests_properties(jitkc_resource_budgets PROPERTIES LABELS "nogpu" TIMEOUT 900)

  add_test(NAME jitkc_run_unit COMMAND ${_py} ${_B}/tests/run/test_jitkc_run.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_run_unit PROPERTIES LABELS "nogpu" TIMEOUT 600)
  add_test(NAME jitkc_check_mm COMMAND ${_py} ${_B}/tests/mm/check_mm.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_check_mm PROPERTIES LABELS "nogpu" TIMEOUT 600)
  # Language features std builds on: stable LDS names, device functions, schedule regions, notes, hooks, std pin / import /
  # embedded std, jitkc key / bir.
  add_test(NAME jitkc_check_lang COMMAND ${_py} ${_B}/tests/lang/check_lang.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_check_lang PROPERTIES LABELS "nogpu" TIMEOUT 600)
  add_test(NAME jitkc_lds COMMAND ${_py} ${_B}/kb/tools/jitkc_lds.py --self-test)
  set_tests_properties(jitkc_lds PROPERTIES LABELS "nogpu" TIMEOUT 120)
  # The client library and the public header use no extension MSVC rejects (scan; the proof is a Windows build).
  add_test(NAME jitkc_client_portable COMMAND ${_py} ${_B}/tests/portability/check_client_portable.py)
  set_tests_properties(jitkc_client_portable PROPERTIES LABELS "nogpu" TIMEOUT 60)
  # JITKC_TARGETS (cmake/Jitkc.cmake, what hosts intersect their arch lists with) equals the target table.
  string(REPLACE ";" "," _jitkc_targets_csv "${JITKC_TARGETS}")
  add_test(NAME jitkc_targets_sync COMMAND ${_py} ${_B}/tests/unit/check_targets_sync.py
                                           ${_B}/src/desc/descriptor.cpp ${_jitkc_targets_csv})
  set_tests_properties(jitkc_targets_sync PROPERTIES LABELS "nogpu" TIMEOUT 60)
endif()

if(Python3_FOUND)
  # Linux: readelf / ldd / nm. Windows: llvm-readobj (imports and exports of jitkc.dll).
  set(_readobj)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_program(JITKC_LLVM_READOBJ llvm-readobj HINTS ${ROCM_PATH}/lib/llvm/bin ${ROCM_PATH}/llvm/bin)
    if(JITKC_LLVM_READOBJ)
      set(_readobj --readobj ${JITKC_LLVM_READOBJ})
    endif()
  endif()
  add_test(NAME jitkc_client_no_llvm COMMAND ${Python3_EXECUTABLE} ${_B}/tests/worker/check_no_llvm.py $<TARGET_FILE:jitkc> ${_readobj})
  set_tests_properties(jitkc_client_no_llvm PROPERTIES LABELS "nogpu;worker" TIMEOUT 60)
  # jitkc-worker and jitkc: the LLVM C API (shared) and comgr only; no LLD, no LLVM C++ symbol.
  add_test(NAME jitkc_worker_linkage COMMAND ${Python3_EXECUTABLE} ${_B}/tests/worker/check_no_llvm.py --compiler
                                           $<TARGET_FILE:jitkc-worker> $<TARGET_FILE:jitkc_cli> ${_readobj})
  set_tests_properties(jitkc_worker_linkage PROPERTIES LABELS "nogpu;worker" TIMEOUT 60)
  # The launch API without a GPU runtime: compiles never load HIP; jitkcLaunch reports a missing runtime.
  add_test(NAME jitkc_launch_no_hip COMMAND ${Python3_EXECUTABLE} ${_B}/tests/launch/check_launch_cpu.py $<TARGET_FILE:jitkc> ${_K})
  set_tests_properties(jitkc_launch_no_hip PROPERTIES LABELS "nogpu" TIMEOUT 300)
endif()

# Installed jitkc / jitkc-worker carry a RUNPATH and compile with no LD_LIBRARY_PATH.
jitkc_linux_only_test(jitkc_install_runpath "ELF RUNPATH and LD_LIBRARY_PATH; Windows loads DLLs from the executable's directory"
                    bash ${_B}/tests/worker/check_install.sh ${CMAKE_BINARY_DIR} ${_K} ${CMAKE_BINARY_DIR}/ctest-install)
set_tests_properties(jitkc_install_runpath PROPERTIES LABELS "nogpu;worker" TIMEOUT 300)

if(JITKC_BUILD_TESTS)
  # Checked int64 arithmetic and f32 -> f16 (src/core/portable_math.h) against the GCC/Clang extensions they replace.
  add_executable(jitkc_test_portable_math ${_B}/tests/unit/test_portable_math.cpp)
  target_include_directories(jitkc_test_portable_math PRIVATE ${_B}/src)
  add_test(NAME jitkc_portable_math COMMAND jitkc_test_portable_math)
  set_tests_properties(jitkc_portable_math PROPERTIES LABELS "nogpu" TIMEOUT 120)

  # jkl, the kernel language interpreter (src/jkl, kb/language/jkl.md):
  #   jitkc_jkl_unit          memory accounting and cap, close with cycles, budgets, limits, iteration order, threads
  #   jitkc_jkl_semantics     tests/jkl/cases against the outputs Lua 5.4.7 gave (tests/jkl/cases/semantics.expected)
  #   jitkc_jkl_differential  (while the vendored Lua is in the tree) every kernel and std path of the tree and the
  #                           cases, through tests/jkl/mock_front.cpp built against jkl and against Lua
  add_executable(jitkc_test_jkl ${_B}/tests/jkl/test_jkl.cpp)
  target_link_libraries(jitkc_test_jkl PRIVATE jitkc_jkl Threads::Threads)
  add_test(NAME jitkc_jkl_unit COMMAND jitkc_test_jkl)
  set_tests_properties(jitkc_jkl_unit PROPERTIES LABELS "nogpu" TIMEOUT 300)
  add_executable(jitkc_jkl_mock_front ${_B}/tests/jkl/mock_front.cpp)
  target_link_libraries(jitkc_jkl_mock_front PRIVATE jitkc_jkl)
  if(Python3_FOUND)
    add_test(NAME jitkc_jkl_semantics
             COMMAND ${Python3_EXECUTABLE} ${_B}/tests/jkl/differential.py $<TARGET_FILE:jitkc_jkl_mock_front>
                     --expected ${_B}/tests/jkl/cases/semantics.expected -j 4)
    set_tests_properties(jitkc_jkl_semantics PROPERTIES LABELS "nogpu" TIMEOUT 600)
    if(EXISTS ${JITKC_LUA_SOURCE_DIR}/lapi.c)
      file(GLOB _jitkc_oracle_c ${JITKC_LUA_SOURCE_DIR}/*.c)
      list(FILTER _jitkc_oracle_c EXCLUDE REGEX ".*/(lua|luac|onelua|ltests)\\.c$")
      set_source_files_properties(${_jitkc_oracle_c} PROPERTIES LANGUAGE CXX)
      add_executable(jitkc_jkl_mock_oracle ${_B}/tests/jkl/mock_front.cpp ${_jitkc_oracle_c})
      target_include_directories(jitkc_jkl_mock_oracle SYSTEM PRIVATE ${JITKC_LUA_SOURCE_DIR})
      target_compile_definitions(jitkc_jkl_mock_oracle PRIVATE JKL_MOCK_ORACLE=1)
      set_target_properties(jitkc_jkl_mock_oracle PROPERTIES CXX_CLANG_TIDY "")
      add_test(NAME jitkc_jkl_differential
               COMMAND ${Python3_EXECUTABLE} ${_B}/tests/jkl/differential.py $<TARGET_FILE:jitkc_jkl_mock_front>
                       $<TARGET_FILE:jitkc_jkl_mock_oracle> -j 8)
      set_tests_properties(jitkc_jkl_differential PROPERTIES LABELS "nogpu;slow" TIMEOUT 3600)
    endif()
  endif()
  if(Python3_FOUND)
    # Needs Ninja: this build's when it uses Ninja, else ninja on PATH.
    set(_ninja)
    if(CMAKE_GENERATOR MATCHES "Ninja")
      set(_ninja --ninja ${CMAKE_MAKE_PROGRAM})
    endif()
    add_test(NAME jitkc_cmake_aot COMMAND ${Python3_EXECUTABLE} ${_B}/tests/cmake_aot/run.py $<TARGET_FILE:jitkc_cli>
                                        ${CMAKE_BINARY_DIR}/ctest-cmake-aot ${_ninja})
    set_tests_properties(jitkc_cmake_aot PROPERTIES LABELS "nogpu;slow" TIMEOUT 1800)
  endif()
  foreach(m faults gating unavailable fds junk cache shared hostdeath equivalence concurrency)
    add_test(NAME jitkc_worker_${m} COMMAND jitkc_test_worker ${m} ${_K})
    set_tests_properties(jitkc_worker_${m} PROPERTIES LABELS "nogpu;worker" TIMEOUT 900)
  endforeach()
  jitkc_linux_only_test(jitkc_worker_env "reads the worker's /proc/<pid>/environ" jitkc_test_worker env ${_K})
  set_tests_properties(jitkc_worker_env PROPERTIES LABELS "nogpu;worker" TIMEOUT 900)
endif()

# ---- gpu --------------------------------------------------------------------------------------------
if(JITKC_BUILD_TESTS AND JITKC_HIP_LIB)
  # Compiler and C API GPU tests: every tests/test_<name>.cpp (jitkc_add_kernel_tests), run on the test kernels.
  jitkc_add_kernel_tests(DIR ${_B}/tests ROOT ${_B} ARG_DIR ${_K})
  if(Python3_FOUND)
    # jitkc-tools run on the test kernels (takes the GPU lock itself, after validation and compile)
    add_test(NAME jitkc_run_gpu COMMAND ${Python3_EXECUTABLE} ${_B}/tests/run/test_jitkc_run.py ${CMAKE_BINARY_DIR} --gpu ${JITKC_TEST_TARGET})
    set_tests_properties(jitkc_run_gpu PROPERTIES LABELS "gpu" RESOURCE_LOCK gpu TIMEOUT 1200)
  endif()
endif()

# ---- jitkc_check_kb target ------------------------------------------------------------------------------
if(Python3_FOUND)
  add_custom_target(jitkc_check_kb COMMAND Python3::Interpreter ${_B}/kb/tools/check_kb.py WORKING_DIRECTORY ${_B}
                    COMMENT "Checking the knowledge base against the source" USES_TERMINAL)
endif()

# Windows: Python reads every text file as UTF-8 (kernels, descriptors, KB pages), as on Linux; the default there is
# the ANSI code page.
if(WIN32)
  get_property(_jitkc_tests DIRECTORY PROPERTY TESTS)
  if(_jitkc_tests)
    set_property(TEST ${_jitkc_tests} APPEND PROPERTY ENVIRONMENT "PYTHONUTF8=1")
  endif()
endif()
