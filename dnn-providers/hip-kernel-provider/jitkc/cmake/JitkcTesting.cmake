# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
# Test registration for jitkc and for any kernel tree built against it (part of the jitkc CMake
# package: find_package(jitkc) includes it; jitkc's own build includes it too).
#
#   jitkc_gpu_test(<name> <command> [args...])
#       a ctest test labelled gpu, run under the machine-wide GPU lock (flock(1) on JITKC_GPU_LOCK; without
#       flock, tools/gpu_lock.py takes the same lock) with RESOURCE_LOCK gpu; exit code 77 reports it skipped (a test
#       that does not apply to the target, e.g. jitkc_test::requireWmmaLayout in tests/common/test_util.h)
#   jitkc_gpu_script_test(<name> <timeout> <command> [args...])
#       a ctest test labelled gpu whose command takes the GPU lock itself (jitkc-tools run): not wrapped in the lock
#   jitkc_linux_only_test(<name> "<reason>" <command> [args...])
#       a test that needs Linux; elsewhere a stub that prints "skipped: Linux-only (<reason>)" and counts as skipped
#   jitkc_add_kernel_tests(DIR <dir> [ROOT <dir>] [ARG_DIR <dir>] [LABELS <label>...] [INCLUDE_DIRS <dir>...])
#       every <DIR>/test_<name>.cpp builds jitkc_test_<name> and registers it as a gpu test
#       `jitkc_test_<name> <ARG_DIR> <JITKC_TEST_TARGET>`; every <DIR>/bench_<name>.cpp builds jitkc_bench_<name>
#       (built, not registered). An optional `// jitkc-ctest: ...` line in a test source changes its registration:
#         off                     not registered (the line says why)
#         dir=<path>              pass <ROOT>/<path> instead of ARG_DIR; dir=none passes only the target
#         labels=a,b              labels added to gpu (e.g. slow)
#         linux-only(<reason>)    registered elsewhere as a skipped stub that prints the reason
#         link=compiler           link jitkc's internal compiler library (jitkc's own tests only)
#       ROOT defaults to the calling directory, ARG_DIR to ROOT. Tests link jitkc::jitkc, the HIP
#       runtime and jitkc::test_support (tests/common: test_util.h, error_budget.h). LABELS are added to
#       every test registered here.
#
# Variables: JITKC_TEST_TARGET (the GPU the gpu tests compile for and run on), JITKC_GPU_LOCK, JITKC_HIP_LIB,
# JITKC_TEST_EMULATOR (a mirage profile, e.g. mi450x for gfx1250: every gpu test runs on that emulated GPU through
# tools/emu_run.py, labelled emulated, without the GPU lock and with six times the timeout; set JITKC_TEST_TARGET
# to the profile's target).
include_guard(GLOBAL)

set(_jitkc_test_target_default "gfx1151")
foreach(_jitkc_arch IN LISTS JITKC_HOST_ARCHS)
  if(_jitkc_arch IN_LIST JITKC_TARGETS)
    set(_jitkc_test_target_default "${_jitkc_arch}")
    break()
  endif()
endforeach()
if(JITKC_HOST_ARCHS AND NOT _jitkc_test_target_default IN_LIST JITKC_HOST_ARCHS AND NOT DEFINED CACHE{JITKC_TEST_TARGET})
  message(STATUS "jitkc: no arch of ${JITKC_HOST_ARCHS} is a jitkc target; the GPU tests use ${_jitkc_test_target_default}")
endif()
set(JITKC_TEST_TARGET "${_jitkc_test_target_default}" CACHE STRING "GPU target the gpu-labelled tests compile for and run on")
if(WIN32)
  set(_jitkc_tmp "$ENV{TEMP}")
  if(NOT _jitkc_tmp)
    set(_jitkc_tmp "${CMAKE_BINARY_DIR}")
  endif()
  file(TO_CMAKE_PATH "${_jitkc_tmp}/jitkc-gpu.lock" _jitkc_lock_default)
else()
  set(_jitkc_lock_default "/tmp/jitkc-gpu.lock")
endif()
# The environment's JITKC_GPU_LOCK (at configure time) replaces the default, as it does for jitkc-tools run, so a
# job that owns its GPU on a shared node can use a per-job lock file.
if(DEFINED ENV{JITKC_GPU_LOCK} AND NOT "$ENV{JITKC_GPU_LOCK}" STREQUAL "")
  file(TO_CMAKE_PATH "$ENV{JITKC_GPU_LOCK}" _jitkc_lock_default)
endif()
set(JITKC_GPU_LOCK "${_jitkc_lock_default}" CACHE STRING "lock file shared by every GPU job on this machine")
find_program(JITKC_FLOCK flock)
find_package(Python3 COMPONENTS Interpreter)
if(NOT JITKC_HIP_LIB)
  find_library(JITKC_HIP_LIB NAMES amdhip64 PATHS ${JITKC_ROCM_PATH}/lib NO_DEFAULT_PATH)
endif()

set(JITKC_TEST_EMULATOR "" CACHE STRING
    "mirage profile (e.g. mi450x: gfx1250) the gpu tests run on, emulated (tools/emu_run.py); empty: the real GPU")

set(_jitkc_gpu_wrap)
if(JITKC_TEST_EMULATOR)
  # No GPU lock: the emulated device is each test's own, and the tests may run in parallel.
  if(NOT Python3_FOUND)
    message(FATAL_ERROR "jitkc: JITKC_TEST_EMULATOR needs Python 3 (tools/emu_run.py)")
  endif()
  set(_jitkc_gpu_wrap ${Python3_EXECUTABLE} ${JITKC_TOOLS_DIR}/emu_run.py --profile ${JITKC_TEST_EMULATOR} --)
elseif(JITKC_FLOCK)
  set(_jitkc_gpu_wrap ${JITKC_FLOCK} ${JITKC_GPU_LOCK})
elseif(Python3_FOUND)
  # The same exclusive lock without flock(1): fcntl.flock on POSIX, a byte-range lock on Windows.
  set(_jitkc_gpu_wrap ${Python3_EXECUTABLE} ${JITKC_TOOLS_DIR}/gpu_lock.py ${JITKC_GPU_LOCK})
endif()
set_property(GLOBAL PROPERTY JITKC_GPU_WRAP "${_jitkc_gpu_wrap}")

# Registers a test that runs only on Linux; elsewhere it reports itself skipped with the given reason.
function(jitkc_linux_only_test name reason)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_test(NAME ${name} COMMAND ${ARGN})
  else()
    add_test(NAME ${name} COMMAND ${CMAKE_COMMAND} -E echo "skipped: Linux-only (${reason})")
    set_tests_properties(${name} PROPERTIES SKIP_REGULAR_EXPRESSION "skipped: Linux-only")
  endif()
endfunction()

# Labels, lock and timeout of a GPU test: on an emulator (JITKC_TEST_EMULATOR) also labelled emulated, with no
# resource lock and six times the timeout.
function(_jitkc_gpu_test_properties name timeout)
  if(JITKC_TEST_EMULATOR)
    math(EXPR timeout "${timeout} * 6")
    set_tests_properties(${name} PROPERTIES LABELS "gpu;emulated" TIMEOUT ${timeout})
  else()
    set_tests_properties(${name} PROPERTIES LABELS "gpu" RESOURCE_LOCK gpu TIMEOUT ${timeout})
  endif()
endfunction()

# Registers a GPU test, run under the machine-wide GPU lock with the gpu label (or on the emulator).
function(jitkc_gpu_test name)
  get_property(_wrap GLOBAL PROPERTY JITKC_GPU_WRAP)
  add_test(NAME ${name} COMMAND ${_wrap} ${ARGN})
  _jitkc_gpu_test_properties(${name} 1200)
  set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
endfunction()

# Registers a GPU test whose command takes the GPU lock itself (jitkc-tools run, after validation and compile):
# labelled gpu, not wrapped in the lock; on the emulator, run under it like jitkc_gpu_test.
function(jitkc_gpu_script_test name timeout)
  set(_wrap)
  if(JITKC_TEST_EMULATOR)
    get_property(_wrap GLOBAL PROPERTY JITKC_GPU_WRAP)
  endif()
  add_test(NAME ${name} COMMAND ${_wrap} ${ARGN})
  _jitkc_gpu_test_properties(${name} ${timeout})
endfunction()

# Registers every kernel test under DIR from its `// jitkc-ctest:` lines and <kernel>.test.json files.
# cmake-lint: disable=R0912,R0915
function(jitkc_add_kernel_tests)
  cmake_parse_arguments(JITKC "" "DIR;ROOT;ARG_DIR" "LABELS;INCLUDE_DIRS" ${ARGN})
  if(NOT JITKC_DIR)
    message(FATAL_ERROR "jitkc_add_kernel_tests: DIR is required")
  endif()
  get_filename_component(_dir "${JITKC_DIR}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
  set(_root "${CMAKE_CURRENT_SOURCE_DIR}")
  if(JITKC_ROOT)
    get_filename_component(_root "${JITKC_ROOT}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
  endif()
  set(_arg "${_root}")
  if(JITKC_ARG_DIR)
    get_filename_component(_arg "${JITKC_ARG_DIR}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
  endif()
  if(NOT JITKC_HIP_LIB)
    message(STATUS "jitkc: HIP runtime not found under ${JITKC_ROCM_PATH}; kernel tests in ${_dir} are not built")
    return()
  endif()
  # Executables land in the build root, where scripts and the docs look for them.
  set(_out "${CMAKE_BINARY_DIR}")
  if(CMAKE_RUNTIME_OUTPUT_DIRECTORY)
    set(_out "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
  endif()

  file(GLOB _srcs CONFIGURE_DEPENDS ${_dir}/test_*.cpp ${_dir}/bench_*.cpp)
  foreach(src ${_srcs})
    get_filename_component(stem ${src} NAME_WE)
    if(stem MATCHES "^test_")
      string(REGEX REPLACE "^test_" "" t ${stem})
      set(exe jitkc_test_${t})
    else()
      set(exe jitkc_${stem})
    endif()
    file(STRINGS ${src} _d REGEX "^// jitkc-ctest:" LIMIT_COUNT 1)
    string(REGEX REPLACE "^// jitkc-ctest:[ ]*" "" _d "${_d}")
    add_executable(${exe} ${src})
    set_target_properties(${exe} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${_out}")
    if(_d MATCHES "(^| )link=compiler( |$)")
      if(NOT TARGET jitkc_compiler)
        message(FATAL_ERROR "${src}: link=compiler needs jitkc's own build (jitkc_compiler is internal)")
      endif()
      target_link_libraries(${exe} PRIVATE jitkc_compiler ${JITKC_HIP_LIB})
    else()
      target_link_libraries(${exe} PRIVATE jitkc::jitkc jitkc::test_support ${JITKC_HIP_LIB})
      target_include_directories(${exe} SYSTEM PRIVATE ${JITKC_ROCM_PATH}/include)
      target_include_directories(${exe} PRIVATE ${_dir} ${JITKC_INCLUDE_DIRS})
    endif()
    target_compile_definitions(${exe} PRIVATE __HIP_PLATFORM_AMD__)
    if(NOT stem MATCHES "^test_")
      continue()
    endif()

    if(_d MATCHES "(^| )off( |$)")
      continue()
    endif()
    if(_d MATCHES "(^| )linux-only\\(([^)]*)\\)" AND NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
      jitkc_linux_only_test(${exe} "${CMAKE_MATCH_2}")
      set_tests_properties(${exe} PROPERTIES LABELS "gpu;${JITKC_LABELS}")
      continue()
    endif()
    set(_a ${_arg})
    if(_d MATCHES "(^| )dir=([^ ]+)")
      if(CMAKE_MATCH_2 STREQUAL "none")
        set(_a)
      else()
        set(_a ${_root}/${CMAKE_MATCH_2})
      endif()
    endif()
    jitkc_gpu_test(${exe} $<TARGET_FILE:${exe}> ${_a} ${JITKC_TEST_TARGET})
    if(_d MATCHES "(^| )labels=([^ ]+)")
      string(REPLACE "," ";" _labels "${CMAKE_MATCH_2}")
      set_property(TEST ${exe} APPEND PROPERTY LABELS ${_labels})
    endif()
    if(JITKC_LABELS)
      set_property(TEST ${exe} APPEND PROPERTY LABELS ${JITKC_LABELS})
    endif()
  endforeach()
endfunction()

# jitkc_kernel_tree_test_environment(): gives every test of the calling directory the environment a kernel tree's tests
# (and jitkc's own) run with. In jitkc's own build that names this build's files: JITKC_WORKER_PATH (jitkc-worker), JITKC_LIB
# (libjitkc) and JITKC_CLI (jitkc). The tests otherwise look for them in JITKC_ROOT (jitkc's binary directory) and
# libjitkc for its worker beside itself, and a host build moves them: the hip kernel provider's superbuild writes
# libraries and programs to its own output directories and the worker beside its plugin, so the tree's C API tests,
# jitkc-tools runs and golden / determinism checks found none of the three. On Windows also PYTHONUTF8=1 (Python
# reads kernels, descriptors and NOTES.md as UTF-8, as on Linux). Call it after the tree's tests are added.
function(jitkc_kernel_tree_test_environment)
  get_property(_tests DIRECTORY PROPERTY TESTS)
  if(NOT _tests)
    return()
  endif()
  foreach(_pair "JITKC_WORKER_PATH|jitkc-worker" "JITKC_LIB|jitkc" "JITKC_CLI|jitkc_cli")
    string(REPLACE "|" ";" _pair "${_pair}")
    list(GET _pair 0 _var)
    list(GET _pair 1 _target)
    if(TARGET ${_target})
      set_property(TEST ${_tests} APPEND PROPERTY ENVIRONMENT "${_var}=$<TARGET_FILE:${_target}>")
    endif()
  endforeach()
  if(WIN32)
    set_property(TEST ${_tests} APPEND PROPERTY ENVIRONMENT "PYTHONUTF8=1")
  endif()
endfunction()
