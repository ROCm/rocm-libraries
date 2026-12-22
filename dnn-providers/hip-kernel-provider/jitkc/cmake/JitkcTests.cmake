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
# Every test is registered; what one needs and the machine may lack is a prerequisite test (JitkcTesting.cmake).
set(_py ${JITKC_PYTHON})
block()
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
  # Against the recorded classes (intrinsic_matrix.baseline.json): a snippet that compiled and now gets a
  # diagnostic fails, as does a crash, hang or fatal error.
  jitkc_linux_only_test(jitkc_intrinsic_matrix "${_fuzz_why}" ${_py} ${_B}/tests/robust/fuzz.py ${CMAKE_BINARY_DIR} --intrinsic-matrix
                        --matrix-baseline ${_B}/tests/robust/intrinsic_matrix.baseline.json)
  set_tests_properties(jitkc_intrinsic_matrix PROPERTIES LABELS "nogpu" TIMEOUT 600)
  # LLVM options never outlive the compile that set them; comgr's environment is pinned in the worker.
  add_test(NAME jitkc_llvm_option_isolation COMMAND ${_py} ${_B}/tests/robust/llvm_options.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_llvm_option_isolation PROPERTIES LABELS "nogpu;worker" TIMEOUT 900)
  add_test(NAME jitkc_comgr_environment COMMAND ${_py} ${_B}/tests/robust/comgr_env.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_comgr_environment PROPERTIES LABELS "nogpu;worker" TIMEOUT 900)
  # The jitkc process's memory cap: a run at the cap ends in a structured diagnostic (kb/policy/memory.md).
  jitkc_linux_only_test(jitkc_memory_cap "RLIMIT_AS; Windows caps with a Job Object, untested"
                        ${_py} ${_B}/tests/robust/memory_cap.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_memory_cap PROPERTIES LABELS "nogpu" TIMEOUT 300)
  # The knob-space walk (enumerate, hipdnn): brute-force equality, pruning, the budget diagnostic.
  add_test(NAME jitkc_knob_walk COMMAND ${_py} ${_B}/tests/robust/knob_walk.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_knob_walk PROPERTIES LABELS "nogpu" TIMEOUT 600)
  # Size limits on the inputs a host reads (descriptor, kernel, modules, fusion, knobs, catalog).
  add_test(NAME jitkc_input_limits COMMAND ${_py} ${_B}/tests/robust/input_limits.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_input_limits PROPERTIES LABELS "nogpu" TIMEOUT 600)
  add_test(NAME jitkc_determinism COMMAND ${_py} ${_B}/tests/robust/determinism.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_determinism PROPERTIES LABELS "nogpu;slow" TIMEOUT 3600)
  # --emit isa is the shipped code: the same object with and without it, LLVM's listing checked against the
  # object for every test kernel and target, and the disassembly's occupancy equal to the listing's.
  add_test(NAME jitkc_isa_listing COMMAND ${_py} ${_B}/tools/check_isa_listing.py ${CMAKE_BINARY_DIR} ${_K})
  set_tests_properties(jitkc_isa_listing PROPERTIES LABELS "nogpu;slow" TIMEOUT 1800)

  # The boundary rules of docs/design.md section 3, with no allowed violations.
  add_test(NAME jitkc_check_boundaries COMMAND ${_py} ${_B}/tools/check_boundaries.py ${_B})
  set_tests_properties(jitkc_check_boundaries PROPERTIES LABELS "nogpu" TIMEOUT 300)

  add_test(NAME jitkc_resource_budgets COMMAND ${_py} ${_B}/tools/golden.py check ${CMAKE_BINARY_DIR} ${_K})
  set_tests_properties(jitkc_resource_budgets PROPERTIES LABELS "nogpu" TIMEOUT 900)
  # The std self-test kernels keep the same budgets and ISA rules (no change report: they record no statistics).
  # tests/std/negative holds kernels that must fail to compile (jitkc_check_std checks them).
  add_test(NAME jitkc_std_budgets COMMAND ${_py} ${_B}/tools/golden.py budgets ${CMAKE_BINARY_DIR} ${_B}/tests/std
                                          --exclude negative)
  set_tests_properties(jitkc_std_budgets PROPERTIES LABELS "nogpu" TIMEOUT 900)
  # The jitkc-std CPU gate: the std compile matrix against tests/std/support.json, the tests/std/negative suite and
  # kb/tools/std_index.py (run from the jitkc root).
  add_test(NAME jitkc_check_std COMMAND ${_py} ${_B}/tests/std/check_std.py $<TARGET_FILE:jitkc_cli>
           WORKING_DIRECTORY ${_B})
  set_tests_properties(jitkc_check_std PROPERTIES LABELS "nogpu" TIMEOUT 1800)

  add_test(NAME jitkc_run_unit COMMAND ${_py} ${_B}/tests/run/test_jitkc_run.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_run_unit PROPERTIES LABELS "nogpu" TIMEOUT 600)
  add_test(NAME jitkc_check_mm COMMAND ${_py} ${_B}/tests/mm/check_mm.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_check_mm PROPERTIES LABELS "nogpu" TIMEOUT 600)
  # gfx1250 codegen without hardware: WMMA atoms and lane maps, the buffer resource (tests/gfx1250).
  add_test(NAME jitkc_check_gfx1250 COMMAND ${_py} ${_B}/tests/gfx1250/check_gfx1250.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_check_gfx1250 PROPERTIES LABELS "nogpu" TIMEOUT 600
                       ENVIRONMENT "ROCM_PATH=${ROCM_PATH}")
  # std's low-precision matrix atoms: every form compiles exactly where std documents it and declines elsewhere.
  add_test(NAME jitkc_check_mma_lp COMMAND ${_py} ${_B}/tests/mma_lp/check_mma_lp.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_check_mma_lp PROPERTIES LABELS "nogpu" TIMEOUT 1200
                       ENVIRONMENT "ROCM_PATH=${ROCM_PATH}")
  # std.buffer / std.copy cache policies: the cache bits of the code object on every std target, equal to LLVM's own
  # encoding of the policy's global-memory form; "default" is the policy-free code object (tests/std/cache_policy).
  add_test(NAME jitkc_cache_policy COMMAND ${_py} ${_B}/tests/std/check_cache_policy.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_cache_policy PROPERTIES LABELS "nogpu" TIMEOUT 600
                       ENVIRONMENT "ROCM_PATH=${ROCM_PATH}")
  # Device loop exits (while_, break_, continue_): every case on every target, layout, ISA, diagnostics.
  add_test(NAME jitkc_check_ctl COMMAND ${_py} ${_B}/tests/ctl/check_ctl.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_check_ctl PROPERTIES LABELS "nogpu" TIMEOUT 600)
  # Language features std builds on: stable LDS names, device functions, schedule regions, notes, hooks, std pin / import /
  # embedded std, jitkc key / bir.
  add_test(NAME jitkc_check_lang COMMAND ${_py} ${_B}/tests/lang/check_lang.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_check_lang PROPERTIES LABELS "nogpu" TIMEOUT 600)
  # Source-line tables (--debug-lines): the code unchanged, the key, and instructions at their jkl lines (plain, std,
  # device functions) read back with the SDK's llvm-dwarfdump / llvm-objdump (the SDK's LLVM bin directory).
  find_program(JITKC_LLVM_DWARFDUMP llvm-dwarfdump HINTS ${_jitkc_llvm_libdir}/../bin ${ROCM_PATH}/lib/llvm/bin NO_DEFAULT_PATH)
  set(_jitkc_llvm_bin "${ROCM_PATH}/lib/llvm/bin")
  if(JITKC_LLVM_DWARFDUMP)
    get_filename_component(_jitkc_llvm_bin "${JITKC_LLVM_DWARFDUMP}" DIRECTORY)
  endif()
  add_test(NAME jitkc_debug_lines COMMAND ${_py} ${_B}/tests/debug_lines/check_debug_lines.py ${CMAKE_BINARY_DIR}
                                          ${_jitkc_llvm_bin})
  set_tests_properties(jitkc_debug_lines PROPERTIES LABELS "nogpu" TIMEOUT 600)
  # Code objects name no build-machine path: no DT_RUNPATH / DT_RPATH, no absolute path, no SDK prefix (compile, line
  # tables, jitkc hipdnn --aot).
  get_filename_component(_jitkc_sdk_root "${_jitkc_llvm_libdir}/../../.." ABSOLUTE)
  add_test(NAME jitkc_no_build_paths COMMAND ${_py} ${_B}/tests/reproducible/check_no_build_paths.py ${CMAKE_BINARY_DIR}
                                             ${_jitkc_sdk_root} ${ROCM_PATH})
  set_tests_properties(jitkc_no_build_paths PROPERTIES LABELS "nogpu" TIMEOUT 600)
  add_test(NAME jitkc_lds COMMAND ${_py} ${_B}/kb/tools/jitkc_lds.py --self-test)
  set_tests_properties(jitkc_lds PROPERTIES LABELS "nogpu" TIMEOUT 120)
  # The LDS accesses std.lds prices are the ones the compiler emits: instruction forms and per-lane addresses
  # (evaluated from the ISA, no GPU) of every priced access, on every target with an LDS model and a matrix atom.
  add_test(NAME jitkc_check_lds_emitted COMMAND ${_py} ${_B}/tests/lds_emitted/check_lds_emitted.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_check_lds_emitted PROPERTIES LABELS "nogpu" TIMEOUT 600)
  # check_lds_emitted's ISA evaluator on hand-written ISA: control flow, the range check, the instruction subset.
  add_test(NAME jitkc_lds_evaluator COMMAND ${_py} ${_B}/tests/lds_emitted/test_evaluator.py)
  set_tests_properties(jitkc_lds_evaluator PROPERTIES LABELS "nogpu" TIMEOUT 120)
  # All of jitkc's C and C++ builds and behaves the same on every compiler and OS: no compiler extensions, platform
  # code only in the platform layer, the environment through its wrapper, no locale, no '/'-only paths, no C
  # runtime text for doubles; std's jkl uses only exact generation-time math (a scan; the proof is a Windows build).
  add_test(NAME jitkc_portable COMMAND ${_py} ${_B}/tests/portability/check_portable.py)
  set_tests_properties(jitkc_portable PROPERTIES LABELS "nogpu" TIMEOUT 60)
  # JITKC_TARGETS (cmake/Jitkc.cmake, what hosts intersect their arch lists with) equals the target table.
  string(REPLACE ";" "," _jitkc_targets_csv "${JITKC_TARGETS}")
  add_test(NAME jitkc_targets_sync COMMAND ${_py} ${_B}/tests/unit/check_targets_sync.py
                                           ${_B}/src/desc/descriptor.cpp ${_jitkc_targets_csv})
  set_tests_properties(jitkc_targets_sync PROPERTIES LABELS "nogpu" TIMEOUT 60)
  # cmake/build_id.cmake in a source archive (no git): a hash of the sources, or a configure error.
  add_test(NAME jitkc_build_id COMMAND ${_py} ${_B}/tests/unit/check_build_id.py ${CMAKE_COMMAND})
  set_tests_properties(jitkc_build_id PROPERTIES LABELS "nogpu" TIMEOUT 120)
  # The test tools' Windows path choices on any OS: the HIP runtime DLL the hip-runtime prerequisite loads for an
  # import library, and check_std.py's "/"-separated descriptor names.
  add_test(NAME jitkc_windows_paths COMMAND ${_py} ${_B}/tests/unit/check_windows_paths.py)
  set_tests_properties(jitkc_windows_paths PROPERTIES LABELS "nogpu" TIMEOUT 60)
  # std.index.divisor64's arithmetic against exact division (the device check is std_test_index64).
  add_test(NAME jitkc_divisor64_model COMMAND ${_py} ${_B}/tests/unit/check_divisor64.py)
  set_tests_properties(jitkc_divisor64_model PROPERTIES LABELS "nogpu" TIMEOUT 300)
  # target.has_packed_fp32 against LLVM's instruction selection (v_pk_fma_f32), every table target
  add_test(NAME jitkc_target_packed_fp32 COMMAND ${_py} ${_B}/tests/unit/check_target_packed_fp32.py ${CMAKE_BINARY_DIR}
                                                 ${_jitkc_targets_csv})
  set_tests_properties(jitkc_target_packed_fp32 PROPERTIES LABELS "nogpu" TIMEOUT 600)
  # a kernel's amdgpu-sched-strategy reaches it and its noinline device functions ("max-occupancy": none), every target
  add_test(NAME jitkc_sched_strategy_attr COMMAND ${_py} ${_B}/tests/unit/check_sched_strategy_attr.py
                                                  ${CMAKE_BINARY_DIR} ${_jitkc_targets_csv})
  set_tests_properties(jitkc_sched_strategy_attr PROPERTIES LABELS "nogpu" TIMEOUT 600)
  # register-file target facts against LLVM's occupancy (recorded, and live with the build's clang)
  # jitkc.fma is one rounding per call on every target: no further fusion (fdot2 combine) of an explicit FMA chain
  add_test(NAME jitkc_fma_exact COMMAND ${_py} ${_B}/tests/unit/check_fma_exact.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_fma_exact PROPERTIES LABELS "nogpu" TIMEOUT 300)
  add_test(NAME jitkc_target_regfile COMMAND ${_py} ${_B}/tests/unit/check_target_regfile.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_target_regfile PROPERTIES LABELS "nogpu" TIMEOUT 600)
  # ISA rules of golden.py / kernel_policy.py and isa_stats' MFMA operand counts, with planted violations
  add_test(NAME jitkc_isa_rules COMMAND ${_py} ${_B}/tests/unit/check_isa_rules.py ${CMAKE_BINARY_DIR})
  set_tests_properties(jitkc_isa_rules PROPERTIES LABELS "nogpu" TIMEOUT 600)
  # The checking tools fail loudly when nothing is checked: check_isa_listing.py with a worker that exits 1,
  # check_kernel_tree.py and run_cases.py --dry-run on an empty root (tests/unit/check_tool_faults.py).
  foreach(_tool isa_listing kernel_tree run_cases)
    add_test(NAME jitkc_tool_fault_${_tool} COMMAND ${_py} ${_B}/tests/unit/check_tool_faults.py ${_tool}
                                                    ${CMAKE_BINARY_DIR} ${_K})
    set_tests_properties(jitkc_tool_fault_${_tool} PROPERTIES LABELS "nogpu" TIMEOUT 1200)
  endforeach()
  # golden.py budgets over a stratified sample of knob vectors (not only the defaults)
  add_test(NAME jitkc_catalog_budgets COMMAND ${_py} ${_B}/tools/golden.py budgets ${CMAKE_BINARY_DIR} ${_K}
                                              --kernels rownorm,letarg,vadd --targets gfx942,gfx1151 --vectors sample:8)
  set_tests_properties(jitkc_catalog_budgets PROPERTIES LABELS "nogpu" TIMEOUT 900)
endblock()

block()
  # Linux: readelf / ldd / nm. Windows: llvm-readobj (imports and exports of jitkc.dll).
  set(_readobj)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_program(JITKC_LLVM_READOBJ llvm-readobj HINTS ${_jitkc_llvm_dll_dir} ${ROCM_PATH}/lib/llvm/bin ${ROCM_PATH}/llvm/bin)
    if(JITKC_LLVM_READOBJ)
      set(_readobj --readobj ${JITKC_LLVM_READOBJ})
    endif()
  endif()
  add_test(NAME jitkc_client_no_llvm COMMAND ${_py} ${_B}/tests/worker/check_no_llvm.py $<TARGET_FILE:jitkc> ${_readobj})
  set_tests_properties(jitkc_client_no_llvm PROPERTIES LABELS "nogpu;worker" TIMEOUT 60)
  # jitkc-worker and jitkc: comgr and the LLVM C API only (Linux: libLLVM.so, no LLVM C++ symbol; Windows: LLVM-C.dll,
  # delay-loaded with comgr); no LLD.
  add_test(NAME jitkc_worker_linkage COMMAND ${_py} ${_B}/tests/worker/check_no_llvm.py --compiler
                                           $<TARGET_FILE:jitkc-worker> $<TARGET_FILE:jitkc_cli> ${_readobj})
  set_tests_properties(jitkc_worker_linkage PROPERTIES LABELS "nogpu;worker" TIMEOUT 60)
  # The launch API without a GPU runtime: compiles never load HIP; jitkcLaunch reports a missing runtime.
  add_test(NAME jitkc_launch_no_hip COMMAND ${_py} ${_B}/tests/launch/check_launch_cpu.py $<TARGET_FILE:jitkc> ${_K})
  set_tests_properties(jitkc_launch_no_hip PROPERTIES LABELS "nogpu" TIMEOUT 300)
endblock()

# Installed jitkc / jitkc-worker find the SDK's LLVM and comgr with no environment search path:
# - Linux: ELF RUNPATH with $ORIGIN-relative entries only (no build-machine path), no LD_LIBRARY_PATH, in a prefix
#   laid out as the SDK's; with the package, the knowledge base at the JITKC_KB_DIR it exports (check_install.sh);
# - Windows: delay-loaded DLLs from executable-relative and build-time dirs, no ROCM_PATH/HIP_PATH/PATH
#   (check_install_win.py).
if(WIN32)
  add_test(NAME jitkc_install_dlls
           COMMAND ${_py} ${_B}/tests/worker/check_install_win.py
                   ${CMAKE_COMMAND} ${CMAKE_BINARY_DIR} ${_K} ${CMAKE_BINARY_DIR}/ctest-install
                   ${JITKC_LLVM_DLL} $<TARGET_FILE:amd_comgr>
                   $<$<BOOL:${JITKC_HIP_LIB}>:${JITKC_HIP_LIB}>)
  set_tests_properties(jitkc_install_dlls PROPERTIES LABELS "nogpu;worker" TIMEOUT 300)
else()
  jitkc_linux_only_test(jitkc_install_runpath "ELF RUNPATH and LD_LIBRARY_PATH"
                      bash ${_B}/tests/worker/check_install.sh ${CMAKE_BINARY_DIR} ${_K} ${CMAKE_BINARY_DIR}/ctest-install
                      ${_jitkc_llvm_libdir} $<TARGET_FILE_DIR:amd_comgr> $<BOOL:${JITKC_INSTALL_PACKAGE}>)
  set_tests_properties(jitkc_install_runpath PROPERTIES LABELS "nogpu;worker" TIMEOUT 300)
endif()

if(JITKC_BUILD_TESTS)
  # Checked int64 arithmetic and f32 -> f16 (src/core/portable_math.h) against the GCC/Clang extensions they replace.
  add_executable(jitkc_test_portable_math ${_B}/tests/unit/test_portable_math.cpp)
  target_include_directories(jitkc_test_portable_math PRIVATE ${_B}/src)
  if(WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    # The extensions it compares against (_Float16, __int128) call compiler-rt builtins (__extendhfsf2,
    # __truncsfhf2, __modti3), which an MSVC-style link does not add: the library beside this clang, for either
    # driver (clang++, clang-cl).
    get_filename_component(_llvm_root "${CMAKE_CXX_COMPILER}" DIRECTORY)
    file(GLOB _clang_rt "${_llvm_root}/../lib/clang/*/lib/windows/clang_rt.builtins-x86_64.lib")
    if(NOT _clang_rt)
      message(FATAL_ERROR "jitkc: clang_rt.builtins-x86_64.lib not found beside ${CMAKE_CXX_COMPILER}")
    endif()
    list(GET _clang_rt 0 _clang_rt)
    target_link_libraries(jitkc_test_portable_math PRIVATE "${_clang_rt}")
  endif()
  add_test(NAME jitkc_portable_math COMMAND jitkc_test_portable_math)
  set_tests_properties(jitkc_portable_math PROPERTIES LABELS "nogpu" TIMEOUT 120)
  # Text of doubles (src/core/float_text.h): recorded texts everywhere, and glibc's printf where it is the C library.
  add_executable(jitkc_test_float_text ${_B}/tests/unit/test_float_text.cpp)
  target_include_directories(jitkc_test_float_text PRIVATE ${_B}/src)
  add_test(NAME jitkc_float_text COMMAND jitkc_test_float_text)
  set_tests_properties(jitkc_float_text PROPERTIES LABELS "nogpu" TIMEOUT 120)
  # A sanitizer build sets no memory cap (src/core/sanitizers.h): this build as it is, and, when it is not
  # sanitized already and the compiler has AddressSanitizer, once more with -fsanitize=address.
  set(_jitkc_sanitized 0)
  if(BUILD_ADDRESS_SANITIZER OR THEROCK_SANITIZER MATCHES "ASAN"
     OR "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${CMAKE_BUILD_TYPE}}" MATCHES "sanitize=(address|thread|memory)")
    set(_jitkc_sanitized 1)
  endif()
  add_executable(jitkc_test_sanitizer_cap ${_B}/tests/unit/test_sanitizer_cap.cpp)
  target_include_directories(jitkc_test_sanitizer_cap PRIVATE ${_B}/src)
  target_compile_definitions(jitkc_test_sanitizer_cap PRIVATE JITKC_EXPECT_SANITIZED=${_jitkc_sanitized})
  add_test(NAME jitkc_sanitizer_cap COMMAND jitkc_test_sanitizer_cap)
  set_tests_properties(jitkc_sanitizer_cap PROPERTIES LABELS "nogpu" TIMEOUT 60)
  if(NOT _jitkc_sanitized AND NOT MSVC)
    include(CheckCXXSourceCompiles)
    set(CMAKE_REQUIRED_FLAGS -fsanitize=address)
    set(CMAKE_REQUIRED_LINK_OPTIONS -fsanitize=address)
    check_cxx_source_compiles("int main() { return 0; }" JITKC_HAVE_ASAN)
    unset(CMAKE_REQUIRED_FLAGS)
    unset(CMAKE_REQUIRED_LINK_OPTIONS)
    if(JITKC_HAVE_ASAN)
      add_executable(jitkc_test_sanitizer_cap_asan ${_B}/tests/unit/test_sanitizer_cap.cpp)
      target_include_directories(jitkc_test_sanitizer_cap_asan PRIVATE ${_B}/src)
      target_compile_definitions(jitkc_test_sanitizer_cap_asan PRIVATE JITKC_EXPECT_SANITIZED=1)
      target_compile_options(jitkc_test_sanitizer_cap_asan PRIVATE -fsanitize=address)
      target_link_options(jitkc_test_sanitizer_cap_asan PRIVATE -fsanitize=address)
      add_test(NAME jitkc_sanitizer_cap_asan COMMAND jitkc_test_sanitizer_cap_asan)
      set_tests_properties(jitkc_sanitizer_cap_asan PROPERTIES LABELS "nogpu" TIMEOUT 60)
      if(WIN32)
        # On Windows -fsanitize=address links the dynamic AddressSanitizer runtime
        # (clang_rt.asan_dynamic-<arch>.dll), which sits in the compiler's runtime directory, on no search path:
        # copied beside the test, the first directory Windows searches.
        execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-runtime-dir OUTPUT_VARIABLE _jitkc_rt_dir
                        OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        file(GLOB _jitkc_asan_dll "${_jitkc_rt_dir}/clang_rt.asan_dynamic*.dll")
        if(NOT _jitkc_asan_dll)
          execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-resource-dir OUTPUT_VARIABLE _jitkc_res_dir
                          OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
          file(GLOB _jitkc_asan_dll "${_jitkc_res_dir}/lib/windows/clang_rt.asan_dynamic*.dll")
        endif()
        if(_jitkc_asan_dll)
          add_custom_command(TARGET jitkc_test_sanitizer_cap_asan POST_BUILD
                             COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_jitkc_asan_dll}
                                     $<TARGET_FILE_DIR:jitkc_test_sanitizer_cap_asan>
                             COMMENT "Copying the AddressSanitizer runtime beside jitkc_test_sanitizer_cap_asan")
        else()
          # Registered anyway: without the runtime it fails to start (0xc0000135), naming nothing, so say why here.
          message(WARNING "jitkc: no clang_rt.asan_dynamic*.dll under ${CMAKE_CXX_COMPILER}'s runtime directory "
                          "(${_jitkc_rt_dir}); jitkc_sanitizer_cap_asan cannot start")
        endif()
      endif()
    endif()
  endif()
  # The GPU tests' error reduction and ErrorBudget (tests/common/error_budget.h): a NaN or unwritten output fails.
  add_executable(jitkc_test_error_budget ${_B}/tests/unit/test_error_budget.cpp)
  target_link_libraries(jitkc_test_error_budget PRIVATE jitkc_test_support)
  add_test(NAME jitkc_error_budget COMMAND jitkc_test_error_budget)
  set_tests_properties(jitkc_error_budget PROPERTIES LABELS "nogpu" TIMEOUT 60)

  # jkl, the kernel language interpreter (src/jkl, kb/language/jkl.md):
  #   jitkc_jkl_unit          memory accounting and cap, close with cycles, budgets, limits, iteration order, threads
  #   jitkc_jkl_semantics     tests/jkl/cases against their recorded outputs (tests/jkl/cases/semantics.expected)
  add_executable(jitkc_test_jkl ${_B}/tests/jkl/test_jkl.cpp)
  # jitkc_client for the process layer's peak-memory reading only.
  target_link_libraries(jitkc_test_jkl PRIVATE jitkc_jkl jitkc_client Threads::Threads)
  add_test(NAME jitkc_jkl_unit COMMAND jitkc_test_jkl)
  set_tests_properties(jitkc_jkl_unit PROPERTIES LABELS "nogpu" TIMEOUT 300)
  add_executable(jitkc_jkl_mock_front ${_B}/tests/jkl/mock_front.cpp)
  target_link_libraries(jitkc_jkl_mock_front PRIVATE jitkc_jkl)
  add_test(NAME jitkc_jkl_semantics
           COMMAND ${_py} ${_B}/tests/jkl/differential.py $<TARGET_FILE:jitkc_jkl_mock_front>
                   --expected ${_B}/tests/jkl/cases/semantics.expected -j 4)
  set_tests_properties(jitkc_jkl_semantics PROPERTIES LABELS "nogpu" TIMEOUT 600)
  # Needs Ninja: this build's when it uses Ninja, else ninja on PATH.
  set(_ninja)
  if(CMAKE_GENERATOR MATCHES "Ninja")
    set(_ninja --ninja ${CMAKE_MAKE_PROGRAM})
  endif()
  add_test(NAME jitkc_cmake_aot COMMAND ${_py} ${_B}/tests/cmake_aot/run.py $<TARGET_FILE:jitkc_cli>
                                      ${CMAKE_BINARY_DIR}/ctest-cmake-aot ${_ninja})
  set_tests_properties(jitkc_cmake_aot PROPERTIES LABELS "nogpu;slow" TIMEOUT 1800)
  foreach(m api_checks faults gating unavailable fds junk secure_env cache shared hostdeath dll_dirs equivalence concurrency)
    add_test(NAME jitkc_worker_${m} COMMAND jitkc_test_worker ${m} ${_K})
    set_tests_properties(jitkc_worker_${m} PROPERTIES LABELS "nogpu;worker" TIMEOUT 900)
  endforeach()
  jitkc_linux_only_test(jitkc_worker_env "reads the worker's /proc/<pid>/environ" jitkc_test_worker env ${_K})
  set_tests_properties(jitkc_worker_env PROPERTIES LABELS "nogpu;worker" TIMEOUT 900)
  # Load/unload cycles of libjitkc leave no heap behind (src/core/immortal.h): dlopens the library, so it links
  # nothing of jitkc.
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(jitkc_test_unload ${_B}/tests/worker/test_unload.cpp)
    target_include_directories(jitkc_test_unload PRIVATE ${_B}/include)
    target_link_libraries(jitkc_test_unload PRIVATE ${CMAKE_DL_LIBS})
    add_dependencies(jitkc_test_unload jitkc jitkc-worker)
  endif()
  jitkc_linux_only_test(jitkc_worker_unload "dlopen/dlclose and glibc's mallinfo2" jitkc_test_unload
                        $<TARGET_FILE:jitkc> ${_K}/rownorm/rownorm.jitkcd.json $<TARGET_FILE:jitkc-worker>)
  set_tests_properties(jitkc_worker_unload PROPERTIES LABELS "nogpu;worker" TIMEOUT 300)
  # The fault-injecting worker the suite starts besides jitkc-worker (JITKC_WORKER_PATH, below); both default to
  # jitkc_test_worker's own directory.
  foreach(m api_checks faults gating unavailable fds junk secure_env cache shared hostdeath dll_dirs equivalence concurrency env)
    set_property(TEST jitkc_worker_${m} APPEND PROPERTY ENVIRONMENT
                 "JITKC_WORKER_TESTFAULTS_PATH=$<TARGET_FILE:jitkc-worker-testfaults>")
  endforeach()
endif()

# ---- gpu --------------------------------------------------------------------------------------------
if(JITKC_BUILD_TESTS)
  # Compiler and C API GPU tests: every tests/test_<name>.cpp (jitkc_add_kernel_tests), run on the test kernels.
  # Without the HIP runtime they are registered unbuilt and report as not run (jitkc_prerequisite_hip_runtime).
  jitkc_add_kernel_tests(DIR ${_B}/tests ROOT ${_B} ARG_DIR ${_K})
  # The gemm_sched variants test_gemm_sched runs, compiled for CDNA and RDNA targets without a GPU: a variant that does
  # not compile (a schedule region over a masked edge path) fails on CPU before a GPU run. The program links the
  # HIP runtime, so these need it too.
  foreach(_t gfx90a gfx942 gfx950 gfx1151 gfx1201)
    if(JITKC_HIP_LIB)
      add_test(NAME jitkc_gemm_sched_compile_${_t}
               COMMAND $<TARGET_FILE:jitkc_test_gemm_sched> ${_B}/tests/kernels/gemm_sched ${_t} --compile-only)
    else()
      add_test(NAME jitkc_gemm_sched_compile_${_t} COMMAND ${CMAKE_COMMAND} -E false)
    endif()
    set_tests_properties(jitkc_gemm_sched_compile_${_t} PROPERTIES LABELS "nogpu" TIMEOUT 900
                         FIXTURES_REQUIRED jitkc_hip_runtime)
  endforeach()
  # jitkc-tools run on the test kernels (takes the GPU lock itself, after validation and compile)
  jitkc_gpu_script_test(jitkc_run_gpu 1200 ${_py} ${_B}/tests/run/test_jitkc_run.py ${CMAKE_BINARY_DIR}
                        --gpu ${JITKC_TEST_TARGET})
endif()

# ---- jitkc_check_kb target ------------------------------------------------------------------------------
if(Python3_FOUND)
  add_custom_target(jitkc_check_kb COMMAND Python3::Interpreter ${_B}/kb/tools/check_kb.py WORKING_DIRECTORY ${_B}
                    COMMENT "Checking the knowledge base against the source" USES_TERMINAL)
endif()

# Every test names this build's library, program and worker (JITKC_LIB, JITKC_CLI, JITKC_WORKER_PATH) rather than
# finding them in CMAKE_BINARY_DIR: a host build moves them (a superbuild may write programs to its bin
# directory, libraries to its lib directory and the worker beside its own library). On Windows also PYTHONUTF8=1:
# Python reads every text file as UTF-8 (kernels, descriptors, KB pages), as on Linux; the default there is the ANSI
# code page.
jitkc_kernel_tree_test_environment()
