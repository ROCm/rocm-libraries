# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
# jitkc: kernel compiler (descriptor + kernel file + knobs + target -> code object + launch metadata).
cmake_minimum_required(VERSION 3.25)
project(jitkc LANGUAGES C CXX)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(_jitkc_rocm_default "$ENV{ROCM_PATH}")
if(NOT _jitkc_rocm_default)
  set(_jitkc_rocm_default "/opt/rocm")
endif()
set(ROCM_PATH "${_jitkc_rocm_default}" CACHE PATH "ROCm / TheRock SDK root")
option(JITKC_BUILD_TESTS "Build GPU tests (need HIP)" ON)
# The kernel trees (kernels/: native kernels by family; ported/: kernels brought in from other projects) build like any
# external kernel tree, through the jitkc package interface only (cmake/jitkcConfig.cmake.in). They hold
# kernel tests and tools, so they are added with the tests; nothing in jitkc needs them.
option(JITKC_BUILD_KERNEL_TREES "Also build and test the kernel trees kernels/ and ported/ (with JITKC_BUILD_TESTS)" ON)

if(NOT TARGET nlohmann_json::nlohmann_json)
  # The ROCm / TheRock SDK ships nlohmann_json; look there as well as the usual places.
  find_package(nlohmann_json QUIET HINTS ${ROCM_PATH} ${ROCM_PATH}/share/cmake/nlohmann_json)
endif()
if(NOT TARGET nlohmann_json::nlohmann_json)
  set(JITKC_NLOHMANN_INCLUDE_DIR "" CACHE PATH "Directory containing nlohmann/json.hpp")
  if(NOT JITKC_NLOHMANN_INCLUDE_DIR AND EXISTS ${ROCM_PATH}/include/nlohmann/json.hpp)
    set(JITKC_NLOHMANN_INCLUDE_DIR ${ROCM_PATH}/include CACHE PATH "Directory containing nlohmann/json.hpp" FORCE)
  endif()
  if(NOT EXISTS ${JITKC_NLOHMANN_INCLUDE_DIR}/nlohmann/json.hpp)
    message(FATAL_ERROR "nlohmann/json.hpp not found. Install nlohmann-json (e.g. nlohmann-json3-dev), use a "
                        "ROCm SDK that includes it, or pass -DJITKC_NLOHMANN_INCLUDE_DIR=<dir containing nlohmann/>.")
  endif()
  add_library(nlohmann_json INTERFACE)
  target_include_directories(nlohmann_json SYSTEM INTERFACE ${JITKC_NLOHMANN_INCLUDE_DIR})
  add_library(nlohmann_json::nlohmann_json ALIAS nlohmann_json)
endif()

# The code generator's two libraries, both from the ROCm SDK:
# - LLVM, through its C API only (llvm-c/*; no LLVM C++ API anywhere in jitkc). Linux: libLLVM.so, the SDK's
#   LLVM shared library. Windows: the SDK's static LLVM component libraries (the Windows SDK ships no LLVM DLL),
#   linked into jitkc-worker and jitkc, which then each carry their own copy of LLVM.
# - amd_comgr, a shared library, for the final link only (relocatable -> executable code object; lld runs
#   inside comgr).
# No LLD library is linked, and on Linux no static LLVM component library: tests/worker/check_no_llvm.py
# --compiler checks jitkc-worker and jitkc.
# With ROCM_PATH set, both come from that SDK only (NO_DEFAULT_PATH: a system LLVM never mixes in). With an
# empty ROCM_PATH (TheRock configures its hosts with -DROCM_PATH= and its prefixes on CMAKE_PREFIX_PATH), CMake's
# own search finds them: <prefix>/lib/llvm for LLVM (or LLVM_DIR), amd_comgr's package config for comgr.
if(ROCM_PATH)
  find_package(amd_comgr CONFIG REQUIRED PATHS ${ROCM_PATH}/lib/cmake/amd_comgr ${ROCM_PATH} NO_DEFAULT_PATH)
else()
  find_package(amd_comgr CONFIG REQUIRED)
endif()
if(WIN32)
  # The SDK's LLVM is a Release build on the release DLL C runtime (/MD, _ITERATOR_DEBUG_LEVEL=0), which its
  # objects enforce with /FAILIFMISMATCH: anything that links it must use that runtime.
  set(_jitkc_crt "${CMAKE_MSVC_RUNTIME_LIBRARY}")
  if(NOT _jitkc_crt OR _jitkc_crt MATCHES "\\$<")
    # CMake's default (MultiThreaded$<$<CONFIG:Debug>:Debug>DLL): a debug runtime in Debug only.
    set(_jitkc_crt "MultiThreadedDLL")
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
      set(_jitkc_crt "MultiThreadedDebugDLL")
    endif()
  endif()
  if(NOT _jitkc_crt STREQUAL "MultiThreadedDLL")
    message(FATAL_ERROR "jitkc on Windows links the ROCm SDK's static LLVM libraries, built on the release DLL "
                        "C runtime (/MD); this build uses ${_jitkc_crt}. Configure a Release or RelWithDebInfo "
                        "build, without a debug or static CMAKE_MSVC_RUNTIME_LIBRARY.")
  endif()
  # LLVM links compression libraries it was built with (LLVMSupport: ZLIB::ZLIB, zstd::libzstd_static, and from
  # LLVM 24 LibLZMA::LibLZMA), which the SDK's LLVM package does not define. They are TheRock's static Windows
  # sysdeps, <rocm>/lib/rocm_sysdeps, found here before LLVM's own (silent once disabled) lookups of them run.
  if(ROCM_PATH)
    set(_jitkc_sysdeps_search PATHS ${ROCM_PATH}/lib/rocm_sysdeps NO_DEFAULT_PATH)
  else()
    set(_jitkc_sysdeps_search PATH_SUFFIXES lib/rocm_sysdeps)
  endif()
  set(_jitkc_sysdeps ZLIB zstd LibLZMA)
  foreach(_p IN LISTS _jitkc_sysdeps)
    find_package(${_p} CONFIG QUIET ${_jitkc_sysdeps_search})
    set(CMAKE_DISABLE_FIND_PACKAGE_${_p} TRUE)
  endforeach()
  if(ROCM_PATH)
    find_package(LLVM CONFIG REQUIRED PATHS ${ROCM_PATH}/lib/llvm/lib/cmake/llvm NO_DEFAULT_PATH)
  else()
    find_package(LLVM CONFIG REQUIRED PATH_SUFFIXES lib/llvm/lib/cmake/llvm)
  endif()
  foreach(_p IN LISTS _jitkc_sysdeps)
    unset(CMAKE_DISABLE_FIND_PACKAGE_${_p})
  endforeach()
  get_target_property(_jitkc_support_deps LLVMSupport INTERFACE_LINK_LIBRARIES)
  set(_jitkc_missing)
  foreach(_d IN LISTS _jitkc_support_deps)
    if(_d MATCHES "::" AND NOT TARGET ${_d})
      list(APPEND _jitkc_missing ${_d})
    endif()
  endforeach()
  if(_jitkc_missing)
    list(JOIN _jitkc_missing ", " _jitkc_missing)
    message(FATAL_ERROR "jitkc on Windows links LLVM statically, and LLVM needs TheRock's static ${_jitkc_missing}. "
                        "They were not found under ${ROCM_PATH}/lib/rocm_sysdeps: use a TheRock SDK that includes "
                        "its sysdeps (the Python wheels do not), or pass <Package>_DIR=<rocm_sysdeps>/lib/cmake/<dir> "
                        "for each (ZLIB_DIR, zstd_DIR, LibLZMA_DIR).")
  endif()
  # LLVMDebugInfoPDB names the DIA SDK by its absolute path on the machine that built LLVM; jitkc uses nothing
  # from it.
  get_target_property(_jitkc_pdb_deps LLVMDebugInfoPDB INTERFACE_LINK_LIBRARIES)
  list(FILTER _jitkc_pdb_deps EXCLUDE REGEX "diaguids\\.lib$")
  set_target_properties(LLVMDebugInfoPDB PROPERTIES INTERFACE_LINK_LIBRARIES "${_jitkc_pdb_deps}")
  # The components behind the llvm-c headers jitkc includes, and the AMDGPU target it initializes.
  llvm_map_components_to_libnames(JITKC_LLVM_LIBS Core Analysis BitReader BitWriter Passes Target Support AMDGPU)
  set(JITKC_LLVM_INCLUDE_DIR ${LLVM_INCLUDE_DIRS})
  # The LLVM build id in the content key (codegen/toolchain.cpp, llvmIdentity): a digest of the SDK's LLVM
  # component libraries, so it names the LLVM linked rather than the executable holding it. Recomputed only
  # when a library's size or time changes (hashing them all takes seconds).
  file(GLOB _jitkc_llvm_archives "${LLVM_LIBRARY_DIR}/LLVM*.lib")
  set(_jitkc_llvm_stamp "")
  foreach(_f IN LISTS _jitkc_llvm_archives)
    file(SIZE "${_f}" _size)
    file(TIMESTAMP "${_f}" _time "%s" UTC)
    string(APPEND _jitkc_llvm_stamp "${_f}:${_size}:${_time};")
  endforeach()
  if(NOT _jitkc_llvm_stamp STREQUAL "${_JITKC_LLVM_STATIC_STAMP}")
    set(_jitkc_llvm_digests "")
    foreach(_f IN LISTS _jitkc_llvm_archives)
      file(SHA256 "${_f}" _digest)
      string(APPEND _jitkc_llvm_digests "${_digest}")
    endforeach()
    string(SHA256 _jitkc_llvm_digest "${_jitkc_llvm_digests}")
    string(SUBSTRING "${_jitkc_llvm_digest}" 0 40 _jitkc_llvm_digest)
    set(_JITKC_LLVM_STATIC_ID "lib-sha256 ${_jitkc_llvm_digest}" CACHE INTERNAL "jitkc: digest of the LLVM libraries")
    set(_JITKC_LLVM_STATIC_STAMP "${_jitkc_llvm_stamp}" CACHE INTERNAL "jitkc: what _JITKC_LLVM_STATIC_ID covers")
  endif()
  set(_jitkc_llvm_found "${LLVM_PACKAGE_VERSION} static (${LLVM_DIR}; ${_JITKC_LLVM_STATIC_ID})")
else()
  if(ROCM_PATH)
    find_library(JITKC_LLVM_LIB NAMES libLLVM.so LLVM PATHS ${ROCM_PATH}/lib/llvm/lib NO_DEFAULT_PATH REQUIRED)
  else()
    set(_jitkc_llvm_hints)
    if(LLVM_DIR)
      # <llvm>/lib/cmake/llvm -> <llvm>/lib
      get_filename_component(_jitkc_llvm_hints "${LLVM_DIR}/../.." ABSOLUTE)
    endif()
    find_library(JITKC_LLVM_LIB NAMES libLLVM.so LLVM HINTS ${_jitkc_llvm_hints} PATH_SUFFIXES llvm/lib REQUIRED)
  endif()
  set(JITKC_LLVM_LIBS ${JITKC_LLVM_LIB})
  # The LLVM C API headers of the library found: <llvm>/include beside <llvm>/lib.
  get_filename_component(_jitkc_llvm_libdir "${JITKC_LLVM_LIB}" DIRECTORY)
  get_filename_component(JITKC_LLVM_INCLUDE_DIR "${_jitkc_llvm_libdir}/../include" ABSOLUTE)
  set(_jitkc_llvm_found "${JITKC_LLVM_LIB}")
endif()
message(STATUS "jitkc: LLVM ${_jitkc_llvm_found}, comgr ${amd_comgr_DIR}")

# Two static libraries (every compile runs in the jitkc-worker process):
# - jitkc_client: the C API (compile client, worker pool, launch helpers, in-process caches,
#   serialize/load, diagnostics), descriptors, BIR types, fusion requests, modules. Links NO LLVM.
#   libjitkc.so is this library; a host (the HKP plugin) links it and ships jitkc-worker.
# - jitkc_compiler: generation (the jkl front end, BIR -> LLVM-C) and code generation (LLVM C API,
#   comgr link).
#   Internal: linked only into jitkc-worker, jitkc (CLI/AOT: compiles through jitkc-worker, runs the front
#   end alone for `jitkc bir`) and the tests.
# jitkc-std is compiled into the client library: no path is baked in and nothing is read
# from disk. The table is regenerated when any std file changes. -DJITKC_DEV_STD_DIR=ON (development only)
# makes the live source tree the default std instead, so std edits need no rebuild.
option(JITKC_DEV_STD_DIR "Default std = the source tree's std/ (development builds only; bakes the path in)" OFF)
file(GLOB_RECURSE JITKC_STD_FILES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/std/*.lua)
list(APPEND JITKC_STD_FILES ${CMAKE_CURRENT_SOURCE_DIR}/std/VERSION)
add_custom_command(
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/jitkc_embedded_std.cpp
  COMMAND ${CMAKE_COMMAND} -DSTD_DIR=${CMAKE_CURRENT_SOURCE_DIR}/std -DOUT=${CMAKE_CURRENT_BINARY_DIR}/jitkc_embedded_std.cpp
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_std.cmake
  DEPENDS ${JITKC_STD_FILES} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_std.cmake
  COMMENT "Embedding jitkc-std")

# The build id (jitkcBuildId(), artifact keys, the worker handshake): the last git commit that touched this
# tree plus "-dirty" for uncommitted changes; without git (a source archive) "src-" and a hash of the compiler's
# sources; -DJITKC_BUILD_ID=<id> sets it (packagers). Commits elsewhere in the repository leave it, and every AOT
# object's key, unchanged. The step runs at every build and rewrites the file only when the id changes; configure
# runs it once so a tree it cannot identify fails here, with the remedy (docs/building.md, "Build id").
set(JITKC_BUILD_ID "" CACHE STRING "Build id baked into the compiler (default: last commit touching jitkc + -dirty, else a hash of the sources)")
execute_process(COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DBUILD_ID=${JITKC_BUILD_ID} -DPRINT_ONLY=ON
                        -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_id.cmake
                RESULT_VARIABLE _jitkc_id_rc OUTPUT_VARIABLE _jitkc_id_out ERROR_VARIABLE _jitkc_id_err
                OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT _jitkc_id_rc EQUAL 0)
  message(FATAL_ERROR "${_jitkc_id_err}")
endif()
string(REGEX REPLACE "^-- " "" _jitkc_id_out "${_jitkc_id_out}")
message(STATUS "${_jitkc_id_out}")
add_custom_target(jitkc_build_id
  BYPRODUCTS ${CMAKE_CURRENT_BINARY_DIR}/jitkc_build_id.cpp
  COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${CMAKE_CURRENT_BINARY_DIR}/jitkc_build_id.cpp
          -DBUILD_ID=${JITKC_BUILD_ID} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_id.cmake
  COMMENT "jitkc build id"
  VERBATIM)

set(JITKC_CLIENT_SOURCES
  ${CMAKE_CURRENT_BINARY_DIR}/jitkc_build_id.cpp
  ${CMAKE_CURRENT_BINARY_DIR}/jitkc_embedded_std.cpp
  src/ir/ir.cpp
  src/desc/expr.cpp
  src/desc/descriptor.cpp
  src/core/compiler.cpp
  src/core/fusion.cpp
  src/core/modules.cpp
  src/worker/protocol.cpp
  src/worker/process.cpp
  src/worker/client.cpp
  src/runtime/hip_runtime.cpp
  src/api.cpp)
set(JITKC_COMPILER_SOURCES
  src/core/generate.cpp
  src/core/intrinsics.cpp
  src/front/jkl_front.cpp
  src/codegen/llvm_emit.cpp
  src/codegen/backend.cpp
  src/codegen/amdgpu_metadata.cpp
  src/codegen/toolchain.cpp)

# jkl: the kernel language interpreter (src/jkl, kb/language/jkl.md), linked into the compiler library.
set(JITKC_JKL_SOURCES
  src/jkl/capi.cpp
  src/jkl/interp.cpp
  src/jkl/lex.cpp
  src/jkl/lib_base.cpp
  src/jkl/lib_math.cpp
  src/jkl/lib_string.cpp
  src/jkl/lib_table.cpp
  src/jkl/number.cpp
  src/jkl/parse.cpp
  src/jkl/sort_lua_derived.cpp
  src/jkl/table.cpp)
add_library(jitkc_jkl STATIC ${JITKC_JKL_SOURCES})
target_include_directories(jitkc_jkl PUBLIC src)
set_target_properties(jitkc_jkl PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
if(WIN32)
  # jkl walks the syntax tree: every language call nests C++ frames, and its limits (MAX_LUA_DEPTH,
  # MAX_C_LEVELS in src/jkl/interp.h) assume Linux's 8 MiB default stack. Windows gives threads 1 MiB, so a
  # deep kernel would end the process with a stack overflow instead of jkl's "stack overflow" diagnostic.
  # Every executable that links the interpreter (jitkc-worker, jitkc, the tests) gets Linux's size; the
  # option sets the main thread's stack and the default for threads created without one.
  target_link_options(jitkc_jkl INTERFACE "$<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,EXECUTABLE>:LINKER:/STACK:8388608>")
endif()

find_package(Threads REQUIRED)
add_library(jitkc_client STATIC ${JITKC_CLIENT_SOURCES})
add_dependencies(jitkc_client jitkc_build_id)
target_include_directories(jitkc_client PUBLIC include src)
target_compile_definitions(jitkc_client PUBLIC JITKC_BUILDING)
target_link_libraries(jitkc_client PUBLIC nlohmann_json::nlohmann_json Threads::Threads ${CMAKE_DL_LIBS})
set_target_properties(jitkc_client PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
# The client library also builds with MSVC (hipDNN's hip kernel provider on Windows): no GNU extensions. GCC and
# Clang reject the ones -Wpedantic knows; tests/portability/check_client_portable.py catches the rest.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
  target_compile_options(jitkc_client PRIVATE -Wpedantic -Werror=pedantic)
endif()

add_library(jitkc_compiler STATIC ${JITKC_COMPILER_SOURCES})
# The LLVM C API and ROCm headers are SYSTEM: jitkc's warnings and clang-tidy checks stop at them.
target_include_directories(jitkc_compiler SYSTEM PUBLIC ${JITKC_LLVM_INCLUDE_DIR})
if(ROCM_PATH)
  target_include_directories(jitkc_compiler SYSTEM PUBLIC ${ROCM_PATH}/include)
endif()
if(JITKC_DEV_STD_DIR)
  target_compile_definitions(jitkc_client PRIVATE JITKC_DEV_STD_DIR="${CMAKE_CURRENT_SOURCE_DIR}/std")
endif()
target_link_libraries(jitkc_compiler PUBLIC jitkc_client ${JITKC_LLVM_LIBS} amd_comgr)
target_link_libraries(jitkc_compiler PUBLIC jitkc_jkl)
if(WIN32)
  set_property(SOURCE src/codegen/toolchain.cpp APPEND PROPERTY COMPILE_DEFINITIONS
               "JITKC_LLVM_STATIC_ID=\"${_JITKC_LLVM_STATIC_ID}\"")
endif()
set_target_properties(jitkc_compiler PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

# libjitkc: the C API over jitkc_client only. No LLVM, no comgr, no interpreter: checked by the
# jitkc_client_no_llvm test (ldd / nm -D).
add_library(jitkc SHARED tools/empty.cpp)
target_link_libraries(jitkc PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,jitkc_client>")
target_include_directories(jitkc PUBLIC include)
set_target_properties(jitkc PROPERTIES CXX_VISIBILITY_PRESET hidden)
if(NOT MSVC AND NOT APPLE)
  target_link_options(jitkc PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/jitkc.map")
  set_property(TARGET jitkc APPEND PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/cmake/jitkc.map)
endif()

include(GNUInstallDirs)

# The compile worker: every compile, from the C API or jitkc, runs in
# this process, which the library finds beside itself (or through JITKC_WORKER_PATH). It must sit next to
# whatever links jitkc_client: libjitkc.so here, the HKP plugin in hipDNN. It links the LLVM
# C API and comgr dynamically, from the same ROCm install.
add_executable(jitkc-worker tools/jitkc_worker.cpp)
target_link_libraries(jitkc-worker PRIVATE jitkc_compiler)
add_dependencies(jitkc jitkc-worker)
# Built where the libraries go, so the library (or a plugin linking jitkc_client, e.g. the HKP
# superbuild's CMAKE_LIBRARY_OUTPUT_DIRECTORY) finds it beside itself.
if(CMAKE_LIBRARY_OUTPUT_DIRECTORY)
  set_target_properties(jitkc-worker PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_LIBRARY_OUTPUT_DIRECTORY})
endif()

# How the worker finds its libraries, deterministically (never the host's search path; the worker's
# environment carries no LD_LIBRARY_PATH, see src/worker/process.h):
# - Linux: RUNPATH. The installed jitkc-worker and jitkc keep the absolute SDK directories they link from
#   (INSTALL_RPATH_USE_LINK_PATH: ${ROCM_PATH}/lib/llvm/lib, ${ROCM_PATH}/lib, ...) and add
#   $ORIGIN-relative ones for an install into the SDK's own prefix (worker in <prefix>/lib, libLLVM in
#   <prefix>/lib/llvm/lib, comgr in <prefix>/lib). jitkc_set_install_rpath(<target> <install dir>) does
#   it for any other install directory (the HKP plugin directory).
# - Windows: comgr, the code generator's one DLL (LLVM is linked statically), is delay-loaded and loaded at
#   worker start by absolute path from the worker's directory, then <sdk>\bin and <sdk>\lib\llvm\bin of
#   JITKC_ROCM_PATH / ROCM_PATH / HIP_PATH / the ROCM_PATH configured here (proc::loadWorkerLibraries), with
#   PATH out of the search.
function(jitkc_set_install_rpath target install_dir)
  if(WIN32 OR APPLE)
    return()
  endif()
  # Appends: a target installed to two places (jitkc-worker: <libdir> and the HKP plugin directory) keeps both.
  get_target_property(_rp ${target} INSTALL_RPATH)
  if(NOT _rp)
    set(_rp)
  endif()
  foreach(_d "${CMAKE_INSTALL_LIBDIR}" "${CMAKE_INSTALL_LIBDIR}/llvm/lib")
    file(RELATIVE_PATH _rel "/p/${install_dir}" "/p/${_d}")
    if(_rel STREQUAL "")
      list(APPEND _rp "$ORIGIN")
    else()
      list(APPEND _rp "$ORIGIN/${_rel}")
    endif()
  endforeach()
  list(REMOVE_DUPLICATES _rp)
  set_target_properties(${target} PROPERTIES INSTALL_RPATH "${_rp}" INSTALL_RPATH_USE_LINK_PATH TRUE)
endfunction()
if(WIN32)
  target_compile_definitions(jitkc_client PRIVATE JITKC_DEFAULT_ROCM_PATH="${ROCM_PATH}")
endif()
# On Windows, makes the worker load comgr by absolute path (a delay-loaded DLL). Its name comes from the
# amd_comgr package: SDKs version it (amd_comgr0713.dll). Every Windows toolchain jitkc supports (MSVC,
# clang-cl, and the ROCm clang++ of the superbuild and TheRock, whose GNU-style driver leaves MSVC unset) links
# with an MSVC-compatible linker; LINKER: passes the option through either driver. Without it the worker
# imports comgr normally, and Windows takes the AMD driver's older amd_comgr.dll from System32 first.
function(jitkc_worker_dll_loading target)
  if(NOT WIN32)
    return()
  endif()
  target_compile_definitions(${target} PRIVATE "JITKC_WORKER_DLLS=\"$<TARGET_FILE_NAME:amd_comgr>\"")
  # Bound at first call, after loadWorkerLibraries has loaded it by absolute path.
  target_link_options(${target} PRIVATE "LINKER:/DELAYLOAD:$<TARGET_FILE_NAME:amd_comgr>")
  target_link_libraries(${target} PRIVATE delayimp)
endfunction()
jitkc_worker_dll_loading(jitkc-worker)
jitkc_set_install_rpath(jitkc-worker "${CMAKE_INSTALL_LIBDIR}")

# The command line (target jitkc_cli, program jitkc) compiles through jitkc-worker: beside itself, else
# <prefix>/<libdir> (installed), else this build's. It links the compiler library only for `jitkc bir`
# (the front end, in process). On Windows the program and the library (jitkc.exe, jitkc.dll) share a
# directory, and the program carries the client's export markup: its PDB and import library keep the
# target name, so they do not overwrite the library's jitkc.pdb and jitkc.lib.
add_executable(jitkc_cli tools/jitkc.cpp)
set_target_properties(jitkc_cli PROPERTIES OUTPUT_NAME jitkc ARCHIVE_OUTPUT_NAME jitkc_cli PDB_NAME jitkc_cli)
target_link_libraries(jitkc_cli PRIVATE jitkc_compiler)
if(MSVC)
  # Incremental linking would write jitkc.ilk, the library's (jitkc.dll) incremental-link file too: linked in
  # parallel, one fails with LNK1104. The program links LLVM statically, where incremental linking gains little.
  target_link_options(jitkc_cli PRIVATE "LINKER:/INCREMENTAL:NO")
endif()
target_compile_definitions(jitkc_cli PRIVATE JITKC_INSTALL_LIBDIR="${CMAKE_INSTALL_LIBDIR}"
                                             JITKC_WORKER_BUILD_PATH="$<TARGET_FILE:jitkc-worker>")
add_dependencies(jitkc_cli jitkc-worker)
jitkc_set_install_rpath(jitkc_cli "${CMAKE_INSTALL_BINDIR}")

# Install: the library, its header, jitkc, and jitkc-std's sources at <prefix>/share/jitkc/std (for
# reading and for an explicit std_dir; the compiler itself uses the std compiled into it).
install(TARGETS jitkc jitkc_cli
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
# jitkc-worker goes beside the library: <libdir> on Linux, <bindir> on Windows (where the DLL is, and jitkc).
if(WIN32)
  install(TARGETS jitkc-worker RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
else()
  install(TARGETS jitkc-worker RUNTIME DESTINATION ${CMAKE_INSTALL_LIBDIR})
endif()
install(DIRECTORY include/jitkc DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY std/ DESTINATION ${CMAKE_INSTALL_DATADIR}/jitkc/std FILES_MATCHING PATTERN "*.lua")
# Part of jkl is derived from Lua 5.4.7 (src/jkl/sort_lua_derived.cpp) and compiled into the shipped binaries;
# Lua's MIT license asks that its notice go with them.
# Installed whether jitkc is built on its own or inside a host such as the hip kernel provider.
install(FILES THIRD_PARTY_LICENSES.md DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/doc/jitkc)

# The jitkc CMake package (find_package(jitkc)): imported targets jitkc::jitkc,
# jitkc::jitkc-worker, jitkc::jitkc_cli and jitkc::test_support, the std / tools locations, and the CMake
# functions a kernel tree uses (jitkc_add_aot_catalog, jitkc_add_kernel_tests, jitkc_gpu_test, jitkc_linux_only_test). The
# tools a kernel tree runs (jitkc-tools run, golden.py, check_determinism.py, ...) go to <datadir>/jitkc/tools with the
# KB tools and policy files they read; the kernel-test helpers (tests/common) to <includedir>/jitkc/testing.
# A host that adds jitkc with add_subdirectory (the hip kernel provider) installs only what it needs.
option(JITKC_INSTALL_PACKAGE "Install the CMake package, the kernel-test helpers and the developer tools" ${PROJECT_IS_TOP_LEVEL})
set(_jitkc_pkg ${CMAKE_INSTALL_LIBDIR}/cmake/jitkc)
file(RELATIVE_PATH JITKC_CONFIG_TO_PREFIX "/p/${_jitkc_pkg}" "/p")
find_path(JITKC_JSON_INCLUDE_DIR nlohmann/json.hpp HINTS ${JITKC_NLOHMANN_INCLUDE_DIR} ${ROCM_PATH}/include)
set(JITKC_LIB_FILE "$<TARGET_FILE_NAME:jitkc>")
set(JITKC_IMPLIB_FILE "$<TARGET_LINKER_FILE_NAME:jitkc>")
configure_file(cmake/jitkcConfig.cmake.in ${CMAKE_CURRENT_BINARY_DIR}/jitkcConfig.cmake.gen @ONLY)
file(GENERATE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/jitkcConfig.cmake
     INPUT ${CMAKE_CURRENT_BINARY_DIR}/jitkcConfig.cmake.gen)
if(JITKC_INSTALL_PACKAGE)
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/jitkcConfig.cmake cmake/Jitkc.cmake cmake/JitkcTesting.cmake
          DESTINATION ${_jitkc_pkg})
  install(FILES tests/common/test_util.h tests/common/error_budget.h tests/common/rowwise_test_util.h tests/common/tolerances.inc
          DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/jitkc/testing/common)
  install(FILES src/core/portable_math.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/jitkc/testing/core)
  # cmake-lint: disable=E1122
  install(DIRECTORY tools/ DESTINATION ${CMAKE_INSTALL_DATADIR}/jitkc/tools
          FILES_MATCHING PATTERN "*.py" PATTERN "__pycache__" EXCLUDE)
  install(PROGRAMS tools/jitkc-tools DESTINATION ${CMAKE_INSTALL_DATADIR}/jitkc/tools)
  install(DIRECTORY kb/tools kb/policy DESTINATION ${CMAKE_INSTALL_DATADIR}/jitkc/kb
          PATTERN "__pycache__" EXCLUDE)
  # The operation library jitkc-tools run checks kernels against (tools/jitkc_run/ops.py finds it beside tools/).
  install(DIRECTORY ops DESTINATION ${CMAKE_INSTALL_DATADIR}/jitkc FILES_MATCHING PATTERN "*.json")
endif()

# The same interface in this build, for the kernel trees added below (and any project that adds jitkc with
# add_subdirectory): the targets under their package names, the variables, and the functions.
add_library(jitkc::jitkc ALIAS jitkc)
add_executable(jitkc::jitkc-worker ALIAS jitkc-worker)
add_executable(jitkc::jitkc_cli ALIAS jitkc_cli)
# The test helpers include src/core/portable_math.h as "core/portable_math.h": a copy in the build tree, so the
# include path exposes nothing else of src/.
configure_file(src/core/portable_math.h ${CMAKE_CURRENT_BINARY_DIR}/jitkc_test_support/core/portable_math.h COPYONLY)
add_library(jitkc_test_support INTERFACE)
target_include_directories(jitkc_test_support INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/tests>
                                                      $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/jitkc_test_support>)
target_link_libraries(jitkc_test_support INTERFACE nlohmann_json::nlohmann_json)
add_library(jitkc::test_support ALIAS jitkc_test_support)
set(JITKC_ROCM_PATH "${ROCM_PATH}")
set(JITKC_STD_DIR "${CMAKE_CURRENT_SOURCE_DIR}/std")
set(JITKC_TOOLS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tools")
set(JITKC_ROOT "${CMAKE_CURRENT_BINARY_DIR}")
include(cmake/Jitkc.cmake)
# A host that adds jitkc with add_subdirectory (the hip kernel provider) sees the target list too.
if(NOT PROJECT_IS_TOP_LEVEL)
  set(JITKC_TARGETS "${JITKC_TARGETS}" PARENT_SCOPE)
endif()

# CPU-only regression checks for agent-facing diagnostics: `ninja jitkc_check_diagnostics`.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  add_custom_target(jitkc_check_diagnostics
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/tests/diagnostics/check_diagnostics.py ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS jitkc_cli jitkc
    COMMENT "Checking compiler diagnostics"
    USES_TERMINAL)
endif()

# Robustness tools (RFC 0023 A3/A4/A5, L1-L3), CPU only, not built or run by default:
#   ninja jitkc_robust_concurrency && jitkc_robust_concurrency <kernels-dir> [threads] [rounds]
#   ninja jitkc_robust_option_isolation   compiles stay byte-identical after a host changes LLVM options
#   ninja jitkc_robust_fuzz            fuzzer, 10 minutes (python tests/robust/fuzz.py for options)
#   ninja jitkc_robust_regressions     every crash/hang input found so far must now be diagnosed
#   ninja jitkc_robust_determinism     byte-identical code objects across processes + latency stats
add_executable(jitkc_robust_concurrency EXCLUDE_FROM_ALL tests/robust/concurrency.cpp)
target_link_libraries(jitkc_robust_concurrency PRIVATE jitkc Threads::Threads)
#   ninja jitkc_robust_option_isolation && jitkc_robust_option_isolation <kernels-dir>
add_executable(jitkc_robust_option_isolation EXCLUDE_FROM_ALL tests/robust/option_isolation.cpp)
target_link_libraries(jitkc_robust_option_isolation PRIVATE jitkc ${JITKC_LLVM_LIBS})
target_include_directories(jitkc_robust_option_isolation SYSTEM PRIVATE ${JITKC_LLVM_INCLUDE_DIR})
if(Python3_FOUND)
  set(_jitkc_robust ${CMAKE_CURRENT_SOURCE_DIR}/tests/robust)
  add_custom_target(jitkc_robust_fuzz
    COMMAND nice -n 10 Python3::Interpreter ${_jitkc_robust}/fuzz.py ${CMAKE_CURRENT_BINARY_DIR} --seconds 600
    DEPENDS jitkc COMMENT "Fuzzing the compiler for 10 minutes" USES_TERMINAL)
  add_custom_target(jitkc_robust_regressions
    COMMAND nice -n 10 Python3::Interpreter ${_jitkc_robust}/fuzz.py ${CMAKE_CURRENT_BINARY_DIR} --regressions
    COMMAND nice -n 10 Python3::Interpreter ${_jitkc_robust}/fuzz.py ${CMAKE_CURRENT_BINARY_DIR} --intrinsic-matrix
    DEPENDS jitkc COMMENT "Replaying fuzz regressions and the intrinsic matrix" USES_TERMINAL)
  add_custom_target(jitkc_robust_determinism
    COMMAND nice -n 10 Python3::Interpreter ${_jitkc_robust}/determinism.py ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS jitkc COMMENT "Checking byte-identical compiles across processes" USES_TERMINAL)
endif()

if(JITKC_BUILD_TESTS)
  # Worker tests (CPU only): fault injection, equivalence, concurrency, fallback, host death, overhead.
  # jitkc-worker-testfaults is the only build that acts on a request's test fault, and only with
  # JITKC_WORKER_TEST_FAULTS=1 in its environment; it is never installed.
  add_executable(jitkc-worker-testfaults tools/jitkc_worker.cpp)
  target_link_libraries(jitkc-worker-testfaults PRIVATE jitkc_compiler)
  target_compile_definitions(jitkc-worker-testfaults PRIVATE JITKC_WORKER_TEST_FAULTS=1)
  jitkc_worker_dll_loading(jitkc-worker-testfaults)
  add_executable(jitkc_test_worker tests/worker/test_worker.cpp)
  target_link_libraries(jitkc_test_worker PRIVATE jitkc_compiler)
  add_dependencies(jitkc_test_worker jitkc-worker jitkc-worker-testfaults)
  if(WIN32)
    # The test compiles in process too, importing comgr: Windows looks for it in the executable's directory
    # before System32, where the AMD driver installs an older amd_comgr.dll of the same name. A host build (the
    # hip kernel provider) stages it into its bin directory, where jitkc's executables go, with
    # stage_shadowed_rocm_dlls (dnn-providers/cmake/WindowsDllStaging.cmake); a standalone build copies it.
    if(TARGET stage_shadowed_rocm_dlls)
      add_dependencies(jitkc_test_worker stage_shadowed_rocm_dlls)
    else()
      add_custom_command(TARGET jitkc_test_worker POST_BUILD
                         COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:amd_comgr>
                                 $<TARGET_FILE_DIR:jitkc_test_worker>
                         COMMENT "Copying the SDK's comgr beside jitkc_test_worker")
    endif()
  endif()
  # jitkc-std byte-identity harness, tier 1 (CPU only): front end to BIR, no LLVM (tests/std/bir_dump.cpp).
  add_executable(jitkc_bir_dump tests/std/bir_dump.cpp)
  target_link_libraries(jitkc_bir_dump PRIVATE jitkc_compiler)
endif()

# CTest registration (labels nogpu / gpu / slow / worker / kb) and the jitkc_check_kb target. Every test in this
# directory and below also carries the label jitkc, so a host build selects them with `-L jitkc`.
set_property(DIRECTORY APPEND PROPERTY LABELS jitkc)
include(cmake/JitkcTesting.cmake)
include(cmake/JitkcTests.cmake)

# Example programs for the C API (docs/c-api.md). They need HIP, so they build with the tests.
if(JITKC_BUILD_TESTS)
  add_subdirectory(examples)
endif()

# The kernel trees, each written as a separate project against the jitkc package interface.
if(JITKC_BUILD_TESTS AND JITKC_BUILD_KERNEL_TREES)
  foreach(_tree kernels ported)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${_tree}/CMakeLists.txt)
      add_subdirectory(${_tree})
    endif()
  endforeach()
endif()
