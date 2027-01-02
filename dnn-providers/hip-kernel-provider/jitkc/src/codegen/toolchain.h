// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// The code generator's two external libraries, LLVM (C API only) and amd-comgr (the final link only):
// their identity for the content key, comgr's pinned environment, and the comgr link itself.
// No LLVM or comgr header leaks out of this header.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace jitkc::codegen::toolchain
{

// Pins comgr's environment in this process, once, before its first comgr call: removes every
// AMD_COMGR_* variable (comgr reads them to enable a disk cache, keep temporary files, redirect its
// logs to stdout or a file, add verbose log lines or time statistics) and LLVM_PATH (where comgr's
// driver looks for its tools), then sets AMD_COMGR_CACHE=0. comgr reads each variable once, on first
// use. link() calls it. In the compile worker it finds nothing to change: the host builds the
// worker's environment that way (proc::workerEnvironment); it matters for the in-process compiles of
// tests.
void pinComgrEnvironment();

// "comgr <major>.<minor> (<library build id>)". Part of the toolchain identity in every content key.
const std::string& comgrIdentity();

// "<major>.<minor>.<patch> (<library build id>)" of the LLVM library the code generator calls (libLLVM.so,
// LLVM-C.dll).
const std::string& llvmIdentity();

// True when comgr runs on this process's LLVM library (libamd_comgr.so depends on libLLVM.so, as in
// TheRock's LLVM 23 Linux SDKs) rather than its own copy (Windows, where amd_comgr.dll links LLVM statically
// and jitkc calls LLVM-C.dll; TheRock's LLVM 24 Linux SDKs, whose libamd_comgr.so links LLVM statically). comgr
// resets every LLVM option to its default before each job it runs, so on a shared library a link
// also clears the options an earlier compile applied. The compile worker does not depend on this
// (it exits after any compile that applied options); in-process test tools use it to know whether
// they may compile again (codegen/backend.cpp).
bool comgrSharesLlvm();

// The options link() gives comgr's link driver. -fno-rtlib-add-rpath: clang's driver otherwise adds its
// runtime-library directories (<llvm>/lib/clang/<n>/lib/amdgpu-amd-amdhsa, <llvm>/lib/amdgpu-amd-amdhsa) as
// -rpath, so every code object carried a DT_RUNPATH naming the SDK's install path (a build-machine path, and
// bytes that depended on where the SDK was installed; a code object has no DT_NEEDED for it to serve). Part of
// the toolchain identity in every content key (backend.cpp), so an object linked with other options is never
// served for these.
inline constexpr std::array<const char*, 1> LINK_OPTIONS = {"-fno-rtlib-add-rpath"};

// Links one relocatable object into an executable code object with comgr's
// AMD_COMGR_ACTION_LINK_RELOCATABLE_TO_EXECUTABLE (lld inside comgr; no device libraries; the options
// LINK_OPTIONS). Serialized per process. Returns an empty string on success, or a diagnostic that starts
// with "link: ".
std::string link(const std::vector<uint8_t>& relocatable,
                 const std::string& target,
                 std::vector<uint8_t>& codeObject);

} // namespace jitkc::codegen::toolchain
