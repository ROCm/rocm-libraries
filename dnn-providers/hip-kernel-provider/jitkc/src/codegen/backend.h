// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Internal to codegen: optimized module -> relocatable (+ ISA) through LLVM-C, then comgr -> code object.
#pragma once

#include "codegen/codegen.h"

#include <llvm-c/Types.h>

#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace jitkc::codegen::backend
{

// LLVM command-line options are process-global, and LLVM's C API can set them
// (LLVMParseCommandLineOptions) but never reset them. A compile takes this guard, which serializes
// jitkc's LLVM work in the process (links take it too: comgr may reset options, see
// toolchain::comgrSharesLlvm). A compile that applies options (a kernel's jitkc.llvm_option, the
// JITKC_LLVM_ARGS debug aid) marks the process: the compile worker then exits after its reply and the
// host starts a fresh one, so no compile ever sees another compile's options. An in-process compile
// (test tools only) refuses to start while options from an earlier compile may still be set
// (optionsRefusal).
class OptionsGuard
{
public:
    enum class Use
    {
        COMPILE,
        LINK,
    };
    explicit OptionsGuard(Use use);
    ~OptionsGuard();
    OptionsGuard(const OptionsGuard&) = delete;
    OptionsGuard& operator=(const OptionsGuard&) = delete;

private:
    std::unique_lock<std::mutex> _lock;
    Use _use;
};

// Parses `-name=value` options into LLVM's global option table (for the rest of the process).
// `held` is the caller's guard: options are only ever applied under one.
void applyOptions(const OptionsGuard& held, const std::vector<std::string>& options);
// The same for one command line of words (the JITKC_LLVM_ARGS form: "-opt value" pairs allowed).
void applyCommandLine(const OptionsGuard& held, const std::vector<std::string>& words);

// Empty when a compile may start in this process; otherwise why not (LLVM options set by an earlier
// compile may still be in effect). Call under an OptionsGuard.
std::string optionsRefusal();

// True once a compile in this process applied LLVM options.
bool optionsEverApplied();

// The module as bitcode (LLVMWriteBitcodeToMemoryBuffer). Its use-list order is not reliably recorded:
// with -preserve-bc-uselistorder set, LLVM 24's C API writer leaves it out in a process's first compile
// (and always in a standalone program) and records it in a worker's later compiles; without it
// LLVMParseBitcodeInContext2 gives each value the reader's order. The order reaches the binary
// (instruction selection, scheduling and register allocation walk use lists), so a bitcode or
// LLVMCloneModule copy of an optimized module can compile to other code than the module itself;
// reading the same bytes again gives the same order.
std::vector<uint8_t> writeBitcode(LLVMModuleRef mod);

// JITKC_LLVM_ARGS split into words: empty when unset, and in secure execution (it sets code generator options
// outside jitkc.llvm_option's allow-list). `secure` is for tests.
std::vector<std::string> readLlvmArgs(bool secure);
// readLlvmArgs for this process, read once. Debug aid only. The words are part of toolchainVersion(), so they
// are part of every content key this process gives.
const std::vector<std::string>& debugLlvmArgs();

// The backend half of a compile, run under the caller's guard on a module already in memory (the
// caller owns mod and its context; the module is lowered in place): applies the kernel's LLVM
// options and emits the relocatable object from the optimized module into out.relocatable. No
// optimization pipeline runs here; the module's one O3 ran in llvm_emit.cpp. No bitcode hand-off, so
// the module keeps the use-list order the optimizer left.
// llvmErrors is the string the module's context diagnostic handler appends to.
std::string codegenModule(LLVMModuleRef mod,
                          const std::string& llvmErrors,
                          const std::string& target,
                          const std::vector<std::string>& llvmOptions,
                          OptionsGuard& guard,
                          Output& out);
// The same back half on a module made the way the object's module was (llvm_emit.cpp, IsaModule),
// after codegenModule (its LLVM options still in effect), emitting LLVM's annotated listing into
// out.isa instead of an object.
std::string codegenIsa(LLVMModuleRef mod,
                       const std::string& llvmErrors,
                       const std::string& target,
                       Output& out);

// The target triple a compile for processor `cpu` ("gfx942", "gfx11-generic") uses: the triple clang
// and comgr use for that processor. LLVM 24 gives every AMDGPU processor a versioned triple
// ("amdgpu9.42-amd-amdhsa" for gfx942, "amdgpu11-amd-amdhsa" for gfx11-generic): its driver and comgr
// override a module's "amdgcn-amd-amdhsa" with it, and the triple reaches the binary (subtarget
// defaults, the code object's amdhsa.target). When the loaded LLVM has no AMDGPU target for the
// versioned spelling (LLVM 23 and older), the unversioned "amdgcn-amd-amdhsa". Cached per processor.
std::string targetTriple(const std::string& cpu);

// The major version of the LLVM library this process runs on.
unsigned llvmMajor();

// The target-id features ("+sramecc,-xnack", desc::parseTargetFeatures): LLVM 24 takes them as module
// flags ("amdgpu.sramecc", "amdgpu.xnack": i32 0 or 1, behavior Error, as clang emits them) and rejects
// them as subtarget features; LLVM 23 and older take them as subtarget features.
// machineFeatures: the feature string for LLVMCreateTargetMachine (empty on LLVM 24).
std::string machineFeatures(const std::string& features);
// setTargetIdModuleFlags: on LLVM 24, adds the module flags `mod` does not have yet; no-op on LLVM 23.
void setTargetIdModuleFlags(LLVMModuleRef mod, const std::string& features);

// The metadata kind that lets a float atomic ignore the denormal mode: "atomic.ignore.denormal.mode"
// on LLVM 24, which renamed it, else "amdgpu.ignore.denormal.mode".
const char* ignoreDenormalMdKind();

// Links one compile's relocatable into out.codeObject and reads out.metadataJson from it.
std::string linkAndReadMetadata(const std::string& target, Output& out);

} // namespace jitkc::codegen::backend
