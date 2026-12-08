// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Optimized module -> relocatable (+ ISA) with the LLVM C API, then comgr's link action -> code object,
// then the code object's metadata note -> launch metadata JSON. The back half reproduces what
// comgr's in-process `clang -cc1 -O3 -x ir` job produced; the link is comgr's own.
#include "codegen/backend.h"
#include "codegen/amdgpu_metadata.h"
#include "codegen/toolchain.h"
#include "core/env.h"
#include "core/phase.h"
#include "desc/descriptor.h"

#include <llvm-c/BitReader.h>
#include <llvm-c/BitWriter.h>
#include <llvm-c/Core.h>
#include <llvm-c/Support.h>
#include <llvm-c/Target.h>
#include <llvm-c/TargetMachine.h>
#include <llvm-c/Transforms/PassBuilder.h>

#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <map>
#include <mutex>

namespace jitkc::codegen
{

namespace backend
{

namespace
{

double msSince(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::mutex& optionsMutex()
{
    static std::mutex s_m;
    return s_m;
}

std::string takeMessage(char* m, const char* fallback)
{
    std::string s = (m != nullptr) ? m : fallback;
    LLVMDisposeMessage(m);
    return s;
}

std::string takeError(LLVMErrorRef err)
{
    char* m = LLVMGetErrorMessage(err);
    std::string s = (m != nullptr) ? m : "unknown LLVM error";
    LLVMDisposeErrorMessage(m);
    return s;
}

void diagHandler(LLVMDiagnosticInfoRef di, void* user)
{
    if(LLVMGetDiagInfoSeverity(di) != LLVMDSError)
    {
        return;
    }
    auto* errs = static_cast<std::string*>(user);
    *errs += (errs->empty() ? "" : "; ") + takeMessage(LLVMGetDiagInfoDescription(di), "error");
}

// Set when this process applied LLVM options (jitkc.llvm_option, JITKC_LLVM_ARGS): `ever` for good, `live`
// until something is known to have reset them (a comgr link on a shared LLVM library).
std::atomic<bool> gOptionsEver{false};
std::atomic<bool> gOptionsLive{false};

uint64_t le(const uint8_t* p, int n)
{
    uint64_t v = 0;
    for(int i = n - 1; i >= 0; --i)
    {
        v = (v << 8) | p[i];
    }
    return v;
}

// The link, through comgr's LINK_RELOCATABLE_TO_EXECUTABLE action (the lld command line clang's
// AMDGPU toolchain builds, with --threads=1 and no run path). The input is the relocatable LLVM
// just emitted in this process; it is still checked, so a damaged object is a diagnostic here and
// never reaches the linker (whose fatal errors end the process).
std::string comgrLink(const std::vector<uint8_t>& relocatable,
                      const std::string& target,
                      std::vector<uint8_t>& codeObject)
{
    if(const auto e = desc::parseTargetFeatures(target); !e.empty())
    {
        return "link: " + e;
    }
    {
        ElfInfo info;
        if(const auto e = readElfHeader(relocatable.data(), relocatable.size(), info); !e.empty())
        {
            return "link: input " + e;
        }
        if(info.type != 1)
        {
            return "link: input is not a relocatable object";
        }
        const uint8_t* d = relocatable.data();
        const uint64_t shoff = le(d + 40, 8);
        const uint64_t shentsize = le(d + 58, 2);
        const uint64_t shnum = le(d + 60, 2);
        if((shnum != 0u)
           && (shentsize < 64 || shoff > relocatable.size()
               || shentsize * shnum > relocatable.size() - shoff))
        {
            return "link: input section header table goes past the end of the file";
        }
    }
    // A comgr job on this process's LLVM resets every LLVM option: never while a compile is inside
    // its code generation.
    const OptionsGuard guard(OptionsGuard::Use::LINK);
    return toolchain::link(relocatable, target, codeObject);
}

} // namespace

OptionsGuard::OptionsGuard(Use use)
    : _lock(optionsMutex())
    , _use(use)
{
}

OptionsGuard::~OptionsGuard()
{
    // comgr clears every LLVM option before each job it runs; when it runs on this process's LLVM
    // the link has reset whatever an earlier compile applied.
    if(_use == Use::LINK && toolchain::comgrSharesLlvm())
    {
        gOptionsLive = false;
    }
}

std::string optionsRefusal()
{
    if(!gOptionsLive)
    {
        return {};
    }
    return "codegen: LLVM options set by an earlier compile in this process (jitkc.llvm_option or "
           "JITKC_LLVM_ARGS) may "
           "still be in effect, and LLVM cannot reset them; compile in a fresh process "
           "(jitkc-worker "
           "exits after "
           "such a compile and the host starts a new one)";
}

bool optionsEverApplied()
{
    return gOptionsEver;
}

void applyOptions([[maybe_unused]] const OptionsGuard& held,
                  const std::vector<std::string>& options)
{
    if(options.empty())
    {
        return;
    }
    gOptionsEver = true;
    gOptionsLive = true;
    // One argv per option, as comgr's -mllvm parsing did. LLVMParseCommandLineOptions reports
    // errors to a null stream and never exits; jitkc.llvm_option allow-lists names and values.
    for(const std::string& o : options)
    {
        const std::array<const char*, 2> argv = {"jitkc", o.c_str()};
        LLVMParseCommandLineOptions(static_cast<int>(argv.size()), argv.data(), nullptr);
    }
}

void applyCommandLine([[maybe_unused]] const OptionsGuard& held,
                      const std::vector<std::string>& words)
{
    if(words.empty())
    {
        return;
    }
    gOptionsEver = true;
    gOptionsLive = true;
    std::vector<const char*> argv;
    argv.reserve(words.size() + 1);
    argv.push_back("jitkc");
    for(const std::string& w : words)
    {
        argv.push_back(w.c_str());
    }
    LLVMParseCommandLineOptions(static_cast<int>(argv.size()), argv.data(), nullptr);
}

std::vector<uint8_t> writeBitcode(LLVMModuleRef mod)
{
    // LLVM's bitcode writer keeps use-list order when its preserve-bc-uselistorder option has been
    // given (the C API has no parameter for it). Set before every write, with the same value in every
    // compile, so it holds whatever reset LLVM's options in between; it changes only what bitcode
    // records, never code generation.
    const std::array<const char*, 2> argv = {"jitkc", "-preserve-bc-uselistorder=true"};
    LLVMParseCommandLineOptions(static_cast<int>(argv.size()), argv.data(), nullptr);
    LLVMMemoryBufferRef buf = LLVMWriteBitcodeToMemoryBuffer(mod);
    const char* p = LLVMGetBufferStart(buf);
    std::vector<uint8_t> bytes(p, p + LLVMGetBufferSize(buf));
    LLVMDisposeMemoryBuffer(buf);
    return bytes;
}

const std::vector<std::string>& debugLlvmArgs()
{
    static const std::vector<std::string> s_words = [] {
        std::vector<std::string> w;
        if(const std::optional<std::string> value = getEnv("JITKC_LLVM_ARGS"))
        {
            const char* env = value->c_str();
            std::string cur;
            for(const char* c = env;; ++c)
            {
                if(*c == ' ' || *c == 0)
                {
                    if(!cur.empty())
                    {
                        w.push_back(cur);
                    }
                    cur.clear();
                    if(*c == 0)
                    {
                        break;
                    }
                }
                else
                {
                    cur += *c;
                }
            }
        }
        return w;
    }();
    return s_words;
}

namespace
{

// The back half on one parsed module: the internalize invariant, the backend's O3, then the object
// (isa = false) or the ISA text (isa = true) into out. Consumes nothing; the caller owns mod.
std::string runBackend(LLVMModuleRef mod,
                       LLVMTargetRef tgt,
                       const std::string& target,
                       const std::string& cpu,
                       const std::string& features,
                       bool isa,
                       const std::string& llvmErrors,
                       Output& out)
{
    std::string diag;
    // comgr's object job added -mllvm -amdgpu-internalize-symbols (internalize every non-kernel
    // definition, then GlobalDCE). On a jitkc module that is a no-op: the only definitions
    // are the kernel (an entry point, always kept) and internal LDS globals. Checked, so it stays
    // a no-op and needs no process-global option.
    for(LLVMValueRef f = LLVMGetFirstFunction(mod); (f != nullptr) && diag.empty();
        f = LLVMGetNextFunction(f))
    {
        if((LLVMIsDeclaration(f) == 0) && LLVMGetFunctionCallConv(f) != LLVMAMDGPUKERNELCallConv
           && LLVMGetLinkage(f) != LLVMInternalLinkage && LLVMGetLinkage(f) != LLVMPrivateLinkage)
        {
            diag = "codegen: module defines an externally visible non-kernel function";
        }
    }
    for(LLVMValueRef g = LLVMGetFirstGlobal(mod); (g != nullptr) && diag.empty();
        g = LLVMGetNextGlobal(g))
    {
        if((LLVMIsDeclaration(g) == 0) && LLVMGetLinkage(g) != LLVMInternalLinkage
           && LLVMGetLinkage(g) != LLVMPrivateLinkage)
        {
            diag = "codegen: module defines an externally visible global";
        }
    }
    LLVMTargetMachineRef tm = nullptr;
    if(diag.empty())
    {
        tm = LLVMCreateTargetMachine(tgt,
                                     targetTriple(cpu).c_str(),
                                     cpu.c_str(),
                                     machineFeatures(features).c_str(),
                                     LLVMCodeGenLevelAggressive,
                                     LLVMRelocPIC,
                                     LLVMCodeModelDefault);
        if(tm == nullptr)
        {
            diag = "codegen: cannot create a target machine for " + target;
        }
    }
    if(diag.empty())
    {
        // clang -cc1 -O3 on IR input: the default O3 pipeline with loop + SLP vectorization and
        // unrolling on (-vectorize-loops -vectorize-slp), no merge-functions.
        LLVMPassBuilderOptionsRef po = LLVMCreatePassBuilderOptions();
        LLVMPassBuilderOptionsSetLoopVectorization(po, 1);
        LLVMPassBuilderOptionsSetSLPVectorization(po, 1);
        LLVMPassBuilderOptionsSetLoopUnrolling(po, 1);
        LLVMPassBuilderOptionsSetLoopInterleaving(po, 1);
        LLVMPassBuilderOptionsSetMergeFunctions(po, 0);
        setPhase("LLVM backend optimization (O3)");
        const auto t0 = std::chrono::steady_clock::now();
        if(LLVMErrorRef e = LLVMRunPasses(mod, "default<O3>", tm, po))
        {
            diag = "codegen: backend optimization failed: " + takeError(e);
        }
        out.backO3Ms = msSince(t0);
        LLVMDisposePassBuilderOptions(po);
    }
    const auto tCodegen = std::chrono::steady_clock::now();
    if(diag.empty())
    {
        setPhase(isa ? "LLVM code generation (ISA text)" : "LLVM code generation");
        LLVMSetTargetMachineAsmVerbosity(tm, 1); // clang -S default (comments as comgr's ISA had)
        LLVMMemoryBufferRef obj = nullptr;
        char* msg = nullptr;
        if(LLVMTargetMachineEmitToMemoryBuffer(
               tm, mod, isa ? LLVMAssemblyFile : LLVMObjectFile, &msg, &obj)
           != 0)
        {
            diag = "codegen: " + takeMessage(msg, "emission failed");
        }
        else if(!llvmErrors.empty())
        {
            diag = "codegen: " + llvmErrors;
        }
        else
        {
            const char* p = LLVMGetBufferStart(obj);
            if(isa)
            {
                out.isa.assign(p, LLVMGetBufferSize(obj));
            }
            else
            {
                out.relocatable.assign(p, p + LLVMGetBufferSize(obj));
            }
        }
        if(obj != nullptr)
        {
            LLVMDisposeMemoryBuffer(obj);
        }
    }
    out.codegenMs = msSince(tCodegen);
    if(tm != nullptr)
    {
        LLVMDisposeTargetMachine(tm);
    }
    return diag;
}

} // namespace

std::string codegenModule(LLVMModuleRef mod,
                          const std::string& llvmErrors,
                          const std::string& target,
                          bool keepIsa,
                          const std::vector<std::string>& llvmOptions,
                          OptionsGuard& guard,
                          Output& out)
{
    std::string cpu;
    std::string features;
    if(const auto e = desc::parseTargetFeatures(target, &cpu, &features); !e.empty())
    {
        return "codegen: " + e;
    }
    LLVMTargetRef tgt = nullptr;
    char* err = nullptr;
    if(LLVMGetTargetFromTriple(targetTriple(cpu).c_str(), &tgt, &err) != 0)
    {
        return "codegen: " + takeMessage(err, "no AMDGPU target");
    }
    applyOptions(guard, llvmOptions);
    // The ISA run needs a module the object run has not lowered: a bitcode copy, parsed again in a
    // context of its own (writeBitcode keeps use-list order, so the ISA text is the object's code).
    std::vector<uint8_t> isaBitcode;
    if(keepIsa)
    {
        isaBitcode = writeBitcode(mod);
    }
    std::string diag = runBackend(mod, tgt, target, cpu, features, false, llvmErrors, out);
    if(diag.empty() && keepIsa)
    {
        LLVMContextRef ctx = LLVMContextCreate();
        std::string isaErrors;
        LLVMContextSetDiagnosticHandler(ctx, diagHandler, &isaErrors);
        LLVMMemoryBufferRef buf = LLVMCreateMemoryBufferWithMemoryRange(
            reinterpret_cast<const char*>(isaBitcode.data()), isaBitcode.size(), "kernel.bc", 0);
        LLVMModuleRef isaMod = nullptr;
        if(LLVMParseBitcodeInContext2(ctx, buf, &isaMod) != 0)
        {
            diag = "codegen: cannot read the module copy for the ISA";
        }
        LLVMDisposeMemoryBuffer(buf);
        if(diag.empty())
        {
            // The phase times describe the object run that ships, not this side run.
            const double backO3Ms = out.backO3Ms;
            const double codegenMs = out.codegenMs;
            diag = runBackend(isaMod, tgt, target, cpu, features, true, isaErrors, out);
            out.backO3Ms = backO3Ms;
            out.codegenMs = codegenMs;
        }
        if(isaMod != nullptr)
        {
            LLVMDisposeModule(isaMod);
        }
        LLVMContextDispose(ctx);
    }
    return diag;
}

std::string linkAndReadMetadata(const std::string& target, Output& out)
{
    setPhase("comgr link");
    if(auto e = comgrLink(out.relocatable, target, out.codeObject); !e.empty())
    {
        return e;
    }
    setPhase("code object metadata");
    if(const auto e = kernelsMetadataJson(out.codeObject, out.metadataJson); !e.empty())
    {
        return "codegen: " + e;
    }
    return {};
}

namespace
{

// "gfx942" -> "9.42", "gfx90a" -> "9.0a", "gfx1151" -> "11.51", "gfx11-generic" -> "11",
// "gfx9-4-generic" -> "9.4" (the subarch names of LLVM 24's AMDGPU triples); empty when `cpu` has
// neither form.
std::string versionedSubArch(const std::string& cpu)
{
    if(!cpu.starts_with("gfx"))
    {
        return {};
    }
    std::string body = cpu.substr(3);
    const std::string gen = "-generic";
    if(body.size() > gen.size() && body.ends_with(gen))
    {
        body = body.substr(0, body.size() - gen.size());
        for(char& c : body)
        {
            if(c == '-')
            {
                c = '.';
            }
        }
        return body;
    }
    if(body.size() < 3)
    {
        return {};
    }
    for(const char c : body)
    {
        if(std::isalnum(static_cast<unsigned char>(c)) == 0)
        {
            return {};
        }
    }
    return body.substr(0, body.size() - 2) + "." + body.substr(body.size() - 2);
}

} // namespace

std::string targetTriple(const std::string& cpu)
{
    static std::mutex s_m;
    static std::map<std::string, std::string> s_cache;
    const std::lock_guard<std::mutex> lock(s_m);
    if(const auto it = s_cache.find(cpu); it != s_cache.end())
    {
        return it->second;
    }
    std::string triple = "amdgcn-amd-amdhsa";
    if(const std::string sub = versionedSubArch(cpu); !sub.empty())
    {
        const std::string v = "amdgpu" + sub + "-amd-amdhsa";
        LLVMTargetRef tgt = nullptr;
        char* err = nullptr;
        if(LLVMGetTargetFromTriple(v.c_str(), &tgt, &err) == 0)
        {
            triple = v;
        }
        LLVMDisposeMessage(err);
    }
    s_cache.emplace(cpu, triple);
    return triple;
}

unsigned llvmMajor()
{
    static const unsigned s_major = [] {
        unsigned maj = 0;
        unsigned min = 0;
        unsigned pat = 0;
        LLVMGetVersion(&maj, &min, &pat);
        return maj;
    }();
    return s_major;
}

std::string machineFeatures(const std::string& features)
{
    return llvmMajor() >= 24 ? std::string() : features;
}

void setTargetIdModuleFlags(LLVMModuleRef mod, const std::string& features)
{
    if(llvmMajor() < 24)
    {
        return;
    }
    LLVMContextRef ctx = LLVMGetModuleContext(mod);
    size_t pos = 0;
    while(pos < features.size())
    {
        const size_t next = features.find(',', pos);
        std::string f
            = features.substr(pos, next == std::string::npos ? std::string::npos : next - pos);
        pos = next == std::string::npos ? features.size() : next + 1;
        if(f.size() < 2 || (f[0] != '+' && f[0] != '-'))
        {
            continue;
        }
        const std::string key = "amdgpu." + f.substr(1);
        if(LLVMGetModuleFlag(mod, key.c_str(), key.size()) != nullptr)
        {
            continue;
        }
        LLVMMetadataRef v = LLVMValueAsMetadata(
            LLVMConstInt(LLVMInt32TypeInContext(ctx), f[0] == '+' ? 1 : 0, 0));
        LLVMAddModuleFlag(mod, LLVMModuleFlagBehaviorError, key.c_str(), key.size(), v);
    }
}

const char* ignoreDenormalMdKind()
{
    return llvmMajor() >= 24 ? "atomic.ignore.denormal.mode" : "amdgpu.ignore.denormal.mode";
}

} // namespace backend

// The compile pipeline's shape: emission round trip (AutoUpgrade) through bitcode, front O3,
// in-memory hand-off, back O3, comgr link. Bump on any change that alters bytes for the same libraries.
const char* const PIPELINE = "upgrade-rt=bc,handoff=memory,o3x2,link=comgr";

const std::string& toolchainVersion()
{
    // "llvm 23.0.0 (build-id <hex>) comgr 3.0 (build-id <hex>) pipeline <shape>": the LLVM library that
    // generates code and the comgr library that links it, each with its version and the build id of
    // the exact binary loaded, and the pipeline shape (the same libraries give other bytes through
    // another hand-off, so artifacts cached under an older shape are never served).
    static const std::string s_v = "llvm " + toolchain::llvmIdentity() + " "
                                   + toolchain::comgrIdentity() + " pipeline " + PIPELINE;
    return s_v;
}

bool llvmOptionsApplied()
{
    return backend::optionsEverApplied();
}

std::string link(const std::vector<uint8_t>& relocatable,
                 const std::string& target,
                 std::vector<uint8_t>& codeObject)
{
    return backend::comgrLink(relocatable, target, codeObject);
}

} // namespace jitkc::codegen
