// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jitkc-worker: the compile worker process.
//
// Reads compile requests from its channel and writes results to it (worker/protocol.h), one compile
// at a time. The channel is a descriptor of its own (--channel=N), never stdin or stdout: stdout is
// pointed at stderr at start, so anything a library prints lands in the log. Every compile runs here:
// the C API library's and jitkc's. The host (worker/client.cpp) starts it lazily, keeps it alive, kills
// it on a deadline and replaces it after any failure.
//
// Loading: on Windows the code generator's DLLs, comgr and LLVM-C.dll (JITKC_WORKER_DLLS, delay-loaded), are
// loaded by absolute path before anything uses them (proc::loadWorkerLibraries); on Linux the worker's RUNPATH
// names the SDK's library directories.
//
// Failure containment: the process boundary. The worker uses LLVM through its C API only, so it
// recovers from nothing in process:
//   - LLVM fatal errors (report_fatal_error) reach the handler installed with
//     LLVMInstallFatalErrorHandler, which replies with the diagnostic for the request in flight and
//     exits;
//   - a signal (SIGSEGV, SIGABRT, ...) ends the process; the host reads the cause from the exit status;
//   - operator new failing under the host's memory cap releases a 16 MiB reserve and throws
//     std::bad_alloc, so the compile unwinds and a reply naming the phase is built; failing again ends
//     the process with the out-of-memory exit code the host knows;
//   - a fatal error inside comgr's linker ends the process (comgr's lld exits on its fatal errors);
//     the link's input is checked first (codegen/backend.cpp), so only an internal error gets there;
//   - after any failure, and after any compile that applied LLVM options (jitkc.llvm_option,
//     JITKC_LLVM_ARGS: LLVM cannot reset them), the worker replies and exits, and the host starts a
//     fresh worker for the next request.
// comgr's environment is the one the host built (proc::workerEnvironment): no AMD_COMGR_* variable
// from the host's environment, and AMD_COMGR_CACHE=0.
//
// Test builds (jitkc-worker-testfaults, JITKC_WORKER_TEST_FAULTS) also act on a request's fault field,
// and only with JITKC_WORKER_TEST_FAULTS=1 in their environment. The production build refuses any
// request that carries one.
#include "codegen/codegen.h"
#include "core/compiler.h"
#include "core/env.h"
#include "core/phase.h"
#include "core/sanitizers.h"
#include "worker/process.h"
#include "worker/protocol.h"

#include <nlohmann/json.hpp>

#include <llvm-c/Core.h>
#include <llvm-c/ErrorHandling.h>
#include <llvm-c/Target.h>
#include <llvm-c/TargetMachine.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <thread>

#if JITKC_WORKER_TEST_FAULTS
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h> // first: SetUnhandledExceptionFilter

#include <io.h>
#else
#include <unistd.h>
#endif
#endif

#ifndef JITKC_WORKER_TEST_FAULTS
#define JITKC_WORKER_TEST_FAULTS 0
#endif

namespace
{

using namespace jitkc;
using namespace jitkc::worker;
using Clock = std::chrono::steady_clock;

constexpr int EXIT_OUT_OF_MEMORY = 86; // also known to the host (client.cpp)
// The worker's own exit after a failure it cannot recover from (the host gone, a protocol error, an LLVM
// fatal error). Not 3: on Windows the C runtime's abort() exits with 3, and the host would classify this
// exit as an abort there and as a crash on Linux. 70 is sysexits.h's EX_SOFTWARE.
constexpr int EXIT_AFTER_FAILURE = 70;

void* gReserve = nullptr;
bool gReserveUsed = false;
uint64_t gMemoryCap = 0;

// The request being compiled, for the fatal-error handler's reply (one compile at a time).
bool gInCompile = false;
uint64_t gCurrentId = 0;
std::string gCurrentKey;

void releaseReserve()
{
    if(gReserve != nullptr)
    {
        std::free(gReserve);
        gReserve = nullptr;
        gReserveUsed = true;
    }
}

// "in phase <phase> (peak RSS N MiB, address space M MiB)" ("private commit" on Windows): where the memory
// went, for the out-of-memory diagnostics. Allocation-free (a new-handler calls it).
const char* memoryContext()
{
    static std::array<char, 256> s_buf{};
    std::snprintf(s_buf.data(),
                  s_buf.size(),
                  "in phase %s (peak RSS %llu MiB, %s %llu MiB)",
                  jitkc::currentPhase(),
                  static_cast<unsigned long long>(proc::maxRssKb() >> 10),
                  proc::memorySizeName(),
                  static_cast<unsigned long long>(proc::addressSpaceKb() >> 10));
    return s_buf.data();
}

// operator new failed: the first time, release the reserve and throw std::bad_alloc, which unwinds to
// the compile's handler, and the reserve then pays for the reply (its diagnostic names the phase).
// Again (memory ran out while replying): note the phase on stderr, send the out-of-memory reply encoded
// when the request arrived (gOomFrame: no allocation), and end the process with the code the host reads as
// out of memory. The reply is what the host classifies by: a host whose SIGCHLD is SIG_IGN cannot reap
// the worker, so it never sees the exit code.
std::array<char, 256> gOomAt{}; // memoryContext() when operator new first failed
std::vector<uint8_t>
    gOomFrame; // the request in flight's out-of-memory reply; empty when none is due

void newHandler()
{
    if(gReserve != nullptr)
    {
        std::snprintf(gOomAt.data(), gOomAt.size(), "%s", memoryContext());
        releaseReserve();
        throw std::bad_alloc();
    }
    std::array<char, 320> line{};
    const int n = std::snprintf(
        line.data(), line.size(), "jitkc-worker: out of memory %s\n", memoryContext());
    if(n > 0)
    {
        std::fwrite(
            line.data(), 1, std::min<size_t>(static_cast<size_t>(n), line.size() - 1), stderr);
    }
    if(!gOomFrame.empty())
    {
        proc::writeChannel(gOomFrame.data(), gOomFrame.size());
    }
    proc::quickExit(EXIT_OUT_OF_MEMORY);
}

bool faultsArmed()
{
#if JITKC_WORKER_TEST_FAULTS
    const auto v = jitkc::getEnv("JITKC_WORKER_TEST_FAULTS");
    return v && *v == "1";
#else
    return false;
#endif
}

void send(const std::vector<uint8_t>& frame)
{
    if(!proc::writeChannel(frame.data(), frame.size()))
    {
        proc::quickExit(EXIT_AFTER_FAILURE); // the host is gone
    }
}

[[noreturn]] void protocolError(uint64_t id, const std::string& e)
{
    ResultMsg r;
    r.id = id;
    r.stage = static_cast<uint64_t>(Stage::WORKER);
    r.failure = static_cast<uint64_t>(Failure::PROTOCOL);
    r.diag = "compile worker: protocol: " + e;
    r.exiting = 1;
    send(encodeResult(r));
    proc::quickExit(EXIT_AFTER_FAILURE);
}

// LLVM report_fatal_error (LLVMInstallFatalErrorHandler): reply for the request in flight, then exit.
// LLVM would exit(1) after this handler returns; it never returns.
void fatalHandler(const char* reason)
{
    if(!gInCompile)
    {
        std::fprintf(stderr,
                     "jitkc-worker: LLVM fatal error outside a compile: %s\n",
                     (reason != nullptr) ? reason : "unknown");
        proc::quickExit(EXIT_AFTER_FAILURE);
    }
    ResultMsg r;
    r.id = gCurrentId;
    r.key = gCurrentKey;
    r.stage = static_cast<uint64_t>(Stage::COMPILE);
    r.failure = static_cast<uint64_t>(Failure::LLVM_FATAL);
    const std::string context = codegen::fatalContext();
    r.diag = !context.empty()
                 ? context
                 : std::string("codegen: LLVM rejected the kernel with a fatal error: ")
                       + ((reason != nullptr) ? reason : "unknown")
                       + " (contained in the compile worker; report this input so a BIR check can "
                         "reject it earlier) "
                       + memoryContext();
    r.exiting = 1;
    r.maxRssKb = proc::maxRssKb();
    send(encodeResult(r));
    proc::quickExit(EXIT_AFTER_FAILURE);
}

std::string knobsFromJson(const std::string& text, desc::KnobValues& out)
{
    nlohmann::json j = nlohmann::json::parse(text, nullptr, false);
    if(j.is_discarded() || !j.is_object())
    {
        return "knobs are not a JSON object";
    }
    for(auto& [name, v] : j.items())
    {
        if(v.is_boolean())
        {
            out[name] = desc::Val(v.get<bool>());
        }
        else if(v.is_number_integer())
        {
            out[name] = desc::Val(v.get<int64_t>());
        }
        else if(v.is_string())
        {
            out[name] = desc::Val(v.get<std::string>());
        }
        else
        {
            return "knob '" + name + "' is not an int, bool or string";
        }
    }
    return {};
}

#if JITKC_WORKER_TEST_FAULTS
// What a chatty library does: text through stdio, and raw bytes on descriptor 1, including a valid
// frame header (the protocol's magic and version) that would derail a reader if stdout were the channel.
void writeStdoutJunk(const char* when)
{
    std::printf("jitkc-worker test: junk on stdout (%s)\n", when);
    std::fflush(stdout);
    std::vector<uint8_t> raw;
    putHeader(raw, FrameType::RESULT, 3, 0);
    raw.insert(raw.end(), {'j', 'n', 'k', '\n'});
#if defined(_WIN32)
    (void)_write(1, raw.data(), static_cast<unsigned>(raw.size()));
#else
    (void)(::write(1, raw.data(), raw.size()) == 0);
#endif
}

// An LLVM fatal error through the C API: instruction selection for gfx1151 of a call to an x86
// intrinsic ("Cannot select"), which LLVM reports with report_fatal_error.
void injectLlvmFatal()
{
    LLVMInitializeAMDGPUTargetInfo();
    LLVMInitializeAMDGPUTarget();
    LLVMInitializeAMDGPUTargetMC();
    LLVMInitializeAMDGPUAsmPrinter();
    LLVMContextRef ctx = LLVMContextCreate();
    LLVMModuleRef mod = LLVMModuleCreateWithNameInContext("jitkc_test_fault", ctx);
    LLVMSetTarget(mod, "amdgcn-amd-amdhsa");
    LLVMTypeRef voidTy = LLVMVoidTypeInContext(ctx);
    LLVMTypeRef fnTy = LLVMFunctionType(voidTy, nullptr, 0, 0);
    LLVMValueRef kernel = LLVMAddFunction(mod, "jitkc_test_fault", fnTy);
    LLVMSetFunctionCallConv(kernel, LLVMAMDGPUKERNELCallConv);
    LLVMValueRef x86 = LLVMAddFunction(mod, "llvm.x86.sse2.pause", fnTy);
#if LLVM_VERSION_MAJOR >= 24
    LLVMBuilderRef b
        = LLVMCreateBuilderForModule(mod); // LLVM 24 deprecates LLVMCreateBuilderInContext
#else
    LLVMBuilderRef b = LLVMCreateBuilderInContext(ctx);
#endif
    LLVMPositionBuilderAtEnd(b, LLVMAppendBasicBlockInContext(ctx, kernel, "entry"));
    LLVMBuildCall2(b, fnTy, x86, nullptr, 0, "");
    LLVMBuildRetVoid(b);
    LLVMDisposeBuilder(b);
    LLVMTargetRef tgt = nullptr;
    char* err = nullptr;
    if(LLVMGetTargetFromTriple("amdgcn-amd-amdhsa", &tgt, &err) == 0)
    {
        LLVMTargetMachineRef tm = LLVMCreateTargetMachine(tgt,
                                                          "amdgcn-amd-amdhsa",
                                                          "gfx1151",
                                                          "",
                                                          LLVMCodeGenLevelDefault,
                                                          LLVMRelocPIC,
                                                          LLVMCodeModelDefault);
        LLVMMemoryBufferRef obj = nullptr;
        char* msg = nullptr;
        LLVMTargetMachineEmitToMemoryBuffer(tm, mod, LLVMObjectFile, &msg, &obj); // does not return
        LLVMDisposeTargetMachine(tm);
    }
    std::fprintf(stderr,
                 "jitkc-worker: the llvm-fatal fault did not reach LLVM's fatal-error handler\n");
    std::abort();
}

// Faults that strike inside the compile (before code generation).
void injectBefore(TestFault f)
{
    switch(f)
    {
    case TestFault::STDOUT_JUNK:
        writeStdoutJunk("compile");
        break;
    case TestFault::SEGV:
    {
        volatile int* p = nullptr;
        *p = 1;
        break;
    }
    case TestFault::SEGV_UNRECOVERED:
#if defined(_WIN32)
    {
        // No unhandled-exception filter (an LLVM in the process installs one): the access violation
        // ends the process as is. raise(SIGSEGV) would not fault: the MSVC runtime exits with 3.
        SetUnhandledExceptionFilter(nullptr);
        volatile int* p = nullptr;
        *p = 1;
        break;
    }
#else
        std::signal(SIGSEGV, SIG_DFL);
        std::raise(SIGSEGV);
        break;
#endif
    case TestFault::ABORT:
        std::abort();
    case TestFault::ABORT_UNRECOVERED:
        std::signal(SIGABRT, SIG_DFL);
        std::abort();
    case TestFault::HANG:
        for(;;)
        {
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }
    case TestFault::MEMORY:
    case TestFault::MEMORY_UNRECOVERED:
    {
        if(f == TestFault::MEMORY_UNRECOVERED)
        {
            // The reserve already spent: the first failed allocation is the unrecoverable one.
            releaseReserve();
        }
        if constexpr(jitkc::SANITIZER_BUILD)
        {
            // No cap in a sanitizer build (core/sanitizers.h): run the new-handler as a failed
            // allocation would, rather than exhaust the machine.
            for(;;)
            {
                std::get_new_handler()();
            }
        }
        // Address space past the cap (pages untouched: RLIMIT_AS counts reservations).
        std::vector<char*> keep;
        for(;;)
        {
            keep.push_back(new char[64u << 20]);
        }
    }
    case TestFault::LLVM_FATAL:
        injectLlvmFatal();
        break;
    case TestFault::EXIT:
        std::exit(1);
    case TestFault::QUIT:
        proc::quickExit(EXIT_AFTER_FAILURE);
    default:
        break;
    }
}

// lld-fatal: after the real compile, hand the link a relocatable whose section header table points
// past the end of the file (a valid ELF header); the link's input check must diagnose it.
std::string injectLldFatal(const Artifact& a, const std::string& target)
{
    std::vector<uint8_t> bad = a.relocatable;
    if(bad.size() < 64)
    {
        return "lld-fatal fault: no relocatable";
    }
    uint64_t shoff = bad.size() - 8;
    std::memcpy(bad.data() + 0x28, &shoff, 8);
    std::vector<uint8_t> co;
    return codegen::link(bad, target, co);
}

// Faults in the reply frame.
std::vector<uint8_t> corruptReply(TestFault f, ResultMsg r)
{
    if(f == TestFault::WRONG_KEY)
    {
        r.key = std::string(32, '0');
    }
    if(f == TestFault::DEEP_JSON)
    {
        r.metadataJson = std::string(200000, '[') + std::string(200000, ']');
    }
    std::vector<uint8_t> frame = encodeResult(r);
    switch(f)
    {
    case TestFault::BAD_MAGIC:
        frame[0] ^= 0xff;
        break;
    case TestFault::OVERSIZE:
    {
        std::vector<uint8_t> h;
        putHeader(h, FrameType::RESULT, MAX_REPLY_BYTES + 1, 0);
        return h;
    }
    case TestFault::BAD_FIELD:
    {
        // A field whose length runs past the payload, under a correct checksum.
        std::vector<uint8_t> payload = {42, 0, 0, 0, 0xff, 0xff, 0, 0, 'x'};
        std::vector<uint8_t> h;
        putHeader(h,
                  FrameType::RESULT,
                  static_cast<uint32_t>(payload.size()),
                  fnv1a32(payload.data(), payload.size()));
        h.insert(h.end(), payload.begin(), payload.end());
        return h;
    }
    case TestFault::BAD_CHECKSUM:
        frame.back() ^= 0x5a;
        break;
    default:
        break;
    }
    return frame;
}
#endif

ResultMsg handle(const CompileMsg& m, bool armed)
{
    jitkc::setPhase("worker: request");
    ResultMsg r;
    r.id = m.id;
    const auto fault = static_cast<TestFault>(m.testFault);
    if(fault != TestFault::NONE && !armed)
    {
        protocolError(m.id,
                      "this worker does not take fault-injection requests (test builds with "
                      "JITKC_WORKER_TEST_FAULTS=1 only)");
    }

    desc::Descriptor d;
    desc::KernelFile kf;
    CompileRequest req;
    ModuleSet modules;
    std::string setupError;
    if(const auto e = desc::parseDescriptor(m.descriptorJson, d); !e.empty())
    {
        setupError = "descriptor: " + e;
    }
    else if(const auto e2 = desc::parseKernelFile(m.kernelText, kf); !e2.empty())
    {
        setupError = "kernel file: " + e2;
    }
    else if(const auto e3 = knobsFromJson(m.knobsJson, req.knobs); !e3.empty())
    {
        setupError = e3;
    }
    if(!setupError.empty())
    {
        protocolError(m.id, "request the host accepted does not parse here: " + setupError);
    }
    for(const Module& mod : m.modules)
    {
        modules.found[mod.name] = mod;
    }
    for(const auto& [name, searched] : m.missingModules)
    {
        modules.missing[name] = searched;
    }
    modules.stdVersion = m.stdVersion;
    req.descriptor = &d;
    req.kernelFile = &kf;
    req.kernelText = m.kernelText;
    req.target = m.target;
    req.fusionJson = m.fusionJson;
    req.emitBir = ((m.emit & 1) != 0u);
    req.emitLlvm = ((m.emit & 2) != 0u);
    req.emitIsa = ((m.emit & 4) != 0u);
    req.debugLines = ((m.codegenFlags & 1) != 0u);
    req.resolvedModules = &modules;

    Artifact art;
    std::string diag;
    std::string exception;
    Stage stage = Stage::INTERNAL;
    std::string key;
    bool badAlloc = false;
    std::string oomContext; // the phase and sizes when memory ran out
    const auto t0 = Clock::now();
    gInCompile = true;
    gCurrentId = m.id;
    gCurrentKey.clear();
    {
        // The reply newHandler sends when memory runs out with the reserve already spent: encoded now,
        // while memory is there to do it.
        ResultMsg oom;
        oom.id = m.id;
        oom.stage = static_cast<uint64_t>(Stage::WORKER);
        oom.failure = static_cast<uint64_t>(Failure::MEMORY);
        oom.diag = "compile worker: memory: the compile ran out of memory under the worker's "
                   + ((gMemoryCap != 0u) ? std::to_string(gMemoryCap >> 20) + " MiB cap"
                                         : std::string("memory limit"))
                   + ", and again while reporting it (the phase and sizes are on the worker's "
                     "stderr), compiling kernel "
                   + d.name + " for " + m.target + " with knobs " + m.knobsJson
                   + "; a defect to root-cause (kb/policy/memory.md)";
        oom.exiting = 1;
        gOomFrame = encodeResult(oom);
    }
    try
    {
#if JITKC_WORKER_TEST_FAULTS
        injectBefore(fault);
#endif
        PreparedCompile p;
        stage = prepareCompile(req, codegen::toolchainVersion(), p, diag);
        key = p.key;
        gCurrentKey = key;
        if(stage == Stage::OK)
        {
            stage = compilePrepared(req, p, art, diag);
        }
#if JITKC_WORKER_TEST_FAULTS
        if(fault == TestFault::LLD_FATAL && stage == Stage::OK)
        {
            if(const auto e = injectLldFatal(art, req.target); !e.empty())
            {
                stage = Stage::COMPILE;
                diag = e;
            }
        }
#endif
    }
    catch(const std::bad_alloc&)
    {
        badAlloc = true;
    }
    catch(const std::exception& e)
    {
        exception = e.what();
    }
    gInCompile = false;
    // Memory ran out (the reserve is spent), whether or not the std::bad_alloc reached this handler (code
    // inside the compile may have caught it and reported something else).
    if(gReserveUsed && gOomAt[0] != 0)
    {
        badAlloc = true;
        oomContext = gOomAt.data();
    }
    else if(badAlloc)
    {
        oomContext = memoryContext();
    }
    if(badAlloc)
    {
        oomContext
            += ", compiling kernel " + d.name + " for " + m.target + " with knobs " + m.knobsJson;
    }
    jitkc::setPhase("worker: reply");
    r.workerMicros = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count());
    r.key = key;

    const std::string capText
        = (gMemoryCap != 0u) ? std::to_string(gMemoryCap >> 20) + " MiB cap" : "memory limit";
    if(badAlloc)
    {
        r.stage = static_cast<uint64_t>(Stage::WORKER);
        r.failure = static_cast<uint64_t>(Failure::MEMORY);
        r.diag = "compile worker: memory: the compile ran out of memory under the worker's "
                 + capText + " " + oomContext
                 + "; a defect to root-cause (kb/policy/memory.md): reproduce this descriptor, "
                   "target and knob vector and find what grows";
        r.exiting = 1;
    }
    else if(!exception.empty())
    {
        // An exception that escaped the compile: reported as an internal error with e.what().
        r.stage = static_cast<uint64_t>(Stage::INTERNAL);
        r.diag = exception;
    }
    else
    {
        r.stage = static_cast<uint64_t>(stage);
        r.diag = diag;
        if(stage == Stage::OK)
        {
            r.key = art.key;
            r.metadataJson = art.metadataJson;
            r.codeObject = std::move(art.codeObject);
            r.bir = std::move(art.bir);
            r.llvm = std::move(art.llvm);
            r.isa = std::move(art.isa);
        }
        if(stage == Stage::COMPILE && diag.starts_with("link:"))
        {
            r.failure = static_cast<uint64_t>(Failure::LLD);
            r.exiting = 1; // the linker's state after a failed link is not trusted: start clean
        }
    }
    // LLVM options this compile applied stay set for the rest of the process (the C API cannot reset
    // them): the next request gets a fresh worker, so every compile gives the bytes it gives alone.
    if(codegen::llvmOptionsApplied())
    {
        r.exiting = 1;
    }
    if(gReserveUsed)
    {
        r.exiting = 1; // memory ran short: start clean
    }
    r.maxRssKb = proc::maxRssKb();
    return r;
}

} // namespace

#ifndef JITKC_WORKER_DLLS
#define JITKC_WORKER_DLLS ""
#endif
#ifndef JITKC_WORKER_REL_DIRS
#define JITKC_WORKER_REL_DIRS ""
#endif

namespace
{

int run(int argc, char** argv)
{
    // Before anything can touch a delay-loaded DLL (Windows; a no-op elsewhere).
    if(const auto e = proc::loadWorkerLibraries(JITKC_WORKER_DLLS, JITKC_WORKER_REL_DIRS);
       !e.empty())
    {
        std::fprintf(stderr, "jitkc-worker: %s\n", e.c_str());
        return 2;
    }
    proc::WorkerArgs args;
    if(const auto e = proc::parseWorkerArgs(argc, argv, args); !e.empty())
    {
        std::fprintf(
            stderr, "jitkc-worker: %s\n(started by libjitkc; not for direct use)\n", e.c_str());
        return 2;
    }
    proc::workerSetup(args);
    gMemoryCap = args.memoryCapBytes;
    gReserve = std::malloc(16u << 20);
    std::set_new_handler(newHandler);
    LLVMInstallFatalErrorHandler(fatalHandler);
    const bool armed = faultsArmed();
#if JITKC_WORKER_TEST_FAULTS
    // A library that prints at load time: junk on stdout before the hello.
    if(armed)
    {
        if(const auto j = jitkc::getEnv("JITKC_WORKER_TEST_STDOUT_JUNK"); j && *j == "1")
        {
            writeStdoutJunk("startup");
        }
    }
#endif

    Hello h;
    h.buildId = buildId();
    h.toolchain = codegen::toolchainVersion();
    h.pid = proc::currentPid();
    h.testFaults = armed ? 1 : 0;
    send(encodeHello(h));

    for(;;)
    {
        std::array<uint8_t, HEADER_BYTES> hdr{};
        if(!proc::readChannel(hdr.data(), hdr.size()))
        {
            proc::quickExit(0); // the host closed our stdin: shut down
        }
        FrameType type;
        uint32_t len = 0;
        uint32_t sum = 0;
        if(const auto e = decodeHeader(hdr.data(), MAX_REQUEST_BYTES, type, len, sum); !e.empty())
        {
            protocolError(0, e);
        }
        if(type != FrameType::COMPILE)
        {
            protocolError(0, "expected a compile request");
        }
        std::vector<uint8_t> payload(len);
        if(!proc::readChannel(payload.data(), len))
        {
            proc::quickExit(EXIT_AFTER_FAILURE);
        }
        if(fnv1a32(payload.data(), len) != sum)
        {
            protocolError(0, "request checksum mismatch");
        }
        CompileMsg m;
        if(const auto e = decodeCompile(payload, m); !e.empty())
        {
            protocolError(m.id, e);
        }
        const ResultMsg r = handle(m, armed);
#if JITKC_WORKER_TEST_FAULTS
        const auto fault = static_cast<TestFault>(m.testFault);
        if(fault == TestFault::TRUNCATED)
        {
            std::vector<uint8_t> f = encodeResult(r);
            proc::writeChannel(f.data(), HEADER_BYTES + (f.size() - HEADER_BYTES) / 2);
            proc::quickExit(EXIT_AFTER_FAILURE);
        }
        if(fault >= TestFault::BAD_MAGIC)
        {
            send(corruptReply(fault, r));
            continue; // the host must notice and kill us
        }
#endif
        const std::vector<uint8_t> frame = encodeResult(r);
        gOomFrame
            .clear(); // the reply is built: no other may follow it (keeps the capacity, frees nothing)
        send(frame);
        if(r.exiting != 0u)
        {
            proc::quickExit(EXIT_AFTER_FAILURE);
        }
    }
}

} // namespace

int main(int argc, char** argv)
{
    // An exception nothing handled ends the process as std::terminate would (the host reads an abort),
    // after naming it on stderr, which is the log.
    try
    {
        return run(argc, argv);
    }
    catch(const std::exception& e)
    {
        std::fprintf(stderr, "jitkc-worker: unhandled exception: %s\n", e.what());
    }
    catch(...)
    {
        std::fprintf(stderr, "jitkc-worker: unhandled exception\n");
    }
    std::abort();
}
