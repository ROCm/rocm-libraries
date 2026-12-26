// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// The compile pipeline shared by the C API, the CLI and in-process C++ generators:
// descriptor + knobs -> params declared from the descriptor -> front end builds the body ->
// BIR verify -> codegen -> artifact (code object + launch metadata).
#pragma once

#include "codegen/codegen.h"
#include "core/fusion.h"
#include "core/modules.h"
#include "desc/descriptor.h"
#include "ir/ir.h"

#include <array>
#include <functional>
#include <map>
#include <string>

namespace jitkc
{

struct GenContext
{
    ir::Builder& b;
    std::map<std::string, ir::Value*> params; // descriptor params, by name, in declaration order
    std::map<std::string, ir::Value*> lets; // lets marked for the kernel (jitkc.let), by name
    const desc::KnobValues& knobs;
    std::string target;
    std::string chunkName; // for diagnostics ("vector_add.jitkc")
    int firstLine = 1;
    // Fusion hook (RFC 0023 F1-F4): returns v with the requested chain applied, or v unchanged
    // when nothing is attached. Errors go to the builder.
    std::function<ir::Value*(const std::string& hook,
                             ir::Value* v,
                             const std::map<std::string, ir::Value*>& coords,
                             ir::Value* valid)>
        hook;
    // Modules the kernel may jitkc.import, resolved and read by the compiler before generation.
    const ModuleSet* modules = nullptr;
    std::array<int, 3> llvmVersion
        = {0, 0, 0}; // the LLVM that codegen links (jitkc.llvm_version())
    // The descriptor's declared fusion hooks and the request attached to this compile (jitkc.hooks()).
    const std::vector<fusion::HookDecl>* hookDecls = nullptr;
    const fusion::Request* fusionRequest = nullptr;
    // Artifact notes (jitkc.note): key -> JSON text, written to the artifact metadata's "notes" object. The
    // compiler does not read them; std publishes layouts and lane maps there for tools.
    std::map<std::string, std::string> notes;
    size_t noteBytes = 0;
};

// Builds the kernel body. Returns empty on success, else a diagnostic.
using Generator = std::function<std::string(GenContext&)>;

struct ArgField
{
    std::string name;
    ir::Type type; // scalar
    uint32_t offset = 0; // within the struct (C layout, natural alignment)
};

struct ArgInfo
{
    std::string name;
    ir::Type type; // void for a by-value struct param
    uint32_t offset = 0;
    uint32_t size = 0;
    std::vector<std::string> facts;
    std::vector<ArgField>
        fields; // non-empty for a by-value struct param; values are set by field name
    bool let = false; // a let marked for the kernel: the host evaluates it, the caller sets nothing
};

struct Artifact
{
    std::vector<uint8_t> codeObject;
    std::vector<uint8_t>
        relocatable; // pre-link object, in the compiling process only (never sent by the worker)
    std::string symbol;
    std::string target;
    std::string key;
    std::string metadataJson;
    std::string bir, llvm, isa;
    // Launch data (also recoverable from metadataJson alone).
    std::vector<ArgInfo> args;
    uint32_t kernargSize = 0;
    std::array<uint32_t, 3> workgroup = {1, 1, 1};
    std::array<std::string, 3> grid;
    std::string dynamicLds;
    uint32_t staticLds = 0; // code object group segment size (resources.lds_bytes)
    std::vector<std::string> applicability;
    // The descriptor's lets (name, expression), read by grid, dynamic LDS, facts and applicability.
    std::shared_ptr<const std::vector<std::pair<std::string, std::string>>> lets;
    std::shared_ptr<const desc::ParsedLets> letExprs; // lets, parsed once when the metadata is read
    desc::KnobValues knobs;
    std::string codeObjectDigest; // metadata code_object.fnv1a64 (empty for older metadata)
};

// FNV-1a 64 of a code object, hex; recorded in the metadata so a cache can detect torn entries.
std::string codeObjectDigest(const std::vector<uint8_t>& bytes);

// Largest private (scratch) segment one lane of the target can address, in bytes; a code object
// that needs more cannot be launched.
uint64_t maxScratchPerLane(const desc::TargetInfo& t);
// Scratch bytes per lane above which a compile warns (one 256-VGPR register file): spills beyond it
// usually mean a tile too large for the target. Shipped kernels stay under it.
constexpr uint64_t SCRATCH_WARN_BYTES = 1024;

enum class Stage
{
    OK,
    UNSUPPORTED,
    GENERATE,
    COMPILE,
    IO,
    PARSE,
    WORKER, // the compile worker failed (crash, abort, timeout, memory cap, protocol, unavailable)
    INTERNAL // an exception escaped the compile (the C API's JITKC_STATUS_INTERNAL_ERROR)
};

struct CompileRequest
{
    const desc::Descriptor* descriptor = nullptr;
    const desc::KernelFile* kernelFile = nullptr; // may be null when a C++ generator is given
    std::string kernelText; // raw kernel file text (hashed into the key)
    desc::KnobValues knobs;
    std::string target;
    bool emitBir = false, emitLlvm = false, emitIsa = false;
    Generator generator; // overrides the kernel file's language when set
    std::string fusionJson; // jitkc.fusion/v0 request; empty = unfused
    // Where jitkc.import finds modules: std directory (empty = shipped default) and extra roots for
    // non-std names, already absolute and in search order (descriptor module_paths, then context).
    ModuleSearch modules;
    // A module snapshot resolved earlier (by the host, for a compile worker): used as is instead of
    // resolving `modules`, so the worker never reads module files and hashes exactly the host's text.
    const ModuleSet* resolvedModules = nullptr;
    // Front end only (jitkc bir): stop after BIR generation, verification and the intrinsic
    // table check; Artifact::bir holds the BIR text. No code generation.
    bool birOnly = false;
    // With birOnly: the BIR text carries source locations, exact float constants and the artifact notes
    // (jitkc bir --locations).
    bool birLocations = false;
    // Source-line tables in the code object (codegen::Options::debugLines; jitkc compile --debug-lines,
    // JITKC_COMPILE_DEBUG_LINES, JITKC_DEBUG_LINES=1). Part of the content key when on.
    bool debugLines = false;
};

// Compiles in this process (tests): prepareCompile with this process's toolchain, then compilePrepared.
// The compile worker and the isolation layer (worker/client.h) use the parts.
Stage compileKernel(const CompileRequest& req, Artifact& out, std::string& diag);

// Everything a compile decides before any code generation: resolved knobs, fusion hooks and
// request, the module snapshot, and the content key. Needs no LLVM: `toolchain` is the code
// generator's identity string (codegen::toolchainVersion() in this process, or the one a compile
// worker reported), so a host can key, cache and negative-cache without running LLVM.
struct PreparedCompile
{
    desc::KnobValues knobs;
    std::vector<fusion::HookDecl> hooks;
    fusion::Request fusionReq;
    ModuleSet modules;
    std::string language;
    std::string key;
    std::vector<std::string>
        warnings; // decided before generation (e.g. a missing "std" pin); go to the metadata
};
Stage prepareCompile(const CompileRequest& req,
                     const std::string& toolchain,
                     PreparedCompile& p,
                     std::string& diag);
// Generation + codegen for a prepared request.
Stage compilePrepared(const CompileRequest& req,
                      const PreparedCompile& prepared,
                      Artifact& out,
                      std::string& diag);

// Rebuilds launch data from a metadata JSON written by compileKernel.
std::string artifactFromMetadata(const std::string& text, Artifact& a);

// The 128-bit content hash of the key (FNV-1a over length-prefixed fields, two offsets), hex.
std::string contentKey(const std::vector<std::string>& fields);

const char* buildId();

// Kernarg preloading into SGPRs (JITKC_KERNARG_PRELOAD=1, gfx942 and gfx950 only; off by default).
// It changes the code object, so the content key carries it.
bool kernargPreloadFor(const std::string& target);
// The environment's code-changing switches, read through the secure-environment helper: ignored in secure execution
// (`secure` is for tests; the compiler passes isSecureExecution()). JITKC_KERNARG_PRELOAD=1 asks for kernarg
// preloading, JITKC_DEBUG_LINES=1 for source-line tables.
bool kernargPreloadRequested(bool secure);
bool debugLinesRequested(bool secure);

// jkl front end (front/jkl_front.cpp). Returns a generator that runs the kernel file's code.
// Modules come from GenContext::modules.
Generator jklGenerator(const desc::KernelFile& kf, const std::string& chunkName);

} // namespace jitkc
