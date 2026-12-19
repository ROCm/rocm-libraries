// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Lowers BIR to an in-memory LLVM module through the LLVM-C API. Nothing here builds IR text.
#include "codegen/backend.h"
#include "codegen/codegen.h"
#include "codegen/isa_text.h"
#include "core/env.h"
#include "core/phase.h"
#include "desc/descriptor.h"

#include <llvm-c/Analysis.h>
#include <llvm-c/BitReader.h>
#include <llvm-c/Core.h>
#include <llvm-c/DebugInfo.h> // DIBuilder (line tables), LLVMTemporaryMDNode, LLVMMetadataReplaceAllUsesWith
#include <llvm-c/ErrorHandling.h>
#include <llvm-c/Support.h>
#include <llvm-c/Target.h>
#include <llvm-c/TargetMachine.h>
#include <llvm-c/Transforms/PassBuilder.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

extern "C" {
void LLVMInitializeAMDGPUTargetInfo(void);
void LLVMInitializeAMDGPUTarget(void);
void LLVMInitializeAMDGPUTargetMC(void);
void LLVMInitializeAMDGPUAsmPrinter(void);
void LLVMInitializeAMDGPUAsmParser(void);
void LLVMInitializeAMDGPUDisassembler(void);
}

namespace jitkc::codegen
{

namespace
{

using namespace jitkc::ir;

double msSince(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// The no-wrap flags of an integer add / sub / mul / shl / neg x of type t (a jitkc.for_ step passes ADD),
// from the op's jitkc.ir_flags bits: an explicit nsw (1) or nuw (2) applies to every integer width; the
// default nsw (IRF_NSW_DEFAULT) to i32 and i64 add, sub, mul and neg only, as clang gives C's int and long
// (never shl; i8 / i16 arithmetic wraps). neg is sub 0, x: never nuw. Constant-folded results are not
// instructions and carry no flags.
void setWrapFlags(LLVMValueRef x, uint8_t f, const Type& t, OpKind k)
{
    if((x == nullptr) || (LLVMIsAInstruction(x) == nullptr) || t.isFloatElem())
    {
        return;
    }
    const bool wide = (t.scalar == Scalar::I32) || (t.scalar == Scalar::I64);
    if(((f & 1) != 0) || (((f & IRF_NSW_DEFAULT) != 0) && wide && (k != OpKind::SHL)))
    {
        LLVMSetNSW(x, 1);
    }
    if(((f & 2) != 0) && (k != OpKind::NEG))
    {
        LLVMSetNUW(x, 1);
    }
}

// LLVM fatal errors (report_fatal_error, e.g. "Cannot select") are not caught here. jitkc's BIR
// checks reject every such input found so far; the ones they miss end the process that runs LLVM.
// That is the compile worker (tools/jitkc_worker.cpp), whose fatal-error handler (LLVMInstallFatalErrorHandler)
// replies with a diagnostic and exits; the host starts a fresh worker. Every compile of the C API and of
// jitkc runs there; the in-process compiles of tests have no net: no process-global
// fatal handler is installed in a host process.
//
// The one fatal error with a better diagnostic than LLVM's reason: the bitcode reader's upgrade of
// a module that failed verification. While that runs, this holds the verifier's message, which the
// worker reports instead (see fatalContext()).
thread_local std::string tlFatalContext;

void initTargets()
{
    static std::once_flag s_once;
    std::call_once(s_once, [] {
        LLVMInitializeAMDGPUTargetInfo();
        LLVMInitializeAMDGPUTarget();
        LLVMInitializeAMDGPUTargetMC();
        LLVMInitializeAMDGPUAsmPrinter();
        // The object streamer assembles inline asm text through the target's asm parser; without
        // it, a module with a non-empty inline asm string dies in LLVM ("Inline asm not supported by
        // this streamer because we don't have an asm parser for this target"). clang/comgr
        // initialize it too.
        LLVMInitializeAMDGPUAsmParser();
        // The ISA side output (isa_text.h) checks the listing against the code object's disassembly.
        LLVMInitializeAMDGPUDisassembler();
    });
}

// LLVMContext's default diagnostic handler prints an error and calls exit(1) (e.g. "can't parse
// integer attribute"); this one collects errors for the jitkc diagnostic instead.
void diagHandler(LLVMDiagnosticInfoRef di, void* user)
{
    if(LLVMGetDiagInfoSeverity(di) != LLVMDSError)
    {
        return;
    }
    char* d = LLVMGetDiagInfoDescription(di);
    auto* errs = static_cast<std::string*>(user);
    *errs += (errs->empty() ? "" : "; ") + std::string((d != nullptr) ? d : "error");
    LLVMDisposeMessage(d);
}

// The float, unsigned or signed form of an arithmetic op, by its operand kind.
template <typename T>
T byOperandKind(bool isFloat, bool isUnsigned, T f, T u, T s)
{
    if(isFloat)
    {
        return f;
    }
    return isUnsigned ? u : s;
}

// Source-line tables (Options::debugLines): LLVM debug locations, built with LLVM-C's DIBuilder from the BIR
// ops' locations, which become the code object's DWARF line table. Line tables only: one compile unit,
// one DISubprogram per LLVM function, no variables or types. An op location is "kernel.jitkc:42" or, for
// an op a module (or a closure from one) built, "kernel.jitkc:42 via std/mma.lua:120": the module line
// becomes an inline frame of the kernel line (a DILocation whose inlinedAt is the kernel line), as a C
// function inlined into its caller, so tools that read inline frames show both and line-only tools the
// module line. File names are the chunk names the front end gives (relative, as the descriptor and the
// module search spell them; an absolute name keeps its last component only), and the compilation
// directory is ".": tools resolve the names against their working directory ("./std/math.lua"; an empty
// directory made the thread-trace decoder print "/kernel.jitkc"), and no machine path reaches the object. Everything is created in op order, so the metadata is deterministic.
// Debug locations do not change code generation (docs/wip/profiling-design.md, "Source lines", has the evidence).
class LineTables
{
public:
    LineTables(LLVMContextRef ctx, LLVMModuleRef mod, const std::string& kernelFile)
        : _ctx(ctx)
        , _di(LLVMCreateDIBuilder(mod))
        , _kernelFile(kernelFile)
    {
        LLVMMetadataRef f = file(kernelFile);
        static constexpr std::string_view PRODUCER = "jitkc";
        // DWARF has no language code for jkl; C is the neutral choice (only line rows are emitted).
        LLVMDIBuilderCreateCompileUnit(_di,
                                       LLVMDWARFSourceLanguageC,
                                       f,
                                       PRODUCER.data(),
                                       PRODUCER.size(),
                                       1,
                                       "",
                                       0,
                                       0,
                                       "",
                                       0,
                                       LLVMDWARFEmissionLineTablesOnly,
                                       0,
                                       0,
                                       0,
                                       "",
                                       0,
                                       "",
                                       0);
        _fnType = LLVMDIBuilderCreateSubroutineType(_di, f, nullptr, 0, LLVMDIFlagZero);
        LLVMTypeRef i32 = LLVMInt32TypeInContext(ctx);
        // Without "Debug Info Version" LLVM drops every !dbg attachment; DWARF 5, as ROCm's clang emits.
        static constexpr std::string_view DIV = "Debug Info Version";
        static constexpr std::string_view DV = "Dwarf Version";
        LLVMAddModuleFlag(mod,
                          LLVMModuleFlagBehaviorWarning,
                          DIV.data(),
                          DIV.size(),
                          LLVMValueAsMetadata(LLVMConstInt(i32, LLVMDebugMetadataVersion(), 0)));
        LLVMAddModuleFlag(mod,
                          LLVMModuleFlagBehaviorWarning,
                          DV.data(),
                          DV.size(),
                          LLVMValueAsMetadata(LLVMConstInt(i32, 5, 0)));
    }
    LineTables(const LineTables&) = delete;
    LineTables& operator=(const LineTables&) = delete;
    ~LineTables()
    {
        LLVMDisposeDIBuilder(_di);
    }

    // Resolves the DIBuilder's pending nodes; call once, after the last function.
    void finalize()
    {
        LLVMDIBuilderFinalize(_di);
    }

    // The DISubprogram of an LLVM function (the kernel or a device function), from here on the scope of
    // location(). line: its first op's kernel line (0 when none has one).
    void beginFunction(LLVMValueRef fn, const std::string& name, unsigned line, bool local)
    {
        size_t symLen = 0;
        const char* sym = LLVMGetValueName2(fn, &symLen);
        _sp = LLVMDIBuilderCreateFunction(_di,
                                          file(_kernelFile),
                                          name.data(),
                                          name.size(),
                                          sym,
                                          symLen,
                                          file(_kernelFile),
                                          line,
                                          _fnType,
                                          static_cast<LLVMBool>(local),
                                          1,
                                          line,
                                          LLVMDIFlagZero,
                                          1);
        LLVMSetSubprogram(fn, _sp);
        _locs.clear();
        _blockFiles.clear();
    }

    // The debug location of an op location in the current function (line 0, "no source line", when the
    // op has none or it does not parse).
    LLVMMetadataRef location(const std::string& loc)
    {
        if(const auto it = _locs.find(loc); it != _locs.end())
        {
            return it->second;
        }
        static constexpr std::string_view VIA = " via ";
        const size_t via = loc.find(VIA);
        const Frame outer = parseFrame(loc.substr(0, via));
        LLVMMetadataRef md = nullptr;
        if(via == std::string::npos)
        {
            md = LLVMDIBuilderCreateDebugLocation(
                _ctx, outer.line, 0, scopeOf(outer.file), nullptr);
        }
        else
        {
            const Frame inner = parseFrame(loc.substr(via + VIA.size()));
            LLVMMetadataRef at = LLVMDIBuilderCreateDebugLocation(
                _ctx, outer.line, 0, scopeOf(outer.file), nullptr);
            md = LLVMDIBuilderCreateDebugLocation(_ctx, inner.line, 0, moduleScope(inner.file), at);
        }
        _locs.emplace(loc, md);
        return md;
    }

    // The kernel line of a location (its outer frame), 0 when it has none.
    static unsigned outerLine(const std::string& loc)
    {
        return parseFrame(loc.substr(0, loc.find(" via "))).line;
    }

private:
    struct Frame
    {
        std::string file;
        unsigned line = 0;
    };

    // "<file>:<line>", read from the right (a file name may contain ':'); {"", 0} when it does not parse.
    static Frame parseFrame(const std::string& s)
    {
        const size_t colon = s.rfind(':');
        if(colon == std::string::npos || colon == 0 || colon + 1 == s.size()
           || colon + 10 < s.size())
        {
            return {};
        }
        unsigned line = 0;
        for(size_t i = colon + 1; i < s.size(); ++i)
        {
            if(s[i] < '0' || s[i] > '9')
            {
                return {};
            }
            line = (line * 10) + static_cast<unsigned>(s[i] - '0');
        }
        return {.file = s.substr(0, colon), .line = line};
    }

    // A chunk name without machine paths: an absolute name keeps its last component.
    static std::string relativeName(const std::string& name)
    {
        const bool absolute = (!name.empty() && (name[0] == '/' || name[0] == '\\'))
                              || (name.size() > 1 && name[1] == ':');
        if(!absolute)
        {
            return name;
        }
        const size_t slash = name.find_last_of("/\\");
        return slash == std::string::npos ? name.substr(2) : name.substr(slash + 1);
    }

    LLVMMetadataRef file(const std::string& name)
    {
        const std::string rel = relativeName(name);
        auto it = _files.find(rel);
        if(it == _files.end())
        {
            it = _files.emplace(rel, LLVMDIBuilderCreateFile(_di, rel.data(), rel.size(), ".", 1))
                     .first;
        }
        return it->second;
    }

    // The scope of a frame of the current function: its DISubprogram for a kernel-file line (and for an op
    // with no location); a lexical block in another file (a module line with no kernel line above it).
    LLVMMetadataRef scopeOf(const std::string& f)
    {
        if(f.empty() || f == _kernelFile)
        {
            return _sp;
        }
        auto it = _blockFiles.find(f);
        if(it == _blockFiles.end())
        {
            it = _blockFiles.emplace(f, LLVMDIBuilderCreateLexicalBlockFile(_di, _sp, file(f), 0))
                     .first;
        }
        return it->second;
    }

    // The inlined scope of a module's lines: one DISubprogram per module file, named by it ("std/mma.lua").
    LLVMMetadataRef moduleScope(const std::string& f)
    {
        if(f.empty())
        {
            return _sp;
        }
        auto it = _modules.find(f);
        if(it == _modules.end())
        {
            const std::string name = relativeName(f);
            LLVMMetadataRef mf = file(f);
            it = _modules
                     .emplace(f,
                              LLVMDIBuilderCreateFunction(_di,
                                                          mf,
                                                          name.data(),
                                                          name.size(),
                                                          "",
                                                          0,
                                                          mf,
                                                          0,
                                                          _fnType,
                                                          1,
                                                          1,
                                                          0,
                                                          LLVMDIFlagZero,
                                                          1))
                     .first;
        }
        return it->second;
    }

    LLVMContextRef _ctx;
    LLVMDIBuilderRef _di;
    std::string _kernelFile;
    LLVMMetadataRef _fnType = nullptr;
    LLVMMetadataRef _sp = nullptr;
    // Lookup only (never iterated): creation order is op order either way.
    std::unordered_map<std::string, LLVMMetadataRef> _files, _modules, _blockFiles, _locs;
};

class Emitter
{
public:
    Emitter(const Kernel& k,
            LLVMContextRef ctx,
            LLVMModuleRef mod,
            bool kernargPreload = false,
            LineTables* lines = nullptr,
            bool smemSharesLdsCounter = true)
        : _k(k)
        , _ctx(ctx)
        , _mod(mod)
#if LLVM_VERSION_MAJOR >= 24
        , _b(LLVMCreateBuilderForModule(mod)) // LLVM 24 deprecates LLVMCreateBuilderInContext
#else
        , _b(LLVMCreateBuilderInContext(ctx))
#endif
    {
        _vals.resize(k.values.size(), nullptr);
        _kernargPreload = kernargPreload;
        _smemSharesLdsCounter = smemSharesLdsCounter;
        _lines = lines;
        // The kernel's amdgpu-sched-strategy (the last one it set), else LLVM's default.
        for(const auto& [key, val] : k.fnAttrs)
        {
            if(key == "amdgpu-sched-strategy")
            {
                _schedStrategy = val;
            }
        }
    }
    ~Emitter()
    {
        LLVMDisposeBuilder(_b);
    }

    std::string run()
    {
        std::vector<LLVMTypeRef> ptys;
        ptys.reserve(_k.params.size());
        for(const Param& p : _k.params)
        {
            ptys.push_back(paramType(p));
        }
        LLVMTypeRef fty = LLVMFunctionType(
            LLVMVoidTypeInContext(_ctx), ptys.data(), static_cast<unsigned>(ptys.size()), 0);
        _fn = LLVMAddFunction(_mod, _k.name.c_str(), fty);
        LLVMSetFunctionCallConv(_fn, LLVMAMDGPUKERNELCallConv);
        if(_lines != nullptr)
        {
            _lines->beginFunction(_fn, _k.name, firstLine(_k.body), false);
        }
        const uint32_t wg = _k.workgroupSize[0] * _k.workgroupSize[1] * _k.workgroupSize[2];
        const uint32_t wgMin = (_k.flatWorkgroupMin != 0u) ? std::min(_k.flatWorkgroupMin, wg) : wg;
        const std::string fwg = std::to_string(wgMin) + "," + std::to_string(wg);
        fnAttr("amdgpu-flat-work-group-size", fwg);
        fnAttr("uniform-work-group-size", "true");
        if(!_k.autoVectorize)
        {
            // The SLP vectorizer skips functions marked noimplicitfloat (the pass-builder option
            // alone did not stop it in the in-process O3 pipeline). Removed again after the
            // O3 pipeline (frontOptimize), before code generation: the backend's load/store
            // vectorizer also honours it.
            const unsigned nif = LLVMGetEnumAttributeKindForName("noimplicitfloat", 15);
            LLVMAddAttributeAtIndex(
                _fn, LLVMAttributeFunctionIndex, LLVMCreateEnumAttribute(_ctx, nif, 0));
        }
        if(_k.wavesPerEu != 0u)
        {
            fnAttr("amdgpu-waves-per-eu",
                   std::to_string(_k.wavesPerEu) + "," + std::to_string(_k.wavesPerEu));
        }
        for(const auto& [key, val] : _k.fnAttrs)
        {
            if(key != "amdgpu-sched-strategy")
            {
                fnAttr(key.c_str(), val);
            }
        }
        schedStrategyAttr(_fn);
        for(size_t i = 0; i < _k.params.size(); ++i)
        {
            const Param& p = _k.params[i];
            LLVMValueRef arg = LLVMGetParam(_fn, static_cast<unsigned>(i));
            LLVMSetValueName2(arg, p.name.c_str(), p.name.size());
            if(p.isStruct())
            {
                continue; // fields are extracted in the entry block below
            }
            _vals[p.value->id] = arg;
            const auto idx = static_cast<unsigned>(i + 1);
            if(p.type.isPointer())
            {
                if(p.attrs.noalias)
                {
                    enumAttr(idx, "noalias", 0);
                }
                if(p.attrs.readonly)
                {
                    enumAttr(idx, "readonly", 0);
                }
                if(p.attrs.writeonly)
                {
                    enumAttr(idx, "writeonly", 0);
                }
                if(p.attrs.align != 0u)
                {
                    enumAttr(idx, "align", p.attrs.align);
                }
            }
        }
        if(_kernargPreload)
        {
            preloadLeadingKernargs();
        }
        _entry = LLVMAppendBasicBlockInContext(_ctx, _fn, "entry");
        LLVMPositionBuilderAtEnd(_b, _entry);
        if(_k.assumeParamFacts)
        {
            paramFacts();
        }
        // By-value struct params: each field becomes its own value (an s_load from the kernarg
        // segment after argument lowering).
        for(size_t i = 0; i < _k.params.size(); ++i)
        {
            const Param& p = _k.params[i];
            for(size_t f = 0; f < p.fields.size(); ++f)
            {
                _vals[p.fields[f].value->id]
                    = LLVMBuildExtractValue(_b,
                                            LLVMGetParam(_fn, static_cast<unsigned>(i)),
                                            static_cast<unsigned>(f),
                                            p.fields[f].name.c_str());
            }
        }
        fetchKernargsAtEntry();
        declareFuncs();
        // Interned constants first: LLVM constants (a vector one folds to a constant vector), no
        // instructions, usable from every block and device function.
        for(const Op* c : _k.consts)
        {
            if(auto e = emit(*c); !e.empty())
            {
                return e;
            }
        }
        if(auto e = region(_k.body); !e.empty())
        {
            return e;
        }
        if(LLVMGetBasicBlockTerminator(LLVMGetInsertBlock(_b)) == nullptr)
        {
            LLVMBuildRetVoid(_b);
        }
        return emitFuncs();
    }

    // Device functions (jitkc.func): internal LLVM functions, declared before the kernel body (calls refer
    // to them) and emitted after it, in definition order. noinline keeps one copy; alwaysinline lets O3
    // inline every call. The kernel's target-features and denormal modes apply to them too (inlining and
    // code generation need them to agree), and so does its scheduler strategy (a noinline function is
    // scheduled as the kernel is). A kernel without device functions emits nothing here.
    void declareFuncs()
    {
        for(const auto& f : _k.funcs)
        {
            std::vector<LLVMTypeRef> ps;
            for(const Value* p : f->params)
            {
                ps.push_back(type(p->type));
            }
            LLVMTypeRef rt = LLVMVoidTypeInContext(_ctx);
            if(f->results.size() == 1)
            {
                rt = type(f->results[0]);
            }
            else if(f->results.size() > 1)
            {
                std::vector<LLVMTypeRef> rs;
                for(const Type& t : f->results)
                {
                    rs.push_back(type(t));
                }
                rt = LLVMStructTypeInContext(_ctx, rs.data(), static_cast<unsigned>(rs.size()), 0);
            }
            LLVMTypeRef fty = LLVMFunctionType(rt, ps.data(), static_cast<unsigned>(ps.size()), 0);
            const std::string sym = "__jitkc_fn_" + f->name;
            LLVMValueRef fn = LLVMAddFunction(_mod, sym.c_str(), fty);
            LLVMSetLinkage(fn, LLVMInternalLinkage);
            const char* inl = f->alwaysInline ? "alwaysinline" : "noinline";
            LLVMAddAttributeAtIndex(
                fn,
                LLVMAttributeFunctionIndex,
                LLVMCreateEnumAttribute(
                    _ctx, LLVMGetEnumAttributeKindForName(inl, strlen(inl)), 0));
            if(!_k.autoVectorize)
            {
                LLVMAddAttributeAtIndex(
                    fn,
                    LLVMAttributeFunctionIndex,
                    LLVMCreateEnumAttribute(
                        _ctx, LLVMGetEnumAttributeKindForName("noimplicitfloat", 15), 0));
            }
            for(const auto& [key, val] : _k.fnAttrs)
            {
                if(key == "target-features" || key == "denormal-fp-math"
                   || key == "denormal-fp-math-f32")
                {
                    LLVMAddAttributeAtIndex(
                        fn,
                        LLVMAttributeFunctionIndex,
                        LLVMCreateStringAttribute(_ctx,
                                                  key.c_str(),
                                                  static_cast<unsigned>(key.size()),
                                                  val.c_str(),
                                                  static_cast<unsigned>(val.size())));
                }
            }
            schedStrategyAttr(fn);
            _funcs.push_back(fn);
            _funcTypes.push_back(fty);
        }
    }

    std::string emitFuncs()
    {
        for(size_t i = 0; i < _k.funcs.size(); ++i)
        {
            const Function& f = *_k.funcs[i];
            _fn = _funcs[i];
            _curFunc = static_cast<int32_t>(i);
            _tagAlias = f.alwaysInline;
            for(size_t p = 0; p < f.params.size(); ++p)
            {
                _vals[f.params[p]->id] = LLVMGetParam(_fn, static_cast<unsigned>(p));
            }
            if(_lines != nullptr)
            {
                _lines->beginFunction(_fn, f.name, firstLine(f.body), true);
            }
            _entry = LLVMAppendBasicBlockInContext(_ctx, _fn, "entry");
            LLVMPositionBuilderAtEnd(_b, _entry);
            if(auto e = region(f.body); !e.empty())
            {
                return e;
            }
            // Code after the body's func_ret (none; the verifier requires it last) or an empty block left
            // by a return inside it is unreachable.
            if(LLVMGetBasicBlockTerminator(LLVMGetInsertBlock(_b)) == nullptr)
            {
                LLVMBuildUnreachable(_b);
            }
        }
        return {};
    }

private:
    // "amdgpu-sched-strategy" on @p fn unless the strategy is LLVM's default ("max-occupancy": no attribute, so
    // the code is the code LLVM gives without one).
    void schedStrategyAttr(LLVMValueRef fn)
    {
        if(_schedStrategy == "max-occupancy")
        {
            return;
        }
        static constexpr std::string_view KEY = "amdgpu-sched-strategy";
        LLVMAddAttributeAtIndex(
            fn,
            LLVMAttributeFunctionIndex,
            LLVMCreateStringAttribute(_ctx,
                                      KEY.data(),
                                      static_cast<unsigned>(KEY.size()),
                                      _schedStrategy.c_str(),
                                      static_cast<unsigned>(_schedStrategy.size())));
    }
    void fnAttr(const char* key, const std::string& val)
    {
        LLVMAttributeRef a = LLVMCreateStringAttribute(_ctx,
                                                       key,
                                                       static_cast<unsigned>(strlen(key)),
                                                       val.c_str(),
                                                       static_cast<unsigned>(val.size()));
        LLVMAddAttributeAtIndex(_fn, LLVMAttributeFunctionIndex, a);
    }
    // jitkc.param_facts("assume"): descriptor bounds as a `range` attribute on the integer param, a
    // multiple as llvm.assume((p & (m-1)) == 0) or (p urem m == 0).
    void paramFacts()
    {
        for(size_t i = 0; i < _k.params.size(); ++i)
        {
            const Param& p = _k.params[i];
            if(p.isStruct() || !p.type.isScalar() || !p.type.isIntElem())
            {
                continue;
            }
            const unsigned bits = scalarBits(p.type.scalar);
            const int64_t smin = bits == 64 ? INT64_MIN : -(int64_t(1) << (bits - 1));
            const int64_t smax = bits == 64 ? INT64_MAX : (int64_t(1) << (bits - 1)) - 1;
            const ParamAttrs& a = p.attrs;
            if(a.hasLo || a.hasHi)
            {
                const int64_t lo = a.hasLo ? std::max(a.lo, smin) : smin;
                const int64_t hi = a.hasHi ? std::min(a.hi, smax) : smax;
                if(lo <= hi && (lo != smin || hi != smax))
                {
                    const uint64_t mask = bits == 64 ? ~uint64_t(0) : (uint64_t(1) << bits) - 1;
                    const uint64_t lw = static_cast<uint64_t>(lo) & mask;
                    const uint64_t uw = (static_cast<uint64_t>(hi) + 1) & mask;
                    const unsigned kind = LLVMGetEnumAttributeKindForName("range", 5);
                    LLVMAddAttributeAtIndex(
                        _fn,
                        static_cast<unsigned>(i + 1),
                        LLVMCreateConstantRangeAttribute(_ctx, kind, bits, &lw, &uw));
                }
            }
            if(a.multipleOf > 1)
            {
                LLVMValueRef v = _vals[p.value->id];
                LLVMTypeRef t = type(p.type);
                const uint64_t m = a.multipleOf;
                LLVMValueRef r = (m & (m - 1)) == 0
                                     ? LLVMBuildAnd(_b, v, LLVMConstInt(t, m - 1, 0), "")
                                     : LLVMBuildURem(_b, v, LLVMConstInt(t, m, 0), "");
                callIntrinsic("llvm.assume",
                              LLVMVoidTypeInContext(_ctx),
                              {LLVMBuildICmp(_b, LLVMIntEQ, r, LLVMConstNull(t), "")});
            }
        }
    }

    // Every kernel argument is read in the entry block, before anything uses one: an empty inline-asm
    // statement takes them all as SGPR operands. The backend lowers the arguments to scalar loads from
    // the kernarg segment at the start of the entry block; left alone, machine sinking moves each load
    // to the block of its first use, so a kernel whose early blocks read few arguments pays one load
    // round trip (s_load, s_waitcnt lgkmcnt) per block that first needs another. With every argument
    // used here, the loads stay together and the load/store optimizer merges adjacent ones into
    // s_load_dwordx2 .. x16, behind one wait. Arguments keep their attributes (noalias, align, range).
    // Not used for the arguments kernarg preloading puts in SGPRs (they are there at wave start).
    // Only for a kernel whose arguments take at most MAX_ENTRY_FETCH_DWORDS SGPRs: the statement keeps
    // them all live from the entry, and a kernel with many arguments then runs short of SGPRs: a kernel
    // of over 100 argument dwords fails register allocation on the statement, and a 3-D direct conv
    // tile at about 30 dwords spills 29 SGPRs instead of 19. The depthwise row-tile kernels this is for
    // take 27. Above the cap the backend's placement stays, and each outermost loop reads the arguments
    // its body uses before it starts (fetchKernargsBeforeLoop).
    static constexpr unsigned MAX_ENTRY_FETCH_DWORDS = 28;

    // The kernel arguments an SGPR-operand statement can take, in parameter order (by-value struct fields
    // in place of their struct), with their dwords: scalar and pointer arguments of 16 bits or more that
    // kernarg preloading does not put in SGPRs. i1/i8 and vector arguments keep their own loads.
    std::vector<std::pair<const Value*, unsigned>> fetchableKernargs() const
    {
        std::vector<std::pair<const Value*, unsigned>> out;
        const auto take = [&](const Value* val) {
            LLVMTypeRef t = LLVMTypeOf(_vals[val->id]);
            const LLVMTypeKind kind = LLVMGetTypeKind(t);
            if(kind == LLVMVectorTypeKind || kind == LLVMStructTypeKind
               || (kind == LLVMIntegerTypeKind && LLVMGetIntTypeWidth(t) < 16))
            {
                return;
            }
            unsigned dw = 1;
            if(kind == LLVMPointerTypeKind || kind == LLVMDoubleTypeKind)
            {
                dw = 2;
            }
            else if(kind == LLVMIntegerTypeKind)
            {
                dw = (LLVMGetIntTypeWidth(t) + 31) / 32;
            }
            out.emplace_back(val, dw);
        };
        for(size_t i = 0; i < _k.params.size(); ++i)
        {
            const Param& p = _k.params[i];
            if(i < _preloadedArgs)
            {
                continue;
            }
            if(p.isStruct())
            {
                for(const auto& f : p.fields)
                {
                    take(f.value);
                }
                continue;
            }
            take(p.value);
        }
        return out;
    }

    // An empty `asm sideeffect` taking @p args as SGPR operands, at the builder's position: every scalar
    // load of them issues before it, and the wait-count pass waits for them there.
    void sgprUse(const std::vector<LLVMValueRef>& args)
    {
        std::string constraints;
        std::vector<LLVMTypeRef> tys;
        tys.reserve(args.size());
        for(LLVMValueRef a : args)
        {
            tys.push_back(LLVMTypeOf(a));
            constraints += constraints.empty() ? "s" : ",s";
        }
        LLVMTypeRef fty = LLVMFunctionType(
            LLVMVoidTypeInContext(_ctx), tys.data(), static_cast<unsigned>(tys.size()), 0);
        LLVMValueRef asmv = LLVMGetInlineAsm(fty,
                                             const_cast<char*>(""),
                                             0,
                                             constraints.data(),
                                             constraints.size(),
                                             1,
                                             0,
                                             LLVMInlineAsmDialectATT,
                                             0);
        std::vector<LLVMValueRef> ops = args;
        LLVMValueRef call
            = LLVMBuildCall2(_b, fty, asmv, ops.data(), static_cast<unsigned>(ops.size()), "");
        // The statement only reads its operands into SGPRs: memory(none) on the call and captures(none) on
        // its pointer operands. Without them LLVM assumes the asm may write through every pointer argument,
        // so no later load is known unclobbered: wave-uniform loads stay global_load instead of s_load, and
        // neighbouring loads do not merge.
        const auto callAttr = [&](unsigned idx, const char* name) {
            const unsigned kind = LLVMGetEnumAttributeKindForName(name, strlen(name));
            if(kind != 0)
            {
                LLVMAddCallSiteAttribute(call, idx, LLVMCreateEnumAttribute(_ctx, kind, 0));
            }
        };
        callAttr(LLVMAttributeFunctionIndex, "memory");
        for(size_t i = 0; i < args.size(); ++i)
        {
            if(LLVMGetTypeKind(tys[i]) == LLVMPointerTypeKind)
            {
                callAttr(static_cast<unsigned>(i + 1), "captures");
            }
        }
    }

    void fetchKernargsAtEntry()
    {
        std::vector<LLVMValueRef> args;
        unsigned dwords = 0;
        for(const auto& [val, dw] : fetchableKernargs())
        {
            args.push_back(_vals[val->id]);
            dwords += dw;
        }
        if(args.empty() || dwords > MAX_ENTRY_FETCH_DWORDS)
        {
            return;
        }
        sgprUse(args);
        _entryFetched = true;
    }

    // Above the entry fetch's cap, before each outermost loop whose body uses the LDS counter: an SGPR-operand
    // statement on the kernel arguments the loop uses (its bounds and inits, and any op of its body, nested
    // regions included). Machine sinking moves a kernel-argument load whose first use is in a loop to the loop's
    // preheader, with no wait; the wait-count pass then has that scalar load possibly in flight at the loop's
    // top on every trip (its state merges the preheader's with the backedge's), and as scalar loads can return
    // out of order, the loop's first counted LDS wait becomes lgkmcnt(0): the first LDS reads of every trip are
    // drained instead of counted down. With the statement the loads complete before the loop. An argument the
    // loop uses is live through the loop anyway. When the next loop of its region also has LDS operations, the
    // statement also takes the arguments the code after the loop uses up to and including that loop (a prologue's
    // setup and the main loop after a zeroing loop): sunk past this loop, their loads would issue after it and be
    // waited on at once, a second round trip where one suffices. Not when the next loop has no LDS operations (an
    // epilogue or a fix-up pass, often under a rarely taken branch): there is no drain to avoid after this loop, the
    // loads cost one round trip once, while holding them across this loop takes SGPRs from it on every trip; a
    // kernel at the SGPR cap spills them to VGPR lanes and reads them back in its hot loop (a Winograd forward
    // kernel with 56 argument dwords at 106 SGPRs: 60 -> 69 lane spills, 2 -> 9 v_readlane in its channel loop).
    // Arguments used only before the loop, or only after the last loop of its region, are not taken.
    // Only loops with LDS operations (usesLdsCounter): elsewhere the in-flight load costs at most one wait a
    // trip with nothing else outstanding, and moving the loads would only reshuffle the code. Not on targets
    // whose scalar loads have a counter of their own (gfx12 and later: kmcnt beside dscnt), where a pending
    // scalar load does not hold up an LDS wait.
    // Whether an op (its nested regions included) may count on the LDS counter: an access through an LDS pointer,
    // an LDS or ds_* intrinsic (buffer / global loads to LDS, ds_bpermute, ds_swizzle, transposing reads), inline
    // asm naming a ds_ instruction, or a device-function call (not looked into).
    static bool usesLdsCounter(const Op& o)
    {
        const auto lds = [](const Value* x) {
            return x != nullptr && x->type.isPointer() && x->type.space == Space::LDS;
        };
        if(o.kind == OpKind::CALL || std::any_of(o.operands.begin(), o.operands.end(), lds)
           || lds(o.result))
        {
            return true;
        }
        if(o.kind == OpKind::INTRINSIC
           && (o.strAttr.find(".ds.") != std::string::npos
               || o.strAttr.find(".lds") != std::string::npos))
        {
            return true;
        }
        if(o.kind == OpKind::INLINE_ASM && o.strAttr.find("ds_") != std::string::npos)
        {
            return true;
        }
        for(const auto& r : o.regions)
        {
            for(const Op* sub : r->ops)
            {
                if(usesLdsCounter(*sub))
                {
                    return true;
                }
            }
        }
        return false;
    }

    static bool containsLoop(const Op& o)
    {
        if(o.kind == OpKind::FOR || o.kind == OpKind::WHILE || o.kind == OpKind::REPEAT)
        {
            return true;
        }
        for(const auto& r : o.regions)
        {
            for(const Op* sub : r->ops)
            {
                if(containsLoop(*sub))
                {
                    return true;
                }
            }
        }
        return false;
    }

    void fetchKernargsBeforeLoop(const Op& loop)
    {
        if(_entryFetched || !_smemSharesLdsCounter
           || LLVMGetBasicBlockParent(LLVMGetInsertBlock(_b)) != _fn || !usesLdsCounter(loop))
        {
            return;
        }
        std::unordered_set<uint32_t> used;
        const std::function<void(const Op&)> walk = [&](const Op& o) {
            for(const Value* x : o.operands)
            {
                if(x != nullptr)
                {
                    used.insert(x->id);
                }
            }
            for(const auto& r : o.regions)
            {
                for(const Op* sub : r->ops)
                {
                    walk(*sub);
                }
            }
        };
        walk(loop);
        // The ops after the loop up to and including the next loop of its region, when that loop has LDS operations
        // too: a kernel-argument load whose first use is there is sunk past this loop, issued after it and waited on
        // at once (that loop's own statement), a second round trip before the next LDS loop.
        bool nextLdsLoop = false;
        std::unordered_set<uint32_t> after;
        std::swap(used, after);
        for(const Op* o : _rest)
        {
            walk(*o);
            if(containsLoop(*o))
            {
                nextLdsLoop = usesLdsCounter(*o);
                break;
            }
        }
        std::swap(used, after);
        if(nextLdsLoop)
        {
            used.insert(after.begin(), after.end());
        }
        std::vector<LLVMValueRef> args;
        for(const auto& [val, dw] : fetchableKernargs())
        {
            if(used.count(val->id) != 0)
            {
                args.push_back(_vals[val->id]);
            }
        }
        if(!args.empty())
        {
            sgprUse(args);
        }
    }

    // Kernarg preloading (gfx942 / gfx950): the backend puts the leading arguments marked inreg in user
    // SGPRs at wave start. Marks the longest prefix of scalar and pointer params that fits 14 dwords (the
    // 16 user SGPRs less the kernarg segment pointer); the backend preloads what fits and loads the rest.
    void preloadLeadingKernargs()
    {
        constexpr unsigned MAX_DWORDS = 14;
        unsigned dwords = 0;
        for(size_t i = 0; i < _k.params.size(); ++i)
        {
            const Param& p = _k.params[i];
            if(p.isStruct() || !(p.type.isScalar() || p.type.isPointer()))
            {
                break;
            }
            const unsigned bits = p.type.isPointer() ? 64 : scalarBits(p.type.scalar);
            if(bits != 32 && bits != 64)
            {
                break; // sub-dword arguments share a dword with their neighbours: not preloaded
            }
            const unsigned need = bits / 32;
            // An argument starts at its natural alignment (8 bytes: an even SGPR).
            const unsigned at = bits > 32 ? (dwords + 1) / 2 * 2 : dwords;
            if(at + need > MAX_DWORDS)
            {
                break;
            }
            dwords = at + need;
            enumAttr(static_cast<unsigned>(i + 1), "inreg", 0);
            _preloadedArgs = i + 1;
        }
    }

    void enumAttr(unsigned idx, const char* name, uint64_t v)
    {
        const unsigned kind = LLVMGetEnumAttributeKindForName(name, strlen(name));
        LLVMAddAttributeAtIndex(_fn, idx, LLVMCreateEnumAttribute(_ctx, kind, v));
    }

    LLVMTypeRef scalar(Scalar s)
    {
        switch(s)
        {
        case Scalar::I1:
            return LLVMInt1TypeInContext(_ctx);
        case Scalar::I8:
            return LLVMInt8TypeInContext(_ctx);
        case Scalar::I16:
            return LLVMInt16TypeInContext(_ctx);
        case Scalar::I32:
            return LLVMInt32TypeInContext(_ctx);
        case Scalar::I64:
            return LLVMInt64TypeInContext(_ctx);
        case Scalar::F16:
            return LLVMHalfTypeInContext(_ctx);
        case Scalar::BF16:
            return LLVMBFloatTypeInContext(_ctx);
        case Scalar::F32:
            return LLVMFloatTypeInContext(_ctx);
        case Scalar::F64:
            return LLVMDoubleTypeInContext(_ctx);
        }
        return nullptr;
    }
    // A by-value struct param lowers to a non-packed LLVM struct: C layout, natural alignment.
    LLVMTypeRef paramType(const Param& p)
    {
        if(!p.isStruct())
        {
            return type(p.type);
        }
        std::vector<LLVMTypeRef> ftys;
        ftys.reserve(p.fields.size());
        for(const ParamField& f : p.fields)
        {
            ftys.push_back(type(f.type));
        }
        return LLVMStructTypeInContext(_ctx, ftys.data(), static_cast<unsigned>(ftys.size()), 0);
    }
    LLVMTypeRef type(const Type& t)
    {
        switch(t.kind)
        {
        case Type::Kind::VOID_TY:
            return LLVMVoidTypeInContext(_ctx);
        case Type::Kind::SCALAR:
            return scalar(t.scalar);
        case Type::Kind::VECTOR:
            return LLVMVectorType(scalar(t.scalar), t.lanes);
        case Type::Kind::POINTER:
            return LLVMPointerTypeInContext(_ctx, static_cast<unsigned>(t.space));
        }
        return nullptr;
    }
    // Overload suffix used by LLVM intrinsic names, e.g. ".f32", ".v4f16".
    static std::string mangle(const Type& t)
    {
        const std::string e = scalarName(t.scalar);
        if(t.isVector())
        {
            return ".v" + std::to_string(t.lanes) + e;
        }
        return "." + e;
    }

    // jitkc.ir_flags "volatile" / "nontemporal" on a load or store.
    void memFlags(const Op& op, LLVMValueRef inst)
    {
        if((op.irFlags & 8) != 0)
        {
            LLVMSetVolatile(inst, 1);
        }
        if((op.irFlags & 16) != 0)
        {
            LLVMMetadataRef one
                = LLVMValueAsMetadata(LLVMConstInt(LLVMInt32TypeInContext(_ctx), 1, 0));
            LLVMValueRef node = LLVMMetadataAsValue(_ctx, LLVMMDNodeInContext2(_ctx, &one, 1));
            LLVMSetMetadata(inst, LLVMGetMDKindIDInContext(_ctx, "nontemporal", 11), node);
        }
    }

    LLVMValueRef
        callIntrinsic(const std::string& name, LLVMTypeRef ret, std::vector<LLVMValueRef> args)
    {
        std::vector<LLVMTypeRef> tys;
        tys.reserve(args.size());
        for(LLVMValueRef a : args)
        {
            tys.push_back(LLVMTypeOf(a));
        }
        LLVMTypeRef fty = LLVMFunctionType(ret, tys.data(), static_cast<unsigned>(tys.size()), 0);
        LLVMValueRef f = LLVMGetNamedFunction(_mod, name.c_str());
        if(f == nullptr)
        {
            f = LLVMAddFunction(_mod, name.c_str(), fty);
        }
        return LLVMBuildCall2(_b, fty, f, args.data(), static_cast<unsigned>(args.size()), "");
    }

    LLVMValueRef v(const Value* x)
    {
        return _vals[x->id];
    }

    // ---- memory model ----
    unsigned scopeId(SyncScope sc)
    {
        static const std::array<const char*, 5> s_names
            = {"", "agent", "workgroup", "wavefront", "cluster"};
        const char* n = s_names[static_cast<size_t>(sc)];
        return LLVMGetSyncScopeID(_ctx, n, strlen(n));
    }
    static LLVMAtomicOrdering ordering(Ordering o)
    {
        switch(o)
        {
        case Ordering::NOT_ATOMIC:
            return LLVMAtomicOrderingNotAtomic;
        case Ordering::MONOTONIC:
            return LLVMAtomicOrderingMonotonic;
        case Ordering::ACQUIRE:
            return LLVMAtomicOrderingAcquire;
        case Ordering::RELEASE:
            return LLVMAtomicOrderingRelease;
        case Ordering::ACQ_REL:
            return LLVMAtomicOrderingAcquireRelease;
        case Ordering::SEQ_CST:
            return LLVMAtomicOrderingSequentiallyConsistent;
        }
        return LLVMAtomicOrderingMonotonic;
    }
    // Empty-node metadata kinds (Op::mem.md): the AMDGPU memory-model annotations and !invariant.load.
    void memMd(const Op& op, LLVMValueRef inst)
    {
        const std::array<const char*, 5> kinds = {"amdgpu.no.fine.grained.memory",
                                                  "amdgpu.no.remote.memory",
                                                  backend::ignoreDenormalMdKind(),
                                                  "invariant.load",
                                                  "amdgpu.last.use"};
        if((op.mem.md & MD_NONTEMPORAL)
           != 0) // !nontemporal !{i32 1}, as jitkc.ir_flags("nontemporal")
        {
            LLVMMetadataRef one
                = LLVMValueAsMetadata(LLVMConstInt(LLVMInt32TypeInContext(_ctx), 1, 0));
            LLVMSetMetadata(inst,
                            LLVMGetMDKindIDInContext(_ctx, "nontemporal", 11),
                            LLVMMetadataAsValue(_ctx, LLVMMDNodeInContext2(_ctx, &one, 1)));
        }
        for(size_t b = 0; b < kinds.size(); ++b)
        {
            if((op.mem.md & (1 << b)) != 0)
            {
                LLVMValueRef node
                    = LLVMMetadataAsValue(_ctx, LLVMMDNodeInContext2(_ctx, nullptr, 0));
                LLVMSetMetadata(inst,
                                LLVMGetMDKindIDInContext(
                                    _ctx, kinds[b], static_cast<unsigned>(strlen(kinds[b]))),
                                node);
            }
        }
    }
    // Scoped-alias metadata. LLVM-C's LLVMMDNodeInContext2 builds uniqued nodes only; a scope and its
    // domain must be `distinct` self-referential nodes (`distinct !{!self, !domain, !"name"}`). LLVM makes
    // a uniqued node distinct when an operand change turns it self-referential (MDNode::
    // handleChangedOperand, "drop uniquing for self-reference cycles"), so: build the node over a
    // temporary node, then LLVMMetadataReplaceAllUsesWith(temporary, node). Pure LLVM-C.
    LLVMMetadataRef selfRefNode(std::vector<LLVMMetadataRef> rest)
    {
        LLVMMetadataRef tmp = LLVMTemporaryMDNode(_ctx, nullptr, 0);
        rest.insert(rest.begin(), tmp);
        LLVMMetadataRef n = LLVMMDNodeInContext2(_ctx, rest.data(), rest.size());
        LLVMMetadataReplaceAllUsesWith(tmp, n); // deletes tmp; n is now distinct
        return n;
    }
    // jitkc.for_'s unroll option on the loop's back edge, as clang's loop pragmas: a distinct self-referential
    // loop ID `!llvm.loop !{!self, !{"llvm.loop.unroll.disable"}}` (count 1), `!{"llvm.loop.unroll.count", n}`
    // or `!{"llvm.loop.unroll.full"}`.
    void loopUnrollMd(LLVMValueRef backEdge, int32_t unroll)
    {
        if(unroll == UNROLL_DEFAULT)
        {
            return;
        }
        const auto str = [&](const char* t) { return LLVMMDStringInContext2(_ctx, t, strlen(t)); };
        std::vector<LLVMMetadataRef> hint;
        if(unroll == UNROLL_FULL)
        {
            hint = {str("llvm.loop.unroll.full")};
        }
        else if(unroll == 1)
        {
            hint = {str("llvm.loop.unroll.disable")};
        }
        else
        {
            hint = {str("llvm.loop.unroll.count"),
                    LLVMValueAsMetadata(LLVMConstInt(
                        LLVMInt32TypeInContext(_ctx), static_cast<unsigned long long>(unroll), 0))};
        }
        LLVMMetadataRef node = LLVMMDNodeInContext2(_ctx, hint.data(), hint.size());
        LLVMSetMetadata(backEdge,
                        LLVMGetMDKindIDInContext(_ctx, "llvm.loop", 9),
                        LLVMMetadataAsValue(_ctx, selfRefNode({node})));
    }
    LLVMMetadataRef aliasScopeNode(uint32_t i)
    {
        if(_scopeNodes.empty())
        {
            std::vector<LLVMMetadataRef> domains;
            for(const std::string& d : _k.aliasDomains)
            {
                std::vector<LLVMMetadataRef> ops;
                if(!d.empty())
                {
                    ops.push_back(LLVMMDStringInContext2(_ctx, d.data(), d.size()));
                }
                domains.push_back(selfRefNode(ops));
            }
            for(const AliasScope& sc : _k.aliasScopes)
            {
                std::vector<LLVMMetadataRef> ops = {domains[sc.domain]};
                if(!sc.name.empty())
                {
                    ops.push_back(LLVMMDStringInContext2(_ctx, sc.name.data(), sc.name.size()));
                }
                _scopeNodes.push_back(selfRefNode(ops));
            }
        }
        return _scopeNodes[i];
    }
    void aliasMd(const Op& op, LLVMValueRef inst)
    {
        if(_tagAlias && (!op.aliasScopes.empty() || !op.noalias.empty()))
        {
            // Inside an alwaysinline device function: LLVM's inliner would deep-clone the scope and domain
            // nodes at every call site (ScopedAliasMetadataDeepCloner), so the copies would no longer be
            // related to the kernel's scopes or to each other. The instruction carries a plain tag (an
            // index, a uniqued node the inliner copies as is) instead; resolveAliasTags() attaches the
            // kernel's own nodes after the device functions are inlined.
            LLVMMetadataRef ix = LLVMValueAsMetadata(
                LLVMConstInt(LLVMInt32TypeInContext(_ctx), _tagged.size(), 0));
            _tagged.push_back(&op);
            LLVMSetMetadata(
                inst, tagKind(), LLVMMetadataAsValue(_ctx, LLVMMDNodeInContext2(_ctx, &ix, 1)));
            return;
        }
        attachAlias(op, inst);
    }
    unsigned tagKind()
    {
        return LLVMGetMDKindIDInContext(_ctx, "jitkc.alias", 9);
    }

public:
    bool hasAliasTags() const
    {
        return !_tagged.empty();
    }
    // After the alwaysinline device functions are inlined: every tagged instruction (in the kernel and in
    // any function left) gets the !alias.scope / !noalias of its BIR op, built from the kernel's scope
    // nodes, and loses the tag. Scopes are declared per kernel, so every inlined copy shares them.
    void resolveAliasTags()
    {
        const unsigned kind = tagKind();
        for(LLVMValueRef f = LLVMGetFirstFunction(_mod); f != nullptr; f = LLVMGetNextFunction(f))
        {
            for(LLVMBasicBlockRef bb = LLVMGetFirstBasicBlock(f); bb != nullptr;
                bb = LLVMGetNextBasicBlock(bb))
            {
                for(LLVMValueRef in = LLVMGetFirstInstruction(bb); in != nullptr;
                    in = LLVMGetNextInstruction(in))
                {
                    LLVMValueRef tag = LLVMGetMetadata(in, kind);
                    if(tag == nullptr)
                    {
                        continue;
                    }
                    LLVMValueRef ix = nullptr;
                    LLVMGetMDNodeOperands(tag, &ix);
                    attachAlias(*_tagged[LLVMConstIntGetZExtValue(ix)], in);
                    LLVMSetMetadata(in, kind, nullptr);
                }
            }
        }
    }

private:
    void attachAlias(const Op& op, LLVMValueRef inst)
    {
        const auto list = [&](const std::vector<uint32_t>& ids, const char* kind) {
            if(ids.empty())
            {
                return;
            }
            std::vector<LLVMMetadataRef> ns;
            ns.reserve(ids.size());
            for(const uint32_t i : ids)
            {
                ns.push_back(aliasScopeNode(i));
            }
            LLVMValueRef node
                = LLVMMetadataAsValue(_ctx, LLVMMDNodeInContext2(_ctx, ns.data(), ns.size()));
            LLVMSetMetadata(
                inst,
                LLVMGetMDKindIDInContext(_ctx, kind, static_cast<unsigned>(strlen(kind))),
                node);
        };
        list(op.aliasScopes, "alias.scope");
        list(op.noalias, "noalias");
    }

    void atomicAccess(const Op& op, LLVMValueRef inst)
    {
        if(op.mem.ordering == Ordering::NOT_ATOMIC)
        {
            return;
        }
        LLVMSetOrdering(inst, ordering(op.mem.ordering));
        LLVMSetAtomicSyncScopeID(inst, scopeId(op.mem.scope));
    }

    std::string region(const Region& r)
    {
        for(size_t i = 0; i < r.ops.size(); ++i)
        {
            // The ops after this one in its region, for fetchKernargsBeforeLoop (read before emit recurses).
            _rest = {r.ops.data() + i + 1, r.ops.size() - i - 1};
            if(auto e = emit(*r.ops[i]); !e.empty())
            {
                return e;
            }
        }
        return {};
    }

    // ---- loops with early exits ----
    // An edge into a loop's exit (break) or next iteration (continue): the block it leaves and its values.
    struct LoopEdge
    {
        LLVMBasicBlockRef from;
        std::vector<LLVMValueRef> vals;
    };
    struct LoopCtx
    {
        LLVMBasicBlockRef cont; // FOR: the latch; WHILE: the header
        LLVMBasicBlockRef exit;
        std::vector<LoopEdge> breaks, conts;
    };

    // Whether a loop body leaves through a break or continue of its own (nested loops own theirs).
    static void loopExits(const Region& r, bool* brk, bool* cont)
    {
        for(const Op* o : r.ops)
        {
            if(o->kind == OpKind::BREAK)
            {
                *brk = true;
            }
            else if(o->kind == OpKind::CONTINUE)
            {
                *cont = true;
            }
            else if(o->kind == OpKind::IF)
            {
                for(const auto& sub : o->regions)
                {
                    loopExits(*sub, brk, cont);
                }
            }
        }
    }

    // One phi per carried value in the current block, in declaration order, from the given edges; a value
    // no edge reaches (the block is unreachable) is poison.
    std::vector<LLVMValueRef> edgePhis(const std::vector<Value*>& types,
                                       const std::vector<LoopEdge>& edges)
    {
        std::vector<LLVMValueRef> out;
        for(size_t i = 0; i < types.size(); ++i)
        {
            if(edges.empty())
            {
                out.push_back(LLVMGetPoison(type(types[i]->type)));
                continue;
            }
            LLVMValueRef phi = LLVMBuildPhi(_b, type(types[i]->type), "");
            for(const LoopEdge& e : edges)
            {
                LLVMValueRef val = e.vals[i];
                LLVMBasicBlockRef from = e.from;
                LLVMAddIncoming(phi, &val, &from, 1);
            }
            out.push_back(phi);
        }
        return out;
    }

    // The exit block's results: the header's values when the loop ends at its test (`fromHead`, the block
    // that tests), merged with every break's values.
    void exitResults(const Op& op,
                     LLVMBasicBlockRef fromHead,
                     const std::vector<LLVMValueRef>& headVals,
                     const std::vector<LoopEdge>& breaks)
    {
        if(breaks.empty())
        {
            for(size_t i = 0; i < op.results.size(); ++i)
            {
                _vals[op.results[i]->id] = headVals[i];
            }
            return;
        }
        std::vector<LoopEdge> edges;
        edges.push_back({.from = fromHead, .vals = headVals});
        edges.insert(edges.end(), breaks.begin(), breaks.end());
        const std::vector<LLVMValueRef> phis = edgePhis(op.results, edges);
        for(size_t i = 0; i < op.results.size(); ++i)
        {
            _vals[op.results[i]->id] = phis[i];
        }
    }

    // A FOR whose body breaks or continues. Blocks: for.head (iv and carried phis, the test), for.body,
    // for.latch (only with a continue: the carried values of every continue and of the fall-through end
    // meet in latch phis, then the step), for.exit (phis merging the test's exit with every break when the
    // loop carries values). Default layout creates latch and exit before the body's blocks; program order
    // moves them after the body, latch first.
    std::string forWithExits(const Op& op, bool hasCont)
    {
        const auto a = [&](size_t i) { return v(op.operands[i]); };
        LLVMBasicBlockRef pre = LLVMGetInsertBlock(_b);
        LLVMBasicBlockRef head = LLVMAppendBasicBlockInContext(_ctx, _fn, "for.head");
        LLVMBasicBlockRef body = LLVMAppendBasicBlockInContext(_ctx, _fn, "for.body");
        LLVMBasicBlockRef latch
            = hasCont ? LLVMAppendBasicBlockInContext(_ctx, _fn, "for.latch") : nullptr;
        LLVMBasicBlockRef exit = LLVMAppendBasicBlockInContext(_ctx, _fn, "for.exit");
        LLVMBuildBr(_b, head);
        LLVMPositionBuilderAtEnd(_b, head);
        LLVMValueRef iv = LLVMBuildPhi(_b, type(op.operands[0]->type), "iv");
        _vals[op.regions[0]->arg->id] = iv;
        const std::vector<Value*>& carried = op.regions[0]->iterArgs;
        std::vector<LLVMValueRef> cphis;
        for(const Value* c : carried)
        {
            cphis.push_back(LLVMBuildPhi(_b, type(c->type), ""));
            _vals[c->id] = cphis.back();
        }
        LLVMBuildCondBr(_b, LLVMBuildICmp(_b, LLVMIntSLT, iv, a(1), ""), body, exit);
        LLVMPositionBuilderAtEnd(_b, body);
        _loops.push_back({.cont = latch, .exit = exit, .breaks = {}, .conts = {}});
        if(auto e = region(*op.regions[0]); !e.empty())
        {
            return e;
        }
        LoopCtx ctx = std::move(_loops.back());
        _loops.pop_back();
        if(_k.programOrderBlocks)
        {
            if(latch != nullptr)
            {
                LLVMMoveBasicBlockAfter(latch, LLVMGetLastBasicBlock(_fn));
            }
            LLVMMoveBasicBlockAfter(exit, LLVMGetLastBasicBlock(_fn));
        }
        // The fall-through end of the body (no exit op ends it): its YIELD gives the next values.
        LLVMBasicBlockRef end = LLVMGetInsertBlock(_b);
        const bool open = LLVMGetBasicBlockTerminator(end) == nullptr;
        std::vector<LLVMValueRef> fallVals;
        if(open)
        {
            const Op* yield = op.regions[0]->ops.empty() ? nullptr : op.regions[0]->ops.back();
            for(size_t i = 0; i < carried.size(); ++i)
            {
                fallVals.push_back(v(yield->operands[i]));
            }
        }
        // The step's block and the carried values it passes to the header.
        LLVMBasicBlockRef stepFrom = nullptr;
        std::vector<LLVMValueRef> nextVals;
        if(latch != nullptr)
        {
            if(open)
            {
                LLVMBuildBr(_b, latch);
                ctx.conts.push_back({.from = end, .vals = fallVals});
            }
            LLVMPositionBuilderAtEnd(_b, latch);
            nextVals = edgePhis(carried, ctx.conts);
            stepFrom = latch;
        }
        else if(open)
        {
            nextVals = fallVals;
            stepFrom = end;
        }
        LLVMValueRef next = nullptr;
        if(stepFrom != nullptr)
        {
            next = LLVMBuildAdd(_b, iv, a(2), "iv.next");
            // jitkc.ir_flags around the jitkc.for_ call: the induction step gets the wrap flags.
            setWrapFlags(next, op.irFlags, op.operands[0]->type, OpKind::ADD);
            loopUnrollMd(LLVMBuildBr(_b, head), op.unroll);
        }
        std::array<LLVMValueRef, 2> inV = {a(0), next};
        std::array<LLVMBasicBlockRef, 2> inB = {pre, stepFrom};
        const unsigned nIn = (next != nullptr) ? 2 : 1;
        LLVMAddIncoming(iv, inV.data(), inB.data(), nIn);
        for(size_t i = 0; i < carried.size(); ++i)
        {
            std::array<LLVMValueRef, 2> cv = {a(3 + i), (next != nullptr) ? nextVals[i] : nullptr};
            LLVMAddIncoming(cphis[i], cv.data(), inB.data(), nIn);
        }
        LLVMPositionBuilderAtEnd(_b, exit);
        exitResults(op, head, cphis, ctx.breaks);
        return {};
    }

    // WHILE: while.head (one phi per carried value, in init order, then the condition region's code),
    // while.body, while.exit. The fall-through end of the body and every continue branch to the header with
    // the next values; the test's exit and every break meet in exit phis when the loop carries values.
    // Default layout creates the exit block before the condition's and the body's blocks; program order moves
    // it after them.
    std::string whileLoop(const Op& op)
    {
        LLVMBasicBlockRef pre = LLVMGetInsertBlock(_b);
        LLVMBasicBlockRef head = LLVMAppendBasicBlockInContext(_ctx, _fn, "while.head");
        LLVMBasicBlockRef body = LLVMAppendBasicBlockInContext(_ctx, _fn, "while.body");
        LLVMBasicBlockRef exit = LLVMAppendBasicBlockInContext(_ctx, _fn, "while.exit");
        LLVMBuildBr(_b, head);
        LLVMPositionBuilderAtEnd(_b, head);
        const Region& cond = *op.regions[0];
        const Region& bodyR = *op.regions[1];
        std::vector<LLVMValueRef> phis;
        for(size_t i = 0; i < op.operands.size(); ++i)
        {
            phis.push_back(LLVMBuildPhi(_b, type(op.operands[i]->type), ""));
            _vals[cond.iterArgs[i]->id] = phis.back();
            _vals[bodyR.iterArgs[i]->id] = phis.back();
        }
        if(auto e = region(cond); !e.empty())
        {
            return e;
        }
        LLVMBasicBlockRef testFrom = LLVMGetInsertBlock(_b);
        LLVMBuildCondBr(_b, v(cond.ops.back()->operands[0]), body, exit);
        LLVMPositionBuilderAtEnd(_b, body);
        _loops.push_back({.cont = head, .exit = exit, .breaks = {}, .conts = {}});
        if(auto e = region(bodyR); !e.empty())
        {
            return e;
        }
        LoopCtx ctx = std::move(_loops.back());
        _loops.pop_back();
        if(_k.programOrderBlocks)
        {
            LLVMMoveBasicBlockAfter(exit, LLVMGetLastBasicBlock(_fn));
        }
        LLVMBasicBlockRef end = LLVMGetInsertBlock(_b);
        if(LLVMGetBasicBlockTerminator(end) == nullptr)
        {
            std::vector<LLVMValueRef> vals;
            vals.reserve(phis.size());
            const Op* yield = bodyR.ops.empty() ? nullptr : bodyR.ops.back();
            for(size_t i = 0; i < phis.size(); ++i)
            {
                vals.push_back(v(yield->operands[i]));
            }
            LLVMBuildBr(_b, head);
            ctx.conts.push_back({.from = end, .vals = std::move(vals)});
        }
        // Header incoming values: the preheader's inits, then every continue and the fall-through end, in
        // program order.
        for(size_t i = 0; i < phis.size(); ++i)
        {
            LLVMValueRef init = v(op.operands[i]);
            LLVMAddIncoming(phis[i], &init, &pre, 1);
            for(const LoopEdge& e : ctx.conts)
            {
                LLVMValueRef val = e.vals[i];
                LLVMBasicBlockRef from = e.from;
                LLVMAddIncoming(phis[i], &val, &from, 1);
            }
        }
        LLVMPositionBuilderAtEnd(_b, exit);
        exitResults(op, testFrom, phis, ctx.breaks);
        return {};
    }

    void branchIfOpen(LLVMBasicBlockRef to)
    {
        if(LLVMGetBasicBlockTerminator(LLVMGetInsertBlock(_b)) == nullptr)
        {
            LLVMBuildBr(_b, to);
        }
    }

    // Emits one op; with line tables, every instruction it builds carries its location, and the enclosing
    // op's location is back in effect for what that op builds after it (a loop's latch, an if's merge).
    std::string emit(const Op& op)
    {
        const bool loop
            = op.kind == OpKind::FOR || op.kind == OpKind::WHILE || op.kind == OpKind::REPEAT;
        if(loop)
        {
            if(_loopDepth == 0)
            {
                fetchKernargsBeforeLoop(op);
            }
            ++_loopDepth;
        }
        std::string e = emitLocated(op);
        if(loop)
        {
            --_loopDepth;
        }
        return e;
    }

    std::string emitLocated(const Op& op)
    {
        if(_lines == nullptr)
        {
            return emitOp(op);
        }
        LLVMMetadataRef outer = _curLoc;
        _curLoc = _lines->location(op.loc);
        LLVMSetCurrentDebugLocation2(_b, _curLoc);
        std::string e = emitOp(op);
        _curLoc = outer;
        LLVMSetCurrentDebugLocation2(_b, _curLoc);
        return e;
    }

    // The kernel line of a body's first op that has a location (0: none): its DISubprogram's line.
    static unsigned firstLine(const Region& r)
    {
        for(const Op* o : r.ops)
        {
            if(!o->loc.empty())
            {
                return LineTables::outerLine(o->loc);
            }
            for(const auto& sub : o->regions)
            {
                if(const unsigned l = firstLine(*sub); l != 0)
                {
                    return l;
                }
            }
        }
        return 0;
    }

    std::string emitOp(const Op& op)
    {
        const Type rt = (op.result != nullptr) ? op.result->type : Type::voidTy();
        const auto set = [&](LLVMValueRef x) {
            if(op.fmf && LLVMIsAInstruction(x) && LLVMCanValueUseFastMathFlags(x))
            {
                // An explicit fused multiply-add already has the rounding the kernel asked for: no `contract` on it,
                // so the backend cannot fuse it further (AMDGPU folds two FMAs of f16-extended operands into
                // v_dot2c_f32_f16 on gfx942 / gfx950 but not gfx90a, which changes the bits per target family).
                LLVMSetFastMathFlags(
                    x, op.kind == OpKind::FMA ? (op.fmf & ~LLVMFastMathAllowContract) : op.fmf);
            }
            // jitkc.ir_flags (constant-folded results are not instructions and carry no flags).
            if(op.irFlags && LLVMIsAInstruction(x))
            {
                if(op.kind == OpKind::ADD || op.kind == OpKind::SUB || op.kind == OpKind::MUL
                   || op.kind == OpKind::SHL || op.kind == OpKind::NEG)
                {
                    setWrapFlags(x, op.irFlags, rt, op.kind);
                }
                if(op.kind == OpKind::PTR_ADD && (op.irFlags & 4))
                {
                    LLVMSetIsInBounds(x, 1);
                }
            }
            _vals[op.result->id] = x;
        };
        const auto a = [&](size_t i) { return v(op.operands[i]); };
        const Type at = op.operands.empty() ? Type::voidTy() : op.operands[0]->type;
        const bool fl = at.isFloatElem();
        switch(op.kind)
        {
        case OpKind::CONST_INT:
        {
            LLVMValueRef c
                = LLVMConstInt(scalar(rt.scalar), static_cast<unsigned long long>(op.intAttr), 1);
            set(rt.isVector() ? splat(c, rt.lanes) : c);
            return {};
        }
        case OpKind::CONST_FLOAT:
        {
            LLVMValueRef c = LLVMConstReal(scalar(rt.scalar), op.floatAttr);
            set(rt.isVector() ? splat(c, rt.lanes) : c);
            return {};
        }
        case OpKind::ADD:
            set(fl ? LLVMBuildFAdd(_b, a(0), a(1), "") : LLVMBuildAdd(_b, a(0), a(1), ""));
            return {};
        case OpKind::SUB:
            set(fl ? LLVMBuildFSub(_b, a(0), a(1), "") : LLVMBuildSub(_b, a(0), a(1), ""));
            return {};
        case OpKind::MUL:
            set(fl ? LLVMBuildFMul(_b, a(0), a(1), "") : LLVMBuildMul(_b, a(0), a(1), ""));
            return {};
        // Integer div/rem truncate toward zero (C semantics); op.isUnsigned selects udiv/urem.
        case OpKind::DIV:
            set(byOperandKind(fl, op.isUnsigned, &LLVMBuildFDiv, &LLVMBuildUDiv, &LLVMBuildSDiv)(
                _b, a(0), a(1), ""));
            return {};
        case OpKind::REM:
            set(byOperandKind(fl, op.isUnsigned, &LLVMBuildFRem, &LLVMBuildURem, &LLVMBuildSRem)(
                _b, a(0), a(1), ""));
            return {};
        case OpKind::MIN:
            set(callIntrinsic(std::string(byOperandKind<const char*>(
                                  fl, op.isUnsigned, "llvm.minnum", "llvm.umin", "llvm.smin"))
                                  + mangle(at),
                              type(at),
                              {a(0), a(1)}));
            return {};
        case OpKind::MAX:
            set(callIntrinsic(std::string(byOperandKind<const char*>(
                                  fl, op.isUnsigned, "llvm.maxnum", "llvm.umax", "llvm.smax"))
                                  + mangle(at),
                              type(at),
                              {a(0), a(1)}));
            return {};
        case OpKind::AND:
            set(LLVMBuildAnd(_b, a(0), a(1), ""));
            return {};
        case OpKind::OR:
            set(LLVMBuildOr(_b, a(0), a(1), ""));
            return {};
        case OpKind::XOR:
            set(LLVMBuildXor(_b, a(0), a(1), ""));
            return {};
        case OpKind::SHL:
            set(LLVMBuildShl(_b, a(0), a(1), ""));
            return {};
        case OpKind::SHR:
            set(op.isUnsigned ? LLVMBuildLShr(_b, a(0), a(1), "")
                              : LLVMBuildAShr(_b, a(0), a(1), ""));
            return {};
        case OpKind::NEG:
            set(fl ? LLVMBuildFNeg(_b, a(0), "") : LLVMBuildNeg(_b, a(0), ""));
            return {};
        case OpKind::NOT:
            set(LLVMBuildNot(_b, a(0), ""));
            return {};
        case OpKind::SQRT:
            set(callIntrinsic("llvm.sqrt" + mangle(at), type(at), {a(0)}));
            return {};
        case OpKind::RSQRT:
        {
            LLVMValueRef s = callIntrinsic("llvm.sqrt" + mangle(at), type(at), {a(0)});
            LLVMValueRef one = LLVMConstReal(scalar(at.scalar), 1.0);
            set(LLVMBuildFDiv(_b, at.isVector() ? splat(one, at.lanes) : one, s, ""));
            return {};
        }
        case OpKind::EXP:
            set(callIntrinsic("llvm.exp" + mangle(at), type(at), {a(0)}));
            return {};
        case OpKind::EXP2:
            set(callIntrinsic("llvm.exp2" + mangle(at), type(at), {a(0)}));
            return {};
        case OpKind::LOG:
            set(callIntrinsic("llvm.log" + mangle(at), type(at), {a(0)}));
            return {};
        case OpKind::LOG2:
            set(callIntrinsic("llvm.log2" + mangle(at), type(at), {a(0)}));
            return {};
        case OpKind::FLOOR:
            set(callIntrinsic("llvm.floor" + mangle(at), type(at), {a(0)}));
            return {};
        case OpKind::CEIL:
            set(callIntrinsic("llvm.ceil" + mangle(at), type(at), {a(0)}));
            return {};
        case OpKind::ABS:
            if(fl)
            {
                set(callIntrinsic("llvm.fabs" + mangle(at), type(at), {a(0)}));
            }
            else
            {
                set(callIntrinsic("llvm.abs" + mangle(at),
                                  type(at),
                                  {a(0), LLVMConstInt(LLVMInt1TypeInContext(_ctx), 0, 0)}));
            }
            return {};
        case OpKind::FMA:
            set(callIntrinsic("llvm.fma" + mangle(at), type(at), {a(0), a(1), a(2)}));
            return {};
        case OpKind::CMP:
        {
            static const std::array<LLVMIntPredicate, 6> s_ip
                = {LLVMIntSLT, LLVMIntSLE, LLVMIntSGT, LLVMIntSGE, LLVMIntEQ, LLVMIntNE};
            static const std::array<LLVMIntPredicate, 6> s_up
                = {LLVMIntULT, LLVMIntULE, LLVMIntUGT, LLVMIntUGE, LLVMIntEQ, LLVMIntNE};
            static const std::array<LLVMRealPredicate, 14> s_fp = {LLVMRealOLT,
                                                                   LLVMRealOLE,
                                                                   LLVMRealOGT,
                                                                   LLVMRealOGE,
                                                                   LLVMRealOEQ,
                                                                   LLVMRealUNE,
                                                                   LLVMRealORD,
                                                                   LLVMRealUNO,
                                                                   LLVMRealONE,
                                                                   LLVMRealUEQ,
                                                                   LLVMRealULT,
                                                                   LLVMRealULE,
                                                                   LLVMRealUGT,
                                                                   LLVMRealUGE};
            set(fl ? LLVMBuildFCmp(_b, s_fp[op.intAttr], a(0), a(1), "")
                   : LLVMBuildICmp(_b, (op.isUnsigned ? s_up : s_ip)[op.intAttr], a(0), a(1), ""));
            return {};
        }
        case OpKind::SELECT:
            set(LLVMBuildSelect(_b, a(0), a(1), a(2), ""));
            return {};
        case OpKind::CAST:
        {
            const Type& from = at;
            LLVMTypeRef to = type(rt);
            if(op.intAttr == 1) // v:trunc(T)
            {
                set(LLVMBuildTrunc(_b, a(0), to, ""));
                return {};
            }
            if(rt.scalar == Scalar::I1 && from.isFloatElem())
            {
                // Float to i1 is v != 0 (NaN is true), not fptosi/fptoui: those are poison for 1.0
                // and cannot be selected for bf16.
                set(LLVMBuildFCmp(_b, LLVMRealUNE, a(0), LLVMConstNull(type(from)), ""));
                return {};
            }
            if(op.isUnsigned) // v:ucast(T)
            {
                if(from.isFloatElem())
                {
                    set(LLVMBuildFPToUI(_b, a(0), to, ""));
                }
                else if(rt.isFloatElem())
                {
                    set(LLVMBuildUIToFP(_b, a(0), to, ""));
                }
                else
                {
                    set(LLVMBuildIntCast2(_b, a(0), to, 0, ""));
                }
                return {};
            }
            if(from.isFloatElem() && rt.isFloatElem())
            {
                set(LLVMBuildFPCast(_b, a(0), to, ""));
            }
            else if(from.isFloatElem())
            {
                set(LLVMBuildFPToSI(_b, a(0), to, ""));
            }
            else if(rt.isFloatElem())
            {
                set(from.scalar == Scalar::I1 ? LLVMBuildUIToFP(_b, a(0), to, "")
                                              : LLVMBuildSIToFP(_b, a(0), to, ""));
            }
            else if(rt.scalar == Scalar::I1)
            {
                set(LLVMBuildICmp(_b, LLVMIntNE, a(0), LLVMConstNull(type(from)), ""));
            }
            else
            {
                set(LLVMBuildIntCast2(_b, a(0), to, from.scalar == Scalar::I1 ? 0 : 1, ""));
            }
            return {};
        }
        case OpKind::BITCAST:
            if(!op.operands[0]->type.isPointer() && rt.isPointer())
            {
                set(LLVMBuildIntToPtr(_b, a(0), type(rt), ""));
            }
            else if(op.operands[0]->type.isPointer() && !rt.isPointer())
            {
                set(LLVMBuildPtrToInt(_b, a(0), type(rt), ""));
            }
            else
            {
                set(LLVMBuildBitCast(_b, a(0), type(rt), ""));
            }
            return {};
        case OpKind::OPAQUE_VALUE:
        {
            LLVMTypeRef t = type(rt);
            LLVMTypeRef fty = LLVMFunctionType(t, &t, 1, 0);
            // intAttr bit 0: SGPR ("=s,0") instead of VGPR; bit 1: no side effect (movable).
            const char* cons = ((op.intAttr & 1) != 0) ? "=s,0" : "=v,0";
            LLVMValueRef asmv = LLVMGetInlineAsm(fty,
                                                 const_cast<char*>(""),
                                                 0,
                                                 const_cast<char*>(cons),
                                                 4,
                                                 ((op.intAttr & 2) != 0) ? 0 : 1,
                                                 0,
                                                 LLVMInlineAsmDialectATT,
                                                 0);
            LLVMValueRef arg = a(0);
            set(LLVMBuildCall2(_b, fty, asmv, &arg, 1, ""));
            return {};
        }
        case OpKind::PTR_ADD:
        {
            LLVMValueRef idx = a(1);
            LLVMTypeRef elem = op.operands[0]->type.lanes > 1
                                   ? LLVMVectorType(scalar(at.scalar), at.lanes)
                                   : scalar(at.scalar);
            set(LLVMBuildGEP2(_b, elem, a(0), &idx, 1, ""));
            return {};
        }
        case OpKind::GEP:
        {
            auto agg = parseAggType(op.strAttr);
            if(!agg)
            {
                return "codegen: bad gep type '" + op.strAttr + "'";
            }
            LLVMTypeRef ty = type(agg->elem);
            for(size_t i = agg->dims.size(); i-- > 0;)
            {
                ty = LLVMArrayType2(ty, agg->dims[i]);
            }
            std::vector<LLVMValueRef> ix;
            for(size_t i = 1; i < op.operands.size(); ++i)
            {
                ix.push_back(a(i));
            }
            // jitkc.ir_flags: inbounds and nuw are the GEP's own no-wrap flags (also on a GEP the builder
            // folds into a constant expression, e.g. constant indices into an LDS global).
            const LLVMGEPNoWrapFlags nw = (((op.irFlags & 4) != 0) ? LLVMGEPFlagInBounds : 0)
                                          | (((op.irFlags & 2) != 0) ? LLVMGEPFlagNUW : 0);
            _vals[op.result->id] = LLVMBuildGEPWithNoWrapFlags(
                _b, ty, a(0), ix.data(), static_cast<unsigned>(ix.size()), "", nw);
            return {};
        }
        case OpKind::LOAD:
        {
            LLVMValueRef l = LLVMBuildLoad2(_b, type(rt), a(0), "");
            LLVMSetAlignment(l, (op.align != 0u) ? op.align : naturalAlign(rt));
            if(op.hasRange)
            {
                // !range !{lo, hi + 1} (half-open in LLVM; the BIR range is inclusive).
                LLVMTypeRef it = scalar(rt.scalar);
                std::array<LLVMMetadataRef, 2> r
                    = {LLVMValueAsMetadata(
                           LLVMConstInt(it, static_cast<unsigned long long>(op.rangeLo), 1)),
                       LLVMValueAsMetadata(
                           LLVMConstInt(it, static_cast<unsigned long long>(op.rangeHi) + 1, 1))};
                LLVMSetMetadata(
                    l,
                    LLVMGetMDKindIDInContext(_ctx, "range", 5),
                    LLVMMetadataAsValue(_ctx, LLVMMDNodeInContext2(_ctx, r.data(), r.size())));
            }
            memFlags(op, l);
            atomicAccess(op, l);
            memMd(op, l);
            aliasMd(op, l);
            set(l);
            return {};
        }
        case OpKind::STORE:
        {
            LLVMValueRef s = LLVMBuildStore(_b, a(1), a(0));
            LLVMSetAlignment(s, (op.align != 0u) ? op.align : naturalAlign(op.operands[1]->type));
            memFlags(op, s);
            atomicAccess(op, s);
            memMd(op, s);
            aliasMd(op, s);
            return {};
        }
        case OpKind::ATOMIC_RMW:
        {
            static const std::array<LLVMAtomicRMWBinOp, 14> s_ops = {LLVMAtomicRMWBinOpAdd,
                                                                     LLVMAtomicRMWBinOpSub,
                                                                     LLVMAtomicRMWBinOpAnd,
                                                                     LLVMAtomicRMWBinOpOr,
                                                                     LLVMAtomicRMWBinOpXor,
                                                                     LLVMAtomicRMWBinOpXchg,
                                                                     LLVMAtomicRMWBinOpMax,
                                                                     LLVMAtomicRMWBinOpMin,
                                                                     LLVMAtomicRMWBinOpUMax,
                                                                     LLVMAtomicRMWBinOpUMin,
                                                                     LLVMAtomicRMWBinOpFAdd,
                                                                     LLVMAtomicRMWBinOpFSub,
                                                                     LLVMAtomicRMWBinOpFMax,
                                                                     LLVMAtomicRMWBinOpFMin};
            LLVMValueRef x = LLVMBuildAtomicRMWSyncScope(_b,
                                                         s_ops[op.intAttr],
                                                         a(0),
                                                         a(1),
                                                         ordering(op.mem.ordering),
                                                         scopeId(op.mem.scope));
            memFlags(op, x);
            memMd(op, x);
            aliasMd(op, x);
            set(x);
            return {};
        }
        case OpKind::ATOMIC_CAS:
        {
            LLVMValueRef x = LLVMBuildAtomicCmpXchgSyncScope(_b,
                                                             a(0),
                                                             a(1),
                                                             a(2),
                                                             ordering(op.mem.ordering),
                                                             ordering(op.mem.failOrdering),
                                                             scopeId(op.mem.scope));
            if(op.mem.weak)
            {
                LLVMSetWeak(x, 1);
            }
            memFlags(op, x);
            memMd(op, x);
            aliasMd(op, x);
            _vals[op.results[0]->id] = LLVMBuildExtractValue(_b, x, 0, "");
            _vals[op.results[1]->id] = LLVMBuildExtractValue(_b, x, 1, "");
            return {};
        }
        case OpKind::FENCE:
            LLVMBuildFenceSyncScope(_b, ordering(op.mem.ordering), scopeId(op.mem.scope), "");
            return {};
        case OpKind::INLINE_ASM:
        {
            std::vector<LLVMTypeRef> tys;
            std::vector<LLVMValueRef> args;
            for(size_t i = 0; i < op.operands.size(); ++i)
            {
                args.push_back(a(i));
                tys.push_back(LLVMTypeOf(args.back()));
            }
            // Several outputs: LLVM's struct return, one extractvalue per result (in output order).
            LLVMTypeRef ret = type(rt);
            if(!op.results.empty())
            {
                std::vector<LLVMTypeRef> fs;
                fs.reserve(op.results.size());
                for(const Value* r : op.results)
                {
                    fs.push_back(type(r->type));
                }
                ret = LLVMStructTypeInContext(_ctx, fs.data(), static_cast<unsigned>(fs.size()), 0);
            }
            LLVMTypeRef fty
                = LLVMFunctionType(ret, tys.data(), static_cast<unsigned>(tys.size()), 0);
            LLVMValueRef asmv = LLVMGetInlineAsm(fty,
                                                 const_cast<char*>(op.strAttr.data()),
                                                 op.strAttr.size(),
                                                 const_cast<char*>(op.strAttr2.data()),
                                                 op.strAttr2.size(),
                                                 ((op.intAttr & 1) != 0) ? 1 : 0,
                                                 0,
                                                 LLVMInlineAsmDialectATT,
                                                 0);
            LLVMValueRef c = LLVMBuildCall2(
                _b, fty, asmv, args.data(), static_cast<unsigned>(args.size()), "");
            if(op.result != nullptr)
            {
                set(c);
            }
            for(size_t i = 0; i < op.results.size(); ++i)
            {
                _vals[op.results[i]->id]
                    = LLVMBuildExtractValue(_b, c, static_cast<unsigned>(i), "");
            }
            return {};
        }
        case OpKind::SHUFFLE:
        {
            std::vector<LLVMValueRef> m;
            LLVMTypeRef i32 = LLVMInt32TypeInContext(_ctx);
            size_t pos = 0;
            while(pos <= op.strAttr.size())
            {
                const size_t c = op.strAttr.find(',', pos);
                const long lane = std::strtol(op.strAttr.c_str() + pos, nullptr, 10);
                m.push_back(lane < 0 ? LLVMGetPoison(i32)
                                     : LLVMConstInt(i32, static_cast<unsigned long long>(lane), 0));
                if(c == std::string::npos)
                {
                    break;
                }
                pos = c + 1;
            }
            set(LLVMBuildShuffleVector(
                _b, a(0), a(1), LLVMConstVector(m.data(), static_cast<unsigned>(m.size())), ""));
            return {};
        }
        case OpKind::REPEAT:
        {
            LLVMBasicBlockRef body = LLVMAppendBasicBlockInContext(_ctx, _fn, "repeat.body");
            LLVMBasicBlockRef exit = LLVMAppendBasicBlockInContext(_ctx, _fn, "repeat.exit");
            LLVMBuildBr(_b, body);
            LLVMPositionBuilderAtEnd(_b, body);
            if(auto e = region(*op.regions[0]); !e.empty())
            {
                return e;
            }
            if(_k.programOrderBlocks)
            {
                LLVMMoveBasicBlockAfter(exit, LLVMGetLastBasicBlock(_fn));
            }
            if(LLVMGetBasicBlockTerminator(LLVMGetInsertBlock(_b)) == nullptr)
            {
                LLVMBuildCondBr(_b, v(op.regions[0]->ops.back()->operands[0]), exit, body);
            }
            LLVMPositionBuilderAtEnd(_b, exit);
            return {};
        }
        case OpKind::ATOMIC_ADD:
        {
            const unsigned agent = LLVMGetSyncScopeID(_ctx, "agent", 5);
            const Type& vt = op.operands[1]->type;
            LLVMValueRef x = LLVMBuildAtomicRMWSyncScope(_b,
                                                         vt.isFloatElem() ? LLVMAtomicRMWBinOpFAdd
                                                                          : LLVMAtomicRMWBinOpAdd,
                                                         a(0),
                                                         a(1),
                                                         LLVMAtomicOrderingMonotonic,
                                                         agent);
            aliasMd(op, x);
            set(x);
            return {};
        }
        case OpKind::LDS_ALLOC:
        {
            LLVMTypeRef arr = LLVMArrayType2(scalar(rt.scalar), static_cast<uint64_t>(op.intAttr));
            // Named by allocation order or by the kernel (Op::strAttr), never by op id: LLVM lays LDS out by
            // alignment, size, then name, so the name reaches the code object.
            const std::string name = "__jitkc_lds_" + op.strAttr;
            LLVMValueRef g = LLVMAddGlobalInAddressSpace(
                _mod, arr, name.c_str(), static_cast<unsigned>(Space::LDS));
            LLVMSetInitializer(g, LLVMGetUndef(arr));
            LLVMSetLinkage(g, LLVMInternalLinkage);
            LLVMSetAlignment(g, 16);
            set(g);
            return {};
        }
        case OpKind::VAR_ALLOC:
        {
            // Allocas live in the entry block so SROA/mem2reg promotes them to registers.
            LLVMBasicBlockRef cur = LLVMGetInsertBlock(_b);
            LLVMValueRef first = LLVMGetFirstInstruction(_entry);
            if(first != nullptr)
            {
                LLVMPositionBuilderBefore(_b, first);
            }
            else
            {
                LLVMPositionBuilderAtEnd(_b, _entry);
            }
            const Type et = rt;
            LLVMTypeRef elem
                = et.lanes > 1 ? LLVMVectorType(scalar(et.scalar), et.lanes) : scalar(et.scalar);
            set(LLVMBuildAlloca(_b, elem, ""));
            LLVMPositionBuilderAtEnd(_b, cur);
            return {};
        }
        case OpKind::VEC_SPLAT:
            set(splat(a(0), rt.lanes));
            return {};
        case OpKind::VEC_EXTRACT:
            set(LLVMBuildExtractElement(
                _b, a(0), LLVMConstInt(LLVMInt32TypeInContext(_ctx), op.intAttr, 0), ""));
            return {};
        case OpKind::VEC_INSERT:
            set(LLVMBuildInsertElement(
                _b, a(0), a(1), LLVMConstInt(LLVMInt32TypeInContext(_ctx), op.intAttr, 0), ""));
            return {};
        case OpKind::VEC_BUILD:
        {
            LLVMValueRef acc = LLVMGetUndef(type(rt));
            for(size_t i = 0; i < op.operands.size(); ++i)
            {
                acc = LLVMBuildInsertElement(
                    _b, acc, a(i), LLVMConstInt(LLVMInt32TypeInContext(_ctx), i, 0), "");
            }
            set(acc);
            return {};
        }
        case OpKind::THREAD_ID:
        {
            static const std::array<const char*, 3> s_n = {"llvm.amdgcn.workitem.id.x",
                                                           "llvm.amdgcn.workitem.id.y",
                                                           "llvm.amdgcn.workitem.id.z"};
            set(callIntrinsic(s_n[op.intAttr], LLVMInt32TypeInContext(_ctx), {}));
            return {};
        }
        case OpKind::BLOCK_ID:
        {
            static const std::array<const char*, 3> s_n = {"llvm.amdgcn.workgroup.id.x",
                                                           "llvm.amdgcn.workgroup.id.y",
                                                           "llvm.amdgcn.workgroup.id.z"};
            set(callIntrinsic(s_n[op.intAttr], LLVMInt32TypeInContext(_ctx), {}));
            return {};
        }
        case OpKind::BARRIER:
        {
            if(op.intAttr == 2)
            {
                // Wave scope: lanes of one wave hand data over through LDS. No s_barrier; the
                // wavefront fences keep the compiler from reordering the LDS ops across it.
                const unsigned wv = LLVMGetSyncScopeID(_ctx, "wavefront", 9);
                LLVMBuildFenceSyncScope(_b, LLVMAtomicOrderingRelease, wv, "");
                callIntrinsic("llvm.amdgcn.wave.barrier", LLVMVoidTypeInContext(_ctx), {});
                LLVMBuildFenceSyncScope(_b, LLVMAtomicOrderingAcquire, wv, "");
                return {};
            }
            const unsigned wg = LLVMGetSyncScopeID(_ctx, "workgroup", 9);
            LLVMValueRef rel = LLVMBuildFenceSyncScope(_b, LLVMAtomicOrderingRelease, wg, "");
            callIntrinsic("llvm.amdgcn.s.barrier", LLVMVoidTypeInContext(_ctx), {});
            LLVMValueRef acq = LLVMBuildFenceSyncScope(_b, LLVMAtomicOrderingAcquire, wg, "");
            if(op.intAttr == 1)
            {
                // Memory model relaxation annotation: the fences only order the local (LDS) address space.
                std::array<LLVMMetadataRef, 2> kv
                    = {LLVMMDStringInContext2(_ctx, "amdgpu-synchronize-as", 21),
                       LLVMMDStringInContext2(_ctx, "local", 5)};
                LLVMValueRef md
                    = LLVMMetadataAsValue(_ctx, LLVMMDNodeInContext2(_ctx, kv.data(), kv.size()));
                const unsigned kind = LLVMGetMDKindIDInContext(_ctx, "mmra", 4);
                LLVMSetMetadata(rel, kind, md);
                LLVMSetMetadata(acq, kind, md);
            }
            return {};
        }
        case OpKind::INTRINSIC:
        {
            if(LLVMLookupIntrinsicID(op.strAttr.c_str(), op.strAttr.size()) == 0)
            {
                return (op.loc.empty() ? "" : op.loc + ": ") + std::string("intrinsic: '")
                       + op.strAttr + "' is not an LLVM intrinsic";
            }
            std::vector<LLVMValueRef> args;
            args.reserve(op.operands.size());
            for(size_t i = 0; i < op.operands.size(); ++i)
            {
                args.push_back(a(i));
            }
            if(op.intAttr == 1)
            {
                // A struct-returning intrinsic: call it with {T, T, ...}, then hand the fields to the
                // kernel as one vector (lane i = field i); the extract/insert pairs fold away.
                std::vector<LLVMTypeRef> fields(rt.lanes, scalar(rt.scalar));
                LLVMTypeRef st = LLVMStructTypeInContext(_ctx, fields.data(), rt.lanes, 0);
                LLVMValueRef c = callIntrinsic(op.strAttr, st, args);
                LLVMValueRef vec = LLVMGetUndef(type(rt));
                for(uint32_t i = 0; i < rt.lanes; ++i)
                {
                    vec = LLVMBuildInsertElement(_b,
                                                 vec,
                                                 LLVMBuildExtractValue(_b, c, i, ""),
                                                 LLVMConstInt(LLVMInt32TypeInContext(_ctx), i, 0),
                                                 "");
                }
                set(vec);
                return {};
            }
            LLVMValueRef c = callIntrinsic(op.strAttr, type(rt), args);
            aliasMd(op, c);
            if(op.result != nullptr)
            {
                set(c);
            }
            return {};
        }
        case OpKind::FOR:
        {
            bool brk = false;
            bool cont = false;
            loopExits(*op.regions[0], &brk, &cont);
            if(brk || cont)
            {
                return forWithExits(op, cont);
            }
            LLVMBasicBlockRef pre = LLVMGetInsertBlock(_b);
            LLVMBasicBlockRef head = LLVMAppendBasicBlockInContext(_ctx, _fn, "for.head");
            LLVMBasicBlockRef body = LLVMAppendBasicBlockInContext(_ctx, _fn, "for.body");
            LLVMBasicBlockRef exit = LLVMAppendBasicBlockInContext(_ctx, _fn, "for.exit");
            LLVMBuildBr(_b, head);
            LLVMPositionBuilderAtEnd(_b, head);
            LLVMValueRef iv = LLVMBuildPhi(_b, type(op.operands[0]->type), "iv");
            _vals[op.regions[0]->arg->id] = iv;
            // iter_args: one header phi per carried value, in declaration order, after iv's.
            const std::vector<Value*>& carried = op.regions[0]->iterArgs;
            std::vector<LLVMValueRef> cphis;
            for(const Value* c : carried)
            {
                cphis.push_back(LLVMBuildPhi(_b, type(c->type), ""));
                _vals[c->id] = cphis.back();
            }
            LLVMBuildCondBr(_b, LLVMBuildICmp(_b, LLVMIntSLT, iv, a(1), ""), body, exit);
            LLVMPositionBuilderAtEnd(_b, body);
            if(auto e = region(*op.regions[0]); !e.empty())
            {
                return e;
            }
            if(_k.programOrderBlocks)
            {
                LLVMMoveBasicBlockAfter(exit, LLVMGetLastBasicBlock(_fn));
            }
            LLVMBasicBlockRef latch = LLVMGetInsertBlock(_b);
            LLVMValueRef next = nullptr;
            if(LLVMGetBasicBlockTerminator(latch) == nullptr)
            {
                next = LLVMBuildAdd(_b, iv, a(2), "iv.next");
                // jitkc.ir_flags around the jitkc.for_ call: the induction step gets the wrap flags.
                setWrapFlags(next, op.irFlags, op.operands[0]->type, OpKind::ADD);
                loopUnrollMd(LLVMBuildBr(_b, head), op.unroll);
            }
            std::array<LLVMValueRef, 2> inV = {a(0), next};
            std::array<LLVMBasicBlockRef, 2> inB = {pre, latch};
            LLVMAddIncoming(iv, inV.data(), inB.data(), (next != nullptr) ? 2 : 1);
            const Op* yield = carried.empty() ? nullptr : op.regions[0]->ops.back();
            for(size_t i = 0; i < carried.size(); ++i)
            {
                std::array<LLVMValueRef, 2> cv
                    = {a(3 + i), (next != nullptr) ? v(yield->operands[i]) : nullptr};
                LLVMAddIncoming(cphis[i], cv.data(), inB.data(), (next != nullptr) ? 2 : 1);
                // The loop exits only from its header: the results are the header phis.
                _vals[op.results[i]->id] = cphis[i];
            }
            LLVMPositionBuilderAtEnd(_b, exit);
            return {};
        }
        case OpKind::IF:
        {
            LLVMBasicBlockRef thenB = LLVMAppendBasicBlockInContext(_ctx, _fn, "if.then");
            LLVMBasicBlockRef elseB = op.regions.size() > 1
                                          ? LLVMAppendBasicBlockInContext(_ctx, _fn, "if.else")
                                          : nullptr;
            LLVMBasicBlockRef merge = LLVMAppendBasicBlockInContext(_ctx, _fn, "if.end");
            LLVMBuildCondBr(_b, a(0), thenB, (elseB != nullptr) ? elseB : merge);
            LLVMPositionBuilderAtEnd(_b, thenB);
            if(auto e = region(*op.regions[0]); !e.empty())
            {
                return e;
            }
            // IF with results: the block each body ends in, when it falls through to the merge block.
            const auto openEnd = [&]() -> LLVMBasicBlockRef {
                LLVMBasicBlockRef cur = LLVMGetInsertBlock(_b);
                return LLVMGetBasicBlockTerminator(cur) ? nullptr : cur;
            };
            LLVMBasicBlockRef thenEnd = openEnd();
            LLVMBasicBlockRef elseEnd = nullptr;
            branchIfOpen(merge);
            if(elseB != nullptr)
            {
                if(_k.programOrderBlocks)
                {
                    LLVMMoveBasicBlockAfter(elseB, LLVMGetLastBasicBlock(_fn));
                }
                LLVMPositionBuilderAtEnd(_b, elseB);
                if(auto e = region(*op.regions[1]); !e.empty())
                {
                    return e;
                }
                elseEnd = openEnd();
                branchIfOpen(merge);
            }
            if(_k.programOrderBlocks)
            {
                LLVMMoveBasicBlockAfter(merge, LLVMGetLastBasicBlock(_fn));
            }
            LLVMPositionBuilderAtEnd(_b, merge);
            // One merge phi per result, in declaration order: [then value, then end], [else value, else end].
            // When neither body reaches the merge block (both return), the results are poison.
            for(size_t i = 0; i < op.results.size(); ++i)
            {
                std::vector<LLVMValueRef> vs;
                std::vector<LLVMBasicBlockRef> bs;
                if(thenEnd != nullptr)
                {
                    vs.push_back(v(op.regions[0]->ops.back()->operands[i]));
                    bs.push_back(thenEnd);
                }
                if(elseEnd != nullptr)
                {
                    vs.push_back(v(op.regions[1]->ops.back()->operands[i]));
                    bs.push_back(elseEnd);
                }
                if(vs.empty())
                {
                    _vals[op.results[i]->id] = LLVMGetPoison(type(op.results[i]->type));
                    continue;
                }
                LLVMValueRef phi = LLVMBuildPhi(_b, type(op.results[i]->type), "");
                LLVMAddIncoming(phi, vs.data(), bs.data(), static_cast<unsigned>(vs.size()));
                _vals[op.results[i]->id] = phi;
            }
            return {};
        }
        case OpKind::CALL:
        {
            const Function& fn = *_k.funcs[op.intAttr];
            std::vector<LLVMValueRef> args;
            args.reserve(op.operands.size());
            for(size_t i = 0; i < op.operands.size(); ++i)
            {
                args.push_back(a(i));
            }
            LLVMValueRef c = LLVMBuildCall2(_b,
                                            _funcTypes[op.intAttr],
                                            _funcs[op.intAttr],
                                            args.data(),
                                            static_cast<unsigned>(args.size()),
                                            "");
            if(fn.results.size() == 1)
            {
                set(c);
            }
            else
            {
                for(size_t i = 0; i < op.results.size(); ++i)
                {
                    _vals[op.results[i]->id]
                        = LLVMBuildExtractValue(_b, c, static_cast<unsigned>(i), "");
                }
            }
            return {};
        }
        case OpKind::FUNC_RET:
        {
            if(op.operands.empty())
            {
                LLVMBuildRetVoid(_b);
            }
            else if(op.operands.size() == 1)
            {
                LLVMBuildRet(_b, a(0));
            }
            else
            {
                LLVMValueRef agg = LLVMGetUndef(LLVMGetReturnType(_funcTypes[_curFunc]));
                for(size_t i = 0; i < op.operands.size(); ++i)
                {
                    agg = LLVMBuildInsertValue(_b, agg, a(i), static_cast<unsigned>(i), "");
                }
                LLVMBuildRet(_b, agg);
            }
            return {};
        }
        case OpKind::WHILE:
            return whileLoop(op);
        case OpKind::BREAK:
        case OpKind::CONTINUE:
        {
            // The innermost loop being emitted is the target (the verifier checked the nesting). The edge's
            // values become incoming values of the exit phis (break) or of the latch / header phis
            // (continue). The block ends here; the region has no further ops.
            LoopCtx& c = _loops.back();
            std::vector<LLVMValueRef> vals;
            vals.reserve(op.operands.size());
            for(size_t i = 0; i < op.operands.size(); ++i)
            {
                vals.push_back(a(i));
            }
            const bool isBreak = op.kind == OpKind::BREAK;
            (isBreak ? c.breaks : c.conts)
                .push_back({.from = LLVMGetInsertBlock(_b), .vals = std::move(vals)});
            LLVMBuildBr(_b, isBreak ? c.exit : c.cont);
            return {};
        }
        case OpKind::YIELD:
            return {}; // consumed by the enclosing FOR (latch phi inputs), WHILE (condition, next values),
        // REPEAT (exit condition) or IF (merge phis)
        case OpKind::RETURN:
        {
            LLVMBuildRetVoid(_b);
            // Code after a return in the same region is unreachable; give it a block of its own.
            LLVMPositionBuilderAtEnd(_b, LLVMAppendBasicBlockInContext(_ctx, _fn, "after.ret"));
            return {};
        }
        }
        return std::string("codegen: unhandled op ") + opName(op.kind);
    }

    LLVMValueRef splat(LLVMValueRef s, uint32_t lanes)
    {
        LLVMTypeRef vt = LLVMVectorType(LLVMTypeOf(s), lanes);
        LLVMValueRef acc = LLVMGetUndef(vt);
        for(uint32_t i = 0; i < lanes; ++i)
        {
            acc = LLVMBuildInsertElement(
                _b, acc, s, LLVMConstInt(LLVMInt32TypeInContext(_ctx), i, 0), "");
        }
        return acc;
    }
    static unsigned naturalAlign(const Type& t)
    {
        const unsigned bytes = (scalarBits(t.scalar) + 7) / 8 * t.lanes;
        unsigned al = 1;
        while(al < bytes && al < 16)
        {
            al <<= 1;
        }
        return al;
    }

    const Kernel& _k;
    LLVMContextRef _ctx;
    LLVMModuleRef _mod;
    LLVMBuilderRef _b;
    LLVMValueRef _fn = nullptr;
    LLVMBasicBlockRef _entry = nullptr;
    std::vector<LLVMValueRef> _vals;
    bool _kernargPreload = false;
    /// The entry block's statement takes every fetchable kernel argument (fetchKernargsAtEntry).
    bool _entryFetched = false;
    /// Scalar loads and LDS operations share one wait counter (lgkmcnt: up to gfx11).
    bool _smemSharesLdsCounter = true;
    /// The ops after the one being emitted in its region (set by region()).
    std::span<const Op* const> _rest;
    /// Loops being emitted around the current op (0: outside every loop).
    unsigned _loopDepth = 0;
    std::string _schedStrategy
        = "max-occupancy"; // the kernel's amdgpu-sched-strategy, else LLVM's default
    /// The leading arguments kernarg preloading puts in SGPRs (0: none).
    size_t _preloadedArgs = 0;
    std::vector<LLVMMetadataRef> _scopeNodes; // per Kernel::aliasScopes, built on first use
    bool _tagAlias
        = false; // emitting an alwaysinline device function: alias metadata goes in as tags
    std::vector<const Op*> _tagged; // the BIR op of each tag index
    std::vector<LLVMValueRef> _funcs; // per Kernel::funcs
    std::vector<LLVMTypeRef> _funcTypes;
    int32_t _curFunc = FUNC_KERNEL;
    std::vector<LoopCtx> _loops; // the FOR / WHILE loops with exits being emitted, innermost last
    LineTables* _lines = nullptr; // source-line tables (Options::debugLines), else null
    LLVMMetadataRef _curLoc = nullptr; // the debug location of the op being emitted
};

std::string takeError(LLVMErrorRef err)
{
    char* m = LLVMGetErrorMessage(err);
    std::string s = (m != nullptr) ? m : "unknown LLVM error";
    LLVMDisposeErrorMessage(m);
    return s;
}

// The kernel's amdgpu-flat-work-group-size minimum and amdgpu-waves-per-eu maximum, as Emitter sets them
// (a jitkc.fn_attr of the same name last): occupancy facts the code object does not record.
isa::LaunchBounds launchBounds(const Kernel& k)
{
    isa::LaunchBounds b;
    const uint32_t wg = k.workgroupSize[0] * k.workgroupSize[1] * k.workgroupSize[2];
    b.flatWorkgroupMin = (k.flatWorkgroupMin != 0u) ? std::min(k.flatWorkgroupMin, wg) : wg;
    b.wavesPerEu = k.wavesPerEu;
    const auto first = [](const std::string& v) -> uint32_t {
        return static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
    };
    for(const auto& [key, val] : k.fnAttrs)
    {
        const size_t comma = val.find(',');
        if(key == "amdgpu-flat-work-group-size")
        {
            b.flatWorkgroupMin = first(val);
        }
        else if(key == "amdgpu-waves-per-eu")
        {
            b.wavesPerEu = (comma == std::string::npos) ? 0 : first(val.substr(comma + 1));
        }
    }
    return b;
}

LLVMTargetMachineRef createTargetMachine(LLVMTargetRef target,
                                         const std::string& triple,
                                         const std::string& cpu,
                                         const std::string& features)
{
    return LLVMCreateTargetMachine(target,
                                   triple.c_str(),
                                   cpu.c_str(),
                                   backend::machineFeatures(features).c_str(),
                                   LLVMCodeGenLevelAggressive,
                                   LLVMRelocPIC,
                                   LLVMCodeModelDefault);
}

// The compile's one O3 pipeline on the module read back from the emitted bitcode, in place; code
// generation follows with no further optimization pipeline. llvmErrors is the string the module's
// context diagnostic handler appends to.
std::string frontOptimize(const Kernel& k,
                          LLVMModuleRef mod,
                          LLVMTargetMachineRef tm,
                          const std::string& llvmErrors)
{
    std::string diag;
    LLVMPassBuilderOptionsRef po = LLVMCreatePassBuilderOptions();
    LLVMPassBuilderOptionsSetSLPVectorization(po, static_cast<LLVMBool>(k.autoVectorize));
    LLVMPassBuilderOptionsSetLoopVectorization(po, static_cast<LLVMBool>(k.autoVectorize));
    setPhase("LLVM optimization (O3)");
    if(LLVMErrorRef e = LLVMRunPasses(mod, "default<O3>", tm, po))
    {
        diag = "codegen: optimization failed: " + takeError(e);
    }
    else if(!llvmErrors.empty())
    {
        diag = "codegen: " + llvmErrors;
    }
    LLVMDisposePassBuilderOptions(po);
    if(!k.autoVectorize)
    {
        // autovectorize(false) is about the O3 pipeline's loop and SLP vectorizers. Code generation's
        // load/store vectorizer, which also honours noimplicitfloat, still merges adjacent accesses.
        if(LLVMValueRef f = LLVMGetNamedFunction(mod, k.name.c_str()))
        {
            LLVMRemoveEnumAttributeAtIndex(f,
                                           LLVMAttributeFunctionIndex,
                                           LLVMGetEnumAttributeKindForName("noimplicitfloat", 15));
        }
        for(const auto& fn : k.funcs)
        {
            if(LLVMValueRef f = LLVMGetNamedFunction(mod, ("__jitkc_fn_" + fn->name).c_str()))
            {
                LLVMRemoveEnumAttributeAtIndex(
                    f,
                    LLVMAttributeFunctionIndex,
                    LLVMGetEnumAttributeKindForName("noimplicitfloat", 15));
            }
        }
    }
    return diag;
}

// The module of the ISA text (--emit isa): LLVM's listing comes from a second codegen run, after the
// code object is final, on a module made the way the object's was: the emitted bitcode read again,
// then the same O3. A copy of the optimized module would not do: LLVM-C's bitcode writer does
// not reliably record use-list order (backend::writeBitcode) and LLVMCloneModule does not keep it, so
// a copy walks predecessors and users in another order and can allocate and schedule differently
// from the code object. Reading the same bytes gives the same use lists every
// time. The O3 runs before the back half applies the kernel's LLVM options, as the object
// module's does. Never feeds the code object, its key or a cache entry.
class IsaModule
{
public:
    IsaModule() = default;
    IsaModule(const IsaModule&) = delete;
    IsaModule& operator=(const IsaModule&) = delete;
    ~IsaModule()
    {
        if(_mod != nullptr)
        {
            LLVMDisposeModule(_mod);
        }
        if(_ctx != nullptr)
        {
            LLVMContextDispose(_ctx);
        }
    }

    std::string build(const Kernel& k,
                      const std::vector<uint8_t>& emitted,
                      LLVMTargetRef target,
                      const std::string& triple,
                      const std::string& cpu,
                      const std::string& features)
    {
        _ctx = LLVMContextCreate();
        LLVMContextSetDiagnosticHandler(_ctx, diagHandler, &_llvmErrors);
        LLVMMemoryBufferRef buf = LLVMCreateMemoryBufferWithMemoryRange(
            reinterpret_cast<const char*>(emitted.data()), emitted.size(), "emitted.bc", 0);
        std::string diag;
        if(LLVMParseBitcodeInContext2(_ctx, buf, &_mod) != 0)
        {
            _mod = nullptr;
            diag = "codegen: cannot read the emitted module again for the ISA";
        }
        LLVMDisposeMemoryBuffer(buf);
        if(diag.empty())
        {
            LLVMTargetMachineRef tm = createTargetMachine(target, triple, cpu, features);
            diag = frontOptimize(k, _mod, tm, _llvmErrors);
            LLVMDisposeTargetMachine(tm);
        }
        return diag;
    }

    // The listing into out.isa; call after the code object's back half (same options in effect).
    std::string codegen(const std::string& targetName, Output& out)
    {
        return backend::codegenIsa(_mod, _llvmErrors, targetName, out);
    }

private:
    LLVMContextRef _ctx = nullptr;
    LLVMModuleRef _mod = nullptr;
    std::string _llvmErrors;
};

} // namespace

std::array<int, 3> llvmVersion()
{
    unsigned maj = 0;
    unsigned min = 0;
    unsigned pat = 0;
    LLVMGetVersion(&maj, &min, &pat);
    return {static_cast<int>(maj), static_cast<int>(min), static_cast<int>(pat)};
}

static std::string compileGuarded(const ir::Kernel& k,
                                  const Options& opts,
                                  backend::OptionsGuard& options,
                                  Output& out);

std::string compile(const ir::Kernel& k, const Options& opts, Output& out)
{
    if(const auto e = ir::verify(k); !e.empty())
    {
        return "verify: " + e;
    }
    initTargets();
    {
        // LLVM options are process-global and cannot be reset: a compile starts only where none
        // can be left from an earlier one (backend.h).
        const std::vector<std::string>& debugArgs = backend::debugLlvmArgs();
        backend::OptionsGuard options(backend::OptionsGuard::Use::COMPILE);
        if(auto e = backend::optionsRefusal(); !e.empty())
        {
            return e;
        }
        // Debug aid: JITKC_LLVM_ARGS="-print-after=slp-vectorizer ..." passes LLVM cl options to
        // every compile (never set in production).
        backend::applyCommandLine(options, debugArgs);
        if(auto e = compileGuarded(k, opts, options, out); !e.empty())
        {
            return e;
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::string e = backend::linkAndReadMetadata(opts.target, out);
    out.linkMs = msSince(t0);
    if(e.empty() && opts.keepIsa)
    {
        // A side output, made from the final code object: nothing here feeds the object, its key or
        // a cache entry (isa_text.h).
        std::string cpu;
        if(e = desc::parseTargetFeatures(opts.target, &cpu, nullptr); e.empty())
        {
            setPhase("ISA text");
            e = isa::sideOutput(out.codeObject,
                                backend::targetTriple(cpu),
                                cpu,
                                out.metadataJson,
                                launchBounds(k),
                                out.isa);
        }
    }
    return e;
}

std::string fatalContext()
{
    return tlFatalContext;
}

static std::string compileGuarded(const ir::Kernel& k,
                                  const Options& opts,
                                  backend::OptionsGuard& options,
                                  Output& out)
{
    unsigned maj = 0;
    unsigned min = 0;
    unsigned pat = 0;
    LLVMGetVersion(&maj, &min, &pat);
    out.llvmVersion = std::to_string(maj) + "." + std::to_string(min) + "." + std::to_string(pat);

    // The TargetMachine takes the bare processor ("gfx942", "gfx11-generic") plus target-id
    // features as LLVM features; a "gfx942:xnack+" CPU string is unknown to LLVM, which then
    // selects for no processor and aborts in instruction selection.
    std::string cpu;
    std::string features;
    if(const auto e = desc::parseTargetFeatures(opts.target, &cpu, &features); !e.empty())
    {
        return "codegen: " + e;
    }
    const std::string triple = backend::targetTriple(cpu);
    LLVMTargetRef target = nullptr;
    char* err = nullptr;
    if(LLVMGetTargetFromTriple(triple.c_str(), &target, &err) != 0)
    {
        const std::string s = (err != nullptr) ? err : "no AMDGPU target";
        LLVMDisposeMessage(err);
        return "codegen: " + s;
    }
    LLVMTargetMachineRef tm = createTargetMachine(target, triple, cpu, features);
    LLVMContextRef ctx = LLVMContextCreate();
    std::string llvmErrors;
    LLVMContextSetDiagnosticHandler(ctx, diagHandler, &llvmErrors);
    LLVMModuleRef mod = LLVMModuleCreateWithNameInContext(k.name.c_str(), ctx);
    LLVMSetTarget(mod, triple.c_str());
    LLVMTargetDataRef dl = LLVMCreateTargetDataLayout(tm);
    LLVMSetModuleDataLayout(mod, dl);
    backend::setTargetIdModuleFlags(mod, features);

    std::string diag;
    std::string preOpt;
    auto tPhase = std::chrono::steady_clock::now();
    setPhase("LLVM IR emission");
    {
        std::unique_ptr<LineTables> lines;
        if(opts.debugLines)
        {
            lines = std::make_unique<LineTables>(ctx, mod, opts.debugFile);
        }
        // gfx12 and later count scalar loads in kmcnt, LDS operations in dscnt.
        const desc::TargetInfo* ti = desc::findTarget(cpu);
        Emitter em(
            k, ctx, mod, opts.kernargPreload, lines.get(), ti == nullptr || ti->gfxMajor < 12);
        diag = em.run();
        if(lines)
        {
            lines->finalize();
        }
        if(diag.empty() && em.hasAliasTags())
        {
            // Alias scopes inside alwaysinline device functions: inline them before O3, then give every
            // copy the kernel's scope nodes (Emitter::aliasMd). Kernels without such functions take the
            // path above only and are unchanged.
            LLVMPassBuilderOptionsRef po = LLVMCreatePassBuilderOptions();
            if(LLVMErrorRef e = LLVMRunPasses(mod, "always-inline", tm, po))
            {
                diag = "codegen: inlining device functions failed: " + takeError(e);
            }
            LLVMDisposePassBuilderOptions(po);
            if(diag.empty())
            {
                em.resolveAliasTags();
            }
        }
    }
    // Round-trip through bitcode so LLVM's reader canonicalizes intrinsic declarations: its
    // auto-upgrade remangles overloaded intrinsic names to this LLVM's convention. A kernel's
    // `jitkc.intrinsic` name then survives LLVM changes to an intrinsic's overloads (e.g.
    // make.buffer.rsrc.p8.p1 became .p8.p1.i64 when num_records widened to i64). The reader's upgrade
    // also rewrites attributes: LLVM 23 turns "denormal-fp-math-f32" into denormal_fpenv(...), which
    // its backend reads; without the round trip 9 of 451 jitkc objects change.
    //
    // Verify first: the bitcode reader's upgrade code calls report_fatal_error on some invalid
    // input the verifier diagnoses cleanly (e.g. a non-power-of-two masked.load alignment). Only
    // the intrinsic-signature errors the upgrade exists to repair are let through to the round trip;
    // the module is verified again after it.
    std::string preVerify;
    std::vector<uint8_t> emitted;
    setPhase("LLVM verify and bitcode round trip");
    if(diag.empty())
    {
        char* vmsg = nullptr;
        if(LLVMVerifyModule(mod, LLVMReturnStatusAction, &vmsg) != 0)
        {
            const std::string m = (vmsg != nullptr) ? vmsg : "";
            preVerify = m;
            // LLVM 24 words the signature errors differently and also lets arity changes through
            // (it upgrades e.g. asyncmark's added operand and gfx1250 WMMA's dropped neg operands).
            const bool upgradable
                = m.find("Intrinsic name not mangled correctly") != std::string::npos
                  || m.find("Intrinsic has incorrect argument type") != std::string::npos
                  || m.find("Intrinsic has incorrect return type") != std::string::npos
                  || m.find("intrinsic has incorrect number of args") != std::string::npos
                  || (m.find("intrinsic argument ") != std::string::npos
                      && m.find(" type expected ") != std::string::npos)
                  || m.find("intrinsic return type expected ") != std::string::npos;
            if(!upgradable)
            {
                diag = "codegen: LLVM module verification failed: " + m;
            }
        }
        LLVMDisposeMessage(vmsg);
    }
    if(diag.empty())
    {
        // The module read back can have the reader's use-list order rather than the emitter's
        // (backend::writeBitcode); reading the same bytes again gives the same order (IsaModule).
        emitted = backend::writeBitcode(mod);
        LLVMMemoryBufferRef buf = LLVMCreateMemoryBufferWithMemoryRange(
            reinterpret_cast<const char*>(emitted.data()), emitted.size(), "emitted.bc", 0);
        LLVMModuleRef canon = nullptr;
        // If the upgrade cannot repair the module it may end in a fatal error; the compile
        // worker then reports what the verifier saw first.
        if(!preVerify.empty())
        {
            tlFatalContext = "codegen: LLVM module verification failed: " + preVerify;
        }
        const bool failed = LLVMParseBitcodeInContext2(ctx, buf, &canon) != 0;
        tlFatalContext.clear();
        if(failed)
        {
            if(diag.empty())
            {
                diag = "codegen: bitcode round trip failed";
            }
        }
        else
        {
            LLVMDisposeModule(mod);
            mod = canon;
        }
        LLVMDisposeMemoryBuffer(buf);
    }
    if(diag.empty())
    {
        char* vmsg = nullptr;
        if(LLVMVerifyModule(mod, LLVMReturnStatusAction, &vmsg) != 0)
        {
            diag = std::string("codegen: LLVM module verification failed: ")
                   + ((vmsg != nullptr) ? vmsg : "");
        }
        LLVMDisposeMessage(vmsg);
    }
    if(diag.empty() && opts.keepLlvmText && getEnv("JITKC_LLVM_PREOPT"))
    {
        // Debug aid (JITKC_LLVM_PREOPT=1): --emit llvm gives the module as emitted from BIR,
        // before the O3 pipeline.
        char* t = LLVMPrintModuleToString(mod);
        preOpt = t;
        LLVMDisposeMessage(t);
    }
    out.emitMs = msSince(tPhase);
    tPhase = std::chrono::steady_clock::now();
    if(diag.empty())
    {
        diag = frontOptimize(k, mod, tm, llvmErrors);
    }
    out.frontO3Ms = msSince(tPhase);
    tPhase = std::chrono::steady_clock::now();
    if(diag.empty())
    {
        if(opts.keepLlvmText)
        {
            char* t = LLVMPrintModuleToString(mod);
            out.llvmText = preOpt.empty() ? std::string(t) : preOpt;
            LLVMDisposeMessage(t);
        }
    }
    LLVMDisposeTargetData(dl);
    LLVMDisposeTargetMachine(tm);
    IsaModule isaModule;
    if(diag.empty() && opts.keepIsa)
    {
        diag = isaModule.build(k, emitted, target, triple, cpu, features);
    }
    // The optimized module goes to code generation in memory, keeping the use-list order the optimizer
    // left (LLVM-C's bitcode writer does not reliably record it, backend::writeBitcode, and the order
    // changes allocation and scheduling).
    if(diag.empty())
    {
        diag = backend::codegenModule(mod, llvmErrors, opts.target, k.llvmOptions, options, out);
    }
    if(diag.empty() && opts.keepIsa)
    {
        diag = isaModule.codegen(opts.target, out);
    }
    LLVMDisposeModule(mod);
    LLVMContextDispose(ctx);
    out.backMs = msSince(tPhase);
    return diag;
}

} // namespace jitkc::codegen
