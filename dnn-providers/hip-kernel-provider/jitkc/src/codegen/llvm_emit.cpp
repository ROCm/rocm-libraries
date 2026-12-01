// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Lowers BIR to an in-memory LLVM module through the LLVM-C API. Nothing here builds IR text.
#include "codegen/backend.h"
#include "codegen/codegen.h"
#include "core/env.h"
#include "desc/descriptor.h"

#include <llvm-c/Analysis.h>
#include <llvm-c/BitReader.h>
#include <llvm-c/Core.h>
#include <llvm-c/DebugInfo.h> // LLVMTemporaryMDNode, LLVMMetadataReplaceAllUsesWith (metadata, not debug info)
#include <llvm-c/ErrorHandling.h>
#include <llvm-c/Support.h>
#include <llvm-c/Target.h>
#include <llvm-c/TargetMachine.h>
#include <llvm-c/Transforms/PassBuilder.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

extern "C" {
void LLVMInitializeAMDGPUTargetInfo(void);
void LLVMInitializeAMDGPUTarget(void);
void LLVMInitializeAMDGPUTargetMC(void);
void LLVMInitializeAMDGPUAsmPrinter(void);
void LLVMInitializeAMDGPUAsmParser(void);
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
    static std::once_flag once;
    std::call_once(once, [] {
        LLVMInitializeAMDGPUTargetInfo();
        LLVMInitializeAMDGPUTarget();
        LLVMInitializeAMDGPUTargetMC();
        LLVMInitializeAMDGPUAsmPrinter();
        // The object streamer assembles inline asm text through the target's asm parser; without
        // it, a module with a non-empty inline asm string dies in LLVM ("Inline asm not supported by
        // this streamer because we don't have an asm parser for this target"). clang/comgr
        // initialize it too.
        LLVMInitializeAMDGPUAsmParser();
    });
}

// LLVMContext's default diagnostic handler prints an error and calls exit(1) (e.g. "can't parse
// integer attribute"); this one collects errors for the jitkc diagnostic instead.
void diagHandler(LLVMDiagnosticInfoRef di, void* user)
{
    if(LLVMGetDiagInfoSeverity(di) != LLVMDSError)
        return;
    char* d = LLVMGetDiagInfoDescription(di);
    auto* errs = static_cast<std::string*>(user);
    *errs += (errs->empty() ? "" : "; ") + std::string(d ? d : "error");
    LLVMDisposeMessage(d);
}

class Emitter
{
public:
    Emitter(const Kernel& k, LLVMContextRef ctx, LLVMModuleRef mod)
        : k_(k)
        , ctx_(ctx)
        , mod_(mod)
#if LLVM_VERSION_MAJOR >= 24
        , b_(LLVMCreateBuilderForModule(mod)) // LLVM 24 deprecates LLVMCreateBuilderInContext
#else
        , b_(LLVMCreateBuilderInContext(ctx))
#endif
    {
        vals_.resize(k.values.size(), nullptr);
    }
    ~Emitter()
    {
        LLVMDisposeBuilder(b_);
    }

    std::string run()
    {
        std::vector<LLVMTypeRef> ptys;
        for(const Param& p : k_.params)
            ptys.push_back(paramType(p));
        LLVMTypeRef fty = LLVMFunctionType(
            LLVMVoidTypeInContext(ctx_), ptys.data(), static_cast<unsigned>(ptys.size()), 0);
        fn_ = LLVMAddFunction(mod_, k_.name.c_str(), fty);
        LLVMSetFunctionCallConv(fn_, LLVMAMDGPUKERNELCallConv);
        uint32_t wg = k_.workgroupSize[0] * k_.workgroupSize[1] * k_.workgroupSize[2];
        uint32_t wgMin = k_.flatWorkgroupMin ? std::min(k_.flatWorkgroupMin, wg) : wg;
        std::string fwg = std::to_string(wgMin) + "," + std::to_string(wg);
        fnAttr("amdgpu-flat-work-group-size", fwg);
        fnAttr("uniform-work-group-size", "true");
        if(!k_.autoVectorize)
        {
            // The SLP vectorizer skips functions marked noimplicitfloat (the pass-builder option
            // alone did not stop it in the in-process O3 pipeline). Removed again after the
            // O3 pipeline: the backend's load/store vectorizer also honours it.
            unsigned nif = LLVMGetEnumAttributeKindForName("noimplicitfloat", 15);
            LLVMAddAttributeAtIndex(
                fn_, LLVMAttributeFunctionIndex, LLVMCreateEnumAttribute(ctx_, nif, 0));
        }
        if(k_.wavesPerEu)
            fnAttr("amdgpu-waves-per-eu",
                   std::to_string(k_.wavesPerEu) + "," + std::to_string(k_.wavesPerEu));
        for(const auto& [key, val] : k_.fnAttrs)
            fnAttr(key.c_str(), val);
        for(size_t i = 0; i < k_.params.size(); ++i)
        {
            const Param& p = k_.params[i];
            LLVMValueRef arg = LLVMGetParam(fn_, static_cast<unsigned>(i));
            LLVMSetValueName2(arg, p.name.c_str(), p.name.size());
            if(p.isStruct())
                continue; // fields are extracted in the entry block below
            vals_[p.value->id] = arg;
            unsigned idx = static_cast<unsigned>(i + 1);
            if(p.type.isPointer())
            {
                if(p.attrs.noalias)
                    enumAttr(idx, "noalias", 0);
                if(p.attrs.readonly)
                    enumAttr(idx, "readonly", 0);
                if(p.attrs.writeonly)
                    enumAttr(idx, "writeonly", 0);
                if(p.attrs.align)
                    enumAttr(idx, "align", p.attrs.align);
            }
        }
        entry_ = LLVMAppendBasicBlockInContext(ctx_, fn_, "entry");
        LLVMPositionBuilderAtEnd(b_, entry_);
        if(k_.assumeParamFacts)
            paramFacts();
        // By-value struct params: each field becomes its own value (an s_load from the kernarg
        // segment after argument lowering).
        for(size_t i = 0; i < k_.params.size(); ++i)
        {
            const Param& p = k_.params[i];
            for(size_t f = 0; f < p.fields.size(); ++f)
                vals_[p.fields[f].value->id]
                    = LLVMBuildExtractValue(b_,
                                            LLVMGetParam(fn_, static_cast<unsigned>(i)),
                                            static_cast<unsigned>(f),
                                            p.fields[f].name.c_str());
        }
        declareFuncs();
        // Interned constants first: LLVM constants (a vector one folds to a constant vector), no
        // instructions, usable from every block and device function.
        for(const Op* c : k_.consts)
            if(auto e = emit(*c); !e.empty())
                return e;
        if(auto e = region(k_.body); !e.empty())
            return e;
        if(!LLVMGetBasicBlockTerminator(LLVMGetInsertBlock(b_)))
            LLVMBuildRetVoid(b_);
        return emitFuncs();
    }

    // Device functions (jitkc.func): internal LLVM functions, declared before the kernel body (calls refer
    // to them) and emitted after it, in definition order. noinline keeps one copy; alwaysinline lets O3
    // inline every call. The kernel's target-features and denormal modes apply to them too (inlining and
    // code generation need them to agree). A kernel without device functions emits nothing here.
    void declareFuncs()
    {
        for(const auto& f : k_.funcs)
        {
            std::vector<LLVMTypeRef> ps;
            for(const Value* p : f->params)
                ps.push_back(type(p->type));
            LLVMTypeRef rt = LLVMVoidTypeInContext(ctx_);
            if(f->results.size() == 1)
                rt = type(f->results[0]);
            else if(f->results.size() > 1)
            {
                std::vector<LLVMTypeRef> rs;
                for(const Type& t : f->results)
                    rs.push_back(type(t));
                rt = LLVMStructTypeInContext(ctx_, rs.data(), static_cast<unsigned>(rs.size()), 0);
            }
            LLVMTypeRef fty = LLVMFunctionType(rt, ps.data(), static_cast<unsigned>(ps.size()), 0);
            std::string sym = "__jitkc_fn_" + f->name;
            LLVMValueRef fn = LLVMAddFunction(mod_, sym.c_str(), fty);
            LLVMSetLinkage(fn, LLVMInternalLinkage);
            const char* inl = f->alwaysInline ? "alwaysinline" : "noinline";
            LLVMAddAttributeAtIndex(
                fn,
                LLVMAttributeFunctionIndex,
                LLVMCreateEnumAttribute(
                    ctx_, LLVMGetEnumAttributeKindForName(inl, strlen(inl)), 0));
            if(!k_.autoVectorize)
                LLVMAddAttributeAtIndex(
                    fn,
                    LLVMAttributeFunctionIndex,
                    LLVMCreateEnumAttribute(
                        ctx_, LLVMGetEnumAttributeKindForName("noimplicitfloat", 15), 0));
            for(const auto& [key, val] : k_.fnAttrs)
                if(key == "target-features" || key == "denormal-fp-math"
                   || key == "denormal-fp-math-f32")
                    LLVMAddAttributeAtIndex(
                        fn,
                        LLVMAttributeFunctionIndex,
                        LLVMCreateStringAttribute(ctx_,
                                                  key.c_str(),
                                                  static_cast<unsigned>(key.size()),
                                                  val.c_str(),
                                                  static_cast<unsigned>(val.size())));
            funcs_.push_back(fn);
            funcTypes_.push_back(fty);
        }
    }

    std::string emitFuncs()
    {
        for(size_t i = 0; i < k_.funcs.size(); ++i)
        {
            const Function& f = *k_.funcs[i];
            fn_ = funcs_[i];
            curFunc_ = static_cast<int32_t>(i);
            tagAlias_ = f.alwaysInline;
            for(size_t p = 0; p < f.params.size(); ++p)
                vals_[f.params[p]->id] = LLVMGetParam(fn_, static_cast<unsigned>(p));
            entry_ = LLVMAppendBasicBlockInContext(ctx_, fn_, "entry");
            LLVMPositionBuilderAtEnd(b_, entry_);
            if(auto e = region(f.body); !e.empty())
                return e;
            // Code after the body's func_ret (none; the verifier requires it last) or an empty block left
            // by a return inside it is unreachable.
            if(!LLVMGetBasicBlockTerminator(LLVMGetInsertBlock(b_)))
                LLVMBuildUnreachable(b_);
        }
        return {};
    }

private:
    void fnAttr(const char* key, const std::string& val)
    {
        LLVMAttributeRef a = LLVMCreateStringAttribute(ctx_,
                                                       key,
                                                       static_cast<unsigned>(strlen(key)),
                                                       val.c_str(),
                                                       static_cast<unsigned>(val.size()));
        LLVMAddAttributeAtIndex(fn_, LLVMAttributeFunctionIndex, a);
    }
    // jitkc.param_facts("assume"): descriptor bounds as a `range` attribute on the integer param, a
    // multiple as llvm.assume((p & (m-1)) == 0) or (p urem m == 0).
    void paramFacts()
    {
        for(size_t i = 0; i < k_.params.size(); ++i)
        {
            const Param& p = k_.params[i];
            if(p.isStruct() || !p.type.isScalar() || !p.type.isIntElem())
                continue;
            const unsigned bits = scalarBits(p.type.scalar);
            const int64_t smin = bits == 64 ? INT64_MIN : -(int64_t(1) << (bits - 1));
            const int64_t smax = bits == 64 ? INT64_MAX : (int64_t(1) << (bits - 1)) - 1;
            const ParamAttrs& a = p.attrs;
            if(a.hasLo || a.hasHi)
            {
                const int64_t lo = a.hasLo ? std::max(a.lo, smin) : smin,
                              hi = a.hasHi ? std::min(a.hi, smax) : smax;
                if(lo <= hi && !(lo == smin && hi == smax))
                {
                    const uint64_t mask = bits == 64 ? ~uint64_t(0) : (uint64_t(1) << bits) - 1;
                    uint64_t lw = static_cast<uint64_t>(lo) & mask,
                             uw = (static_cast<uint64_t>(hi) + 1) & mask;
                    unsigned kind = LLVMGetEnumAttributeKindForName("range", 5);
                    LLVMAddAttributeAtIndex(
                        fn_,
                        static_cast<unsigned>(i + 1),
                        LLVMCreateConstantRangeAttribute(ctx_, kind, bits, &lw, &uw));
                }
            }
            if(a.multipleOf > 1)
            {
                LLVMValueRef v = vals_[p.value->id];
                LLVMTypeRef t = type(p.type);
                const uint64_t m = a.multipleOf;
                LLVMValueRef r = (m & (m - 1)) == 0
                                     ? LLVMBuildAnd(b_, v, LLVMConstInt(t, m - 1, 0), "")
                                     : LLVMBuildURem(b_, v, LLVMConstInt(t, m, 0), "");
                callIntrinsic("llvm.assume",
                              LLVMVoidTypeInContext(ctx_),
                              {LLVMBuildICmp(b_, LLVMIntEQ, r, LLVMConstNull(t), "")});
            }
        }
    }
    void enumAttr(unsigned idx, const char* name, uint64_t v)
    {
        unsigned kind = LLVMGetEnumAttributeKindForName(name, strlen(name));
        LLVMAddAttributeAtIndex(fn_, idx, LLVMCreateEnumAttribute(ctx_, kind, v));
    }

    LLVMTypeRef scalar(Scalar s)
    {
        switch(s)
        {
        case Scalar::I1:
            return LLVMInt1TypeInContext(ctx_);
        case Scalar::I8:
            return LLVMInt8TypeInContext(ctx_);
        case Scalar::I16:
            return LLVMInt16TypeInContext(ctx_);
        case Scalar::I32:
            return LLVMInt32TypeInContext(ctx_);
        case Scalar::I64:
            return LLVMInt64TypeInContext(ctx_);
        case Scalar::F16:
            return LLVMHalfTypeInContext(ctx_);
        case Scalar::BF16:
            return LLVMBFloatTypeInContext(ctx_);
        case Scalar::F32:
            return LLVMFloatTypeInContext(ctx_);
        case Scalar::F64:
            return LLVMDoubleTypeInContext(ctx_);
        }
        return nullptr;
    }
    // A by-value struct param lowers to a non-packed LLVM struct: C layout, natural alignment.
    LLVMTypeRef paramType(const Param& p)
    {
        if(!p.isStruct())
            return type(p.type);
        std::vector<LLVMTypeRef> ftys;
        for(const ParamField& f : p.fields)
            ftys.push_back(type(f.type));
        return LLVMStructTypeInContext(ctx_, ftys.data(), static_cast<unsigned>(ftys.size()), 0);
    }
    LLVMTypeRef type(const Type& t)
    {
        switch(t.kind)
        {
        case Type::Kind::Void:
            return LLVMVoidTypeInContext(ctx_);
        case Type::Kind::Scalar:
            return scalar(t.scalar);
        case Type::Kind::Vector:
            return LLVMVectorType(scalar(t.scalar), t.lanes);
        case Type::Kind::Pointer:
            return LLVMPointerTypeInContext(ctx_, static_cast<unsigned>(t.space));
        }
        return nullptr;
    }
    // Overload suffix used by LLVM intrinsic names, e.g. ".f32", ".v4f16".
    static std::string mangle(const Type& t)
    {
        std::string e = scalarName(t.scalar);
        if(t.isVector())
            return ".v" + std::to_string(t.lanes) + e;
        return "." + e;
    }

    // jitkc.ir_flags "volatile" / "nontemporal" on a load or store.
    void memFlags(const Op& op, LLVMValueRef inst)
    {
        if(op.irFlags & 8)
            LLVMSetVolatile(inst, 1);
        if(op.irFlags & 16)
        {
            LLVMMetadataRef one
                = LLVMValueAsMetadata(LLVMConstInt(LLVMInt32TypeInContext(ctx_), 1, 0));
            LLVMValueRef node = LLVMMetadataAsValue(ctx_, LLVMMDNodeInContext2(ctx_, &one, 1));
            LLVMSetMetadata(inst, LLVMGetMDKindIDInContext(ctx_, "nontemporal", 11), node);
        }
    }

    LLVMValueRef
        callIntrinsic(const std::string& name, LLVMTypeRef ret, std::vector<LLVMValueRef> args)
    {
        std::vector<LLVMTypeRef> tys;
        for(LLVMValueRef a : args)
            tys.push_back(LLVMTypeOf(a));
        LLVMTypeRef fty = LLVMFunctionType(ret, tys.data(), static_cast<unsigned>(tys.size()), 0);
        LLVMValueRef f = LLVMGetNamedFunction(mod_, name.c_str());
        if(!f)
            f = LLVMAddFunction(mod_, name.c_str(), fty);
        return LLVMBuildCall2(b_, fty, f, args.data(), static_cast<unsigned>(args.size()), "");
    }

    LLVMValueRef v(const Value* x)
    {
        return vals_[x->id];
    }

    // ---- memory model ----
    unsigned scopeId(SyncScope sc)
    {
        static const char* names[] = {"", "agent", "workgroup", "wavefront", "cluster"};
        const char* n = names[static_cast<int>(sc)];
        return LLVMGetSyncScopeID(ctx_, n, strlen(n));
    }
    static LLVMAtomicOrdering ordering(Ordering o)
    {
        switch(o)
        {
        case Ordering::NotAtomic:
            return LLVMAtomicOrderingNotAtomic;
        case Ordering::Monotonic:
            return LLVMAtomicOrderingMonotonic;
        case Ordering::Acquire:
            return LLVMAtomicOrderingAcquire;
        case Ordering::Release:
            return LLVMAtomicOrderingRelease;
        case Ordering::AcqRel:
            return LLVMAtomicOrderingAcquireRelease;
        case Ordering::SeqCst:
            return LLVMAtomicOrderingSequentiallyConsistent;
        }
        return LLVMAtomicOrderingMonotonic;
    }
    // Empty-node metadata kinds (Op::mem.md): the AMDGPU memory-model annotations and !invariant.load.
    void memMd(const Op& op, LLVMValueRef inst)
    {
        const char* kinds[] = {"amdgpu.no.fine.grained.memory",
                               "amdgpu.no.remote.memory",
                               backend::ignoreDenormalMdKind(),
                               "invariant.load",
                               "amdgpu.last.use"};
        if(op.mem.md & MdNontemporal) // !nontemporal !{i32 1}, as jitkc.ir_flags("nontemporal")
        {
            LLVMMetadataRef one
                = LLVMValueAsMetadata(LLVMConstInt(LLVMInt32TypeInContext(ctx_), 1, 0));
            LLVMSetMetadata(inst,
                            LLVMGetMDKindIDInContext(ctx_, "nontemporal", 11),
                            LLVMMetadataAsValue(ctx_, LLVMMDNodeInContext2(ctx_, &one, 1)));
        }
        for(int b = 0; b < 5; ++b)
            if(op.mem.md & (1 << b))
            {
                LLVMValueRef node
                    = LLVMMetadataAsValue(ctx_, LLVMMDNodeInContext2(ctx_, nullptr, 0));
                LLVMSetMetadata(inst,
                                LLVMGetMDKindIDInContext(
                                    ctx_, kinds[b], static_cast<unsigned>(strlen(kinds[b]))),
                                node);
            }
    }
    // Scoped-alias metadata. LLVM-C's LLVMMDNodeInContext2 builds uniqued nodes only; a scope and its
    // domain must be `distinct` self-referential nodes (`distinct !{!self, !domain, !"name"}`). LLVM makes
    // a uniqued node distinct when an operand change turns it self-referential (MDNode::
    // handleChangedOperand, "drop uniquing for self-reference cycles"), so: build the node over a
    // temporary node, then LLVMMetadataReplaceAllUsesWith(temporary, node). Pure LLVM-C.
    LLVMMetadataRef selfRefNode(std::vector<LLVMMetadataRef> rest)
    {
        LLVMMetadataRef tmp = LLVMTemporaryMDNode(ctx_, nullptr, 0);
        rest.insert(rest.begin(), tmp);
        LLVMMetadataRef n = LLVMMDNodeInContext2(ctx_, rest.data(), rest.size());
        LLVMMetadataReplaceAllUsesWith(tmp, n); // deletes tmp; n is now distinct
        return n;
    }
    LLVMMetadataRef aliasScopeNode(uint32_t i)
    {
        if(scopeNodes_.empty())
        {
            std::vector<LLVMMetadataRef> domains;
            for(const std::string& d : k_.aliasDomains)
            {
                std::vector<LLVMMetadataRef> ops;
                if(!d.empty())
                    ops.push_back(LLVMMDStringInContext2(ctx_, d.data(), d.size()));
                domains.push_back(selfRefNode(ops));
            }
            for(const AliasScope& sc : k_.aliasScopes)
            {
                std::vector<LLVMMetadataRef> ops = {domains[sc.domain]};
                if(!sc.name.empty())
                    ops.push_back(LLVMMDStringInContext2(ctx_, sc.name.data(), sc.name.size()));
                scopeNodes_.push_back(selfRefNode(ops));
            }
        }
        return scopeNodes_[i];
    }
    void aliasMd(const Op& op, LLVMValueRef inst)
    {
        if(tagAlias_ && (!op.aliasScopes.empty() || !op.noalias.empty()))
        {
            // Inside an alwaysinline device function: LLVM's inliner would deep-clone the scope and domain
            // nodes at every call site (ScopedAliasMetadataDeepCloner), so the copies would no longer be
            // related to the kernel's scopes or to each other. The instruction carries a plain tag (an
            // index, a uniqued node the inliner copies as is) instead; resolveAliasTags() attaches the
            // kernel's own nodes after the device functions are inlined.
            LLVMMetadataRef ix = LLVMValueAsMetadata(
                LLVMConstInt(LLVMInt32TypeInContext(ctx_), tagged_.size(), 0));
            tagged_.push_back(&op);
            LLVMSetMetadata(
                inst, tagKind(), LLVMMetadataAsValue(ctx_, LLVMMDNodeInContext2(ctx_, &ix, 1)));
            return;
        }
        attachAlias(op, inst);
    }
    unsigned tagKind()
    {
        return LLVMGetMDKindIDInContext(ctx_, "jitkc.alias", 9);
    }

public:
    bool hasAliasTags() const
    {
        return !tagged_.empty();
    }
    // After the alwaysinline device functions are inlined: every tagged instruction (in the kernel and in
    // any function left) gets the !alias.scope / !noalias of its BIR op, built from the kernel's scope
    // nodes, and loses the tag. Scopes are declared per kernel, so every inlined copy shares them.
    void resolveAliasTags()
    {
        const unsigned kind = tagKind();
        for(LLVMValueRef f = LLVMGetFirstFunction(mod_); f; f = LLVMGetNextFunction(f))
            for(LLVMBasicBlockRef bb = LLVMGetFirstBasicBlock(f); bb;
                bb = LLVMGetNextBasicBlock(bb))
                for(LLVMValueRef in = LLVMGetFirstInstruction(bb); in;
                    in = LLVMGetNextInstruction(in))
                {
                    LLVMValueRef tag = LLVMGetMetadata(in, kind);
                    if(!tag)
                        continue;
                    LLVMValueRef ix = nullptr;
                    LLVMGetMDNodeOperands(tag, &ix);
                    attachAlias(*tagged_[LLVMConstIntGetZExtValue(ix)], in);
                    LLVMSetMetadata(in, kind, nullptr);
                }
    }

private:
    void attachAlias(const Op& op, LLVMValueRef inst)
    {
        auto list = [&](const std::vector<uint32_t>& ids, const char* kind) {
            if(ids.empty())
                return;
            std::vector<LLVMMetadataRef> ns;
            for(uint32_t i : ids)
                ns.push_back(aliasScopeNode(i));
            LLVMValueRef node
                = LLVMMetadataAsValue(ctx_, LLVMMDNodeInContext2(ctx_, ns.data(), ns.size()));
            LLVMSetMetadata(
                inst,
                LLVMGetMDKindIDInContext(ctx_, kind, static_cast<unsigned>(strlen(kind))),
                node);
        };
        list(op.aliasScopes, "alias.scope");
        list(op.noalias, "noalias");
    }

    void atomicAccess(const Op& op, LLVMValueRef inst)
    {
        if(op.mem.ordering == Ordering::NotAtomic)
            return;
        LLVMSetOrdering(inst, ordering(op.mem.ordering));
        LLVMSetAtomicSyncScopeID(inst, scopeId(op.mem.scope));
    }

    std::string region(const Region& r)
    {
        for(const Op* op : r.ops)
        {
            if(auto e = emit(*op); !e.empty())
                return e;
        }
        return {};
    }

    void branchIfOpen(LLVMBasicBlockRef to)
    {
        if(!LLVMGetBasicBlockTerminator(LLVMGetInsertBlock(b_)))
            LLVMBuildBr(b_, to);
    }

    std::string emit(const Op& op)
    {
        const Type rt = op.result ? op.result->type : Type::voidTy();
        auto set = [&](LLVMValueRef x) {
            if(op.fmf && LLVMIsAInstruction(x) && LLVMCanValueUseFastMathFlags(x))
                LLVMSetFastMathFlags(x, op.fmf);
            // jitkc.ir_flags (constant-folded results are not instructions and carry no flags).
            if(op.irFlags && LLVMIsAInstruction(x))
            {
                const bool intArith = (op.kind == OpKind::Add || op.kind == OpKind::Sub
                                       || op.kind == OpKind::Mul || op.kind == OpKind::Shl)
                                      && !rt.isFloatElem();
                if(intArith && (op.irFlags & 1))
                    LLVMSetNSW(x, 1);
                if(intArith && (op.irFlags & 2))
                    LLVMSetNUW(x, 1);
                if(op.kind == OpKind::PtrAdd && (op.irFlags & 4))
                    LLVMSetIsInBounds(x, 1);
            }
            vals_[op.result->id] = x;
        };
        auto a = [&](size_t i) { return v(op.operands[i]); };
        const Type at = op.operands.empty() ? Type::voidTy() : op.operands[0]->type;
        const bool fl = at.isFloatElem();
        switch(op.kind)
        {
        case OpKind::ConstInt:
        {
            LLVMValueRef c
                = LLVMConstInt(scalar(rt.scalar), static_cast<unsigned long long>(op.intAttr), 1);
            set(rt.isVector() ? splat(c, rt.lanes) : c);
            return {};
        }
        case OpKind::ConstFloat:
        {
            LLVMValueRef c = LLVMConstReal(scalar(rt.scalar), op.floatAttr);
            set(rt.isVector() ? splat(c, rt.lanes) : c);
            return {};
        }
        case OpKind::Add:
            set(fl ? LLVMBuildFAdd(b_, a(0), a(1), "") : LLVMBuildAdd(b_, a(0), a(1), ""));
            return {};
        case OpKind::Sub:
            set(fl ? LLVMBuildFSub(b_, a(0), a(1), "") : LLVMBuildSub(b_, a(0), a(1), ""));
            return {};
        case OpKind::Mul:
            set(fl ? LLVMBuildFMul(b_, a(0), a(1), "") : LLVMBuildMul(b_, a(0), a(1), ""));
            return {};
        // Integer div/rem truncate toward zero (C semantics); op.isUnsigned selects udiv/urem.
        case OpKind::Div:
            set(fl              ? LLVMBuildFDiv(b_, a(0), a(1), "")
                : op.isUnsigned ? LLVMBuildUDiv(b_, a(0), a(1), "")
                                : LLVMBuildSDiv(b_, a(0), a(1), ""));
            return {};
        case OpKind::Rem:
            set(fl              ? LLVMBuildFRem(b_, a(0), a(1), "")
                : op.isUnsigned ? LLVMBuildURem(b_, a(0), a(1), "")
                                : LLVMBuildSRem(b_, a(0), a(1), ""));
            return {};
        case OpKind::Min:
            set(callIntrinsic(std::string(fl              ? "llvm.minnum"
                                          : op.isUnsigned ? "llvm.umin"
                                                          : "llvm.smin")
                                  + mangle(at),
                              type(at),
                              {a(0), a(1)}));
            return {};
        case OpKind::Max:
            set(callIntrinsic(std::string(fl              ? "llvm.maxnum"
                                          : op.isUnsigned ? "llvm.umax"
                                                          : "llvm.smax")
                                  + mangle(at),
                              type(at),
                              {a(0), a(1)}));
            return {};
        case OpKind::And:
            set(LLVMBuildAnd(b_, a(0), a(1), ""));
            return {};
        case OpKind::Or:
            set(LLVMBuildOr(b_, a(0), a(1), ""));
            return {};
        case OpKind::Xor:
            set(LLVMBuildXor(b_, a(0), a(1), ""));
            return {};
        case OpKind::Shl:
            set(LLVMBuildShl(b_, a(0), a(1), ""));
            return {};
        case OpKind::Shr:
            set(op.isUnsigned ? LLVMBuildLShr(b_, a(0), a(1), "")
                              : LLVMBuildAShr(b_, a(0), a(1), ""));
            return {};
        case OpKind::Neg:
            set(fl ? LLVMBuildFNeg(b_, a(0), "") : LLVMBuildNeg(b_, a(0), ""));
            return {};
        case OpKind::Not:
            set(LLVMBuildNot(b_, a(0), ""));
            return {};
        case OpKind::Sqrt:
            set(callIntrinsic("llvm.sqrt" + mangle(at), type(at), {a(0)}));
            return {};
        case OpKind::Rsqrt:
        {
            LLVMValueRef s = callIntrinsic("llvm.sqrt" + mangle(at), type(at), {a(0)});
            LLVMValueRef one = LLVMConstReal(scalar(at.scalar), 1.0);
            set(LLVMBuildFDiv(b_, at.isVector() ? splat(one, at.lanes) : one, s, ""));
            return {};
        }
        case OpKind::Exp:
            set(callIntrinsic("llvm.exp" + mangle(at), type(at), {a(0)}));
            return {};
        case OpKind::Exp2:
            set(callIntrinsic("llvm.exp2" + mangle(at), type(at), {a(0)}));
            return {};
        case OpKind::Log:
            set(callIntrinsic("llvm.log" + mangle(at), type(at), {a(0)}));
            return {};
        case OpKind::Log2:
            set(callIntrinsic("llvm.log2" + mangle(at), type(at), {a(0)}));
            return {};
        case OpKind::Floor:
            set(callIntrinsic("llvm.floor" + mangle(at), type(at), {a(0)}));
            return {};
        case OpKind::Ceil:
            set(callIntrinsic("llvm.ceil" + mangle(at), type(at), {a(0)}));
            return {};
        case OpKind::Abs:
            if(fl)
                set(callIntrinsic("llvm.fabs" + mangle(at), type(at), {a(0)}));
            else
                set(callIntrinsic("llvm.abs" + mangle(at),
                                  type(at),
                                  {a(0), LLVMConstInt(LLVMInt1TypeInContext(ctx_), 0, 0)}));
            return {};
        case OpKind::Fma:
            set(callIntrinsic("llvm.fma" + mangle(at), type(at), {a(0), a(1), a(2)}));
            return {};
        case OpKind::Cmp:
        {
            static const LLVMIntPredicate ip[]
                = {LLVMIntSLT, LLVMIntSLE, LLVMIntSGT, LLVMIntSGE, LLVMIntEQ, LLVMIntNE};
            static const LLVMIntPredicate up[]
                = {LLVMIntULT, LLVMIntULE, LLVMIntUGT, LLVMIntUGE, LLVMIntEQ, LLVMIntNE};
            static const LLVMRealPredicate fp[] = {LLVMRealOLT,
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
            set(fl ? LLVMBuildFCmp(b_, fp[op.intAttr], a(0), a(1), "")
                   : LLVMBuildICmp(b_, (op.isUnsigned ? up : ip)[op.intAttr], a(0), a(1), ""));
            return {};
        }
        case OpKind::Select:
            set(LLVMBuildSelect(b_, a(0), a(1), a(2), ""));
            return {};
        case OpKind::Cast:
        {
            const Type& from = at;
            LLVMTypeRef to = type(rt);
            if(op.intAttr == 1) // v:trunc(T)
            {
                set(LLVMBuildTrunc(b_, a(0), to, ""));
                return {};
            }
            if(op.isUnsigned) // v:ucast(T)
            {
                if(from.isFloatElem())
                    set(LLVMBuildFPToUI(b_, a(0), to, ""));
                else if(rt.isFloatElem())
                    set(LLVMBuildUIToFP(b_, a(0), to, ""));
                else
                    set(LLVMBuildIntCast2(b_, a(0), to, 0, ""));
                return {};
            }
            if(from.isFloatElem() && rt.isFloatElem())
                set(LLVMBuildFPCast(b_, a(0), to, ""));
            else if(from.isFloatElem())
                set(LLVMBuildFPToSI(b_, a(0), to, ""));
            else if(rt.isFloatElem())
                set(from.scalar == Scalar::I1 ? LLVMBuildUIToFP(b_, a(0), to, "")
                                              : LLVMBuildSIToFP(b_, a(0), to, ""));
            else if(rt.scalar == Scalar::I1)
                set(LLVMBuildICmp(b_, LLVMIntNE, a(0), LLVMConstNull(type(from)), ""));
            else
                set(LLVMBuildIntCast2(b_, a(0), to, from.scalar == Scalar::I1 ? 0 : 1, ""));
            return {};
        }
        case OpKind::Bitcast:
            if(!op.operands[0]->type.isPointer() && rt.isPointer())
                set(LLVMBuildIntToPtr(b_, a(0), type(rt), ""));
            else if(op.operands[0]->type.isPointer() && !rt.isPointer())
                set(LLVMBuildPtrToInt(b_, a(0), type(rt), ""));
            else
                set(LLVMBuildBitCast(b_, a(0), type(rt), ""));
            return {};
        case OpKind::Opaque:
        {
            LLVMTypeRef t = type(rt);
            LLVMTypeRef fty = LLVMFunctionType(t, &t, 1, 0);
            // intAttr bit 0: SGPR ("=s,0") instead of VGPR; bit 1: no side effect (movable).
            const char* cons = (op.intAttr & 1) ? "=s,0" : "=v,0";
            LLVMValueRef asmv = LLVMGetInlineAsm(fty,
                                                 const_cast<char*>(""),
                                                 0,
                                                 const_cast<char*>(cons),
                                                 4,
                                                 (op.intAttr & 2) ? 0 : 1,
                                                 0,
                                                 LLVMInlineAsmDialectATT,
                                                 0);
            LLVMValueRef arg = a(0);
            set(LLVMBuildCall2(b_, fty, asmv, &arg, 1, ""));
            return {};
        }
        case OpKind::PtrAdd:
        {
            LLVMValueRef idx = a(1);
            LLVMTypeRef elem = op.operands[0]->type.lanes > 1
                                   ? LLVMVectorType(scalar(at.scalar), at.lanes)
                                   : scalar(at.scalar);
            set(LLVMBuildGEP2(b_, elem, a(0), &idx, 1, ""));
            return {};
        }
        case OpKind::Gep:
        {
            auto agg = parseAggType(op.strAttr);
            if(!agg)
                return "codegen: bad gep type '" + op.strAttr + "'";
            LLVMTypeRef ty = type(agg->elem);
            for(size_t i = agg->dims.size(); i-- > 0;)
                ty = LLVMArrayType2(ty, agg->dims[i]);
            std::vector<LLVMValueRef> ix;
            for(size_t i = 1; i < op.operands.size(); ++i)
                ix.push_back(a(i));
            // jitkc.ir_flags: inbounds and nuw are the GEP's own no-wrap flags (also on a GEP the builder
            // folds into a constant expression, e.g. constant indices into an LDS global).
            LLVMGEPNoWrapFlags nw = ((op.irFlags & 4) ? LLVMGEPFlagInBounds : 0)
                                    | ((op.irFlags & 2) ? LLVMGEPFlagNUW : 0);
            vals_[op.result->id] = LLVMBuildGEPWithNoWrapFlags(
                b_, ty, a(0), ix.data(), static_cast<unsigned>(ix.size()), "", nw);
            return {};
        }
        case OpKind::Load:
        {
            LLVMValueRef l = LLVMBuildLoad2(b_, type(rt), a(0), "");
            LLVMSetAlignment(l, op.align ? op.align : naturalAlign(rt));
            if(op.hasRange)
            {
                // !range !{lo, hi + 1} (half-open in LLVM; the BIR range is inclusive).
                LLVMTypeRef it = scalar(rt.scalar);
                LLVMMetadataRef r[2]
                    = {LLVMValueAsMetadata(
                           LLVMConstInt(it, static_cast<unsigned long long>(op.rangeLo), 1)),
                       LLVMValueAsMetadata(
                           LLVMConstInt(it, static_cast<unsigned long long>(op.rangeHi) + 1, 1))};
                LLVMSetMetadata(l,
                                LLVMGetMDKindIDInContext(ctx_, "range", 5),
                                LLVMMetadataAsValue(ctx_, LLVMMDNodeInContext2(ctx_, r, 2)));
            }
            memFlags(op, l);
            atomicAccess(op, l);
            memMd(op, l);
            aliasMd(op, l);
            set(l);
            return {};
        }
        case OpKind::Store:
        {
            LLVMValueRef s = LLVMBuildStore(b_, a(1), a(0));
            LLVMSetAlignment(s, op.align ? op.align : naturalAlign(op.operands[1]->type));
            memFlags(op, s);
            atomicAccess(op, s);
            memMd(op, s);
            aliasMd(op, s);
            return {};
        }
        case OpKind::AtomicRmw:
        {
            static const LLVMAtomicRMWBinOp ops[] = {LLVMAtomicRMWBinOpAdd,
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
            LLVMValueRef x = LLVMBuildAtomicRMWSyncScope(
                b_, ops[op.intAttr], a(0), a(1), ordering(op.mem.ordering), scopeId(op.mem.scope));
            memFlags(op, x);
            memMd(op, x);
            aliasMd(op, x);
            set(x);
            return {};
        }
        case OpKind::AtomicCas:
        {
            LLVMValueRef x = LLVMBuildAtomicCmpXchgSyncScope(b_,
                                                             a(0),
                                                             a(1),
                                                             a(2),
                                                             ordering(op.mem.ordering),
                                                             ordering(op.mem.failOrdering),
                                                             scopeId(op.mem.scope));
            if(op.mem.weak)
                LLVMSetWeak(x, 1);
            memFlags(op, x);
            memMd(op, x);
            aliasMd(op, x);
            vals_[op.results[0]->id] = LLVMBuildExtractValue(b_, x, 0, "");
            vals_[op.results[1]->id] = LLVMBuildExtractValue(b_, x, 1, "");
            return {};
        }
        case OpKind::Fence:
            LLVMBuildFenceSyncScope(b_, ordering(op.mem.ordering), scopeId(op.mem.scope), "");
            return {};
        case OpKind::InlineAsm:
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
                for(const Value* r : op.results)
                    fs.push_back(type(r->type));
                ret = LLVMStructTypeInContext(ctx_, fs.data(), static_cast<unsigned>(fs.size()), 0);
            }
            LLVMTypeRef fty
                = LLVMFunctionType(ret, tys.data(), static_cast<unsigned>(tys.size()), 0);
            LLVMValueRef asmv = LLVMGetInlineAsm(fty,
                                                 const_cast<char*>(op.strAttr.data()),
                                                 op.strAttr.size(),
                                                 const_cast<char*>(op.strAttr2.data()),
                                                 op.strAttr2.size(),
                                                 (op.intAttr & 1) ? 1 : 0,
                                                 0,
                                                 LLVMInlineAsmDialectATT,
                                                 0);
            LLVMValueRef c = LLVMBuildCall2(
                b_, fty, asmv, args.data(), static_cast<unsigned>(args.size()), "");
            if(op.result)
                set(c);
            for(size_t i = 0; i < op.results.size(); ++i)
                vals_[op.results[i]->id]
                    = LLVMBuildExtractValue(b_, c, static_cast<unsigned>(i), "");
            return {};
        }
        case OpKind::Shuffle:
        {
            std::vector<LLVMValueRef> m;
            LLVMTypeRef i32 = LLVMInt32TypeInContext(ctx_);
            size_t pos = 0;
            while(pos <= op.strAttr.size())
            {
                size_t c = op.strAttr.find(',', pos);
                long lane = std::strtol(op.strAttr.c_str() + pos, nullptr, 10);
                m.push_back(lane < 0 ? LLVMGetPoison(i32)
                                     : LLVMConstInt(i32, static_cast<unsigned long long>(lane), 0));
                if(c == std::string::npos)
                    break;
                pos = c + 1;
            }
            set(LLVMBuildShuffleVector(
                b_, a(0), a(1), LLVMConstVector(m.data(), static_cast<unsigned>(m.size())), ""));
            return {};
        }
        case OpKind::Repeat:
        {
            LLVMBasicBlockRef body = LLVMAppendBasicBlockInContext(ctx_, fn_, "repeat.body");
            LLVMBasicBlockRef exit = LLVMAppendBasicBlockInContext(ctx_, fn_, "repeat.exit");
            LLVMBuildBr(b_, body);
            LLVMPositionBuilderAtEnd(b_, body);
            if(auto e = region(*op.regions[0]); !e.empty())
                return e;
            if(k_.programOrderBlocks)
                LLVMMoveBasicBlockAfter(exit, LLVMGetLastBasicBlock(fn_));
            if(!LLVMGetBasicBlockTerminator(LLVMGetInsertBlock(b_)))
                LLVMBuildCondBr(b_, v(op.regions[0]->ops.back()->operands[0]), exit, body);
            LLVMPositionBuilderAtEnd(b_, exit);
            return {};
        }
        case OpKind::AtomicAdd:
        {
            unsigned agent = LLVMGetSyncScopeID(ctx_, "agent", 5);
            const Type& vt = op.operands[1]->type;
            LLVMValueRef x = LLVMBuildAtomicRMWSyncScope(b_,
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
        case OpKind::LdsAlloc:
        {
            LLVMTypeRef arr = LLVMArrayType2(scalar(rt.scalar), static_cast<uint64_t>(op.intAttr));
            // Named by allocation order or by the kernel (Op::strAttr), never by op id: LLVM lays LDS out by
            // alignment, size, then name, so the name reaches the code object.
            std::string name = "__jitkc_lds_" + op.strAttr;
            LLVMValueRef g = LLVMAddGlobalInAddressSpace(
                mod_, arr, name.c_str(), static_cast<unsigned>(Space::Lds));
            LLVMSetInitializer(g, LLVMGetUndef(arr));
            LLVMSetLinkage(g, LLVMInternalLinkage);
            LLVMSetAlignment(g, 16);
            set(g);
            return {};
        }
        case OpKind::VarAlloc:
        {
            // Allocas live in the entry block so SROA/mem2reg promotes them to registers.
            LLVMBasicBlockRef cur = LLVMGetInsertBlock(b_);
            LLVMValueRef first = LLVMGetFirstInstruction(entry_);
            if(first)
                LLVMPositionBuilderBefore(b_, first);
            else
                LLVMPositionBuilderAtEnd(b_, entry_);
            Type et = rt;
            LLVMTypeRef elem
                = et.lanes > 1 ? LLVMVectorType(scalar(et.scalar), et.lanes) : scalar(et.scalar);
            set(LLVMBuildAlloca(b_, elem, ""));
            LLVMPositionBuilderAtEnd(b_, cur);
            return {};
        }
        case OpKind::VecSplat:
            set(splat(a(0), rt.lanes));
            return {};
        case OpKind::VecExtract:
            set(LLVMBuildExtractElement(
                b_, a(0), LLVMConstInt(LLVMInt32TypeInContext(ctx_), op.intAttr, 0), ""));
            return {};
        case OpKind::VecInsert:
            set(LLVMBuildInsertElement(
                b_, a(0), a(1), LLVMConstInt(LLVMInt32TypeInContext(ctx_), op.intAttr, 0), ""));
            return {};
        case OpKind::VecBuild:
        {
            LLVMValueRef acc = LLVMGetUndef(type(rt));
            for(size_t i = 0; i < op.operands.size(); ++i)
                acc = LLVMBuildInsertElement(
                    b_, acc, a(i), LLVMConstInt(LLVMInt32TypeInContext(ctx_), i, 0), "");
            set(acc);
            return {};
        }
        case OpKind::ThreadId:
        {
            static const char* n[] = {"llvm.amdgcn.workitem.id.x",
                                      "llvm.amdgcn.workitem.id.y",
                                      "llvm.amdgcn.workitem.id.z"};
            set(callIntrinsic(n[op.intAttr], LLVMInt32TypeInContext(ctx_), {}));
            return {};
        }
        case OpKind::BlockId:
        {
            static const char* n[] = {"llvm.amdgcn.workgroup.id.x",
                                      "llvm.amdgcn.workgroup.id.y",
                                      "llvm.amdgcn.workgroup.id.z"};
            set(callIntrinsic(n[op.intAttr], LLVMInt32TypeInContext(ctx_), {}));
            return {};
        }
        case OpKind::Barrier:
        {
            if(op.intAttr == 2)
            {
                // Wave scope: lanes of one wave hand data over through LDS. No s_barrier; the
                // wavefront fences keep the compiler from reordering the LDS ops across it.
                unsigned wv = LLVMGetSyncScopeID(ctx_, "wavefront", 9);
                LLVMBuildFenceSyncScope(b_, LLVMAtomicOrderingRelease, wv, "");
                callIntrinsic("llvm.amdgcn.wave.barrier", LLVMVoidTypeInContext(ctx_), {});
                LLVMBuildFenceSyncScope(b_, LLVMAtomicOrderingAcquire, wv, "");
                return {};
            }
            unsigned wg = LLVMGetSyncScopeID(ctx_, "workgroup", 9);
            LLVMValueRef rel = LLVMBuildFenceSyncScope(b_, LLVMAtomicOrderingRelease, wg, "");
            callIntrinsic("llvm.amdgcn.s.barrier", LLVMVoidTypeInContext(ctx_), {});
            LLVMValueRef acq = LLVMBuildFenceSyncScope(b_, LLVMAtomicOrderingAcquire, wg, "");
            if(op.intAttr == 1)
            {
                // Memory model relaxation annotation: the fences only order the local (LDS) address space.
                LLVMMetadataRef kv[2] = {LLVMMDStringInContext2(ctx_, "amdgpu-synchronize-as", 21),
                                         LLVMMDStringInContext2(ctx_, "local", 5)};
                LLVMValueRef md = LLVMMetadataAsValue(ctx_, LLVMMDNodeInContext2(ctx_, kv, 2));
                unsigned kind = LLVMGetMDKindIDInContext(ctx_, "mmra", 4);
                LLVMSetMetadata(rel, kind, md);
                LLVMSetMetadata(acq, kind, md);
            }
            return {};
        }
        case OpKind::Intrinsic:
        {
            if(LLVMLookupIntrinsicID(op.strAttr.c_str(), op.strAttr.size()) == 0)
                return (op.loc.empty() ? "" : op.loc + ": ") + std::string("intrinsic: '")
                       + op.strAttr + "' is not an LLVM intrinsic";
            std::vector<LLVMValueRef> args;
            for(size_t i = 0; i < op.operands.size(); ++i)
                args.push_back(a(i));
            if(op.intAttr == 1)
            {
                // A struct-returning intrinsic: call it with {T, T, ...}, then hand the fields to the
                // kernel as one vector (lane i = field i); the extract/insert pairs fold away.
                std::vector<LLVMTypeRef> fields(rt.lanes, scalar(rt.scalar));
                LLVMTypeRef st = LLVMStructTypeInContext(ctx_, fields.data(), rt.lanes, 0);
                LLVMValueRef c = callIntrinsic(op.strAttr, st, args);
                LLVMValueRef vec = LLVMGetUndef(type(rt));
                for(uint32_t i = 0; i < rt.lanes; ++i)
                    vec = LLVMBuildInsertElement(b_,
                                                 vec,
                                                 LLVMBuildExtractValue(b_, c, i, ""),
                                                 LLVMConstInt(LLVMInt32TypeInContext(ctx_), i, 0),
                                                 "");
                set(vec);
                return {};
            }
            LLVMValueRef c = callIntrinsic(op.strAttr, type(rt), args);
            aliasMd(op, c);
            if(op.result)
                set(c);
            return {};
        }
        case OpKind::For:
        {
            LLVMBasicBlockRef pre = LLVMGetInsertBlock(b_);
            LLVMBasicBlockRef head = LLVMAppendBasicBlockInContext(ctx_, fn_, "for.head");
            LLVMBasicBlockRef body = LLVMAppendBasicBlockInContext(ctx_, fn_, "for.body");
            LLVMBasicBlockRef exit = LLVMAppendBasicBlockInContext(ctx_, fn_, "for.exit");
            LLVMBuildBr(b_, head);
            LLVMPositionBuilderAtEnd(b_, head);
            LLVMValueRef iv = LLVMBuildPhi(b_, type(op.operands[0]->type), "iv");
            vals_[op.regions[0]->arg->id] = iv;
            // iter_args: one header phi per carried value, in declaration order, after iv's.
            const std::vector<Value*>& carried = op.regions[0]->iterArgs;
            std::vector<LLVMValueRef> cphis;
            for(const Value* c : carried)
            {
                cphis.push_back(LLVMBuildPhi(b_, type(c->type), ""));
                vals_[c->id] = cphis.back();
            }
            LLVMBuildCondBr(b_, LLVMBuildICmp(b_, LLVMIntSLT, iv, a(1), ""), body, exit);
            LLVMPositionBuilderAtEnd(b_, body);
            if(auto e = region(*op.regions[0]); !e.empty())
                return e;
            if(k_.programOrderBlocks)
                LLVMMoveBasicBlockAfter(exit, LLVMGetLastBasicBlock(fn_));
            LLVMBasicBlockRef latch = LLVMGetInsertBlock(b_);
            LLVMValueRef next = nullptr;
            if(!LLVMGetBasicBlockTerminator(latch))
            {
                next = LLVMBuildAdd(b_, iv, a(2), "iv.next");
                // jitkc.ir_flags around the jitkc.for_ call: the induction step gets the wrap flags.
                if(LLVMIsAInstruction(next) && (op.irFlags & 1))
                    LLVMSetNSW(next, 1);
                if(LLVMIsAInstruction(next) && (op.irFlags & 2))
                    LLVMSetNUW(next, 1);
                LLVMBuildBr(b_, head);
            }
            LLVMValueRef inV[2] = {a(0), next};
            LLVMBasicBlockRef inB[2] = {pre, latch};
            LLVMAddIncoming(iv, inV, inB, next ? 2 : 1);
            const Op* yield = carried.empty() ? nullptr : op.regions[0]->ops.back();
            for(size_t i = 0; i < carried.size(); ++i)
            {
                LLVMValueRef cv[2] = {a(3 + i), next ? v(yield->operands[i]) : nullptr};
                LLVMAddIncoming(cphis[i], cv, inB, next ? 2 : 1);
                // The loop exits only from its header: the results are the header phis.
                vals_[op.results[i]->id] = cphis[i];
            }
            LLVMPositionBuilderAtEnd(b_, exit);
            return {};
        }
        case OpKind::If:
        {
            LLVMBasicBlockRef thenB = LLVMAppendBasicBlockInContext(ctx_, fn_, "if.then");
            LLVMBasicBlockRef elseB = op.regions.size() > 1
                                          ? LLVMAppendBasicBlockInContext(ctx_, fn_, "if.else")
                                          : nullptr;
            LLVMBasicBlockRef merge = LLVMAppendBasicBlockInContext(ctx_, fn_, "if.end");
            LLVMBuildCondBr(b_, a(0), thenB, elseB ? elseB : merge);
            LLVMPositionBuilderAtEnd(b_, thenB);
            if(auto e = region(*op.regions[0]); !e.empty())
                return e;
            // If with results: the block each body ends in, when it falls through to the merge block.
            auto openEnd = [&]() -> LLVMBasicBlockRef {
                LLVMBasicBlockRef cur = LLVMGetInsertBlock(b_);
                return LLVMGetBasicBlockTerminator(cur) ? nullptr : cur;
            };
            LLVMBasicBlockRef thenEnd = openEnd(), elseEnd = nullptr;
            branchIfOpen(merge);
            if(elseB)
            {
                if(k_.programOrderBlocks)
                    LLVMMoveBasicBlockAfter(elseB, LLVMGetLastBasicBlock(fn_));
                LLVMPositionBuilderAtEnd(b_, elseB);
                if(auto e = region(*op.regions[1]); !e.empty())
                    return e;
                elseEnd = openEnd();
                branchIfOpen(merge);
            }
            if(k_.programOrderBlocks)
                LLVMMoveBasicBlockAfter(merge, LLVMGetLastBasicBlock(fn_));
            LLVMPositionBuilderAtEnd(b_, merge);
            // One merge phi per result, in declaration order: [then value, then end], [else value, else end].
            // When neither body reaches the merge block (both return), the results are poison.
            for(size_t i = 0; i < op.results.size(); ++i)
            {
                std::vector<LLVMValueRef> vs;
                std::vector<LLVMBasicBlockRef> bs;
                if(thenEnd)
                {
                    vs.push_back(v(op.regions[0]->ops.back()->operands[i]));
                    bs.push_back(thenEnd);
                }
                if(elseEnd)
                {
                    vs.push_back(v(op.regions[1]->ops.back()->operands[i]));
                    bs.push_back(elseEnd);
                }
                if(vs.empty())
                {
                    vals_[op.results[i]->id] = LLVMGetPoison(type(op.results[i]->type));
                    continue;
                }
                LLVMValueRef phi = LLVMBuildPhi(b_, type(op.results[i]->type), "");
                LLVMAddIncoming(phi, vs.data(), bs.data(), static_cast<unsigned>(vs.size()));
                vals_[op.results[i]->id] = phi;
            }
            return {};
        }
        case OpKind::Call:
        {
            const Function& fn = *k_.funcs[op.intAttr];
            std::vector<LLVMValueRef> args;
            for(size_t i = 0; i < op.operands.size(); ++i)
                args.push_back(a(i));
            LLVMValueRef c = LLVMBuildCall2(b_,
                                            funcTypes_[op.intAttr],
                                            funcs_[op.intAttr],
                                            args.data(),
                                            static_cast<unsigned>(args.size()),
                                            "");
            if(fn.results.size() == 1)
                set(c);
            else
                for(size_t i = 0; i < op.results.size(); ++i)
                    vals_[op.results[i]->id]
                        = LLVMBuildExtractValue(b_, c, static_cast<unsigned>(i), "");
            return {};
        }
        case OpKind::FuncRet:
        {
            if(op.operands.empty())
                LLVMBuildRetVoid(b_);
            else if(op.operands.size() == 1)
                LLVMBuildRet(b_, a(0));
            else
            {
                LLVMValueRef agg = LLVMGetUndef(LLVMGetReturnType(funcTypes_[curFunc_]));
                for(size_t i = 0; i < op.operands.size(); ++i)
                    agg = LLVMBuildInsertValue(b_, agg, a(i), static_cast<unsigned>(i), "");
                LLVMBuildRet(b_, agg);
            }
            return {};
        }
        case OpKind::Yield:
            return {}; // consumed by the enclosing For (latch phi inputs), Repeat (exit condition) or If (merge phis)
        case OpKind::Return:
        {
            LLVMBuildRetVoid(b_);
            // Code after a return in the same region is unreachable; give it a block of its own.
            LLVMPositionBuilderAtEnd(b_, LLVMAppendBasicBlockInContext(ctx_, fn_, "after.ret"));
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
            acc = LLVMBuildInsertElement(
                b_, acc, s, LLVMConstInt(LLVMInt32TypeInContext(ctx_), i, 0), "");
        return acc;
    }
    static unsigned naturalAlign(const Type& t)
    {
        unsigned bytes = (scalarBits(t.scalar) + 7) / 8 * t.lanes;
        unsigned al = 1;
        while(al < bytes && al < 16)
            al <<= 1;
        return al;
    }

    const Kernel& k_;
    LLVMContextRef ctx_;
    LLVMModuleRef mod_;
    LLVMBuilderRef b_;
    LLVMValueRef fn_ = nullptr;
    LLVMBasicBlockRef entry_ = nullptr;
    std::vector<LLVMValueRef> vals_;
    std::vector<LLVMMetadataRef> scopeNodes_; // per Kernel::aliasScopes, built on first use
    bool tagAlias_
        = false; // emitting an alwaysinline device function: alias metadata goes in as tags
    std::vector<const Op*> tagged_; // the BIR op of each tag index
    std::vector<LLVMValueRef> funcs_; // per Kernel::funcs
    std::vector<LLVMTypeRef> funcTypes_;
    int32_t curFunc_ = kFuncKernel;
};

std::string takeError(LLVMErrorRef err)
{
    char* m = LLVMGetErrorMessage(err);
    std::string s = m ? m : "unknown LLVM error";
    LLVMDisposeErrorMessage(m);
    return s;
}

} // namespace

void llvmVersion(int out[3])
{
    unsigned maj = 0, min = 0, pat = 0;
    LLVMGetVersion(&maj, &min, &pat);
    out[0] = static_cast<int>(maj);
    out[1] = static_cast<int>(min);
    out[2] = static_cast<int>(pat);
}

static std::string compileGuarded(const ir::Kernel& k,
                                  const Options& opts,
                                  backend::OptionsGuard& options,
                                  Output& out);

std::string compile(const ir::Kernel& k, const Options& opts, Output& out)
{
    if(auto e = ir::verify(k); !e.empty())
        return "verify: " + e;
    initTargets();
    {
        // LLVM options are process-global and cannot be reset: a compile starts only where none
        // can be left from an earlier one (backend.h).
        const std::vector<std::string>& debugArgs = backend::debugLlvmArgs();
        backend::OptionsGuard options(backend::OptionsGuard::Use::Compile);
        if(auto e = backend::optionsRefusal(); !e.empty())
            return e;
        // Debug aid: JITKC_LLVM_ARGS="-print-after=slp-vectorizer ..." passes LLVM cl options to
        // every compile (never set in production).
        options.applyCommandLine(debugArgs);
        if(auto e = compileGuarded(k, opts, options, out); !e.empty())
            return e;
    }
    auto t0 = std::chrono::steady_clock::now();
    std::string e = backend::linkAndReadMetadata(opts.target, out);
    out.linkMs = msSince(t0);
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
    unsigned maj = 0, min = 0, pat = 0;
    LLVMGetVersion(&maj, &min, &pat);
    out.llvmVersion = std::to_string(maj) + "." + std::to_string(min) + "." + std::to_string(pat);

    // The TargetMachine takes the bare processor ("gfx942", "gfx11-generic") plus target-id
    // features as LLVM features; a "gfx942:xnack+" CPU string is unknown to LLVM, which then
    // selects for no processor and aborts in instruction selection.
    std::string cpu, features;
    if(auto e = desc::parseTargetFeatures(opts.target, &cpu, &features); !e.empty())
        return "codegen: " + e;
    const std::string triple = backend::targetTriple(cpu);
    LLVMTargetRef target = nullptr;
    char* err = nullptr;
    if(LLVMGetTargetFromTriple(triple.c_str(), &target, &err))
    {
        std::string s = err ? err : "no AMDGPU target";
        LLVMDisposeMessage(err);
        return "codegen: " + s;
    }
    LLVMTargetMachineRef tm = LLVMCreateTargetMachine(target,
                                                      triple.c_str(),
                                                      cpu.c_str(),
                                                      backend::machineFeatures(features).c_str(),
                                                      LLVMCodeGenLevelAggressive,
                                                      LLVMRelocPIC,
                                                      LLVMCodeModelDefault);
    LLVMContextRef ctx = LLVMContextCreate();
    std::string llvmErrors;
    LLVMContextSetDiagnosticHandler(ctx, diagHandler, &llvmErrors);
    LLVMModuleRef mod = LLVMModuleCreateWithNameInContext(k.name.c_str(), ctx);
    LLVMSetTarget(mod, triple.c_str());
    LLVMTargetDataRef dl = LLVMCreateTargetDataLayout(tm);
    LLVMSetModuleDataLayout(mod, dl);
    backend::setTargetIdModuleFlags(mod, features);

    std::string diag, preOpt;
    auto tPhase = std::chrono::steady_clock::now();
    {
        Emitter em(k, ctx, mod);
        diag = em.run();
        if(diag.empty() && em.hasAliasTags())
        {
            // Alias scopes inside alwaysinline device functions: inline them before O3, then give every
            // copy the kernel's scope nodes (Emitter::aliasMd). Kernels without such functions take the
            // path above only and are unchanged.
            LLVMPassBuilderOptionsRef po = LLVMCreatePassBuilderOptions();
            if(LLVMErrorRef e = LLVMRunPasses(mod, "always-inline", tm, po))
                diag = "codegen: inlining device functions failed: " + takeError(e);
            LLVMDisposePassBuilderOptions(po);
            if(diag.empty())
                em.resolveAliasTags();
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
    if(diag.empty())
    {
        char* vmsg = nullptr;
        if(LLVMVerifyModule(mod, LLVMReturnStatusAction, &vmsg))
        {
            std::string m = vmsg ? vmsg : "";
            preVerify = m;
            // LLVM 24 words the signature errors differently and also lets arity changes through
            // (it upgrades e.g. asyncmark's added operand and gfx1250 WMMA's dropped neg operands).
            bool upgradable
                = m.find("Intrinsic name not mangled correctly") != std::string::npos
                  || m.find("Intrinsic has incorrect argument type") != std::string::npos
                  || m.find("Intrinsic has incorrect return type") != std::string::npos
                  || m.find("intrinsic has incorrect number of args") != std::string::npos
                  || (m.find("intrinsic argument ") != std::string::npos
                      && m.find(" type expected ") != std::string::npos)
                  || m.find("intrinsic return type expected ") != std::string::npos;
            if(!upgradable)
                diag = "codegen: LLVM module verification failed: " + m;
        }
        LLVMDisposeMessage(vmsg);
    }
    if(diag.empty())
    {
        // writeBitcode keeps use-list order, so the round trip keeps the order the emitter built.
        std::vector<uint8_t> emitted = backend::writeBitcode(mod);
        LLVMMemoryBufferRef buf = LLVMCreateMemoryBufferWithMemoryRange(
            reinterpret_cast<const char*>(emitted.data()), emitted.size(), "emitted.bc", 0);
        LLVMModuleRef canon = nullptr;
        // If the upgrade cannot repair the module it may end in a fatal error; the compile
        // worker then reports what the verifier saw first.
        if(!preVerify.empty())
            tlFatalContext = "codegen: LLVM module verification failed: " + preVerify;
        bool failed = LLVMParseBitcodeInContext2(ctx, buf, &canon);
        tlFatalContext.clear();
        if(failed)
        {
            if(diag.empty())
                diag = "codegen: bitcode round trip failed";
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
        if(LLVMVerifyModule(mod, LLVMReturnStatusAction, &vmsg))
            diag = std::string("codegen: LLVM module verification failed: ") + (vmsg ? vmsg : "");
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
        LLVMPassBuilderOptionsRef po = LLVMCreatePassBuilderOptions();
        LLVMPassBuilderOptionsSetSLPVectorization(po, k.autoVectorize);
        LLVMPassBuilderOptionsSetLoopVectorization(po, k.autoVectorize);
        if(LLVMErrorRef e = LLVMRunPasses(mod, "default<O3>", tm, po))
            diag = "codegen: optimization failed: " + takeError(e);
        else if(!llvmErrors.empty())
            diag = "codegen: " + llvmErrors;
        LLVMDisposePassBuilderOptions(po);
        if(!k.autoVectorize)
        {
            if(LLVMValueRef f = LLVMGetNamedFunction(mod, k.name.c_str()))
                LLVMRemoveEnumAttributeAtIndex(
                    f,
                    LLVMAttributeFunctionIndex,
                    LLVMGetEnumAttributeKindForName("noimplicitfloat", 15));
            for(const auto& fn : k.funcs)
                if(LLVMValueRef f = LLVMGetNamedFunction(mod, ("__jitkc_fn_" + fn->name).c_str()))
                    LLVMRemoveEnumAttributeAtIndex(
                        f,
                        LLVMAttributeFunctionIndex,
                        LLVMGetEnumAttributeKindForName("noimplicitfloat", 15));
        }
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
    // The optimized module goes to the back half in memory, keeping its use-list order as clang's
    // -emit-llvm-uselists bitcode does between comgr's two jobs (a bitcode hand-off without use-list
    // order changes the code of 56 of 451 jitkc objects).
    if(diag.empty())
        diag = backend::codegenModule(
            mod, llvmErrors, opts.target, opts.keepIsa, k.llvmOptions, options, out);
    LLVMDisposeModule(mod);
    LLVMContextDispose(ctx);
    out.backMs = msSince(tPhase);
    return diag;
}

} // namespace jitkc::codegen
