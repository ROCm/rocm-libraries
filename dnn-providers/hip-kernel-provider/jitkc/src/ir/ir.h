// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// BIR: jitkc's kernel IR. Typed SSA values, structured regions, one kernel per module.
// Builders create ops; the verifier checks scoping and typing; the printer gives the
// agent-readable text form; the LLVM emitter is the only consumer that knows about LLVM.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace jitkc::ir
{

// Size limits that keep every BIR program inside what LLVM handles without aborting and inside
// a bounded compile time (RFC 0023 A3, A8). The builder and parseType enforce them with diagnostics.
constexpr uint32_t kMaxLanes = 64; // vector lanes (v64 = 2048 bits for 32-bit elements)
constexpr int64_t kMaxAlign = 1 << 16; // explicit load/store/param alignment, bytes (power of two)
// BIR ops per kernel (studies 38 and 55). LLVM's time grows faster than linearly with kernel size, its
// memory about linearly, and both depend on the code's shape more than on its size (gfx1151 / gfx950, one
// core, peak RSS of the compiling process):
// - the largest modules measured, three gfx950 conv wgrad AOT kernels of 116k-136k LLVM instructions
//   (132k-155k BIR ops), compile in the worker in 3.7-5.6 s at 219-257 MB;
// - a Python-style fully unrolled 8x8 fma micro-kernel takes 3.6 s / 154 MB at 31k ops, 29 s / 347 MB at
//   62k and 90 s / 594 MB at 123k;
// - an adversarial dependent select chain takes 11 s at 16k ops, 72 s at 32k, 418 s at 64k.
// Every compile (the C API's and jitkc's) runs in the compile worker, where the per-request deadline
// (120 s) bounds time and the 4 GiB address-space cap bounds memory (about 5 KB per op: some 800k ops).
// The op cap only keeps a runaway Lua unroll from building an IR the worker cannot hold; it sits at
// 262,144, 1.7x the largest of those modules. Code that cannot finish inside the deadline fails as a timeout,
// which the negative cache then remembers. The front end alone (jitkc bir) uses the same cap.
constexpr size_t kMaxOps = 262144;
// Above this a successful compile carries a warning (compile time grows faster than linearly).
constexpr size_t kWarnOps = 32768;

enum class Scalar : uint8_t
{
    I1,
    I8,
    I16,
    I32,
    I64,
    F16,
    BF16,
    F32,
    F64
};

enum class Space : uint8_t
{
    Global = 1,
    Constant = 4,
    Lds = 3,
    Private = 5,
    Buffer
    = 8 // buffer resource (ptr addrspace(8)): built by llvm.amdgcn.make.buffer.rsrc, used by raw.ptr.buffer.* intrinsics
};

struct Type
{
    enum class Kind : uint8_t
    {
        Void,
        Scalar,
        Vector,
        Pointer
    } kind = Kind::Void;
    Scalar scalar = Scalar::I32; // element type for Scalar/Vector/Pointer
    uint32_t lanes = 1; // Vector lane count; Pointer element lanes (1 = scalar pointee)
    Space space = Space::Global;

    static Type voidTy()
    {
        return {};
    }
    static Type scalarTy(Scalar s)
    {
        return {Kind::Scalar, s, 1, Space::Global};
    }
    static Type vectorTy(Scalar s, uint32_t n)
    {
        return {Kind::Vector, s, n, Space::Global};
    }
    static Type pointerTy(Scalar elem, Space sp)
    {
        return {Kind::Pointer, elem, 1, sp};
    }

    bool isVoid() const
    {
        return kind == Kind::Void;
    }
    bool isPointer() const
    {
        return kind == Kind::Pointer;
    }
    bool isVector() const
    {
        return kind == Kind::Vector;
    }
    bool isScalar() const
    {
        return kind == Kind::Scalar;
    }
    bool isFloatElem() const
    {
        return scalar == Scalar::F16 || scalar == Scalar::BF16 || scalar == Scalar::F32
               || scalar == Scalar::F64;
    }
    bool isIntElem() const
    {
        return !isFloatElem();
    }
    Type elementType() const
    {
        return scalarTy(scalar);
    }
    bool operator==(const Type& o) const
    {
        return kind == o.kind
               && (kind == Kind::Void
                   || (scalar == o.scalar && lanes == o.lanes
                       && (kind != Kind::Pointer || space == o.space)));
    }
    bool operator!=(const Type& o) const
    {
        return !(*this == o);
    }
    std::string str() const;
};

uint32_t scalarBits(Scalar s);
const char* scalarName(Scalar s);
std::optional<Scalar> parseScalar(const std::string& s);
// Parses "f32", "vec<f16,8>", "ptr<f32,global>", "ptr<f16,lds>".
std::optional<Type> parseType(const std::string& s);

// The source element type of a multi-index GEP: nested arrays of a scalar or vector element,
// "[64 x [72 x f16]]", "[1 x [8192 x bf16]]", "vec<f32,4>", "f16". dims outermost first.
struct AggType
{
    std::vector<uint64_t> dims;
    Type elem; // scalar or vector
    std::string str() const; // canonical text
};
constexpr size_t kMaxGepDepth = 8; // array nesting levels
constexpr size_t kMaxAsmResults = 64; // outputs of one inline asm (MFMA clusters use up to 24)
std::optional<AggType> parseAggType(const std::string& s);

enum class OpKind : uint16_t
{
    ConstInt,
    ConstFloat,
    // Binary arithmetic (same-typed operands; float or int chosen by type).
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Min,
    Max,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    // Unary
    Neg,
    Not,
    Sqrt,
    Rsqrt,
    Exp,
    Exp2,
    Log,
    Log2,
    Abs,
    Floor,
    Ceil,
    Fma,
    Cmp, // attr pred
    Select,
    Cast, // numeric conversion to result type
    Bitcast,
    Opaque, // value unchanged, hidden from the optimizer (empty inline asm "+v"): pins a rounding step
    // Memory
    PtrAdd, // ptr + element index -> ptr
    Load, // ptr -> value (result type may be a vector of the pointee)
    Store, // ptr, value
    AtomicAdd, // ptr, value -> old value
    LdsAlloc, // -> ptr<elem, lds>; intAttr count, strAttr the symbol suffix (allocation index or explicit name)
    VarAlloc, // -> ptr<elem, private>
    // Vectors
    VecSplat,
    VecExtract, // attr index
    VecInsert, // attr index
    VecBuild,
    // GPU
    ThreadId, // attr dim
    BlockId, // attr dim
    Barrier, // attr 0 = all memory, 1 = LDS only (fences restricted to the local address space), 2 = wave (LDS hand-off between lanes of one wave)
    Intrinsic, // attr name; result type given; intAttr 1 = the LLVM result is a struct of the vector's lanes
    // Structured control
    For, // lo, hi, step, init...; region[0] body with block arguments iv, carried...; results = finals
    If, // cond; region[0] then, region[1] optional else; with results (both bodies end in a Yield): one per pair
    Return,
    Yield, // last op of a For body with iter_args (the next carried values), of a Repeat body (its exit i1)
    // or of both bodies of an If with results (that body's values)
    Gep, // ptr, idx...: multi-index address over an aggregate type (strAttr, canonical text) -> ptr
    // Memory model. Ordering, scope and memory metadata live in Op::mem.
    AtomicRmw, // ptr, value -> old value; intAttr = RmwOp
    AtomicCas, // ptr, expected, desired -> results {old value, i1 success}
    Fence, // no operands
    Repeat, // region[0] body ending in a Yield of one i1: do-while, leaves when it is true
    InlineAsm, // operands...; strAttr = asm text, strAttr2 = constraints; intAttr bit 0 = side effects; one
    // result, or results (two or more outputs: an LLVM struct return, one extractvalue each)
    Shuffle, // a, b -> vector; strAttr = the lane mask ("0,4,1,5"; -1 = poison lane)
    // Device functions (jitkc.func). Call: args... -> result (one) or results (several);
    // intAttr = index into Kernel::funcs. FuncRet: the values a function returns; ends its body.
    Call,
    FuncRet
};

// Atomic read-modify-write operations (LLVM atomicrmw); the F* forms take float elements.
enum class RmwOp : uint8_t
{
    Add,
    Sub,
    And,
    Or,
    Xor,
    Xchg,
    Max,
    Min,
    UMax,
    UMin,
    FAdd,
    FSub,
    FMax,
    FMin
};
const char* rmwName(RmwOp o);

// LLVM atomic orderings jitkc exposes (no "unordered").
enum class Ordering : uint8_t
{
    NotAtomic,
    Monotonic, // "relaxed"
    Acquire,
    Release,
    AcqRel,
    SeqCst
};
const char* orderingName(Ordering o);

// AMDGPU synchronization scopes (LLVM syncscope): "" (system), "agent", "workgroup", "wavefront",
// "cluster" (gfx1250 only).
enum class SyncScope : uint8_t
{
    System,
    Agent,
    Workgroup,
    Wavefront,
    Cluster
};
const char* scopeName(SyncScope s);

// Memory metadata on loads, stores and atomics (empty-node metadata kinds), Op::mem.md bits.
enum : uint16_t
{
    MdNoFineGrained
    = 1, // !amdgpu.no.fine.grained.memory (atomics): lets the backend use the native instruction
    MdNoRemote = 2, // !amdgpu.no.remote.memory (atomics)
    MdIgnoreDenormal = 4, // !amdgpu.ignore.denormal.mode (float atomics)
    MdInvariantLoad = 8, // !invariant.load (non-atomic loads)
    MdLastUse = 16, // !amdgpu.last.use (non-atomic loads, gfx12 and gfx1250)
    MdNontemporal
    = 32, // !nontemporal (non-atomic loads and stores): streaming, the cache-policy hint plain
    // global loads/stores have (LLVM sets the target's nt / slc bits from it)
};

// The memory-model attributes of a memory op: Load/Store (atomic when ordering != NotAtomic),
// AtomicRmw, AtomicCas, Fence.
struct MemAttrs
{
    Ordering ordering = Ordering::NotAtomic;
    Ordering failOrdering = Ordering::NotAtomic; // AtomicCas only
    SyncScope scope = SyncScope::System;
    bool weak = false; // AtomicCas only
    uint16_t md = 0; // Md* bits
};
// "" when the ordering/scope/metadata combination is valid for op kind k on any target, else the
// diagnostic (the rules of LLVM's verifier and the AMDGPU memory model).
std::string checkMemAttrs(OpKind k, const MemAttrs& m, const Type& valueType, bool isLoad);

const char* opName(OpKind k);

enum class CmpPred : uint8_t
{
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    // Float-only predicates (jitkc.fcmp): ordered / unordered tests and the unordered forms of the order
    // relations (Eq and Ne on floats are oeq and une).
    Ord,
    Uno,
    One,
    Ueq,
    ULt,
    ULe,
    UGt,
    UGe
};

struct Op;
struct Region;

struct Value
{
    uint32_t id = 0;
    Type type;
    std::string hint; // name hint for printing (param names, user names)
    const Region* scope = nullptr; // region that defines it (nullptr = kernel params)
    std::string loc; // source location that built it ("kernel.jitkc:42"); empty for params
    // Where the value may be used: kFuncKernel = the kernel body, i >= 0 = device function i
    // (Kernel::funcs), kFuncGlobal = anywhere (an LDS array: a module global).
    int32_t func = -1;
};
constexpr int32_t kFuncKernel = -1;
constexpr int32_t kFuncGlobal = -2;

struct Region
{
    std::vector<Op*> ops;
    const Region* parent = nullptr;
    Value* arg = nullptr; // loop induction variable for For bodies
    // Loop-carried values of a For body (iter_args, scf.for style): one block argument per init, in
    // declaration order. Each becomes a header phi, created in this order right after the
    // induction variable's: the order reaches register allocation, so it is the author's.
    std::vector<Value*> iterArgs;
};

struct Op
{
    OpKind kind;
    std::vector<Value*> operands;
    Value* result = nullptr;
    std::vector<Value*>
        results; // For with iter_args: the carried values after the last iteration; If: its results
    std::vector<std::unique_ptr<Region>> regions;
    int64_t intAttr = 0; // dim, index, count, pred, const int
    double floatAttr = 0.0;
    std::string strAttr; // intrinsic name
    std::string strAttr2; // InlineAsm constraints
    MemAttrs mem; // memory-model attributes (atomics, fences, atomic loads/stores, metadata)
    // Alias-scope metadata (jitkc.alias): indices into Kernel::aliasScopes for !alias.scope / !noalias
    // on a load, store, atomic or intrinsic call.
    std::vector<uint32_t> aliasScopes, noalias;
    uint32_t align = 0; // load/store alignment in bytes (0 = natural)
    // An integer Load's value range (LLVM !range), inclusive: p:load(i, T, {range = {lo, hi}})
    // (facts on device-side table loads).
    bool hasRange = false;
    int64_t rangeLo = 0, rangeHi = 0;
    // Integer Div/Rem/Shr/Cmp: unsigned semantics (udiv/urem/lshr/icmp u*). Default is signed.
    bool isUnsigned = false;
    // LLVM fast-math flags (LLVMFastMathFlags bits: 1 reassoc, 2 nnan, 4 ninf, 8 nsz, 16 arcp,
    // 32 contract, 64 afn) on the float instruction this op emits; set by jitkc.fast_math.
    uint8_t fmf = 0;
    // LLVM instruction flags, set by jitkc.ir_flags: 1 nsw, 2 nuw (integer add/sub/mul/shl), 4 inbounds
    // (the GEP of p:at / p[i] / loads and stores through it): optimizer facts, poison when violated;
    // 8 volatile, 16 !nontemporal (loads and stores).
    uint8_t irFlags = 0;
    std::string loc; // source location that built it ("kernel.jitkc:42"); empty if unknown
};

struct ParamAttrs
{
    bool noalias = false;
    bool readonly = false;
    bool writeonly = false;
    uint32_t align = 0;
    // Facts from the descriptor (integer scalar params), lowered only under jitkc.param_facts("assume"):
    // a `range` attribute for the bounds and llvm.assume for a multiple. The host checks them before a
    // launch (jitkc_artifact_check_args); a launch that skips the check and violates one is undefined.
    bool hasLo = false, hasHi = false;
    int64_t lo = 0, hi = 0; // inclusive
    uint64_t multipleOf = 0; // 0 = none
};

// One scalar field of a by-value struct param.
struct ParamField
{
    std::string name;
    Type type;
    Value* value = nullptr;
};

// A kernel argument. A scalar/vector/pointer param has `value`. A by-value struct param
// (one kernarg whose bytes are a C struct with natural alignment, e.g. FlyDSL's tensor
// descriptors {i32, i32, i64}) has `fields` instead, each bound to its own value; `value`
// is null and `type` is void.
struct Param
{
    std::string name;
    Type type;
    ParamAttrs attrs;
    Value* value = nullptr;
    std::vector<ParamField> fields;
    bool isStruct() const
    {
        return !fields.empty();
    }
};

// Scoped-alias metadata (LLVM's !alias.scope / !noalias): a scope belongs to a domain; both are
// `distinct` metadata nodes (self-referential, built with LLVM-C's temporary-node RAUW).
struct AliasScope
{
    std::string name; // may be empty (anonymous)
    uint32_t domain = 0; // index into Kernel::aliasDomains
};

// A device function (jitkc.func): emitted once as an internal LLVM function and called with Call ops,
// so a large block is not inlined at every use (the op cap, compile time). Its values belong to it:
// kernel values (params, kernel-body values) are not visible inside, LDS arrays are.
struct Function
{
    std::string name; // the kernel's name for it; LLVM symbol "__jitkc_fn_<name>"
    std::vector<Value*> params; // one per parameter, in order
    std::vector<Type> results;
    bool alwaysInline
        = false; // false: noinline (one copy); true: alwaysinline (O3 inlines every call)
    Region body; // ends with a FuncRet
};

struct Kernel
{
    std::string name;
    std::vector<std::string> aliasDomains; // names (may be empty)
    std::vector<AliasScope> aliasScopes;
    std::vector<Param> params;
    Region body;
    uint32_t workgroupSize[3] = {1, 1, 1};
    uint32_t wavesPerEu = 0;
    bool autoVectorize
        = true; // LLVM SLP + loop vectorizers (jitkc.autovectorize(false) turns them off)
    // Basic-block layout of the emitted LLVM function. false (default): an if's merge block and a
    // loop's exit block are created before the body's blocks (jitkc's default layout). true
    // (jitkc.block_order("program")): they follow the body, in source order, as clang lays them
    // out. Block order survives O3 and steers structurization and block placement, so it reaches the
    // ISA.
    bool programOrderBlocks = false;
    // jitkc.param_facts("assume"): lower the params' descriptor facts (ParamAttrs lo/hi/multipleOf) into
    // the IR. Off by default: the facts stay host-side checks and the code is unchanged.
    bool assumeParamFacts = false;
    // Minimum of amdgpu-flat-work-group-size (0: the workgroup size, i.e. "N,N"). The minimum changes
    // LLVM's occupancy and scheduling decisions. jitkc.flat_workgroup_min.
    uint32_t flatWorkgroupMin = 0;
    // Extra LLVM function attributes (key, value), e.g. ("target-features", "+cumode"),
    // ("amdgpu-waves-per-eu", "2,2"). Set from kernel code with jitkc.fn_attr.
    std::vector<std::pair<std::string, std::string>> fnAttrs;
    // LLVM backend options for this kernel's code generation ("-name=value"), set in LLVM's option
    // table for the backend half of this compile only (codegen/backend.h). Set from kernel code with
    // jitkc.llvm_option.
    std::vector<std::string> llvmOptions;
    std::vector<std::unique_ptr<Function>> funcs; // jitkc.func, in definition order
    // Interned constants (ConstInt / ConstFloat ops), one per distinct (type, value), in first-use order.
    // They belong to no region: a constant is visible in every region and device function (Value::scope
    // nullptr, Value::func kFuncGlobal), the way LLVM constants are. The emitter builds them first.
    std::vector<Op*> consts;
    // LDS arrays without an explicit name are named by allocation order: __jitkc_lds_0, _1, and so
    // on. The name reaches the code object (LLVM lays out LDS by alignment, size, then name), so it must
    // not depend on where in the program the array was allocated.
    uint32_t ldsAuto = 0;
    uint32_t nextSyncId = 1; // jitkc.schedule regions: one sched_group_barrier sync id each, from 1
    std::vector<std::unique_ptr<Value>> values;
    std::vector<std::unique_ptr<Op>> ops;
};

// Records the first error and turns every later call into a no-op returning a poison value,
// so a front end can check status once at the end.
class Builder
{
public:
    explicit Builder(Kernel& k);

    bool ok() const
    {
        return error_.empty();
    }
    const std::string& error() const
    {
        return error_;
    }
    void fail(const std::string& msg);

    Value* param(const std::string& name, Type t, ParamAttrs attrs = {});
    // A by-value struct param of scalar fields; returns one value per field, in order.
    std::vector<Value*> structParam(const std::string& name,
                                    const std::vector<std::pair<std::string, Type>>& fields);
    Value* constInt(Type t, int64_t v);
    Value* constFloat(Type t, double v);
    // isUnsigned selects unsigned integer semantics for Div, Rem, Shr (rejected on floats and
    // on other ops).
    Value* binary(OpKind k, Value* a, Value* b, bool isUnsigned = false);
    Value* unary(OpKind k, Value* a);
    Value* fma(Value* a, Value* b, Value* c);
    Value* cmp(CmpPred p, Value* a, Value* b, bool isUnsigned = false);
    // shufflevector: lanes of a (0..n-1) then b (n..2n-1); -1 = poison lane. Result vec<T, mask size>.
    Value* shuffle(Value* a, Value* b, const std::vector<int>& mask);
    // Integer truncation (LLVM trunc, keeps the low bits; to i1 the lowest bit, unlike cast's != 0).
    Value* trunc(Value* v, Type to);
    // jitkc.alias: ops built from now on carry these alias scopes (empty lists = none).
    void setAlias(std::vector<uint32_t> scopes, std::vector<uint32_t> noalias)
    {
        aliasScopes_ = std::move(scopes);
        noalias_ = std::move(noalias);
    }
    const std::vector<uint32_t>& aliasScopes() const
    {
        return aliasScopes_;
    }
    const std::vector<uint32_t>& noaliasScopes() const
    {
        return noalias_;
    }
    Value* select(Value* c, Value* a, Value* b);
    Value* cast(Value* v, Type to);
    // Unsigned conversion: zext / trunc (int->int), uitofp (int->float), fptoui (float->int).
    Value* ucast(Value* v, Type to);
    Value* bitcast(Value* v, Type to);
    // regClass 'v' (VGPR) or 's' (SGPR); sideEffect false = a plain (movable) empty asm.
    Value* opaque(Value* v, char regClass = 'v', bool sideEffect = true);
    Value* ptrAdd(Value* p, Value* idx);
    // getelementptr <agg>, p, idx... (LLVM's multi-index form, e.g. LDS tiles
    // `[A x [B x T]], p, 0, i, j`): the first index steps over whole aggregates, each further one
    // descends a level. Result: a pointer to the innermost scalar in p's space.
    Value* gep(Value* p, const std::string& aggType, const std::vector<Value*>& idx);
    Value* load(Value* p, Type resultType, uint32_t align = 0);
    void store(Value* p, Value* v, uint32_t align = 0);
    Value* atomicAdd(Value* p, Value* v);
    // Memory model. atomicRmw: the old value. atomicCas: {old value, i1 success}. A Load/Store with
    // m.ordering != NotAtomic is an atomic load/store (a scalar of 8-64 bits, natural alignment).
    // m.md applies to the op it is given to (metadata the op cannot carry is a diagnostic).
    Value* atomicRmw(RmwOp o, Value* p, Value* v, const MemAttrs& m);
    std::vector<Value*> atomicCas(Value* p, Value* expected, Value* desired, const MemAttrs& m);
    void fence(Ordering o, SyncScope s);
    Value* load(Value* p, Type resultType, uint32_t align, const MemAttrs& m);
    void store(Value* p, Value* v, uint32_t align, const MemAttrs& m);
    // Inline assembly: result void or a scalar/vector/pointer; constraints as LLVM's ("=v,v,~{memory}").
    Value* inlineAsm(const std::string& text,
                     const std::string& constraints,
                     Type result,
                     const std::vector<Value*>& args,
                     bool sideEffects);
    // Inline assembly with one value per output constraint ("=a,=a,0,1,v,v"): results in output order. The
    // constraints are checked as LLVM's InlineAsm::verify does (outputs, then inputs, then clobbers; one
    // output per result, one input per argument), and a tied input ("0") must have its output's type.
    std::vector<Value*> inlineAsm(const std::string& text,
                                  const std::string& constraints,
                                  const std::vector<Type>& results,
                                  const std::vector<Value*>& args,
                                  bool sideEffects);
    // Do-while loop: the body runs at least once; endRepeat(done) closes it and the loop is left when
    // done (i1) is true: `br i1 done, exit, body` (a spin wait on a flag).
    void beginRepeat();
    void endRepeat(Value* done);
    // A static LDS array (a module global). name: "" = named by allocation order; else an identifier
    // (letter first, up to 64 chars) unique in the kernel. Allowed anywhere (if/for bodies, device
    // functions): where it is called only decides when the Lua code runs, never the array's identity.
    Value* ldsAlloc(Scalar elem, int64_t count, const std::string& name = "");
    Value* varAlloc(Type t);
    Value* vecSplat(Value* s, uint32_t lanes);
    Value* vecExtract(Value* v, int64_t idx);
    Value* vecInsert(Value* v, Value* s, int64_t idx);
    Value* vecBuild(const std::vector<Value*>& elems);
    Value* threadId(int dim);
    Value* blockId(int dim);
    void barrier(bool ldsOnly = false);
    void waveBarrier(); // orders a wave's memory ops across its lanes; no workgroup sync
    // structResult: the intrinsic returns an LLVM struct of `result`'s lanes (e.g. {i32, i32} from
    // permlane32.swap); the kernel sees it as the vector `result`, field i in lane i.
    Value* intrinsic(const std::string& name,
                     Type result,
                     const std::vector<Value*>& args,
                     bool structResult = false);

    // Structured control flow. beginFor returns the induction variable; endFor closes the body.
    // With inits (iter_args), *carried receives the body's block arguments (one per init, same
    // types), and endFor(yields) closes the body with the next iteration's values and returns the
    // loop's results. Arity and type mismatches are diagnostics naming the loop's source line.
    Value* beginFor(Value* lo,
                    Value* hi,
                    Value* step,
                    const std::vector<Value*>& inits = {},
                    std::vector<Value*>* carried = nullptr);
    void endFor();
    std::vector<Value*> endFor(const std::vector<Value*>& yields);
    // Device functions. beginFunc opens the body and returns its parameters; endFunc(results) closes it
    // (results match the declared types) and returns the function's index. call(i, args) calls it.
    std::vector<Value*> beginFunc(const std::string& name,
                                  const std::vector<Type>& params,
                                  const std::vector<Type>& results,
                                  bool alwaysInline);
    int endFunc(const std::vector<Value*>& results);
    std::vector<Value*> call(int func, const std::vector<Value*>& args);
    // The function being built (kFuncKernel in the kernel body).
    int32_t currentFunc() const
    {
        return funcStack_.empty() ? kFuncKernel : funcStack_.back();
    }
    // True while straight-line code is being built in the current region since `mark` (ops in the
    // region at that time): no op with a nested region was added (jitkc.schedule's check).
    size_t regionMark() const
    {
        return stack_.back()->ops.size();
    }
    bool straightLineSince(size_t mark) const;
    void beginIf(Value* cond);
    void beginElse();
    void endIf();
    // An if with results (scf.if, the counterpart of iter_args), closing the else body: thenYields are
    // values the then body built (or outer values), elseYields the else body's; equal in count and types.
    // Returns one result per pair, each an if.end phi, created in this order. Mismatches are diagnostics
    // (no location: the front end adds the if's line and the bodies' lines).
    std::vector<Value*> endIf(const std::vector<Value*>& thenYields,
                              const std::vector<Value*>& elseYields);
    void ret();

    void setWorkgroupSize(uint32_t x, uint32_t y, uint32_t z);
    // Called for every new op and value to stamp its source location (e.g. the Lua front end
    // returns the kernel file line that is executing). Diagnostics quote it.
    void setLocationProvider(std::function<std::string()> f)
    {
        loc_ = std::move(f);
    }
    // Fast-math flags given to every op built from now on (0 = none).
    void setFastMath(uint8_t f)
    {
        fmf_ = f;
    }
    uint8_t fastMath() const
    {
        return fmf_;
    }
    // jitkc.ir_flags: flags given to every op built from now on (0 = none).
    void setIrFlags(uint8_t f)
    {
        irFlags_ = f;
    }
    uint8_t irFlags() const
    {
        return irFlags_;
    }
    Kernel& kernel()
    {
        return k_;
    }

private:
    Value* newValue(Type t, const std::string& hint = {});
    // inRegion false: the op is owned by the kernel but placed in no region (interned constants).
    Op* newOp(OpKind k, bool inRegion = true);
    // Interned constants by (type, value bits): jitkc.const(T, v) twice gives one value.
    Value* internConst(OpKind k, Type t, int64_t bits, double fv);
    std::unordered_map<std::string, Value*> consts_;
    uint8_t fmf_ = 0;
    uint8_t irFlags_ = 0;
    std::vector<uint32_t> aliasScopes_, noalias_;
    bool check(Value* v, const char* what);
    bool alignOk(uint32_t align, const char* what);
    Value* poison(Type t);

    Kernel& k_;
    std::vector<Region*> stack_;
    std::vector<OpKind> openKinds_;
    std::vector<Op*> forOps_; // the open For ops, innermost last
    std::vector<Op*> ifOps_; // the open If ops, innermost last
    std::vector<int32_t> funcStack_; // device functions being built, innermost last
    std::string error_;
    std::function<std::string()> loc_;
};

std::string print(const Kernel& k);
// Checks types, operand scoping (a value may only be used inside the region that defined it or
// a nested region) and structural invariants. Returns an empty string when valid.
std::string verify(const Kernel& k);

} // namespace jitkc::ir
