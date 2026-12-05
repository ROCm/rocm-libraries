// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// BIR: jitkc's kernel IR. Typed SSA values, structured regions, one kernel per module.
// Builders create ops; the verifier checks scoping and typing; the printer gives the
// agent-readable text form; the LLVM emitter is the only consumer that knows about LLVM.
#pragma once

#include <array>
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
constexpr uint32_t MAX_LANES = 64; // vector lanes (v64 = 2048 bits for 32-bit elements)
constexpr int64_t MAX_ALIGN = 1 << 16; // explicit load/store/param alignment, bytes (power of two)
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
// The op cap only keeps a runaway jkl unroll from building an IR the worker cannot hold; it sits at
// 262,144, 1.7x the largest of those modules. Code that cannot finish inside the deadline fails as a timeout,
// which the negative cache then remembers. The front end alone (jitkc bir) uses the same cap.
constexpr size_t MAX_OPS = 262144;
// Above this a successful compile carries a warning (compile time grows faster than linearly).
constexpr size_t WARN_OPS = 32768;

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
    GLOBAL = 1,
    CONSTANT = 4,
    LDS = 3,
    PRIVATE = 5,
    BUFFER
    = 8 // buffer resource (ptr addrspace(8)): built by llvm.amdgcn.make.buffer.rsrc, used by raw.ptr.buffer.* intrinsics
};

struct Type
{
    enum class Kind : uint8_t
    {
        VOID_TY, // not VOID: windows.h defines VOID as a macro
        SCALAR,
        VECTOR,
        POINTER
    } kind = Kind::VOID_TY;
    Scalar scalar = Scalar::I32; // element type for SCALAR/VECTOR/POINTER
    uint32_t lanes = 1; // VECTOR lane count; POINTER element lanes (1 = scalar pointee)
    Space space = Space::GLOBAL;

    static Type voidTy()
    {
        return {};
    }
    static Type scalarTy(Scalar s)
    {
        return {.kind = Kind::SCALAR, .scalar = s, .lanes = 1, .space = Space::GLOBAL};
    }
    static Type vectorTy(Scalar s, uint32_t n)
    {
        return {.kind = Kind::VECTOR, .scalar = s, .lanes = n, .space = Space::GLOBAL};
    }
    static Type pointerTy(Scalar elem, Space sp)
    {
        return {.kind = Kind::POINTER, .scalar = elem, .lanes = 1, .space = sp};
    }

    bool isVoid() const
    {
        return kind == Kind::VOID_TY;
    }
    bool isPointer() const
    {
        return kind == Kind::POINTER;
    }
    bool isVector() const
    {
        return kind == Kind::VECTOR;
    }
    bool isScalar() const
    {
        return kind == Kind::SCALAR;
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
               && (kind == Kind::VOID_TY
                   || (scalar == o.scalar && lanes == o.lanes
                       && (kind != Kind::POINTER || space == o.space)));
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
std::optional<Type> parseType(const std::string& raw);

// The source element type of a multi-index GEP: nested arrays of a scalar or vector element,
// "[64 x [72 x f16]]", "[1 x [8192 x bf16]]", "vec<f32,4>", "f16". dims outermost first.
struct AggType
{
    std::vector<uint64_t> dims;
    Type elem; // scalar or vector
    std::string str() const; // canonical text
};
constexpr size_t MAX_GEP_DEPTH = 8; // array nesting levels
constexpr size_t MAX_ASM_RESULTS = 64; // outputs of one inline asm (MFMA clusters use up to 24)
std::optional<AggType> parseAggType(const std::string& raw);

enum class OpKind : uint16_t
{
    CONST_INT,
    CONST_FLOAT,
    // Binary arithmetic (same-typed operands; float or int chosen by type).
    ADD,
    SUB,
    MUL,
    DIV,
    REM,
    MIN,
    MAX,
    AND,
    OR,
    XOR,
    SHL,
    SHR,
    // Unary
    NEG,
    NOT,
    SQRT,
    RSQRT,
    EXP,
    EXP2,
    LOG,
    LOG2,
    ABS,
    FLOOR,
    CEIL,
    FMA,
    CMP, // attr pred
    SELECT,
    CAST, // numeric conversion to result type
    BITCAST,
    OPAQUE_VALUE, // value unchanged, hidden from the optimizer (empty inline asm "+v"): pins a rounding step
    // Memory
    PTR_ADD, // ptr + element index -> ptr
    LOAD, // ptr -> value (result type may be a vector of the pointee)
    STORE, // ptr, value
    ATOMIC_ADD, // ptr, value -> old value
    LDS_ALLOC, // -> ptr<elem, lds>; intAttr count, strAttr the symbol suffix (allocation index or explicit name)
    VAR_ALLOC, // -> ptr<elem, private>
    // Vectors
    VEC_SPLAT,
    VEC_EXTRACT, // attr index
    VEC_INSERT, // attr index
    VEC_BUILD,
    // GPU
    THREAD_ID, // attr dim
    BLOCK_ID, // attr dim
    BARRIER, // attr 0 = all memory, 1 = LDS only (fences restricted to the local address space), 2 = wave (LDS hand-off between lanes of one wave)
    INTRINSIC, // attr name; result type given; intAttr 1 = the LLVM result is a struct of the vector's lanes
    // Structured control
    FOR, // lo, hi, step, init...; region[0] body with block arguments iv, carried...; results = finals
    IF, // cond; region[0] then, region[1] optional else; with results (both bodies end in a YIELD): one per pair
    RETURN,
    YIELD, // last op of a FOR body with iter_args (the next carried values), of a REPEAT body (its exit i1),
    // of both bodies of an IF with results (that body's values), of a WHILE condition (its i1) and of a
    // WHILE body with carried values (the next values). A body that ends in BREAK or CONTINUE has no YIELD.
    GEP, // ptr, idx...: multi-index address over an aggregate type (strAttr, canonical text) -> ptr
    // Memory model. Ordering, scope and memory metadata live in Op::mem.
    ATOMIC_RMW, // ptr, value -> old value; intAttr = RmwOp
    ATOMIC_CAS, // ptr, expected, desired -> results {old value, i1 success}
    FENCE, // no operands
    REPEAT, // region[0] body ending in a YIELD of one i1: do-while, leaves when it is true
    INLINE_ASM, // operands...; strAttr = asm text, strAttr2 = constraints; intAttr bit 0 = side effects; one
    // result, or results (two or more outputs: an LLVM struct return, one extractvalue each)
    SHUFFLE, // a, b -> vector; strAttr = the lane mask ("0,4,1,5"; -1 = poison lane)
    // Device functions (jitkc.func). CALL: args... -> result (one) or results (several);
    // intAttr = index into Kernel::funcs. FUNC_RET: the values a function returns; ends its body.
    CALL,
    FUNC_RET,
    // Loops with a data-dependent end and early exits (appended: existing kinds keep their values).
    // WHILE: inits...; region[0] the condition (block arguments = the carried values; ends in a YIELD of one
    // i1), region[1] the body (the same block arguments; ends in a YIELD of the next values when the loop
    // carries values and the body falls through); results = the values after the loop. Test at the top.
    WHILE,
    // BREAK / CONTINUE: the last op of a body region (directly, or through nested IF bodies) of the
    // innermost enclosing FOR or WHILE. BREAK leaves the loop: operands = the loop's results. CONTINUE starts
    // the next iteration: operands = the next carried values. One operand per carried value, same types.
    BREAK,
    CONTINUE
};

// Atomic read-modify-write operations (LLVM atomicrmw); the F* forms take float elements.
enum class RmwOp : uint8_t
{
    ADD,
    SUB,
    AND,
    OR,
    XOR,
    XCHG,
    MAX,
    MIN,
    U_MAX,
    U_MIN,
    F_ADD,
    F_SUB,
    F_MAX,
    F_MIN
};
const char* rmwName(RmwOp o);

// LLVM atomic orderings jitkc exposes (no "unordered").
enum class Ordering : uint8_t
{
    NOT_ATOMIC,
    MONOTONIC, // "relaxed"
    ACQUIRE,
    RELEASE,
    ACQ_REL,
    SEQ_CST
};
const char* orderingName(Ordering o);

// AMDGPU synchronization scopes (LLVM syncscope): "" (system), "agent", "workgroup", "wavefront",
// "cluster" (gfx1250 only).
enum class SyncScope : uint8_t
{
    SYSTEM,
    AGENT,
    WORKGROUP,
    WAVEFRONT,
    CLUSTER
};
const char* scopeName(SyncScope s);

// Memory metadata on loads, stores and atomics (empty-node metadata kinds), Op::mem.md bits.
enum : uint16_t
{
    MD_NO_FINE_GRAINED
    = 1, // !amdgpu.no.fine.grained.memory (atomics): lets the backend use the native instruction
    MD_NO_REMOTE = 2, // !amdgpu.no.remote.memory (atomics)
    MD_IGNORE_DENORMAL = 4, // !amdgpu.ignore.denormal.mode (float atomics)
    MD_INVARIANT_LOAD = 8, // !invariant.load (non-atomic loads)
    MD_LAST_USE = 16, // !amdgpu.last.use (non-atomic loads, gfx12 and gfx1250)
    MD_NONTEMPORAL
    = 32, // !nontemporal (non-atomic loads and stores): streaming, the cache-policy hint plain
    // global loads/stores have (LLVM sets the target's nt / slc bits from it)
};

// The memory-model attributes of a memory op: LOAD/STORE (atomic when ordering != NOT_ATOMIC),
// ATOMIC_RMW, ATOMIC_CAS, FENCE.
struct MemAttrs
{
    Ordering ordering = Ordering::NOT_ATOMIC;
    Ordering failOrdering = Ordering::NOT_ATOMIC; // ATOMIC_CAS only
    SyncScope scope = SyncScope::SYSTEM;
    bool weak = false; // ATOMIC_CAS only
    uint16_t md = 0; // MD_* bits
};
// "" when the ordering/scope/metadata combination is valid for op kind k on any target, else the
// diagnostic (the rules of LLVM's verifier and the AMDGPU memory model).
std::string checkMemAttrs(OpKind k, const MemAttrs& m, const Type& vt, bool isLoad);

const char* opName(OpKind k);

enum class CmpPred : uint8_t
{
    LT,
    LE,
    GT,
    GE,
    EQ,
    NE,
    // Float-only predicates (jitkc.fcmp): ordered / unordered tests and the unordered forms of the order
    // relations (Eq and Ne on floats are oeq and une).
    ORD,
    UNO,
    ONE,
    UEQ,
    U_LT,
    U_LE,
    U_GT,
    U_GE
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
    // Where the value may be used: FUNC_KERNEL = the kernel body, i >= 0 = device function i
    // (Kernel::funcs), FUNC_GLOBAL = anywhere (an LDS array: a module global).
    int32_t func = -1;
};
constexpr int32_t FUNC_KERNEL = -1;
constexpr int32_t FUNC_GLOBAL = -2;

struct Region
{
    std::vector<Op*> ops;
    const Region* parent = nullptr;
    Value* arg = nullptr; // loop induction variable for FOR bodies
    // Loop-carried values of a FOR body (iter_args, scf.for style) or of a WHILE condition and body: one
    // block argument per init, in declaration order. Each becomes a header phi, created in this order
    // (for a FOR right after the induction variable's): the order reaches register allocation, so it is the
    // author's. A WHILE's two regions have their own arguments, bound to the same header phis.
    std::vector<Value*> iterArgs;
};

struct Op
{
    OpKind kind;
    std::vector<Value*> operands;
    Value* result = nullptr;
    std::vector<Value*>
        results; // FOR with iter_args: the carried values after the last iteration; IF: its results
    std::vector<std::unique_ptr<Region>> regions;
    int64_t intAttr = 0; // dim, index, count, pred, const int
    double floatAttr = 0.0;
    std::string strAttr; // intrinsic name
    std::string strAttr2; // INLINE_ASM constraints
    MemAttrs mem; // memory-model attributes (atomics, fences, atomic loads/stores, metadata)
    // Alias-scope metadata (jitkc.alias): indices into Kernel::aliasScopes for !alias.scope / !noalias
    // on a load, store, atomic or intrinsic call.
    std::vector<uint32_t> aliasScopes, noalias;
    uint32_t align = 0; // load/store alignment in bytes (0 = natural)
    // An integer Load's value range (LLVM !range), inclusive: p:load(i, T, {range = {lo, hi}})
    // (facts on device-side table loads).
    bool hasRange = false;
    int64_t rangeLo = 0, rangeHi = 0;
    // Integer DIV/REM/SHR/CMP: unsigned semantics (udiv/urem/lshr/icmp u*). Default is signed.
    bool isUnsigned = false;
    // LLVM fast-math flags (LLVMFastMathFlags bits: 1 reassoc, 2 nnan, 4 ninf, 8 nsz, 16 arcp,
    // 32 contract, 64 afn) on the float instruction this op emits: the builder's (DEFAULT_FMF unless
    // jitkc.fast_math sets them).
    uint8_t fmf = 0;
    // LLVM instruction flags, set by jitkc.ir_flags: 1 nsw, 2 nuw (integer add/sub/mul/shl), 4 inbounds
    // (the GEP of p:at / p[i] / loads and stores through it): optimizer facts, poison when violated;
    // 8 volatile, 16 !nontemporal (loads and stores); 32 the default nsw (IRF_NSW_DEFAULT: C's signed int
    // semantics on i32 / i64 add, sub, mul, neg and a jitkc.for_ step; jitkc.ir_flags("wrap") clears it).
    uint8_t irFlags = 0;
    // FOR: the loop's unroll request (jitkc.for_'s {unroll = ...}), lowered to llvm.loop metadata on the
    // back edge: UNROLL_DEFAULT (LLVM decides), 1 llvm.loop.unroll.disable, n >= 2 llvm.loop.unroll.count n,
    // UNROLL_FULL llvm.loop.unroll.full.
    int32_t unroll = 0;
    std::string loc; // source location that built it ("kernel.jitkc:42"); empty if unknown
};
inline constexpr int32_t UNROLL_DEFAULT = 0;
inline constexpr int32_t UNROLL_FULL = -1;
// The largest count jitkc.for_'s unroll option takes (a larger factor is a jkl loop's job).
inline constexpr int32_t UNROLL_MAX_COUNT = 1024;

struct ParamAttrs
{
    bool noalias = false;
    bool readonly = false;
    bool writeonly = false;
    uint32_t align = 0;
    // Facts from the descriptor (integer scalar params), lowered only under jitkc.param_facts("assume"):
    // a `range` attribute for the bounds and llvm.assume for a multiple. The host checks them before a
    // launch (jitkcArtifactCheckArgs); a launch that skips the check and violates one is undefined.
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
    Region body; // ends with a FUNC_RET
};

struct Kernel
{
    std::string name;
    std::vector<std::string> aliasDomains; // names (may be empty)
    std::vector<AliasScope> aliasScopes;
    std::vector<Param> params;
    Region body;
    std::array<uint32_t, 3> workgroupSize = {1, 1, 1};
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
    // Interned constants (CONST_INT / CONST_FLOAT ops), one per distinct (type, value), in first-use order.
    // They belong to no region: a constant is visible in every region and device function (Value::scope
    // nullptr, Value::func FUNC_GLOBAL), the way LLVM constants are. The emitter builds them first.
    std::vector<Op*> consts;
    // LDS arrays without an explicit name are named by allocation order: __jitkc_lds_0, _1, and so
    // on. The name reaches the code object (LLVM lays out LDS by alignment, size, then name), so it must
    // not depend on where in the program the array was allocated.
    uint32_t ldsAuto = 0;
    uint32_t nextSyncId = 1; // jitkc.schedule regions: one sched_group_barrier sync id each, from 1
    std::vector<std::unique_ptr<Value>> values;
    std::vector<std::unique_ptr<Op>> ops;
};

// LLVMFastMathFlags' contract bit.
inline constexpr uint8_t FMF_CONTRACT = 32;
// The fast-math flags every float op gets unless a jitkc.fast_math scope says otherwise: contract, as
// clang's HIP default (-ffp-contract=fast-honor-pragmas), so a multiply feeding an add may become one
// fused multiply-add. jitkc.fast_math("nocontract", fn) keeps every rounding separate.
inline constexpr uint8_t DEFAULT_FMF = FMF_CONTRACT;

// Op::irFlags bit for the default no-signed-wrap promise. i32 and i64 (scalar or vector) add, sub, mul and
// neg, and a jitkc.for_ induction step, get LLVM nsw, as clang gives C's signed int and long: an overflow is
// poison, and LLVM may move constants and uniform terms out of a sign-extended index (immediate offsets,
// ds_read2 / ds_write2 pairing). Not on shl (clang never puts nsw there: 1 << 31 is a mask) and not on i8 / i16
// (C computes those in int and truncates, which wraps). jitkc.ir_flags("wrap", fn) clears it for fn's ops
// (hashes, RNG, bit patterns of floats, magic-number division, biased constants); jitkc.ir_flags("nuw", fn)
// also clears it (unsigned arithmetic: the sum may pass the signed maximum, never the unsigned one).
inline constexpr uint8_t IRF_NSW_DEFAULT = 32;
// The flags every op gets unless a jitkc.ir_flags scope says otherwise.
inline constexpr uint8_t DEFAULT_IR_FLAGS = IRF_NSW_DEFAULT;

// Records the first error and turns every later call into a no-op returning a poison value,
// so a front end can check status once at the end.
class Builder
{
public:
    explicit Builder(Kernel& k);

    bool ok() const
    {
        return _error.empty();
    }
    const std::string& error() const
    {
        return _error;
    }
    void fail(const std::string& msg);

    Value* param(const std::string& name, Type t, ParamAttrs attrs = {});
    // A by-value struct param of scalar fields; returns one value per field, in order.
    std::vector<Value*> structParam(const std::string& name,
                                    const std::vector<std::pair<std::string, Type>>& fields);
    Value* constInt(Type t, int64_t v);
    Value* constFloat(Type t, double v);
    // isUnsigned selects unsigned integer semantics for DIV, REM, SHR (rejected on floats and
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
        _aliasScopes = std::move(scopes);
        _noalias = std::move(noalias);
    }
    const std::vector<uint32_t>& aliasScopes() const
    {
        return _aliasScopes;
    }
    const std::vector<uint32_t>& noaliasScopes() const
    {
        return _noalias;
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
    // Memory model. atomicRmw: the old value. atomicCas: {old value, i1 success}. A LOAD/STORE with
    // m.ordering != NOT_ATOMIC is an atomic load/store (a scalar of 8-64 bits, natural alignment).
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
    // functions): where it is called only decides when the jkl code runs, never the array's identity.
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
    // loop's results (no values when the body ends in a break or continue). Arity and type mismatches are
    // diagnostics naming the loop's source line. unroll: Op::unroll (UNROLL_DEFAULT, UNROLL_FULL, or a count
    // 1..UNROLL_MAX_COUNT, 1 = never unroll).
    Value* beginFor(Value* lo,
                    Value* hi,
                    Value* step,
                    const std::vector<Value*>& inits = {},
                    std::vector<Value*>* carried = nullptr,
                    int32_t unroll = UNROLL_DEFAULT);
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
    // The function being built (FUNC_KERNEL in the kernel body).
    int32_t currentFunc() const
    {
        return _funcStack.empty() ? FUNC_KERNEL : _funcStack.back();
    }
    // True while straight-line code is being built in the current region since `mark` (ops in the
    // region at that time): no op with a nested region was added (jitkc.schedule's check).
    size_t regionMark() const
    {
        return _stack.back()->ops.size();
    }
    bool straightLineSince(size_t mark) const;
    void beginIf(Value* cond);
    void beginElse();
    void endIf();
    // An if with results (scf.if, the counterpart of iter_args), closing the else body: thenYields are
    // values the then body built (or outer values), elseYields the else body's; equal in count and types.
    // A body that ends in a break or continue gives no values; the other body's then give the results.
    // Returns one result per pair, each an if.end phi, created in this order. Mismatches are diagnostics
    // (no location: the front end adds the if's line and the bodies' lines).
    std::vector<Value*> endIf(const std::vector<Value*>& thenYields,
                              const std::vector<Value*>& elseYields);
    void ret();
    // A while loop (scf.while style, test at the top). beginWhile opens the condition region and returns its
    // carried values (one per init, same types); beginWhileBody(cond) closes it with the i1 `cond` and opens
    // the body, returning the body's carried values; endWhile(yields) closes the body with the next values
    // (none when the loop carries none, or when the body ends in a break or continue) and returns the
    // loop's results.
    std::vector<Value*> beginWhile(const std::vector<Value*>& inits);
    std::vector<Value*> beginWhileBody(Value* cond);
    std::vector<Value*> endWhile(const std::vector<Value*>& yields);
    // Early exits from the innermost enclosing for or while body, also from inside if bodies in it.
    // loopExitTypes: the types a break or continue there passes (the loop's carried values), or a diagnostic
    // when there is no such loop (outside a loop, in a device function without a loop of its own, in a
    // repeat body or a while condition). loopExit(BREAK or CONTINUE, values) ends the current region: any
    // op built after it in the same region is a diagnostic.
    bool loopExitTypes(OpKind k, std::vector<Type>* types);
    void loopExit(OpKind k, const std::vector<Value*>& values);
    // True when the current region ends in a break or continue (its body returns nothing).
    bool terminated() const;
    // The break or continue that ends the current region (terminated()), else nullptr.
    const Op* terminator() const;

    void setWorkgroupSize(uint32_t x, uint32_t y, uint32_t z);
    // Called for every new op and value to stamp its source location (e.g. the jkl front end
    // returns the kernel file line that is executing). Diagnostics quote it.
    void setLocationProvider(std::function<std::string()> f)
    {
        _loc = std::move(f);
    }
    // Fast-math flags given to every op built from now on (0 = none).
    void setFastMath(uint8_t f)
    {
        _fmf = f;
    }
    uint8_t fastMath() const
    {
        return _fmf;
    }
    // jitkc.ir_flags: flags given to every op built from now on (DEFAULT_IR_FLAGS outside any scope).
    void setIrFlags(uint8_t f)
    {
        _irFlags = f;
    }
    uint8_t irFlags() const
    {
        return _irFlags;
    }
    Kernel& kernel()
    {
        return _k;
    }

private:
    Value* newValue(Type t, const std::string& hint = {});
    // inRegion false: the op is owned by the kernel but placed in no region (interned constants).
    Op* newOp(OpKind k, bool inRegion = true);
    // Interned constants by (type, value bits): jitkc.const(T, v) twice gives one value.
    Value* internConst(OpKind k, Type t, int64_t bits, double fv);
    std::unordered_map<std::string, Value*> _consts;
    uint8_t _fmf = DEFAULT_FMF;
    uint8_t _irFlags = DEFAULT_IR_FLAGS;
    std::vector<uint32_t> _aliasScopes, _noalias;
    bool check(Value* v, const char* what);
    bool alignOk(uint32_t align, const char* what);
    Value* poison(Type t);

    Kernel& _k;
    std::vector<Region*> _stack;
    std::vector<OpKind> _openKinds;
    std::vector<Op*> _forOps; // the open FOR ops, innermost last
    std::vector<Op*> _whileOps; // the open WHILE ops, innermost last
    std::vector<Op*> _ifOps; // the open IF ops, innermost last
    std::vector<int32_t> _funcStack; // device functions being built, innermost last
    std::string _error;
    std::function<std::string()> _loc;
};

// The BIR text. With `locations`, op lines also carry their source locations and float constants their exact
// bits (jitkc bir --locations; the front-end identity gate compares it).
std::string print(const Kernel& k, bool locations = false);
// Checks types, operand scoping (a value may only be used inside the region that defined it or
// a nested region) and structural invariants. Returns an empty string when valid.
std::string verify(const Kernel& k);

} // namespace jitkc::ir
