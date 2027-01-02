// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// The kernel descriptor: the single source of truth for a kernel's params, knobs (with domains),
// constraints, applicability and launch geometry. The kernel file's code section uses these
// names and never redeclares them.
#pragma once

#include "desc/expr.h"
#include "ir/ir.h"

#include <array>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace jitkc::desc
{

struct Knob
{
    enum class Kind
    {
        INT,
        ENUM,
        BOOL
    } kind
        = Kind::INT;
    enum class Role
    {
        TUNING,
        SEMANTIC,
        BUCKET
    } role
        = Role::TUNING;
    std::string name;
    std::vector<Val> values; // explicit domain (enum values, or listed ints)
    std::optional<int64_t> lo, hi; // int range domain (inclusive)
    int64_t step = 1;
    bool pow2 = false;
    std::optional<Val> def;
    std::string doc;

    // Empty string if v is in the domain, else the reason it is not.
    std::string checkValue(const Val& v) const;
    // Enumerates the domain (bounded by maxCount); empty if unbounded.
    std::vector<Val> enumerate(size_t maxCount = 4096) const;
};

struct ParamFieldDecl
{
    std::string name; // visible in kernel code and expressions like a scalar param
    std::string typeTemplate; // a scalar type; may reference knobs
    std::string doc;
};

// How a pointer param addresses its tensor: extents and element strides per axis, as expressions
// over params, knobs, lets and target facts. The axes follow the bound operation's logical order
// (a channels-last conv input is [N, C, H, W] with strides [H*W*C, 1, W*C, C]); empty strides mean
// packed row-major over the dims.
struct TensorDecl
{
    std::vector<Expr> dims;
    std::vector<Expr> strides;
};

// A named value: an expression over params, knobs, target facts and other lets, usable by every
// descriptor expression (launch, applicability, constraints, facts, tensors). Visible to the kernel
// code only when marked for the kernel (kernelType).
struct LetDecl
{
    std::string name;
    Expr expr;
    // "i32" / "i64": also a kernel argument of that type, the host's value of expr at argument packing,
    // read in kernel code with jitkc.let("name"). Empty: host only.
    std::string kernelType;
};

// The operation the kernel computes and how its runtime names follow from the operation's roles:
// each bind entry gives a param, struct field or knob as an expression over role names (and knobs
// and target facts). A pointer param binds to a tensor role: its bare name, or an expression giving
// the role's name as a string (write_lse != 0 ? "lse" : "o"). A param absent from bind takes the
// role of its own name. require: conditions over roles the kernel needs that no bound name
// expresses (a 2-D kernel's "G == 1").
struct OpBinding
{
    std::string name;
    std::vector<std::pair<std::string, Expr>> bind;
    std::vector<Expr> require;
    std::string doc;
};

struct ParamDecl
{
    std::string name;
    std::string
        typeTemplate; // may reference knobs as ${knob}, e.g. "ptr<${dtype},global>"; "struct" with fields
    ir::ParamAttrs attrs;
    std::vector<Expr> facts; // assumptions about runtime values, checked by the host at launch
    std::string doc;
    // By-value struct param: one kernarg holding these scalar fields in C layout (natural
    // alignment). Callers and expressions use the field names; the param name labels the slot.
    std::vector<ParamFieldDecl> fields;
    bool isStruct() const
    {
        return !fields.empty();
    }
    // A launch value that is not a kernel argument (e.g. a batch size used only by the
    // grid): usable in launch/applicability/facts expressions and set through jitkcArgs_t like a
    // param, but absent from the kernel signature and invisible to the kernel code.
    bool hostOnly = false;
    // Pointer params only: how the param addresses its tensor ("tensor").
    std::optional<TensorDecl> tensor;
};

struct Launch
{
    std::array<Expr, 3> workgroup; // knob-only expressions; baked into the kernel
    std::array<Expr, 3> grid; // in workgroups; may use params and knobs
    std::optional<Expr> dynamicLds;
};

struct Descriptor
{
    std::string schema;
    std::string name;
    std::string kernelFile;
    std::string entry; // kernel symbol
    std::vector<ParamDecl> params;
    std::vector<Knob> knobs;
    std::vector<Expr> constraints; // knob/target-only; checked before compile
    std::vector<Expr> applicability; // may use params; checked per problem
    Launch launch;
    std::string sourceText; // the descriptor JSON as loaded (hashed for cache keys)
    // "module_paths": extra jitkc.import roots for non-std modules, relative to the descriptor's
    // directory (resolved when the descriptor is loaded from a file).
    std::vector<std::string> modulePaths;
    // "std": "1": the jitkc-std major the kernel is written against. Another major fails
    // closed; absent = the compiler's current major, with a warning when the kernel imports std.
    std::string stdPin;
    // "let": named values, ordered so that each one follows the lets it reads.
    std::vector<LetDecl> lets;
    // "op": the operation the kernel computes.
    std::optional<OpBinding> op;

    const Knob* knob(const std::string& name) const;
    const LetDecl* let(const std::string& name) const;
    // True if n names a param (any kind) or a struct param's field.
    bool isRuntimeName(const std::string& n) const;
    // The names e reads, with each let replaced (transitively) by the names its definition reads.
    std::vector<std::string> baseNames(const Expr& e) const;
    // base, extended with the lets: a let is evaluated on demand in terms of the same environment
    // (once). The environment reads the descriptor's lets in place: it must not outlive it. memo
    // false, for a base whose values change between reads (the knob-space walk binds its axes in
    // place): a let is evaluated on every read.
    Expr::Env withLets(Expr::Env base, bool memo = true) const;
};

// Expr::parse with a process-wide cache by text: artifacts carry their expressions (grid, lets, facts)
// as text, and launches evaluate them on every call, so each text is parsed once. Thread-safe; null
// with err on a parse error.
std::shared_ptr<const Expr> parseCached(const std::string& text, std::string& err);

// base, extended with lets given as (name, expression text) pairs, as artifact metadata carries
// them. A let that fails to evaluate (a name it reads is missing) is reported as unknown.
// Lets parsed once (an artifact's, at load), and the environment over them.
using ParsedLets = std::vector<std::pair<std::string, std::shared_ptr<const Expr>>>;
std::shared_ptr<const ParsedLets> parseLetTexts(
    const std::shared_ptr<const std::vector<std::pair<std::string, std::string>>>& lets);
Expr::Env withParsedLets(Expr::Env base, const std::shared_ptr<const ParsedLets>& lets);

Expr::Env withLetTexts(
    Expr::Env base,
    const std::shared_ptr<const std::vector<std::pair<std::string, std::string>>>& lets);

// True when `path` names a place inside the directory it is relative to, on every platform: not empty, no
// root ('/' or '\' first), no drive ("C:"), no '..' component ('/' and '\' both separate components).
bool isContainedRelativePath(const std::string& path);

// Parses descriptor JSON. Returns empty string on success.
std::string parseDescriptor(const std::string& text, Descriptor& d);

// Knob assignment: every knob gets a value (defaults filled in).
using KnobValues = std::map<std::string, Val>;

// Fills defaults; validates domains and constraints for a target. Returns empty on success.
std::string resolveKnobs(const Descriptor& d,
                         const KnobValues& given,
                         const std::string& target,
                         KnobValues& out);

// Hardware facts for one supported target, from an explicit table (never guessed from the name).
struct TargetInfo
{
    const char* name; // processor ("gfx1151") or generic target ("gfx11-generic")
    int waveSize; // default wavefront size the compiler uses
    int64_t ldsBytes; // LDS bytes one workgroup may allocate
    bool hasWmma;
    bool hasMfma;
    bool isRdna;
    bool isCdna;
    int64_t gfxMajor; // ISA generation: 9 (gfx9xx), 10, 11, 12 (gfx1250 too)
    // DWORD3 (flags word) of a raw buffer resource for llvm.amdgcn.make.buffer.rsrc: the
    // format / out-of-bounds-select encoding differs between gfx9 and gfx10+.
    int64_t bufferRsrcWord3;
    const char* wmmaLayout; // "gfx11", "gfx12", "gfx1250", or "" without WMMA
    // Oldest LLVM major that knows the processor and compiles jitkc kernels for it (every
    // table target on 20, gfx1250 from 22). A code generator older than this refuses the target up front
    // instead of failing in instruction selection.
    int minLlvm;
    // Register file (occupancy as a descriptor constraint): waves per SIMD at v registers per lane are
    // min(maxWaves, vgprFile / align_up(v, vgprGranule)), v counting AGPRs where agpr is "unified".
    int64_t vgprFile;
    int64_t vgprGranule;
    int64_t maxWaves;
    const char* agpr; // "none", "separate" (gfx908: its own file of vgprFile), "unified"
    int64_t sgprFullOccupancy; // the largest .sgpr_count that keeps maxWaves
    // LLVM's packed-fp32-ops subtarget feature: v_pk_fma_f32 / v_pk_mul_f32 / v_pk_add_f32 on 64-bit register
    // pairs, two f32 lanes an instruction (an llvm.fma.v2f32 selects to one v_pk_fma_f32). Checked against LLVM
    // on every table target (tests/unit/check_target_packed_fp32.py).
    bool packedFp32 = false;
};

// The table entry for a target, or nullptr when jitkc does not know it. A ":feature"
// suffix ("gfx90a:xnack-") is ignored for the lookup.
const TargetInfo* findTarget(const std::string& target);
// "unknown target 'X' (known: gfx90a, ...)": the diagnostic for a target missing from the table.
std::string unknownTargetError(const std::string& target);
// Target feature suffixes ("gfx942:sramecc+:xnack-"): only xnack/sramecc with +/-, only on targets
// that have them, in LLVM's canonical order. Returns "" if valid, else the diagnostic. On success
// llvmFeatures gets the TargetMachine feature string ("+sramecc,-xnack") and the bare processor.
std::string parseTargetFeatures(const std::string& target,
                                std::string* processor = nullptr,
                                std::string* llvmFeatures = nullptr);

// Target facts usable from expressions as target.<name>: name, wave_size, lds_bytes, has_wmma,
// has_mfma, is_rdna, is_cdna, gfx_major, buffer_rsrc_word3, wmma_layout, has_packed_fp32 (and the register file). Unknown targets and unknown
// fact names give nullopt.
std::optional<Val> targetFact(const std::string& target, const std::string& name);

// Expands ${knob} in a param type template.
std::string expandTemplate(const std::string& tmpl, const KnobValues& knobs, std::string& err);

// Canonical JSON of knob values (sorted keys) for cache keys and metadata.
std::string knobsJson(const KnobValues& k);

// Kernel file: "key: value" header lines, then "code:" followed by the code block.
struct KernelFile
{
    std::map<std::string, std::string> header;
    std::string code;
    int codeFirstLine = 0; // 1-based line of the first code line (for diagnostics)
};
std::string parseKernelFile(const std::string& text, KernelFile& out);

} // namespace jitkc::desc
