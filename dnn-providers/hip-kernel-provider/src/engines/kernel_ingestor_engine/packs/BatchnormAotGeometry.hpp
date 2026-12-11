// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

/// @file BatchnormAotGeometry.hpp
/// The launch plan of the shape-generic AOT batchnorm engines (hipkernel:Gfx950BatchnormInferAot,
/// hipkernel:Gfx950BatchnormFwdTrainAot, hipkernel:Gfx950BatchnormBwdAot): a header-only,
/// hipDNN-free port of rocke/library/builders/common/batchnorm.py (batchnorm_aot_plan) and of
/// the parts of rocKE's batchnorm dispatcher and kernel modules it calls (candidate admission,
/// split / NHWC / read-once plan enumeration, the plan choice, launch grids and workspace
/// sizes). One instance is one compiled rocKE kernel; a problem is what a hipDNN batchnorm node
/// gives the engine. The plan of an instance on a problem is its launches (kernel, grid, block,
/// kernel arguments in ABI order), its workspace regions and the regions zeroed first. The
/// native pack runs it; the tests compare it with the adapter's by
/// planDigest() (golden vectors written by IngestorGenerator's make_bn_aot_test_vectors.py).
namespace hip_kernel_provider::kernel_ingestor_engine::batchnorm_aot
{

/// One architecture's packaged batchnorm engines.
struct Target
{
    std::string_view arch;
    int64_t waveSize;
    /// The co-resident CTA capacity a read-once kernel is matched with before it is loaded
    /// (the adapter's DEFAULT_RO_RESIDENT_CTAS); the dispatch plans with the loaded kernel's
    /// own occupancy.
    int64_t nominalResidentCtas;
};

inline constexpr Target GFX950{"gfx950", 64, 2048};

/// Geometries one split, NHWC or read-once kernel is offered with: its GEOM_RANKS best
/// admissible plans (the adapter's GEOM_RANKS); rank 0 is the plan the kernel always ran.
inline constexpr int64_t GEOM_RANKS = 3;

enum class Op
{
    INFER,
    FWD_TRAIN,
    BWD,
};

enum class Layout
{
    NCHW,
    NHWC,
};

enum class Dtype
{
    FP16,
    BF16,
    FP32,
};

/// The Y (infer, fwd_train) or dY (bwd) stream: the dtype of X, or f32 beside a 16-bit X.
enum class OutDtype
{
    SAME,
    FP32,
};

/// Inference statistic form: variance + epsilon (BatchnormInferenceAttributesVarianceExt) or
/// the inverse standard deviation (BatchnormInferenceAttributes).
enum class StatForm
{
    VAR_EPS,
    INV_VAR,
};

enum class Family
{
    DYN,
    FLAT,
    SPLIT,
    NHWC,
    MCW,
    RO,
    BWD,
};

enum class Mode
{
    INFER,
    TRAIN,
    BWD,
};

enum class Role
{
    MAIN,
    INFER,
    FUSED,
    REDUCE,
    APPLY,
};

inline constexpr std::array<std::string_view, 3> DTYPE_NAMES{"fp16", "bf16", "fp32"};
inline constexpr std::array<std::string_view, 2> OUT_NAMES{"same", "fp32"};
inline constexpr std::array<std::string_view, 7> FAMILY_NAMES{
    "dyn", "flat", "split", "nhwc", "mcw", "ro", "bwd"};
inline constexpr std::array<std::string_view, 3> MODE_NAMES{"infer", "train", "bwd"};
inline constexpr std::array<std::string_view, 5> ROLE_NAMES{
    "main", "infer", "fused", "reduce", "apply"};

template <typename Enum, size_t Count>
std::optional<Enum> enumOf(const std::array<std::string_view, Count>& names, std::string_view text)
{
    for(size_t i = 0; i < Count; ++i)
    {
        if(names[i] == text)
        {
            return static_cast<Enum>(i);
        }
    }
    return std::nullopt;
}

template <typename Enum, size_t Count>
std::string_view nameOf(const std::array<std::string_view, Count>& names, Enum value)
{
    return names[static_cast<size_t>(value)];
}

/// The KMD fields of one catalog instance (BatchnormAotSpec), decoded. A geometry field its
/// family does not use holds 0.
struct Instance
{
    Dtype dtype = Dtype::FP16;
    Family family = Family::DYN;
    Mode mode = Mode::INFER;
    Role role = Role::MAIN;
    int64_t helper = 0;
    OutDtype outDtype = OutDtype::SAME;
    int64_t waveSize = 0;
    int64_t blockSize = 0;
    int64_t vec = 0;
    int64_t channelsPerBlock = 0;
    int64_t nGroups = 0;
    int64_t fastReduce = 0;
    int64_t unroll = 0;
    int64_t aligned = 0;
    int64_t tx = 0;
    int64_t regs = 0;
    int64_t waves = 0;
    int64_t cpw = 0;
    int64_t npw = 0;
    int64_t slots = 0;
    /// Which of the kernel's best geometries the instance runs (the adapter's geom_rank): 0 is
    /// the plan a kernel always ran. Only a split, NHWC (not fused) or read-once primary has
    /// more than one; helpers are rank 0. The compiled code is the same at every rank.
    int64_t geomRank = 0;
    /// Backward and one-block training families: the register-cached single-pass kernel (each
    /// thread holds this many vector chunks of the CTA's channel; 0 = the loop kernel), and
    /// (backward) the fused kernel that computes the channel's statistics itself (no saved
    /// statistics, one launch). `ragged`: with regChunks, an H*W that is not a multiple of vec
    /// is served too (end-aligned last chunk of a row).
    int64_t regChunks = 0;
    int64_t recomputeStats = 0;
    int64_t ragged = 0;

    /// Every field: what tells two catalog instances of one pack apart (the adapter's spec
    /// less instance_id, which is a digest of the same fields, and the geometry rank).
    auto key() const
    {
        return std::make_tuple(dtype,
                               family,
                               mode,
                               role,
                               helper,
                               outDtype,
                               waveSize,
                               blockSize,
                               vec,
                               channelsPerBlock,
                               nGroups,
                               fastReduce,
                               unroll,
                               aligned,
                               tx,
                               regs,
                               waves,
                               cpw,
                               npw,
                               slots,
                               geomRank,
                               regChunks,
                               recomputeStats,
                               ragged);
    }

    bool operator==(const Instance& other) const
    {
        return key() == other.key();
    }
    bool operator<(const Instance& other) const
    {
        return key() < other.key();
    }
};

/// The geometry fields, in KMD order (the adapter's GEOMETRY_FIELDS).
inline constexpr std::array<std::string_view, 17> GEOMETRY_FIELDS{"block_size",
                                                                  "vec",
                                                                  "channels_per_block",
                                                                  "n_groups",
                                                                  "fast_reduce",
                                                                  "unroll",
                                                                  "aligned",
                                                                  "tx",
                                                                  "regs",
                                                                  "waves",
                                                                  "cpw",
                                                                  "npw",
                                                                  "slots",
                                                                  "geom_rank",
                                                                  "reg_chunks",
                                                                  "recompute_stats",
                                                                  "ragged"};

inline int64_t* geometryField(Instance& instance, size_t index)
{
    std::array<int64_t*, 17> fields{&instance.blockSize,
                                    &instance.vec,
                                    &instance.channelsPerBlock,
                                    &instance.nGroups,
                                    &instance.fastReduce,
                                    &instance.unroll,
                                    &instance.aligned,
                                    &instance.tx,
                                    &instance.regs,
                                    &instance.waves,
                                    &instance.cpw,
                                    &instance.npw,
                                    &instance.slots,
                                    &instance.geomRank,
                                    &instance.regChunks,
                                    &instance.recomputeStats,
                                    &instance.ragged};
    return fields[index];
}

inline int64_t geometryValue(const Instance& instance, size_t index)
{
    return *geometryField(const_cast<Instance&>(instance), index);
}

/// The instance a kernel's metadata describes, read through @p fields (an object with
/// `std::optional<int64_t> intField(std::string_view)` and
/// `const std::string* stringField(std::string_view)`), or nullopt when a KMD field is missing
/// or holds a value outside the adapter's vocabulary. Layout is checked against the family
/// (channel-last for nhwc, channel-first otherwise) and not kept.
template <typename Fields>
std::optional<Instance> parseInstance(const Fields& fields)
{
    const auto* dtype = fields.stringField("dtype");
    const auto* family = fields.stringField("kernel_family");
    const auto* mode = fields.stringField("mode");
    const auto* role = fields.stringField("role");
    const auto* layout = fields.stringField("layout");
    const auto* out = fields.stringField("out_dtype");
    const auto helper = fields.intField("helper");
    const auto wave = fields.intField("wave_size");
    if(dtype == nullptr || family == nullptr || mode == nullptr || role == nullptr
       || layout == nullptr || out == nullptr || !helper || !wave)
    {
        return std::nullopt;
    }
    const auto dtypeValue = enumOf<Dtype>(DTYPE_NAMES, *dtype);
    const auto familyValue = enumOf<Family>(FAMILY_NAMES, *family);
    const auto modeValue = enumOf<Mode>(MODE_NAMES, *mode);
    const auto roleValue = enumOf<Role>(ROLE_NAMES, *role);
    const auto outValue = enumOf<OutDtype>(OUT_NAMES, *out);
    if(!dtypeValue || !familyValue || !modeValue || !roleValue || !outValue)
    {
        return std::nullopt;
    }
    if(*layout != (*familyValue == Family::NHWC ? "NHWC" : "NCHW"))
    {
        return std::nullopt;
    }
    Instance instance;
    instance.dtype = *dtypeValue;
    instance.family = *familyValue;
    instance.mode = *modeValue;
    instance.role = *roleValue;
    instance.helper = *helper;
    instance.outDtype = *outValue;
    instance.waveSize = *wave;
    for(size_t i = 0; i < GEOMETRY_FIELDS.size(); ++i)
    {
        const auto value = fields.intField(GEOMETRY_FIELDS[i]);
        if(!value)
        {
            return std::nullopt;
        }
        *geometryField(instance, i) = *value;
    }
    return instance;
}

/// Which geometry fields a family states (the adapter's FAMILY_GEOMETRY), as a mask over
/// GEOMETRY_FIELDS.
inline uint32_t familyGeometryMask(Family family)
{
    constexpr uint32_t BLOCK = 1U << 0U;
    constexpr uint32_t VEC = 1U << 1U;
    constexpr uint32_t CPB = 1U << 2U;
    constexpr uint32_t NG = 1U << 3U;
    constexpr uint32_t FR = 1U << 4U;
    constexpr uint32_t UNROLL = 1U << 5U;
    constexpr uint32_t ALIGNED = 1U << 6U;
    constexpr uint32_t TX = 1U << 7U;
    constexpr uint32_t REGS = 1U << 8U;
    constexpr uint32_t WAVES = 1U << 9U;
    constexpr uint32_t CPW = 1U << 10U;
    constexpr uint32_t NPW = 1U << 11U;
    constexpr uint32_t SLOTS = 1U << 12U;
    constexpr uint32_t RANK = 1U << 13U;
    constexpr uint32_t CHUNKS = 1U << 14U;
    constexpr uint32_t RS = 1U << 15U;
    constexpr uint32_t RAGGED = 1U << 16U;
    switch(family)
    {
    case Family::DYN:
        return BLOCK | VEC | CPB | NG | FR | CHUNKS | RAGGED;
    case Family::BWD:
        return BLOCK | VEC | CPB | NG | FR | CHUNKS | RS | RAGGED;
    case Family::FLAT:
        return BLOCK | VEC | UNROLL | ALIGNED;
    case Family::SPLIT:
        return BLOCK | VEC | FR | RANK;
    case Family::NHWC:
        return BLOCK | TX | VEC | UNROLL | RANK;
    case Family::MCW:
        return WAVES | CPW | NPW | SLOTS | VEC;
    case Family::RO:
    default:
        return BLOCK | VEC | REGS | FR | RANK;
    }
}

using Kind = std::tuple<Family, Mode, Role>;

/// The (kernel_family, mode, role) triples an engine serves problems with (_PRIMARY_KINDS).
inline std::vector<Kind> primaryKinds(Op op)
{
    switch(op)
    {
    case Op::INFER:
        return {{Family::DYN, Mode::INFER, Role::MAIN},
                {Family::FLAT, Mode::INFER, Role::MAIN},
                {Family::NHWC, Mode::INFER, Role::INFER}};
    case Op::FWD_TRAIN:
        return {{Family::DYN, Mode::TRAIN, Role::MAIN},
                {Family::SPLIT, Mode::TRAIN, Role::APPLY},
                {Family::NHWC, Mode::TRAIN, Role::FUSED},
                {Family::NHWC, Mode::TRAIN, Role::APPLY},
                {Family::MCW, Mode::TRAIN, Role::MAIN},
                {Family::RO, Mode::TRAIN, Role::MAIN}};
    case Op::BWD:
    default:
        return {{Family::BWD, Mode::BWD, Role::MAIN},
                {Family::SPLIT, Mode::BWD, Role::APPLY},
                {Family::NHWC, Mode::BWD, Role::FUSED},
                {Family::NHWC, Mode::BWD, Role::APPLY},
                {Family::MCW, Mode::BWD, Role::MAIN},
                {Family::RO, Mode::BWD, Role::MAIN}};
    }
}

/// The kinds an engine only launches from another instance's plan (_HELPER_KINDS): the reduce
/// halves, and (backward) the training kernels of the statistics pre-pass.
inline std::vector<Kind> helperKinds(Op op)
{
    switch(op)
    {
    case Op::INFER:
        return {};
    case Op::FWD_TRAIN:
        return {{Family::SPLIT, Mode::TRAIN, Role::REDUCE},
                {Family::NHWC, Mode::TRAIN, Role::REDUCE}};
    case Op::BWD:
    default:
    {
        std::vector<Kind> kinds{{Family::SPLIT, Mode::BWD, Role::REDUCE},
                                {Family::NHWC, Mode::BWD, Role::REDUCE}};
        for(const auto& kind : primaryKinds(Op::FWD_TRAIN))
        {
            kinds.push_back(kind);
        }
        kinds.emplace_back(Family::SPLIT, Mode::TRAIN, Role::REDUCE);
        kinds.emplace_back(Family::NHWC, Mode::TRAIN, Role::REDUCE);
        return kinds;
    }
    }
}

/// Why @p instance is not a packaged instance of engine @p op on @p target, else "". The
/// adapter's supports_batchnorm_aot without its last two checks: rocKE's own spec validators
/// (every catalog instance passed them when it was packaged) and the instance_id digest (the
/// descriptor carries it, so it is not derived again). Every field the plan divides by is
/// checked positive, as rocKE's validators require.
inline std::string instanceError(const Instance& instance, Op op, const Target& target)
{
    if(instance.outDtype == OutDtype::FP32 && instance.dtype == Dtype::FP32)
    {
        return "out_dtype fp32 is the upcast of a 16-bit X: same is fp32";
    }
    if(instance.waveSize != target.waveSize)
    {
        return "wave_size must be " + std::to_string(target.waveSize);
    }
    const auto mask = familyGeometryMask(instance.family);
    for(size_t i = 0; i < GEOMETRY_FIELDS.size(); ++i)
    {
        if(((mask >> i) & 1U) == 0U && geometryValue(instance, i) != 0)
        {
            return std::string(nameOf(FAMILY_NAMES, instance.family)) + " kernels do not take "
                   + std::string(GEOMETRY_FIELDS[i]);
        }
    }
    if((instance.fastReduce != 0 && instance.fastReduce != 1)
       || (instance.aligned != 0 && instance.aligned != 1))
    {
        return "fast_reduce and aligned are 0 or 1";
    }
    if((instance.recomputeStats != 0 && instance.recomputeStats != 1)
       || (instance.ragged != 0 && instance.ragged != 1) || instance.regChunks < 0)
    {
        return "recompute_stats and ragged are 0 or 1 and reg_chunks is not negative";
    }
    if(instance.ragged != 0 && instance.regChunks == 0)
    {
        return "ragged applies to the register-cached kernels only";
    }
    if(instance.regChunks != 0 && instance.family == Family::DYN
       && (instance.mode != Mode::TRAIN || instance.channelsPerBlock != 1 || instance.nGroups != 1))
    {
        return "a register-cached one-block kernel is the training kernel, one channel per CTA, "
               "one group";
    }
    if(instance.geomRank < 0 || instance.geomRank >= GEOM_RANKS)
    {
        return "geom_rank is outside the geometry ranks";
    }
    if(instance.geomRank != 0
       && (instance.helper != 0
           || (instance.family != Family::SPLIT && instance.family != Family::NHWC
               && instance.family != Family::RO)
           || instance.role == Role::FUSED))
    {
        return "only a primary split, NHWC (not fused) or read-once kernel has a geometry rank";
    }
    if(instance.outDtype == OutDtype::FP32
       && (instance.family == Family::SPLIT || instance.family == Family::NHWC)
       && instance.mode == Mode::TRAIN && instance.role == Role::REDUCE)
    {
        return "a forward statistics-reduce kernel reads no Y: out_dtype is same";
    }
    const Kind kind{instance.family, instance.mode, instance.role};
    const auto primaries = primaryKinds(op);
    const auto helpers = helperKinds(op);
    const bool primary = std::find(primaries.begin(), primaries.end(), kind) != primaries.end();
    const bool helperKind = std::find(helpers.begin(), helpers.end(), kind) != helpers.end();
    if(!primary && !helperKind)
    {
        return "the engine has no such kernel kind";
    }
    if((instance.helper != 0) != !primary || (instance.helper != 0 && instance.helper != 1))
    {
        return "helper must be 1 exactly for the kernels the engine only launches";
    }
    // The divisors of the plan arithmetic.
    const bool positive = [&] {
        switch(instance.family)
        {
        case Family::DYN:
        case Family::BWD:
            return instance.blockSize > 0 && instance.vec > 0 && instance.channelsPerBlock > 0
                   && instance.nGroups > 0;
        case Family::FLAT:
            return instance.blockSize > 0 && instance.vec > 0 && instance.unroll > 0;
        case Family::SPLIT:
            return instance.blockSize > 0 && instance.vec > 0;
        case Family::NHWC:
            return instance.blockSize > 0 && instance.vec > 0 && instance.unroll > 0
                   && instance.tx > 0 && instance.blockSize % instance.tx == 0;
        case Family::MCW:
            return instance.waves > 0 && instance.vec > 0 && instance.npw > 0 && instance.slots > 0
                   && instance.cpw > 0 && instance.waveSize % instance.cpw == 0;
        case Family::RO:
        default:
            return instance.blockSize > 0 && instance.vec > 0 && instance.regs > 0;
        }
    }();
    if(!positive)
    {
        return "a geometry field the launch divides by is not positive";
    }
    return "";
}

/// What a hipDNN batchnorm node gives an engine (BatchnormAotProblem): the X tensor folded to
/// (n, c, h, w) (every leading spatial extent into h, the last into w).
struct Problem
{
    Op op = Op::INFER;
    Layout layout = Layout::NCHW;
    int64_t n = 0;
    int64_t c = 0;
    int64_t h = 0;
    int64_t w = 0;
    Dtype dtype = Dtype::FP16;
    OutDtype outDtype = OutDtype::SAME;
    StatForm statForm = StatForm::VAR_EPS;
    /// fwd_train: the previous / next running statistics (and momentum) are bound.
    bool running = false;
    /// fwd_train: the saved mean / inverse std outputs are requested. bwd: they are inputs
    /// (false: the plan recomputes them first).
    bool saved = true;
};

/// a * b when it stays within int64, else nullopt (both non-negative).
inline std::optional<int64_t> checkedProduct(int64_t a, int64_t b)
{
    if(a < 0 || b < 0 || (a != 0 && b > std::numeric_limits<int64_t>::max() / a))
    {
        return std::nullopt;
    }
    return a * b;
}

/// Flat element indexes of every batchnorm kernel are i32 (i32_index_fits).
inline constexpr int64_t I32_ELEMENT_LIMIT = int64_t{1} << 31;

inline bool i32IndexFits(std::optional<int64_t> extent, int64_t margin = 0)
{
    return extent.has_value() && *extent <= I32_ELEMENT_LIMIT
           && *extent + margin < I32_ELEMENT_LIMIT;
}

inline std::optional<int64_t> elementCount(const Problem& problem)
{
    auto count = checkedProduct(problem.n, problem.c);
    if(count)
    {
        count = checkedProduct(*count, problem.h);
    }
    if(count)
    {
        count = checkedProduct(*count, problem.w);
    }
    return count;
}

/// n*c*h*w in decimal, exact even past int64 (the adapter prints a Python int). Extents are
/// positive here (problemRefusal checks them first).
inline std::string elementCountText(const Problem& problem)
{
    std::vector<uint32_t> digits{0}; // little-endian base 1e9 limbs
    digits[0] = 1;
    for(const int64_t extent : {problem.n, problem.c, problem.h, problem.w})
    {
        uint64_t carry = 0;
        const auto factor = static_cast<unsigned __int128>(static_cast<uint64_t>(extent));
        for(auto& limb : digits)
        {
            const unsigned __int128 cur = static_cast<unsigned __int128>(limb) * factor + carry;
            limb = static_cast<uint32_t>(cur % 1000000000u);
            carry = static_cast<uint64_t>(cur / 1000000000u);
        }
        while(carry != 0)
        {
            digits.push_back(static_cast<uint32_t>(carry % 1000000000u));
            carry /= 1000000000u;
        }
    }
    std::string text = std::to_string(digits.back());
    for(auto it = digits.rbegin() + 1; it != digits.rend(); ++it)
    {
        const std::string limb = std::to_string(*it);
        text += std::string(9 - limb.size(), '0') + limb;
    }
    return text;
}

/// Why no instance serves @p problem (problem_refusal: the engine contract's refusals --
/// element count >= 2**31, training over one value per channel, unsupported dtype
/// combinations), else "". The texts are the adapter's.
inline std::string problemRefusal(const Problem& problem)
{
    if(problem.op != Op::INFER && problem.statForm != StatForm::VAR_EPS)
    {
        return "stat_form applies to inference only";
    }
    if(problem.running && problem.op != Op::FWD_TRAIN)
    {
        return "running statistics belong to forward training";
    }
    const std::array<std::pair<const char*, int64_t>, 4> extents{
        {{"n", problem.n}, {"c", problem.c}, {"h", problem.h}, {"w", problem.w}}};
    for(const auto& [name, value] : extents)
    {
        if(value <= 0)
        {
            return std::string(name) + " must be positive";
        }
    }
    if(problem.outDtype == OutDtype::FP32 && problem.dtype == Dtype::FP32)
    {
        return "out_dtype fp32 is the upcast of a 16-bit X";
    }
    if(!i32IndexFits(elementCount(problem)))
    {
        return "n*c*h*w " + elementCountText(problem) + " > 2**31-1; i32 addressing would wrap";
    }
    if(problem.op == Op::FWD_TRAIN && problem.n * problem.h * problem.w < 2)
    {
        return "training batchnorm needs N * spatial > 1 (one sample per channel has no batch "
               "variance)";
    }
    return "";
}

// ---------------------------------------------------------------------------
// Plan
// ---------------------------------------------------------------------------

/// Kernel argument kinds, in the adapter's ARG_KINDS order (their index enters the digest).
enum class ArgKind : int64_t
{
    BUF = 0, ///< a graph tensor's device pointer, by name (BUFFERS)
    NUL = 1, ///< a null pointer (an absent optional operand)
    WS = 2, ///< a workspace region's device pointer, by region name
    INT = 3, ///< an i32 value
    SCALAR = 4, ///< a graph scalar operand ("eps", "momentum"), as f32
    FLOAT = 5, ///< an f32 literal
};

/// One kernel argument: its ABI name, kind and value (ref for BUF / WS / SCALAR, integer for
/// INT, real for FLOAT).
struct Arg
{
    std::string_view name;
    ArgKind kind = ArgKind::NUL;
    std::string_view ref;
    int64_t integer = 0;
    float real = 0.0F;

    bool isPointer() const
    {
        return kind == ArgKind::BUF || kind == ArgKind::NUL || kind == ArgKind::WS;
    }
};

/// One launch: the instance it runs (the plan's own instance or a helper), that kernel's
/// label (its rocKE kernel name, which is the code object symbol), grid, block and arguments.
struct Step
{
    Instance instance;
    std::string label;
    std::array<int64_t, 3> grid{1, 1, 1};
    int64_t block = 0;
    std::vector<Arg> args;
};

struct Region
{
    std::string_view name;
    int64_t offset = 0;
    int64_t bytes = 0;
};

/// The zero-fills the executor issues (BatchnormAotPlan.memset_spans): (offset, bytes) in launch
/// order; regions of @p memsets that follow each other in the workspace are one fill, so a
/// read-once plan costs one memset launch. Returns nullopt when a memset names no region.
inline std::optional<std::vector<std::pair<int64_t, int64_t>>>
    memsetSpans(const std::vector<Region>& regions, const std::vector<std::string_view>& memsets)
{
    std::vector<std::pair<int64_t, int64_t>> spans;
    for(const auto name : memsets)
    {
        const Region* found = nullptr;
        for(const auto& entry : regions)
        {
            if(entry.name == name)
            {
                found = &entry;
                break;
            }
        }
        if(found == nullptr)
        {
            return std::nullopt;
        }
        if(!spans.empty() && spans.back().first + spans.back().second == found->offset)
        {
            spans.back().second += found->bytes;
        }
        else
        {
            spans.emplace_back(found->offset, found->bytes);
        }
    }
    return spans;
}

/// Everything one instance does for one problem, in order: zero the memset regions, then run
/// the steps on one stream (BatchnormAotPlan).
struct Plan
{
    std::vector<Step> steps;
    std::vector<Region> regions;
    std::vector<std::string_view> memsets;
    /// Statistics (recomputation) launches at the start of steps.
    int64_t statsLaunches = 0;

    int64_t workspaceBytes() const
    {
        int64_t end = 0;
        for(const auto& region : regions)
        {
            end = std::max(end, region.offset + region.bytes);
        }
        return end;
    }

    std::optional<std::vector<std::pair<int64_t, int64_t>>> memsetSpans() const
    {
        return batchnorm_aot::memsetSpans(regions, memsets);
    }
};

inline constexpr uint64_t FNV_OFFSET = 0xCBF29CE484222325ULL;
inline constexpr uint64_t FNV_PRIME = 0x100000001B3ULL;

/// FNV-1a 64 of a name: labels and names enter a digest by hash (_name_code).
inline uint64_t nameCode(std::string_view name)
{
    uint64_t hash = FNV_OFFSET;
    for(const char ch : name)
    {
        hash = (hash ^ static_cast<uint8_t>(ch)) * FNV_PRIME;
    }
    return hash;
}

/// FNV-1a 64 of @p value's 8 little-endian bytes, continuing @p hash.
inline uint64_t foldWord(uint64_t hash, uint64_t value)
{
    for(int byte = 0; byte < 8; ++byte)
    {
        hash = (hash ^ ((value >> (8 * byte)) & 0xFFU)) * FNV_PRIME;
    }
    return hash;
}

inline uint64_t argWord(const Arg& arg)
{
    switch(arg.kind)
    {
    case ArgKind::NUL:
        return 0;
    case ArgKind::BUF:
    case ArgKind::WS:
    case ArgKind::SCALAR:
        return nameCode(arg.ref);
    case ArgKind::INT:
        return static_cast<uint64_t>(arg.integer);
    case ArgKind::FLOAT:
    default:
    {
        uint32_t bits = 0;
        std::memcpy(&bits, &arg.real, sizeof(bits));
        return bits;
    }
    }
}

/// The plan as one word sequence, the adapter's BatchnormAotPlan.serialize().
inline std::vector<uint64_t> serializePlan(const Plan& plan)
{
    std::vector<uint64_t> out{static_cast<uint64_t>(plan.workspaceBytes()),
                              static_cast<uint64_t>(plan.regions.size())};
    for(const auto& region : plan.regions)
    {
        out.push_back(nameCode(region.name));
        out.push_back(static_cast<uint64_t>(region.offset));
        out.push_back(static_cast<uint64_t>(region.bytes));
    }
    out.push_back(plan.memsets.size());
    for(const auto name : plan.memsets)
    {
        out.push_back(nameCode(name));
    }
    out.push_back(static_cast<uint64_t>(plan.statsLaunches));
    out.push_back(plan.steps.size());
    for(const auto& step : plan.steps)
    {
        out.push_back(nameCode(step.label));
        for(const auto g : step.grid)
        {
            out.push_back(static_cast<uint64_t>(g));
        }
        out.push_back(static_cast<uint64_t>(step.block));
        out.push_back(step.args.size());
        for(const auto& arg : step.args)
        {
            out.push_back(nameCode(arg.name));
            out.push_back(static_cast<uint64_t>(arg.kind));
            out.push_back(argWord(arg));
        }
    }
    return out;
}

/// FNV-1a 64 over serializePlan(), each word as 8 little-endian bytes.
inline uint64_t planDigest(const Plan& plan)
{
    uint64_t hash = FNV_OFFSET;
    for(const auto word : serializePlan(plan))
    {
        hash = foldWord(hash, word);
    }
    return hash;
}

/// Bytes the scratch and read-once exchange regions start at a multiple of (the statistics
/// pair of a backward pre-pass is packed: the mean at 0, the inverse std at 4 * C).
inline constexpr int64_t WORKSPACE_ALIGN = 256;
/// MaxSpin argument of a read-once launch.
inline constexpr int64_t RO_MAX_SPIN = 500000;
/// Epsilon of a backward statistics pre-pass (the backward node has no epsilon operand), and
/// the unused epsilon argument of an inference launch given the inverse standard deviation.
inline constexpr double DEFAULT_EPS = 1e-5;

/// Refusal reasons the adapter states too.
inline constexpr std::string_view REASON_HELPER
    = "a helper kernel is launched only by the plan of another instance";
inline constexpr std::string_view REASON_RO_CAPACITY
    = "read-once kernels need the device's co-resident CTA capacity";
inline constexpr std::string_view REASON_NO_STATISTICS_KERNEL
    = "no statistics kernel for this backward instance: its training twin is not a valid kernel";
/// The native pack's own: a helper the plan launches is not in the instance's pack.
inline constexpr std::string_view REASON_GEOM_RANK
    = "the kernel has fewer admissible geometries than the rank";
inline constexpr std::string_view REASON_MISSING_HELPER
    = "a kernel the plan launches is not in the instance's pack";

/// The kernel arguments of a kernel kind, in ABI order (the adapter's ARG_ORDER, which its
/// tests check against the built kernels' parameters).
inline const std::vector<std::string_view>& argOrder(Family family, Mode mode, Role role)
{
    using V = std::vector<std::string_view>;
    static const V s_inferMain{
        "X", "Gamma", "Beta", "Y", "Mean", "VarOrInvVar", "N", "C", "H", "W", "eps", "inv_var"};
    static const V s_trainMain{"X",
                               "Gamma",
                               "Beta",
                               "Y",
                               "RunningMeanIn",
                               "RunningVarIn",
                               "RunningMeanOut",
                               "RunningVarOut",
                               "SavedMean",
                               "SavedInvStd",
                               "N",
                               "C",
                               "H",
                               "W",
                               "eps",
                               "momentum"};
    static const V s_splitTrainReduce{
        "X", "Workspace", "N", "C", "H", "W", "NChunk", "HwChunk", "SplitHw", "SplitN"};
    static const V s_splitTrainApply{"X",
                                     "Workspace",
                                     "Gamma",
                                     "Beta",
                                     "Y",
                                     "RunningMeanIn",
                                     "RunningVarIn",
                                     "RunningMeanOut",
                                     "RunningVarOut",
                                     "SavedMean",
                                     "SavedInvStd",
                                     "N",
                                     "C",
                                     "H",
                                     "W",
                                     "eps",
                                     "momentum",
                                     "NChunk",
                                     "HwChunk",
                                     "SplitHw",
                                     "SplitN"};
    static const V s_nhwcInfer{"X",
                               "Gamma",
                               "Beta",
                               "Y",
                               "Mean",
                               "VarOrInvVar",
                               "N",
                               "C",
                               "H",
                               "W",
                               "eps",
                               "inv_var",
                               "RowsPerCta"};
    static const V s_nhwcTrainReduce{"X", "Workspace", "N", "C", "H", "W", "RowsPerCta"};
    static const V s_nhwcTrainApply{"X",
                                    "Workspace",
                                    "Gamma",
                                    "Beta",
                                    "Y",
                                    "RunningMeanIn",
                                    "RunningVarIn",
                                    "RunningMeanOut",
                                    "RunningVarOut",
                                    "SavedMean",
                                    "SavedInvStd",
                                    "N",
                                    "C",
                                    "H",
                                    "W",
                                    "eps",
                                    "momentum",
                                    "RowsPerCta",
                                    "Splits"};
    static const V s_roTrain{"X",
                             "Gamma",
                             "Beta",
                             "Y",
                             "RunningMeanIn",
                             "RunningVarIn",
                             "RunningMeanOut",
                             "RunningVarOut",
                             "SavedMean",
                             "SavedInvStd",
                             "SyncI",
                             "SyncF",
                             "Err",
                             "N",
                             "C",
                             "H",
                             "W",
                             "eps",
                             "momentum",
                             "NChunk",
                             "HwChunk",
                             "SplitHw",
                             "SplitN",
                             "Grid",
                             "Epoch",
                             "MaxSpin"};
    static const V s_bwdMain{
        "X", "dY", "Scale", "Mean", "InvStd", "dX", "dScale", "dBias", "N", "C", "H", "W"};
    static const V s_splitBwdReduce{"X",
                                    "dY",
                                    "Mean",
                                    "InvStd",
                                    "Workspace",
                                    "N",
                                    "C",
                                    "H",
                                    "W",
                                    "NChunk",
                                    "HwChunk",
                                    "SplitHw",
                                    "SplitN"};
    static const V s_splitBwdApply{"X",
                                   "dY",
                                   "Scale",
                                   "Mean",
                                   "InvStd",
                                   "Workspace",
                                   "dX",
                                   "dScale",
                                   "dBias",
                                   "N",
                                   "C",
                                   "H",
                                   "W",
                                   "NChunk",
                                   "HwChunk",
                                   "SplitHw",
                                   "SplitN"};
    static const V s_nhwcBwdReduce{
        "X", "dY", "Mean", "InvStd", "Workspace", "N", "C", "H", "W", "RowsPerCta"};
    static const V s_nhwcBwdApply{"X",
                                  "dY",
                                  "Scale",
                                  "Mean",
                                  "InvStd",
                                  "Workspace",
                                  "dX",
                                  "dScale",
                                  "dBias",
                                  "N",
                                  "C",
                                  "H",
                                  "W",
                                  "RowsPerCta",
                                  "Splits"};
    static const V s_roBwd{"X",      "dY",    "Scale", "Mean",   "InvStd",  "dX",
                           "dScale", "dBias", "SyncI", "SyncF",  "Err",     "N",
                           "C",      "H",     "W",     "NChunk", "HwChunk", "SplitHw",
                           "SplitN", "Grid",  "Epoch", "MaxSpin"};
    static const V s_none;
    switch(family)
    {
    case Family::DYN:
        return mode == Mode::INFER ? s_inferMain : s_trainMain;
    case Family::FLAT:
        return s_inferMain;
    case Family::SPLIT:
        if(mode == Mode::BWD)
        {
            return role == Role::REDUCE ? s_splitBwdReduce : s_splitBwdApply;
        }
        return role == Role::REDUCE ? s_splitTrainReduce : s_splitTrainApply;
    case Family::NHWC:
        if(mode == Mode::INFER)
        {
            return s_nhwcInfer;
        }
        if(role == Role::FUSED)
        {
            return mode == Mode::BWD ? s_bwdMain : s_trainMain;
        }
        if(mode == Mode::BWD)
        {
            return role == Role::REDUCE ? s_nhwcBwdReduce : s_nhwcBwdApply;
        }
        return role == Role::REDUCE ? s_nhwcTrainReduce : s_nhwcTrainApply;
    case Family::MCW:
        return mode == Mode::BWD ? s_bwdMain : s_trainMain;
    case Family::RO:
        return mode == Mode::BWD ? s_roBwd : s_roTrain;
    case Family::BWD:
        return s_bwdMain;
    default:
        return s_none;
    }
}

/// The kernel arguments of @p instance in ABI order (the adapter's arg_order): those of its kind,
/// or, for the fused-statistics backward kernel, no Mean / InvStd and the statistics epsilon
/// after W (ARG_ORDER_FUSED_STATS).
inline const std::vector<std::string_view>& argOrder(const Instance& instance)
{
    static const std::vector<std::string_view> s_fusedStats{
        "X", "dY", "Scale", "dX", "dScale", "dBias", "N", "C", "H", "W", "eps"};
    if(instance.family == Family::BWD && instance.recomputeStats != 0)
    {
        return s_fusedStats;
    }
    return argOrder(instance.family, instance.mode, instance.role);
}

/// Whether ABI argument @p name is a device pointer (else a 4-byte i32 or f32 value).
inline bool isPointerArgument(std::string_view name)
{
    static constexpr std::array<std::string_view, 22> POINTERS{"X",
                                                               "Y",
                                                               "Gamma",
                                                               "Beta",
                                                               "Mean",
                                                               "VarOrInvVar",
                                                               "RunningMeanIn",
                                                               "RunningVarIn",
                                                               "RunningMeanOut",
                                                               "RunningVarOut",
                                                               "SavedMean",
                                                               "SavedInvStd",
                                                               "Workspace",
                                                               "SyncI",
                                                               "SyncF",
                                                               "Err",
                                                               "dY",
                                                               "Scale",
                                                               "InvStd",
                                                               "dX",
                                                               "dScale",
                                                               "dBias"};
    return std::find(POINTERS.begin(), POINTERS.end(), name) != POINTERS.end();
}

// -- helper instances ------------------------------------------------------

/// The reduce kernel an apply instance of a two-launch family launches first (reduce_helper).
/// A forward reduce reads no Y (always the same-dtype kernel); a backward one reads dY.
inline std::optional<Instance> reduceHelper(const Instance& instance)
{
    if(instance.role != Role::APPLY
       || (instance.family != Family::SPLIT && instance.family != Family::NHWC))
    {
        return std::nullopt;
    }
    auto helper = instance;
    helper.geomRank = 0;
    helper.role = Role::REDUCE;
    helper.outDtype = instance.mode == Mode::BWD ? instance.outDtype : OutDtype::SAME;
    helper.helper = 1;
    return helper;
}

/// The training kernels (launch order) of the statistics pre-pass of backward instance
/// @p instance of engine @p op (stats_helpers): its training twin, same geometry, same-dtype
/// X stream. Empty for anything but a backward primary, and for the fused and register-cached
/// backward kernels (the fused one computes its statistics itself, the register-cached one has
/// no training twin).
inline std::vector<Instance> statsHelpers(const Instance& instance, Op op)
{
    if(op != Op::BWD || instance.mode != Mode::BWD || instance.helper != 0
       || instance.role == Role::REDUCE || instance.regChunks != 0 || instance.recomputeStats != 0)
    {
        return {};
    }
    auto twin = instance;
    twin.geomRank = 0;
    twin.mode = Mode::TRAIN;
    twin.outDtype = OutDtype::SAME;
    twin.helper = 1;
    const auto withRole = [&twin](Role role) {
        auto copy = twin;
        copy.role = role;
        return copy;
    };
    switch(instance.family)
    {
    case Family::BWD:
        twin.family = Family::DYN;
        twin.role = Role::MAIN;
        twin.unroll = 0;
        twin.aligned = 0;
        return {twin};
    case Family::SPLIT:
        return {withRole(Role::REDUCE), withRole(Role::APPLY)};
    case Family::NHWC:
        if(instance.role == Role::FUSED)
        {
            return {withRole(Role::FUSED)};
        }
        return {withRole(Role::REDUCE), withRole(Role::APPLY)};
    default:
        return {twin};
    }
}

/// Every helper instance the plans of @p instance may launch (helper_specs), each once.
inline std::vector<Instance> helperInstances(const Instance& instance, Op op)
{
    std::vector<Instance> out;
    if(const auto reduce = reduceHelper(instance))
    {
        out.push_back(*reduce);
    }
    for(const auto& stats : statsHelpers(instance, op))
    {
        out.push_back(stats);
        auto primary = stats;
        primary.helper = 0;
        if(auto reduce = reduceHelper(primary))
        {
            reduce->helper = 1;
            out.push_back(*reduce);
        }
    }
    std::vector<Instance> unique;
    for(const auto& helper : out)
    {
        if(std::find(unique.begin(), unique.end(), helper) == unique.end())
        {
            unique.push_back(helper);
        }
    }
    return unique;
}

// -- launch geometries -------------------------------------------------------

inline int64_t ceilDiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

/// Split geometry of one launch pair (BatchNorm2DSplitPlan).
struct SplitPlan
{
    int64_t nChunk;
    int64_t hwChunk;
    int64_t sn;
    int64_t sh;

    int64_t splits() const
    {
        return sn * sh;
    }
    bool operator==(const SplitPlan& o) const
    {
        return nChunk == o.nChunk && hwChunk == o.hwChunk && sn == o.sn && sh == o.sh;
    }
};

/// Runtime geometry of one NHWC launch (BatchNorm2DNhwcPlan).
struct NhwcPlan
{
    int64_t rowsPerCta;
    int64_t splits;
    int64_t tiles;

    int64_t ctas() const
    {
        return splits * tiles;
    }
};

/// Read-once launch geometry (BatchNorm2DRoPlan).
struct RoPlan
{
    int64_t nChunk;
    int64_t hwChunk;
    int64_t sn;
    int64_t sh;
    int64_t grid;

    bool operator==(const RoPlan& o) const
    {
        return nChunk == o.nChunk && hwChunk == o.hwChunk && sn == o.sn && sh == o.sh
               && grid == o.grid;
    }
};

inline constexpr int64_t SPLIT_MAX_CTA_ELEMS = int64_t{1} << 24;
inline constexpr std::array<int64_t, 7> SPLIT_SN_REQ{1, 2, 4, 8, 16, 32, 64};
inline constexpr std::array<int64_t, 6> SPLIT_SH_REQ{1, 2, 4, 8, 16, 32};
inline constexpr int64_t SPLIT_PLAN_MIN_CTAS = 256;
inline constexpr int64_t SPLIT_PLAN_MAX_CTAS = 16384;

/// batchnorm2d_split_plan.
inline std::optional<SplitPlan> splitPlan(
    const Instance& instance, int64_t n, int64_t h, int64_t w, int64_t snReq, int64_t shReq)
{
    const int64_t hw = h * w;
    const int64_t g = instance.blockSize * instance.vec;
    if(snReq < 1 || shReq < 1 || n <= 0 || hw <= 0)
    {
        return std::nullopt;
    }
    const int64_t hwChunk = ceilDiv(ceilDiv(hw, shReq), g) * g;
    const int64_t sh = ceilDiv(hw, hwChunk);
    const int64_t nChunk = ceilDiv(n, snReq);
    const int64_t sn = ceilDiv(n, nChunk);
    const SplitPlan plan{nChunk, hwChunk, sn, sh};
    if(plan.splits() < 2 || plan.splits() > instance.blockSize)
    {
        return std::nullopt;
    }
    if(nChunk * std::min(hwChunk, hw) >= SPLIT_MAX_CTA_ELEMS)
    {
        return std::nullopt;
    }
    return plan;
}

/// BatchNormSplitCandidate.plans: the distinct split geometries whose C * splits CTAs lie in
/// [256, 16384], in rocKE's enumeration order.
inline std::vector<SplitPlan> splitPlans(const Instance& instance, const Problem& problem)
{
    std::vector<SplitPlan> out;
    for(const auto snReq : SPLIT_SN_REQ)
    {
        for(const auto shReq : SPLIT_SH_REQ)
        {
            const auto plan = splitPlan(instance, problem.n, problem.h, problem.w, snReq, shReq);
            if(!plan || std::find(out.begin(), out.end(), *plan) != out.end())
            {
                continue;
            }
            const int64_t ctas = problem.c * plan->splits();
            if(ctas >= SPLIT_PLAN_MIN_CTAS && ctas <= SPLIT_PLAN_MAX_CTAS)
            {
                out.push_back(*plan);
            }
        }
    }
    return out;
}

inline constexpr int64_t NHWC_MAX_SPLITS = 1024;
inline constexpr int64_t NHWC_MIN_SPLIT_CTAS = 128;
inline constexpr int64_t NHWC_MIN_FUSED_TILES = 4;
inline constexpr int64_t NHWC_FUSED_SMALL_ROWS = 4096;

/// The NHWC plan variant a role launches: "infer", "fused" or the two-launch "split".
enum class NhwcVariant
{
    INFER,
    FUSED,
    SPLIT,
};

inline NhwcVariant nhwcVariant(Role role)
{
    if(role == Role::INFER)
    {
        return NhwcVariant::INFER;
    }
    return role == Role::FUSED ? NhwcVariant::FUSED : NhwcVariant::SPLIT;
}

/// nhwc_admits.
inline bool nhwcAdmits(const Instance& instance, const Problem& problem)
{
    const auto rows = checkedProduct(problem.n * problem.h, problem.w);
    if(!rows || *rows <= 0 || problem.c <= 0)
    {
        return false;
    }
    if(problem.c % instance.vec != 0)
    {
        return false;
    }
    if((instance.tx * instance.vec) / 2 >= problem.c)
    {
        return false;
    }
    return i32IndexFits(checkedProduct(*rows, problem.c),
                        instance.blockSize * instance.vec * instance.unroll);
}

/// batchnorm2d_nhwc_plans: rows per CTA a power-of-two multiple of ty * unroll (with the
/// 1.25x / 1.5x / 1.75x steps between), so no launched CTA is empty.
inline std::vector<NhwcPlan>
    nhwcPlans(const Instance& instance, NhwcVariant variant, Mode mode, const Problem& problem)
{
    if(!nhwcAdmits(instance, problem))
    {
        return {};
    }
    const int64_t rows = problem.n * problem.h * problem.w;
    const int64_t tiles = ceilDiv(problem.c, instance.tx * instance.vec);
    if(variant == NhwcVariant::FUSED)
    {
        if(mode == Mode::INFER || (tiles < NHWC_MIN_FUSED_TILES && rows > NHWC_FUSED_SMALL_ROWS))
        {
            return {};
        }
        return {NhwcPlan{rows, 1, tiles}};
    }
    if(variant == NhwcVariant::SPLIT && mode == Mode::INFER)
    {
        return {};
    }
    const int64_t base = (instance.blockSize / instance.tx) * instance.unroll;
    std::vector<NhwcPlan> out;
    int64_t rpc = base;
    while(true)
    {
        const int64_t splits = ceilDiv(rows, rpc);
        if(variant == NhwcVariant::SPLIT)
        {
            if(splits < 2)
            {
                break;
            }
            std::vector<int64_t> steps{rpc};
            for(const int64_t num : {5, 6, 7})
            {
                const int64_t r = rpc * num / 4;
                if(r % base == 0 && r != rpc)
                {
                    steps.push_back(r);
                }
            }
            for(const auto r : steps)
            {
                const int64_t sR = ceilDiv(rows, r);
                if(sR >= 2 && sR <= NHWC_MAX_SPLITS && sR * tiles >= NHWC_MIN_SPLIT_CTAS)
                {
                    out.push_back({r, sR, tiles});
                }
            }
        }
        else
        {
            if(splits * tiles >= NHWC_MIN_SPLIT_CTAS / 2 || rpc == base)
            {
                out.push_back({rpc, splits, tiles});
            }
            if(splits == 1)
            {
                break;
            }
        }
        rpc *= 2;
    }
    if(out.empty() && variant == NhwcVariant::SPLIT && ceilDiv(rows, base) >= 2)
    {
        // Too few channel tiles for the CTA floor: the finest split beats no plan.
        rpc = base * std::max<int64_t>(1, ceilDiv(rows, NHWC_MAX_SPLITS * base));
        out.push_back({rpc, ceilDiv(rows, rpc), tiles});
    }
    return out;
}

inline constexpr int64_t RO_STRIDE = 32;
inline constexpr int64_t RO_MAX_SPLITS = 32;
inline constexpr int64_t RO_MIN_BYTES = 8000000;
inline constexpr int64_t RO_MIN_SPLIT = 2;
inline constexpr int64_t RO_MAX_SPLIT = 16;
inline constexpr std::array<int64_t, 10> RO_SN_REQ{1, 2, 3, 4, 6, 8, 12, 16, 24, 32};
inline constexpr std::array<int64_t, 6> RO_SH_REQ{1, 2, 4, 8, 16, 32};

/// batchnorm2d_ro_plan.
inline std::optional<RoPlan> roPlan(const Instance& instance,
                                    const Problem& problem,
                                    int64_t snReq,
                                    int64_t shReq,
                                    int64_t maxResident)
{
    const int64_t n = problem.n;
    const int64_t c = problem.c;
    const int64_t hw = problem.h * problem.w;
    if(n <= 0 || c <= 0 || hw <= 0 || snReq < 1 || shReq < 1)
    {
        return std::nullopt;
    }
    if(hw % instance.vec != 0 || !i32IndexFits(elementCount(problem)))
    {
        return std::nullopt;
    }
    int64_t hwChunk = ceilDiv(hw, shReq);
    hwChunk = ceilDiv(hwChunk, instance.vec) * instance.vec;
    const int64_t sh = ceilDiv(hw, hwChunk);
    const int64_t nChunk = ceilDiv(n, snReq);
    const int64_t sn = ceilDiv(n, nChunk);
    const int64_t splits = sn * sh;
    if(splits > RO_MAX_SPLITS || splits > instance.blockSize)
    {
        return std::nullopt;
    }
    if(nChunk * hwChunk > instance.blockSize * instance.vec * instance.regs)
    {
        return std::nullopt;
    }
    const int64_t groups = std::min(maxResident / splits, c);
    if(groups < 1)
    {
        return std::nullopt;
    }
    return RoPlan{nChunk, hwChunk, sn, sh, groups * splits};
}

inline int64_t elementBytes(Dtype dtype)
{
    return dtype == Dtype::FP32 ? 4 : 2;
}

/// BatchNormRoCandidate.plans (rule=True): an X of at least RO_MIN_BYTES and
/// RO_MIN_SPLIT <= sn * sh <= RO_MAX_SPLIT, distinct plans in enumeration order.
inline std::vector<RoPlan>
    roPlans(const Instance& instance, const Problem& problem, int64_t maxResident)
{
    const auto count = elementCount(problem);
    if(!count || *count * elementBytes(problem.dtype) < RO_MIN_BYTES)
    {
        return {};
    }
    std::vector<RoPlan> out;
    for(const auto snReq : RO_SN_REQ)
    {
        for(const auto shReq : RO_SH_REQ)
        {
            const auto plan = roPlan(instance, problem, snReq, shReq, maxResident);
            if(!plan || std::find(out.begin(), out.end(), *plan) != out.end())
            {
                continue;
            }
            const int64_t items = plan->sn * plan->sh;
            if(items < RO_MIN_SPLIT || items > RO_MAX_SPLIT)
            {
                continue;
            }
            out.push_back(*plan);
        }
    }
    return out;
}

// -- plan choice (pick_plan) -------------------------------------------------

inline constexpr int64_t SPLIT_MIN_CTAS = 1024;
inline constexpr int64_t SPLIT_TARGET_ITERS = 6;
inline constexpr int64_t NHWC_CTAS_PER_WAVE = 512;

/// The plan of rank @p rank among @p plans sorted by @p key (the first of equal keys first,
/// as the adapter's stable sort), nullopt when there are not that many plans.
template <typename T, typename Key>
std::optional<T> rankedPlan(const std::vector<T>& plans, int64_t rank, Key key)
{
    if(rank < 0 || rank >= static_cast<int64_t>(plans.size()))
    {
        return std::nullopt;
    }
    std::vector<size_t> order(plans.size());
    for(size_t i = 0; i < order.size(); ++i)
    {
        order[i] = i;
    }
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return key(plans[a]) < key(plans[b]);
    });
    return plans[order[static_cast<size_t>(rank)]];
}

/// split: fewer CTAs than SPLIT_MIN_CTAS last, then the sweeps per CTA nearest
/// SPLIT_TARGET_ITERS, then the fewest splits, then the most batch splits.
inline std::optional<SplitPlan> pickSplitPlan(const Instance& instance,
                                              const std::vector<SplitPlan>& plans,
                                              const Problem& problem)
{
    const int64_t hw = problem.h * problem.w;
    return rankedPlan(plans, instance.geomRank, [&](const SplitPlan& p) {
        const int64_t elems = p.nChunk * std::min(p.hwChunk, hw);
        const int64_t iters = ceilDiv(elems, instance.blockSize * instance.vec);
        const int64_t distance
            = iters > SPLIT_TARGET_ITERS ? iters - SPLIT_TARGET_ITERS : SPLIT_TARGET_ITERS - iters;
        return std::make_tuple(
            problem.c * p.splits() < SPLIT_MIN_CTAS ? 1 : 0, distance, p.splits(), -p.sn);
    });
}

/// NHWC: waves of NHWC_CTAS_PER_WAVE CTAs times the sweeps per CTA, then the fewest splits.
inline std::optional<NhwcPlan> pickNhwcPlan(const Instance& instance,
                                            const std::vector<NhwcPlan>& plans)
{
    const int64_t base = (instance.blockSize / instance.tx) * instance.unroll;
    return rankedPlan(plans, instance.geomRank, [&](const NhwcPlan& p) {
        const int64_t iters = p.rowsPerCta >= base ? p.rowsPerCta / base : 1;
        return std::make_tuple(ceilDiv(p.ctas(), NHWC_CTAS_PER_WAVE) * iters, p.splits);
    });
}

/// read-once: the fewest work items per channel, then the largest grid, then the most batch
/// splits.
inline std::optional<RoPlan> pickRoPlan(const Instance& instance, const std::vector<RoPlan>& plans)
{
    return rankedPlan(plans, instance.geomRank, [](const RoPlan& p) {
        return std::make_tuple(p.sn * p.sh, -p.grid, -p.sn);
    });
}

// -- the plan ----------------------------------------------------------------

/// The label (rocKE kernel name) of an instance of the pack: the plan's own instance or one
/// of its helpers; nullopt when the pack does not hold it.
using LabelOf = std::function<std::optional<std::string>(const Instance&)>;
/// The co-resident CTA capacity of a read-once kernel (by instance and label); nullopt when
/// it cannot be known.
using CapacityOf = std::function<std::optional<int64_t>(const Instance&, const std::string&)>;

struct PlanResult
{
    std::optional<Plan> plan;
    std::string why;
};

namespace detail
{

inline Arg buf(std::string_view name, std::string_view tensor)
{
    return Arg{name, ArgKind::BUF, tensor, 0, 0.0F};
}
inline Arg null(std::string_view name)
{
    return Arg{name, ArgKind::NUL, {}, 0, 0.0F};
}
inline Arg ws(std::string_view name, std::string_view region)
{
    return Arg{name, ArgKind::WS, region, 0, 0.0F};
}
inline Arg integer(std::string_view name, int64_t value)
{
    return Arg{name, ArgKind::INT, {}, value, 0.0F};
}
inline Arg scalar(std::string_view name, std::string_view operand)
{
    return Arg{name, ArgKind::SCALAR, operand, 0, 0.0F};
}
inline Arg real(std::string_view name, double value)
{
    return Arg{name, ArgKind::FLOAT, {}, 0, static_cast<float>(value)};
}

/// The argument values a step can draw from, by ABI name (the adapter's value dicts).
using Values = std::vector<Arg>;

inline void dims(Values& values, const Problem& problem)
{
    values.push_back(integer("N", problem.n));
    values.push_back(integer("C", problem.c));
    values.push_back(integer("H", problem.h));
    values.push_back(integer("W", problem.w));
}

inline Values inferValues(const Problem& problem)
{
    const bool inv = problem.statForm == StatForm::INV_VAR;
    Values values{buf("X", "x"),
                  buf("Gamma", "scale"),
                  buf("Beta", "bias"),
                  buf("Y", "y"),
                  buf("Mean", "mean"),
                  buf("VarOrInvVar", inv ? "inv_variance" : "variance")};
    dims(values, problem);
    values.push_back(inv ? real("eps", DEFAULT_EPS) : scalar("eps", "eps"));
    values.push_back(integer("inv_var", inv ? 1 : 0));
    return values;
}

inline Values fwdValues(const Problem& problem)
{
    Values values{buf("X", "x"), buf("Gamma", "scale"), buf("Beta", "bias"), buf("Y", "y")};
    if(problem.running)
    {
        values.push_back(buf("RunningMeanIn", "running_mean_in"));
        values.push_back(buf("RunningVarIn", "running_var_in"));
        values.push_back(buf("RunningMeanOut", "running_mean_out"));
        values.push_back(buf("RunningVarOut", "running_var_out"));
    }
    else
    {
        for(const auto* name : {"RunningMeanIn", "RunningVarIn", "RunningMeanOut", "RunningVarOut"})
        {
            values.push_back(null(name));
        }
    }
    if(problem.saved)
    {
        values.push_back(buf("SavedMean", "saved_mean"));
        values.push_back(buf("SavedInvStd", "saved_inv_variance"));
    }
    else
    {
        values.push_back(null("SavedMean"));
        values.push_back(null("SavedInvStd"));
    }
    dims(values, problem);
    values.push_back(scalar("eps", "eps"));
    values.push_back(problem.running ? scalar("momentum", "momentum") : real("momentum", 0.0));
    return values;
}

/// The statistics pre-pass: a training kernel with Y and the running update off, the
/// statistics landing in the workspace; Gamma / Beta are loaded, never used, so scale stands
/// in for both.
inline Values statsValues(const Problem& problem)
{
    Values values{buf("X", "x"), buf("Gamma", "scale"), buf("Beta", "scale"), null("Y")};
    for(const auto* name : {"RunningMeanIn", "RunningVarIn", "RunningMeanOut", "RunningVarOut"})
    {
        values.push_back(null(name));
    }
    values.push_back(ws("SavedMean", "stats_mean"));
    values.push_back(ws("SavedInvStd", "stats_inv_variance"));
    dims(values, problem);
    values.push_back(real("eps", DEFAULT_EPS));
    values.push_back(real("momentum", 0.0));
    return values;
}

inline Values bwdValues(const Problem& problem)
{
    Values values{buf("X", "x"), buf("dY", "dy"), buf("Scale", "scale")};
    if(problem.saved)
    {
        values.push_back(buf("Mean", "saved_mean"));
        values.push_back(buf("InvStd", "saved_inv_variance"));
    }
    else
    {
        values.push_back(ws("Mean", "stats_mean"));
        values.push_back(ws("InvStd", "stats_inv_variance"));
    }
    values.push_back(buf("dX", "dx"));
    values.push_back(buf("dScale", "dscale"));
    values.push_back(buf("dBias", "dbias"));
    dims(values, problem);
    return values;
}

/// Values @p extra override (later wins), as the adapter's {**values, ...}.
inline Values merged(const Values& values, const Values& extra)
{
    Values out = values;
    for(const auto& arg : extra)
    {
        const auto it = std::find_if(
            out.begin(), out.end(), [&arg](const Arg& entry) { return entry.name == arg.name; });
        if(it != out.end())
        {
            *it = arg;
        }
        else
        {
            out.push_back(arg);
        }
    }
    return out;
}

/// The step of @p instance: its ABI arguments drawn from @p values; nullopt when the label is
/// unknown or an argument has no value.
inline std::optional<Step> makeStep(const Instance& instance,
                                    const LabelOf& labelOf,
                                    std::array<int64_t, 3> grid,
                                    int64_t block,
                                    const Values& values)
{
    const auto label = labelOf(instance);
    if(!label)
    {
        return std::nullopt;
    }
    Step step{instance, *label, grid, block, {}};
    for(const auto name : argOrder(instance))
    {
        const auto it = std::find_if(
            values.begin(), values.end(), [name](const Arg& arg) { return arg.name == name; });
        if(it == values.end())
        {
            return std::nullopt;
        }
        step.args.push_back(*it);
    }
    return step;
}

/// The geometry the admission chose: one of these, or none for a one-launch kernel.
struct Geometry
{
    std::optional<SplitPlan> split;
    std::optional<NhwcPlan> nhwc;
    std::optional<RoPlan> ro;
};

/// Admission and plan choice of one kernel (_admit): the geometry, or a reason.
inline std::pair<Geometry, std::string> admit(const Instance& instance,
                                              const Problem& problem,
                                              const std::string& label,
                                              const CapacityOf& capacityOf)
{
    const int64_t n = problem.n;
    const int64_t c = problem.c;
    const int64_t hw = problem.h * problem.w;
    switch(instance.family)
    {
    case Family::DYN:
    case Family::BWD:
        // The dispatcher candidate's capability relations; its spec is the instance's.
        if(instance.recomputeStats != 0 && problem.saved)
        {
            return {{}, "fused statistics kernel serves requests without saved statistics"};
        }
        if(c % instance.channelsPerBlock != 0)
        {
            return {{}, "c not a multiple of channels_per_block"};
        }
        if(n % instance.nGroups != 0)
        {
            return {{}, "n not a multiple of n_groups"};
        }
        if(instance.regChunks != 0)
        {
            // train_cached_admits / bwd_cached_admits: the channel fits the register cache.
            int64_t chunks = 0;
            if(instance.ragged != 0)
            {
                if(instance.vec == 1)
                {
                    return {{}, "ragged needs vec > 1"};
                }
                if(hw < instance.vec)
                {
                    return {{}, "H*W below vec"};
                }
                chunks = n * ceilDiv(hw, instance.vec);
            }
            else
            {
                if(hw % instance.vec != 0)
                {
                    return {{}, "H*W not a multiple of vec"};
                }
                chunks = n * (hw / instance.vec);
            }
            if(chunks > instance.regChunks * instance.blockSize)
            {
                return {{}, "channel does not fit the register cache"};
            }
            if(!i32IndexFits(elementCount(problem), instance.blockSize * instance.vec))
            {
                return {{}, "element count out of i32 range"};
            }
        }
        return {{}, ""};
    case Family::FLAT:
    {
        // flat_infer_admits (the flat candidates serve f16, bf16 and f32).
        const auto total = elementCount(problem);
        const int64_t tile = instance.blockSize * instance.vec * instance.unroll;
        if(!total || *total <= 0 || !i32IndexFits(total, tile))
        {
            return {{}, "element count out of i32 range"};
        }
        if(*total % instance.vec != 0)
        {
            return {{}, "N*C*H*W not a multiple of vec"};
        }
        if(instance.aligned != 0)
        {
            if(hw % instance.vec != 0)
            {
                return {{}, "aligned variant needs H*W % vec == 0"};
            }
        }
        else
        {
            if(hw % instance.vec == 0)
            {
                return {{}, "unaligned variant only for H*W % vec != 0"};
            }
            if(hw < instance.vec)
            {
                return {{}, "H*W smaller than vec"};
            }
        }
        return {{}, ""};
    }
    case Family::MCW:
    {
        // mcw_admits: samples per wave and slots are the smallest powers of two covering the
        // shape.
        const auto ceilPow2 = [](int64_t v) {
            int64_t p = 1;
            while(p < v)
            {
                p *= 2;
            }
            return p;
        };
        const int64_t lpc = instance.waveSize / instance.cpw;
        if(n <= 0 || c <= 0 || hw <= 0)
        {
            return {{}, "empty tensor"};
        }
        if(c % instance.cpw != 0)
        {
            return {{}, "C not a multiple of cpw"};
        }
        if(instance.waves > n)
        {
            return {{}, "more waves than samples"};
        }
        if(instance.npw != ceilPow2(ceilDiv(n, instance.waves)))
        {
            return {{}, "npw does not match the sample count"};
        }
        if(hw % instance.vec != 0)
        {
            return {{}, "spatial size not a multiple of vec"};
        }
        if(instance.slots != ceilPow2(ceilDiv(hw / instance.vec, lpc)))
        {
            return {{}, "slots do not match the spatial size"};
        }
        if(!i32IndexFits(elementCount(problem), instance.waves * instance.waveSize))
        {
            return {{}, "element count out of i32 range"};
        }
        return {{}, ""};
    }
    case Family::SPLIT:
    {
        const auto plans = splitPlans(instance, problem);
        if(plans.empty())
        {
            return {{}, "no valid split plan"};
        }
        const auto pick = pickSplitPlan(instance, plans, problem);
        if(!pick)
        {
            return {{}, std::string(REASON_GEOM_RANK)};
        }
        return {Geometry{pick, std::nullopt, std::nullopt}, ""};
    }
    case Family::NHWC:
    {
        const auto plans = nhwcPlans(instance, nhwcVariant(instance.role), instance.mode, problem);
        if(plans.empty())
        {
            return {{}, "no valid NHWC plan"};
        }
        const auto pick = pickNhwcPlan(instance, plans);
        if(!pick)
        {
            return {{}, std::string(REASON_GEOM_RANK)};
        }
        return {Geometry{std::nullopt, pick, std::nullopt}, ""};
    }
    case Family::RO:
    default:
    {
        const auto capacity = capacityOf ? capacityOf(instance, label) : std::nullopt;
        if(!capacity)
        {
            return {{}, std::string(REASON_RO_CAPACITY)};
        }
        const auto plans = roPlans(instance, problem, *capacity);
        if(plans.empty())
        {
            return {{}, "no admissible read-once plan"};
        }
        const auto pick = pickRoPlan(instance, plans);
        if(!pick)
        {
            return {{}, std::string(REASON_GEOM_RANK)};
        }
        return {Geometry{std::nullopt, std::nullopt, pick}, ""};
    }
    }
}

/// The launches of one kernel group (@p instance and its reduce helper) on @p geometry, and
/// their scratch bytes (_phase). nullopt when a kernel of the group is not in the pack.
inline std::optional<std::pair<std::vector<Step>, int64_t>>
    phase(const Instance& instance,
          const Problem& problem,
          const Geometry& geometry,
          const Values& values,
          std::pair<std::string_view, std::string_view> sync,
          const LabelOf& labelOf)
{
    const int64_t c = problem.c;
    std::vector<Step> steps;
    const auto push = [&](const Instance& kernel,
                          std::array<int64_t, 3> grid,
                          int64_t block,
                          const Values& stepValues) {
        auto step = makeStep(kernel, labelOf, grid, block, stepValues);
        if(!step)
        {
            return false;
        }
        steps.push_back(std::move(*step));
        return true;
    };
    switch(instance.family)
    {
    case Family::DYN:
    case Family::BWD:
        if(!push(instance, {c / instance.channelsPerBlock, 1, 1}, instance.blockSize, values))
        {
            return std::nullopt;
        }
        return std::make_pair(std::move(steps), int64_t{0});
    case Family::FLAT:
    {
        const int64_t tile = instance.blockSize * instance.vec * instance.unroll;
        const int64_t total = problem.n * problem.c * problem.h * problem.w;
        if(!push(instance, {ceilDiv(total, tile), 1, 1}, instance.blockSize, values))
        {
            return std::nullopt;
        }
        return std::make_pair(std::move(steps), int64_t{0});
    }
    case Family::MCW:
        if(!push(instance, {c / instance.cpw, 1, 1}, instance.waves * instance.waveSize, values))
        {
            return std::nullopt;
        }
        return std::make_pair(std::move(steps), int64_t{0});
    case Family::RO:
    {
        const auto& plan = *geometry.ro;
        const auto stepValues = merged(values,
                                       {ws("SyncI", sync.first),
                                        ws("SyncF", sync.first),
                                        ws("Err", sync.second),
                                        integer("NChunk", plan.nChunk),
                                        integer("HwChunk", plan.hwChunk),
                                        integer("SplitHw", plan.sh),
                                        integer("SplitN", plan.sn),
                                        integer("Grid", plan.grid),
                                        integer("Epoch", 0),
                                        integer("MaxSpin", RO_MAX_SPIN)});
        if(!push(instance, {plan.grid, 1, 1}, instance.blockSize, stepValues))
        {
            return std::nullopt;
        }
        return std::make_pair(std::move(steps), int64_t{0});
    }
    case Family::SPLIT:
    {
        const auto& plan = *geometry.split;
        const auto stepValues = merged(values,
                                       {ws("Workspace", "scratch"),
                                        integer("NChunk", plan.nChunk),
                                        integer("HwChunk", plan.hwChunk),
                                        integer("SplitHw", plan.sh),
                                        integer("SplitN", plan.sn)});
        const std::array<int64_t, 3> grid{c, plan.sh, plan.sn};
        const auto reduce = reduceHelper(instance);
        if(!reduce || !push(*reduce, grid, reduce->blockSize, stepValues)
           || !push(instance, grid, instance.blockSize, stepValues))
        {
            return std::nullopt;
        }
        const int64_t floats = c * plan.splits() * (instance.mode == Mode::BWD ? 2 : 3);
        return std::make_pair(std::move(steps), 4 * floats);
    }
    case Family::NHWC:
    default:
    {
        const auto& plan = *geometry.nhwc;
        const std::array<int64_t, 3> grid{plan.splits, plan.tiles, 1};
        const auto stepValues = merged(values,
                                       {integer("RowsPerCta", plan.rowsPerCta),
                                        integer("Splits", plan.splits),
                                        ws("Workspace", "scratch")});
        if(instance.role == Role::APPLY)
        {
            const auto reduce = reduceHelper(instance);
            if(!reduce || !push(*reduce, grid, reduce->blockSize, stepValues)
               || !push(instance, grid, instance.blockSize, stepValues))
            {
                return std::nullopt;
            }
            return std::make_pair(std::move(steps), int64_t{4} * 2 * c * plan.splits);
        }
        if(!push(instance, grid, instance.blockSize, stepValues))
        {
            return std::nullopt;
        }
        return std::make_pair(std::move(steps), int64_t{0});
    }
    }
}

inline int64_t alignUp(int64_t value, int64_t alignment = WORKSPACE_ALIGN)
{
    return ceilDiv(value, alignment) * alignment;
}

/// Workspace allocator of one plan (_Cursor).
struct Cursor
{
    std::vector<Region> regions;
    int64_t end = 0;

    void add(std::string_view name, int64_t bytes, int64_t at)
    {
        regions.push_back({name, at, bytes});
        end = std::max(end, at + bytes);
    }
};

} // namespace detail

/// The launch of instance @p instance of engine @p op on @p problem, or the reason it does not
/// compute it (batchnorm_aot_plan). @p labelOf names the kernels of the instance's pack (the
/// instance's own and its helpers'); @p capacityOf gives a read-once kernel's co-resident CTA
/// capacity. The served predicate is rocKE's own offer (candidate admission, plan enumeration
/// and launch geometry) on top of the engine contract (problemRefusal).
inline PlanResult instancePlan(const Instance& instance,
                               Op op,
                               const Problem& problem,
                               const Target& target,
                               const LabelOf& labelOf,
                               const CapacityOf& capacityOf)
{
    using namespace detail;
    if(const auto why = instanceError(instance, op, target); !why.empty())
    {
        return {std::nullopt, why};
    }
    if(instance.helper != 0)
    {
        return {std::nullopt, std::string(REASON_HELPER)};
    }
    if(const auto why = problemRefusal(problem); !why.empty())
    {
        return {std::nullopt, why};
    }
    if(problem.op != op)
    {
        return {std::nullopt, "problem op does not match the engine operation"};
    }
    if(problem.dtype != instance.dtype)
    {
        return {std::nullopt, "dtype does not match the instance dtype"};
    }
    if(problem.outDtype != instance.outDtype)
    {
        return {std::nullopt, "out_dtype does not match the instance out_dtype"};
    }
    const Layout layout = instance.family == Family::NHWC ? Layout::NHWC : Layout::NCHW;
    if(problem.layout != layout)
    {
        return {std::nullopt, "layout does not match the instance layout"};
    }
    const auto label = labelOf(instance);
    if(!label)
    {
        return {std::nullopt, std::string(REASON_MISSING_HELPER)};
    }
    const auto [geometry, why] = admit(instance, problem, *label, capacityOf);
    if(!why.empty())
    {
        return {std::nullopt, why};
    }
    // The fused-statistics backward kernel takes the pre-pass epsilon, no saved statistics.
    const Values values = [&]() -> Values {
        if(op == Op::INFER)
        {
            return inferValues(problem);
        }
        if(op == Op::FWD_TRAIN)
        {
            return fwdValues(problem);
        }
        return instance.recomputeStats != 0 ? merged(bwdValues(problem), {real("eps", DEFAULT_EPS)})
                                            : bwdValues(problem);
    }();
    const int64_t c = problem.c;
    Cursor cursor;
    std::vector<Step> statsSteps;
    int64_t scratch = 0;
    if(op == Op::BWD && !problem.saved && instance.recomputeStats == 0)
    {
        // bwd_recompute_plan: the training twin of the instance, same geometry; its
        // statistics land in [Mean(C) | InvStd(C)], rounded up to 64 floats.
        const auto stats = statsHelpers(instance, op);
        if(stats.empty())
        {
            return {std::nullopt, std::string(REASON_NO_STATISTICS_KERNEL)};
        }
        for(const auto& helper : stats)
        {
            if(!labelOf(helper))
            {
                return {std::nullopt, std::string(REASON_NO_STATISTICS_KERNEL)};
            }
        }
        const auto& statsPrimary = stats.back();
        const auto statsLabel = *labelOf(statsPrimary);
        if(instance.family == Family::RO)
        {
            const auto capacity = capacityOf ? capacityOf(statsPrimary, statsLabel) : std::nullopt;
            if(!capacity)
            {
                return {std::nullopt, std::string(REASON_RO_CAPACITY)};
            }
            if(geometry.ro->grid > *capacity)
            {
                return {std::nullopt,
                        "plan grid " + std::to_string(geometry.ro->grid)
                            + " exceeds the co-resident capacity " + std::to_string(*capacity)
                            + " of the statistics kernel"};
            }
        }
        const int64_t statsFloats = ceilDiv(2 * c, 64) * 64;
        int64_t scratchFloats = 0;
        if(instance.family == Family::SPLIT)
        {
            scratchFloats
                = std::max(3 * c * geometry.split->splits(), 2 * c * geometry.split->splits());
        }
        else if(instance.family == Family::NHWC && instance.role == Role::APPLY)
        {
            scratchFloats = 2 * c * geometry.nhwc->splits;
        }
        cursor.add("stats_mean", 4 * c, 0);
        cursor.add("stats_inv_variance", 4 * c, 4 * c);
        cursor.end = 4 * statsFloats;
        scratch = 4 * scratchFloats;
        auto phaseSteps = phase(statsPrimary,
                                problem,
                                geometry,
                                statsValues(problem),
                                {"sync_stats", "err_stats"},
                                labelOf);
        if(!phaseSteps)
        {
            return {std::nullopt, std::string(REASON_NO_STATISTICS_KERNEL)};
        }
        statsSteps = std::move(phaseSteps->first);
        scratch = std::max(scratch, phaseSteps->second);
    }
    auto mainSteps = phase(instance, problem, geometry, values, {"sync", "err"}, labelOf);
    if(!mainSteps)
    {
        return {std::nullopt, std::string(REASON_MISSING_HELPER)};
    }
    scratch = std::max(scratch, mainSteps->second);
    if(scratch != 0)
    {
        cursor.add("scratch", scratch, cursor.end);
    }
    Plan plan;
    if(instance.family == Family::RO)
    {
        const int64_t syncBytes = alignUp(4 * (c * RO_STRIDE + 64));
        std::vector<std::pair<std::string_view, std::string_view>> syncs;
        if(!statsSteps.empty())
        {
            syncs.emplace_back("sync_stats", "err_stats");
        }
        syncs.emplace_back("sync", "err");
        for(const auto& [sync, err] : syncs)
        {
            cursor.add(sync, syncBytes, alignUp(cursor.end));
            cursor.add(err, WORKSPACE_ALIGN, alignUp(cursor.end));
            plan.memsets.push_back(sync);
            plan.memsets.push_back(err);
        }
    }
    plan.statsLaunches = static_cast<int64_t>(statsSteps.size());
    plan.steps = std::move(statsSteps);
    for(auto& step : mainSteps->first)
    {
        plan.steps.push_back(std::move(step));
    }
    plan.regions = std::move(cursor.regions);
    return {std::move(plan), ""};
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::batchnorm_aot
