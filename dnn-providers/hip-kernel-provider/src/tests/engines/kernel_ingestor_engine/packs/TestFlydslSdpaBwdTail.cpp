// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Redundant with the CMake gate on purpose; see TestFlydslRmsNormEngine.cpp.
#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdDeviceHarness.hpp"

/**
 * @file TestFlydslSdpaBwdTail.cpp
 * @brief Head-dim-tail store and read hazards of the FlyDSL SDPA backward engines: stores
 *        must touch only the logical elements, and loads must stay inside the tensor.
 *
 * Every device case prints one line:
 *   TAILREPRO case=<id> arch=<gfx> engine=<name> dtype=<dt> outcome=<X> stray=<n> mismatches=<n> ...
 * and a LAUNCHING line before the launch, so a log that ends at LAUNCHING means the launch
 * faulted (R4). The gradient buffers start as the 0xCD sentinel. After the launch, every
 * element no gradient view addresses that is no longer the sentinel is a stray element, and
 * every addressed element that misses the double-precision reference is a mismatch. A case
 * FAILS on any stray or mismatching element.
 *
 * R1: row-pitch gaps and slack past each gradient; R2 (case B): the sentinel after the last
 * logical element in the same 16-byte block; R4: fp32 over-read with Q, K, V or dO ending at an
 * unmapped page right after the 16-byte granule that holds its last logical element (the
 * kernels read whole 16-byte chunks); R6: dQ ragged with whole-token origins; C0:
 * aligned controls. R3 and R5 have no case in this file. Host cases (TestFlydslSdpaBwdTailHost)
 * run the shared matcher only. A device case that the engine does not claim, or that has no
 * objects for the device, skips, except the controls, which fail; a gfx950 or gfx942 device
 * (split engine) or gfx950 device (merged) that launches no R1/R2 case fails its suite.
 */
namespace
{

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::bwd_device;
namespace bwd = hip_kernel_provider::kernel_ingestor_engine::flydsl_sdpa_bwd;

constexpr unsigned char SENTINEL_BYTE = 0xCD;

/// The fp32 head dim whose rows are a whole 16-byte chunk (the aligned control).
constexpr int64_t CONTROL_FP32_HEAD_DIM = 32;

/// Cases launched since the running R1/R2 suite began (the cases that passed the applicability
/// check).
size_t launchedCases = 0;

/// Where the strays of a case are counted.
enum class Count
{
    /// Every element no gradient view addresses, anywhere in the allocation.
    ALL,
    /// Only the elements past the last addressed one (the allocation's end).
    END
};

/// Which input is allocated against an unmapped page.
enum class Guard
{
    NONE,
    Q,
    K,
    V,
    DO
};

struct TailCase
{
    std::string id;
    BwdCase c;
    /// Edits the views viewsOf(c) lays out (head-major, rows a whole vector apart).
    std::function<void(BwdViews&)> arrange;
    Count count = Count::ALL;
    /// Spare sentinel elements after each gradient buffer's last addressed element.
    size_t slack = 64;
    /// A gradient buffer is the addressed bytes rounded up to 16 and no more (case B).
    bool roundAllocTo16 = false;
    /// Fill the input rows' padding (and the buffer past the last row) with noise, not zero.
    bool padNoise = true;
    Guard guard = Guard::NONE;
    /// When non-empty, dQ is ragged with these offsets (ragged_offset_multiplier dqMultiplier).
    std::vector<int32_t> dqTable;
    int64_t dqMultiplier = 1;
    /// The engine not claiming the graph is a failure (a control), not an outcome.
    bool mustServe = false;
};

// ---------------------------------------------------------------------------
// Reporting
// ---------------------------------------------------------------------------

std::string dtypeToken(DataType dtype)
{
    switch(dtype)
    {
    case DataType::HALF:
        return "f16";
    case DataType::BFLOAT16:
        return "bf16";
    default:
        return "f32";
    }
}

std::string engineToken(std::string_view engine)
{
    return engine == MERGED_ENGINE ? "merged" : "split";
}

std::string archToken()
{
    try
    {
        const auto arch = packedArchDeviceProperties().gcnArchName;
        return arch.empty() ? "none" : arch;
    }
    catch(const std::exception&)
    {
        return "none";
    }
}

struct Line
{
    std::string id;
    std::string engine;
    std::string dtype;
};

void emit(const Line& line,
          std::string_view outcome,
          size_t stray,
          size_t mismatches,
          const std::string& extra = "")
{
    std::cout << "TAILREPRO case=" << line.id << " arch=" << archToken()
              << " engine=" << line.engine << " dtype=" << line.dtype << " outcome=" << outcome
              << " stray=" << stray << " mismatches=" << mismatches << (extra.empty() ? "" : " ")
              << extra << '\n';
}

/// @p text with its double quotes turned to single quotes, for a quoted TAILREPRO value.
std::string singleQuoted(std::string text)
{
    std::replace(text.begin(), text.end(), '"', '\'');
    return text;
}

/// The matcher options the engine's selection uses.
bwd::MatchOptions matchOptionsOf(std::string_view engine)
{
    return engine == SPLIT_ENGINE ? bwd::SPLIT_MATCH_OPTIONS : bwd::MatchOptions{};
}

// ---------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------

/// One buffer: a plain hipMalloc, or an EndGuardedAllocation.
class TailMem
{
public:
    TailMem(size_t bytes, bool guarded)
        : _bytes(bytes)
    {
        if(guarded)
        {
            _guarded = std::make_unique<EndGuardedAllocation>(bytes);
        }
        else
        {
            _plain = std::make_unique<DeviceBuffer>(bytes);
        }
    }

    void* get() const
    {
        return _guarded ? _guarded->get() : _plain->get();
    }

    template <typename V>
    void upload(const std::vector<V>& values)
    {
        ASSERT_EQ(values.size() * sizeof(V), _bytes);
        uploadBytes(get(), values.data(), _bytes);
    }

    void fill(unsigned char byte) const
    {
        fillBytes(get(), byte, _bytes);
    }

    template <typename V>
    std::vector<V> download() const
    {
        std::vector<V> values(_bytes / sizeof(V));
        downloadBytes(values.data(), get(), _bytes);
        return values;
    }

private:
    size_t _bytes;
    std::unique_ptr<EndGuardedAllocation> _guarded;
    std::unique_ptr<DeviceBuffer> _plain;
};

// ---------------------------------------------------------------------------
// Graph
// ---------------------------------------------------------------------------

/// The tensors' places: viewsOf(c), then the case's edits.
BwdViews viewsOfCase(const TailCase& t)
{
    auto views = viewsOf(t.c);
    if(t.arrange)
    {
        t.arrange(views);
    }
    return views;
}

SdpaBwdSpec tailSpecOf(const TailCase& t, const BwdViews& views)
{
    const auto& c = t.c;
    SdpaBwdSpec spec;
    spec.dtype = c.dtype;
    spec.batch = c.batch;
    spec.heads = c.heads;
    spec.kvHeads = c.kvHeads;
    spec.seqQ = c.seqQ;
    spec.seqKv = c.seqKv;
    spec.headDimQk = c.headDim;
    spec.headDimV = c.valueDim();
    spec = spec.withEdit([=](SdpaBwdGraph& g) {
        const std::array<std::pair<const char*, const TensorView*>, 9> operands{
            {{"q", &views.q},
             {"k", &views.k},
             {"v", &views.v},
             {"o", &views.o},
             {"do", &views.dO},
             {"stats", &views.stats},
             {"dq", &views.dq},
             {"dk", &views.dk},
             {"dv", &views.dv}}};
        for(const auto& [name, view] : operands)
        {
            g.tensor(name).strides.assign(view->strides.begin(), view->strides.end());
        }
    });
    const auto scale = static_cast<float>(c.scale());
    spec = spec.withEdit([=](SdpaBwdGraph& g) { g.attributes.attnScaleValue = scale; });
    if(c.padded())
    {
        spec = spec.withEdit([](SdpaBwdGraph& g) { addSeqLens(g); });
    }
    if(!t.dqTable.empty())
    {
        const auto multiplier = t.dqMultiplier;
        spec = spec.withEdit([=](SdpaBwdGraph& g) { addRagged(g, "dq", multiplier); });
    }
    return spec;
}

/// What the shared matcher says about the graph, for a DECLINED line.
std::string matcherVerdict(std::string_view engine, const SdpaBwdSpec& spec)
{
    const auto verdict = matchSdpaBwdSpec(spec, matchOptionsOf(engine));
    if(const auto* decline = std::get_if<bwd::Decline>(&verdict))
    {
        return "matcher_declines=\"" + singleQuoted(decline->cause + ": " + decline->detail) + "\"";
    }
    return "matcher_declines=no(graph_match_or_engine_declined)";
}

/// One matcher-only line of a host case; @p decline is null when the matcher accepts.
void emitHostMatcher(const TailCase& t, std::string_view engine, const bwd::Decline* decline)
{
    std::cout << "TAILREPRO case=" << t.id << " arch=host engine=" << engineToken(engine)
              << " dtype=" << dtypeToken(t.c.dtype)
              << " outcome=" << (decline == nullptr ? "MATCHER_ACCEPTS" : "MATCHER_DECLINES")
              << " stray=0 mismatches=0"
              << (decline == nullptr
                      ? std::string()
                      : " detail=\"" + singleQuoted(decline->cause + ": " + decline->detail) + "\"")
              << '\n';
}

// ---------------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------------

/// Marks the elements of @p buffer that @p view addresses.
void markLogical(std::vector<bool>& mask, const TensorView& view)
{
    for(int64_t b = 0; b < view.dims[0]; ++b)
    {
        for(int64_t h = 0; h < view.dims[1]; ++h)
        {
            for(int64_t s = 0; s < view.rowsOf(b); ++s)
            {
                for(int64_t e = 0; e < view.dims[3]; ++e)
                {
                    mask[static_cast<size_t>(view.offset + view.startOf(b) + h * view.strides[1]
                                             + s * view.strides[2] + e * view.strides[3])]
                        = true;
                }
            }
        }
    }
}

template <typename T>
bool isSentinel(const T& value)
{
    std::array<unsigned char, sizeof(T)> bytes{};
    std::memcpy(bytes.data(), &value, sizeof(T));
    return std::all_of(
        bytes.begin(), bytes.end(), [](unsigned char byte) { return byte == SENTINEL_BYTE; });
}

/// The in-scope elements of @p got that miss the tolerance of the largest in-scope reference.
size_t countMisses(const std::vector<double>& got,
                   const std::vector<double>& expected,
                   const std::vector<bool>& inScope,
                   double tolerance)
{
    double largest = 0.0;
    for(size_t i = 0; i < expected.size(); ++i)
    {
        largest = inScope[i] ? std::max(largest, std::abs(expected[i])) : largest;
    }
    const double bound = tolerance * largest;
    size_t misses = 0;
    for(size_t i = 0; i < expected.size(); ++i)
    {
        if(!inScope[i])
        {
            continue;
        }
        const double error = std::isfinite(got[i]) ? std::abs(got[i] - expected[i])
                                                   : std::numeric_limits<double>::infinity();
        misses += error > bound ? 1U : 0U;
    }
    return misses;
}

// ---------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------

template <typename T>
void runTail(std::string_view engine, const TailCase& t)
{
    const auto& c = t.c;
    const Line line{t.id, engineToken(engine), dtypeToken(c.dtype)};
    const auto arch = archToken();

    const auto views = viewsOfCase(t);
    const auto spec = tailSpecOf(t, views);
    const auto builder = buildSdpaBwdGraph(spec);
    const auto graph = wrap(builder);

    core::Container container;
    auto& manager = container.getEngineManager();
    Handle handle;
    const auto engineId = idOf(engine);
    const auto applicable = manager.getApplicableEngineIds(handle, graph);
    if(std::find(applicable.begin(), applicable.end(), engineId) == applicable.end())
    {
        emit(line, "DECLINED", 0, 0, matcherVerdict(engine, spec));
        if(t.mustServe)
        {
            ADD_FAILURE() << engine << " does not claim a control graph";
            return;
        }
        GTEST_SKIP() << engine << " does not claim this graph on this device: no matching content";
    }
    ++launchedCases;
    hipdnn_test_sdk::utilities::MockEngineConfig mockConfig;
    stubEngineId(mockConfig, engineId);
    Context context;
    try
    {
        manager.initializeExecutionContext(handle, graph, mockConfig, context);
    }
    catch(const std::exception& error)
    {
        const auto detail = singleQuoted(error.what());
        emit(line, "PLAN_FAILED", 0, 0, "detail=\"" + detail + "\"");
        ADD_FAILURE() << "the engine claims the graph but builds no plan: " << error.what();
        return;
    }
    ASSERT_TRUE(context.hasValidPlan());
    const auto& plan = context.plan();

    // Reference on dense logical tensors.
    const int64_t dqk = c.headDim;
    const int64_t dv = c.valueDim();
    const Inputs in = makeBwdInputs<T>(c);
    const auto forward = forwardOf(c, in);
    const auto oRounded = widened(roundedTo<T>(forward.o));
    const auto expected
        = backwardOf(c, in, oRounded, forward.lse, usesFlushAwareReference(arch, c.dtype));

    // Buffers.
    const auto elements = views.groupElements();
    std::vector<size_t> gradientGroups;
    for(const auto* view : {&views.dq, &views.dk, &views.dv})
    {
        if(std::find(gradientGroups.begin(), gradientGroups.end(), view->group)
           == gradientGroups.end())
        {
            gradientGroups.push_back(view->group);
        }
    }
    std::array<bool, GROUP_COUNT> gradient{};
    for(const auto group : gradientGroups)
    {
        gradient[group] = true;
    }
    const auto guardedGroupOf = [&]() -> size_t {
        switch(t.guard)
        {
        case Guard::Q:
            return views.q.group;
        case Guard::K:
            return views.k.group;
        case Guard::V:
            return views.v.group;
        case Guard::DO:
            return views.dO.group;
        default:
            return GROUP_COUNT;
        }
    };
    const size_t guardedGroup = guardedGroupOf();
    std::array<size_t, GROUP_COUNT> alloc{};
    for(size_t group = 0; group < GROUP_COUNT; ++group)
    {
        if(elements[group] == 0)
        {
            continue;
        }
        if(group == views.stats.group)
        {
            alloc[group] = elements[group];
        }
        else if(group == guardedGroup || (gradient[group] && t.roundAllocTo16))
        {
            alloc[group] = (elements[group] * sizeof(T) + 15) / 16 * 16 / sizeof(T);
        }
        else
        {
            alloc[group] = elements[group] + t.slack;
        }
    }

    const auto inputHost
        = [&](const TensorView& view, const std::vector<double>& dense, uint32_t seed) {
              std::vector<T> host(alloc[view.group], T(0.0F));
              if(t.padNoise)
              {
                  const auto noise = fillValues(host.size(), seed);
                  for(size_t i = 0; i < host.size(); ++i)
                  {
                      host[i] = T(static_cast<float>(noise[i]));
                  }
              }
              scatter(host, dense, view);
              return host;
          };
    std::vector<std::unique_ptr<TailMem>> device(GROUP_COUNT);
    for(size_t group = 0; group < GROUP_COUNT; ++group)
    {
        if(alloc[group] > 0)
        {
            device[group] = std::make_unique<TailMem>(
                alloc[group] * (group == views.stats.group ? sizeof(float) : sizeof(T)),
                group == guardedGroup);
        }
    }
    device[views.q.group]->upload(inputHost(views.q, in.q, 101U));
    device[views.k.group]->upload(inputHost(views.k, in.k, 102U));
    device[views.v.group]->upload(inputHost(views.v, in.v, 103U));
    {
        std::vector<T> oHost(alloc[views.o.group], T(0.0F));
        scatter(oHost, oRounded, views.o);
        device[views.o.group]->upload(oHost);
    }
    device[views.dO.group]->upload(inputHost(views.dO, in.dO, 104U));
    device[views.stats.group]->upload(
        statsHostOf(views.stats, forward.lse, alloc[views.stats.group]));
    ASSERT_FALSE(::testing::Test::HasFatalFailure());

    std::vector<hipdnnPluginDeviceBuffer_t> buffers = bufferListOf<T>(views, device);
    DeviceBuffer lengthsQ(c.lengthsQ.size() * sizeof(int32_t));
    DeviceBuffer lengthsKv(c.lengthsKv.size() * sizeof(int32_t));
    if(c.padded())
    {
        lengthsQ.upload(c.lengthsQ);
        lengthsKv.upload(c.lengthsKv);
        buffers.push_back({uid::SEQ_LEN_Q, lengthsQ.get()});
        buffers.push_back({uid::SEQ_LEN_KV, lengthsKv.get()});
    }
    DeviceBuffer dqTable(t.dqTable.size() * sizeof(int32_t));
    if(!t.dqTable.empty())
    {
        dqTable.upload(t.dqTable);
        buffers.push_back({uid::RAGGED_OFFSET_DQ, dqTable.get()});
    }

    const auto workspaceBytes = plan.getWorkspaceSize(handle);
    const GuardedWorkspace workspace(workspaceBytes);
    for(const auto group : gradientGroups)
    {
        device[group]->fill(SENTINEL_BYTE);
    }
    if(workspaceBytes > 0)
    {
        ASSERT_EQ(hipSuccess, hipMemset(workspace.get(), 0xFF, workspaceBytes));
    }
    ASSERT_EQ(hipSuccess, hipDeviceSynchronize());

    // A fault aborts the process: this line is then the last one printed for the case.
    emit(line, "LAUNCHING", 0, 0, "guard=" + std::to_string(static_cast<int>(t.guard)));
    try
    {
        plan.execute(
            handle, buffers.data(), static_cast<uint32_t>(buffers.size()), workspace.get());
    }
    catch(const std::exception& error)
    {
        const auto detail = singleQuoted(error.what());
        emit(line, "EXECUTE_THREW", 0, 0, "detail=\"" + detail + "\"");
        ADD_FAILURE() << "execute threw: " << error.what();
        return;
    }
    const auto synced = hipDeviceSynchronize();
    if(synced != hipSuccess)
    {
        emit(line, "FAULT", 0, 0, std::string("hip_error=") + hipGetErrorName(synced));
        ADD_FAILURE() << "the launch did not complete: " << hipGetErrorString(synced);
        return;
    }

    // Strays.
    size_t strayGap = 0;
    size_t strayEnd = 0;
    size_t strayBytes = 0;
    std::ostringstream byGroup;
    std::ostringstream firstStray;
    std::array<std::vector<T>, GROUP_COUNT> host;
    for(const auto group : gradientGroups)
    {
        host[group] = device[group]->template download<T>();
        std::vector<bool> mask(host[group].size(), false);
        std::string label;
        for(const auto& [name, view] : {std::pair<const char*, const TensorView*>{"dq", &views.dq},
                                        {"dk", &views.dk},
                                        {"dv", &views.dv}})
        {
            if(view->group == group)
            {
                markLogical(mask, *view);
                label += label.empty() ? name : std::string("+") + name;
            }
        }
        // The first element past the last addressed one.
        size_t end = 0;
        for(size_t i = 0; i < mask.size(); ++i)
        {
            end = mask[i] ? i + 1 : end;
        }
        size_t groupStray = 0;
        for(size_t i = 0; i < host[group].size(); ++i)
        {
            if(mask[i] || isSentinel(host[group][i]))
            {
                continue;
            }
            ++groupStray;
            (i < end ? strayGap : strayEnd) += 1;
            std::array<unsigned char, sizeof(T)> bytes{};
            std::memcpy(bytes.data(), &host[group][i], sizeof(T));
            strayBytes += static_cast<size_t>(
                std::count_if(bytes.begin(), bytes.end(), [](unsigned char byte) {
                    return byte != SENTINEL_BYTE;
                }));
            if(firstStray.tellp() == 0)
            {
                firstStray << label << "@" << i;
            }
        }
        byGroup << (byGroup.tellp() == 0 ? "" : ",") << label << ":" << groupStray;
    }
    const size_t stray = t.count == Count::END ? strayEnd : strayGap + strayEnd;

    // Logical values.
    const double tolerance = toleranceOf(c.dtype);
    const auto missesOf = [&](const TensorView& view,
                              const std::vector<double>& want,
                              bool queryAxis,
                              int64_t heads,
                              int64_t width) {
        return countMisses(
            gather(host[view.group], view), want, scopeOf(c, queryAxis, heads, width), tolerance);
    };
    const size_t missDq = missesOf(views.dq, expected.dq, true, c.heads, dqk);
    const size_t missDk = missesOf(views.dk, expected.dk, false, c.kvHeads, dqk);
    const size_t missDv = missesOf(views.dv, expected.dv, false, c.valueHeadCount(), dv);
    const size_t mismatches = missDq + missDk + missDv;

    std::string outcome = "CLEAN";
    if(stray > 0 && mismatches > 0)
    {
        outcome = "STRAY_AND_MISMATCH";
    }
    else if(stray > 0)
    {
        outcome = "STRAY_BYTES";
    }
    else if(mismatches > 0)
    {
        outcome = "LOGICAL_MISMATCH";
    }
    const size_t workspaceGuardOverwritten = workspace.overwrittenGuardBytes();
    std::ostringstream extra;
    extra << "stray_gap=" << strayGap << " stray_end=" << strayEnd << " stray_bytes=" << strayBytes
          << " stray_by=" << byGroup.str() << " mm_dq=" << missDq << " mm_dk=" << missDk
          << " mm_dv=" << missDv
          << " first_stray=" << (firstStray.tellp() == 0 ? "none" : firstStray.str())
          << " workspace_guard_overwritten=" << workspaceGuardOverwritten;
    emit(line, outcome, stray, mismatches, extra.str());

    EXPECT_EQ(stray, 0U) << t.id << ": gradient bytes outside the logical elements were written";
    EXPECT_EQ(mismatches, 0U) << t.id << ": logical gradient elements differ from the reference";
    EXPECT_EQ(workspaceGuardOverwritten, 0U)
        << t.id << ": launch wrote past the " << workspaceBytes << "-byte workspace it reported";
}

void runTailCase(std::string_view engine, const TailCase& t)
{
    switch(t.c.dtype)
    {
    case DataType::HALF:
        runTail<hipdnn_data_sdk::types::half>(engine, t);
        break;
    case DataType::BFLOAT16:
        runTail<hipdnn_data_sdk::types::bfloat16>(engine, t);
        break;
    default:
        runTail<float>(engine, t);
        break;
    }
}

// ---------------------------------------------------------------------------
// Cases
// ---------------------------------------------------------------------------

/// The head dims of the R1 and R2 cases: every residue class mod 8 that matters (1, 3, 7: a
/// single live element or a single missing one in a 16-bit chunk; 9, 15, 17, 31, 33, 63, 65: a
/// chunk boundary one off; 100, 130, 250: the shipped odd-pad shapes).
const std::vector<int64_t>& tailHeadDims()
{
    static const std::vector<int64_t> s_dims{1, 3, 7, 9, 15, 17, 31, 33, 63, 65, 100, 130, 250};
    return s_dims;
}

/// The fp32 head dims of the R4 cases: one per residue 1..4 mod 8, whose rows are four elements
/// shorter than the kernels' eight-element chunk.
const std::vector<int64_t>& overReadHeadDims()
{
    static const std::vector<int64_t> s_dims{17, 18, 19, 20};
    return s_dims;
}

/// B=1, H=2, Sq=Skv=64, D=@p headDim; head-major, rows a whole 16-byte vector apart (D=100: pitch
/// 104, strides [13312, 6656, 104, 1]).
TailCase baseCase(std::string id, DataType dtype, int64_t headDim)
{
    TailCase t;
    t.id = std::move(id);
    t.c.dtype = dtype;
    t.c.batch = 1;
    t.c.heads = 2;
    t.c.kvHeads = 2;
    t.c.seqQ = 64;
    t.c.seqKv = 64;
    t.c.headDim = headDim;
    return t;
}

/// R1: a gap at columns D..pitch-1 of every row, and TailCase::slack elements past each
/// gradient's last addressed element, all pre-filled with the sentinel.
TailCase r1(DataType dtype, int64_t headDim)
{
    return baseCase("R1_D" + std::to_string(headDim), dtype, headDim);
}

/// R2 (case B): each gradient's allocation ends at the 16-byte granule that holds its last
/// logical element, so the sentinel after that element lies in the same 16-byte block and the
/// store must leave it unchanged. Only strays past the last addressed element are counted.
TailCase r2(DataType dtype, int64_t headDim)
{
    auto t = baseCase("R2_D" + std::to_string(headDim), dtype, headDim);
    t.count = Count::END;
    t.roundAllocTo16 = true;
    return t;
}

/// R6: dQ alone ragged, two batches of 3 rows at pitch 104, batch 1 at element 312. A
/// multiplier of @p multiplier scales the offset table, so the table holds 312 / multiplier.
/// D=100 is the case, D=96 the control.
TailCase r6(DataType dtype, int64_t headDim, int64_t multiplier)
{
    auto t = baseCase(
        "R6_D" + std::to_string(headDim) + "_M" + std::to_string(multiplier), dtype, headDim);
    t.c.batch = 2;
    t.c.heads = 1;
    t.c.kvHeads = 1;
    t.c.seqQ = 3;
    t.c.seqKv = 3;
    t.c.lengthsQ = {3, 3};
    t.c.lengthsKv = {3, 3};
    constexpr int64_t BATCH_ELEMENTS = 312;
    const auto second = static_cast<int32_t>(BATCH_ELEMENTS / multiplier);
    t.dqTable = {0, second, 2 * second};
    t.dqMultiplier = multiplier;
    t.arrange = [](BwdViews& views) {
        views.dq.strides = {BATCH_ELEMENTS, BATCH_ELEMENTS, 104, 1};
        views.dq.batchStart = {0, BATCH_ELEMENTS};
        views.dq.batchRows = {3, 3};
        views.dq.offset = 0;
    };
    return t;
}

/// The aligned control: D=128 (16-bit) or D=32 (fp32), no gap.
TailCase control(DataType dtype)
{
    const int64_t headDim = dtype == DataType::FLOAT ? CONTROL_FP32_HEAD_DIM : 128;
    auto t = baseCase("C0_D" + std::to_string(headDim), dtype, headDim);
    t.mustServe = true;
    return t;
}

const char* guardToken(Guard guard)
{
    switch(guard)
    {
    case Guard::Q:
        return "Q";
    case Guard::K:
        return "K";
    case Guard::V:
        return "V";
    case Guard::DO:
        return "DO";
    default:
        return "none";
    }
}

/// R4: fp32, [1, 1, 64, D] on the viewsOf layout (rows a whole 16-byte vector apart, so D=17..19
/// rows are not contiguous); @p guard's tensor ends at an unmapped page. D=32 is the aligned
/// control.
TailCase r4(Guard guard, int64_t headDim)
{
    TailCase t;
    t.id = std::string(headDim == CONTROL_FP32_HEAD_DIM ? "R4ctl" : "R4") + guardToken(guard) + "_D"
           + std::to_string(headDim);
    t.c.dtype = DataType::FLOAT;
    t.c.batch = 1;
    t.c.heads = 1;
    t.c.kvHeads = 1;
    t.c.seqQ = 64;
    t.c.seqKv = 64;
    t.c.headDim = headDim;
    t.guard = guard;
    t.mustServe = headDim == CONTROL_FP32_HEAD_DIM;
    return t;
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// "Suite.Test" of the running test, for the lines of a case that never reaches runTail().
std::string currentTestToken()
{
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    return std::string(info->test_suite_name()) + "." + info->name();
}

class TailBase : public FlydslSdpaBwdDevice
{
protected:
    explicit TailBase(const std::vector<std::string_view>& ops)
        : FlydslSdpaBwdDevice(ops)
    {
    }

    void SetUp() override
    {
        FlydslSdpaBwdDevice::SetUp();
        if(IsSkipped())
        {
            std::cout << "TAILREPRO case=" << currentTestToken() << " arch=" << archToken()
                      << " engine=- dtype=- outcome=SKIPPED stray=0 mismatches=0 "
                         "reason=\"engine objects absent for this device or no device\""
                      << '\n';
        }
    }
};

/// Fails the running suite when a device of one of @p arches launched no case of @p engine, and
/// this install ships every one of @p ops for that device (a floor arch this install does not
/// stage, as in a multi-arch build with fewer shards, has nothing to launch).
void requireLaunched(std::string_view engine,
                     const std::vector<std::string_view>& ops,
                     std::initializer_list<std::string_view> arches)
{
    const auto arch = archToken();
    const bool floorArch = std::any_of(arches.begin(), arches.end(), [&](std::string_view prefix) {
        return arch.rfind(prefix, 0) == 0;
    });
    if(!floorArch || launchedCases != 0)
    {
        return;
    }
    const bool ships = std::all_of(
        ops.begin(), ops.end(), [](std::string_view op) { return flydslShipsForThisDevice(op); });
    if(ships)
    {
        ADD_FAILURE() << "no " << engine << " R1/R2 case launched on " << arch
                      << ": every case skipped or was declined";
    }
}

/// A head dim and a dtype.
struct TailParam
{
    int64_t headDim;
    DataType dtype;
};

std::string tailParamName(const ::testing::TestParamInfo<TailParam>& info)
{
    return "D" + std::to_string(info.param.headDim) + "_"
           + (info.param.dtype == DataType::HALF ? "F16" : "Bf16");
}

std::vector<TailParam> tailParams()
{
    std::vector<TailParam> params;
    for(const auto dtype : {DataType::HALF, DataType::BFLOAT16})
    {
        for(const auto headDim : tailHeadDims())
        {
            params.push_back({headDim, dtype});
        }
    }
    return params;
}

/// R1 and R2 of one engine. TearDownTestSuite fails the suite when a device of the engine's floor
/// arches launches none of its cases, so skips cannot hide a lost engine there.
class TestGpuFlydslSdpaBwdTailSplit : public TailBase,
                                      public ::testing::WithParamInterface<TailParam>
{
protected:
    TestGpuFlydslSdpaBwdTailSplit()
        : TailBase(SPLIT_OPS)
    {
    }

    static void SetUpTestSuite()
    {
        launchedCases = 0;
    }

    static void TearDownTestSuite()
    {
        requireLaunched(SPLIT_ENGINE, SPLIT_OPS, {"gfx950", "gfx942"});
    }
};

class TestGpuFlydslSdpaBwdTailMerged : public TailBase,
                                       public ::testing::WithParamInterface<TailParam>
{
protected:
    TestGpuFlydslSdpaBwdTailMerged()
        : TailBase(MERGED_OPS)
    {
    }

    static void SetUpTestSuite()
    {
        launchedCases = 0;
    }

    static void TearDownTestSuite()
    {
        requireLaunched(MERGED_ENGINE, MERGED_OPS, {"gfx950", "gfx942", "gfx90a"});
    }
};

class TestGpuFlydslSdpaBwdTailRaggedSplit : public TailBase
{
protected:
    TestGpuFlydslSdpaBwdTailRaggedSplit()
        : TailBase(SPLIT_OPS)
    {
    }
};

class TestGpuFlydslSdpaBwdTailRaggedMerged : public TailBase
{
protected:
    TestGpuFlydslSdpaBwdTailRaggedMerged()
        : TailBase(MERGED_OPS)
    {
    }
};

class TestGpuFlydslSdpaBwdTailControlSplit : public TailBase
{
protected:
    TestGpuFlydslSdpaBwdTailControlSplit()
        : TailBase(SPLIT_OPS)
    {
    }
};

class TestGpuFlydslSdpaBwdTailControlMerged : public TailBase
{
protected:
    TestGpuFlydslSdpaBwdTailControlMerged()
        : TailBase(MERGED_OPS)
    {
    }
};

/// A guarded input and a head dim.
struct GuardParam
{
    Guard guard;
    int64_t headDim;
};

std::string guardParamName(const ::testing::TestParamInfo<GuardParam>& info)
{
    return std::string("Guarded") + guardToken(info.param.guard) + "_D"
           + std::to_string(info.param.headDim);
}

/// The R4 cases: each runs alone (a fault kills the process), on an unmapped page's edge.
/// Select one with --gtest_filter=Standard/TestGpuFlydslSdpaBwdTailOverRead.R4FloatOverRead/<name>;
/// D = 17..20 are the over-read shapes and D = 32 the aligned control.
class TestGpuFlydslSdpaBwdTailOverRead : public TailBase,
                                         public ::testing::WithParamInterface<GuardParam>
{
protected:
    TestGpuFlydslSdpaBwdTailOverRead()
        : TailBase(SPLIT_OPS)
    {
    }

    void SetUp() override
    {
        TailBase::SetUp();
        if(!IsSkipped() && !endGuardedAllocationsAreGuarded())
        {
            std::cout << "TAILREPRO case=" << currentTestToken() << " arch=" << archToken()
                      << " engine=- dtype=- outcome=SKIPPED stray=0 mismatches=0 "
                         "reason=\"device has no virtual memory management: no unmapped page\""
                      << '\n';
            GTEST_SKIP() << "no virtual memory management: no unmapped page to fault on";
        }
    }
};

// ---------------------------------------------------------------------------
// R1 and R2. A case skips when the engine ships no objects for the device or the engine does
// not claim an undeclared head dim; a gfx950 or gfx942 device (split) or gfx950 device (merged)
// that launches no R1/R2 case fails the suite.
// ---------------------------------------------------------------------------

TEST_P(TestGpuFlydslSdpaBwdTailSplit, R1GapSentinel)
{
    runTailCase(SPLIT_ENGINE, r1(GetParam().dtype, GetParam().headDim));
}

TEST_P(TestGpuFlydslSdpaBwdTailSplit, R2EndOfAllocationSameBlock)
{
    runTailCase(SPLIT_ENGINE, r2(GetParam().dtype, GetParam().headDim));
}

TEST_P(TestGpuFlydslSdpaBwdTailMerged, R1GapSentinel)
{
    runTailCase(MERGED_ENGINE, r1(GetParam().dtype, GetParam().headDim));
}

TEST_P(TestGpuFlydslSdpaBwdTailMerged, R2EndOfAllocationSameBlock)
{
    runTailCase(MERGED_ENGINE, r2(GetParam().dtype, GetParam().headDim));
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuFlydslSdpaBwdTailSplit,
                         ::testing::ValuesIn(tailParams()),
                         tailParamName);
INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuFlydslSdpaBwdTailMerged,
                         ::testing::ValuesIn(tailParams()),
                         tailParamName);

// ---------------------------------------------------------------------------
// R6: dQ ragged with whole-token origins, at multiplier 8 and 1 (device)
// ---------------------------------------------------------------------------

TEST_F(TestGpuFlydslSdpaBwdTailRaggedSplit, R6RaggedDqD100AlignedF16)
{
    runTailCase(SPLIT_ENGINE, r6(DataType::HALF, 100, 8));
}

TEST_F(TestGpuFlydslSdpaBwdTailRaggedSplit, R6RaggedDqD96ControlAlignedF16)
{
    runTailCase(SPLIT_ENGINE, r6(DataType::HALF, 96, 8));
}

TEST_F(TestGpuFlydslSdpaBwdTailRaggedMerged, R6RaggedDqD100AlignedF16)
{
    runTailCase(MERGED_ENGINE, r6(DataType::HALF, 100, 8));
}

TEST_F(TestGpuFlydslSdpaBwdTailRaggedMerged, R6RaggedDqD96ControlAlignedF16)
{
    runTailCase(MERGED_ENGINE, r6(DataType::HALF, 96, 8));
}

TEST_F(TestGpuFlydslSdpaBwdTailRaggedSplit, R6RaggedDqD100MultiplierOneF16)
{
    runTailCase(SPLIT_ENGINE, r6(DataType::HALF, 100, 1));
}

TEST_F(TestGpuFlydslSdpaBwdTailRaggedMerged, R6RaggedDqD100MultiplierOneF16)
{
    runTailCase(MERGED_ENGINE, r6(DataType::HALF, 100, 1));
}

// ---------------------------------------------------------------------------
// Controls (device)
// ---------------------------------------------------------------------------

TEST_F(TestGpuFlydslSdpaBwdTailControlSplit, C0ControlD128F16)
{
    runTailCase(SPLIT_ENGINE, control(DataType::HALF));
}

TEST_F(TestGpuFlydslSdpaBwdTailControlSplit, C0ControlD128Bf16)
{
    runTailCase(SPLIT_ENGINE, control(DataType::BFLOAT16));
}

TEST_F(TestGpuFlydslSdpaBwdTailControlSplit, C0ControlD32F32)
{
    runTailCase(SPLIT_ENGINE, control(DataType::FLOAT));
}

TEST_F(TestGpuFlydslSdpaBwdTailControlMerged, C0ControlD128F16)
{
    runTailCase(MERGED_ENGINE, control(DataType::HALF));
}

TEST_F(TestGpuFlydslSdpaBwdTailControlMerged, C0ControlD128Bf16)
{
    runTailCase(MERGED_ENGINE, control(DataType::BFLOAT16));
}

// ---------------------------------------------------------------------------
// R4: the fp32 over-read. One test per process: filter on the exact name.
// ---------------------------------------------------------------------------

TEST_P(TestGpuFlydslSdpaBwdTailOverRead, R4FloatOverRead)
{
    runTailCase(SPLIT_ENGINE, r4(GetParam().guard, GetParam().headDim));
}

std::vector<GuardParam> guardParams(const std::vector<int64_t>& headDims)
{
    std::vector<GuardParam> params;
    for(const auto guard : {Guard::Q, Guard::K, Guard::V, Guard::DO})
    {
        for(const auto headDim : headDims)
        {
            params.push_back({guard, headDim});
        }
    }
    return params;
}

std::vector<int64_t> overReadAndControlHeadDims()
{
    auto dims = overReadHeadDims();
    dims.push_back(CONTROL_FP32_HEAD_DIM);
    return dims;
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuFlydslSdpaBwdTailOverRead,
                         ::testing::ValuesIn(guardParams(overReadAndControlHeadDims())),
                         guardParamName);

// ---------------------------------------------------------------------------
// Host only: the shared matcher
// ---------------------------------------------------------------------------

/// Every launched case's graph, through the shared matcher alone (no device): a decline here is
/// a finding about the case, not about the kernels.
TEST(TestFlydslSdpaBwdTailHost, CaseGraphsAreAcceptedBySharedMatcher)
{
    std::vector<TailCase> cases;
    for(const auto dtype : {DataType::HALF, DataType::BFLOAT16})
    {
        for(const auto headDim : tailHeadDims())
        {
            cases.push_back(r1(dtype, headDim));
            cases.push_back(r2(dtype, headDim));
        }
        cases.push_back(control(dtype));
    }
    cases.push_back(control(DataType::FLOAT));
    cases.push_back(r6(DataType::HALF, 100, 8));
    cases.push_back(r6(DataType::HALF, 96, 8));
    cases.push_back(r6(DataType::HALF, 100, 1));
    cases.push_back(r6(DataType::HALF, 96, 1));
    for(const auto& param : guardParams(overReadAndControlHeadDims()))
    {
        cases.push_back(r4(param.guard, param.headDim));
    }
    for(const auto& t : cases)
    {
        const auto spec = tailSpecOf(t, viewsOfCase(t));
        for(const auto engine : {SPLIT_ENGINE, MERGED_ENGINE})
        {
            if(engine == MERGED_ENGINE && t.c.dtype == DataType::FLOAT)
            {
                continue;
            }
            const auto verdict = matchSdpaBwdSpec(spec, matchOptionsOf(engine));
            const auto* decline = std::get_if<bwd::Decline>(&verdict);
            emitHostMatcher(t, engine, decline);
            EXPECT_EQ(decline, nullptr) << t.id << " on the " << engine << " matcher";
        }
    }
}

/// dQ ragged at multiplier 1 is served: its batch origins 0, 312 and 624 are whole tokens
/// (3 rows at pitch 104) and keep the 16-byte alignment, which is all the matcher asks of the
/// multiplier (at least 1).
TEST(TestFlydslSdpaBwdTailHost, RaggedDqWithMultiplierOneIsServed)
{
    for(const int64_t headDim : {100, 96})
    {
        const auto t = r6(DataType::HALF, headDim, 1);
        EXPECT_EQ(t.dqMultiplier, 1);
        EXPECT_EQ((std::vector<int32_t>{0, 312, 624}), t.dqTable);
        const auto spec = tailSpecOf(t, viewsOfCase(t));
        for(const auto engine : {SPLIT_ENGINE, MERGED_ENGINE})
        {
            const auto verdict = matchSdpaBwdSpec(spec, matchOptionsOf(engine));
            const auto* decline = std::get_if<bwd::Decline>(&verdict);
            emitHostMatcher(t, engine, decline);
            EXPECT_EQ(decline, nullptr) << t.id << " on the " << engine << " matcher";
        }
    }
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
