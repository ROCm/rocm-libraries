// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HKP_TEST_GFX950_CONV_WGRAD_AOT)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/Utilities.hpp>
#include <hipdnn_frontend/attributes/ConvolutionWgradAttributes.hpp>
#include <hipdnn_frontend/attributes/TensorAttributes.hpp>
#include <hipdnn_frontend/knob/KnobSetting.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>

#include "../IntegrationGraphVerificationHarness.hpp"
#include "IngestorIntegrationSupport.hpp"

/// @file IntegrationGpuGfx950ConvWgrad.cpp
/// hipkernel:Gfx950ConvWgradAot end to end on the GPU: builds a backward-filter (wgrad)
/// graph through the hipDNN frontend, pins a plan on this engine with explicit knobs (so
/// the heuristic's own ranking cannot hide a wrong pick), executes it, and checks the
/// result against CpuReferenceGraphExecutor (ConvolutionWrwAttributes is already wired
/// into it -- no hand-written reference is needed). Every case runs once per packaged
/// dtype (fp16 and bf16).
///
/// The cases cover each plan shape the engine builds: a single-stage implicit-GEMM kernel
/// writing dW directly; a two-stage implicit-GEMM pipeline (an f32-atomic-add kernel into
/// a scratch workspace, then direct_wgrad_reduce folds its replicas and casts into dW); a
/// grouped implicit-GEMM problem; the folded direct
/// pipelines (a kernel that stores partial slots into a scratch workspace, then
/// direct_wgrad_fold sums them into dW) for a depthwise shape and, on a grouped shape with
/// eight channels per group, for the gather and grouped-MFMA families; and
/// direct_wgrad_tiled in each mode the catalog ships -- dw16 (the kernel stores the
/// native-width dW itself) and the two wide-dW modes (the kernel adds, or with one_split
/// stores, fp32 into a zeroed workspace, and the one-replica direct_wgrad_reduce casts it
/// into dW). A capture case runs execute() under a HIP graph and replays it, which the
/// UED's supports_graph_capture note rests on. The NCHW cases hold dY, X or dW packed NCHW
/// (dW as KCYX), which the engine runs through NHWC copies in the workspace: among them the
/// fused ConvNchwTail on a KCYX dW and the 16-byte transpose tiles, alone and inside the
/// merged ConvNchwPrep launch. A filter covering its whole unpadded NCHW X runs as a 1x1
/// conv on C * H * W channels. A batch past the i32 kernel ABI runs as batch slices into one
/// accumulator, or into slabs of their own, in each family that slices, checked on inputs
/// whose dW is exact.
///
/// Every case runs its plan twice. The first run uses the harness's own buffers, with the
/// workspace poisoned before the execute, so a plan that forgot to zero or fully overwrite
/// its scratch fails instead of passing on a freshly allocated (and incidentally zero)
/// buffer. The second run binds dW and the workspace to buffers of their exact size plus a
/// trailing guard region, all filled with a poison pattern, and checks the result again and
/// that no guard byte changed: a kernel writing past the end of either buffer (an fp32 store
/// into the 2-byte dW, say) fails there.
namespace hip_kernel_provider::kernel_ingestor_engine::integration
{

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;
using namespace hip_kernel_provider::test_utilities;

namespace
{

constexpr const char* ENGINE_NAME = "hipkernel:Gfx950ConvWgradAot";
constexpr const char* ARCH = "gfx950";

constexpr const char* KERNEL_FAMILY_KNOB = "kernel_family";
constexpr const char* SPLIT_K_KNOB = "split_k";
constexpr const char* TWO_STAGE_KNOB = "two_stage";
constexpr const char* DW16_KNOB = "dw16";
constexpr const char* ONE_SPLIT_KNOB = "one_split";
/// Only direct_wgrad_gather instances carry gather_grouped=1, and only
/// direct_wgrad_grouped_mfma ones a nonzero wave_q4, so each knob pins its family.
constexpr const char* GATHER_GROUPED_KNOB = "gather_grouped";
constexpr const char* WAVE_Q4_KNOB = "wave_q4";
/// The engine's 16-bit atomic opt-out: 1 only on single-stage split-K instances (the packed
/// 16-bit atomic into dW); a pin of 0 keeps every other instance, helpers included.
constexpr const char* ATOMIC_16BIT_KNOB = "atomic_16bit_split_k";
constexpr const char* WS_REPLICAS_KNOB = "ws_replicas";
/// A label-carried (c2b) instance's catalog ordinal: pinning it (with the direct family)
/// pins that one instance.
constexpr const char* ORDINAL_KNOB = "threads";
/// two_stage 2: the ws-store twins, whose K-slice s plain-stores into workspace slab s.
constexpr int64_t TWO_STAGE_WS_STORE = 2;
constexpr int64_t IMPLICIT_GEMM_FAMILY = 0;
constexpr int64_t DIRECT_FAMILY = 1;

constexpr int64_t DY_UID = 1;
constexpr int64_t X_UID = 2;
constexpr int64_t DW_UID = 3;

/// The poison byte of workspaces, guarded dW buffers and guard regions. Repeated, it reads
/// as a large finite value at every width the engine's buffers hold (fp32 0x7B7B7B7B,
/// fp16/bf16 0x7B7B), so a plan that accumulates onto it instead of zeroing first, or
/// leaves part of dW unwritten, fails the comparison. (A pattern such as 0xAA reads as a
/// tiny fp32 or bf16 value and would hide a missing zero-fill.)
constexpr unsigned char POISON = 0x7B;
/// Bytes of guard after each guarded buffer.
constexpr size_t GUARD_BYTES = 4096;

/// A device buffer of @p bytes followed by GUARD_BYTES of guard, all poisoned.
class GuardedDeviceBuffer
{
public:
    GuardedDeviceBuffer(size_t bytes, hipStream_t stream)
        : _bytes(bytes)
        , _storage(bytes + GUARD_BYTES)
    {
        EXPECT_EQ(hipMemsetAsync(_storage.get(), POISON, bytes + GUARD_BYTES, stream), hipSuccess);
        EXPECT_EQ(hipStreamSynchronize(stream), hipSuccess);
    }

    void* get() const
    {
        return _storage.get();
    }

    /// How many guard bytes no longer hold the poison byte.
    size_t corruptedGuardBytes() const
    {
        std::vector<unsigned char> guard(GUARD_BYTES);
        EXPECT_EQ(hipMemcpy(guard.data(),
                            static_cast<const char*>(_storage.get()) + _bytes,
                            GUARD_BYTES,
                            hipMemcpyDeviceToHost),
                  hipSuccess);
        size_t corrupted = 0;
        for(const auto byte : guard)
        {
            corrupted += byte != POISON ? 1 : 0;
        }
        return corrupted;
    }

private:
    size_t _bytes;
    hipdnn_data_sdk::utilities::Workspace<> _storage;
};

struct WgradProblem
{
    int64_t n = 2;
    int64_t c = 32;
    int64_t k = 32;
    int64_t hi = 14;
    int64_t wi = 14;
    int64_t y = 3;
    int64_t x = 3;
    int64_t strideH = 1;
    int64_t strideW = 1;
    int64_t padH = 1;
    int64_t padW = 1;
    int64_t dilationH = 1;
    int64_t dilationW = 1;
    // hipDNN carries no group attribute: groups = X's channels / dW dims[1].
    int64_t groups = 1;

    int64_t cpg() const
    {
        return c / groups;
    }
    int64_t ho() const
    {
        return (hi + 2 * padH - dilationH * (y - 1) - 1) / strideH + 1;
    }
    int64_t wo() const
    {
        return (wi + 2 * padW - dilationW * (x - 1) - 1) / strideW + 1;
    }
    /// dW[k,c,r,s] sums one term per (n, output pixel): the tolerance budget a K-term sum
    /// needs, in epsilons.
    float termCount() const
    {
        return static_cast<float>(n * ho() * wo());
    }
};

/// Which of dY, X and dW a graph stores packed NCHW (dW as KCYX) rather than NHWC.
using NchwOperands = std::array<bool, 3>;

/// @p alignment is each tensor's declared byte alignment; anything but 16 makes the graph
/// need graph schema 1.3.0.
std::shared_ptr<Graph> buildWgradGraph(DataType dtype,
                                       const WgradProblem& problem,
                                       const NchwOperands& nchw = {},
                                       int64_t alignment = 16)
{
    auto graph = std::make_shared<Graph>();
    graph->set_name("gfx950_conv_wgrad")
        .set_io_data_type(dtype)
        .set_intermediate_data_type(dtype)
        .set_compute_data_type(DataType::FLOAT);

    const auto ho = problem.ho();
    const auto wo = problem.wo();
    // dY [N, K, Ho, Wo] stored NHWK (or NKHW).
    const auto dy = std::make_shared<TensorAttributes>();
    dy->set_uid(DY_UID)
        .set_name("DY")
        .set_dim({problem.n, problem.k, ho, wo})
        .set_stride(packedStrides({problem.n, problem.k, ho, wo}, nchw[0]))
        .set_data_type(dtype)
        .set_alignment(alignment);
    // X [N, C, Hi, Wi] stored NHWC (or NCHW).
    const auto x = std::make_shared<TensorAttributes>();
    x->set_uid(X_UID)
        .set_name("X")
        .set_dim({problem.n, problem.c, problem.hi, problem.wi})
        .set_stride(packedStrides({problem.n, problem.c, problem.hi, problem.wi}, nchw[1]))
        .set_data_type(dtype)
        .set_alignment(alignment);

    ConvWgradAttributes attributes;
    attributes.set_name("gfx950_conv_wgrad")
        .set_padding({problem.padH, problem.padW})
        .set_stride({problem.strideH, problem.strideW})
        .set_dilation({problem.dilationH, problem.dilationW});
    const auto dw = graph->conv_wgrad(dy, x, attributes);
    // dW [K, C/groups, Y, X] stored KYXC (or KCYX) over the group's channels.
    const auto cpg = problem.cpg();
    dw->set_uid(DW_UID)
        .set_name("DW")
        .set_dim({problem.k, cpg, problem.y, problem.x})
        .set_stride(packedStrides({problem.k, cpg, problem.y, problem.x}, nchw[2]))
        .set_output(true)
        .set_data_type(dtype)
        .set_alignment(alignment);
    return graph;
}

/// A dense shape whose only direct candidates are direct_wgrad_tiled (cpg a multiple of 8,
/// no group): the folded families bake a depthwise or small per-group channel count.
WgradProblem denseTiledProblem()
{
    WgradProblem problem;
    problem.c = 64;
    problem.k = 64;
    problem.hi = 32;
    problem.wi = 32;
    return problem;
}

/// A depthwise (cpg=kpg=1) stride-2 shape: its direct candidates are the folded depthwise
/// families.
WgradProblem depthwiseProblem()
{
    WgradProblem problem;
    problem.c = 16;
    problem.k = 16;
    problem.groups = 16;
    problem.hi = 16;
    problem.wi = 16;
    problem.strideH = 2;
    problem.strideW = 2;
    return problem;
}

/// A grouped shape with eight channels per group (cpg=kpg=8), which the gather and
/// grouped-MFMA folded families serve: their fold sums KH*KW*cpg taps per output.
WgradProblem grouped8Problem()
{
    WgradProblem problem;
    problem.c = 64;
    problem.k = 64;
    problem.groups = 8;
    return problem;
}

/// A long N*Ho*Wo reduction into a narrow dW, where the split-K resolver splits an implicit
/// instance deeply.
WgradProblem longReductionProblem()
{
    WgradProblem problem;
    problem.n = 32;
    problem.hi = 28;
    problem.wi = 28;
    problem.c = 16;
    problem.k = 16;
    return problem;
}

/// longReductionProblem() at stride 2: the same 16 x 16 x 3 x 3 dW over a reduction twice as
/// long, where each output pixel reads every other input pixel. The split-K resolver would
/// run a single-stage split-K instance on it at the degree cap
/// (TestGfx950ConvWgradGeometry.PackedAtomicDegreeOfTheErrorCases).
WgradProblem stride2LongReductionProblem()
{
    WgradProblem problem = longReductionProblem();
    problem.n = 64;
    problem.hi = 56;
    problem.wi = 56;
    problem.strideH = 2;
    problem.strideW = 2;
    return problem;
}

/// The 16-bit bits of @p value at @p dtype (round to nearest even).
uint16_t toBits(DataType dtype, float value)
{
    uint16_t bits = 0;
    if(dtype == DataType::BFLOAT16)
    {
        const hipdnn_data_sdk::types::bfloat16 rounded(value);
        static_assert(sizeof(rounded) == sizeof(bits));
        std::memcpy(&bits, &rounded, sizeof(bits));
    }
    else
    {
        const hipdnn_data_sdk::types::half rounded(value);
        static_assert(sizeof(rounded) == sizeof(bits));
        std::memcpy(&bits, &rounded, sizeof(bits));
    }
    return bits;
}

float fromBits(DataType dtype, uint16_t bits)
{
    if(dtype == DataType::BFLOAT16)
    {
        hipdnn_data_sdk::types::bfloat16 value{};
        std::memcpy(&value, &bits, sizeof(bits));
        return static_cast<float>(value);
    }
    hipdnn_data_sdk::types::half value{};
    std::memcpy(&value, &bits, sizeof(bits));
    return static_cast<float>(value);
}

/// One unit in the last place of @p exact (> 0) at @p dtype: 7 stored mantissa bits for
/// bf16, 10 for fp16 (whose normal range starts at 2^-14).
double ulpAt(DataType dtype, double exact)
{
    const bool bf16 = dtype == DataType::BFLOAT16;
    const int exponent
        = std::max(static_cast<int>(std::floor(std::log2(exact))), bf16 ? -126 : -14);
    return std::ldexp(1.0, exponent - (bf16 ? 7 : 10));
}

/// dY and X of a wgrad problem as logical NKHW / NCHW arrays of 16-bit values, and the exact
/// (fp64) dW they give, as a logical KCYX array.
struct ExactWgrad
{
    std::vector<uint16_t> dy;
    std::vector<uint16_t> x;
    std::vector<double> dw;
};

/// Draws dY and X uniformly from [0.25, 1) at @p dtype and sums dW in fp64. Every term is
/// positive, so no dW element cancels towards zero and its error in ulps of the exact value
/// measures the rounding of the plan alone.
ExactWgrad exactWgrad(DataType dtype, const WgradProblem& p, unsigned int seed)
{
    EXPECT_EQ(p.groups, 1);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uniform(0.25f, 1.0f);
    const int64_t ho = p.ho();
    const int64_t wo = p.wo();
    ExactWgrad data;
    data.dy.resize(static_cast<size_t>(p.n * p.k * ho * wo));
    data.x.resize(static_cast<size_t>(p.n * p.c * p.hi * p.wi));
    for(auto& v : data.dy)
    {
        v = toBits(dtype, uniform(rng));
    }
    for(auto& v : data.x)
    {
        v = toBits(dtype, uniform(rng));
    }
    std::vector<double> dy(data.dy.size());
    std::vector<double> x(data.x.size());
    std::transform(data.dy.begin(), data.dy.end(), dy.begin(), [&](uint16_t b) {
        return static_cast<double>(fromBits(dtype, b));
    });
    std::transform(data.x.begin(), data.x.end(), x.begin(), [&](uint16_t b) {
        return static_cast<double>(fromBits(dtype, b));
    });
    data.dw.assign(static_cast<size_t>(p.k * p.c * p.y * p.x), 0.0);
    for(int64_t k = 0; k < p.k; ++k)
    {
        for(int64_t c = 0; c < p.c; ++c)
        {
            for(int64_t r = 0; r < p.y; ++r)
            {
                for(int64_t s = 0; s < p.x; ++s)
                {
                    double sum = 0.0;
                    for(int64_t n = 0; n < p.n; ++n)
                    {
                        for(int64_t oh = 0; oh < ho; ++oh)
                        {
                            const int64_t ih = oh * p.strideH - p.padH + r * p.dilationH;
                            if(ih < 0 || ih >= p.hi)
                            {
                                continue;
                            }
                            const double* dyRow
                                = &dy[static_cast<size_t>(((n * p.k + k) * ho + oh) * wo)];
                            const double* xRow
                                = &x[static_cast<size_t>(((n * p.c + c) * p.hi + ih) * p.wi)];
                            for(int64_t ow = 0; ow < wo; ++ow)
                            {
                                const int64_t iw = ow * p.strideW - p.padW + s * p.dilationW;
                                if(iw >= 0 && iw < p.wi)
                                {
                                    sum += dyRow[ow] * xRow[iw];
                                }
                            }
                        }
                    }
                    data.dw[static_cast<size_t>(((k * p.c + c) * p.y + r) * p.x + s)] = sum;
                }
            }
        }
    }
    return data;
}

/// A logical NCHW-ordered [d0, d1, d2, d3] array stored NHWC ([d0, d2, d3, d1]) unless @p nchw.
std::vector<uint16_t>
    storeAs(const std::vector<uint16_t>& logical, const std::array<int64_t, 4>& dims, bool nchw)
{
    if(nchw)
    {
        return logical;
    }
    const auto [d0, d1, d2, d3] = dims;
    std::vector<uint16_t> stored(logical.size());
    for(int64_t a = 0; a < d0; ++a)
    {
        for(int64_t b = 0; b < d1; ++b)
        {
            for(int64_t h = 0; h < d2 * d3; ++h)
            {
                stored[static_cast<size_t>((a * d2 * d3 + h) * d1 + b)]
                    = logical[static_cast<size_t>((a * d1 + b) * d2 * d3 + h)];
            }
        }
    }
    return stored;
}

/// The largest error of a plan's dW against the exact one: in ulps of the exact value, and
/// as a multiple of torch.testing.assert_close's default tolerance for the dtype
/// (atol 1e-5, rtol 1e-3 for fp16 and 1.6e-2 for bf16), so above 1 fails that check.
struct DwError
{
    double maxUlp = 0.0;
    double maxOfAssertCloseTolerance = 0.0;
};

std::string dtypeName(const ::testing::TestParamInfo<DataType>& info)
{
    return info.param == DataType::BFLOAT16 ? "Bfp16" : "Fp16";
}

/// The lowest catalog ordinal of a label-carried (c2b) main instance of @p dtype whose rocKE
/// label carries every one of @p tokens (e.g. "-slab=true-"), read off the descriptors the
/// engine serves; nullopt when none does. The packs' tool renumbers the ordinals whenever
/// the label lists change, so the tests look them up rather than state them.
std::optional<int64_t> c2bOrdinal(const std::string& dtype,
                                  std::initializer_list<const char*> tokens)
{
    std::optional<int64_t> lowest;
    detail::forEachServedKernel(ServedEngine{ENGINE_NAME, "gfx950"}, [&](const auto& kernel) {
        const auto field = [&](const char* name) {
            const auto it = kernel.metadata.find(name);
            return it == kernel.metadata.end() ? nullptr : &it->second;
        };
        const auto* id = field("instance_id");
        const auto* kernelDtype = field("dtype");
        const auto* threads = field(ORDINAL_KNOB);
        const auto* idText = id == nullptr ? nullptr : std::get_if<std::string>(id);
        const auto* dtypeText
            = kernelDtype == nullptr ? nullptr : std::get_if<std::string>(kernelDtype);
        const auto* threadsValue = threads == nullptr ? nullptr : std::get_if<int64_t>(threads);
        if(idText == nullptr || idText->rfind("wgrad-direct_wgrad_", 0) != 0 || dtypeText == nullptr
           || *dtypeText != dtype || threadsValue == nullptr)
        {
            return;
        }
        for(const auto* token : tokens)
        {
            if(idText->find(token) == std::string::npos)
            {
                return;
            }
        }
        if(!lowest || *threadsValue < *lowest)
        {
            lowest = *threadsValue;
        }
    });
    return lowest;
}

} // namespace

class IntegrationGpuGfx950ConvWgrad
    : public IntegrationGraphVerificationHarness<hipdnn_data_sdk::types::half, DataType>
{
protected:
    using Base = IntegrationGraphVerificationHarness<hipdnn_data_sdk::types::half, DataType>;

    void SetUp() override
    {
        Base::SetUp();
        if(HasFatalFailure() || IsSkipped())
        {
            return;
        }
        hipDeviceProp_t properties{};
        ASSERT_EQ(hipGetDeviceProperties(&properties, _deviceId), hipSuccess);
        if(!hipdnn_plugin_sdk::archMatches(
               properties.gcnArchName, ARCH, hipdnn_plugin_sdk::ArchMatchMode::PREFIX))
        {
            GTEST_SKIP() << "The packaged convolution family requires " << ARCH;
        }
    }

    static int64_t engineId()
    {
        return hipdnn_data_sdk::utilities::engineNameToId(ENGINE_NAME);
    }

    static DataType dtype()
    {
        return GetParam();
    }

    /// Registers the dW validator for @p problem at this case's dtype. The harness counts
    /// tolerance in epsilons of its fp16 element type; bf16 keeps 3 fewer mantissa bits, so
    /// the same K-term budget is 8 times as many fp16 epsilons.
    void registerValidators(GraphVerificationContext& context, const WgradProblem& problem)
    {
        const float scale = dtype() == DataType::BFLOAT16 ? 8.0f : 1.0f;
        registerValidatorsForOutputs(context, problem.termCount() * scale);
    }

    /// Fills the workspace with a nonzero pattern before every execute, so a plan that
    /// reads its scratch before fully overwriting or zeroing it (the two-stage reduce's
    /// atomic-add stage, the folded direct variants' fold stage, the wide-dW tiled cast)
    /// fails instead of passing by accident on a freshly allocated buffer that happens to
    /// start at zero.
    void prepareWorkspace(void* workspace, size_t bytes) override
    {
        if(bytes > 0)
        {
            ASSERT_EQ(hipMemsetAsync(workspace, POISON, bytes, _stream), hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);
        }
    }

    /// Builds @p problem's graph at this case's dtype (@p nchw's operands packed NCHW),
    /// pins its plan on this engine with @p knobs, runs it through the harness (checking dW
    /// against the CPU reference), then runs it again over guarded buffers
    /// (executeGuarded).
    void verifyPinned(const WgradProblem& problem,
                      const std::vector<KnobSetting>& knobs,
                      unsigned int seed,
                      const NchwOperands& nchw = {})
    {
        const auto graph = buildWgradGraph(dtype(), problem, nchw);
        ASSERT_NO_FATAL_FAILURE(buildPlansForEngine(*graph, engineId(), knobs));
        GraphVerificationContext context(*graph);
        registerValidators(context, problem);
        VerificationRun run;
        ASSERT_NO_FATAL_FAILURE(prepareVerification(context, seed, run));
        ASSERT_NO_FATAL_FAILURE(executeAndValidate(run, *graph, _handle));
        ASSERT_NO_FATAL_FAILURE(executeGuarded(*graph, run));
    }

    /// Runs the built plan with dW and the workspace bound to buffers of their exact size
    /// followed by a guard region, every byte poisoned, then checks dW against the run's
    /// reference and that neither guard region changed.
    void executeGuarded(Graph& graph, VerificationRun& run)
    {
        int64_t workspaceSize = 0;
        auto result = graph.get_workspace_size(workspaceSize);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        const GuardedDeviceBuffer workspace(static_cast<size_t>(workspaceSize), _stream);

        auto& dwTensor = run.gpuBundle.getTensor(DW_UID);
        const size_t dwBytes = dwTensor.elementSpace() * dwTensor.elementSize();
        const GuardedDeviceBuffer dw(dwBytes, _stream);

        auto variantPack = run.gpuBundle.toDeviceVariantPack();
        variantPack[DW_UID] = dw.get();
        result = graph.execute(_handle, variantPack, workspace.get());
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);

        EXPECT_EQ(workspace.corruptedGuardBytes(), 0U)
            << "a step wrote past the end of the " << workspaceSize << "-byte workspace";
        EXPECT_EQ(dw.corruptedGuardBytes(), 0U)
            << "a step wrote past the end of the " << dwBytes << "-byte dW";

        ASSERT_EQ(hipMemcpy(dwTensor.rawDeviceData(), dw.get(), dwBytes, hipMemcpyDeviceToDevice),
                  hipSuccess);
        dwTensor.markDeviceModified();
        for(const auto& output : run.outputs)
        {
            EXPECT_TRUE(output.validator->allClose(*run.cpuBundle.tensors.at(output.uid),
                                                   *run.gpuBundle.tensors.at(output.uid)))
                << "guarded run mismatch in tensor " << output.name;
        }
    }

    /// Runs @p problem (@p nchw's operands packed NCHW) under @p knobs on @p data's dY and X,
    /// and measures its dW against the exact one.
    void measureDwError(const WgradProblem& problem,
                        const std::vector<KnobSetting>& knobs,
                        const NchwOperands& nchw,
                        const ExactWgrad& data,
                        DwError& error)
    {
        const auto graph = buildWgradGraph(dtype(), problem, nchw);
        ASSERT_NO_FATAL_FAILURE(buildPlansForEngine(*graph, engineId(), knobs));
        int64_t workspaceSize = 0;
        auto result = graph->get_workspace_size(workspaceSize);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        const auto dyStored
            = storeAs(data.dy, {problem.n, problem.k, problem.ho(), problem.wo()}, nchw[0]);
        const auto xStored
            = storeAs(data.x, {problem.n, problem.c, problem.hi, problem.wi}, nchw[1]);
        const hipdnn_data_sdk::utilities::Workspace<> dy(dyStored.size() * 2);
        const hipdnn_data_sdk::utilities::Workspace<> x(xStored.size() * 2);
        const hipdnn_data_sdk::utilities::Workspace<> dw(data.dw.size() * 2);
        const hipdnn_data_sdk::utilities::Workspace<> workspace(
            std::max<size_t>(1, static_cast<size_t>(workspaceSize)));
        ASSERT_EQ(hipMemcpy(dy.get(), dyStored.data(), dyStored.size() * 2, hipMemcpyHostToDevice),
                  hipSuccess);
        ASSERT_EQ(hipMemcpy(x.get(), xStored.data(), xStored.size() * 2, hipMemcpyHostToDevice),
                  hipSuccess);
        ASSERT_EQ(hipMemset(dw.get(), POISON, data.dw.size() * 2), hipSuccess);

        std::unordered_map<int64_t, void*> variantPack{
            {DY_UID, dy.get()}, {X_UID, x.get()}, {DW_UID, dw.get()}};
        result = graph->execute(_handle, variantPack, workspace.get());
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);
        std::vector<uint16_t> dwStored(data.dw.size());
        ASSERT_EQ(hipMemcpy(dwStored.data(), dw.get(), dwStored.size() * 2, hipMemcpyDeviceToHost),
                  hipSuccess);

        const double rtol = dtype() == DataType::BFLOAT16 ? 1.6e-2 : 1e-3;
        constexpr double ATOL = 1e-5;
        const int64_t taps = problem.y * problem.x;
        for(int64_t k = 0; k < problem.k; ++k)
        {
            for(int64_t c = 0; c < problem.c; ++c)
            {
                for(int64_t tap = 0; tap < taps; ++tap)
                {
                    // dW is KCYX when NCHW, else KYXC.
                    const auto stored = nchw[2] ? (k * problem.c + c) * taps + tap
                                                : (k * taps + tap) * problem.c + c;
                    const double exact
                        = data.dw[static_cast<size_t>((k * problem.c + c) * taps + tap)];
                    const auto got = static_cast<double>(
                        fromBits(dtype(), dwStored[static_cast<size_t>(stored)]));
                    const double err = std::fabs(got - exact);
                    // NaN (an unwritten, poisoned or overflowed element) fails both bounds.
                    const double ulps = std::isfinite(got)
                                            ? err / ulpAt(dtype(), exact)
                                            : std::numeric_limits<double>::infinity();
                    error.maxUlp = std::max(error.maxUlp, ulps);
                    error.maxOfAssertCloseTolerance
                        = std::max(error.maxOfAssertCloseTolerance,
                                   std::isfinite(got) ? err / (ATOL + rtol * std::fabs(exact))
                                                      : std::numeric_limits<double>::infinity());
                }
            }
        }
    }

    /// Runs @p problem (its n replaced) on a batch whose dY or X passes 2 GiB under @p knobs
    /// and checks dW exactly. The engine runs the compute steps once per batch slice over
    /// windows of dY and X, which add into one zeroed workspace or (a slab instance) store
    /// into a window of the workspace per slice, and the helper steps once
    /// (wgrad::batchSplitPlan). Too large for the CPU reference, so the inputs make dW exact:
    /// dY is zero except four marked images, which are all ones, and X is all ones except the
    /// same images, which hold 1, 1, 2 and 4. dW element (k, c, r, s) is then 8 times the
    /// output pixels whose input pixel under tap (r, s) lies inside the image: at most 8 x 64
    /// for the 8 x 8 output @p problem must have, a value of at most 6 significant bits, so
    /// fp32 sums it and both 16-bit types store it exactly. The marked images are the first
    /// and last of each slice: a slice reading the wrong window of dY or X, a helper folding
    /// before every slice has added, a slab stored outside its slice's window or left out of
    /// the fold changes the sum.
    void verifyBatchSlices(WgradProblem problem, const std::vector<KnobSetting>& knobs)
    {
        ASSERT_EQ(problem.ho(), 8);
        ASSERT_EQ(problem.wo(), 8);
        ASSERT_EQ(problem.groups, 1);
        const int64_t dyImageElements = problem.ho() * problem.wo() * problem.k;
        const int64_t xImageElements = problem.hi * problem.wi * problem.c;
        // The engine's slicing (wgrad::batchSliceImages): the fewest slices whose dY and X
        // windows pass the ABI, balanced.
        const int64_t i32Images
            = std::numeric_limits<int32_t>::max() / (std::max(dyImageElements, xImageElements) * 2);
        problem.n = i32Images + 4096;
        const int64_t slices = (problem.n + i32Images - 1) / i32Images;
        const int64_t sliceImages = (problem.n + slices - 1) / slices;
        ASSERT_EQ(slices, 2);
        struct Marked
        {
            int64_t image;
            float x;
        };
        const std::array<Marked, 4> marked{{
            {0, 1.0f},
            {sliceImages - 1, 1.0f},
            {sliceImages, 2.0f},
            {problem.n - 1, 4.0f},
        }};
        constexpr int64_t MARKED_X_SUM = 8;

        const auto graph = buildWgradGraph(dtype(), problem);
        ASSERT_NO_FATAL_FAILURE(buildPlansForEngine(*graph, engineId(), knobs));
        int64_t workspaceSize = 0;
        auto result = graph->get_workspace_size(workspaceSize);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        const auto xBytes = static_cast<size_t>(problem.n * xImageElements * 2);
        const auto dyBytes = static_cast<size_t>(problem.n * dyImageElements * 2);
        const auto dwElements
            = static_cast<size_t>(problem.k * problem.cpg() * problem.y * problem.x);
        const hipdnn_data_sdk::utilities::Workspace<> x(xBytes);
        const hipdnn_data_sdk::utilities::Workspace<> dy(dyBytes);
        const GuardedDeviceBuffer dw(dwElements * 2, _stream);
        const GuardedDeviceBuffer workspace(static_cast<size_t>(workspaceSize), _stream);
        const auto fillImage = [&](void* tensor, int64_t image, int64_t elements, float value) {
            auto* at = static_cast<char*>(tensor) + image * elements * 2;
            ASSERT_EQ(hipMemsetD16Async(static_cast<hipDeviceptr_t>(at),
                                        toBits(dtype(), value),
                                        static_cast<size_t>(elements),
                                        _stream),
                      hipSuccess);
        };
        ASSERT_EQ(
            hipMemsetD16Async(
                static_cast<hipDeviceptr_t>(x.get()), toBits(dtype(), 1.0f), xBytes / 2, _stream),
            hipSuccess);
        ASSERT_EQ(hipMemsetAsync(dy.get(), 0, dyBytes, _stream), hipSuccess);
        for(const auto& mark : marked)
        {
            ASSERT_NO_FATAL_FAILURE(fillImage(dy.get(), mark.image, dyImageElements, 1.0f));
            ASSERT_NO_FATAL_FAILURE(fillImage(x.get(), mark.image, xImageElements, mark.x));
        }
        ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);

        std::unordered_map<int64_t, void*> variantPack{
            {DY_UID, dy.get()}, {X_UID, x.get()}, {DW_UID, dw.get()}};
        result = graph->execute(_handle, variantPack, workspace.get());
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);
        EXPECT_EQ(workspace.corruptedGuardBytes(), 0U);
        EXPECT_EQ(dw.corruptedGuardBytes(), 0U);

        // The output positions along one axis whose input position under tap @p tap is inside
        // the image.
        const auto inside = [](int64_t out,
                               int64_t in,
                               int64_t stride,
                               int64_t pad,
                               int64_t dilation,
                               int64_t tap) {
            int64_t count = 0;
            for(int64_t o = 0; o < out; ++o)
            {
                const auto i = o * stride - pad + tap * dilation;
                count += i >= 0 && i < in ? 1 : 0;
            }
            return count;
        };
        std::vector<uint16_t> host(dwElements);
        ASSERT_EQ(hipMemcpy(host.data(), dw.get(), dwElements * 2, hipMemcpyDeviceToHost),
                  hipSuccess);
        // dW is KYXC.
        size_t wrong = 0;
        size_t at = 0;
        for(int64_t k = 0; k < problem.k; ++k)
        {
            for(int64_t r = 0; r < problem.y; ++r)
            {
                const auto rows = inside(
                    problem.ho(), problem.hi, problem.strideH, problem.padH, problem.dilationH, r);
                for(int64_t s = 0; s < problem.x; ++s)
                {
                    const auto columns = inside(problem.wo(),
                                                problem.wi,
                                                problem.strideW,
                                                problem.padW,
                                                problem.dilationW,
                                                s);
                    const auto expected
                        = toBits(dtype(), static_cast<float>(MARKED_X_SUM * rows * columns));
                    for(int64_t c = 0; c < problem.cpg(); ++c, ++at)
                    {
                        wrong += host[at] != expected ? 1 : 0;
                    }
                }
            }
        }
        EXPECT_EQ(wrong, 0U) << "of " << dwElements << " dW elements are not the exact sum";
    }

    /// Runs the built plan once directly (computing the CPU reference), then captures one
    /// execute() into a HIP graph and replays it twice. Before every replay the outputs are
    /// sentinel-filled and the workspace poisoned, so a replay that skips its own zero-fill
    /// (a two-stage or tiled workspace) or writes outside the captured
    /// stream fails. hipStreamCaptureModeThreadLocal makes execute() fail if it calls a
    /// capture-unsafe API (a blocking copy, an allocation) on this thread.
    void verifyCapturedExecute(Graph& graph, GraphVerificationContext& context, unsigned int seed)
    {
        VerificationRun run;
        ASSERT_NO_FATAL_FAILURE(prepareVerification(context, seed, run));
        ASSERT_NO_FATAL_FAILURE(executeAndValidate(run, graph, _handle));

        int64_t workspaceSize = 0;
        auto result = graph.get_workspace_size(workspaceSize);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        const hipdnn_data_sdk::utilities::Workspace workspace(static_cast<size_t>(workspaceSize));

        run.gpuBundle.sentinelFillOutputTensors();
        auto variantPack = run.gpuBundle.toDeviceVariantPack();
        ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);

        hipGraph_t captured = nullptr;
        ASSERT_EQ(hipStreamBeginCapture(_stream, hipStreamCaptureModeThreadLocal), hipSuccess);
        result = graph.execute(_handle, variantPack, workspace.get());
        ASSERT_EQ(hipStreamEndCapture(_stream, &captured), hipSuccess);
        ASSERT_EQ(result.code, ErrorCode::OK) << "execute under capture: " << result.err_msg;
        ASSERT_NE(captured, nullptr);
        hipGraphExec_t replay = nullptr;
        ASSERT_EQ(hipGraphInstantiate(&replay, captured, nullptr, nullptr, 0), hipSuccess);

        for(int pass = 0; pass < 2; ++pass)
        {
            run.gpuBundle.sentinelFillOutputTensors();
            variantPack = run.gpuBundle.toDeviceVariantPack();
            ASSERT_NO_FATAL_FAILURE(
                prepareWorkspace(workspace.get(), static_cast<size_t>(workspaceSize)));
            ASSERT_EQ(hipGraphLaunch(replay, _stream), hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);
            for(const auto& output : run.outputs)
            {
                const auto& gpuTensor = run.gpuBundle.tensors.at(output.uid);
                gpuTensor->markDeviceModified();
                EXPECT_TRUE(
                    output.validator->allClose(*run.cpuBundle.tensors.at(output.uid), *gpuTensor))
                    << "graph replay " << pass << " mismatch in tensor " << output.name;
            }
        }
        EXPECT_EQ(hipGraphExecDestroy(replay), hipSuccess);
        EXPECT_EQ(hipGraphDestroy(captured), hipSuccess);
    }
};

TEST_P(IntegrationGpuGfx950ConvWgrad, DenseImplicitGemmSingleStageMatchesCpuReference)
{
    // split_k=1 pins the plain write-once epilogue, so this case proves the implicit-GEMM
    // kernel itself, independent of the atomic/reduce machinery the other cases cover.
    verifyPinned(WgradProblem{},
                 {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                  KnobSetting(TWO_STAGE_KNOB, int64_t{0}),
                  KnobSetting(SPLIT_K_KNOB, int64_t{1})},
                 /*seed=*/0);
}

TEST_P(IntegrationGpuGfx950ConvWgrad, DepthwiseFoldedDirectMatchesCpuReference)
{
    // Every direct family admissible for a depthwise (cpg=kpg=1) shape other than
    // direct_wgrad_tiled (which needs cpg a multiple of 8, impossible at cpg=1) is a folded
    // variant (isFoldedVariant): it stores one partial slot per partition into a scratch
    // workspace, and direct_wgrad_fold sums them into dW. Pinning only kernel_family and
    // letting the scorer pick among the depthwise-admissible candidates still proves that
    // two-kernel pipeline end to end, without needing direct_variant's ordinal encoding.
    verifyPinned(depthwiseProblem(), {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY)}, /*seed=*/1);
}

TEST_P(IntegrationGpuGfx950ConvWgrad, GroupedGatherFoldMatchesCpuReference)
{
    // direct_wgrad_gather on cpg=8: its fold sums KH*KW*cpg taps per output, the per-channel
    // tap count a depthwise shape never exercises.
    verifyPinned(grouped8Problem(),
                 {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY),
                  KnobSetting(GATHER_GROUPED_KNOB, int64_t{1})},
                 /*seed=*/10);
}

TEST_P(IntegrationGpuGfx950ConvWgrad, GroupedMfmaFoldMatchesCpuReference)
{
    // direct_wgrad_grouped_mfma on cpg=kpg=8, the other folded family whose fold taps scale
    // with cpg (pinned by its wave_q4 knob, 2 being the value the catalog ships at cpg 8).
    verifyPinned(
        grouped8Problem(),
        {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY), KnobSetting(WAVE_Q4_KNOB, int64_t{2})},
        /*seed=*/11);
}

TEST_P(IntegrationGpuGfx950ConvWgrad, TwoStageReduceMatchesCpuReferenceOverAPoisonedWorkspace)
{
    // two_stage=1: an f32-atomic-add implicit-GEMM kernel accumulates partials into the
    // scratch workspace (poisoned beforehand), then direct_wgrad_reduce folds the
    // ws_replicas slabs and casts the result into dW. A missing zero-fill before the
    // atomic-add stage would corrupt every output here.
    verifyPinned(WgradProblem{},
                 {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                  KnobSetting(TWO_STAGE_KNOB, int64_t{1})},
                 /*seed=*/2);
}

TEST_P(IntegrationGpuGfx950ConvWgrad, GroupedImplicitGemmMatchesCpuReference)
{
    // A grouped (cpg=kpg=16) shape on the single-stage implicit-GEMM kernel: proves the
    // per-group offsets of implicitGemmKernargs, which the dense cases leave at zero.
    WgradProblem problem;
    problem.c = 64;
    problem.k = 64;
    problem.groups = 4;
    verifyPinned(problem,
                 {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                  KnobSetting(TWO_STAGE_KNOB, int64_t{0})},
                 /*seed=*/3);
}

// The provider's only 16-bit atomic opt-out is an engine-config pin of atomic_16bit_split_k=0,
// which drops the single-stage split-K instances. The catalog ships none (they run as
// two-stage instances), so a request pinning one finds no plan whatever the knob says.
// Positive control first: the same request for a two-stage split-K instance under the pin
// builds a plan, so the refusal is the catalog's, not a misspelt knob or a request the
// engine refuses anyway.
TEST_P(IntegrationGpuGfx950ConvWgrad, CatalogShipsNoSingleStageSplitKInstance)
{
    const auto plan = [&](int64_t twoStage, int64_t atomic16Bit) {
        const auto graph = buildWgradGraph(dtype(), longReductionProblem());
        auto result = graph->build_operation_graph(_handle);
        if(result.code != ErrorCode::OK)
        {
            return result;
        }
        result = graph->create_execution_plan_ext(
            engineId(),
            {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
             KnobSetting(TWO_STAGE_KNOB, twoStage),
             KnobSetting(SPLIT_K_KNOB, int64_t{2}),
             KnobSetting(ATOMIC_16BIT_KNOB, atomic16Bit)});
        if(result.code == ErrorCode::OK)
        {
            result = graph->check_support();
        }
        if(result.code == ErrorCode::OK)
        {
            result = graph->build_plans();
        }
        return result;
    };
    const auto twoStage = plan(1, 0);
    ASSERT_EQ(twoStage.code, ErrorCode::OK)
        << "control: no two-stage split-K plan under atomic_16bit_split_k=0: " << twoStage.err_msg;
    EXPECT_NE(plan(0, 1).code, ErrorCode::OK)
        << "a single-stage split-K instance is back in the catalog";
    EXPECT_NE(plan(0, 0).code, ErrorCode::OK)
        << "a single-stage split-K instance survived atomic_16bit_split_k=0";
}

// Under the same pin the implicit-GEMM family still serves a long reduction (two-stage or
// unsplit only, as the filter leaves nothing else), and a two-stage plan still finds its
// Stage 2 reduce helper (which states 0): dW matches the CPU reference.
TEST_P(IntegrationGpuGfx950ConvWgrad, Atomic16BitPinKeepsTwoStageAndItsHelper)
{
    verifyPinned(longReductionProblem(),
                 {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                  KnobSetting(ATOMIC_16BIT_KNOB, int64_t{0})},
                 /*seed=*/7);
    verifyPinned(longReductionProblem(),
                 {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                  KnobSetting(TWO_STAGE_KNOB, int64_t{1}),
                  KnobSetting(ATOMIC_16BIT_KNOB, int64_t{0})},
                 /*seed=*/8);
}

TEST_P(IntegrationGpuGfx950ConvWgrad, TiledDw16StoresNativeDwMatchesCpuReference)
{
    // dw16=1 (with one_split, the only combination the catalog ships): the kernel stores
    // the native-width dW whole, with no workspace and no cast.
    verifyPinned(denseTiledProblem(),
                 {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY),
                  KnobSetting(DW16_KNOB, int64_t{1}),
                  KnobSetting(ONE_SPLIT_KNOB, int64_t{1})},
                 /*seed=*/12);
}

TEST_P(IntegrationGpuGfx950ConvWgrad, TiledWideDwCastMatchesCpuReferenceOverAPoisonedWorkspace)
{
    // dw16=0, one_split=0: a direct_wgrad_tiled kernel f32-atomic-adds its splits into the
    // scratch workspace (poisoned beforehand, so a missing zero-fill corrupts every output),
    // then direct_wgrad_reduce at one replica casts it into the native-width dW.
    verifyPinned(denseTiledProblem(),
                 {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY),
                  KnobSetting(DW16_KNOB, int64_t{0}),
                  KnobSetting(ONE_SPLIT_KNOB, int64_t{0})},
                 /*seed=*/9);
}

// dw16=0, one_split=1 (the kernel stores fp32 into the workspace in one split, then the
// one-replica reduce casts it into dW): the reduced catalog ships no such tiled instance, so
// a request pinning one finds no plan. Positive control first: the dw16 one_split instance
// the catalog ships builds a plan on the same graph, so the refusal is the catalog's.
TEST_P(IntegrationGpuGfx950ConvWgrad, CatalogShipsNoOneSplitWideDwTiledInstance)
{
    const auto plan = [&](int64_t dw16) {
        const auto graph = buildWgradGraph(dtype(), denseTiledProblem());
        auto result = graph->build_operation_graph(_handle);
        if(result.code != ErrorCode::OK)
        {
            return result;
        }
        result = graph->create_execution_plan_ext(engineId(),
                                                  {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY),
                                                   KnobSetting(DW16_KNOB, dw16),
                                                   KnobSetting(ONE_SPLIT_KNOB, int64_t{1})});
        if(result.code == ErrorCode::OK)
        {
            result = graph->check_support();
        }
        if(result.code == ErrorCode::OK)
        {
            result = graph->build_plans();
        }
        return result;
    };
    const auto dw16 = plan(1);
    ASSERT_EQ(dw16.code, ErrorCode::OK) << "control: no dw16 one_split plan: " << dw16.err_msg;
    EXPECT_NE(plan(0).code, ErrorCode::OK)
        << "a one_split wide-dW tiled instance is back in the catalog; test it against the "
           "CPU reference";
}

TEST_P(IntegrationGpuGfx950ConvWgrad, GraphCaptureReplayMatchesCpuReference)
{
    // One plan of each shape the catalog ships whose execute() does more than a single
    // launch: a two-stage workspace zero-fill plus reduce, a folded direct pipeline over a
    // workspace, and a wide-dW tiled kernel's workspace zero-fill plus cast.
    struct Case
    {
        const char* name;
        WgradProblem problem;
        std::vector<KnobSetting> knobs;
    };
    const std::array<Case, 3> cases{{
        {"two-stage reduce",
         WgradProblem{},
         {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
          KnobSetting(TWO_STAGE_KNOB, int64_t{1})}},
        {"folded direct", depthwiseProblem(), {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY)}},
        {"wide-dW tiled cast",
         denseTiledProblem(),
         {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY),
          KnobSetting(DW16_KNOB, int64_t{0}),
          KnobSetting(ONE_SPLIT_KNOB, int64_t{0})}},
    }};
    unsigned int seed = 5;
    for(const auto& testCase : cases)
    {
        SCOPED_TRACE(testCase.name);
        const auto graph = buildWgradGraph(dtype(), testCase.problem);
        ASSERT_NO_FATAL_FAILURE(buildPlansForEngine(*graph, engineId(), testCase.knobs));
        GraphVerificationContext context(*graph);
        registerValidators(context, testCase.problem);
        ASSERT_NO_FATAL_FAILURE(verifyCapturedExecute(*graph, context, seed++));
    }
}

TEST_P(IntegrationGpuGfx950ConvWgrad, NchwOperandsMatchCpuReference)
{
    // NCHW operands (dW as KCYX) run through NHWC copies after the plan's own workspace:
    // dY and X transposed in before the first step, dW out after the last. Each plan shape
    // with a different mix: a single-stage implicit GEMM on all three NCHW, a two-stage
    // reduce (its f32 scratch first) on dW alone, a folded depthwise direct pipeline on X
    // alone (its [16, 1, 3, 3] dW is the same bytes either way), a dw16 tiled kernel on dY
    // and dW, and a wide-dW tiled cast on dW alone. The two plans that end in the reduce
    // helper on a KCYX dW (the two-stage reduce and the tiled cast) run its fold, cast and
    // dW's transpose as one ConvNchwTail launch.
    struct Case
    {
        const char* name;
        WgradProblem problem;
        std::vector<KnobSetting> knobs;
        NchwOperands nchw;
    };
    const std::array<Case, 5> cases{{
        {"implicit GEMM, all NCHW",
         WgradProblem{},
         {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
          KnobSetting(TWO_STAGE_KNOB, int64_t{0}),
          KnobSetting(SPLIT_K_KNOB, int64_t{1})},
         {true, true, true}},
        {"two-stage reduce, KCYX dW",
         WgradProblem{},
         {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
          KnobSetting(TWO_STAGE_KNOB, int64_t{1})},
         {false, false, true}},
        {"folded depthwise direct, NCHW X",
         depthwiseProblem(),
         {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY)},
         {false, true, false}},
        {"dw16 tiled, NKHW dY and KCYX dW",
         denseTiledProblem(),
         {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY),
          KnobSetting(DW16_KNOB, int64_t{1}),
          KnobSetting(ONE_SPLIT_KNOB, int64_t{1})},
         {true, false, true}},
        {"wide-dW tiled cast, KCYX dW",
         denseTiledProblem(),
         {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY),
          KnobSetting(DW16_KNOB, int64_t{0}),
          KnobSetting(ONE_SPLIT_KNOB, int64_t{0})},
         {false, false, true}},
    }};
    unsigned int seed = 20;
    for(const auto& testCase : cases)
    {
        SCOPED_TRACE(testCase.name);
        ASSERT_NO_FATAL_FAILURE(
            verifyPinned(testCase.problem, testCase.knobs, seed++, testCase.nchw));
    }
}

// The numbers behind keeping single-stage split-K (packed 16-bit atomics into dW) off NCHW
// graphs and batch slices (aotKernelPlan in ConvWgradAotNative.cpp), on the side the catalog
// still ships. On a stride-1 and a stride-2 long reduction, where the split-K resolver would
// run a single-stage split-K instance at or near its degree cap,
// WGRAD_ATOMIC_16BIT_MAX_SPLIT_K = 64 (TestGfx950ConvWgradGeometry.
// PackedAtomicDegreeOfTheErrorCases), rounding dW once per split and missing
// torch.testing.assert_close's default 16-bit tolerance, a two-stage plan rounds the fp32
// sum once: within one ulp and that tolerance, on NHWC and on NCHW (through its exact NHWC
// copies) alike. The catalog ships no single-stage split-K instance (they run as two-stage
// instances), so only this side runs here. Each run prints its largest error, in ulps and
// against that tolerance.
TEST_P(IntegrationGpuGfx950ConvWgrad, TwoStageSplitKRoundsDwOnceOnLongReductions)
{
    struct Plan
    {
        const char* name;
        std::vector<KnobSetting> knobs;
        NchwOperands nchw;
    };
    const std::array<Plan, 2> plans{{
        {"two-stage, NHWC",
         {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
          KnobSetting(TWO_STAGE_KNOB, int64_t{1})},
         {}},
        {"two-stage, NCHW",
         {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
          KnobSetting(TWO_STAGE_KNOB, int64_t{1})},
         {true, true, true}},
    }};
    const std::array<std::pair<const char*, WgradProblem>, 2> problems{
        {{"stride 1", longReductionProblem()}, {"stride 2", stride2LongReductionProblem()}}};
    unsigned int seed = 40;
    for(const auto& [problemName, problem] : problems)
    {
        const auto data = exactWgrad(dtype(), problem, seed++);
        for(const auto& plan : plans)
        {
            const std::string name = std::string(problemName) + ", " + plan.name;
            SCOPED_TRACE(name);
            DwError error;
            ASSERT_NO_FATAL_FAILURE(measureDwError(problem, plan.knobs, plan.nchw, data, error));
            std::cout << "[ measured ] " << (dtype() == DataType::BFLOAT16 ? "bf16" : "fp16")
                      << ", " << name << " (N*Ho*Wo " << problem.termCount() << "): max "
                      << error.maxUlp << " ulp, " << error.maxOfAssertCloseTolerance
                      << "x the assert_close tolerance\n";
            EXPECT_LE(error.maxUlp, 1.0);
            EXPECT_LE(error.maxOfAssertCloseTolerance, 1.0);
        }
    }
}

TEST_P(IntegrationGpuGfx950ConvWgrad, NchwInputOnUnalignedChannelsRunsThe16ByteTiles)
{
    // X NCHW with C = 100 channels over a 63 x 63 image: its transpose's output lines (C
    // long) are not 16-byte aligned and an odd H * W leaves the plain tile scalar, so the
    // 16-byte tiles replace it (conv_nchw::selectVariant). On its own launch, with 33
    // images, the grid is wide enough for the tall tile (TALL_ROWS rows, its partial slots
    // written element by element); inside the merged ConvNchwPrep launch it is the square
    // one. A single-stage unsplit implicit GEMM zeroes nothing, so X's transpose is the
    // plan's only preparation and runs alone; a two-stage plan zeroes its workspace, which
    // merges the two. A 1x1 filter keeps the CPU reference short.
    WgradProblem problem;
    problem.n = 33;
    problem.c = 100;
    problem.k = 16;
    problem.hi = 63;
    problem.wi = 63;
    problem.y = 1;
    problem.x = 1;
    problem.padH = 0;
    problem.padW = 0;
    ASSERT_NO_FATAL_FAILURE(verifyPinned(problem,
                                         {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                                          KnobSetting(TWO_STAGE_KNOB, int64_t{0}),
                                          KnobSetting(SPLIT_K_KNOB, int64_t{1})},
                                         /*seed=*/40,
                                         {false, true, false}));
    ASSERT_NO_FATAL_FAILURE(verifyPinned(problem,
                                         {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                                          KnobSetting(TWO_STAGE_KNOB, int64_t{1})},
                                         /*seed=*/41,
                                         {false, true, false}));
}

TEST_P(IntegrationGpuGfx950ConvWgrad, NchwOperandsRefuseAMissingOrMisalignedWorkspace)
{
    // An NCHW operand's NHWC copy lives in the caller's workspace, so a plan that copies one
    // refuses to launch without a workspace or with one off 16-byte alignment -- even the
    // dw16 tiled kernel, which needs none of its own -- before any kernel runs.
    const auto graph = buildWgradGraph(dtype(), denseTiledProblem(), {true, true, true});
    ASSERT_NO_FATAL_FAILURE(buildPlansForEngine(*graph,
                                                engineId(),
                                                {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY),
                                                 KnobSetting(DW16_KNOB, int64_t{1}),
                                                 KnobSetting(ONE_SPLIT_KNOB, int64_t{1})}));
    int64_t workspaceSize = 0;
    const auto result = graph->get_workspace_size(workspaceSize);
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    ASSERT_GT(workspaceSize, 0);
    GraphVerificationContext context(*graph);
    registerValidators(context, denseTiledProblem());
    VerificationRun run;
    ASSERT_NO_FATAL_FAILURE(prepareVerification(context, /*seed=*/30, run));
    auto variantPack = run.gpuBundle.toDeviceVariantPack();

    const auto missing = graph->execute(_handle, variantPack, nullptr);
    EXPECT_NE(missing.code, ErrorCode::OK) << "a null workspace";
    const hipdnn_data_sdk::utilities::Workspace workspace(static_cast<size_t>(workspaceSize) + 16);
    const auto misaligned
        = graph->execute(_handle, variantPack, static_cast<char*>(workspace.get()) + 8);
    EXPECT_NE(misaligned.code, ErrorCode::OK) << "a workspace 8 bytes off alignment";
    EXPECT_NE(misaligned.err_msg.find("requires a workspace aligned to 16 bytes"),
              std::string::npos)
        << misaligned.err_msg;
    // The refusals launched nothing; the aligned workspace still serves the graph.
    const auto served = graph->execute(_handle, variantPack, workspace.get());
    EXPECT_EQ(served.code, ErrorCode::OK) << served.err_msg;
    ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);
}

// A filter covering its whole unpadded NCHW X (H = Y, W = X) is planned as a 1x1 conv on
// C * H * W channels over the same bytes (conv_aot::fullWindowView), which changes the
// problem the kernels compute. On NCHW dY, X and a KCYX dW, at stride 1 and 2 (the view
// sets the stride to 1), on C * H * W = 147 (only width-1 loads) and on C * H * W = 50176:
// dW checked against the reference under the engine's own plan and under a pinned
// single-stage unsplit implicit GEMM, whose plan is checked to be the view's: no
// workspace, as for the explicit 1x1 graph, where NCHW operands would need NHWC copies.
// Grouped graphs are not viewed in wgrad.
TEST_P(IntegrationGpuGfx950ConvWgrad, AFullWindowNchwConvRunsAsAOneByOneConv)
{
    struct Case
    {
        const char* name;
        WgradProblem problem;
    };
    const std::array<Case, 4> cases{{
        {"7x7", {2, 32, 64, 7, 7, 7, 7, 1, 1, 0, 0, 1, 1, 1}},
        {"5x5 stride 2", {2, 16, 32, 5, 5, 5, 5, 2, 2, 0, 0, 1, 1, 1}},
        {"C3 7x7", {2, 3, 16, 7, 7, 7, 7, 1, 1, 0, 0, 1, 1, 1}},
        {"C256 14x14", {2, 256, 32, 14, 14, 14, 14, 1, 1, 0, 0, 1, 1, 1}},
    }};
    const std::vector<KnobSetting> pinned{KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                                          KnobSetting(TWO_STAGE_KNOB, int64_t{0}),
                                          KnobSetting(SPLIT_K_KNOB, int64_t{1})};
    unsigned int seed = 60;
    for(const auto& testCase : cases)
    {
        SCOPED_TRACE(testCase.name);
        const auto& p = testCase.problem;
        WgradProblem view = p;
        view.c = p.c * p.hi * p.wi;
        view.hi = view.wi = view.y = view.x = 1;
        view.strideH = view.strideW = 1;
        const auto pointwise = buildWgradGraph(dtype(), view);
        ASSERT_NO_FATAL_FAILURE(buildPlansForEngine(*pointwise, engineId(), pinned));
        int64_t pointwiseWorkspace = -1;
        ASSERT_EQ(pointwise->get_workspace_size(pointwiseWorkspace).code, ErrorCode::OK);
        EXPECT_EQ(pointwiseWorkspace, 0);

        const auto graph = buildWgradGraph(dtype(), p, {true, true, true});
        ASSERT_NO_FATAL_FAILURE(buildPlansForEngine(*graph, engineId(), pinned));
        int64_t workspaceSize = -1;
        ASSERT_EQ(graph->get_workspace_size(workspaceSize).code, ErrorCode::OK);
        EXPECT_EQ(workspaceSize, pointwiseWorkspace);

        ASSERT_NO_FATAL_FAILURE(verifyPinned(p, pinned, seed++, {true, true, true}));
        ASSERT_NO_FATAL_FAILURE(verifyPinned(p, {}, seed++, {true, true, true}));
    }
}

// batchSplitPlan slices two kinds of plan. Those whose compute steps add into one zeroed
// workspace that a helper then folds or casts into dW: the two-stage implicit GEMM (f32
// scratch and the reduce) and the wide-dW direct_wgrad_tiled with one_split 0 (fp32 workspace
// and the cast). And a label-carried slab direct_wgrad_tiled, whose compute steps store fp32
// slabs: each slice stores its own into its own window of the workspace, and one fold sums
// them all. It refuses the rest (single-stage split-K, the ws-store two-stage twins, the
// one_split and dw16 tiled kernels, the folded direct families), which
// TestGfx950ConvWgradGeometry and TestGfx950ConvWgradLabelPlans check on the host.
TEST_P(IntegrationGpuGfx950ConvWgrad, ABatchPastTheI32AbiRunsTwoStageImplicitGemmAsSlices)
{
    // 64 channels over an 8 x 8 image under a 1x1 filter.
    WgradProblem problem;
    problem.c = 64;
    problem.k = 64;
    problem.hi = 8;
    problem.wi = 8;
    problem.y = 1;
    problem.x = 1;
    problem.padH = 0;
    problem.padW = 0;
    verifyBatchSlices(problem,
                      {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                       KnobSetting(TWO_STAGE_KNOB, int64_t{1})});
}

TEST_P(IntegrationGpuGfx950ConvWgrad, ABatchPastTheI32AbiRunsTheWideDwTiledCastAsSlices)
{
    // denseTiledProblem's channels over a 10 x 10 image under its 3x3 filter, unpadded: an
    // 8 x 8 output.
    auto problem = denseTiledProblem();
    problem.hi = 10;
    problem.wi = 10;
    problem.padH = 0;
    problem.padW = 0;
    verifyBatchSlices(problem,
                      {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY),
                       KnobSetting(DW16_KNOB, int64_t{0}),
                       KnobSetting(ONE_SPLIT_KNOB, int64_t{0})});
}

// The slab labels ship at 3x3 with padding 1 only: an 8 x 8 image keeps an 8 x 8 output, and
// the outer taps skip the padding. Each dtype's lowest-ordinal slab kernel, plus the two bf16
// ones the catalog keeps for reductions this long.
TEST_P(IntegrationGpuGfx950ConvWgrad, ABatchPastTheI32AbiRunsSlabTiledInstancesAsSlices)
{
    auto problem = denseTiledProblem();
    problem.hi = 8;
    problem.wi = 8;
    std::vector<const char*> labels{"-slab=true-"};
    if(dtype() == DataType::BFLOAT16)
    {
        labels.push_back("-rows_per_seg=33-seg_tail=true-slab=true-");
        labels.push_back("-rows_per_seg=192-sf_rot=3-slab=true-");
    }
    for(const auto* label : labels)
    {
        SCOPED_TRACE(label);
        const auto slab = c2bOrdinal(dtype() == DataType::BFLOAT16 ? "bf16" : "fp16", {label});
        ASSERT_TRUE(slab) << "no served c2b kernel carries these knobs";
        ASSERT_NO_FATAL_FAILURE(verifyBatchSlices(
            problem,
            {KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY), KnobSetting(ORDINAL_KNOB, *slab)}));
    }
}

// The ws-store twins (two_stage 2): K-slice s plain-stores into workspace slab s, so the
// launch degree is capped at the instance's ws_replicas slabs. At exactly that many slices
// every slab is written whole and the plan skips the zero fill; below it, the slabs no slice
// writes must read zero, so the plan zeroes the workspace. Both run over a poisoned
// workspace, on an NHWC dW (the reduce helper) and on a KCYX dW (the reduce fused into dW's
// NCHW tail, which folds exactly the slabs written). The bf16 twins serve strided problems
// only, so both problems are strided. Pinned at one replica count the twins of the dtype
// ship with (fp16: 8, bf16: 4); the resolved degrees (rocKE's gfx950_conv_wgrad_aot_plan,
// mirrored by implicitPlan) are R on the first problem and 2 on the second, which
// TestGfx950ConvWgradLabelPlans.ShippedWsStoreTwinsRunTheDeviceCasesAtTheirDegrees asserts
// on the host for every such twin.
TEST_P(IntegrationGpuGfx950ConvWgrad, WsStoreTwoStageMatchesCpuReferenceOverAPoisonedWorkspace)
{
    const int64_t replicas = dtype() == DataType::BFLOAT16 ? 4 : 8;
    const std::vector<KnobSetting> knobs{KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                                         KnobSetting(TWO_STAGE_KNOB, TWO_STAGE_WS_STORE),
                                         KnobSetting(WS_REPLICAS_KNOB, replicas)};
    WgradProblem everySlab;
    everySlab.n = 4;
    everySlab.c = 64;
    everySlab.k = 64;
    everySlab.hi = 28;
    everySlab.wi = 28;
    everySlab.strideH = 2;
    everySlab.strideW = 2;
    WgradProblem twoSlabs = everySlab;
    twoSlabs.n = 2;
    twoSlabs.hi = 14;
    twoSlabs.wi = 14;
    struct Case
    {
        const char* name;
        WgradProblem problem;
        NchwOperands nchw;
    };
    const std::array<Case, 5> cases{{
        {"every slab, NHWC", everySlab, {}},
        {"every slab, KCYX dW", everySlab, {false, false, true}},
        {"every slab, all NCHW", everySlab, {true, true, true}},
        {"two slabs, NHWC", twoSlabs, {}},
        {"two slabs, KCYX dW", twoSlabs, {false, false, true}},
    }};
    unsigned int seed = 80;
    for(const auto& testCase : cases)
    {
        SCOPED_TRACE(testCase.name);
        ASSERT_NO_FATAL_FAILURE(verifyPinned(testCase.problem, knobs, seed++, testCase.nchw));
    }
}

// Label-carried (c2b) direct_wgrad_tiled instances, each pinned by its catalog ordinal (the
// lowest carrying the knob the case exercises, c2bOrdinal): a slab instance (each split
// stores its own fp32 slab of a poisoned workspace, which the slab-fold helper sums into dW),
// on NHWC and on a KCYX dW; a seg_tail one (bf16 only) and an ndy one (fp16 only), which reads
// an NKHW dY in place, its 8-row planes whole (ndyw 8).
TEST_P(IntegrationGpuGfx950ConvWgrad, LabelCarriedTiledInstancesMatchCpuReference)
{
    const std::string dtypeToken = dtype() == DataType::BFLOAT16 ? "bf16" : "fp16";
    const auto pinned = [](int64_t ordinal) {
        return std::vector<KnobSetting>{KnobSetting(KERNEL_FAMILY_KNOB, DIRECT_FAMILY),
                                        KnobSetting(ORDINAL_KNOB, ordinal)};
    };
    const WgradProblem dense{4, 64, 64, 56, 56, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    unsigned int seed = 90;
    {
        SCOPED_TRACE("slab");
        const auto slab = c2bOrdinal(dtypeToken, {"-slab=true-"});
        ASSERT_TRUE(slab) << "no served " << dtypeToken << " c2b kernel carries slab";
        ASSERT_NO_FATAL_FAILURE(verifyPinned(dense, pinned(*slab), seed++));
        ASSERT_NO_FATAL_FAILURE(verifyPinned(dense, pinned(*slab), seed++, {false, false, true}));
    }
    if(dtype() == DataType::BFLOAT16)
    {
        SCOPED_TRACE("seg_tail");
        const auto segTail = c2bOrdinal(dtypeToken, {"-seg_tail=true-"});
        ASSERT_TRUE(segTail) << "no served bf16 c2b kernel carries seg_tail";
        ASSERT_NO_FATAL_FAILURE(verifyPinned(dense, pinned(*segTail), seed++));
    }
    else
    {
        SCOPED_TRACE("ndy");
        const auto ndy = c2bOrdinal(dtypeToken, {"-ndy=true-", "-ndyw=8-"});
        ASSERT_TRUE(ndy) << "no served fp16 c2b kernel carries ndy with ndyw 8";
        const WgradProblem planes{8, 64, 64, 8, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1};
        ASSERT_NO_FATAL_FAILURE(verifyPinned(planes, pinned(*ndy), seed++, {true, false, false}));
    }
}

// A non-overlapping patch embedding (filter == stride, unpadded) of a 3-channel image: no
// implicit-GEMM instance's B vector divides C = 3, so a two-stage (atomic) instance plans it
// through the patch view (conv_wgrad_aot::patchView): N * Ho images of Y rows, X * C = 24
// channels per pixel, a Y x 1 filter, over the same bytes. Pinned to that family, then
// under the engine's own choice.
TEST_P(IntegrationGpuGfx950ConvWgrad, APatchEmbeddingRunsThroughThePatchView)
{
    const WgradProblem patch{2, 3, 64, 32, 32, 8, 8, 8, 8, 0, 0, 1, 1, 1};
    ASSERT_NO_FATAL_FAILURE(verifyPinned(patch,
                                         {KnobSetting(KERNEL_FAMILY_KNOB, IMPLICIT_GEMM_FAMILY),
                                          KnobSetting(TWO_STAGE_KNOB, int64_t{1})},
                                         /*seed=*/95));
    ASSERT_NO_FATAL_FAILURE(verifyPinned(patch, {}, /*seed=*/96));
}

// Each case runs once per packaged dtype, under the Standard prefix, which keeps the device
// cases out of the quick tier.
INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx950ConvWgrad,
                         ::testing::Values(DataType::HALF, DataType::BFLOAT16),
                         dtypeName);

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HKP_TEST_GFX950_CONV_WGRAD_AOT
