// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/rmsnorm_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>
#include <nlohmann/json.hpp>

#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/JitkcEnginePacks.hpp"
#include "engines/kernel_ingestor_engine/JitkcFamilyPack.hpp"
#include "engines/kernel_ingestor_engine/JitkcKernelCode.hpp"

/**
 * @file JitkcTestRownormPack.cpp
 * @brief The pack of the test-only engine test:rownorm (hkp_engine.cmake beside this file).
 *
 * Built into the plugin only with HIPKERNELPROVIDER_JITKC_TESTS, and no shipped descriptor
 * names it: its catalog is packed into the `jitkc_fixtures` test root, which no Container
 * loads. It proves the generic registration (pack, label, dispatch symbols, order rule) and
 * the jitkc adapter's graph-to-launch path without a product engine. It is a family of one,
 * built with jitkcFamilyPack() the way a product family pack is, and registers the four
 * symbols rownorm's descriptor names (jitkc/tests/kernels/rownorm/rownorm.jitkcd.json,
 * `hipdnn.symbols`).
 *
 * It serves one hipDNN graph shape, the one rownorm computes: a single RMS-norm node in
 * inference (no bias, no saved statistic), x and y packed row-major and collapsible to
 * (rows, cols) over the normalised trailing axes, gamma one packed vector over those axes,
 * x, gamma and y in one dtype (f16, bf16 or f32), every operand 16-byte aligned (the
 * descriptor's `align`), and rows * cols within rownorm's i32 indexing. Everything else
 * declines. A kernel matches when its knob vector's dtype is the graph's and the jitkc
 * descriptor's constraints, facts and applicability hold for (rows, cols) on the device
 * (checkJitkcMatch). Prepare loads the kernel through the adapter (loadJitkcKernel: the
 * shipped object when prebuilt for the device, else a JIT compile) and sets its launch
 * geometry from the artifact (applyJitkcLaunchDims); launch packs x, gamma, y, rows, cols
 * and eps by descriptor param name and launches (launchJitkc).
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

namespace
{

constexpr std::string_view GRAPH_MATCHER_SYMBOL = "test.rownorm.graph_match";
constexpr std::string_view KERNEL_MATCHER_SYMBOL = "test.rownorm.kernel_match";
constexpr std::string_view SCORE_SYMBOL = "test.rownorm.score";
constexpr std::string_view DISPATCH_SYMBOL = "test.rownorm.dispatch";

constexpr std::string_view X_TOKEN = "test.rownorm.x.uid";
constexpr std::string_view SCALE_TOKEN = "test.rownorm.scale.uid";
constexpr std::string_view EPSILON_TOKEN = "test.rownorm.epsilon.uid";
constexpr std::string_view Y_TOKEN = "test.rownorm.y.uid";
constexpr std::string_view ROWS_TOKEN = "test.rownorm.rows";
constexpr std::string_view COLUMNS_TOKEN = "test.rownorm.columns";

/// The descriptor's `align` on x, gamma and y.
constexpr int64_t OPERAND_ALIGNMENT = 16;
/// rownorm indexes x and y as row * cols + c in i32, and takes rows and cols as i32.
constexpr int64_t MAX_ELEMENTS = std::numeric_limits<int32_t>::max();

const data_objects::TensorAttributes* findTensor(const MatchContext& context, int64_t uid)
{
    const auto& tensors = context.graph.getTensorMap();
    const auto it = tensors.find(uid);
    return it == tensors.end() ? nullptr : it->second;
}

/// The one RMS-norm node, or nullptr. Rows and cols are bound from the graph's shapes, so an
/// override-shape graph declines.
const data_objects::RMSNormAttributes* rmsNormNode(const MatchContext& context)
{
    if(context.graph.nodeCount() != 1 || context.graph.getGraph().is_override_shape_enabled())
    {
        return nullptr;
    }
    const auto& node = context.graph.getNodeWrapper(0);
    if(node.attributesType() != data_objects::NodeAttributes::RMSNormAttributes)
    {
        return nullptr;
    }
    return &node.attributesAs<data_objects::RMSNormAttributes>();
}

/// rownorm's `dtype` knob spelling of a graph dtype.
std::optional<std::string> knobDataType(data_objects::DataType dataType)
{
    switch(dataType)
    {
    case data_objects::DataType::HALF:
        return std::string("f16");
    case data_objects::DataType::BFLOAT16:
        return std::string("bf16");
    case data_objects::DataType::FLOAT:
        return std::string("f32");
    default:
        return std::nullopt;
    }
}

/// A device operand rownorm reads through a pointer: real, not pass-by-value, not ragged,
/// with dims and strides of rank >= @p minimumRank, and the descriptor's alignment.
bool isAlignedDeviceOperand(const data_objects::TensorAttributes& tensor, uint32_t minimumRank)
{
    const auto* dims = tensor.dims();
    const auto* strides = tensor.strides();
    return !tensor.virtual_() && !hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(&tensor)
           && !tensor.ragged_offset_tensor_uid().has_value() && dims != nullptr
           && strides != nullptr && strides->size() == dims->size() && dims->size() >= minimumRank
           && tensor.alignment() >= OPERAND_ALIGNMENT
           && tensor.alignment() % OPERAND_ALIGNMENT == 0;
}

/// Dense row-major (a unit axis's stride is never stepped along, so it is not checked), every
/// extent positive.
bool isPackedRowMajor(const data_objects::TensorAttributes& tensor)
{
    const auto& dims = *tensor.dims();
    const auto& strides = *tensor.strides();
    int64_t expected = 1;
    for(auto axis = static_cast<int64_t>(dims.size()) - 1; axis >= 0; --axis)
    {
        const auto index = static_cast<flatbuffers::uoffset_t>(axis);
        const int64_t extent = dims.Get(index);
        if(extent <= 0 || (extent != 1 && strides.Get(index) != expected)
           || expected > MAX_ELEMENTS / extent)
        {
            return false;
        }
        expected *= extent;
    }
    return true;
}

/// x as rownorm sees it: `rows` rows of `columns` normalised elements.
struct RowSplit
{
    int64_t rows = 0;
    int64_t columns = 0;
};

/// The normalised axes as the frontend reads them: the longest trailing run where gamma's
/// extent equals x's (never axis 0), gamma 1 on every axis before it, gamma aligned at the
/// innermost axis. Packed x then makes the axes before the run the rows and the run one
/// contiguous row. nullopt when gamma is a broadcast rownorm does not perform. @p x must be
/// packed (isPackedRowMajor).
std::optional<RowSplit> normalisedSplit(const data_objects::TensorAttributes& x,
                                        const data_objects::TensorAttributes& scale)
{
    const auto& xDims = *x.dims();
    const auto& scaleDims = *scale.dims();
    const auto rank = xDims.size();
    if(scaleDims.size() > rank)
    {
        return std::nullopt;
    }
    const auto offset = rank - scaleDims.size();
    const auto scaleExtent = [&](flatbuffers::uoffset_t axis) -> int64_t {
        return axis < offset ? 1 : scaleDims.Get(axis - offset);
    };
    auto start = rank;
    while(start > 1 && scaleExtent(start - 1) == xDims.Get(start - 1))
    {
        --start;
    }
    if(start == rank)
    {
        return std::nullopt;
    }
    RowSplit split{1, 1};
    for(flatbuffers::uoffset_t axis = 0; axis < rank; ++axis)
    {
        if(axis < start && scaleExtent(axis) != 1)
        {
            return std::nullopt;
        }
        int64_t& product = axis < start ? split.rows : split.columns;
        // No overflow: the caller checked x packed, which bounds its element count.
        product *= xDims.Get(axis);
    }
    return split;
}

bool sameDims(const data_objects::TensorAttributes& lhs, const data_objects::TensorAttributes& rhs)
{
    const auto& a = *lhs.dims();
    const auto& b = *rhs.dims();
    if(a.size() != b.size())
    {
        return false;
    }
    for(flatbuffers::uoffset_t axis = 0; axis < a.size(); ++axis)
    {
        if(a.Get(axis) != b.Get(axis))
        {
            return false;
        }
    }
    return true;
}

/// A finite, non-negative f32: anything else makes every output NaN or infinite.
bool isUsableEpsilon(double epsilon)
{
    return std::isfinite(epsilon) && epsilon >= 0.0
           && epsilon <= static_cast<double>(std::numeric_limits<float>::max());
}

std::optional<hipdnn_plugin_sdk::ScalarOperand> epsilonOperand(const MatchContext& context,
                                                               int64_t uid)
{
    try
    {
        return hipdnn_plugin_sdk::makeScalarOperand(context.graph.getTensorMap(), uid, "epsilon");
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException&)
    {
        return std::nullopt;
    }
}

/// The RMS-norm graphs rownorm computes (see the file comment); nullopt for any other.
std::optional<BoundTokens> graphMatches(const MatchContext& context)
{
    const auto* attributes = rmsNormNode(context);
    if(attributes == nullptr)
    {
        return std::nullopt;
    }
    const auto phase = attributes->forward_phase();
    if(attributes->bias_tensor_uid().has_value() || attributes->inv_rms_tensor_uid().has_value()
       || (phase != data_objects::NormFwdPhase::NOT_SET
           && phase != data_objects::NormFwdPhase::INFERENCE))
    {
        return std::nullopt;
    }
    // rownorm accumulates in f32: at least what FLOAT, HALF or BFLOAT16 asks for.
    const auto computeType = context.graph.getNodeWrapper(0).computeDataType();
    if(computeType != data_objects::DataType::UNSET && computeType != data_objects::DataType::FLOAT
       && computeType != data_objects::DataType::HALF
       && computeType != data_objects::DataType::BFLOAT16)
    {
        return std::nullopt;
    }

    const auto* x = findTensor(context, attributes->x_tensor_uid());
    const auto* scale = findTensor(context, attributes->scale_tensor_uid());
    const auto* y = findTensor(context, attributes->y_tensor_uid());
    if(x == nullptr || scale == nullptr || y == nullptr || !isAlignedDeviceOperand(*x, 2)
       || !isAlignedDeviceOperand(*y, 2) || !isAlignedDeviceOperand(*scale, 1))
    {
        return std::nullopt;
    }
    // rownorm reads x, gamma and y in its one `dtype`.
    if(!knobDataType(x->data_type()).has_value() || scale->data_type() != x->data_type()
       || y->data_type() != x->data_type())
    {
        return std::nullopt;
    }
    if(!sameDims(*x, *y) || !isPackedRowMajor(*x) || !isPackedRowMajor(*y)
       || !isPackedRowMajor(*scale))
    {
        return std::nullopt;
    }
    const auto split = normalisedSplit(*x, *scale);
    if(!split.has_value() || split->rows * split->columns > MAX_ELEMENTS)
    {
        return std::nullopt;
    }

    // Epsilon is one scalar, fixed in the graph (checked here) or supplied at execute
    // (checked by launch()).
    const auto* epsilonTensor = findTensor(context, attributes->epsilon_tensor_uid());
    if(epsilonTensor == nullptr || epsilonTensor->dims() == nullptr)
    {
        return std::nullopt;
    }
    for(const auto extent : *epsilonTensor->dims())
    {
        if(extent != 1)
        {
            return std::nullopt;
        }
    }
    const auto epsilon = epsilonOperand(context, attributes->epsilon_tensor_uid());
    if(!epsilon.has_value()
       || (!epsilon->isRuntimeUserSupplied
           && !isUsableEpsilon(hipdnn_plugin_sdk::toDouble(epsilon->bakedDefault))))
    {
        return std::nullopt;
    }

    BoundTokens bound;
    bound[std::string(X_TOKEN)] = attributes->x_tensor_uid();
    bound[std::string(SCALE_TOKEN)] = attributes->scale_tensor_uid();
    bound[std::string(EPSILON_TOKEN)] = attributes->epsilon_tensor_uid();
    bound[std::string(Y_TOKEN)] = attributes->y_tensor_uid();
    bound[std::string(ROWS_TOKEN)] = split->rows;
    bound[std::string(COLUMNS_TOKEN)] = split->columns;
    return bound;
}

int64_t requireBoundInt(const BoundTokens& bound, std::string_view token)
{
    const auto value = tryGetBoundInt(bound, token);
    if(!value.has_value())
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                                       "test:rownorm is missing bound token '"
                                                           + std::string(token) + "'");
    }
    return *value;
}

/// The `dtype` of the knob vector the adapter compiles or loaded for @p kernel, in the
/// adapter's order: the artifact's knobs, else the `jitkc` source's own knobs, else the
/// UKD's metadata.
std::optional<std::string> kernelDataType(const KernelDefinition& kernel)
{
    const auto artifact = kernel.metadata.find("jitkc_artifact");
    if(artifact != kernel.metadata.end())
    {
        const auto* text = std::get_if<std::string>(&artifact->second);
        if(text != nullptr && !text->empty())
        {
            const auto parsed = nlohmann::json::parse(*text, nullptr, false);
            if(parsed.is_object() && parsed.contains("knobs") && parsed["knobs"].is_object()
               && parsed["knobs"].contains("dtype") && parsed["knobs"]["dtype"].is_string())
            {
                return parsed["knobs"]["dtype"].get<std::string>();
            }
            return std::nullopt;
        }
    }
    const auto* source = singleLaunchSource(kernel);
    if(source != nullptr && source->kind == KernelSourceKind::JITKC)
    {
        const auto knob = source->knobs.find("dtype");
        if(knob != source->knobs.end())
        {
            const auto* value = std::get_if<std::string>(&knob->second);
            return value != nullptr ? std::optional<std::string>(*value) : std::nullopt;
        }
    }
    const auto field = kernel.metadata.find("dtype");
    if(field == kernel.metadata.end())
    {
        return std::nullopt;
    }
    const auto* value = std::get_if<std::string>(&field->second);
    return value != nullptr ? std::optional<std::string>(*value) : std::nullopt;
}

/// rows and cols as rownorm's params, for checkJitkcMatch and the launch geometry.
JitkcArgs problemArgs(int64_t rows, int64_t columns)
{
    auto args = makeJitkcArgs();
    jitkcArgsSetInt(args.get(), "rows", rows);
    jitkcArgsSetInt(args.get(), "cols", columns);
    return args;
}

bool kernelMatches(const MatchContext& context,
                   const BoundTokens& bound,
                   const KernelDefinition& kernel)
{
    const auto* attributes = rmsNormNode(context);
    if(attributes == nullptr)
    {
        return false;
    }
    const auto* x = findTensor(context, attributes->x_tensor_uid());
    const auto graphType = x != nullptr ? knobDataType(x->data_type()) : std::nullopt;
    if(!graphType.has_value() || kernelDataType(kernel) != graphType)
    {
        return false;
    }
    const auto rows = tryGetBoundInt(bound, ROWS_TOKEN);
    const auto columns = tryGetBoundInt(bound, COLUMNS_TOKEN);
    if(!rows.has_value() || !columns.has_value())
    {
        return false;
    }
    // The descriptor's knob constraints (block a multiple of the wave size), param facts
    // and applicability (cols % vec == 0) for this problem on this device, and a compile
    // worker when the kernel is not prebuilt for it.
    return checkJitkcMatch(context, kernel, *problemArgs(*rows, *columns)).empty();
}

/// A shipped object first (the catalog offers one only for its own arch): it loads without a
/// compile. Then the descriptor's priority.
double score(const MatchContext& /*context*/,
             const BoundTokens& /*bound*/,
             const KernelDefinition& kernel)
{
    const auto* source = singleLaunchSource(kernel);
    const bool shipped = source != nullptr && source->kind == KernelSourceKind::KPACK;
    return (shipped ? 1000.0 : 0.0) + static_cast<double>(kernel.priority);
}

/// The loaded kernel and what launch() reads, resolved once at prepare.
struct PreparedRownorm : PreparedDispatch
{
    explicit PreparedRownorm(JitkcLoadedKernel kernel)
        : loaded(std::move(kernel))
    {
    }

    JitkcLoadedKernel loaded;
    int64_t x = 0;
    int64_t scale = 0;
    int64_t y = 0;
    hipdnn_plugin_sdk::ScalarOperand epsilon;
    int64_t rows = 0;
    int64_t columns = 0;
};

class DispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    /// One workgroup per row, reducing in LDS: no workspace.
    size_t workspaceBytes(const MatchContext& /*context*/,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& /*kernel*/) const override
    {
        return 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        const int64_t rows = requireBoundInt(bound, ROWS_TOKEN);
        const int64_t columns = requireBoundInt(bound, COLUMNS_TOKEN);
        const int64_t epsilonUid = requireBoundInt(bound, EPSILON_TOKEN);
        // The shipped object when it is prebuilt for this device, else a JIT compile; a
        // failed compile declines this candidate (NOT_APPLICABLE).
        auto loaded = loadJitkcKernel(context, kernel, nullptr);
        // Grid (rows workgroups) and workgroup (the `block` knob) from the artifact's launch
        // formulas, which read only rows and cols.
        applyJitkcLaunchDims(loaded.code, *loaded.artifact, *problemArgs(rows, columns));
        auto prepared = std::make_unique<PreparedRownorm>(std::move(loaded));
        prepared->x = requireBoundInt(bound, X_TOKEN);
        prepared->scale = requireBoundInt(bound, SCALE_TOKEN);
        prepared->y = requireBoundInt(bound, Y_TOKEN);
        prepared->epsilon = hipdnn_plugin_sdk::makeScalarOperand(
            context.graph.getTensorMap(), epsilonUid, "epsilon");
        prepared->rows = rows;
        prepared->columns = columns;
        return prepared;
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* /*workspace*/) const override
    {
        const auto& plan = dynamic_cast<const PreparedRownorm&>(prepared);
        const double epsilon = hipdnn_plugin_sdk::toDouble(
            hipdnn_plugin_sdk::resolveScalarOperand(plan.epsilon, deviceBuffers, numDeviceBuffers));
        if(!isUsableEpsilon(epsilon))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                "test:rownorm needs a finite, non-negative f32 epsilon; this execution supplied "
                    + std::to_string(epsilon));
        }
        const auto find = [&](int64_t uid) {
            return hipdnn_plugin_sdk::findDeviceBuffer(uid, deviceBuffers, numDeviceBuffers).ptr;
        };
        // By descriptor param name: launchJitkc packs them at the artifact's kernarg offsets.
        auto args = problemArgs(plan.rows, plan.columns);
        jitkcArgsSetPtr(args.get(), "x", find(plan.x));
        jitkcArgsSetPtr(args.get(), "gamma", find(plan.scale));
        jitkcArgsSetPtr(args.get(), "y", find(plan.y));
        jitkcArgsSetFloat(args.get(), "eps", epsilon);
        launchJitkc(plan.loaded.code, *plan.loaded.artifact, *args, handle.getStream());
    }
};

void registerSymbols(SymbolScope<Handle>& scope)
{
    static const DispatchHandler s_dispatchHandler;
    scope.add(std::string(GRAPH_MATCHER_SYMBOL), &graphMatches);
    scope.add(std::string(KERNEL_MATCHER_SYMBOL), &kernelMatches);
    scope.add(std::string(SCORE_SYMBOL), &score);
    scope.add(std::string(DISPATCH_SYMBOL), &s_dispatchHandler);
}

// The engine's description. Its order rule is stated the way a product engine's is: the jitkc
// engine ranks after the shipped engine it overlaps.
JitkcEngineDescription rownormEngine()
{
    return JitkcEngineDescription{"test:rownorm",
                                  &registerSymbols,
                                  &resetJitkcPrebuiltCaches,
                                  {DISPATCH_SYMBOL},
                                  {EngineOrderRule{RMS_NORM_FWD_ENGINE_NAME, "test:rownorm"}}};
}

} // namespace

JitkcEnginePack jitkcEnginePackTestRownorm()
{
    return jitkcFamilyPack<&rownormEngine>(HKP_JITKC_PACK_LABEL);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
