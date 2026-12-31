// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_frontend.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceSdpa.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/TensorDiff.hpp>

#include "../utils/Helpers.hpp"

using namespace hipdnn_frontend;
using namespace hipdnn_data_sdk;

namespace
{

template <typename InputType>
const char* dtypeTag()
{
    if constexpr(std::is_same_v<InputType, float>)
    {
        return "fp32";
    }
    else if constexpr(std::is_same_v<InputType, half>)
    {
        return "fp16";
    }
    else
    {
        return "bf16";
    }
}

const char* layoutTag(const TensorLayout& layout)
{
    return layout.name == TensorLayout::BSHD.name ? "bshd" : "bhsd";
}

std::string formatScale(float scale)
{
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6) << scale;
    return oss.str();
}

template <typename InputType>
float sdpaBwdTolerance()
{
    // SDPA backward accumulates across matrix multiplies and softmax derivatives,
    // requiring looser tolerances for 16-bit formats than single-op samples.
    if constexpr(std::is_same_v<InputType, float>)
    {
        return 2e-4f;
    }
    else if constexpr(std::is_same_v<InputType, half>)
    {
        return 1e-2f;
    }
    else
    {
        return 2e-2f;
    }
}

template <typename InputType>
void printFirstValues(const char* label, const InputType* data, size_t elementCount)
{
    const auto printCount = std::min<size_t>(10, elementCount);
    std::cout << "First " << printCount << " " << label << " values: ";
    for(size_t i = 0; i < printCount; ++i)
    {
        std::cout << static_cast<float>(data[i]) << " ";
    }
    std::cout << '\n';
}

// SDPA-specific runner: iterates over data types with BHSD and BSHD layouts.
// Both layouts are controlled via strides on TensorAttributes. Filtering mirrors
// runSdpa() in SdpaFprop.cpp: an empty config.dtype/config.layout means "run all",
// otherwise only the requested combination is run.
template <typename F>
bool runSdpa(F&& f)
{
    bool allPassed = true;

    warnOnUnknownEngineName(f.handle, f.config);

    const std::vector<std::string> dtypes = {"fp32", "fp16", "bf16"};
    const std::vector<std::pair<std::string, TensorLayout>> layouts
        = {{"bhsd", TensorLayout::BHSD}, {"bshd", TensorLayout::BSHD}};

    for(const auto& dt : dtypes)
    {
        if(!f.config.dtype.empty() && f.config.dtype != dt)
        {
            continue;
        }

        for(const auto& [layoutName, layout] : layouts)
        {
            if(!f.config.layout.empty() && f.config.layout != layoutName)
            {
                continue;
            }

            if(dt == "fp32")
            {
                allPassed &= f.template operator()<float, float>(layout);
            }
            else if(dt == "fp16")
            {
                allPassed &= f.template operator()<half, float>(layout);
            }
            else if(dt == "bf16")
            {
                allPassed &= f.template operator()<bfloat16, float>(layout);
            }
        }
    }

    return allPassed;
}

} // namespace

template <typename InputType, typename IntermediateType>
bool SampleRunner::operator()(const TensorLayout& layout)
{
    const auto inputType = getDataTypeEnumFromType<InputType>();

    std::cout << "Running SDPA backward graph " << inputType << " [" << layout << "]"
              << (config.cpuValidation ? " (with CPU validation)" : "")
              << (config.useRuntimePassByValue ? " [runtime-pass-by-value]" : "") << "...\n";

    // SDPA dimensions: [batch, num_heads, seq_len, head_dim]
    constexpr int64_t BATCH = 2;
    constexpr int64_t NUM_HEADS = 4;
    constexpr int64_t SEQ_LEN = 128;
    constexpr int64_t HEAD_DIM = 128;

    const auto graph = std::make_shared<graph::Graph>();
    graph->set_io_data_type(inputType)
        .set_intermediate_data_type(hipdnn_frontend::DataType::FLOAT)
        .set_compute_data_type(hipdnn_frontend::DataType::FLOAT);

    setPreferredEngine(graph, config);

    const auto qAttr = createTensor({BATCH, NUM_HEADS, SEQ_LEN, HEAD_DIM}, inputType, layout);
    const auto kAttr = createTensor({BATCH, NUM_HEADS, SEQ_LEN, HEAD_DIM}, inputType, layout);
    const auto vAttr = createTensor({BATCH, NUM_HEADS, SEQ_LEN, HEAD_DIM}, inputType, layout);
    const auto oAttr = createTensor({BATCH, NUM_HEADS, SEQ_LEN, HEAD_DIM}, inputType, layout);
    const auto doAttr = createTensor({BATCH, NUM_HEADS, SEQ_LEN, HEAD_DIM}, inputType, layout);

    // Softmax statistics (natural-log log-sum-exp: max(s) + log(sum(exp(s - max(s))))) from the
    // forward pass. Packed BHSD [B, H, S, 1] strides {H*S, S, 1, 1} satisfy the intersection of
    // ASM, FlyDSL, and CPU reference consumers.
    const auto statsAttr = createTensor(
        {BATCH, NUM_HEADS, SEQ_LEN, 1}, hipdnn_frontend::DataType::FLOAT, TensorLayout::BHSD);

    // Attn_scale is a pass-by-value scalar, not a device buffer.
    // Compile-time constant: value is baked into the op-graph at build() and requires no
    // variant-pack entry at execute().
    // Runtime pass-by-value (--runtime-pass-by-value): value is supplied as a host pointer in the
    // variant pack at execute(), allowing it to vary across executions without rebuilding the
    // graph.
    const float attnScaleDefault = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
    const auto attnScale = std::make_shared<graph::TensorAttributes>();
    attnScale->set_dim({1}).set_stride({1}).set_data_type(getDataTypeEnumFromType<float>());
    if(config.useRuntimePassByValue)
    {
        attnScale->set_as_runtime_parameter();
    }
    else
    {
        attnScale->set_compile_time_constant(attnScaleDefault);
    }

    graph::SdpaBackwardAttributes sdpaBwdAttrs;
    sdpaBwdAttrs.set_name("sdpa_bprop_node");
    sdpaBwdAttrs.set_attn_scale(attnScale);

    auto [dqAttr, dkAttr, dvAttr] = graph->sdpa_backward(
        qAttr, kAttr, vAttr, oAttr, doAttr, statsAttr, std::move(sdpaBwdAttrs));

    // Explicitly specify output dims and strides matching Q/K/V so BSHD runs do not fall back to
    // inferred BHSD strides.
    dqAttr->set_dim(qAttr->get_dim()).set_stride(qAttr->get_stride()).set_output(true);
    dkAttr->set_dim(kAttr->get_dim()).set_stride(kAttr->get_stride()).set_output(true);
    dvAttr->set_dim(vAttr->get_dim()).set_stride(vAttr->get_stride()).set_output(true);

    HIPDNN_FE_CHECK_SKIPPABLE(graph->build(handle));

    int64_t selectedEngineId = 0;
    HIPDNN_FE_CHECK(graph->get_execution_plan_engine_id(selectedEngineId));
    const auto selectedEngineName = getEngineName(handle, selectedEngineId);
    std::cout << "Graph build successful. Selected engine: " << selectedEngineName << '\n';

    utilities::Tensor<InputType> qTensor(qAttr->get_dim(), layout);
    utilities::Tensor<InputType> kTensor(kAttr->get_dim(), layout);
    utilities::Tensor<InputType> vTensor(vAttr->get_dim(), layout);
    utilities::Tensor<InputType> oTensor(oAttr->get_dim(), layout);
    utilities::Tensor<InputType> doTensor(doAttr->get_dim(), layout);
    utilities::Tensor<float> statsTensor(statsAttr->get_dim(), TensorLayout::BHSD);
    utilities::Tensor<InputType> dqTensor(dqAttr->get_dim(), layout);
    utilities::Tensor<InputType> dkTensor(dkAttr->get_dim(), layout);
    utilities::Tensor<InputType> dvTensor(dvAttr->get_dim(), layout);

    // Distinct reproducible seeds keep runs deterministic and gradients well-conditioned.
    qTensor.fillWithRandomValues(static_cast<InputType>(-1.0f), static_cast<InputType>(1.0f), 42U);
    kTensor.fillWithRandomValues(static_cast<InputType>(-1.0f), static_cast<InputType>(1.0f), 43U);
    vTensor.fillWithRandomValues(static_cast<InputType>(-1.0f), static_cast<InputType>(1.0f), 44U);
    doTensor.fillWithRandomValues(static_cast<InputType>(-1.0f), static_cast<InputType>(1.0f), 45U);
    dqTensor.fillWithValue(static_cast<InputType>(0.0f));
    dkTensor.fillWithValue(static_cast<InputType>(0.0f));
    dvTensor.fillWithValue(static_cast<InputType>(0.0f));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[qAttr->get_uid()] = qTensor.memory().deviceData();
    variantPack[kAttr->get_uid()] = kTensor.memory().deviceData();
    variantPack[vAttr->get_uid()] = vTensor.memory().deviceData();
    variantPack[doAttr->get_uid()] = doTensor.memory().deviceData();
    variantPack[dqAttr->get_uid()] = dqTensor.memory().deviceData();
    variantPack[dkAttr->get_uid()] = dkTensor.memory().deviceData();
    variantPack[dvAttr->get_uid()] = dvTensor.memory().deviceData();

    // Compute O and Stats on the CPU reference so backward execution does not depend on
    // forward-engine availability or compound forward rounding error. Because
    // CpuFpReferenceSdpa::forward marks oTensor and statsTensor host-modified, re-acquiring
    // deviceData() after each call ensures MigratableMemory uploads the fresh host buffers before
    // graph->execute() (critical when re-executing under --runtime-pass-by-value).
    const auto prepareForwardOutputs = [&](float scale) {
        hipdnn_test_sdk::utilities::CpuFpReferenceSdpa::forward(
            qTensor,
            kTensor,
            vTensor,
            oTensor,
            hipdnn_test_sdk::utilities::SdpaFwdOptions<float>{}.setScale(scale).setLse(
                &statsTensor));

        variantPack[oAttr->get_uid()] = oTensor.memory().deviceData();
        variantPack[statsAttr->get_uid()] = statsTensor.memory().deviceData();
    };

    float attnScaleVal = attnScaleDefault;
    if(config.useRuntimePassByValue)
    {
        variantPack[attnScale->get_uid()] = &attnScaleVal;
    }

    prepareForwardOutputs(attnScaleVal);

    int64_t workspaceSize = 0;
    HIPDNN_FE_CHECK(graph->get_workspace_size(workspaceSize));
    const utilities::Workspace workspace(static_cast<size_t>(workspaceSize));

    HIPDNN_FE_CHECK(graph->execute(handle, variantPack, workspace.get()));

    dqTensor.memory().markDeviceModified();
    dkTensor.memory().markDeviceModified();
    dvTensor.memory().markDeviceModified();

    printFirstValues("dQ", dqTensor.memory().hostData(), dqTensor.elementCount());
    printFirstValues("dK", dkTensor.memory().hostData(), dkTensor.elementCount());
    printFirstValues("dV", dvTensor.memory().hostData(), dvTensor.elementCount());

    // Structured bindings (dqAttr, dkAttr, dvAttr) cannot be captured directly in C++17 lambdas.
    const auto& dqAttrRef = dqAttr;
    const auto& dkAttrRef = dkAttr;
    const auto& dvAttrRef = dvAttr;

    const auto runCpuValidation = [&]() -> bool {
        std::cout << "Running CPU reference validation...\n";

        utilities::Tensor<InputType> dqRefTensor(dqAttrRef->get_dim(), layout);
        utilities::Tensor<InputType> dkRefTensor(dkAttrRef->get_dim(), layout);
        utilities::Tensor<InputType> dvRefTensor(dvAttrRef->get_dim(), layout);

        hipdnn_test_sdk::utilities::CpuFpReferenceSdpa::backward(
            qTensor,
            kTensor,
            vTensor,
            oTensor,
            doTensor,
            dqRefTensor,
            dkRefTensor,
            dvRefTensor,
            hipdnn_test_sdk::utilities::SdpaBwdOptions<float>{}
                .setScale(attnScaleVal)
                .setLse(&statsTensor));

        const float tolerance = sdpaBwdTolerance<InputType>();
        const auto validator
            = hipdnn_test_sdk::utilities::CpuFpReferenceValidation<InputType>(tolerance, tolerance);

        std::cout << "CPU reference validation:\n";
        const bool dqValid = hipdnn_test_sdk::utilities::validateAndReport<InputType>(
            std::cout, "dQ", validator, dqRefTensor, dqTensor, tolerance, tolerance);
        const bool dkValid = hipdnn_test_sdk::utilities::validateAndReport<InputType>(
            std::cout, "dK", validator, dkRefTensor, dkTensor, tolerance, tolerance);
        const bool dvValid = hipdnn_test_sdk::utilities::validateAndReport<InputType>(
            std::cout, "dV", validator, dvRefTensor, dvTensor, tolerance, tolerance);

        const bool passValid = dqValid && dkValid && dvValid;
        if(passValid)
        {
            std::cout << "VALIDATED: sdpa_bprop dtype=" << dtypeTag<InputType>()
                      << " layout=" << layoutTag(layout) << " scale=" << formatScale(attnScaleVal)
                      << " engine=" << selectedEngineName << '\n';
        }

        return passValid;
    };

    bool validationPassed = true;
    if(config.cpuValidation)
    {
        validationPassed = runCpuValidation();
    }

    // Demonstrate re-executing the same built backward graph with a different attn_scale value
    // without rebuilding. Recompute O and Stats for the new scale, upload them via deviceData(),
    // clear output buffers, and re-run execute().
    if(config.useRuntimePassByValue)
    {
        std::cout << "Re-executing with attn_scale = 1.0 (no rebuild required)...\n";
        attnScaleVal = 1.0f;
        prepareForwardOutputs(attnScaleVal);

        dqTensor.fillWithValue(static_cast<InputType>(0.0f));
        dkTensor.fillWithValue(static_cast<InputType>(0.0f));
        dvTensor.fillWithValue(static_cast<InputType>(0.0f));
        variantPack[dqAttr->get_uid()] = dqTensor.memory().deviceData();
        variantPack[dkAttr->get_uid()] = dkTensor.memory().deviceData();
        variantPack[dvAttr->get_uid()] = dvTensor.memory().deviceData();

        HIPDNN_FE_CHECK(graph->execute(handle, variantPack, workspace.get()));

        dqTensor.memory().markDeviceModified();
        dkTensor.memory().markDeviceModified();
        dvTensor.memory().markDeviceModified();

        printFirstValues(
            "dQ (attn_scale = 1.0)", dqTensor.memory().hostData(), dqTensor.elementCount());
        printFirstValues(
            "dK (attn_scale = 1.0)", dkTensor.memory().hostData(), dkTensor.elementCount());
        printFirstValues(
            "dV (attn_scale = 1.0)", dvTensor.memory().hostData(), dvTensor.elementCount());

        if(config.cpuValidation)
        {
            std::cout << "Re-validating against CPU reference with the updated attn_scale...\n";
            validationPassed = runCpuValidation() && validationPassed;
        }
    }

    std::cout << "SDPA backward graph execution complete for " << inputType << ".\n\n";
    return validationPassed;
}

int main(int argc, char* argv[])
{
    try
    {
        RETURN_SUCCESS_IF_NO_DEVICE();

        const auto config = parseCommandLineArgs(argc, argv, SampleType::SDPA);

        auto [handle, handleError] = createHipdnnHandle();
        HIPDNN_FE_CHECK(handleError);

        const bool allPassed = runSdpa(SampleRunner{*handle, config});

        if(allPassed)
        {
            std::cout << "All SDPA backward runs completed successfully.\n";
            return 0;
        }

        std::cout << "One or more SDPA backward runs failed validation.\n";
        return 1;
    }
    catch(const std::exception& e)
    {
        std::fprintf(stderr, "Unhandled exception: %s\n", e.what());
        return 1;
    }
}
