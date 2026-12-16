// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Smoke lane: proves the pinned install is consumable like a user would (find_package, headers,
// backend + plugins load), enumerates loaded engines, and checks one conv fprop against CPU ref.
//
//   HostConvGraphBuildsAndPlans        builds and plans a conv fprop graph
//   DeviceConvFpropMatchesCpuReference executes it on the device and compares with the CPU reference
//   DeviceListLoadedEngines            enumerates loaded backend engines and prints SMOKE_ENGINES
#include <harness/Compare.hpp>
#include <harness/DeviceBuffer.hpp>
#include <harness/Fill.hpp>
#include <harness/Handle.hpp>
#include <harness/Skip.hpp>

#include <hipdnn_backend.h>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_frontend.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceConvolution.hpp>

#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

using namespace hipdnn_frontend;
using hipdnn_data_sdk::utilities::generateStrides;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_data_sdk::utilities::TensorLayout;

namespace
{

constexpr int64_t N = 2, C = 3, H = 8, W = 8; // input NCHW
constexpr int64_t K = 4, R = 3, S = 3; // filter KCRS
constexpr int64_t PAD = 1, STRIDE = 1, DIL = 1;

struct ConvGraph
{
    std::shared_ptr<graph::Graph> graph = std::make_shared<graph::Graph>();
    std::shared_ptr<graph::TensorAttributes> x, w, y;
};

ConvGraph makeConvFpropGraph()
{
    ConvGraph g;
    g.graph->set_io_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);

    auto tensor = [](const std::vector<int64_t>& dims) {
        auto t = std::make_shared<graph::TensorAttributes>();
        t->set_dim(dims)
            .set_data_type(DataType::FLOAT)
            .set_stride(generateStrides(dims, TensorLayout::NCHW.strideOrder));
        return t;
    };
    g.x = tensor({N, C, H, W});
    g.w = tensor({K, C, R, S});

    graph::ConvFpropAttributes conv;
    conv.set_name("smoke_conv_fprop");
    conv.set_padding({PAD, PAD});
    conv.set_stride({STRIDE, STRIDE});
    conv.set_dilation({DIL, DIL});

    g.y = g.graph->conv_fprop(g.x, g.w, conv);
    g.y->set_output(true);
    return g;
}

} // namespace

// HOST-ONLY: validate() is pure frontend. The remaining steps (build_operation_graph,
// create_execution_plans, check_support, build_plans) need a handle; whether handle creation and
// planning work with every GPU hidden is exactly what this test establishes. If the handle cannot
// be created without a device, the test SKIPs with that reason (it does not pass silently) and the
// orchestrator records the limit; the Device test below covers the same steps with a GPU.
TEST(Smoke, HostConvGraphBuildsAndPlans)
{
    auto g = makeConvFpropGraph();
    ASSERT_TRUE(harness::good(g.graph->validate()));

    hipdnn_frontend::HipdnnHandlePtr handle;
    try
    {
        handle = harness::makeHandle();
    }
    catch(const std::exception& e)
    {
        GTEST_SKIP() << "HOST-ONLY LIMIT: handle creation needs a device here: " << e.what();
    }

    ASSERT_TRUE(harness::good(g.graph->build_operation_graph(*handle)));
    ASSERT_TRUE(harness::good(g.graph->create_execution_plans()));
    ASSERT_TRUE(harness::good(g.graph->check_support()));
    ASSERT_TRUE(harness::good(g.graph->build_plans()));

    int64_t workspaceSize = -1;
    ASSERT_TRUE(harness::good(g.graph->get_workspace_size(workspaceSize)));
    EXPECT_GE(workspaceSize, 0);
}

TEST(Smoke, DeviceConvFpropMatchesCpuReference)
{
    HARNESS_SKIP_IF_NO_DEVICE();

    auto g = makeConvFpropGraph();
    auto handle = harness::makeHandle();
    ASSERT_TRUE(harness::good(g.graph->validate()));
    ASSERT_TRUE(harness::good(g.graph->build_operation_graph(*handle)));
    ASSERT_TRUE(harness::good(g.graph->create_execution_plans()));
    ASSERT_TRUE(harness::good(g.graph->check_support()));
    ASSERT_TRUE(harness::good(g.graph->build_plans()));

    // Reference tensors (host only) come from the data SDK; data is filled by the harness.
    Tensor<float> xRef(g.x->get_dim(), TensorLayout::NCHW);
    Tensor<float> wRef(g.w->get_dim(), TensorLayout::NCHW);
    Tensor<float> yRef(g.y->get_dim(), TensorLayout::NCHW);
    const auto nx = static_cast<size_t>(xRef.elementCount());
    const auto nw = static_cast<size_t>(wRef.elementCount());
    const auto ny = static_cast<size_t>(yRef.elementCount());
    harness::fillRandom(xRef.memory().hostData(), nx, /*seed=*/1);
    harness::fillRandom(wRef.memory().hostData(), nw, /*seed=*/2);
    for(size_t i = 0; i < ny; ++i)
    {
        yRef.memory().hostData()[i] = 0.0f;
    }

    hipdnn_test_sdk::utilities::CpuFpReferenceConvolution::fprop(
        xRef, wRef, yRef, {STRIDE, STRIDE}, {DIL, DIL}, {PAD, PAD});

    auto dx = harness::DeviceBuffer::fromHost(
        std::vector<float>(xRef.memory().hostData(), xRef.memory().hostData() + nx));
    auto dw = harness::DeviceBuffer::fromHost(
        std::vector<float>(wRef.memory().hostData(), wRef.memory().hostData() + nw));
    harness::DeviceBuffer dy(ny * sizeof(float));
    dy.zero();

    int64_t workspaceSize = 0;
    ASSERT_TRUE(harness::good(g.graph->get_workspace_size(workspaceSize)));
    harness::DeviceBuffer workspace(static_cast<size_t>(workspaceSize));

    std::unordered_map<int64_t, void*> variantPack{
        {g.x->get_uid(), dx.get()}, {g.w->get_uid(), dw.get()}, {g.y->get_uid(), dy.get()}};
    ASSERT_TRUE(harness::good(g.graph->execute(*handle, variantPack, workspace.get())));
    HARNESS_HIP_CHECK(hipDeviceSynchronize());

    const auto impl = dy.toHost<float>();
    const auto ref = harness::toFloats(yRef.memory().hostData(), ny);
    EXPECT_TRUE(harness::allClose(ref, impl, harness::Dtype::FP32));
}

TEST(Smoke, DeviceListLoadedEngines)
{
    HARNESS_SKIP_IF_NO_DEVICE();

    int dev = 0;
    HARNESS_HIP_CHECK(hipGetDevice(&dev));
    hipDeviceProp_t prop{};
    HARNESS_HIP_CHECK(hipGetDeviceProperties(&prop, dev));

    char pciBuf[64] = {};
    const std::string pci
        = (hipDeviceGetPCIBusId(pciBuf, static_cast<int>(sizeof(pciBuf)), dev) == hipSuccess
           && pciBuf[0] != '\0')
              ? std::string(pciBuf)
              : std::string("unknown");

    char hostBuf[256] = {};
    std::string host = "unknown";
    if(gethostname(hostBuf, sizeof(hostBuf) - 1) == 0 && hostBuf[0] != '\0')
    {
        hostBuf[sizeof(hostBuf) - 1] = '\0';
        host = hostBuf;
    }

    int devCount = 0;
    HARNESS_HIP_CHECK(hipGetDeviceCount(&devCount));

    const std::string gcnArch
        = (prop.gcnArchName[0] != '\0') ? std::string(prop.gcnArchName) : std::string("unknown");
    const auto colonPos = gcnArch.find(':');
    const std::string baseArch
        = (colonPos == std::string::npos) ? gcnArch : gcnArch.substr(0, colonPos);

    const auto nowMs = []() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::system_clock::now().time_since_epoch())
            .count();
    };
    const auto startMs = nowMs();
    if(const char* holdEnv = std::getenv("XT_CONCURRENCY_HOLD_S"))
    {
        char* endPtr = nullptr;
        const long val = std::strtol(holdEnv, &endPtr, 10);
        if(endPtr != holdEnv && *endPtr == '\0' && val > 0)
        {
            const long clamped = (val > 120) ? 120 : val;
            std::this_thread::sleep_for(std::chrono::seconds(clamped));
        }
    }
    const auto endMs = nowMs();

    std::cout << "SMOKE_DEVICE: host=" << host << " pci=" << pci << " arch=" << baseArch
              << " gcn_arch=" << gcnArch << " devices=" << devCount << " start_ms=" << startMs
              << " end_ms=" << endMs << std::endl;

    auto handle = harness::makeHandle();
    size_t numEngines = 0;
    ASSERT_EQ(hipdnnGetEngineCount_ext(*handle, &numEngines), HIPDNN_STATUS_SUCCESS);
    ASSERT_GT(numEngines, 0u);

    std::set<std::string> engines;
    for(size_t i = 0; i < numEngines; ++i)
    {
        size_t engineNameLen = 0;
        size_t pluginNameLen = 0;
        size_t versionLen = 0;
        size_t typeLen = 0;
        ASSERT_EQ(hipdnnGetEngineInfo_ext(*handle,
                                          i,
                                          nullptr,
                                          nullptr,
                                          &engineNameLen,
                                          nullptr,
                                          &pluginNameLen,
                                          nullptr,
                                          &versionLen,
                                          nullptr,
                                          &typeLen),
                  HIPDNN_STATUS_SUCCESS);
        ASSERT_GT(engineNameLen, 0u);
        ASSERT_GT(pluginNameLen, 0u);
        ASSERT_GT(versionLen, 0u);
        ASSERT_GT(typeLen, 0u);

        std::vector<char> engineName(engineNameLen);
        std::vector<char> pluginName(pluginNameLen);
        std::vector<char> version(versionLen);
        std::vector<char> type(typeLen);
        ASSERT_EQ(hipdnnGetEngineInfo_ext(*handle,
                                          i,
                                          nullptr,
                                          engineName.data(),
                                          &engineNameLen,
                                          pluginName.data(),
                                          &pluginNameLen,
                                          version.data(),
                                          &versionLen,
                                          type.data(),
                                          &typeLen),
                  HIPDNN_STATUS_SUCCESS);

        const std::string name(engineName.data());
        ASSERT_FALSE(name.empty());
        engines.insert(name);
    }

    std::cout << "SMOKE_ENGINES: ";
    bool first = true;
    for(const auto& name : engines)
    {
        if(!first)
        {
            std::cout << ",";
        }
        std::cout << name;
        first = false;
    }
    std::cout << "\n";
}
