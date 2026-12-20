// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC) \
    && defined(HIPKERNELPROVIDER_PLUGIN_ENGINE_RELDIR)

#include <filesystem>
#include <system_error>

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>

#include "TestDescriptorRoot.hpp"

/**
 * @file JitkcTestEnvironment.cpp
 * @brief Points this test binary's jitkc client at the jitkc-worker staged beside the plugin.
 *
 * The plugin's jitkc client finds jitkc-worker beside the library that links it. This binary
 * links the client directly and runs from bin/, where no worker is, while the build and an
 * install stage the worker in the plugin engine directory (jitkc_host_worker,
 * cmake/HkpJitkc.cmake). Before the first test, this environment exports JITKC_WORKER_PATH to
 * that worker, relative to the binary, unless the caller set one. A worker that is not there is
 * not an error here: the prerequisite test (TestJitkcPrerequisites.cpp) reports it.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

class JitkcTestEnvironment : public ::testing::Environment
{
public:
    void SetUp() override
    {
        if(!hipdnn_data_sdk::utilities::getEnv("JITKC_WORKER_PATH").empty())
        {
            return;
        }
        const auto pluginDir = hip_kernel_provider::testing::descriptorSetRoot(
            HIPKERNELPROVIDER_PLUGIN_ENGINE_RELDIR);
        if(pluginDir.empty())
        {
            return;
        }
        const auto worker
            = pluginDir / hipdnn_data_sdk::utilities::getExecutableName("jitkc-worker");
        std::error_code error;
        if(std::filesystem::is_regular_file(worker, error) && !error)
        {
            hipdnn_data_sdk::utilities::setEnv("JITKC_WORKER_PATH", worker.string().c_str());
        }
    }
};

// Registered at static initialization, before main() runs the tests; gtest owns it.
[[maybe_unused]] ::testing::Environment* const JITKC_TEST_ENVIRONMENT
    = ::testing::AddGlobalTestEnvironment(new JitkcTestEnvironment);

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif
