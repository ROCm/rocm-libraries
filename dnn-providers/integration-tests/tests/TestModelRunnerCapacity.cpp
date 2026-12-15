// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "model-runner/Capacity.hpp"

namespace mr = hipdnn_integration_tests::model_runner;

namespace
{

bool contains(const std::string& text, const std::string& part)
{
    return text.find(part) != std::string::npos;
}

mr::TensorBytes
    input(std::int64_t uid, std::uint64_t elements, std::uint32_t elementBytes, bool deviceFilled)
{
    return {uid, elements, elementBytes, true, deviceFilled};
}

mr::TensorBytes output(std::int64_t uid, std::uint64_t elements, std::uint32_t elementBytes)
{
    return {uid, elements, elementBytes, false, false};
}

} // namespace

TEST(TestModelRunnerCapacity, CapacityFootprintCountsEveryLiveBuffer)
{
    // Inputs 2 x 2,000,000 bytes; engine outputs 1,000,000; oracle outputs 1,000,000. The
    // second fill holds both inputs and 4 x 1,000,000 bytes of float scratch.
    const mr::Footprint bf16 = mr::footprint(
        {input(1, 1000000, 2, true), input(2, 1000000, 2, true), output(3, 500000, 2)}, true);
    EXPECT_EQ(bf16.hostBytes, 6000000U);
    EXPECT_EQ(bf16.deviceBytes, 8000000U);

    // One bf16 input filled on the device: 2,000,000 bytes of input plus 4,000,000 of scratch.
    const mr::Footprint scratch
        = mr::footprint({input(1, 1000000, 2, true), output(2, 1, 2)}, true);
    EXPECT_EQ(scratch.hostBytes, 2000004U);
    EXPECT_EQ(scratch.deviceBytes, 6000000U);

    // The same count in fp32 needs no scratch: inputs 4,000,000 plus outputs 2 x 4.
    const mr::Footprint fp32 = mr::footprint({input(1, 1000000, 4, true), output(2, 1, 4)}, true);
    EXPECT_EQ(fp32.hostBytes, 4000008U);
    EXPECT_EQ(fp32.deviceBytes, 4000008U);

    // An input filled on the host needs no scratch either.
    const mr::Footprint hostFilled
        = mr::footprint({input(1, 1000000, 2, false), output(2, 1, 2)}, true);
    EXPECT_EQ(hostFilled.deviceBytes, 2000004U);
}

TEST(TestModelRunnerCapacity, FillPeakFollowsTheFillOrderNotTheListOrder)
{
    // Ascending uid: the 2,000,000-byte input and its 4,000,000 bytes of scratch peak at
    // 6,000,000; the second input (1,000,000 bytes) then adds 2,000,000 of scratch to 3,000,000.
    // Descending uid would peak at 3,000,000 + 4,000,000.
    const mr::Footprint listedLastFirst = mr::footprint(
        {input(20, 500000, 2, true), input(10, 1000000, 2, true), output(30, 1, 2)}, true);
    EXPECT_EQ(listedLastFirst.deviceBytes, 6000000U);

    const mr::Footprint listedInOrder = mr::footprint(
        {input(10, 1000000, 2, true), input(20, 500000, 2, true), output(30, 1, 2)}, true);
    EXPECT_EQ(listedInOrder.deviceBytes, 6000000U);
}

TEST(TestModelRunnerCapacity, HostOracleOutputsAreNotChargedToTheDevice)
{
    const std::vector<mr::TensorBytes> tensors{input(1, 1000000, 4, false), output(2, 1000000, 4)};
    const mr::Footprint gpuOracle = mr::footprint(tensors, true);
    EXPECT_EQ(gpuOracle.hostBytes, 12000000U);
    EXPECT_EQ(gpuOracle.deviceBytes, 12000000U);

    const mr::Footprint cpuOracle = mr::footprint(tensors, false);
    EXPECT_EQ(cpuOracle.hostBytes, 12000000U);
    EXPECT_EQ(cpuOracle.deviceBytes, 8000000U);
}

TEST(TestModelRunnerCapacity, TheSeededDropoutMaskIsHeldOnTheSidesThatDrawIt)
{
    const std::vector<mr::TensorBytes> tensors{input(1, 1000000, 4, false), output(2, 1000000, 4)};
    const std::uint64_t mask = 4ULL * 2 * 3 * 100 * 200;

    const mr::Footprint none = mr::footprint(tensors, true);
    EXPECT_EQ(none.hostBytes, 12000000U);
    EXPECT_EQ(none.deviceBytes, 12000000U);

    const mr::Footprint deviceOnly = mr::footprint(tensors, true, 0, mask);
    EXPECT_EQ(deviceOnly.hostBytes, 12000000U);
    EXPECT_EQ(deviceOnly.deviceBytes, 12000000U + mask);

    const mr::Footprint hostOnly = mr::footprint(tensors, false, mask, 0);
    EXPECT_EQ(hostOnly.hostBytes, 12000000U + mask);
    EXPECT_EQ(hostOnly.deviceBytes, 8000000U);

    const mr::Footprint both = mr::footprint(tensors, false, mask, mask);
    EXPECT_EQ(both.hostBytes, 12000000U + mask);
    EXPECT_EQ(both.deviceBytes, 8000000U + mask);
}

TEST(TestModelRunnerCapacity, CapacityProblemNamesRequiredAndAvailable)
{
    const mr::Footprint needed{1000, 2000};
    const std::uint64_t limit = 100;

    EXPECT_TRUE(mr::capacityProblem(needed, 1000, 2000, limit, 0, 0).empty());
    EXPECT_TRUE(mr::capacityProblem(needed, std::nullopt, std::nullopt, limit, 100, 7).empty());

    const std::string host = mr::capacityProblem(needed, 999, 5000, limit, 0, 0);
    EXPECT_TRUE(contains(host, "host"));
    EXPECT_TRUE(contains(host, "1000"));
    EXPECT_TRUE(contains(host, "999"));
    EXPECT_FALSE(contains(host, "device"));

    const std::string device = mr::capacityProblem(needed, 5000, 1999, limit, 0, 0);
    EXPECT_TRUE(contains(device, "device"));
    EXPECT_TRUE(contains(device, "2000"));
    EXPECT_TRUE(contains(device, "1999"));
    EXPECT_FALSE(contains(device, "host"));

    const std::string both = mr::capacityProblem(needed, 999, 1999, limit, 0, 0);
    EXPECT_TRUE(contains(both, "host"));
    EXPECT_TRUE(contains(both, "device"));
    EXPECT_TRUE(contains(both, "999"));
    EXPECT_TRUE(contains(both, "1999"));

    const std::string launch = mr::capacityProblem(needed, 5000, 5000, limit, 101, 42);
    EXPECT_TRUE(contains(launch, "launch limit"));
    EXPECT_TRUE(contains(launch, "tensor 42"));
    EXPECT_TRUE(contains(launch, "101"));
    EXPECT_TRUE(contains(launch, "100"));
    EXPECT_FALSE(contains(launch, "host"));
    EXPECT_FALSE(contains(launch, "device"));

    EXPECT_TRUE(mr::capacityProblem(needed, 5000, 5000, limit, 100, 42).empty());
}

TEST(TestModelRunnerCapacity, CgroupLevelsListTheProcessGroupAndItsAncestors)
{
    const std::vector<std::string> nested{"/a/b/c", "/a/b", "/a", ""};
    EXPECT_EQ(mr::cgroupLevels("0::/a/b/c\n"), nested);

    const std::vector<std::string> root{""};
    EXPECT_EQ(mr::cgroupLevels("0::/\n"), root);
    EXPECT_EQ(mr::cgroupLevels(""), root);
    EXPECT_EQ(mr::cgroupLevels("12:memory:/legacy\n"), root);

    const std::vector<std::string> hybrid{"/p", ""};
    EXPECT_EQ(mr::cgroupLevels("12:memory:/legacy\n0::/p\n"), hybrid);
}

TEST(TestModelRunnerCapacity, CgroupHeadroomTakesTheLeastRoomAndIgnoresMax)
{
    EXPECT_EQ(mr::cgroupHeadroom({{"max\n", "5\n"}, {"1000\n", "400\n"}, {"2000\n", "100\n"}}),
              std::optional<std::uint64_t>(600));

    EXPECT_EQ(mr::cgroupHeadroom({{"max\n", "5\n"}, {"", ""}, {"max\n", "9\n"}}), std::nullopt);

    EXPECT_EQ(mr::cgroupHeadroom({{"1000\n", "1500\n"}, {"5000\n", "1\n"}}),
              std::optional<std::uint64_t>(0));
}
