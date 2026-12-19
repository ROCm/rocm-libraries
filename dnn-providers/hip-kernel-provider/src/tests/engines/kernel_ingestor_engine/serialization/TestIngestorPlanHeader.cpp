// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include <flatbuffers/flatbuffer_builder.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/GenericPlan.hpp>
#include <hipdnn_plugin_sdk/ingestor/IDeviceResolver.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/SlotProgramBenchmark.hpp>

#include "engines/kernel_ingestor_engine/IngestorPlanCapture.hpp"
#include "engines/kernel_ingestor_engine/IngestorPlanRestore.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"
#include "engines/kernel_ingestor_engine/SlottedDispatchSerialization.hpp"
#include "engines/kernel_ingestor_engine/serialization/IngestorPlanCodec.hpp"
#include "engines/kernel_ingestor_engine/serialization/IngestorPlanHeader.hpp"
#include "engines/kernel_ingestor_engine/serialization/IngestorPlanPayload.hpp"
#include "engines/kernel_ingestor_engine/serialization/IngestorPlanRefusal.hpp"
#include "engines/kernel_ingestor_engine/serialization/IngestorPlanTestUtilities.hpp"
#include "utilities/Digest.hpp"

// The header in front of a saved ingestor plan: its exact bytes, and the order of the
// reader's checks. No GPU is used.
namespace hip_kernel_provider::kernel_ingestor_engine::serialization
{
namespace
{

constexpr size_t MAJOR_OFFSET = 4;
constexpr size_t MINOR_OFFSET = 6;
constexpr size_t KIND_OFFSET = 8;
constexpr size_t HEADER_SIZE_OFFSET = 10;
constexpr size_t DIGEST_OFFSET = 16;
constexpr size_t HEADER_SIZE = 48;

IngestorPlanDigest knownDigest()
{
    IngestorPlanDigest digest{};
    for(size_t index = 0; index < digest.size(); ++index)
    {
        digest[index] = static_cast<uint8_t>(0xA0U + index);
    }
    return digest;
}

std::vector<uint8_t> validHeader()
{
    return encodeIngestorPlanHeader(IngestorPlanKind::SINGLE_KERNEL_PLAN, knownDigest());
}

void setU16(std::vector<uint8_t>& bytes, size_t offset, uint16_t value)
{
    bytes[offset] = static_cast<uint8_t>(value & 0xFFU);
    bytes[offset + 1] = static_cast<uint8_t>(value >> 8U);
}

void expectHeaderRefusal(const std::vector<uint8_t>& bytes,
                         size_t size,
                         hipdnnPluginStatus_t status,
                         const std::string& phrase)
{
    expectIngestorPlanRefusal(
        [&]() { decodeIngestorPlanHeader(bytes.data(), size); }, status, phrase);
}

TEST(TestIngestorPlanHeader, WritesTheFortyEightByteLayoutLittleEndian)
{
    // Integers are little-endian.
    std::vector<uint8_t> expected;
    const auto append = [&expected](std::initializer_list<uint8_t> bytes) {
        expected.insert(expected.end(), bytes.begin(), bytes.end());
    };
    append({0x48, 0x4B, 0x49, 0x50}); // marker HKIP
    append({0x01, 0x00}); // format major 1
    append({0x00, 0x00}); // format minor 0
    append({0x01, 0x00}); // kind SINGLE_KERNEL_PLAN
    append({0x30, 0x00}); // header size 48
    append({0x00, 0x00, 0x00, 0x00}); // reserved
    const IngestorPlanDigest digest = knownDigest();
    expected.insert(expected.end(), digest.begin(), digest.end());

    EXPECT_EQ(validHeader(), expected);
    EXPECT_EQ(INGESTOR_PLAN_HEADER_SIZE, HEADER_SIZE);
    EXPECT_EQ(INGESTOR_PLAN_DIGEST_OFFSET, DIGEST_OFFSET);
}

TEST(TestIngestorPlanHeader, WritesAKindTwoHeaderWithMinorOne)
{
    const std::vector<uint8_t> bytes
        = encodeIngestorPlanHeader(IngestorPlanKind::MULTI_KERNEL_PLAN, knownDigest());

    ASSERT_EQ(bytes.size(), HEADER_SIZE);
    EXPECT_EQ(bytes[MAJOR_OFFSET], 0x01);
    EXPECT_EQ(bytes[MAJOR_OFFSET + 1], 0x00);
    EXPECT_EQ(bytes[MINOR_OFFSET], 0x01); // format minor 1
    EXPECT_EQ(bytes[MINOR_OFFSET + 1], 0x00);
    EXPECT_EQ(bytes[KIND_OFFSET], 0x02); // kind MULTI_KERNEL_PLAN
    EXPECT_EQ(bytes[KIND_OFFSET + 1], 0x00);

    const IngestorPlanHeader header = decodeIngestorPlanHeader(bytes.data(), bytes.size());
    EXPECT_EQ(header.kind, IngestorPlanKind::MULTI_KERNEL_PLAN);
    EXPECT_EQ(header.formatMinor, ingestorPlanMinorOf(IngestorPlanKind::MULTI_KERNEL_PLAN));
}

TEST(TestIngestorPlanHeader, RefusesToWriteAKindThisProviderDoesNotWrite)
{
    // The value 0 is never written, and 4 is not assigned.
    for(const uint16_t kind : {uint16_t{0}, uint16_t{4}})
    {
        SCOPED_TRACE("kind " + std::to_string(kind));
        expectPluginInternalError(
            [&]() { encodeIngestorPlanHeader(static_cast<IngestorPlanKind>(kind), knownDigest()); },
            "no format minor for ingestor plan kind " + std::to_string(kind));
    }
}

TEST(TestIngestorPlanHeader, RejectsAPayloadShorterThanTheFixedFields)
{
    const std::vector<uint8_t> bytes = validHeader();
    for(size_t size = 0; size < DIGEST_OFFSET; ++size)
    {
        SCOPED_TRACE("size " + std::to_string(size));
        expectHeaderRefusal(bytes, size, HIPDNN_PLUGIN_STATUS_INVALID_VALUE, "truncated");
    }
    expectIngestorPlanRefusal([]() { decodeIngestorPlanHeader(nullptr, HEADER_SIZE); },
                              HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                              "truncated");
}

TEST(TestIngestorPlanHeader, RejectsAWrongMarker)
{
    std::vector<uint8_t> bytes = validHeader();
    bytes[1] = 'X';
    expectHeaderRefusal(
        bytes, bytes.size(), HIPDNN_PLUGIN_STATUS_INVALID_VALUE, "not an ingestor plan");
}

TEST(TestIngestorPlanHeader, RefusesAnotherMajorVersion)
{
    for(const uint16_t major : {uint16_t{0}, uint16_t{2}})
    {
        SCOPED_TRACE("major " + std::to_string(major));
        std::vector<uint8_t> bytes = validHeader();
        setU16(bytes, MAJOR_OFFSET, major);
        const std::string payloadVersion = "version " + std::to_string(major) + ".0 ";
        expectHeaderRefusal(
            bytes, bytes.size(), HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE, payloadVersion);
        expectHeaderRefusal(bytes,
                            bytes.size(),
                            HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
                            "1.0 to " + std::to_string(INGESTOR_PLAN_FORMAT_MAJOR) + "."
                                + std::to_string(INGESTOR_PLAN_FORMAT_MINOR));
    }
}

TEST(TestIngestorPlanHeader, RefusesANewerMinorVersion)
{
    const auto newer = static_cast<uint16_t>(INGESTOR_PLAN_FORMAT_MINOR + 1);
    std::vector<uint8_t> bytes = validHeader();
    setU16(bytes, MINOR_OFFSET, newer);
    expectHeaderRefusal(bytes,
                        bytes.size(),
                        HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
                        "version 1." + std::to_string(newer) + " ");
}

TEST(TestIngestorPlanHeader, ReadableVersionRuleAcceptsAnyMinorUpToTheReaders)
{
    for(uint16_t minor = 0; minor <= 3; ++minor)
    {
        EXPECT_TRUE(detail::isReadableIngestorPlanVersion(1, minor, 1, 3)) << "1." << minor;
    }
    EXPECT_FALSE(detail::isReadableIngestorPlanVersion(1, 4, 1, 3));
    for(uint16_t minor = 0; minor <= 4; ++minor)
    {
        EXPECT_FALSE(detail::isReadableIngestorPlanVersion(0, minor, 1, 3)) << "0." << minor;
        EXPECT_FALSE(detail::isReadableIngestorPlanVersion(2, minor, 1, 3)) << "2." << minor;
    }
}

TEST(TestIngestorPlanHeader, AFormat1Point0ReaderRefusesAFormat1Point1Payload)
{
    EXPECT_FALSE(detail::isReadableIngestorPlanVersion(1, 1, 1, 0));
    EXPECT_TRUE(detail::isReadableIngestorPlanVersion(1, 0, 1, 1));
}

TEST(TestIngestorPlanHeader, RefusesAnUnknownKind)
{
    for(const uint16_t kind : {uint16_t{0}, uint16_t{4}})
    {
        SCOPED_TRACE("kind " + std::to_string(kind));
        std::vector<uint8_t> bytes = validHeader();
        setU16(bytes, KIND_OFFSET, kind);
        expectHeaderRefusal(bytes,
                            bytes.size(),
                            HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
                            "unknown ingestor plan kind " + std::to_string(kind));
    }

    std::vector<uint8_t> bytes = validHeader();
    setU16(bytes, KIND_OFFSET, static_cast<uint16_t>(IngestorPlanKind::MULTI_KERNEL_PLAN));
    EXPECT_EQ(decodeIngestorPlanHeader(bytes.data(), bytes.size()).kind,
              IngestorPlanKind::MULTI_KERNEL_PLAN);
}

TEST(TestIngestorPlanHeader, SlotProgramUsesTheNewMinorVersion)
{
    auto bytes = encodeIngestorPlanHeader(IngestorPlanKind::SLOT_PROGRAM, {});
    const auto header = decodeIngestorPlanHeader(bytes.data(), bytes.size());
    EXPECT_EQ(header.kind, IngestorPlanKind::SLOT_PROGRAM);
    EXPECT_EQ(bytes[KIND_OFFSET], 0x03);
    EXPECT_EQ(header.formatMinor, 2);
    setU16(bytes, MINOR_OFFSET, 1);
    expectHeaderRefusal(bytes, bytes.size(), HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE, "kind");
}

TEST(TestIngestorPlanHeader, SlotProgramProviderVersionIsDiagnostic)
{
    SlotProgramPayload payload;
    payload.graph = {1};
    payload.providerVersion = "999.0.0";
    SlotStagePayload stage;
    stage.name = "prep";
    stage.dispatch.dispatchSymbol = "hipkernel.test.dispatch.v1";
    hipdnn_plugin_sdk::ingestor::SavedKernelCode image;
    image.sourceKind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::KPACK;
    image.symbol = "test_kernel";
    image.target = "gfx1250";
    image.codeObject = {42};
    image.sha256 = utilities::sha256Hex(image.codeObject.data(), image.codeObject.size());
    stage.launches.emplace_back("", std::move(image));
    payload.stages.push_back(std::move(stage));

    const auto encoded = encodeSlotProgram(std::move(payload));
    EXPECT_EQ(decodeSlotProgram(encoded.bytes.get(), encoded.size).providerVersion, "999.0.0");
}

TEST(TestIngestorPlanHeader, SlotProgramGoldenDecodes)
{
    // One HKSL body built from the original graph-aware schema, independent of the codec.
    // Its graph and code bytes are test data; only decoding is exercised here.
    constexpr std::array<uint8_t, 432> GOLDEN{
        0x48, 0x4b, 0x49, 0x50, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x30, 0x00, 0x00, 0x00, 0x00,
        0x00, // Reserved header word before the digest.
        0x33, 0x57, 0xbe, 0x0e, 0x7a, 0x57, 0x7a, 0xc9, 0x65, 0x7a, 0xa5, 0x79, 0xee, 0x62, 0x6f,
        0x2a, 0x0c, 0x49, 0xc1, 0x03, 0x69, 0xf0, 0xb9, 0x7a, 0x48, 0x5b, 0x20, 0xaa, 0x0d, 0x64,
        0x59, 0x04, 0x18, 0x00, 0x00, 0x00, 0x48, 0x4b, 0x53, 0x4c, 0x00, 0x00, 0x0e, 0x00, 0x24,
        0x00, 0x04, 0x00, 0x10, 0x00, 0x18, 0x00, 0x08, 0x00, 0x0c, 0x00, 0x0e, 0x00, 0x00, 0x00,
        0x58, 0x01, 0x00, 0x00, 0x28, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x74, 0x65, 0x73, 0x74, 0x00, 0x00, 0x00, 0x00, 0x01,
        0x00, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0e, 0x00, 0x2c, 0x00, 0x04, 0x00,
        0x08, 0x00, 0x18, 0x00, 0x20, 0x00, 0x1c, 0x00, 0x0e, 0x00, 0x00, 0x00, 0x04, 0x01, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0xd8, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
        0x4c, 0xff, 0xff, 0xff, 0xa8, 0x00, 0x00, 0x00, 0x14, 0x00, 0x00, 0x00, 0x10, 0x00, 0x1c,
        0x00, 0x07, 0x00, 0x08, 0x00, 0x0c, 0x00, 0x10, 0x00, 0x14, 0x00, 0x18, 0x00, 0x10, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x80, 0x00, 0x00, 0x00, 0x70, 0x00, 0x00, 0x00, 0x24,
        0x00, 0x00, 0x00, 0x1c, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
        0x2a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x36, 0x38, 0x34, 0x38, 0x38, 0x38,
        0x63, 0x30, 0x65, 0x62, 0x62, 0x31, 0x37, 0x66, 0x33, 0x37, 0x34, 0x32, 0x39, 0x38, 0x62,
        0x36, 0x35, 0x65, 0x65, 0x32, 0x38, 0x30, 0x37, 0x35, 0x32, 0x36, 0x63, 0x30, 0x36, 0x36,
        0x30, 0x39, 0x34, 0x63, 0x37, 0x30, 0x31, 0x62, 0x63, 0x63, 0x37, 0x65, 0x62, 0x62, 0x65,
        0x31, 0x63, 0x31, 0x30, 0x39, 0x35, 0x66, 0x34, 0x39, 0x34, 0x66, 0x63, 0x31, 0x00, 0x00,
        0x00, 0x00, 0x07, 0x00, 0x00, 0x00, 0x67, 0x66, 0x78, 0x31, 0x32, 0x35, 0x30, 0x00, 0x01,
        0x00, 0x00, 0x00, 0x6b, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x08, 0x00, 0x0c, 0x00, 0x04, 0x00, 0x08, 0x00, 0x08, 0x00, 0x00, 0x00, 0x0c, 0x00, 0x00,
        0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x64, 0x00,
        0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x70, 0x72, 0x65, 0x70, 0x00, 0x00, 0x00, 0x00, 0x01,
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    };
    const auto expectPayload = [](const auto& bytes) {
        const auto decoded = decodeIngestorSavedPlan(bytes.data(), bytes.size());
        ASSERT_TRUE(std::holds_alternative<SlotProgramPayload>(decoded));
        const auto& slot = std::get<SlotProgramPayload>(decoded);
        EXPECT_EQ(slot.providerVersion, "test");
        EXPECT_EQ(slot.graph, std::vector<uint8_t>{1});
        ASSERT_EQ(slot.stages.size(), 1U);
        EXPECT_EQ(slot.stages.front().name, "prep");
        ASSERT_EQ(slot.stages.front().launches.size(), 1U);
        EXPECT_EQ(slot.stages.front().launches.front().second.codeObject, std::vector<uint8_t>{42});
    };
    expectPayload(GOLDEN);

    // Kind 2 always expects HKMP, never HKSL.
    std::vector<uint8_t> legacy(GOLDEN.begin(), GOLDEN.end());
    setU16(legacy, KIND_OFFSET, static_cast<uint16_t>(IngestorPlanKind::MULTI_KERNEL_PLAN));
    expectIngestorPlanRefusal(
        [&] { static_cast<void>(decodeIngestorSavedPlan(legacy.data(), legacy.size())); },
        HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
        "HKMP");
    setU16(legacy, MINOR_OFFSET, INGESTOR_PLAN_MULTI_KERNEL_MINOR);
    expectIngestorPlanRefusal(
        [&] { static_cast<void>(decodeIngestorSavedPlan(legacy.data(), legacy.size())); },
        HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
        "HKMP");
}

class StubSlotPreparedDispatch final : public hipdnn_plugin_sdk::ingestor::PreparedDispatch
{
};

class NullPreparedSlotHandler final
    : public hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>,
      public ISlottedDispatchSerialization
{
public:
    size_t workspaceBytes(
        const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/,
        const hipdnn_plugin_sdk::ingestor::BoundTokens& /*bound*/,
        const hipdnn_plugin_sdk::ingestor::KernelDefinition& /*kernel*/) const override
    {
        return 0;
    }

    std::unique_ptr<hipdnn_plugin_sdk::ingestor::PreparedDispatch>
        prepare(const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/,
                const hipdnn_plugin_sdk::ingestor::BoundTokens& /*bound*/,
                const hipdnn_plugin_sdk::ingestor::KernelDefinition& /*kernel*/) const override
    {
        return nullptr;
    }

    void launch(const Handle& /*handle*/,
                const hipdnn_plugin_sdk::ingestor::PreparedDispatch& /*prepared*/,
                const hipdnnPluginDeviceBuffer_t* /*deviceBuffers*/,
                uint32_t /*numDeviceBuffers*/,
                void* /*workspace*/) const override
    {
    }

    std::string_view savedSlotName() const override
    {
        return "prep";
    }

    SlotStagePayload captureSlot(const hipdnn_plugin_sdk::ingestor::KernelDefinition& /*kernel*/,
                                 const hipdnn_plugin_sdk::ingestor::PreparedDispatch& /*prepared*/,
                                 size_t /*scratchBytes*/) const override
    {
        return {};
    }

    std::unique_ptr<hipdnn_plugin_sdk::ingestor::PreparedDispatch>
        restoreSlot(const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/,
                    SlotStagePayload /*stage*/) const override
    {
        return nullptr;
    }

    size_t alignedSharedBytes(
        const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/) const override
    {
        return 64;
    }
};

class FixedDeviceResolver final : public hipdnn_plugin_sdk::ingestor::IDeviceResolver<Handle>
{
public:
    FixedDeviceResolver()
    {
        _props.gcnArchName = "gfx1250";
    }

    hipdnn_plugin_sdk::ingestor::DeviceId deviceId(const Handle& /*handle*/) const override
    {
        return 0;
    }

    const hipdnn_plugin_sdk::ingestor::DeviceProperties&
        deviceProperties(hipdnn_plugin_sdk::ingestor::DeviceId /*device*/) const override
    {
        return _props;
    }

private:
    hipdnn_plugin_sdk::ingestor::DeviceProperties _props{};
};

SlotProgramPayload makeValidSlotProgramPayload()
{
    SlotProgramPayload payload;
    payload.graph = {1};
    payload.alignedSharedBytes = 64;
    payload.workspaceBytes = 128;
    payload.providerVersion = "test";

    SlotStagePayload stage;
    stage.name = "prep";
    stage.dispatch.dispatchSymbol = "d";
    stage.scratchBytes = 64;

    hipdnn_plugin_sdk::ingestor::SavedKernelCode code;
    code.sourceKind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::KPACK;
    code.symbol = "k";
    code.target = "gfx1250";
    code.codeObject = {42};
    code.sha256 = detail::ingestorPlanDigestToHex(
        detail::computeIngestorPlanBodyDigest(code.codeObject.data(), code.codeObject.size()));
    stage.launches.emplace_back("l0", std::move(code));
    payload.stages.push_back(std::move(stage));
    return payload;
}

class ScopedDispatchRegistration
{
public:
    ScopedDispatchRegistration(
        std::string symbol,
        const hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>* handler)
        : _symbol(std::move(symbol))
    {
        hipdnn_plugin_sdk::ingestor::DispatchRegistry<Handle>::registerSymbol(_symbol, handler);
    }

    ~ScopedDispatchRegistration() noexcept
    {
        if(!_symbol.empty())
        {
            try
            {
                hipdnn_plugin_sdk::ingestor::DispatchRegistry<Handle>::unregisterSymbol(_symbol);
            }
            catch(...)
            {
                std::terminate();
            }
        }
    }

    ScopedDispatchRegistration(const ScopedDispatchRegistration&) = delete;
    ScopedDispatchRegistration& operator=(const ScopedDispatchRegistration&) = delete;

    ScopedDispatchRegistration(ScopedDispatchRegistration&& other) noexcept
        : _symbol(std::move(other._symbol))
    {
        other._symbol.clear();
    }

    ScopedDispatchRegistration& operator=(ScopedDispatchRegistration&&) = delete;

private:
    std::string _symbol;
};

struct RawSlotLaunch
{
    std::string name;
    fb::SourceKind sourceKind = fb::SourceKind::KPACK;
    std::string symbol = "k";
    std::string target = "gfx1250";
    std::vector<uint8_t> codeObject = {42};
    std::optional<std::string> sha256;
};

struct RawSlotStage
{
    std::string name = "prep";
    std::string dispatchSymbol = "d";
    std::optional<uint64_t> scratchBytes = 64;
    std::vector<RawSlotLaunch> launches;
};

struct RawSlotProgram
{
    std::vector<uint8_t> graph = {1};
    std::optional<uint64_t> alignedSharedBytes = 64;
    std::optional<uint64_t> workspaceBytes = 128;
    std::vector<RawSlotStage> stages;
    std::string providerVersion = "test";
};

RawSlotProgram makeValidRawSlotProgram()
{
    RawSlotProgram raw;
    RawSlotStage stage;
    RawSlotLaunch launch;
    launch.name = "l0";
    stage.launches.push_back(std::move(launch));
    raw.stages.push_back(std::move(stage));
    return raw;
}

// Builds a sealed kind 3 payload directly with the generated FlatBuffers builder,
// bypassing encodeSlotProgram()'s writer checks so readSlotProgram() can be tested on
// corrupt bodies.
std::vector<uint8_t> buildRawSlotProgramPayload(const RawSlotProgram& raw)
{
    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<fb::SlotStage>> stageOffsets;
    stageOffsets.reserve(raw.stages.size());
    for(const RawSlotStage& stage : raw.stages)
    {
        std::vector<flatbuffers::Offset<fb::SlotLaunch>> launchOffsets;
        launchOffsets.reserve(stage.launches.size());
        for(const RawSlotLaunch& launch : stage.launches)
        {
            const auto signature
                = builder.CreateVector(std::vector<flatbuffers::Offset<fb::KernelArgument>>{});
            builder.ForceVectorAlignment(launch.codeObject.size(), sizeof(uint8_t), ALIGNMENT);
            const auto codeBytes = builder.CreateVector(launch.codeObject);
            const auto symbol = builder.CreateString(launch.symbol);
            const auto target = builder.CreateString(launch.target);
            const auto digest
                = builder.CreateString(launch.sha256.value_or(sha256Of(launch.codeObject)));
            const auto image = fb::CreateKernelImage(
                builder, launch.sourceKind, symbol, target, digest, signature, codeBytes);
            const auto launchName = builder.CreateString(launch.name);
            launchOffsets.push_back(fb::CreateSlotLaunch(builder, launchName, image));
        }
        const auto launchesVector = builder.CreateVector(launchOffsets);
        const auto valuesVector
            = builder.CreateVector(std::vector<flatbuffers::Offset<fb::LaunchValue>>{});
        const auto dispatchSymbol = builder.CreateString(stage.dispatchSymbol);
        const auto dispatchData = fb::CreateDispatchData(builder, dispatchSymbol, valuesVector);
        const auto stageName = builder.CreateString(stage.name);
        const fb::Uuid kernelId;

        fb::SlotStageBuilder stageBuilder(builder);
        stageBuilder.add_name(stageName);
        stageBuilder.add_kernel_descriptor_id(&kernelId);
        stageBuilder.add_dispatch_data(dispatchData);
        if(stage.scratchBytes.has_value())
        {
            stageBuilder.add_scratch_bytes(*stage.scratchBytes);
        }
        stageBuilder.add_launches(launchesVector);
        stageOffsets.push_back(stageBuilder.Finish());
    }

    builder.ForceVectorAlignment(raw.graph.size(), sizeof(uint8_t), ALIGNMENT);
    const auto graphVector = builder.CreateVector(raw.graph);
    const auto stagesVector = builder.CreateVector(stageOffsets);
    const auto version = builder.CreateString(raw.providerVersion);

    fb::SlotProgramBuilder programBuilder(builder);
    programBuilder.add_graph(graphVector);
    if(raw.alignedSharedBytes.has_value())
    {
        programBuilder.add_aligned_shared_bytes(*raw.alignedSharedBytes);
    }
    if(raw.workspaceBytes.has_value())
    {
        programBuilder.add_workspace_bytes(*raw.workspaceBytes);
    }
    programBuilder.add_stages(stagesVector);
    programBuilder.add_provider_version(version);
    builder.Finish(programBuilder.Finish(), "HKSL");

    const std::vector<uint8_t> body(builder.GetBufferPointer(),
                                    builder.GetBufferPointer() + builder.GetSize());
    return sealIngestorPlanBody(IngestorPlanKind::SLOT_PROGRAM, body);
}

TEST(TestIngestorPlanHeader, RefusesToResaveARestoredSlotProgram)
{
    NullPreparedSlotHandler handler;
    std::vector<RestoredSlotProgram::Stage> stages(1);
    stages[0].handler = &handler;
    stages[0].prepared = std::make_unique<StubSlotPreparedDispatch>();
    const RestoredSlotProgram plan(std::move(stages), 0);
    const Handle handle;
    expectIngestorPlanSaveRefusal([&] { static_cast<void>(saveIngestorPlan(plan, handle)); },
                                  HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
                                  "loaded from a saved payload");
}

TEST(TestIngestorPlanHeader, RestoredSlotProgramRejectsInvalidInvariants)
{
    NullPreparedSlotHandler handler;
    expectPluginInternalError(
        [] {
            std::vector<RestoredSlotProgram::Stage> stages;
            const RestoredSlotProgram plan(std::move(stages), 0);
        },
        "invalid stage count");
    expectPluginInternalError(
        [] {
            std::vector<RestoredSlotProgram::Stage> stages(1);
            stages[0].prepared = std::make_unique<StubSlotPreparedDispatch>();
            const RestoredSlotProgram plan(std::move(stages), 0);
        },
        "stage is incomplete");
    expectPluginInternalError(
        [&] {
            std::vector<RestoredSlotProgram::Stage> stages(1);
            stages[0].handler = &handler;
            const RestoredSlotProgram plan(std::move(stages), 0);
        },
        "stage is incomplete");
}

TEST(TestIngestorPlanHeader, SlotProgramCodecRejectsCorruptPayloads)
{
    const auto expectDecodeRefusal = [](const RawSlotProgram& raw, const std::string& phrase) {
        const std::vector<uint8_t> encoded = buildRawSlotProgramPayload(raw);
        expectIngestorPlanRefusal(
            [&] { static_cast<void>(decodeSlotProgram(encoded.data(), encoded.size())); },
            HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
            phrase);
    };

    // shared > total
    {
        auto raw = makeValidRawSlotProgram();
        raw.alignedSharedBytes = 256;
        raw.workspaceBytes = 128;
        expectDecodeRefusal(raw, "invalid slot program workspace");
    }
    // scratch > total - shared
    {
        auto raw = makeValidRawSlotProgram();
        raw.stages[0].scratchBytes = 128;
        expectDecodeRefusal(raw, "invalid slot name, scratch or launch count");
    }
    // empty graph
    {
        auto raw = makeValidRawSlotProgram();
        raw.graph.clear();
        expectDecodeRefusal(raw, "invalid slot program workspace, graph or stages");
    }
    // empty stages
    {
        auto raw = makeValidRawSlotProgram();
        raw.stages.clear();
        expectDecodeRefusal(raw, "invalid slot program workspace, graph or stages");
    }
    // empty stage name
    {
        auto raw = makeValidRawSlotProgram();
        raw.stages[0].name.clear();
        expectDecodeRefusal(raw, "invalid slot name, scratch or launch count");
    }
    // empty launches
    {
        auto raw = makeValidRawSlotProgram();
        raw.stages[0].launches.clear();
        expectDecodeRefusal(raw, "invalid slot name, scratch or launch count");
    }
    // duplicate stage names
    {
        auto raw = makeValidRawSlotProgram();
        raw.stages.push_back(raw.stages[0]);
        expectDecodeRefusal(raw, "invalid slot name, scratch or launch count");
    }
    // duplicate launch names
    {
        auto raw = makeValidRawSlotProgram();
        raw.stages[0].launches.push_back(raw.stages[0].launches[0]);
        expectDecodeRefusal(raw, "duplicate slot launch name");
    }
    // empty launch name in multi-launch stage
    {
        auto raw = makeValidRawSlotProgram();
        RawSlotLaunch emptyLaunch;
        emptyLaunch.name = "";
        raw.stages[0].launches.push_back(std::move(emptyLaunch));
        expectDecodeRefusal(raw, "empty launch name");
    }
    // bad kernel SHA-256
    {
        auto raw = makeValidRawSlotProgram();
        raw.stages[0].launches[0].sha256
            = "0000000000000000000000000000000000000000000000000000000000000000";
        expectDecodeRefusal(raw, "kernel digest");
    }
    // unknown sourceKind
    {
        auto raw = makeValidRawSlotProgram();
        raw.stages[0].launches[0].sourceKind = fb::SourceKind::UNSET;
        expectDecodeRefusal(raw, "source kind");
    }
    // missing aligned_shared_bytes
    {
        auto raw = makeValidRawSlotProgram();
        raw.alignedSharedBytes = std::nullopt;
        expectDecodeRefusal(raw, "invalid slot program workspace, graph or stages");
    }
    // missing workspace_bytes
    {
        auto raw = makeValidRawSlotProgram();
        raw.workspaceBytes = std::nullopt;
        expectDecodeRefusal(raw, "invalid slot program workspace, graph or stages");
    }
    // missing scratch_bytes
    {
        auto raw = makeValidRawSlotProgram();
        raw.stages[0].scratchBytes = std::nullopt;
        expectDecodeRefusal(raw, "invalid slot name, scratch or launch count");
    }
    // missing FlatBuffers-required field (stages omitted from SlotProgram table)
    {
        flatbuffers::FlatBufferBuilder builder;
        const std::vector<uint8_t> graph{1};
        builder.ForceVectorAlignment(graph.size(), sizeof(uint8_t), ALIGNMENT);
        const auto graphVector = builder.CreateVector(graph);
        const auto version = builder.CreateString("test");
        fb::SlotProgramBuilder programBuilder(builder);
        programBuilder.add_graph(graphVector);
        programBuilder.add_aligned_shared_bytes(0);
        programBuilder.add_workspace_bytes(0);
        programBuilder.add_provider_version(version);
        builder.Finish(programBuilder.Finish(), "HKSL");
        const std::vector<uint8_t> body(builder.GetBufferPointer(),
                                        builder.GetBufferPointer() + builder.GetSize());
        const std::vector<uint8_t> encoded
            = sealIngestorPlanBody(IngestorPlanKind::SLOT_PROGRAM, body);
        expectIngestorPlanRefusal(
            [&] { static_cast<void>(decodeSlotProgram(encoded.data(), encoded.size())); },
            HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
            "FlatBuffers verifier");
    }
}

TEST(TestIngestorPlanHeader, DecodeSlotProgramRefusesNonSlotProgramKindsBeforeBodyDecode)
{
    // Header kind is checked before body digest/FlatBuffer verification.
    for(const IngestorPlanKind kind :
        {IngestorPlanKind::SINGLE_KERNEL_PLAN, IngestorPlanKind::MULTI_KERNEL_PLAN})
    {
        std::vector<uint8_t> bytes = encodeIngestorPlanHeader(kind, knownDigest());
        bytes.insert(bytes.end(), {0xDE, 0xAD, 0xBE, 0xEF});
        expectIngestorPlanRefusal(
            [&] { static_cast<void>(decodeSlotProgram(bytes.data(), bytes.size())); },
            HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
            "is not a slot program");
    }
}

TEST(TestIngestorPlanHeader, SlotProgramWriterInputsRejectInvalidPayloads)
{
    const auto expectEncodeError = [](SlotProgramPayload payload, const std::string& phrase) {
        expectPluginInternalError([&] { static_cast<void>(encodeSlotProgram(std::move(payload))); },
                                  phrase);
    };

    // empty providerVersion
    {
        auto payload = makeValidSlotProgramPayload();
        payload.providerVersion.clear();
        expectEncodeError(std::move(payload), "provider version is empty");
    }
    // empty graph
    {
        auto payload = makeValidSlotProgramPayload();
        payload.graph.clear();
        expectEncodeError(std::move(payload), "graph is empty");
    }
    // empty stages
    {
        auto payload = makeValidSlotProgramPayload();
        payload.stages.clear();
        expectEncodeError(std::move(payload), "no stages");
    }
    // alignedSharedBytes > workspaceBytes
    {
        auto payload = makeValidSlotProgramPayload();
        payload.alignedSharedBytes = 256;
        payload.workspaceBytes = 128;
        expectEncodeError(std::move(payload), "shared workspace");
    }
    // empty stage name
    {
        auto payload = makeValidSlotProgramPayload();
        payload.stages[0].name.clear();
        expectEncodeError(std::move(payload), "name of slot stage 0 is empty");
    }
    // duplicate stage names
    {
        auto payload = makeValidSlotProgramPayload();
        payload.stages.push_back(payload.stages[0]);
        expectEncodeError(std::move(payload), "occurs more than once");
    }
    // scratchBytes > workspaceBytes - alignedSharedBytes
    {
        auto payload = makeValidSlotProgramPayload();
        payload.stages[0].scratchBytes = 65;
        expectEncodeError(std::move(payload), "scratch workspace");
    }
    // empty dispatchSymbol
    {
        auto payload = makeValidSlotProgramPayload();
        payload.stages[0].dispatch.dispatchSymbol.clear();
        expectEncodeError(std::move(payload), "dispatch symbol");
    }
    // empty launches
    {
        auto payload = makeValidSlotProgramPayload();
        payload.stages[0].launches.clear();
        expectEncodeError(std::move(payload), "no launches");
    }
    // duplicate launch names
    {
        auto payload = makeValidSlotProgramPayload();
        payload.stages[0].launches.push_back(payload.stages[0].launches[0]);
        expectEncodeError(std::move(payload), "occurs more than once");
    }
    // empty launch name when launches.size() > 1
    {
        auto payload = makeValidSlotProgramPayload();
        auto second = payload.stages[0].launches[0];
        second.first.clear();
        payload.stages[0].launches.push_back(std::move(second));
        expectEncodeError(std::move(payload), "empty in a multi-launch stage");
    }
    // unknown sourceKind
    {
        auto payload = makeValidSlotProgramPayload();
        payload.stages[0].launches[0].second.sourceKind
            = static_cast<hipdnn_plugin_sdk::ingestor::KernelSourceKind>(99);
        expectEncodeError(std::move(payload), "not a known kernel source kind");
    }
    // empty symbol
    {
        auto payload = makeValidSlotProgramPayload();
        payload.stages[0].launches[0].second.symbol.clear();
        expectEncodeError(std::move(payload), "kernel symbol");
    }
    // invalid sha256 (wrong length / non-lowercase hex)
    {
        auto payload = makeValidSlotProgramPayload();
        payload.stages[0].launches[0].second.sha256 = "not-a-digest";
        expectEncodeError(std::move(payload), "64 lowercase hex");
    }
    {
        auto payload = makeValidSlotProgramPayload();
        payload.stages[0].launches[0].second.sha256[0] = 'A';
        expectEncodeError(std::move(payload), "64 lowercase hex");
    }
    // empty codeObject
    {
        auto payload = makeValidSlotProgramPayload();
        payload.stages[0].launches[0].second.codeObject.clear();
        payload.stages[0].launches[0].second.sha256 = sha256Of({});
        expectEncodeError(std::move(payload), "code object");
    }
}

TEST(TestIngestorPlanHeader, ReadSlotProgramPopulatesLaunchNameAndAcceptsValidNames)
{
    // Single-launch stage with empty launch name.
    {
        auto payload = makeValidSlotProgramPayload();
        payload.stages[0].launches[0].first.clear();
        const auto encoded = encodeSlotProgram(std::move(payload));
        const auto decoded = decodeSlotProgram(encoded.bytes.get(), encoded.size);
        ASSERT_EQ(decoded.stages.size(), 1U);
        ASSERT_EQ(decoded.stages[0].launches.size(), 1U);
        EXPECT_EQ(decoded.stages[0].launches[0].first, "");
        EXPECT_EQ(decoded.stages[0].launches[0].second.launchName, "");
    }

    // Multi-launch stage with distinct non-empty launch names.
    {
        auto payload = makeValidSlotProgramPayload();
        auto second = payload.stages[0].launches[0];
        second.first = "epilogue";
        second.second.symbol = "k_epilogue";
        payload.stages[0].launches[0].first = "main";
        payload.stages[0].launches.push_back(std::move(second));

        const auto encoded = encodeSlotProgram(std::move(payload));
        const auto decoded = decodeSlotProgram(encoded.bytes.get(), encoded.size);
        ASSERT_EQ(decoded.stages.size(), 1U);
        ASSERT_EQ(decoded.stages[0].launches.size(), 2U);
        EXPECT_EQ(decoded.stages[0].launches[0].first, "main");
        EXPECT_EQ(decoded.stages[0].launches[0].second.launchName, "main");
        EXPECT_EQ(decoded.stages[0].launches[1].first, "epilogue");
        EXPECT_EQ(decoded.stages[0].launches[1].second.launchName, "epilogue");
    }
}

TEST(TestIngestorPlanHeader, ReadSlotProgramPreservesKernelIdsAndDispatchValues)
{
    auto payload = makeValidSlotProgramPayload();
    const hipdnn_plugin_sdk::ingestor::DescriptorId expectedKernelId{0x10,
                                                                     0x21,
                                                                     0x32,
                                                                     0x43,
                                                                     0x54,
                                                                     0x65,
                                                                     0x76,
                                                                     0x87,
                                                                     0x98,
                                                                     0xA9,
                                                                     0xBA,
                                                                     0xCB,
                                                                     0xDC,
                                                                     0xED,
                                                                     0xFE,
                                                                     0x0F};
    payload.stages[0].kernelId = expectedKernelId;
    payload.stages[0].dispatch.dispatchSymbol = "hipkernel.test.slot.dispatch.v1";
    payload.stages[0].dispatch.values["block_m"] = int64_t{64};
    payload.stages[0].dispatch.values["scale"] = 0.125;
    payload.stages[0].dispatch.values["mode"] = std::string("split");
    payload.stages[0].dispatch.values["enabled"] = true;

    auto second = payload.stages[0].launches[0];
    second.first = "epilogue";
    second.second.symbol = "k_epilogue";
    payload.stages[0].launches[0].first = "main";
    payload.stages[0].launches.push_back(std::move(second));

    const auto encoded = encodeSlotProgram(std::move(payload));
    const auto decoded = decodeSlotProgram(encoded.bytes.get(), encoded.size);
    ASSERT_EQ(decoded.stages.size(), 1U);
    const auto& stage = decoded.stages[0];
    EXPECT_EQ(stage.kernelId, expectedKernelId);
    EXPECT_EQ(stage.dispatch.dispatchSymbol, "hipkernel.test.slot.dispatch.v1");
    EXPECT_EQ(stage.dispatch.values.size(), 4U);
    EXPECT_EQ(std::get<int64_t>(stage.dispatch.values.at("block_m")), 64);
    EXPECT_DOUBLE_EQ(std::get<double>(stage.dispatch.values.at("scale")), 0.125);
    EXPECT_EQ(std::get<std::string>(stage.dispatch.values.at("mode")), "split");
    EXPECT_TRUE(std::get<bool>(stage.dispatch.values.at("enabled")));
    ASSERT_EQ(stage.launches.size(), 2U);
    EXPECT_EQ(stage.launches[0].second.kernelId, expectedKernelId);
    EXPECT_EQ(stage.launches[1].second.kernelId, expectedKernelId);
}

struct SlotLaunchRecord
{
    std::string slotName;
    const void* workspace = nullptr;
    size_t alignedSharedBytes = 0;
    size_t scratchBytes = 0;
};

class RecordingPreparedSlotDispatch final : public hipdnn_plugin_sdk::ingestor::PreparedDispatch
{
public:
    RecordingPreparedSlotDispatch(std::string slotName,
                                  size_t alignedSharedBytes,
                                  size_t scratchBytes)
        : _slotName(std::move(slotName))
        , _alignedSharedBytes(alignedSharedBytes)
        , _scratchBytes(scratchBytes)
    {
    }

    const std::string& slotName() const
    {
        return _slotName;
    }

    size_t alignedSharedBytes() const
    {
        return _alignedSharedBytes;
    }

    size_t scratchBytes() const
    {
        return _scratchBytes;
    }

private:
    std::string _slotName;
    size_t _alignedSharedBytes;
    size_t _scratchBytes;
};

class RecordingSlotHandler final
    : public hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>,
      public ISlottedDispatchSerialization
{
public:
    RecordingSlotHandler(
        std::string slotName,
        std::string dispatchSymbol,
        size_t scratchBytes,
        size_t alignedSharedBytes,
        std::vector<SlotLaunchRecord>* log,
        bool canSaveLaunchInputs = false,
        bool supportsAllLaunches = false,
        std::vector<std::pair<std::string, hipdnn_plugin_sdk::ingestor::KernelSourceKind>>
            capturedLaunches
        = {},
        bool omitLaunches = false,
        std::string capturedStageNameOverride = {})
        : _slotName(std::move(slotName))
        , _dispatchSymbol(std::move(dispatchSymbol))
        , _scratchBytes(scratchBytes)
        , _alignedSharedBytes(alignedSharedBytes)
        , _log(log)
        , _canSaveLaunchInputs(canSaveLaunchInputs)
        , _supportsAllLaunches(supportsAllLaunches)
        , _capturedLaunches(std::move(capturedLaunches))
        , _omitLaunches(omitLaunches)
        , _capturedStageNameOverride(std::move(capturedStageNameOverride))
    {
    }

    size_t workspaceBytes(
        const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/,
        const hipdnn_plugin_sdk::ingestor::BoundTokens& /*bound*/,
        const hipdnn_plugin_sdk::ingestor::KernelDefinition& /*kernel*/) const override
    {
        return _scratchBytes;
    }

    std::unique_ptr<hipdnn_plugin_sdk::ingestor::PreparedDispatch>
        prepare(const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/,
                const hipdnn_plugin_sdk::ingestor::BoundTokens& /*bound*/,
                const hipdnn_plugin_sdk::ingestor::KernelDefinition& /*kernel*/) const override
    {
        return std::make_unique<RecordingPreparedSlotDispatch>(
            _slotName, _alignedSharedBytes, _scratchBytes);
    }

    void launch(const Handle& /*handle*/,
                const hipdnn_plugin_sdk::ingestor::PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* /*deviceBuffers*/,
                uint32_t /*numDeviceBuffers*/,
                void* workspace) const override
    {
        if(_log != nullptr)
        {
            const auto& recorded = dynamic_cast<const RecordingPreparedSlotDispatch&>(prepared);
            _log->push_back(SlotLaunchRecord{
                recorded.slotName(),
                workspace,
                recorded.alignedSharedBytes(),
                recorded.scratchBytes(),
            });
        }
    }

    std::optional<hipdnn_plugin_sdk::ingestor::SavedLaunchInputs> saveLaunchInputs(
        const hipdnn_plugin_sdk::ingestor::PreparedDispatch& /*prepared*/) const override
    {
        if(!_canSaveLaunchInputs)
        {
            return std::nullopt;
        }
        return hipdnn_plugin_sdk::ingestor::SavedLaunchInputs{_dispatchSymbol, {}};
    }

    bool supportsSavingAllLaunches() const override
    {
        return _supportsAllLaunches;
    }

    std::string_view savedSlotName() const override
    {
        return _slotName;
    }

    SlotStagePayload captureSlot(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                                 const hipdnn_plugin_sdk::ingestor::PreparedDispatch& /*prepared*/,
                                 size_t scratchBytes) const override
    {
        SlotStagePayload stage;
        stage.name = _capturedStageNameOverride.empty() ? _slotName : _capturedStageNameOverride;
        stage.kernelId = kernel.kernelId;
        stage.dispatch.dispatchSymbol = _dispatchSymbol;
        stage.scratchBytes = scratchBytes;

        const auto appendLaunch = [&](const std::string& launchName,
                                      hipdnn_plugin_sdk::ingestor::KernelSourceKind sourceKind) {
            hipdnn_plugin_sdk::ingestor::SavedKernelCode code;
            code.sourceKind = sourceKind;
            code.symbol = "k_" + _slotName;
            code.target = "gfx1250";
            code.codeObject = {42};
            code.sha256 = detail::ingestorPlanDigestToHex(detail::computeIngestorPlanBodyDigest(
                code.codeObject.data(), code.codeObject.size()));
            stage.launches.emplace_back(launchName, std::move(code));
        };
        if(_omitLaunches)
        {
            return stage;
        }
        if(_capturedLaunches.empty())
        {
            appendLaunch("l0", hipdnn_plugin_sdk::ingestor::KernelSourceKind::KPACK);
        }
        else
        {
            for(const auto& [launchName, sourceKind] : _capturedLaunches)
            {
                appendLaunch(launchName, sourceKind);
            }
        }
        return stage;
    }

    std::unique_ptr<hipdnn_plugin_sdk::ingestor::PreparedDispatch>
        restoreSlot(const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                    SlotStagePayload stage) const override
    {
        return std::make_unique<RecordingPreparedSlotDispatch>(
            stage.name, alignedSharedBytes(context), static_cast<size_t>(stage.scratchBytes));
    }

    size_t alignedSharedBytes(
        const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/) const override
    {
        return _alignedSharedBytes;
    }

private:
    std::string _slotName;
    std::string _dispatchSymbol;
    size_t _scratchBytes;
    size_t _alignedSharedBytes;
    std::vector<SlotLaunchRecord>* _log;
    bool _canSaveLaunchInputs;
    bool _supportsAllLaunches;
    std::vector<std::pair<std::string, hipdnn_plugin_sdk::ingestor::KernelSourceKind>>
        _capturedLaunches;
    bool _omitLaunches = false;
    std::string _capturedStageNameOverride;
};

class NonSerializableSlotHandler final
    : public hipdnn_plugin_sdk::ingestor::IKernelDispatchHandler<Handle>
{
public:
    size_t workspaceBytes(
        const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/,
        const hipdnn_plugin_sdk::ingestor::BoundTokens& /*bound*/,
        const hipdnn_plugin_sdk::ingestor::KernelDefinition& /*kernel*/) const override
    {
        return 0;
    }

    std::unique_ptr<hipdnn_plugin_sdk::ingestor::PreparedDispatch>
        prepare(const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/,
                const hipdnn_plugin_sdk::ingestor::BoundTokens& /*bound*/,
                const hipdnn_plugin_sdk::ingestor::KernelDefinition& /*kernel*/) const override
    {
        return std::make_unique<StubSlotPreparedDispatch>();
    }

    void launch(const Handle& /*handle*/,
                const hipdnn_plugin_sdk::ingestor::PreparedDispatch& /*prepared*/,
                const hipdnnPluginDeviceBuffer_t* /*deviceBuffers*/,
                uint32_t /*numDeviceBuffers*/,
                void* /*workspace*/) const override
    {
    }
};

std::vector<uint8_t> makeValidGraphBytes()
{
    flatbuffers::FlatBufferBuilder builder;
    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraph(builder);
    builder.Finish(graphOffset);
    return {builder.GetBufferPointer(), builder.GetBufferPointer() + builder.GetSize()};
}

struct ThreeStageSlotTestFixture
{
    static constexpr const char* PREP_SYMBOL = "test.slot_program.prep";
    static constexpr const char* DKDV_SYMBOL = "test.slot_program.dkdv";
    static constexpr const char* DQ_SYMBOL = "test.slot_program.dq";
    static constexpr size_t ALIGNED_SHARED_BYTES = 64;
    static constexpr size_t PREP_SCRATCH_BYTES = 32;
    static constexpr size_t DKDV_SCRATCH_BYTES = 128;
    static constexpr size_t DQ_SCRATCH_BYTES = 64;
    static constexpr size_t TOTAL_WORKSPACE_BYTES = ALIGNED_SHARED_BYTES + DKDV_SCRATCH_BYTES;

    static std::vector<SlotLaunchRecord>& launchLog()
    {
        static std::vector<SlotLaunchRecord> s_log;
        return s_log;
    }

    static const RecordingSlotHandler& prepHandler()
    {
        static const RecordingSlotHandler s_handler(
            "prep", PREP_SYMBOL, PREP_SCRATCH_BYTES, ALIGNED_SHARED_BYTES, &launchLog());
        return s_handler;
    }

    static const RecordingSlotHandler& dkdvHandler()
    {
        static const RecordingSlotHandler s_handler(
            "dkdv", DKDV_SYMBOL, DKDV_SCRATCH_BYTES, ALIGNED_SHARED_BYTES, &launchLog());
        return s_handler;
    }

    static const RecordingSlotHandler& dqHandler()
    {
        static const RecordingSlotHandler s_handler(
            "dq", DQ_SYMBOL, DQ_SCRATCH_BYTES, ALIGNED_SHARED_BYTES, &launchLog());
        return s_handler;
    }

    static std::array<ScopedDispatchRegistration, 3> scopedHandlers()
    {
        return {ScopedDispatchRegistration{PREP_SYMBOL, &prepHandler()},
                ScopedDispatchRegistration{DKDV_SYMBOL, &dkdvHandler()},
                ScopedDispatchRegistration{DQ_SYMBOL, &dqHandler()}};
    }

    static hipdnn_plugin_sdk::ingestor::SlotProgramPlan<Handle>
        makePlan(std::shared_ptr<const std::vector<uint8_t>> savedGraph)
    {
        const std::vector<uint8_t> graphBytes = makeValidGraphBytes();
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(graphBytes.data(),
                                                                               graphBytes.size());
        const FixedDeviceResolver resolver;
        const hipdnn_plugin_sdk::ingestor::MatchContext context{
            graph, 0, resolver.deviceProperties(0)};
        const hipdnn_plugin_sdk::ingestor::BoundTokens bound{};

        const auto makeStage =
            [&](const std::string& slotName, uint8_t idByte, const RecordingSlotHandler& handler) {
                hipdnn_plugin_sdk::ingestor::KernelDispatcher<Handle> dispatcher;
                dispatcher.kernel.kernelId = hipdnn_plugin_sdk::ingestor::DescriptorId{idByte};
                dispatcher.handler = &handler;
                auto plan = std::make_shared<hipdnn_plugin_sdk::ingestor::GenericPlan<Handle>>(
                    std::move(dispatcher), context, bound);
                return hipdnn_plugin_sdk::ingestor::SlotStage<Handle>{slotName, std::move(plan)};
            };

        std::vector<hipdnn_plugin_sdk::ingestor::SlotStage<Handle>> stages;
        stages.push_back(makeStage("prep", 1U, prepHandler()));
        stages.push_back(makeStage("dkdv", 2U, dkdvHandler()));
        stages.push_back(makeStage("dq", 3U, dqHandler()));
        return {std::move(stages), ALIGNED_SHARED_BYTES, std::move(savedGraph)};
    }
};

TEST(TestIngestorPlanHeader, CaptureSlotProgramEmitsKindThreePayloadAndRefusesEmptyGraph)
{
    const auto registered = ThreeStageSlotTestFixture::scopedHandlers();
    const auto graphBytes = std::make_shared<const std::vector<uint8_t>>(makeValidGraphBytes());
    const auto program = ThreeStageSlotTestFixture::makePlan(graphBytes);
    const Handle handle;

    const IngestorSavedPlan captured = captureIngestorPlan(program, handle);
    ASSERT_TRUE(std::holds_alternative<SlotProgramPayload>(captured));
    const auto& payload = std::get<SlotProgramPayload>(captured);
    EXPECT_EQ(payload.graph, *graphBytes);
    EXPECT_EQ(payload.alignedSharedBytes, ThreeStageSlotTestFixture::ALIGNED_SHARED_BYTES);
    EXPECT_EQ(payload.workspaceBytes, ThreeStageSlotTestFixture::TOTAL_WORKSPACE_BYTES);
    ASSERT_EQ(payload.stages.size(), 3U);
    EXPECT_EQ(payload.stages[0].name, "prep");
    EXPECT_EQ(payload.stages[0].scratchBytes, ThreeStageSlotTestFixture::PREP_SCRATCH_BYTES);
    EXPECT_EQ(payload.stages[1].name, "dkdv");
    EXPECT_EQ(payload.stages[1].scratchBytes, ThreeStageSlotTestFixture::DKDV_SCRATCH_BYTES);
    EXPECT_EQ(payload.stages[2].name, "dq");
    EXPECT_EQ(payload.stages[2].scratchBytes, ThreeStageSlotTestFixture::DQ_SCRATCH_BYTES);

    const EncodedIngestorPlan encoded = saveIngestorPlan(program, handle);
    const IngestorPlanHeader header = decodeIngestorPlanHeader(encoded.bytes.get(), encoded.size);
    EXPECT_EQ(header.kind, IngestorPlanKind::SLOT_PROGRAM);
    EXPECT_EQ(header.formatMinor, ingestorPlanMinorOf(IngestorPlanKind::SLOT_PROGRAM));

    const IngestorSavedPlan decoded = decodeIngestorSavedPlan(encoded.bytes.get(), encoded.size);
    ASSERT_TRUE(std::holds_alternative<SlotProgramPayload>(decoded));
    EXPECT_EQ(std::get<SlotProgramPayload>(decoded).stages.size(), 3U);

    const auto programWithoutGraph = ThreeStageSlotTestFixture::makePlan({});
    expectIngestorPlanSaveRefusal(
        [&] { static_cast<void>(captureIngestorPlan(programWithoutGraph, handle)); },
        HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
        "no saved graph");

    const auto emptyGraph = std::make_shared<const std::vector<uint8_t>>();
    const auto programWithEmptyGraph = ThreeStageSlotTestFixture::makePlan(emptyGraph);
    expectIngestorPlanSaveRefusal(
        [&] { static_cast<void>(captureIngestorPlan(programWithEmptyGraph, handle)); },
        HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
        "no saved graph");
}

TEST(TestIngestorPlanHeader, RestoreSlotProgramSucceedsForMultiStageAndExecutesInOrder)
{
    const auto registered = ThreeStageSlotTestFixture::scopedHandlers();
    ThreeStageSlotTestFixture::launchLog().clear();

    const auto graphBytes = std::make_shared<const std::vector<uint8_t>>(makeValidGraphBytes());
    const auto program = ThreeStageSlotTestFixture::makePlan(graphBytes);
    const Handle handle;
    const EncodedIngestorPlan encoded = saveIngestorPlan(program, handle);

    const FixedDeviceResolver resolver;
    const IngestorPlanRestoreEnvironment env{&resolver};
    const auto restored = restoreIngestorPlan(encoded.bytes.get(), encoded.size, handle, env);
    ASSERT_NE(restored, nullptr);
    EXPECT_EQ(restored->getWorkspaceSize(handle), ThreeStageSlotTestFixture::TOTAL_WORKSPACE_BYTES);

    expectPluginException([&] { restored->execute(handle, nullptr, 0, nullptr); },
                          HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                          "",
                          "requires workspace");

    uint8_t workspaceStorage = 0;
    restored->execute(handle, nullptr, 0, &workspaceStorage);

    const auto& log = ThreeStageSlotTestFixture::launchLog();
    ASSERT_EQ(log.size(), 3U);
    EXPECT_EQ(log[0].slotName, "prep");
    EXPECT_EQ(log[0].workspace, &workspaceStorage);
    EXPECT_EQ(log[0].alignedSharedBytes, ThreeStageSlotTestFixture::ALIGNED_SHARED_BYTES);
    EXPECT_EQ(log[0].scratchBytes, ThreeStageSlotTestFixture::PREP_SCRATCH_BYTES);
    EXPECT_EQ(log[1].slotName, "dkdv");
    EXPECT_EQ(log[1].workspace, &workspaceStorage);
    EXPECT_EQ(log[1].alignedSharedBytes, ThreeStageSlotTestFixture::ALIGNED_SHARED_BYTES);
    EXPECT_EQ(log[1].scratchBytes, ThreeStageSlotTestFixture::DKDV_SCRATCH_BYTES);
    EXPECT_EQ(log[2].slotName, "dq");
    EXPECT_EQ(log[2].workspace, &workspaceStorage);
    EXPECT_EQ(log[2].alignedSharedBytes, ThreeStageSlotTestFixture::ALIGNED_SHARED_BYTES);
    EXPECT_EQ(log[2].scratchBytes, ThreeStageSlotTestFixture::DQ_SCRATCH_BYTES);
}

TEST(TestIngestorPlanHeader, RestoreSlotProgramRejectsBadOrderTargetAndSharedWorkspace)
{
    const auto registered = ThreeStageSlotTestFixture::scopedHandlers();

    const auto graphBytes = std::make_shared<const std::vector<uint8_t>>(makeValidGraphBytes());
    const auto program = ThreeStageSlotTestFixture::makePlan(graphBytes);
    const Handle handle;
    const auto basePayload = std::get<SlotProgramPayload>(captureIngestorPlan(program, handle));

    const FixedDeviceResolver resolver;
    const IngestorPlanRestoreEnvironment env{&resolver};

    // Stage-name mismatch (stage.name != handler->savedSlotName())
    {
        SlotProgramPayload payload = basePayload;
        std::swap(payload.stages[0].name, payload.stages[1].name);
        expectIngestorPlanRefusal(
            [&] {
                static_cast<void>(
                    restoreIngestorSavedPlan(IngestorSavedPlan{std::move(payload)}, handle, env));
            },
            HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
            "does not match a slotted dispatch handler");
    }

    // Non-slotted dispatch handler
    {
        constexpr const char* NON_SLOTTED_SYM = "test.slot_restore.non_slotted";
        const NonSerializableSlotHandler nonSlottedHandler;
        const ScopedDispatchRegistration nonSlottedRegistration(NON_SLOTTED_SYM,
                                                                &nonSlottedHandler);
        SlotProgramPayload payload = basePayload;
        payload.stages[0].dispatch.dispatchSymbol = NON_SLOTTED_SYM;
        expectIngestorPlanRefusal(
            [&] {
                static_cast<void>(
                    restoreIngestorSavedPlan(IngestorSavedPlan{std::move(payload)}, handle, env));
            },
            HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
            "does not match a slotted dispatch handler");
    }

    // Corrupt graph bytes (!graph.isValid())
    {
        SlotProgramPayload payload = basePayload;
        payload.graph = {1, 2, 3, 4};
        const EncodedIngestorPlan encoded = encodeSlotProgram(payload);
        expectIngestorPlanRefusal(
            [&] {
                static_cast<void>(
                    restoreIngestorSavedPlan(IngestorSavedPlan{std::move(payload)}, handle, env));
            },
            HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
            "invalid graph in saved slot program");
        expectIngestorPlanRefusal(
            [&] {
                static_cast<void>(
                    restoreIngestorPlan(encoded.bytes.get(), encoded.size, handle, env));
            },
            HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
            "invalid graph in saved slot program");
    }

    // Empty graph bytes
    {
        SlotProgramPayload payload = basePayload;
        payload.graph.clear();
        expectIngestorPlanRefusal(
            [&] {
                static_cast<void>(
                    restoreIngestorSavedPlan(IngestorSavedPlan{std::move(payload)}, handle, env));
            },
            HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
            "invalid graph in saved slot program");
    }
    // Incompatible device target
    {
        SlotProgramPayload payload = basePayload;
        payload.stages[1].launches[0].second.target = "gfx942";
        expectIngestorPlanRefusal(
            [&] {
                static_cast<void>(
                    restoreIngestorSavedPlan(IngestorSavedPlan{std::move(payload)}, handle, env));
            },
            HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
            "target does not match device");
    }

    // Shared workspace mismatch against handler's alignedSharedBytes(context)
    {
        SlotProgramPayload payload = basePayload;
        payload.alignedSharedBytes = ThreeStageSlotTestFixture::ALIGNED_SHARED_BYTES * 2;
        payload.workspaceBytes
            = payload.alignedSharedBytes + ThreeStageSlotTestFixture::DKDV_SCRATCH_BYTES;
        expectIngestorPlanRefusal(
            [&] {
                static_cast<void>(
                    restoreIngestorSavedPlan(IngestorSavedPlan{std::move(payload)}, handle, env));
            },
            HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
            "shared workspace does not match");
    }
}

TEST(TestIngestorPlanHeader, RestoreSlotProgramRefusesNullPreparedDispatch)
{
    const auto registered = ThreeStageSlotTestFixture::scopedHandlers();
    constexpr const char* SYMBOL = "test.null_prepared.slot";
    const NullPreparedSlotHandler handler;
    const ScopedDispatchRegistration nullHandlerRegistration(SYMBOL, &handler);

    const auto graphBytes = std::make_shared<const std::vector<uint8_t>>(makeValidGraphBytes());
    const auto program = ThreeStageSlotTestFixture::makePlan(graphBytes);
    const Handle handle;
    auto payload = std::get<SlotProgramPayload>(captureIngestorPlan(program, handle));
    payload.stages[0].dispatch.dispatchSymbol = SYMBOL;

    const FixedDeviceResolver resolver;
    const IngestorPlanRestoreEnvironment env{&resolver};
    expectIngestorPlanRefusal(
        [&] {
            static_cast<void>(
                restoreIngestorSavedPlan(IngestorSavedPlan{std::move(payload)}, handle, env));
        },
        HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
        "null prepared dispatch");
}

TEST(TestIngestorPlanHeader, CaptureSlotProgramStaysKindTwoWhenAllStagesSupportLaunchInputs)
{
    constexpr const char* PREP_SYM = "test.slot_hkmp.prep";
    constexpr const char* DKDV_SYM = "test.slot_hkmp.dkdv";
    constexpr const char* DQ_SYM = "test.slot_hkmp.dq";
    constexpr const char* DKDV_MULTI_SYM = "test.slot_hkmp.dkdv_multi";

    const RecordingSlotHandler prep("prep", PREP_SYM, 32, 64, nullptr, true, false);
    const RecordingSlotHandler dkdv("dkdv", DKDV_SYM, 64, 64, nullptr, true, false);
    const RecordingSlotHandler dq("dq", DQ_SYM, 32, 64, nullptr, true, false);
    const RecordingSlotHandler dkdvMulti("dkdv", DKDV_MULTI_SYM, 64, 64, nullptr, true, true);

    const std::array<ScopedDispatchRegistration, 4> registered{
        ScopedDispatchRegistration{PREP_SYM, &prep},
        ScopedDispatchRegistration{DKDV_SYM, &dkdv},
        ScopedDispatchRegistration{DQ_SYM, &dq},
        ScopedDispatchRegistration{DKDV_MULTI_SYM, &dkdvMulti},
    };

    const auto graphBytes = std::make_shared<const std::vector<uint8_t>>(makeValidGraphBytes());
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(graphBytes->data(),
                                                                           graphBytes->size());
    const FixedDeviceResolver resolver;
    const hipdnn_plugin_sdk::ingestor::MatchContext context{graph, 0, resolver.deviceProperties(0)};
    const hipdnn_plugin_sdk::ingestor::BoundTokens bound{};
    const Handle handle;

    const auto makeStage = [&](const std::string& slotName,
                               uint8_t idByte,
                               const RecordingSlotHandler& handler,
                               bool multiLaunch) {
        hipdnn_plugin_sdk::ingestor::KernelDispatcher<Handle> dispatcher;
        dispatcher.kernel.kernelId = hipdnn_plugin_sdk::ingestor::DescriptorId{idByte};
        dispatcher.kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::KPACK;
        if(multiLaunch)
        {
            hipdnn_plugin_sdk::ingestor::KernelSource src;
            src.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::KPACK;
            dispatcher.kernel.sources.emplace("l0", src);
            dispatcher.kernel.sources.emplace("l1", src);
        }
        dispatcher.handler = &handler;
        auto plan = std::make_shared<hipdnn_plugin_sdk::ingestor::GenericPlan<Handle>>(
            std::move(dispatcher), context, bound);
        return hipdnn_plugin_sdk::ingestor::SlotStage<Handle>{slotName, std::move(plan)};
    };

    // Single-launch stages with saveLaunchInputs() route to captureStage() (kind-2 HKMP), not HKSL.
    {
        std::vector<hipdnn_plugin_sdk::ingestor::SlotStage<Handle>> stages;
        stages.push_back(makeStage("prep", 1U, prep, false));
        stages.push_back(makeStage("dkdv", 2U, dkdv, false));
        stages.push_back(makeStage("dq", 3U, dq, false));
        const hipdnn_plugin_sdk::ingestor::SlotProgramPlan<Handle> program(
            std::move(stages), 64, graphBytes);
        expectPluginInternalError([&] { static_cast<void>(captureIngestorPlan(program, handle)); },
                                  "prepared dispatch exposes no kernel code");
    }

    // Multi-launch stage with supportsSavingAllLaunches() == true also stays on kind-2 HKMP path.
    {
        std::vector<hipdnn_plugin_sdk::ingestor::SlotStage<Handle>> stages;
        stages.push_back(makeStage("prep", 1U, prep, false));
        stages.push_back(makeStage("dkdv", 2U, dkdvMulti, true));
        stages.push_back(makeStage("dq", 3U, dq, false));
        const hipdnn_plugin_sdk::ingestor::SlotProgramPlan<Handle> program(
            std::move(stages), 64, graphBytes);
        expectPluginInternalError([&] { static_cast<void>(captureIngestorPlan(program, handle)); },
                                  "prepared dispatch exposes no kernel code");
    }
}

TEST(TestIngestorPlanHeader, CaptureSlotProgramRoutesMultiLaunchWithoutSavingAllLaunchesToKindThree)
{
    constexpr const char* PREP_SYM = "test.slot_hksl_multi.prep";
    constexpr const char* DKDV_SYM = "test.slot_hksl_multi.dkdv";
    constexpr const char* DQ_SYM = "test.slot_hksl_multi.dq";

    const RecordingSlotHandler prep("prep", PREP_SYM, 32, 64, nullptr, true, false);
    const RecordingSlotHandler dkdv("dkdv", DKDV_SYM, 64, 64, nullptr, true, false);
    const RecordingSlotHandler dq("dq", DQ_SYM, 32, 64, nullptr, true, false);
    const std::array<ScopedDispatchRegistration, 3> registered{
        ScopedDispatchRegistration{PREP_SYM, &prep},
        ScopedDispatchRegistration{DKDV_SYM, &dkdv},
        ScopedDispatchRegistration{DQ_SYM, &dq},
    };
    const auto graphBytes = std::make_shared<const std::vector<uint8_t>>(makeValidGraphBytes());
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(graphBytes->data(),
                                                                           graphBytes->size());
    const FixedDeviceResolver resolver;
    const hipdnn_plugin_sdk::ingestor::MatchContext context{graph, 0, resolver.deviceProperties(0)};
    const hipdnn_plugin_sdk::ingestor::BoundTokens bound{};
    const Handle handle;

    const auto makeStage = [&](const std::string& slotName,
                               uint8_t idByte,
                               const RecordingSlotHandler& handler,
                               bool multiLaunch) {
        hipdnn_plugin_sdk::ingestor::KernelDispatcher<Handle> dispatcher;
        dispatcher.kernel.kernelId = hipdnn_plugin_sdk::ingestor::DescriptorId{idByte};
        dispatcher.kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::KPACK;
        if(multiLaunch)
        {
            hipdnn_plugin_sdk::ingestor::KernelSource src;
            src.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::KPACK;
            dispatcher.kernel.sources.emplace("l0", src);
            dispatcher.kernel.sources.emplace("l1", src);
        }
        dispatcher.handler = &handler;
        auto plan = std::make_shared<hipdnn_plugin_sdk::ingestor::GenericPlan<Handle>>(
            std::move(dispatcher), context, bound);
        return hipdnn_plugin_sdk::ingestor::SlotStage<Handle>{slotName, std::move(plan)};
    };

    std::vector<hipdnn_plugin_sdk::ingestor::SlotStage<Handle>> stages;
    stages.push_back(makeStage("prep", 1U, prep, false));
    stages.push_back(makeStage("dkdv", 2U, dkdv, true));
    stages.push_back(makeStage("dq", 3U, dq, false));
    const hipdnn_plugin_sdk::ingestor::SlotProgramPlan<Handle> program(
        std::move(stages), 64, graphBytes);

    const IngestorSavedPlan captured = captureIngestorPlan(program, handle);
    ASSERT_TRUE(std::holds_alternative<SlotProgramPayload>(captured));
    EXPECT_EQ(std::get<SlotProgramPayload>(captured).stages.size(), 3U);

    const EncodedIngestorPlan encoded = saveIngestorPlan(program, handle);
    const IngestorPlanHeader header = decodeIngestorPlanHeader(encoded.bytes.get(), encoded.size);
    EXPECT_EQ(header.kind, IngestorPlanKind::SLOT_PROGRAM);
}

TEST(TestIngestorPlanHeader, SupportsExecutionPlanSerializationChecksSlottedHandlers)
{
    const auto registered = ThreeStageSlotTestFixture::scopedHandlers();
    constexpr const char* NON_SERIALIZABLE_SYMBOL = "test.slot_program.non_serializable";
    const NonSerializableSlotHandler nonSerializableHandler;
    const ScopedDispatchRegistration nonSerializableRegistration(NON_SERIALIZABLE_SYMBOL,
                                                                 &nonSerializableHandler);

    const auto makeSlotSet = [&](const char* dqSymbol, const std::string& engineName) {
        hipdnn_plugin_sdk::ingestor::DescriptorSet set;
        set.engine.name = engineName;

        const auto addSlot =
            [&](const std::string& slotName, uint8_t idByte, const char* dispatchSymbol) {
                const hipdnn_plugin_sdk::ingestor::DescriptorId dispatchId{idByte};
                hipdnn_plugin_sdk::ingestor::DispatchDescriptor dispatch;
                dispatch.id = dispatchId;
                dispatch.dispatchSymbol = dispatchSymbol;
                set.dispatches.push_back(std::move(dispatch));

                hipdnn_plugin_sdk::ingestor::KernelDescriptor kernel;
                kernel.id
                    = hipdnn_plugin_sdk::ingestor::DescriptorId{static_cast<uint8_t>(idByte + 16U)};
                kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::KPACK;

                hipdnn_plugin_sdk::ingestor::KernelDescriptorPack pack;
                pack.dispatchId = dispatchId;
                pack.slot = slotName;
                pack.kernels.push_back(std::move(kernel));

                hipdnn_plugin_sdk::ingestor::SlotDescriptorSet slot;
                slot.name = slotName;
                slot.packs.push_back(std::move(pack));
                set.slots.push_back(std::move(slot));
            };

        addSlot("prep", 1U, ThreeStageSlotTestFixture::PREP_SYMBOL);
        addSlot("dkdv", 2U, ThreeStageSlotTestFixture::DKDV_SYMBOL);
        addSlot("dq", 3U, dqSymbol);
        return set;
    };

    constexpr auto SERIALIZATION_NOTE
        = static_cast<int32_t>(HIPDNN_BEHAVIOR_NOTE_SUPPORTS_EXECUTION_PLAN_SERIALIZATION);

    const auto supportedSet
        = makeSlotSet(ThreeStageSlotTestFixture::DQ_SYMBOL, "hipkernel:flydsl_sdpa_bwd_split");
    EXPECT_TRUE(supportsExecutionPlanSerialization(supportedSet));
    const auto supportedEngine = engineWithComputedBehaviorNotes(supportedSet);
    EXPECT_NE(std::find(supportedEngine.behaviorNotes.begin(),
                        supportedEngine.behaviorNotes.end(),
                        SERIALIZATION_NOTE),
              supportedEngine.behaviorNotes.end());
    EXPECT_TRUE(supportedEngine.retainGraphForSlotSerialization);
    {
        auto toggled = supportedEngine;
        toggled.retainGraphForSlotSerialization = false;
        EXPECT_NE(supportedEngine, toggled);
    }

    const auto unsupportedHandlerSet
        = makeSlotSet(NON_SERIALIZABLE_SYMBOL, "hipkernel:flydsl_sdpa_bwd_split");
    EXPECT_FALSE(supportsExecutionPlanSerialization(unsupportedHandlerSet));
    const auto unsupportedHandlerEngine = engineWithComputedBehaviorNotes(unsupportedHandlerSet);
    EXPECT_EQ(std::find(unsupportedHandlerEngine.behaviorNotes.begin(),
                        unsupportedHandlerEngine.behaviorNotes.end(),
                        SERIALIZATION_NOTE),
              unsupportedHandlerEngine.behaviorNotes.end());
    EXPECT_FALSE(unsupportedHandlerEngine.retainGraphForSlotSerialization);

    // Any slotted engine name with matching ISlottedDispatchSerialization handlers is eligible.
    const auto otherEngineSet
        = makeSlotSet(ThreeStageSlotTestFixture::DQ_SYMBOL, "hipkernel:other_slotted_engine");
    EXPECT_TRUE(supportsExecutionPlanSerialization(otherEngineSet));
    const auto otherEngine = engineWithComputedBehaviorNotes(otherEngineSet);
    EXPECT_NE(std::find(otherEngine.behaviorNotes.begin(),
                        otherEngine.behaviorNotes.end(),
                        SERIALIZATION_NOTE),
              otherEngine.behaviorNotes.end());
    EXPECT_TRUE(otherEngine.retainGraphForSlotSerialization);
    {
        hipdnn_plugin_sdk::ingestor::DescriptorSet unslottedSet;
        unslottedSet.engine.name = "hipkernel:unslotted_engine";
        EXPECT_FALSE(engineWithComputedBehaviorNotes(unslottedSet).retainGraphForSlotSerialization);
    }

    // Slot-name mismatch against handler->savedSlotName() is not eligible.
    auto mismatchedSlotNameSet = otherEngineSet;
    mismatchedSlotNameSet.slots[0].name = "wrong_slot";
    EXPECT_FALSE(supportsExecutionPlanSerialization(mismatchedSlotNameSet));

    // Empty slot name is not eligible.
    auto emptySlotNameSet = otherEngineSet;
    emptySlotNameSet.slots[0].name.clear();
    EXPECT_FALSE(supportsExecutionPlanSerialization(emptySlotNameSet));

    // 1-slot and 2-slot descriptor sets are eligible when every slot handler matches.
    auto oneSlotSet = otherEngineSet;
    oneSlotSet.engine.name = "hipkernel:custom_one_slot";
    oneSlotSet.slots.resize(1);
    EXPECT_TRUE(supportsExecutionPlanSerialization(oneSlotSet));

    auto twoSlotSet = otherEngineSet;
    twoSlotSet.engine.name = "hipkernel:custom_two_slot";
    twoSlotSet.slots.resize(2);
    EXPECT_TRUE(supportsExecutionPlanSerialization(twoSlotSet));
}

TEST(TestIngestorPlanHeader, RestoreSlotProgramChecksStructureBeforeTargetBeforeDispatch)
{
    const auto registered = ThreeStageSlotTestFixture::scopedHandlers();
    const auto graphBytes = std::make_shared<const std::vector<uint8_t>>(makeValidGraphBytes());
    const auto program = ThreeStageSlotTestFixture::makePlan(graphBytes);
    const Handle handle;
    const auto basePayload = std::get<SlotProgramPayload>(captureIngestorPlan(program, handle));

    const FixedDeviceResolver resolver;
    const IngestorPlanRestoreEnvironment env{&resolver};

    // Empty stages -> DAMAGED (structural check runs first).
    {
        SlotProgramPayload payload = basePayload;
        payload.stages.clear();
        expectIngestorPlanRefusal(
            [&] {
                static_cast<void>(
                    restoreIngestorSavedPlan(IngestorSavedPlan{std::move(payload)}, handle, env));
            },
            HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
            "no stages");
    }

    // Empty stage name -> DAMAGED (structural check runs first).
    {
        SlotProgramPayload payload = basePayload;
        payload.stages[0].name.clear();
        expectIngestorPlanRefusal(
            [&] {
                static_cast<void>(
                    restoreIngestorSavedPlan(IngestorSavedPlan{std::move(payload)}, handle, env));
            },
            HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
            "empty name");
    }

    // Duplicate stage name -> DAMAGED (structural check runs first).
    {
        SlotProgramPayload payload = basePayload;
        payload.stages[1].name = payload.stages[0].name;
        expectIngestorPlanRefusal(
            [&] {
                static_cast<void>(
                    restoreIngestorSavedPlan(IngestorSavedPlan{std::move(payload)}, handle, env));
            },
            HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
            "duplicate stage name");
    }

    // scratchBytes > workspaceBytes - alignedSharedBytes -> DAMAGED, even when stage 0 has
    // an unregistered dispatch symbol and an incompatible target.
    {
        SlotProgramPayload payload = basePayload;
        payload.stages[0].dispatch.dispatchSymbol = "test.unregistered.slot";
        payload.stages[0].launches[0].second.target = "gfx942";
        payload.stages[1].scratchBytes = payload.workspaceBytes - payload.alignedSharedBytes + 1;
        expectIngestorPlanRefusal(
            [&] {
                static_cast<void>(
                    restoreIngestorSavedPlan(IngestorSavedPlan{std::move(payload)}, handle, env));
            },
            HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
            "scratch workspace exceeds remaining workspace");
    }

    // Empty launches -> DAMAGED, even when an earlier stage has an unregistered dispatch symbol
    // and an incompatible target.
    {
        SlotProgramPayload payload = basePayload;
        payload.stages[0].dispatch.dispatchSymbol = "test.unregistered.slot";
        payload.stages[0].launches[0].second.target = "gfx942";
        payload.stages[2].launches.clear();
        expectIngestorPlanRefusal(
            [&] {
                static_cast<void>(
                    restoreIngestorSavedPlan(IngestorSavedPlan{std::move(payload)}, handle, env));
            },
            HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
            "no launches");
    }

    // Multi-launch stage with an empty launch name -> DAMAGED (parity with readSlotProgram).
    {
        SlotProgramPayload payload = basePayload;
        auto secondLaunch = payload.stages[1].launches[0];
        secondLaunch.first = "";
        payload.stages[1].launches.push_back(std::move(secondLaunch));
        expectIngestorPlanRefusal(
            [&] {
                static_cast<void>(
                    restoreIngestorSavedPlan(IngestorSavedPlan{std::move(payload)}, handle, env));
            },
            HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
            "empty launch name");
    }

    // Duplicate launch names within a stage -> DAMAGED (parity with readSlotProgram).
    {
        SlotProgramPayload payload = basePayload;
        auto dupLaunch = payload.stages[1].launches[0];
        payload.stages[1].launches.push_back(std::move(dupLaunch));
        expectIngestorPlanRefusal(
            [&] {
                static_cast<void>(
                    restoreIngestorSavedPlan(IngestorSavedPlan{std::move(payload)}, handle, env));
            },
            HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
            "duplicate launch name");
    }

    // Target compatibility (check 11) runs before DispatchRegistry::tryResolve (check 12):
    // stage 0 has an unregistered dispatch symbol, stage 1 has an incompatible GPU target.
    {
        SlotProgramPayload payload = basePayload;
        payload.stages[0].dispatch.dispatchSymbol = "test.unregistered.slot";
        payload.stages[1].launches[0].second.target = "gfx942";
        expectIngestorPlanRefusal(
            [&] {
                static_cast<void>(
                    restoreIngestorSavedPlan(IngestorSavedPlan{std::move(payload)}, handle, env));
            },
            HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
            "target does not match device");
    }
}

TEST(TestIngestorPlanHeader, CaptureAndRestoreSlotProgramSupportsOneAndTwoSlotPrograms)
{
    constexpr const char* ONLY_SYM = "test.slot_generic.only";
    constexpr const char* ALPHA_SYM = "test.slot_generic.alpha";
    constexpr const char* BETA_SYM = "test.slot_generic.beta";
    constexpr size_t SHARED_BYTES = 64;
    constexpr size_t ONLY_SCRATCH = 48;
    constexpr size_t ALPHA_SCRATCH = 32;
    constexpr size_t BETA_SCRATCH = 96;

    std::vector<SlotLaunchRecord> launchLog;
    const RecordingSlotHandler onlyHandler(
        "only", ONLY_SYM, ONLY_SCRATCH, SHARED_BYTES, &launchLog);
    const RecordingSlotHandler alphaHandler(
        "alpha", ALPHA_SYM, ALPHA_SCRATCH, SHARED_BYTES, &launchLog);
    const RecordingSlotHandler betaHandler(
        "beta", BETA_SYM, BETA_SCRATCH, SHARED_BYTES, &launchLog);

    const std::array<ScopedDispatchRegistration, 3> registered{
        ScopedDispatchRegistration{ONLY_SYM, &onlyHandler},
        ScopedDispatchRegistration{ALPHA_SYM, &alphaHandler},
        ScopedDispatchRegistration{BETA_SYM, &betaHandler},
    };

    const auto graphBytes = std::make_shared<const std::vector<uint8_t>>(makeValidGraphBytes());
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(graphBytes->data(),
                                                                           graphBytes->size());
    const FixedDeviceResolver resolver;
    const hipdnn_plugin_sdk::ingestor::MatchContext context{graph, 0, resolver.deviceProperties(0)};
    const hipdnn_plugin_sdk::ingestor::BoundTokens bound{};
    const Handle handle;
    const IngestorPlanRestoreEnvironment env{&resolver};

    const auto makeStage
        = [&](const std::string& slotName, uint8_t idByte, const RecordingSlotHandler& handler) {
              hipdnn_plugin_sdk::ingestor::KernelDispatcher<Handle> dispatcher;
              dispatcher.kernel.kernelId = hipdnn_plugin_sdk::ingestor::DescriptorId{idByte};
              dispatcher.handler = &handler;
              auto plan = std::make_shared<hipdnn_plugin_sdk::ingestor::GenericPlan<Handle>>(
                  std::move(dispatcher), context, bound);
              return hipdnn_plugin_sdk::ingestor::SlotStage<Handle>{slotName, std::move(plan)};
          };

    // 1-slot round-trip
    {
        std::vector<hipdnn_plugin_sdk::ingestor::SlotStage<Handle>> stages;
        stages.push_back(makeStage("only", 1U, onlyHandler));
        const hipdnn_plugin_sdk::ingestor::SlotProgramPlan<Handle> program(
            std::move(stages), SHARED_BYTES, graphBytes);

        const EncodedIngestorPlan encoded = saveIngestorPlan(program, handle);
        const IngestorPlanHeader header
            = decodeIngestorPlanHeader(encoded.bytes.get(), encoded.size);
        EXPECT_EQ(header.kind, IngestorPlanKind::SLOT_PROGRAM);

        const SlotProgramPayload decoded = decodeSlotProgram(encoded.bytes.get(), encoded.size);
        ASSERT_EQ(decoded.stages.size(), 1U);
        EXPECT_EQ(decoded.stages[0].name, "only");

        const auto restored = restoreIngestorPlan(encoded.bytes.get(), encoded.size, handle, env);
        ASSERT_NE(restored, nullptr);
        EXPECT_EQ(restored->getWorkspaceSize(handle), SHARED_BYTES + ONLY_SCRATCH);

        launchLog.clear();
        uint8_t workspaceStorage = 0;
        restored->execute(handle, nullptr, 0, &workspaceStorage);
        ASSERT_EQ(launchLog.size(), 1U);
        EXPECT_EQ(launchLog[0].slotName, "only");
        EXPECT_EQ(launchLog[0].workspace, &workspaceStorage);
        EXPECT_EQ(launchLog[0].alignedSharedBytes, SHARED_BYTES);
        EXPECT_EQ(launchLog[0].scratchBytes, ONLY_SCRATCH);
    }

    // 2-slot round-trip
    {
        std::vector<hipdnn_plugin_sdk::ingestor::SlotStage<Handle>> stages;
        stages.push_back(makeStage("alpha", 2U, alphaHandler));
        stages.push_back(makeStage("beta", 3U, betaHandler));
        const hipdnn_plugin_sdk::ingestor::SlotProgramPlan<Handle> program(
            std::move(stages), SHARED_BYTES, graphBytes);

        const EncodedIngestorPlan encoded = saveIngestorPlan(program, handle);
        const IngestorPlanHeader header
            = decodeIngestorPlanHeader(encoded.bytes.get(), encoded.size);
        EXPECT_EQ(header.kind, IngestorPlanKind::SLOT_PROGRAM);

        const SlotProgramPayload decoded = decodeSlotProgram(encoded.bytes.get(), encoded.size);
        ASSERT_EQ(decoded.stages.size(), 2U);
        EXPECT_EQ(decoded.stages[0].name, "alpha");
        EXPECT_EQ(decoded.stages[1].name, "beta");

        const auto restored = restoreIngestorPlan(encoded.bytes.get(), encoded.size, handle, env);
        ASSERT_NE(restored, nullptr);
        EXPECT_EQ(restored->getWorkspaceSize(handle), SHARED_BYTES + BETA_SCRATCH);

        launchLog.clear();
        uint8_t workspaceStorage = 0;
        restored->execute(handle, nullptr, 0, &workspaceStorage);
        ASSERT_EQ(launchLog.size(), 2U);
        EXPECT_EQ(launchLog[0].slotName, "alpha");
        EXPECT_EQ(launchLog[0].scratchBytes, ALPHA_SCRATCH);
        EXPECT_EQ(launchLog[1].slotName, "beta");
        EXPECT_EQ(launchLog[1].scratchBytes, BETA_SCRATCH);
    }

    // Mismatched stage.slot vs handler->savedSlotName() is refused when HKMP cannot save it.
    {
        std::vector<hipdnn_plugin_sdk::ingestor::SlotStage<Handle>> stages;
        stages.push_back(makeStage("alpha", 2U, alphaHandler));
        stages.push_back(makeStage("wrong_slot", 3U, betaHandler));
        const hipdnn_plugin_sdk::ingestor::SlotProgramPlan<Handle> program(
            std::move(stages), SHARED_BYTES, graphBytes);
        expectIngestorPlanSaveRefusal(
            [&] { static_cast<void>(captureIngestorPlan(program, handle)); },
            HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
            "saving does not yet support");
    }
}

TEST(TestIngestorPlanHeader, CaptureSlotProgramUsesServedProgramWorkspaceOverBenchmark)
{
    constexpr const char* PREP_SYM = "test.slot_bench.prep";
    constexpr const char* DKDV_SMALL_SYM = "test.slot_bench.dkdv_small";
    constexpr const char* DKDV_LARGE_SYM = "test.slot_bench.dkdv_large";
    constexpr const char* DQ_SYM = "test.slot_bench.dq";
    constexpr size_t SHARED_BYTES = 64;
    constexpr size_t SMALL_SCRATCH = 128;
    constexpr size_t LARGE_SCRATCH = 512;

    const RecordingSlotHandler prep("prep", PREP_SYM, 32, SHARED_BYTES, nullptr);
    const RecordingSlotHandler dkdvSmall(
        "dkdv", DKDV_SMALL_SYM, SMALL_SCRATCH, SHARED_BYTES, nullptr);
    const RecordingSlotHandler dkdvLarge(
        "dkdv", DKDV_LARGE_SYM, LARGE_SCRATCH, SHARED_BYTES, nullptr);
    const RecordingSlotHandler dq("dq", DQ_SYM, 64, SHARED_BYTES, nullptr);

    const std::array<ScopedDispatchRegistration, 4> registered{
        ScopedDispatchRegistration{PREP_SYM, &prep},
        ScopedDispatchRegistration{DKDV_SMALL_SYM, &dkdvSmall},
        ScopedDispatchRegistration{DKDV_LARGE_SYM, &dkdvLarge},
        ScopedDispatchRegistration{DQ_SYM, &dq},
    };

    const auto graphBytes = std::make_shared<const std::vector<uint8_t>>(makeValidGraphBytes());
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(graphBytes->data(),
                                                                           graphBytes->size());
    const FixedDeviceResolver resolver;
    const hipdnn_plugin_sdk::ingestor::MatchContext context{graph, 0, resolver.deviceProperties(0)};
    const hipdnn_plugin_sdk::ingestor::BoundTokens bound{};
    const Handle handle;

    const auto makeKernel = [&](uint8_t idByte, const RecordingSlotHandler& handler) {
        hipdnn_plugin_sdk::ingestor::KernelDispatcher<Handle> dispatcher;
        dispatcher.kernel.kernelId = hipdnn_plugin_sdk::ingestor::DescriptorId{idByte};
        dispatcher.handler = &handler;
        auto plan = std::make_shared<hipdnn_plugin_sdk::ingestor::GenericPlan<Handle>>(
            std::move(dispatcher), context, bound);
        hipdnn_plugin_sdk::ingestor::SlotProgramBenchmark<Handle>::Kernel entry;
        entry.kernelId = hipdnn_plugin_sdk::ingestor::DescriptorId{idByte};
        entry.plan = std::move(plan);
        return entry;
    };

    using Benchmark = hipdnn_plugin_sdk::ingestor::SlotProgramBenchmark<Handle>;
    std::vector<Benchmark::Slot> slots;
    slots.push_back(Benchmark::Slot{"prep", {makeKernel(1U, prep)}, false});
    slots.push_back(
        Benchmark::Slot{"dkdv", {makeKernel(2U, dkdvSmall), makeKernel(3U, dkdvLarge)}, false});
    slots.push_back(Benchmark::Slot{"dq", {makeKernel(4U, dq)}, false});

    // Time each candidate proportionally to its workspace size so dkdvSmall wins.
    const Benchmark::Timer timer = [](const hipdnn_plugin_sdk::IPlan<Handle>& candidate,
                                      const Handle& timerHandle,
                                      const hipdnnPluginDeviceBuffer_t* /*buffers*/,
                                      uint32_t /*numBuffers*/,
                                      void* /*workspace*/) -> std::optional<double> {
        return static_cast<double>(candidate.getWorkspaceSize(timerHandle));
    };

    const Benchmark benchmark(
        std::move(slots), SHARED_BYTES, timer, {}, "bench", "gfx1250", graphBytes);
    EXPECT_EQ(benchmark.getWorkspaceSize(handle), SHARED_BYTES + LARGE_SCRATCH);

    uint8_t workspaceStorage = 0;
    benchmark.execute(handle, nullptr, 0, &workspaceStorage);
    ASSERT_NE(benchmark.servedProgram(), nullptr);
    EXPECT_EQ(benchmark.servedProgram()->getWorkspaceSize(handle), SHARED_BYTES + SMALL_SCRATCH);

    const IngestorSavedPlan captured = captureIngestorPlan(benchmark, handle);
    ASSERT_TRUE(std::holds_alternative<SlotProgramPayload>(captured));
    EXPECT_EQ(std::get<SlotProgramPayload>(captured).workspaceBytes, SHARED_BYTES + SMALL_SCRATCH);
}

TEST(TestIngestorPlanHeader, CaptureSlotProgramEnforcesSourceKindRegistryAndLaunchNames)
{
    const auto graphBytes = std::make_shared<const std::vector<uint8_t>>(makeValidGraphBytes());
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(graphBytes->data(),
                                                                           graphBytes->size());
    const FixedDeviceResolver resolver;
    const hipdnn_plugin_sdk::ingestor::MatchContext context{graph, 0, resolver.deviceProperties(0)};
    const hipdnn_plugin_sdk::ingestor::BoundTokens bound{};
    const Handle handle;

    const auto makeProgram = [&](const RecordingSlotHandler& prep,
                                 const RecordingSlotHandler& dkdv,
                                 const RecordingSlotHandler& dq) {
        const auto makeStage =
            [&](const std::string& slotName, uint8_t idByte, const RecordingSlotHandler& handler) {
                hipdnn_plugin_sdk::ingestor::KernelDispatcher<Handle> dispatcher;
                dispatcher.kernel.kernelId = hipdnn_plugin_sdk::ingestor::DescriptorId{idByte};
                dispatcher.handler = &handler;
                auto plan = std::make_shared<hipdnn_plugin_sdk::ingestor::GenericPlan<Handle>>(
                    std::move(dispatcher), context, bound);
                return hipdnn_plugin_sdk::ingestor::SlotStage<Handle>{slotName, std::move(plan)};
            };
        std::vector<hipdnn_plugin_sdk::ingestor::SlotStage<Handle>> stages;
        stages.push_back(makeStage("prep", 1U, prep));
        stages.push_back(makeStage("dkdv", 2U, dkdv));
        stages.push_back(makeStage("dq", 3U, dq));
        return hipdnn_plugin_sdk::ingestor::SlotProgramPlan<Handle>(
            std::move(stages), 64, graphBytes);
    };

    // Unregistered dispatch symbol -> NOT_APPLICABLE save refusal.
    {
        const auto program = ThreeStageSlotTestFixture::makePlan(graphBytes);
        expectIngestorPlanSaveRefusal(
            [&] { static_cast<void>(captureIngestorPlan(program, handle)); },
            HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
            "not registered to this handler");
    }

    // Dispatch symbol registered to a different handler -> NOT_APPLICABLE save refusal.
    {
        const NonSerializableSlotHandler wrongHandler;
        const std::array<ScopedDispatchRegistration, 3> registered{
            ScopedDispatchRegistration{ThreeStageSlotTestFixture::PREP_SYMBOL, &wrongHandler},
            ScopedDispatchRegistration{ThreeStageSlotTestFixture::DKDV_SYMBOL,
                                       &ThreeStageSlotTestFixture::dkdvHandler()},
            ScopedDispatchRegistration{ThreeStageSlotTestFixture::DQ_SYMBOL,
                                       &ThreeStageSlotTestFixture::dqHandler()},
        };
        const auto program = ThreeStageSlotTestFixture::makePlan(graphBytes);
        expectIngestorPlanSaveRefusal(
            [&] { static_cast<void>(captureIngestorPlan(program, handle)); },
            HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
            "not registered to this handler");
    }

    // Non-serializable sourceKind -> NOT_APPLICABLE save refusal (Save Rule 5).
    {
        constexpr const char* BAD_SRC_SYM = "test.slot_capture.bad_source";
        const RecordingSlotHandler badDkdv(
            "dkdv",
            BAD_SRC_SYM,
            64,
            64,
            nullptr,
            false,
            false,
            {{"l0", hipdnn_plugin_sdk::ingestor::KernelSourceKind::HSACO_FILE}});
        const std::array<ScopedDispatchRegistration, 3> registered{
            ScopedDispatchRegistration{ThreeStageSlotTestFixture::PREP_SYMBOL,
                                       &ThreeStageSlotTestFixture::prepHandler()},
            ScopedDispatchRegistration{BAD_SRC_SYM, &badDkdv},
            ScopedDispatchRegistration{ThreeStageSlotTestFixture::DQ_SYMBOL,
                                       &ThreeStageSlotTestFixture::dqHandler()},
        };
        const auto program = makeProgram(ThreeStageSlotTestFixture::prepHandler(),
                                         badDkdv,
                                         ThreeStageSlotTestFixture::dqHandler());
        expectIngestorPlanSaveRefusal(
            [&] { static_cast<void>(captureIngestorPlan(program, handle)); },
            HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE,
            "source kind");
    }

    // Empty launch name in a multi-launch stage -> INTERNAL_ERROR.
    {
        constexpr const char* EMPTY_LAUNCH_SYM = "test.slot_capture.empty_launch";
        const RecordingSlotHandler multiEmptyDkdv(
            "dkdv",
            EMPTY_LAUNCH_SYM,
            64,
            64,
            nullptr,
            false,
            false,
            {{"", hipdnn_plugin_sdk::ingestor::KernelSourceKind::KPACK},
             {"l1", hipdnn_plugin_sdk::ingestor::KernelSourceKind::KPACK}});
        const std::array<ScopedDispatchRegistration, 3> registered{
            ScopedDispatchRegistration{ThreeStageSlotTestFixture::PREP_SYMBOL,
                                       &ThreeStageSlotTestFixture::prepHandler()},
            ScopedDispatchRegistration{EMPTY_LAUNCH_SYM, &multiEmptyDkdv},
            ScopedDispatchRegistration{ThreeStageSlotTestFixture::DQ_SYMBOL,
                                       &ThreeStageSlotTestFixture::dqHandler()},
        };
        const auto program = makeProgram(ThreeStageSlotTestFixture::prepHandler(),
                                         multiEmptyDkdv,
                                         ThreeStageSlotTestFixture::dqHandler());
        expectPluginInternalError([&] { static_cast<void>(captureIngestorPlan(program, handle)); },
                                  "empty launch name");
    }

    // Mismatched stage name returned by dispatch.captureSlot() -> INTERNAL_ERROR.
    {
        constexpr const char* BAD_NAME_SYM = "test.slot_capture.bad_name";
        const RecordingSlotHandler wrongNameDkdv(
            "dkdv",
            BAD_NAME_SYM,
            64,
            64,
            nullptr,
            false,
            false,
            {{"l0", hipdnn_plugin_sdk::ingestor::KernelSourceKind::KPACK}},
            false,
            "wrong_slot");
        const std::array<ScopedDispatchRegistration, 3> registered{
            ScopedDispatchRegistration{ThreeStageSlotTestFixture::PREP_SYMBOL,
                                       &ThreeStageSlotTestFixture::prepHandler()},
            ScopedDispatchRegistration{BAD_NAME_SYM, &wrongNameDkdv},
            ScopedDispatchRegistration{ThreeStageSlotTestFixture::DQ_SYMBOL,
                                       &ThreeStageSlotTestFixture::dqHandler()},
        };
        const auto program = makeProgram(ThreeStageSlotTestFixture::prepHandler(),
                                         wrongNameDkdv,
                                         ThreeStageSlotTestFixture::dqHandler());
        expectPluginInternalError([&] { static_cast<void>(captureIngestorPlan(program, handle)); },
                                  "returned stage name");
    }

    // Empty launches returned by dispatch.captureSlot() -> INTERNAL_ERROR.
    {
        constexpr const char* NO_LAUNCH_SYM = "test.slot_capture.no_launches";
        const RecordingSlotHandler emptyLaunchesDkdv(
            "dkdv", NO_LAUNCH_SYM, 64, 64, nullptr, false, false, {}, true);
        const std::array<ScopedDispatchRegistration, 3> registered{
            ScopedDispatchRegistration{ThreeStageSlotTestFixture::PREP_SYMBOL,
                                       &ThreeStageSlotTestFixture::prepHandler()},
            ScopedDispatchRegistration{NO_LAUNCH_SYM, &emptyLaunchesDkdv},
            ScopedDispatchRegistration{ThreeStageSlotTestFixture::DQ_SYMBOL,
                                       &ThreeStageSlotTestFixture::dqHandler()},
        };
        const auto program = makeProgram(ThreeStageSlotTestFixture::prepHandler(),
                                         emptyLaunchesDkdv,
                                         ThreeStageSlotTestFixture::dqHandler());
        expectPluginInternalError([&] { static_cast<void>(captureIngestorPlan(program, handle)); },
                                  "captured no kernel launches");
    }
}

TEST(TestIngestorPlanHeader, RejectsABadHeaderSize)
{
    // A valid header followed by padding, so a larger header size still fits the payload.
    std::vector<uint8_t> bytes = validHeader();
    bytes.resize(HEADER_SIZE + 32, 0);

    for(const uint16_t headerSize : {uint16_t{16}, uint16_t{40}, uint16_t{56}, uint16_t{96}})
    {
        SCOPED_TRACE("header size " + std::to_string(headerSize));
        setU16(bytes, HEADER_SIZE_OFFSET, headerSize);
        expectHeaderRefusal(bytes, bytes.size(), HIPDNN_PLUGIN_STATUS_INVALID_VALUE, "header size");
    }

    setU16(bytes, HEADER_SIZE_OFFSET, 64);
    const IngestorPlanHeader header = decodeIngestorPlanHeader(bytes.data(), bytes.size());
    EXPECT_EQ(header.headerSize, 64);
    EXPECT_EQ(header.formatMajor, INGESTOR_PLAN_FORMAT_MAJOR);
    EXPECT_EQ(header.formatMinor, ingestorPlanMinorOf(IngestorPlanKind::SINGLE_KERNEL_PLAN));
    EXPECT_EQ(header.kind, IngestorPlanKind::SINGLE_KERNEL_PLAN);
    EXPECT_EQ(header.bodyDigest, knownDigest());
}

TEST(TestIngestorPlanHeader, ResealKeepsTheKindOfTheHeaderAndMatchesTheDigestToTheBody)
{
    const std::vector<uint8_t> body{1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<uint8_t> payload
        = encodeIngestorPlanHeader(IngestorPlanKind::MULTI_KERNEL_PLAN, knownDigest());
    payload.insert(payload.end(), body.begin(), body.end());

    resealIngestorPlan(payload);

    const IngestorPlanHeader header = decodeIngestorPlanHeader(payload.data(), payload.size());
    EXPECT_EQ(header.kind, IngestorPlanKind::MULTI_KERNEL_PLAN);
    EXPECT_EQ(header.bodyDigest, detail::computeIngestorPlanBodyDigest(body.data(), body.size()));
    EXPECT_EQ(bodyOfIngestorPlan(payload), body);
}

TEST(TestIngestorPlanHeader, ChecksTheVersionBeforeAnythingElse)
{
    std::vector<uint8_t> bytes = validHeader();
    bytes.resize(HEADER_SIZE + 64, 0xEE);
    setU16(bytes, MAJOR_OFFSET, 2);
    setU16(bytes, HEADER_SIZE_OFFSET, 3);
    for(size_t index = DIGEST_OFFSET; index < HEADER_SIZE; ++index)
    {
        bytes[index] = 0;
    }
    expectHeaderRefusal(bytes, bytes.size(), HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE, "version 2.0 ");
}

TEST(TestIngestorPlanHeader, ConvertsADigestBetweenRawAndHex)
{
    const std::string hex = "a0a1a2a3a4a5a6a7a8a9aaabacadaeafb0b1b2b3b4b5b6b7b8b9babbbcbdbebf";
    EXPECT_EQ(detail::ingestorPlanDigestToHex(knownDigest()), hex);
    EXPECT_EQ(detail::ingestorPlanDigestFromHex(hex), knownDigest());
}

TEST(TestIngestorPlanHeader, SchemaHashIsPinnedBesideTheFormatVersion)
{
    // The build calculates the SHA-256 of ingestor_plan.fbs with LF line ends.
    const std::string_view actual = HKP_INGESTOR_PLAN_SCHEMA_SHA256;
    EXPECT_EQ(actual, INGESTOR_PLAN_SCHEMA_SHA256)
        << "ingestor_plan.fbs changed. Its SHA-256 is now " << actual << ".\n"
        << "1. Decide if the change is a minor or a major version. The rule is in "
           "ingestor_plan.fbs.\n"
        << "2. If the format version changes, update INGESTOR_PLAN_FORMAT_MAJOR or "
           "INGESTOR_PLAN_FORMAT_MINOR.\n"
        << "3. For a new format version, add a golden sample.\n"
        << "4. Set INGESTOR_PLAN_SCHEMA_SHA256 in IngestorPlanPayload.hpp to " << actual << ".";
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine::serialization

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
