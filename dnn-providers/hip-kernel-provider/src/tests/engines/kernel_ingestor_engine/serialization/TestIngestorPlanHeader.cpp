// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include <flatbuffers/flatbuffer_builder.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/IDeviceResolver.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>

#include "engines/kernel_ingestor_engine/IngestorPlanCapture.hpp"
#include "engines/kernel_ingestor_engine/IngestorPlanRestore.hpp"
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

TEST(TestIngestorPlanHeader, SlotProgramGoldenReadsWithNewAndHistoricalHeaders)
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

    // Kind 2 carries HKSL only at exactly 1.1; other versions use HKMP.
    std::vector<uint8_t> legacy(GOLDEN.begin(), GOLDEN.end());
    setU16(legacy, KIND_OFFSET, static_cast<uint16_t>(IngestorPlanKind::MULTI_KERNEL_PLAN));
    expectIngestorPlanRefusal(
        [&] { static_cast<void>(decodeIngestorSavedPlan(legacy.data(), legacy.size())); },
        HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
        "HKMP");
    setU16(legacy, MINOR_OFFSET, INGESTOR_PLAN_MULTI_KERNEL_MINOR);
    expectPayload(legacy);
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
        return SDPA_BWD_DECODE_SLOT;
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
        return 0;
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

TEST(TestIngestorPlanHeader, RefusesToResaveARestoredSlotProgram)
{
    NullPreparedSlotHandler handler;
    std::array<RestoredSlotProgram::Stage, RestoredSlotProgram::SLOT_NAMES.size()> stages{};
    stages[0].handler = &handler;
    stages[0].prepared = std::make_unique<StubSlotPreparedDispatch>();
    const RestoredSlotProgram plan(std::move(stages), 1, 0);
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
            std::array<RestoredSlotProgram::Stage, RestoredSlotProgram::SLOT_NAMES.size()> stages{};
            const RestoredSlotProgram plan(std::move(stages), 0, 0);
        },
        "invalid stage count");
    expectPluginInternalError(
        [] {
            std::array<RestoredSlotProgram::Stage, RestoredSlotProgram::SLOT_NAMES.size()> stages{};
            const RestoredSlotProgram plan(
                std::move(stages), RestoredSlotProgram::SLOT_NAMES.size() + 1, 0);
        },
        "invalid stage count");
    expectPluginInternalError(
        [] {
            std::array<RestoredSlotProgram::Stage, RestoredSlotProgram::SLOT_NAMES.size()> stages{};
            stages[0].prepared = std::make_unique<StubSlotPreparedDispatch>();
            const RestoredSlotProgram plan(std::move(stages), 1, 0);
        },
        "stage is incomplete");
    expectPluginInternalError(
        [&] {
            std::array<RestoredSlotProgram::Stage, RestoredSlotProgram::SLOT_NAMES.size()> stages{};
            stages[0].handler = &handler;
            const RestoredSlotProgram plan(std::move(stages), 1, 0);
        },
        "stage is incomplete");
}

TEST(TestIngestorPlanHeader, SlotProgramCodecRejectsCorruptPayloads)
{
    const auto expectDecodeRefusal = [](SlotProgramPayload payload, const std::string& phrase) {
        const auto encoded = encodeSlotProgram(std::move(payload));
        expectIngestorPlanRefusal(
            [&] { static_cast<void>(decodeSlotProgram(encoded.bytes.get(), encoded.size)); },
            HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
            phrase);
    };

    // shared > total
    {
        auto payload = makeValidSlotProgramPayload();
        payload.alignedSharedBytes = 256;
        payload.workspaceBytes = 128;
        expectDecodeRefusal(std::move(payload), "invalid slot program workspace");
    }
    // scratch > total - shared
    {
        auto payload = makeValidSlotProgramPayload();
        payload.stages[0].scratchBytes = 128;
        expectDecodeRefusal(std::move(payload), "invalid slot name, scratch or launch count");
    }
    // empty graph
    {
        auto payload = makeValidSlotProgramPayload();
        payload.graph.clear();
        expectDecodeRefusal(std::move(payload), "invalid slot program workspace, graph or stages");
    }
    // empty stages
    {
        auto payload = makeValidSlotProgramPayload();
        payload.stages.clear();
        expectDecodeRefusal(std::move(payload), "invalid slot program workspace, graph or stages");
    }
    // empty launches
    {
        auto payload = makeValidSlotProgramPayload();
        payload.stages[0].launches.clear();
        expectDecodeRefusal(std::move(payload), "invalid slot name, scratch or launch count");
    }
    // duplicate stage names
    {
        auto payload = makeValidSlotProgramPayload();
        payload.stages.push_back(payload.stages[0]);
        expectDecodeRefusal(std::move(payload), "invalid slot name, scratch or launch count");
    }
    // duplicate launch names
    {
        auto payload = makeValidSlotProgramPayload();
        payload.stages[0].launches.push_back(payload.stages[0].launches[0]);
        expectDecodeRefusal(std::move(payload), "duplicate slot launch name");
    }
    // bad kernel SHA-256
    {
        auto payload = makeValidSlotProgramPayload();
        payload.stages[0].launches[0].second.sha256
            = "0000000000000000000000000000000000000000000000000000000000000000";
        expectDecodeRefusal(std::move(payload), "kernel digest");
    }
    // unknown sourceKind
    {
        auto payload = makeValidSlotProgramPayload();
        payload.stages[0].launches[0].second.sourceKind
            = static_cast<hipdnn_plugin_sdk::ingestor::KernelSourceKind>(99);
        expectPluginInternalError([&] { static_cast<void>(encodeSlotProgram(std::move(payload))); },
                                  "unknown slot launch source kind");
    }
}

TEST(TestIngestorPlanHeader, RestoreSlotProgramRefusesNullPreparedDispatch)
{
    constexpr const char* SYMBOL = "test.null_prepared.slot";
    static const NullPreparedSlotHandler s_handler;
    if(!hipdnn_plugin_sdk::ingestor::DispatchRegistry<Handle>::isRegistered(SYMBOL))
    {
        hipdnn_plugin_sdk::ingestor::DispatchRegistry<Handle>::registerSymbol(SYMBOL, &s_handler);
    }

    flatbuffers::FlatBufferBuilder builder;
    const auto graphOffset = hipdnn_flatbuffers_sdk::data_objects::CreateGraph(builder);
    builder.Finish(graphOffset);

    auto payload = makeValidSlotProgramPayload();
    payload.graph.assign(builder.GetBufferPointer(),
                         builder.GetBufferPointer() + builder.GetSize());
    payload.alignedSharedBytes = 0;
    payload.workspaceBytes = 0;
    payload.stages[0].name = std::string(SDPA_BWD_DECODE_SLOT);
    payload.stages[0].dispatch.dispatchSymbol = SYMBOL;
    payload.stages[0].scratchBytes = 0;

    const Handle handle;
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
