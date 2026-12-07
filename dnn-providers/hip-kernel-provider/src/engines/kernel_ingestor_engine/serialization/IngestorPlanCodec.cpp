// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "engines/kernel_ingestor_engine/serialization/IngestorPlanCodec.hpp"

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstring>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <variant>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>

#include "engines/kernel_ingestor_engine/serialization/IngestorPlanHeader.hpp"
#include "engines/kernel_ingestor_engine/serialization/IngestorPlanRefusal.hpp"
#include "engines/kernel_ingestor_engine/serialization/ingestor_plan_generated.h"
#include "utilities/Digest.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::serialization
{
namespace
{

using hipdnn_plugin_sdk::HipdnnPluginException;
using hipdnn_plugin_sdk::ingestor::KernelArgument;
using hipdnn_plugin_sdk::ingestor::KernelSourceKind;
using hipdnn_plugin_sdk::ingestor::MetadataType;
using hipdnn_plugin_sdk::ingestor::MetadataValue;
using hipdnn_plugin_sdk::ingestor::MetadataValues;
using hipdnn_plugin_sdk::ingestor::SavedKernelCode;

constexpr size_t MAX_BODY_SIZE = static_cast<size_t>(FLATBUFFERS_MAX_BUFFER_SIZE);
constexpr size_t MIN_BODY_SIZE = FLATBUFFERS_MIN_BUFFER_SIZE;

constexpr size_t KERNEL_DESCRIPTOR_ID_SIZE
    = std::tuple_size_v<hipdnn_plugin_sdk::ingestor::DescriptorId>;

constexpr size_t SHA256_HEX_LENGTH = INGESTOR_PLAN_DIGEST_SIZE * 2;
constexpr auto SLOT_PROGRAM_IDENTIFIER = "HKSL";

// Builder space for everything other than the code bytes.
constexpr size_t BUILDER_HEADROOM = 4096;

constexpr size_t MESSAGE_TEXT_LIMIT = 80;

[[noreturn]] void throwInternal(const std::string& message)
{
    throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                "cannot encode the ingestor plan: " + message);
}

bool isLowercaseSha256Hex(const std::string& text)
{
    if(text.size() != SHA256_HEX_LENGTH)
    {
        return false;
    }
    for(const char character : text)
    {
        const bool digit = character >= '0' && character <= '9';
        const bool letter = character >= 'a' && character <= 'f';
        if(!digit && !letter)
        {
            return false;
        }
    }
    return true;
}

bool toFlatBufferSourceKind(KernelSourceKind kind, fb::SourceKind& result)
{
    switch(kind)
    {
    case KernelSourceKind::EMBEDDED_SOURCE:
        result = fb::SourceKind::EMBEDDED_SOURCE;
        return true;
    case KernelSourceKind::KPACK:
        result = fb::SourceKind::KPACK;
        return true;
    case KernelSourceKind::HSACO_FILE:
        result = fb::SourceKind::HSACO_FILE;
        return true;
    case KernelSourceKind::ROCKE_BUILDER:
        result = fb::SourceKind::ROCKE_BUILDER;
        return true;
    default:
        return false;
    }
}

bool fromFlatBufferSourceKind(fb::SourceKind kind, KernelSourceKind& result)
{
    switch(kind)
    {
    case fb::SourceKind::EMBEDDED_SOURCE:
        result = KernelSourceKind::EMBEDDED_SOURCE;
        return true;
    case fb::SourceKind::KPACK:
        result = KernelSourceKind::KPACK;
        return true;
    case fb::SourceKind::HSACO_FILE:
        result = KernelSourceKind::HSACO_FILE;
        return true;
    case fb::SourceKind::ROCKE_BUILDER:
        result = KernelSourceKind::ROCKE_BUILDER;
        return true;
    case fb::SourceKind::UNSET:
    default:
        return false;
    }
}

fb::SourceKind checkWriterInputs(const IngestorPlanPayload& payload)
{
    fb::SourceKind sourceKind = fb::SourceKind::UNSET;
    if(!toFlatBufferSourceKind(payload.sourceKind, sourceKind))
    {
        throwInternal("source kind " + std::to_string(static_cast<int>(payload.sourceKind))
                      + " is not a known kernel source kind");
    }
    if(payload.providerVersion.empty())
    {
        throwInternal("the provider version is empty");
    }
    if(payload.symbol.empty())
    {
        throwInternal("the kernel symbol is empty");
    }
    if(payload.dispatchSymbol.empty())
    {
        throwInternal("the dispatch symbol is empty");
    }
    if(!isLowercaseSha256Hex(payload.sha256))
    {
        throwInternal("the kernel digest '" + ingestorPlanMessageText(payload.sha256)
                      + "' is not 64 lowercase hex characters");
    }
    return sourceKind;
}

flatbuffers::Offset<fb::LaunchValue> writeLaunchValue(flatbuffers::FlatBufferBuilder& builder,
                                                      const std::string& name,
                                                      const MetadataValue& value)
{
    fb::LaunchValueData type = fb::LaunchValueData::NONE;
    flatbuffers::Offset<void> data;
    switch(hipdnn_plugin_sdk::ingestor::metadataTypeOf(value))
    {
    case MetadataType::BOOL:
        type = fb::LaunchValueData::BoolValue;
        data = fb::CreateBoolValue(builder, std::get<bool>(value)).Union();
        break;
    case MetadataType::INT:
        type = fb::LaunchValueData::Int64Value;
        data = fb::CreateInt64Value(builder, std::get<int64_t>(value)).Union();
        break;
    case MetadataType::FLOAT:
        type = fb::LaunchValueData::DoubleValue;
        data = fb::CreateDoubleValue(builder, std::get<double>(value)).Union();
        break;
    case MetadataType::STRING:
    {
        const auto text = builder.CreateString(std::get<std::string>(value));
        type = fb::LaunchValueData::StringValue;
        data = fb::CreateStringValue(builder, text).Union();
        break;
    }
    case MetadataType::INT_LIST:
    {
        const auto values = builder.CreateVector(std::get<std::vector<int64_t>>(value));
        type = fb::LaunchValueData::Int64ListValue;
        data = fb::CreateInt64ListValue(builder, values).Union();
        break;
    }
    default:
        throwInternal("launch value '" + ingestorPlanMessageText(name)
                      + "' has a type the payload format cannot hold");
    }
    const auto nameOffset = builder.CreateString(name);
    return fb::CreateLaunchValue(builder, nameOffset, type, data);
}

template <typename Image>
flatbuffers::Offset<fb::KernelImage> writeKernelImage(flatbuffers::FlatBufferBuilder& builder,
                                                      const Image& payload,
                                                      fb::SourceKind sourceKind)
{
    // The kernel's argument list.
    std::vector<flatbuffers::Offset<fb::KernelArgument>> arguments;
    arguments.reserve(payload.recordedSignature.size());
    for(const KernelArgument& argument : payload.recordedSignature)
    {
        const auto kind = builder.CreateString(argument.kind);
        flatbuffers::Offset<flatbuffers::String> name;
        if(!argument.name.empty())
        {
            name = builder.CreateString(argument.name);
        }
        arguments.push_back(
            fb::CreateKernelArgument(builder, kind, argument.size, argument.offset, name));
    }
    const auto signature = builder.CreateVector(arguments);

    // The low-level vector calls ignore the schema's force_align. Align the code bytes
    // directly before the vector is created.
    builder.ForceVectorAlignment(
        payload.codeObject.size(), sizeof(uint8_t), INGESTOR_PLAN_BODY_ALIGNMENT);
    const auto codeObject = builder.CreateVector(payload.codeObject);

    const auto symbol = builder.CreateString(payload.symbol);
    const auto target = builder.CreateString(payload.target);
    const auto sha256 = builder.CreateString(payload.sha256);
    return fb::CreateKernelImage(
        builder, sourceKind, symbol, target, sha256, signature, codeObject);
}

flatbuffers::Offset<fb::DispatchData> writeDispatchData(flatbuffers::FlatBufferBuilder& builder,
                                                        const std::string& symbol,
                                                        const MetadataValues& values)
{
    std::vector<flatbuffers::Offset<fb::LaunchValue>> offsets;
    offsets.reserve(values.size());
    for(const auto& [name, value] : values)
    {
        offsets.push_back(writeLaunchValue(builder, name, value));
    }
    const auto vector = builder.CreateVector(offsets);
    const auto name = builder.CreateString(symbol);
    return fb::CreateDispatchData(builder, name, vector);
}

const fb::ExecutionPlan* verifyIngestorPlanBody(const uint8_t* alignedBody, size_t bodySize)
{
    const flatbuffers::Verifier::Options options{};
    flatbuffers::Verifier verifier(alignedBody, bodySize, options);
    if(!fb::VerifyExecutionPlanBuffer(verifier))
    {
        refuseIngestorPlan(IngestorPlanRefusal::DAMAGED,
                           "the FlatBuffers verifier rejects the payload body, or the body "
                           "does not carry the HKSP file identifier");
    }
    return fb::GetExecutionPlan(alignedBody);
}

[[noreturn]] void refuseMissingLaunchData(const std::string& name)
{
    refuseIngestorPlan(IngestorPlanRefusal::DAMAGED,
                       "launch value '" + ingestorPlanMessageText(name)
                           + "' has a type but no data");
}

MetadataValue readLaunchValueData(const fb::LaunchValue& value, const std::string& name)
{
    switch(value.value_type())
    {
    case fb::LaunchValueData::BoolValue:
    {
        const auto* data = value.value_as_BoolValue();
        if(data == nullptr)
        {
            refuseMissingLaunchData(name);
        }
        return data->value();
    }
    case fb::LaunchValueData::Int64Value:
    {
        const auto* data = value.value_as_Int64Value();
        if(data == nullptr)
        {
            refuseMissingLaunchData(name);
        }
        return data->value();
    }
    case fb::LaunchValueData::DoubleValue:
    {
        const auto* data = value.value_as_DoubleValue();
        if(data == nullptr)
        {
            refuseMissingLaunchData(name);
        }
        return data->value();
    }
    case fb::LaunchValueData::StringValue:
    {
        const auto* data = value.value_as_StringValue();
        if(data == nullptr)
        {
            refuseMissingLaunchData(name);
        }
        return data->value()->str();
    }
    case fb::LaunchValueData::Int64ListValue:
    {
        const auto* data = value.value_as_Int64ListValue();
        if(data == nullptr)
        {
            refuseMissingLaunchData(name);
        }
        return std::vector<int64_t>(data->values()->begin(), data->values()->end());
    }
    case fb::LaunchValueData::NONE:
    default:
        refuseIngestorPlan(IngestorPlanRefusal::DAMAGED,
                           "launch value '" + ingestorPlanMessageText(name)
                               + "' has unknown value type "
                               + std::to_string(static_cast<int>(value.value_type())));
    }
}

// Reads the launch values. Refuses an empty or repeated name, an unknown type and missing data.
MetadataValues readLaunchValues(const fb::DispatchData& dispatchData)
{
    MetadataValues values;
    flatbuffers::uoffset_t index = 0;
    for(const fb::LaunchValue* value : *dispatchData.values())
    {
        const std::string name = value->name()->str();
        if(name.empty())
        {
            refuseIngestorPlan(IngestorPlanRefusal::DAMAGED,
                               "launch value at index " + std::to_string(index) + " has no name");
        }
        if(values.find(name) != values.end())
        {
            refuseIngestorPlan(IngestorPlanRefusal::DAMAGED,
                               "launch value name '" + ingestorPlanMessageText(name)
                                   + "' occurs more than once");
        }
        values.emplace(name, readLaunchValueData(*value, name));
        ++index;
    }
    return values;
}

KernelSourceKind checkKernelImage(const fb::KernelImage& kernelImage)
{
    KernelSourceKind sourceKind{};
    if(!fromFlatBufferSourceKind(kernelImage.source_kind(), sourceKind))
    {
        refuseIngestorPlan(IngestorPlanRefusal::DAMAGED,
                           "kernel source kind "
                               + std::to_string(static_cast<int>(kernelImage.source_kind()))
                               + " is unset or unknown");
    }

    const std::string sha256 = kernelImage.sha256()->str();
    if(!isLowercaseSha256Hex(sha256))
    {
        refuseIngestorPlan(IngestorPlanRefusal::DAMAGED,
                           "the kernel digest '" + ingestorPlanMessageText(sha256)
                               + "' is not 64 lowercase hex characters");
    }

    const auto& codeObject = *kernelImage.code_object();
    const std::string actualSha256 = utilities::sha256Hex(codeObject.data(), codeObject.size());
    if(actualSha256 != sha256)
    {
        refuseIngestorPlan(IngestorPlanRefusal::DAMAGED,
                           "the kernel digest " + sha256
                               + " does not match the code object, which hashes to "
                               + actualSha256);
    }
    return sourceKind;
}

// Checks the structure rules that the FlatBuffers verifier does not check.
struct CheckedFields
{
    uint64_t workspaceBytes = 0;
    KernelSourceKind sourceKind{};
    MetadataValues launchValues;
};

CheckedFields checkIngestorPlanStructure(const fb::ExecutionPlan& plan)
{
    CheckedFields fields;
    const auto workspaceBytes = plan.workspace_bytes();
    if(!workspaceBytes.has_value())
    {
        refuseIngestorPlan(IngestorPlanRefusal::DAMAGED,
                           "the required field workspace_bytes is missing");
    }
    fields.workspaceBytes = workspaceBytes.value();
    fields.sourceKind = checkKernelImage(*plan.kernel_image());

    fields.launchValues = readLaunchValues(*plan.dispatch_data());
    return fields;
}

// Refuses a plan that takes runtime pass-by-value tensors.
void checkIngestorPlanCompatibility(const fb::ExecutionPlan& plan)
{
    const auto& uids = *plan.runtime_pass_by_value_uids();
    if(uids.empty())
    {
        return;
    }
    std::string listed;
    for(const int64_t uid : uids)
    {
        if(!listed.empty())
        {
            listed += ", ";
        }
        listed += std::to_string(uid);
    }
    refuseIngestorPlan(IngestorPlanRefusal::INCOMPATIBLE,
                       "the plan takes runtime pass-by-value tensors (UIDs " + listed
                           + "), which this provider does not support");
}

template <typename Image>
void readKernelImage(const fb::KernelImage& kernelImage,
                     KernelSourceKind sourceKind,
                     Image& payload)
{
    payload.sourceKind = sourceKind;
    payload.symbol = kernelImage.symbol()->str();
    payload.target = kernelImage.target()->str();
    payload.sha256 = kernelImage.sha256()->str();
    // The kernel's argument list.
    payload.recordedSignature.reserve(kernelImage.signature()->size());
    for(const fb::KernelArgument* argument : *kernelImage.signature())
    {
        KernelArgument copy;
        copy.kind = argument->kind()->str();
        copy.size = argument->size();
        copy.offset = argument->offset();
        if(argument->name() != nullptr)
        {
            copy.name = argument->name()->str();
        }
        payload.recordedSignature.push_back(std::move(copy));
    }
    const auto& codeObject = *kernelImage.code_object();
    payload.codeObject.assign(codeObject.data(), codeObject.data() + codeObject.size());
}

hipdnn_plugin_sdk::ingestor::DescriptorId readDescriptorId(const fb::Uuid& uuid)
{
    hipdnn_plugin_sdk::ingestor::DescriptorId id{};
    for(size_t index = 0; index < id.size(); ++index)
    {
        id[index] = uuid.bytes()->Get(static_cast<flatbuffers::uoffset_t>(index));
    }
    return id;
}

IngestorPlanPayload toIngestorPlanPayload(const fb::ExecutionPlan& plan, CheckedFields fields)
{
    IngestorPlanPayload payload;
    payload.kernelDescriptorId = readDescriptorId(*plan.kernel_descriptor_id());
    payload.workspaceBytes = fields.workspaceBytes;
    const auto& uids = *plan.runtime_pass_by_value_uids();
    payload.runtimePassByValueUids.assign(uids.begin(), uids.end());
    payload.dispatchSymbol = plan.dispatch_data()->dispatch_symbol()->str();
    payload.launchValues = std::move(fields.launchValues);
    readKernelImage(*plan.kernel_image(), fields.sourceKind, payload);

    payload.providerVersion = plan.provider_version()->str();
    return payload;
}

EncodedIngestorPlan finishEncoding(flatbuffers::FlatBufferBuilder& builder, IngestorPlanKind kind)
{
    if(builder.GetBufferMinAlignment() > INGESTOR_PLAN_BODY_ALIGNMENT)
    {
        throwInternal("payload alignment exceeds header alignment");
    }
    const size_t bodySize = builder.GetSize();
    if(bodySize >= MAX_BODY_SIZE)
    {
        throwInternal("payload exceeds the FlatBuffers size limit");
    }
    const uint8_t* body = builder.GetBufferPointer();
    const auto header
        = encodeIngestorPlanHeader(kind, detail::computeIngestorPlanBodyDigest(body, bodySize));
    EncodedIngestorPlan encoded;
    encoded.size = header.size() + bodySize;
    // NOLINTNEXTLINE(modernize-avoid-c-arrays)
    encoded.bytes = std::make_unique<uint8_t[]>(encoded.size);
    std::memcpy(encoded.bytes.get(), header.data(), header.size());
    std::memcpy(encoded.bytes.get() + header.size(), body, bodySize);
    return encoded;
}

} // namespace

EncodedIngestorPlan encodeIngestorPlanToBuffer(IngestorPlanPayload payload)
{
    const fb::SourceKind sourceKind = checkWriterInputs(payload);

    if(payload.codeObject.size() >= MAX_BODY_SIZE)
    {
        refuseIngestorPlan(IngestorPlanRefusal::INCOMPATIBLE,
                           "the code object holds " + std::to_string(payload.codeObject.size())
                               + " bytes, and the payload format holds less than "
                               + std::to_string(MAX_BODY_SIZE));
    }

    flatbuffers::FlatBufferBuilder builder(payload.codeObject.size() + BUILDER_HEADROOM);

    const auto kernelImage = writeKernelImage(builder, payload, sourceKind);
    // The builder holds the code bytes now. Free the payload copy to lower the peak memory.
    std::vector<uint8_t>().swap(payload.codeObject);

    const auto dispatchData
        = writeDispatchData(builder, payload.dispatchSymbol, payload.launchValues);

    const auto uids = builder.CreateVector(payload.runtimePassByValueUids);

    const auto providerVersion = builder.CreateString(payload.providerVersion);

    const fb::Uuid kernelDescriptorId{
        flatbuffers::span<const uint8_t, KERNEL_DESCRIPTOR_ID_SIZE>(payload.kernelDescriptorId)};

    fb::ExecutionPlanBuilder plan(builder);
    plan.add_kernel_descriptor_id(&kernelDescriptorId);
    plan.add_workspace_bytes(payload.workspaceBytes);
    plan.add_runtime_pass_by_value_uids(uids);
    plan.add_dispatch_data(dispatchData);
    plan.add_kernel_image(kernelImage);
    plan.add_provider_version(providerVersion);
    fb::FinishExecutionPlanBuffer(builder, plan.Finish());

    return finishEncoding(builder, IngestorPlanKind::SINGLE_KERNEL_PLAN);
}

std::vector<uint8_t> encodeIngestorPlan(const IngestorPlanPayload& payload)
{
    const EncodedIngestorPlan encoded = encodeIngestorPlanToBuffer(payload);
    return {encoded.bytes.get(), encoded.bytes.get() + encoded.size};
}

std::string ingestorPlanMessageText(const std::string& text)
{
    if(text.size() <= MESSAGE_TEXT_LIMIT)
    {
        return text;
    }
    return text.substr(0, MESSAGE_TEXT_LIMIT) + "... (" + std::to_string(text.size())
           + " characters)";
}

IngestorPlanPayload decodeIngestorPlan(const uint8_t* data, size_t size)
{
    const IngestorPlanHeader header = decodeIngestorPlanHeader(data, size);
    if(header.kind != IngestorPlanKind::SINGLE_KERNEL_PLAN)
    {
        refuseIngestorPlan(IngestorPlanRefusal::INCOMPATIBLE, "expected a single-kernel plan");
    }
    const uint8_t* body = data + header.headerSize;
    const size_t bodySize = size - header.headerSize;

    detail::checkIngestorPlanBodySize(bodySize);
    detail::checkIngestorPlanBodyDigest(body, bodySize, header.bodyDigest);

    std::vector<detail::IngestorPlanAlignedBlock> storage;
    const uint8_t* alignedBody = detail::alignedIngestorPlanBody(body, bodySize, storage);
    const fb::ExecutionPlan& plan = *verifyIngestorPlanBody(alignedBody, bodySize);

    CheckedFields fields = checkIngestorPlanStructure(plan);
    checkIngestorPlanCompatibility(plan);
    return toIngestorPlanPayload(plan, std::move(fields));
}

EncodedIngestorPlan encodeSlotProgram(SlotProgramPayload payload)
{
    size_t bytes = 0;
    const auto add = [&](size_t count) {
        if(count >= MAX_BODY_SIZE - bytes)
        {
            refuseIngestorPlan(IngestorPlanRefusal::INCOMPATIBLE,
                               "slot program exceeds the FlatBuffers size limit");
        }
        bytes += count;
    };
    add(payload.graph.size());
    for(const auto& stage : payload.stages)
    {
        add(BUILDER_HEADROOM);
        for(const auto& launch : stage.launches)
        {
            add(launch.second.codeObject.size());
        }
    }

    flatbuffers::FlatBufferBuilder builder(bytes);
    std::vector<flatbuffers::Offset<fb::SlotStage>> stages;
    stages.reserve(payload.stages.size());
    for(auto& stage : payload.stages)
    {
        std::vector<flatbuffers::Offset<fb::SlotLaunch>> launches;
        launches.reserve(stage.launches.size());
        for(auto& [name, image] : stage.launches)
        {
            fb::SourceKind kind = fb::SourceKind::UNSET;
            if(!toFlatBufferSourceKind(image.sourceKind, kind))
            {
                throwInternal("unknown slot launch source kind");
            }
            const auto object = writeKernelImage(builder, image, kind);
            std::vector<uint8_t>().swap(image.codeObject);
            const auto launchName = builder.CreateString(name);
            launches.push_back(fb::CreateSlotLaunch(builder, launchName, object));
        }
        const auto stageName = builder.CreateString(stage.name);
        const auto dispatch
            = writeDispatchData(builder, stage.dispatch.dispatchSymbol, stage.dispatch.values);
        const auto objects = builder.CreateVector(launches);
        const fb::Uuid kernelId{
            flatbuffers::span<const uint8_t, KERNEL_DESCRIPTOR_ID_SIZE>(stage.kernelId)};
        stages.push_back(fb::CreateSlotStage(
            builder, stageName, &kernelId, dispatch, stage.scratchBytes, objects));
    }
    builder.ForceVectorAlignment(
        payload.graph.size(), sizeof(uint8_t), INGESTOR_PLAN_BODY_ALIGNMENT);
    const auto graph = builder.CreateVector(payload.graph);
    const auto stageVector = builder.CreateVector(stages);
    const auto version = builder.CreateString(payload.providerVersion);
    const auto plan = fb::CreateSlotProgram(
        builder, graph, payload.alignedSharedBytes, payload.workspaceBytes, stageVector, version);
    builder.Finish(plan, SLOT_PROGRAM_IDENTIFIER);
    return finishEncoding(builder, IngestorPlanKind::SLOT_PROGRAM);
}

SlotProgramPayload decodeSlotProgram(const uint8_t* data, size_t size)
{
    const auto header = decodeIngestorPlanHeader(data, size);
    if(header.kind != IngestorPlanKind::SLOT_PROGRAM)
    {
        refuseIngestorPlan(IngestorPlanRefusal::INCOMPATIBLE, "expected a slot program");
    }
    const auto* body = data + header.headerSize;
    const size_t bodySize = size - header.headerSize;
    detail::checkIngestorPlanBodySize(bodySize);
    detail::checkIngestorPlanBodyDigest(body, bodySize, header.bodyDigest);
    std::vector<detail::IngestorPlanAlignedBlock> storage;
    const auto* aligned = detail::alignedIngestorPlanBody(body, bodySize, storage);
    flatbuffers::Verifier verifier(aligned, bodySize);
    if(!verifier.VerifyBuffer<fb::SlotProgram>(SLOT_PROGRAM_IDENTIFIER))
    {
        refuseIngestorPlan(IngestorPlanRefusal::DAMAGED, "invalid HKSL FlatBuffer");
    }
    const auto& plan = *flatbuffers::GetRoot<fb::SlotProgram>(aligned);
    const auto shared = plan.aligned_shared_bytes();
    const auto total = plan.workspace_bytes();
    if(!shared || !total || *shared > *total || *total > std::numeric_limits<size_t>::max()
       || plan.graph()->size() == 0 || plan.stages()->size() == 0)
    {
        refuseIngestorPlan(IngestorPlanRefusal::DAMAGED,
                           "invalid slot program workspace, graph or stages");
    }
    SlotProgramPayload payload;
    payload.alignedSharedBytes = *shared;
    payload.workspaceBytes = *total;
    payload.graph.assign(plan.graph()->begin(), plan.graph()->end());
    // Like ExecutionPlan's provider version, this is diagnostic metadata. The
    // header format and the restored dispatch contract determine compatibility.
    payload.providerVersion = plan.provider_version()->str();
    payload.stages.reserve(plan.stages()->size());
    std::set<std::string> names;
    for(const auto* stage : *plan.stages())
    {
        SlotStagePayload saved;
        saved.name = stage->name()->str();
        const auto scratch = stage->scratch_bytes();
        if(!scratch || *scratch > *total - *shared || saved.name.empty()
           || !names.insert(saved.name).second || stage->launches()->size() == 0)
        {
            refuseIngestorPlan(IngestorPlanRefusal::DAMAGED,
                               "invalid slot name, scratch or launch count");
        }
        saved.kernelId = readDescriptorId(*stage->kernel_descriptor_id());
        saved.scratchBytes = *scratch;
        saved.dispatch.dispatchSymbol = stage->dispatch_data()->dispatch_symbol()->str();
        saved.dispatch.values = readLaunchValues(*stage->dispatch_data());
        std::set<std::string> launchNames;
        for(const auto* launch : *stage->launches())
        {
            auto name = launch->name()->str();
            if(!launchNames.insert(name).second)
            {
                refuseIngestorPlan(IngestorPlanRefusal::DAMAGED, "duplicate slot launch name");
            }
            SavedKernelCode object;
            object.kernelId = saved.kernelId;
            readKernelImage(*launch->image(), checkKernelImage(*launch->image()), object);
            saved.launches.emplace_back(std::move(name), std::move(object));
        }
        payload.stages.push_back(std::move(saved));
    }
    return payload;
}

namespace detail
{

IngestorPlanDigest computeIngestorPlanBodyDigest(const uint8_t* body, size_t bodySize)
{
    return ingestorPlanDigestFromHex(utilities::sha256Hex(body, bodySize));
}

void checkIngestorPlanBodySize(size_t bodySize)
{
    if(bodySize < MIN_BODY_SIZE || bodySize >= MAX_BODY_SIZE)
    {
        refuseIngestorPlan(IngestorPlanRefusal::DAMAGED,
                           "body size " + std::to_string(bodySize)
                               + " is outside the FlatBuffers limits: at least "
                               + std::to_string(MIN_BODY_SIZE) + " and less than "
                               + std::to_string(MAX_BODY_SIZE));
    }
}

void checkIngestorPlanBodyDigest(const uint8_t* body,
                                 size_t bodySize,
                                 const IngestorPlanDigest& headerDigest)
{
    // The header stores the raw digest, and sha256Hex returns hex text. Compare them as hex.
    const std::string expected = ingestorPlanDigestToHex(headerDigest);
    const std::string actual = utilities::sha256Hex(body, bodySize);
    if(actual != expected)
    {
        refuseIngestorPlan(IngestorPlanRefusal::DAMAGED,
                           "body digest mismatch: the header records " + expected
                               + ", and the body hashes to " + actual);
    }
}

const uint8_t* alignedIngestorPlanBody(const uint8_t* body,
                                       size_t bodySize,
                                       std::vector<IngestorPlanAlignedBlock>& storage)
{
    if(reinterpret_cast<std::uintptr_t>(body) % INGESTOR_PLAN_BODY_ALIGNMENT == 0)
    {
        return body;
    }
    storage.assign((bodySize + INGESTOR_PLAN_BODY_ALIGNMENT - 1) / INGESTOR_PLAN_BODY_ALIGNMENT,
                   IngestorPlanAlignedBlock{});
    std::memcpy(storage.data(), body, bodySize);
    return reinterpret_cast<const uint8_t*>(storage.data());
}

} // namespace detail

} // namespace hip_kernel_provider::kernel_ingestor_engine::serialization

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
