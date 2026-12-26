// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// Built only into a binary that defines HIPDNN_UHD_ENABLE_ONNX and links ONNX Runtime
// (HIPDNN_ENABLE_UHD_ONNX=ON); the header-only SDK never pulls the runtime in by itself.
#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_UHD_ENABLE_ONNX)

#include "IUhdAdapter.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <hipdnn_data_sdk/logging/Logger.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/heuristics/uhd/Sha256.hpp>
#include <limits>
#include <memory>
#include <onnxruntime_cxx_api.h>
#include <string>
#include <vector>

namespace hipdnn_plugin_sdk::uhd
{

/// @brief A model in ONNX format run by ONNX Runtime on the CPU (UHD adapter `onnx`,
/// RFC 0019 §7).
///
/// The graph takes one tensor of shape [N, F] (float or double; N symbolic, F fixed) and
/// returns one tensor of shape [N, 1]: one raw score per feature row, in the space the UHD's
/// `score.transform` inverts. Exporters that only write float run in float; the rows are
/// narrowed before the run and the scores widened after it.
///
/// What the other data adapters carry in their artifact header, the model carries in its
/// `metadata_props` (keys below). A model without `hipdnn.uhd.format` = "1" is refused, so a
/// model exported for some other purpose cannot rank kernels by accident.
///
/// One session per adapter, built from the artifact's bytes, single threaded and without
/// spinning so a ranking call never wakes a thread pool. ONNX Runtime allows concurrent Run()
/// calls on one session, so concurrent score() calls are safe. Every ONNX Runtime error is
/// caught: a model that fails to load yields nullptr, and a run that fails declines every
/// row (NaN) instead of throwing into selection.
///
/// Fork hazard: the first adapter that loads starts an ONNX Runtime thread in the process,
/// and the runtime keeps it for the life of the process. A child made by fork() without
/// exec has only the calling thread, and if it then calls exit() it can hang in the
/// runtime's exit handlers. A caller that forks after an onnx adapter has loaded must exec
/// in the child or leave it with _exit(). GoogleTest death tests must use the "threadsafe"
/// style, which re-executes the binary instead of forking it.
///
/// Model files are trusted input. The size bound, the digest and the contract checks refuse
/// a wrong model, but ONNX Runtime runs the graph with no time limit or memory cap here.
class OnnxAdapter : public IUhdAdapter
{
public:
    /// The `features_hash` the model was trained against (RFC 0019 §6.3).
    static constexpr const char* FEATURES_HASH_KEY = "hipdnn.uhd.features_hash";
    /// The metric the model predicts; must equal the UHD's `score.metric`.
    static constexpr const char* METRIC_KEY = "hipdnn.uhd.metric";
    /// Comma-separated architectures the model was trained on; absent or empty means any.
    static constexpr const char* TRAINED_ARCHS_KEY = "hipdnn.uhd.trained_archs";
    /// The version of this contract; only FORMAT_VERSION is accepted.
    static constexpr const char* FORMAT_KEY = "hipdnn.uhd.format";
    static constexpr const char* FORMAT_VERSION = "1";

    /// Load a model from an ONNX file.
    /// @param expectedFeaturesHash The UHD's `features_hash`; the model's must equal it.
    ///        Empty skips the check.
    /// @param expectedMetric The UHD's `score.metric`; the model's must equal it. Empty skips
    ///        the check.
    /// @param expectedModelHash Artifact SHA-256 hex; empty skips the check.
    /// @returns nullptr if loading or validation fails, with the reason logged.
    static std::unique_ptr<OnnxAdapter> load(const std::string& modelPath,
                                             const std::string& expectedFeaturesHash,
                                             const std::string& expectedMetric,
                                             const std::string& expectedModelHash = "");

    /// Load from an in-memory buffer; the session keeps what it needs, so the buffer may be
    /// freed afterwards. Parameters as for load().
    /// @returns nullptr if validation fails, with the reason logged.
    static std::unique_ptr<OnnxAdapter> loadFromBuffer(const uint8_t* buffer,
                                                       size_t size,
                                                       const std::string& expectedFeaturesHash,
                                                       const std::string& expectedMetric,
                                                       const std::string& expectedModelHash = "");

    ~OnnxAdapter() override = default;

    OnnxAdapter(const OnnxAdapter&) = delete;
    OnnxAdapter& operator=(const OnnxAdapter&) = delete;

    /// @returns The model's raw score, or NaN (declined) if @p features does not have the
    /// model's width or the run fails.
    double score(const std::vector<double>& features) const override;

    /// Scores every row in one run. A width mismatch or a failed run declines every row.
    BatchScores scoreBatch(const FeatureRows& rows) const override;

    size_t expectedFeatureCount() const override
    {
        return _numFeatures;
    }

    const std::string& getFeaturesHash() const override
    {
        return _featuresHash;
    }

    bool isTrainedForArch(const std::string& arch) const override;

private:
    static constexpr size_t MAX_FEATURES = 4096;
    static constexpr size_t MAX_ARTIFACT_BYTES = size_t{64} * 1024 * 1024;

    OnnxAdapter() = default;

    /// The process-wide ONNX Runtime environment, created on first use.
    static Ort::Env& environment();

    /// Builds the session and checks the graph's signature and metadata.
    /// @returns Why the model is unusable, or empty with @p adapter filled.
    /// @throws Ort::Exception from ONNX Runtime; the caller catches it.
    static std::string build(const uint8_t* buffer, size_t size, OnnxAdapter& adapter);

    std::unique_ptr<Ort::Session> _session;
    Ort::MemoryInfo _memory{nullptr};
    std::string _inputName;
    std::string _outputName;
    bool _inputIsFloat = false;
    bool _outputIsFloat = false;

    size_t _numFeatures = 0;
    std::string _featuresHash;
    std::string _metric;
    std::vector<std::string> _trainingArches;
};

namespace onnx_detail
{

/// The model's value for @p key, and whether it has one.
inline bool metadata(const Ort::ModelMetadata& metadata, const char* key, std::string& value)
{
    const Ort::AllocatorWithDefaultOptions allocator;
    const auto text = metadata.LookupCustomMetadataMapAllocated(key, allocator);
    if(text == nullptr)
    {
        return false;
    }
    value = text.get();
    return true;
}

/// @p text split at commas, each entry trimmed of spaces and tabs; empty entries dropped.
inline std::vector<std::string> splitList(const std::string& text)
{
    std::vector<std::string> entries;
    size_t first = 0;
    while(first <= text.size())
    {
        const size_t comma = std::min(text.find(',', first), text.size());
        const size_t begin = text.find_first_not_of(" \t", first);
        if(begin != std::string::npos && begin < comma)
        {
            const size_t end = text.find_last_not_of(" \t", comma - 1);
            entries.push_back(text.substr(begin, end - begin + 1));
        }
        first = comma + 1;
    }
    return entries;
}

/// Whether @p type is a float or double tensor of rank 2; @p isFloat says which.
inline bool rank2RealTensor(const Ort::TypeInfo& type, std::vector<int64_t>& shape, bool& isFloat)
{
    if(type.GetONNXType() != ONNX_TYPE_TENSOR)
    {
        return false;
    }
    const auto tensor = type.GetTensorTypeAndShapeInfo();
    const auto element = tensor.GetElementType();
    if(element != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
       && element != ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE)
    {
        return false;
    }
    isFloat = element == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    shape = tensor.GetShape();
    return shape.size() == 2;
}

} // namespace onnx_detail

inline std::unique_ptr<OnnxAdapter> OnnxAdapter::load(const std::string& modelPath,
                                                      const std::string& expectedFeaturesHash,
                                                      const std::string& expectedMetric,
                                                      const std::string& expectedModelHash)
{
    // Check regular-file status before opening so a FIFO or non-regular path does not block on
    // open(), and a directory is refused by name rather than by tellg() size.
    std::error_code statusError;
    if(!std::filesystem::is_regular_file(modelPath, statusError))
    {
        if(statusError)
        {
            HIPDNN_SDK_LOG_ERROR("OnnxAdapter: cannot stat '" << modelPath
                                                              << "': " << statusError.message());
        }
        else
        {
            HIPDNN_SDK_LOG_ERROR("OnnxAdapter: '" << modelPath << "' is not a regular file");
        }
        return nullptr;
    }

    std::ifstream file(modelPath, std::ios::binary | std::ios::ate);
    if(!file)
    {
        HIPDNN_SDK_LOG_ERROR("OnnxAdapter: cannot open '" << modelPath << "'");
        return nullptr;
    }

    const auto size = file.tellg();
    if(size <= 0)
    {
        HIPDNN_SDK_LOG_ERROR("OnnxAdapter: '" << modelPath << "' is empty");
        return nullptr;
    }
    if(static_cast<size_t>(size) > MAX_ARTIFACT_BYTES)
    {
        HIPDNN_SDK_LOG_ERROR("OnnxAdapter: '" << modelPath << "' is larger than the limit of "
                                              << MAX_ARTIFACT_BYTES << " bytes");
        return nullptr;
    }

    std::vector<uint8_t> buffer(static_cast<size_t>(size));
    file.seekg(0);
    if(!file.read(reinterpret_cast<char*>(buffer.data()), size))
    {
        HIPDNN_SDK_LOG_ERROR("OnnxAdapter: cannot read '" << modelPath << "'");
        return nullptr;
    }

    return loadFromBuffer(
        buffer.data(), buffer.size(), expectedFeaturesHash, expectedMetric, expectedModelHash);
}

inline std::unique_ptr<OnnxAdapter>
    OnnxAdapter::loadFromBuffer(const uint8_t* buffer,
                                size_t size,
                                const std::string& expectedFeaturesHash,
                                const std::string& expectedMetric,
                                const std::string& expectedModelHash)
{
    if(buffer == nullptr || size == 0)
    {
        HIPDNN_SDK_LOG_ERROR("OnnxAdapter: the model buffer is null or empty");
        return nullptr;
    }
    if(size > MAX_ARTIFACT_BYTES)
    {
        HIPDNN_SDK_LOG_ERROR("OnnxAdapter: the model buffer of "
                             << size << " bytes is larger than the limit of " << MAX_ARTIFACT_BYTES
                             << " bytes");
        return nullptr;
    }

    // RFC 0019 §9.2: the digest identifies the model to persistent caches, so mismatched
    // bytes must not be scored under it.
    if(!expectedModelHash.empty())
    {
        const std::string actualHash = sha256(buffer, size);
        if(actualHash != expectedModelHash)
        {
            HIPDNN_SDK_LOG_ERROR(
                "OnnxAdapter: model hash mismatch - expected='"
                << expectedModelHash << "' actual='" << actualHash
                << "'; the model is not used -- an engine estimate is reported as 0");
            return nullptr;
        }
    }

    std::unique_ptr<OnnxAdapter> adapter(new OnnxAdapter());
    std::string reason;
    try
    {
        reason = build(buffer, size, *adapter);
    }
    catch(const std::exception& error)
    {
        reason = std::string("ONNX Runtime cannot load the model: ") + error.what();
    }
    catch(...)
    {
        reason = "ONNX Runtime cannot load the model";
    }
    if(reason.empty() && !expectedMetric.empty() && adapter->_metric != expectedMetric)
    {
        reason = "the model predicts '" + adapter->_metric + "' but the UHD scores '"
                 + expectedMetric + "'";
    }
    if(!reason.empty())
    {
        HIPDNN_SDK_LOG_ERROR("OnnxAdapter: " << reason
                                             << "; the model is not used -- an engine "
                                                "estimate is reported as 0");
        return nullptr;
    }

    // RFC 0019 §6.3 check 3, worded like the other adapters so one log search finds them all.
    // A model without the key reports an empty hash, which only an empty expectation accepts.
    if(!expectedFeaturesHash.empty() && adapter->_featuresHash != expectedFeaturesHash)
    {
        HIPDNN_SDK_LOG_ERROR("OnnxAdapter: features hash mismatch - expected='"
                             << expectedFeaturesHash << "' actual='" << adapter->_featuresHash
                             << "'; the model is not used -- an engine estimate is reported "
                                "as 0");
        return nullptr;
    }
    return adapter;
}

inline Ort::Env& OnnxAdapter::environment()
{
    // Never destroyed: cached adapters may outlive any static destructor that would run
    // before theirs, and a session must not outlive its environment.
    static auto* s_environment = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "hipdnn_uhd");
    return *s_environment;
}

inline std::string OnnxAdapter::build(const uint8_t* buffer, size_t size, OnnxAdapter& adapter)
{
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    options.SetInterOpNumThreads(1);
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options.AddConfigEntry("session.intra_op.allow_spinning", "0");
    options.AddConfigEntry("session.inter_op.allow_spinning", "0");
    adapter._session = std::make_unique<Ort::Session>(environment(), buffer, size, options);
    const Ort::Session& session = *adapter._session;

    const Ort::ModelMetadata metadata = session.GetModelMetadata();
    std::string format;
    if(!onnx_detail::metadata(metadata, FORMAT_KEY, format) || format != FORMAT_VERSION)
    {
        return std::string("the model does not declare metadata ") + FORMAT_KEY + " = \""
               + FORMAT_VERSION + "\"";
    }
    onnx_detail::metadata(metadata, FEATURES_HASH_KEY, adapter._featuresHash);
    onnx_detail::metadata(metadata, METRIC_KEY, adapter._metric);
    std::string archs;
    if(onnx_detail::metadata(metadata, TRAINED_ARCHS_KEY, archs))
    {
        adapter._trainingArches = onnx_detail::splitList(archs);
    }

    if(session.GetInputCount() != 1 || session.GetOutputCount() != 1)
    {
        return "the graph must have exactly one input and one output";
    }

    std::vector<int64_t> shape;
    if(!onnx_detail::rank2RealTensor(session.GetInputTypeInfo(0), shape, adapter._inputIsFloat)
       || shape[0] >= 0 || shape[1] <= 0 || static_cast<size_t>(shape[1]) > MAX_FEATURES)
    {
        return "the input must be a float or double tensor of shape [N, F], N symbolic and F "
               "between 1 and "
               + std::to_string(MAX_FEATURES);
    }
    adapter._numFeatures = static_cast<size_t>(shape[1]);

    if(!onnx_detail::rank2RealTensor(session.GetOutputTypeInfo(0), shape, adapter._outputIsFloat)
       || shape[0] >= 0 || shape[1] != 1)
    {
        return "the output must be a float or double tensor of shape [N, 1], N symbolic";
    }

    const Ort::AllocatorWithDefaultOptions allocator;
    adapter._inputName = session.GetInputNameAllocated(0, allocator).get();
    adapter._outputName = session.GetOutputNameAllocated(0, allocator).get();
    adapter._memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    return {};
}

inline double OnnxAdapter::score(const std::vector<double>& features) const
{
    const FeatureRows row{features.data(), 1, features.size()};
    return scoreBatch(row).raw.front();
}

inline BatchScores OnnxAdapter::scoreBatch(const FeatureRows& rows) const
{
    BatchScores results;
    results.raw.assign(rows.count, std::numeric_limits<double>::quiet_NaN());
    if(rows.count == 0 || rows.width != _numFeatures || rows.data == nullptr)
    {
        return results;
    }

    try
    {
        const std::array<int64_t, 2> shape{static_cast<int64_t>(rows.count),
                                           static_cast<int64_t>(rows.width)};
        const size_t values = rows.count * rows.width;
        std::vector<float> narrowed;
        Ort::Value input{nullptr};
        if(_inputIsFloat)
        {
            narrowed.reserve(values);
            for(size_t i = 0; i < values; ++i)
            {
                narrowed.push_back(static_cast<float>(rows.data[i]));
            }
            input = Ort::Value::CreateTensor<float>(
                _memory, narrowed.data(), values, shape.data(), shape.size());
        }
        else
        {
            // ONNX Runtime does not write to an input tensor; its API takes a mutable pointer.
            input = Ort::Value::CreateTensor<double>(
                _memory, const_cast<double*>(rows.data), values, shape.data(), shape.size());
        }

        const char* inputName = _inputName.c_str();
        const char* outputName = _outputName.c_str();
        auto outputs
            = _session->Run(Ort::RunOptions{nullptr}, &inputName, &input, 1, &outputName, 1);
        if(outputs.size() != 1
           || outputs.front().GetTensorTypeAndShapeInfo().GetElementCount() != rows.count)
        {
            HIPDNN_SDK_LOG_ERROR("OnnxAdapter: the model returned a score count other than its "
                                 << rows.count << " rows; every row is declined");
            return results;
        }
        for(size_t i = 0; i < rows.count; ++i)
        {
            results.raw[i] = _outputIsFloat
                                 ? static_cast<double>(outputs.front().GetTensorData<float>()[i])
                                 : outputs.front().GetTensorData<double>()[i];
        }
    }
    catch(const std::exception& error)
    {
        HIPDNN_SDK_LOG_ERROR("OnnxAdapter: the run failed (" << error.what()
                                                             << "); every row is declined");
        results.raw.assign(rows.count, std::numeric_limits<double>::quiet_NaN());
    }
    return results;
}

inline bool OnnxAdapter::isTrainedForArch(const std::string& arch) const
{
    if(_trainingArches.empty())
    {
        return true;
    }

    const auto target = stripArchFeatures(arch);
    return std::find(_trainingArches.begin(), _trainingArches.end(), target)
           != _trainingArches.end();
}

} // namespace hipdnn_plugin_sdk::uhd

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_UHD_ENABLE_ONNX
