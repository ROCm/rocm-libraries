// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <gtest/gtest.h>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/RaggedTensor.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_test_sdk/utilities/FileUtilities.hpp>
#include <hipdnn_test_sdk/utilities/LoadGraphAndTensors.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/detail/ScopedExecute.hpp>
#include <hipdnn_test_sdk/utilities/detail/TensorFileUtils.hpp>

using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_test_sdk::detail;

namespace hipdnn_test_sdk::utilities
{

TEST(TestFillTensorFromFile, InvalidPath)
{
    Tensor<float> tensor({1});
    const std::filesystem::path filepath = "./ea0w399059.txt";
    EXPECT_FALSE(std::filesystem::exists(filepath));
    EXPECT_THROW(fillTensorFromFile(tensor, filepath), std::runtime_error);
}

TEST(TestFillTensorFromFile, PathToDirectory)
{
    Tensor<float> tensor({1});
    const ScopedDirectory dir("oijaweorij33");
    EXPECT_THROW(fillTensorFromFile(tensor, dir.path()), std::runtime_error);
}

namespace
{
template <class T>
void writeVectorToFile(const std::filesystem::path& filename, const std::vector<T>& values)
{
    std::ofstream f(filename, std::ios_base::binary);
    ASSERT_TRUE(f.good());

    f.write(reinterpret_cast<const char*>(values.data()),
            static_cast<std::streamsize>(values.size() * sizeof(T)));
}
} // namespace

TEST(TestFillTensorFromFile, Valid)
{
    const std::filesystem::path filename = "SimpleTensor0123.bin";
    const ScopedExecute fileDeleter([filename]() { std::filesystem::remove(filename); });

    std::vector<int> values{0, 1, 2, 3};
    writeVectorToFile(filename, values);

    Tensor<int> tensor({static_cast<int64_t>(values.size())});
    ASSERT_NO_THROW(fillTensorFromFile(tensor, filename));

    ASSERT_EQ(tensor.memory().count(), values.size());

    for(size_t i = 0; i < values.size(); i++)
    {
        EXPECT_EQ(values[i], tensor.memory().hostData()[i]);
    }
}

TEST(TestFillTensorFromFile, SizeMismatchSmaller)
{
    const std::filesystem::path filename = "SizeMismatchSmallerTensor.bin";
    const ScopedExecute fileDeleter([filename]() { std::filesystem::remove(filename); });

    // Write 3 ints to file but create a tensor expecting 4
    const std::vector<int> values{0, 1, 2};
    writeVectorToFile(filename, values);

    Tensor<int> tensor({4});
    EXPECT_THROW(fillTensorFromFile(tensor, filename), std::runtime_error);
}

TEST(TestFillTensorFromFile, SizeMismatchLarger)
{
    const std::filesystem::path filename = "SizeMismatchLargerTensor.bin";
    const ScopedExecute fileDeleter([filename]() { std::filesystem::remove(filename); });

    // Write 5 ints to file but create a tensor expecting 4
    const std::vector<int> values{0, 1, 2, 3, 4};
    writeVectorToFile(filename, values);

    Tensor<int> tensor({4});
    EXPECT_THROW(fillTensorFromFile(tensor, filename), std::runtime_error);
}

TEST(TestFillTensorFromFile, NonPackedTensor)
{
    const std::filesystem::path filename = "NonPackedTensor.bin";
    const ScopedExecute fileDeleter([filename]() { std::filesystem::remove(filename); });

    // dims={2,3}, strides={4,1} -> elementCount=6, elementSpace=7
    // File must have exactly 7 ints (elementSpace * elementSize)
    const std::vector<int> values{0, 1, 2, 0, 3, 4, 5};
    writeVectorToFile(filename, values);

    Tensor<int> tensor({2, 3}, {4, 1});
    ASSERT_NO_THROW(fillTensorFromFile(tensor, filename));

    // Verify the raw buffer matches what was written
    const int* data = tensor.memory().hostData();
    ASSERT_NE(data, nullptr);
    for(size_t i = 0; i < values.size(); i++)
    {
        EXPECT_EQ(data[i], values[i]) << "Mismatch at buffer index " << i;
    }
}

// --- Tests for scanBundleJsonFiles ---

namespace
{
void touchFile(const std::filesystem::path& p)
{
    const std::ofstream f(p);
    ASSERT_TRUE(f.good()) << "Failed to create " << p;
}
} // namespace

TEST(TestScanBundleJsonFiles, NonexistentDirectory)
{
    const auto results = scanBundleJsonFiles("/tmp/nonexistent_dir_xyzzy_42");
    EXPECT_TRUE(results.empty());
}

TEST(TestScanBundleJsonFiles, EmptyDirectory)
{
    const ScopedDirectory dir = claimScratchDirectory("scan_empty");

    const auto results = scanBundleJsonFiles(dir.path());
    EXPECT_TRUE(results.empty());
}

TEST(TestScanBundleJsonFiles, DiscoversJsonRecursively)
{
    const ScopedDirectory dir = claimScratchDirectory("scan_recursive");
    const auto nested = dir.path() / "sub1" / "sub2";
    std::filesystem::create_directories(nested);

    touchFile(dir.path() / "top.json");
    touchFile(nested / "deep.json");
    touchFile(nested / "data.bin"); // non-json, excluded

    const auto results = scanBundleJsonFiles(dir.path());
    ASSERT_EQ(results.size(), 2u);

    std::vector<std::string> filenames;
    filenames.reserve(results.size());
    for(const auto& p : results)
    {
        filenames.push_back(p.filename().string());
    }
    EXPECT_NE(std::find(filenames.begin(), filenames.end(), "top.json"), filenames.end());
    EXPECT_NE(std::find(filenames.begin(), filenames.end(), "deep.json"), filenames.end());
}

TEST(TestScanBundleJsonFiles, ExcludesMetaJson)
{
    const ScopedDirectory dir = claimScratchDirectory("scan_meta");

    touchFile(dir.path() / "bundle.json");
    touchFile(dir.path() / "meta.json");
    touchFile(dir.path() / "bundle.meta.json"); // compound .meta.json extension

    auto results = scanBundleJsonFiles(dir.path());
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].filename(), "bundle.json");
}

TEST(TestScanBundleJsonFiles, ReturnsSortedPaths)
{
    const ScopedDirectory dir = claimScratchDirectory("scan_sorted");
    const auto subC = dir.path() / "c_dir";
    const auto subA = dir.path() / "a_dir";
    std::filesystem::create_directory(subC);
    std::filesystem::create_directory(subA);

    touchFile(subC / "zebra.json");
    touchFile(subA / "alpha.json");
    touchFile(dir.path() / "middle.json");

    auto results = scanBundleJsonFiles(dir.path());
    ASSERT_EQ(results.size(), 3u);
    EXPECT_TRUE(std::is_sorted(results.begin(), results.end()));
}

#ifndef HIPDNN_FLATBUFFERS_SDK_SKIP_JSON_LIB

TEST(TestLoadGraphAndTensors, Valid)
{
    SKIP_IF_NO_DEVICES();

    const auto bundleRoot = getCurrentExecutableDirectory() / "../lib/integration-test-bundles";
    if(!std::filesystem::exists(bundleRoot))
    {
        GTEST_SKIP() << "Integration test bundles are not installed (standalone hipDNN build)";
    }

    const auto filepath = bundleRoot / "quick/BatchnormFwdInference/nchw/fp32/Small/Small.json";
    ASSERT_TRUE(std::filesystem::exists(filepath)) << filepath.string();

    auto basePath = filepath;
    basePath.replace_extension();
    if(!std::filesystem::exists(basePath.string() + ".tensor0.bin"))
    {
        GTEST_SKIP() << "DVC data not pulled";
    }

    auto res = loadGraphAndTensors(filepath);

    EXPECT_EQ(res.graph().compute_data_type(), DataType::FLOAT);
    EXPECT_EQ(res.graph().io_data_type(), DataType::FLOAT);
    EXPECT_EQ(res.graph().intermediate_data_type(), DataType::FLOAT);
    EXPECT_EQ(res.graph().nodes()->size(), 1);
    EXPECT_EQ(res.graph().tensors()->size(), 6);

    std::unordered_map<int64_t, std::vector<int64_t>> expectedAttributes;
    expectedAttributes[0] = {2, 3, 4, 5}; // x
    expectedAttributes[1] = {1, 3, 1, 1}; // mean
    expectedAttributes[2] = {1, 3, 1, 1}; // inv_variance
    expectedAttributes[3] = {1, 3, 1, 1}; // scale
    expectedAttributes[4] = {1, 3, 1, 1}; // bias
    expectedAttributes[5] = {2, 3, 4, 5}; // y

    for(const auto& [uid, tensorPtr] : res.tensorMap)
    {
        EXPECT_EQ(expectedAttributes[uid], tensorPtr->dims());
    }

    const auto deviceBuffers = res.deviceBuffers();
    EXPECT_EQ(deviceBuffers.size(), res.tensorMap.size());
    for(const auto db : deviceBuffers)
    {
        const auto& tensorPtr = res.tensorMap.at(db.uid);
        EXPECT_EQ(tensorPtr->rawDeviceData(), db.ptr);
    }
}

TEST(TestLoadGraphAndTensors, ExtractAndClearOutputTensorData)
{
    const auto bundleRoot = getCurrentExecutableDirectory() / "../lib/integration-test-bundles";
    if(!std::filesystem::exists(bundleRoot))
    {
        GTEST_SKIP() << "Integration test bundles are not installed (standalone hipDNN build)";
    }

    const auto filepath = bundleRoot / "quick/BatchnormFwdInference/nchw/fp32/Small/Small.json";
    ASSERT_TRUE(std::filesystem::exists(filepath)) << filepath.string();

    auto basePath = filepath;
    basePath.replace_extension();
    if(!std::filesystem::exists(basePath.string() + ".tensor0.bin"))
    {
        GTEST_SKIP() << "DVC data not pulled";
    }

    auto res = loadGraphAndTensors(filepath);

    std::unordered_map<int64_t, std::shared_ptr<ITensor>> savedTensorOutputs;

    // Save tensor data
    for(const auto id : res.outputTensorUids)
    {
        const auto& tensor = res.tensorMap.at(id);
        const size_t bytesInTensor = tensor->elementSpace() * tensor->elementSize();
        const auto& savedTensor = savedTensorOutputs[id]
            = std::shared_ptr<ITensor>(new Tensor<float>(tensor->dims(), tensor->strides()));
        savedTensor->fillWithData(tensor->rawHostData(), bytesInTensor);
    }

    auto outputMap = res.extractAndClearOutputTensorData();

    ASSERT_EQ(outputMap.size(), res.outputTensorUids.size());

    for(const auto id : res.outputTensorUids)
    {
        EXPECT_EQ(outputMap.count(id), 1);
        const TensorView<float> savedTensorView{*savedTensorOutputs[id]};
        const TensorView<float> extractedTensorView{*outputMap.at(id)};

        auto savedIter = savedTensorView.cbegin();
        auto extractedIter = extractedTensorView.cbegin();

        for(; savedIter != savedTensorView.cend() && extractedIter != extractedTensorView.cend();
            savedIter++, extractedIter++)
        {
            EXPECT_EQ(*savedIter, *extractedIter);
        }

        for(const auto value : TensorView<float>(*res.tensorMap[id]))
        {
            EXPECT_EQ(value, 0.0);
        }
    }
}

TEST(TestLoadGraphAndTensors, LoadsRaggedBundle)
{
    const auto bundleRoot = getCurrentExecutableDirectory() / "../lib/integration-test-bundles";
    if(!std::filesystem::exists(bundleRoot))
    {
        GTEST_SKIP() << "Integration test bundles are not installed (standalone hipDNN build)";
    }

    const auto filepath
        = bundleRoot / "quick/SdpaFwd/bshd/bf16/hd192_nomask_ragged/Small/Small.json";
    ASSERT_TRUE(std::filesystem::exists(filepath)) << filepath.string();

    auto basePath = filepath;
    basePath.replace_extension();
    if(!std::filesystem::exists(basePath.string() + ".tensor0.bin"))
    {
        GTEST_SKIP() << "DVC data not pulled";
    }

    constexpr int64_t Q_UID = 0;
    constexpr int64_t K_UID = 1;
    constexpr int64_t V_UID = 2;
    constexpr int64_t O_UID = 3;
    constexpr int64_t QO_RAGGED_OFFSET_UID = 10;
    constexpr int64_t KV_RAGGED_OFFSET_UID = 11;

    const std::unordered_map<int64_t, int64_t> expectedRaggedOffsetUids{
        {Q_UID, QO_RAGGED_OFFSET_UID},
        {K_UID, KV_RAGGED_OFFSET_UID},
        {V_UID, KV_RAGGED_OFFSET_UID},
        {O_UID, QO_RAGGED_OFFSET_UID},
    };

    auto res = loadGraphAndTensors(filepath);

    const auto graphWrapper = res.createGraphWrapper();
    const auto& tensorAttributeMap = graphWrapper.getTensorMap();

    ASSERT_EQ(res.tensorMap.size(), 6u);

    const auto batchSize = tensorAttributeMap.at(Q_UID)->dims()->Get(0);
    const std::vector<int64_t> expectedOffsetDims{batchSize + 1, 1, 1, 1};

    for(const auto offsetUid : {QO_RAGGED_OFFSET_UID, KV_RAGGED_OFFSET_UID})
    {
        ASSERT_EQ(res.tensorMap.count(offsetUid), 1u);
        const auto& offsetTensor = res.tensorMap.at(offsetUid);
        EXPECT_EQ(offsetTensor->dims(), expectedOffsetDims);
        EXPECT_FALSE(offsetTensor->raggedIterationInfo().has_value());
    }

    for(const auto& [uid, raggedOffsetUid] : expectedRaggedOffsetUids)
    {
        ASSERT_EQ(res.tensorMap.count(uid), 1u);
        ASSERT_EQ(tensorAttributeMap.count(uid), 1u);

        const auto* attributes = tensorAttributeMap.at(uid);
        ASSERT_TRUE(attributes->ragged_offset_tensor_uid().has_value());
        EXPECT_EQ(attributes->ragged_offset_tensor_uid().value(), raggedOffsetUid);

        const auto& tensor = res.tensorMap.at(uid);
        EXPECT_EQ(tensor->dims(),
                  hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
                      attributes->dims()));
        ASSERT_TRUE(tensor->raggedIterationInfo().has_value());
        EXPECT_EQ(tensor->raggedIterationInfo()->seqAxis, SDPA_SEQ_AXIS);

        const auto* raggedTensor
            = dynamic_cast<const RaggedTensorBase<hipdnn_data_sdk::types::bfloat16>*>(tensor.get());
        ASSERT_NE(raggedTensor, nullptr);
        EXPECT_EQ(raggedTensor->raggedOffset(), res.tensorMap.at(raggedOffsetUid).get());
    }

    const auto loadedOutputLayout = res.tensorMap.at(O_UID)->raggedIterationInfo();
    auto outputMap = res.extractAndClearOutputTensorData();

    ASSERT_EQ(outputMap.count(O_UID), 1u);
    EXPECT_EQ(outputMap.at(O_UID)->raggedIterationInfo(), loadedOutputLayout);

    const auto* clearedOutput
        = dynamic_cast<const RaggedTensorBase<hipdnn_data_sdk::types::bfloat16>*>(
            res.tensorMap.at(O_UID).get());
    ASSERT_NE(clearedOutput, nullptr);
    EXPECT_EQ(clearedOutput->raggedOffset(), res.tensorMap.at(QO_RAGGED_OFFSET_UID).get());
    EXPECT_EQ(clearedOutput->raggedIterationInfo(), loadedOutputLayout);
    for(const auto value : TensorView<hipdnn_data_sdk::types::bfloat16>(*res.tensorMap.at(O_UID)))
    {
        EXPECT_EQ(static_cast<float>(value), 0.0f);
    }
}

namespace
{

constexpr int64_t RAGGED_X_UID = 0;
constexpr int64_t RAGGED_Y_UID = 5;
constexpr int64_t RAGGED_OFFSET_UID = 6;

std::string raggedTensorJson(int64_t uid, int64_t raggedOffsetUid)
{
    return R"({"name": "", "uid": )" + std::to_string(uid)
           + R"(, "strides": [8, 2, 2, 1], "dims": [2, 1, 4, 2], "data_type": "float", )"
             R"("virtual": false, "ragged_offset_tensor_uid": )"
           + std::to_string(raggedOffsetUid) + "}";
}

std::string denseStatsTensorJson(int64_t uid)
{
    return R"({"name": "", "uid": )" + std::to_string(uid)
           + R"(, "strides": [2, 2, 2, 1], "dims": [1, 1, 1, 2], "data_type": "float", )"
             R"("virtual": false})";
}

// The offset tensor is declared last so loading must defer the ragged tensors until it exists.
void writeRaggedBatchnormBundle(const std::filesystem::path& jsonPath,
                                int64_t referencedOffsetUid,
                                const std::vector<int32_t>& offsets,
                                const std::vector<float>& raggedValues)
{
    std::ofstream(jsonPath)
        << R"({"nodes": [{"inputs": {"x_tensor_uid": 0, "mean_tensor_uid": 1, )"
           R"("inv_variance_tensor_uid": 2, "scale_tensor_uid": 3, "bias_tensor_uid": 4}, )"
           R"("outputs": {"y_tensor_uid": 5}, "type": "BatchnormInferenceAttributes", )"
           R"("compute_data_type": "float", "name": ""}], "tensors": [)"
        << raggedTensorJson(RAGGED_X_UID, referencedOffsetUid) << ", " << denseStatsTensorJson(1)
        << ", " << denseStatsTensorJson(2) << ", " << denseStatsTensorJson(3) << ", "
        << denseStatsTensorJson(4) << ", " << raggedTensorJson(RAGGED_Y_UID, referencedOffsetUid)
        << ", "
        << R"({"name": "", "uid": 6, "strides": [1, 1, 1, 1], "dims": [3, 1, 1, 1], )"
           R"("data_type": "int32", "virtual": false}], "io_data_type": "float", )"
           R"("compute_data_type": "float", "intermediate_data_type": "float", "name": ""})";

    auto basePath = jsonPath;
    basePath.replace_extension();
    const auto blobPath = [&](int64_t uid) {
        return std::filesystem::path(basePath.string() + ".tensor" + std::to_string(uid) + ".bin");
    };

    const std::vector<float> stats{1.0f, 2.0f};
    for(const int64_t uid : {1, 2, 3, 4})
    {
        writeVectorToFile(blobPath(uid), stats);
    }
    writeVectorToFile(blobPath(RAGGED_X_UID), raggedValues);
    writeVectorToFile(blobPath(RAGGED_Y_UID), raggedValues);
    writeVectorToFile(blobPath(RAGGED_OFFSET_UID), offsets);
}

} // namespace

TEST(TestLoadGraphAndTensors, LoadsRaggedTensorsDeclaredBeforeTheirOffset)
{
    const ScopedDirectory dir = claimScratchDirectory("load_ragged");
    const auto jsonPath = dir.path() / "Ragged.json";
    const std::vector<float> raggedValues{0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f};
    writeRaggedBatchnormBundle(jsonPath, RAGGED_OFFSET_UID, {0, 4, 6}, raggedValues);

    auto res = loadGraphAndTensors(jsonPath);

    ASSERT_EQ(res.tensorMap.size(), 7u);
    EXPECT_EQ(res.outputTensorUids, std::vector<int64_t>{RAGGED_Y_UID});
    const auto& offsetTensor = res.tensorMap.at(RAGGED_OFFSET_UID);
    EXPECT_FALSE(offsetTensor->raggedIterationInfo().has_value());

    for(const int64_t uid : {RAGGED_X_UID, RAGGED_Y_UID})
    {
        const auto* ragged
            = dynamic_cast<const RaggedTensorBase<float>*>(res.tensorMap.at(uid).get());
        ASSERT_NE(ragged, nullptr) << "uid " << uid;
        EXPECT_EQ(ragged->raggedOffset(), offsetTensor.get()) << "uid " << uid;
        EXPECT_EQ(ragged->dims(), (std::vector<int64_t>{2, 1, 4, 2})) << "uid " << uid;
        EXPECT_EQ(ragged->raggedIterationInfo()->origins, (std::vector<int64_t>{0, 4}))
            << "uid " << uid;
        EXPECT_EQ(ragged->raggedIterationInfo()->lengths, (std::vector<int64_t>{2, 1}))
            << "uid " << uid;
        ASSERT_EQ(ragged->elementSpace(), raggedValues.size()) << "uid " << uid;

        const auto* data = static_cast<const float*>(res.tensorMap.at(uid)->rawHostData());
        EXPECT_EQ(std::vector<float>(data, data + raggedValues.size()), raggedValues)
            << "uid " << uid;
    }
}

TEST(TestLoadGraphAndTensors, ExtractAndClearOutputTensorDataKeepsRaggedLayout)
{
    const ScopedDirectory dir = claimScratchDirectory("extract_ragged");
    const auto jsonPath = dir.path() / "Ragged.json";
    const std::vector<float> raggedValues{0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f};
    writeRaggedBatchnormBundle(jsonPath, RAGGED_OFFSET_UID, {0, 4, 6}, raggedValues);

    auto res = loadGraphAndTensors(jsonPath);
    const auto loadedLayout = res.tensorMap.at(RAGGED_Y_UID)->raggedIterationInfo();
    ASSERT_TRUE(loadedLayout.has_value());

    auto outputMap = res.extractAndClearOutputTensorData();

    ASSERT_EQ(outputMap.count(RAGGED_Y_UID), 1u);
    const auto* extracted = static_cast<const float*>(outputMap.at(RAGGED_Y_UID)->rawHostData());
    EXPECT_EQ(std::vector<float>(extracted, extracted + raggedValues.size()), raggedValues);

    const auto& offsetTensor = res.tensorMap.at(RAGGED_OFFSET_UID);
    const auto* cleared
        = dynamic_cast<const RaggedTensorBase<float>*>(res.tensorMap.at(RAGGED_Y_UID).get());
    ASSERT_NE(cleared, nullptr);
    EXPECT_EQ(cleared->raggedOffset(), offsetTensor.get());
    EXPECT_EQ(cleared->raggedIterationInfo(), loadedLayout);
    ASSERT_EQ(cleared->elementSpace(), raggedValues.size());

    const auto* clearedData
        = static_cast<const float*>(res.tensorMap.at(RAGGED_Y_UID)->rawHostData());
    EXPECT_EQ(std::vector<float>(clearedData, clearedData + raggedValues.size()),
              std::vector<float>(raggedValues.size(), 0.0f));
}

TEST(TestLoadGraphAndTensors, ThrowsWhenRaggedOffsetTensorMissing)
{
    const ScopedDirectory dir = claimScratchDirectory("load_ragged_missing_offset");
    const auto jsonPath = dir.path() / "Ragged.json";
    constexpr int64_t UNDECLARED_UID = 42;
    writeRaggedBatchnormBundle(jsonPath, UNDECLARED_UID, {0, 4, 6}, std::vector<float>(6, 0.0f));

    try
    {
        loadGraphAndTensors(jsonPath);
        FAIL() << "Expected loadGraphAndTensors to throw";
    }
    catch(const std::runtime_error& e)
    {
        EXPECT_NE(std::string(e.what()).find("references missing offset tensor 42"),
                  std::string::npos)
            << e.what();
    }
}

namespace
{

constexpr int64_t SDPA_Q_UID = 0;
constexpr int64_t SDPA_K_UID = 1;
constexpr int64_t SDPA_V_UID = 2;
constexpr int64_t SDPA_O_UID = 3;
constexpr int64_t SDPA_OFFSET_UID = 10;
constexpr int64_t SDPA_SEQ_LEN_Q_UID = 11;
constexpr int64_t SDPA_SEQ_LEN_KV_UID = 12;

std::string sdpaRaggedTensorJson(int64_t uid)
{
    return R"({"name": "", "uid": )" + std::to_string(uid)
           + R"(, "strides": [8, 2, 2, 1], "dims": [2, 1, 4, 2], "data_type": "float", )"
             R"("virtual": false, "ragged_offset_tensor_uid": )"
           + std::to_string(SDPA_OFFSET_UID) + "}";
}

std::string int32TensorJson(int64_t uid, int64_t count)
{
    return R"({"name": "", "uid": )" + std::to_string(uid)
           + R"(, "strides": [1, 1, 1, 1], "dims": [)" + std::to_string(count)
           + R"(, 1, 1, 1], "data_type": "int32", "virtual": false})";
}

// A one-node SDPA bundle: Q, K, V and O are [2, 1, 4, 2] ragged tensors that share one offset
// table, and seq_len_q / seq_len_kv give their per-batch lengths. Each ragged blob is written with
// the given element counts (a payload of elementSpace elements is the valid size).
void writeRaggedSdpaBundle(const std::filesystem::path& jsonPath,
                           const std::vector<int32_t>& offsets,
                           const std::vector<int32_t>& seqLenQ,
                           const std::vector<int32_t>& seqLenKv,
                           size_t qoElements,
                           size_t kvElements)
{
    std::ofstream(jsonPath)
        << R"({"nodes": [{"type": "SdpaAttributes", "compute_data_type": "float", "name": "", )"
           R"("inputs": {"q_tensor_uid": 0, "k_tensor_uid": 1, "v_tensor_uid": 2, )"
           R"("attn_mask_tensor_uid": null, "scale_tensor_uid": null, )"
           R"("seq_len_q_tensor_uid": 11, "seq_len_kv_tensor_uid": 12, "seed_tensor_uid": null, )"
           R"("offset_tensor_uid": null, "dropout_mask_tensor_uid": null, )"
           R"("dropout_scale_tensor_uid": null, "page_table_k_tensor_uid": null, )"
           R"("page_table_v_tensor_uid": null, "block_mask_tensor_uid": null, )"
           R"("sink_token_tensor_uid": null, "descale_q_tensor_uid": null, )"
           R"("descale_k_tensor_uid": null, "descale_v_tensor_uid": null, )"
           R"("descale_s_tensor_uid": null, "scale_s_tensor_uid": null, )"
           R"("scale_o_tensor_uid": null}, "outputs": {"o_tensor_uid": 3, )"
           R"("stats_tensor_uid": null, "max_tensor_uid": null, "sum_exp_tensor_uid": null, )"
           R"("rng_dump_tensor_uid": null, "amax_s_tensor_uid": null, )"
           R"("amax_o_tensor_uid": null}, "attributes": {"generate_stats": null, )"
           R"("alibi_mask": false, "padding_mask": true, "causal_mask": false, )"
           R"("causal_mask_bottom_right": false, "dropout_probability": null, )"
           R"("attn_scale_value": 0.5, "left_bound": null, "right_bound": null, )"
           R"("max_seq_len_kv": null, "diagonal_alignment": "TOP_LEFT", )"
           R"("mma_core_mode": "unset", "implementation": "AUTO"}}], "tensors": [)"
        // The length and offset tensors are declared last so loading must defer the ragged ones.
        << sdpaRaggedTensorJson(SDPA_Q_UID) << ", " << sdpaRaggedTensorJson(SDPA_K_UID) << ", "
        << sdpaRaggedTensorJson(SDPA_V_UID) << ", " << sdpaRaggedTensorJson(SDPA_O_UID) << ", "
        << int32TensorJson(SDPA_OFFSET_UID, 3) << ", " << int32TensorJson(SDPA_SEQ_LEN_Q_UID, 2)
        << ", " << int32TensorJson(SDPA_SEQ_LEN_KV_UID, 2)
        << R"(], "io_data_type": "float", "compute_data_type": "float", )"
           R"("intermediate_data_type": "float", "name": ""})";

    auto basePath = jsonPath;
    basePath.replace_extension();
    const auto blobPath = [&](int64_t uid) {
        return std::filesystem::path(basePath.string() + ".tensor" + std::to_string(uid) + ".bin");
    };
    for(const int64_t uid : {SDPA_Q_UID, SDPA_O_UID})
    {
        writeVectorToFile(blobPath(uid), std::vector<float>(qoElements, 1.0f));
    }
    for(const int64_t uid : {SDPA_K_UID, SDPA_V_UID})
    {
        writeVectorToFile(blobPath(uid), std::vector<float>(kvElements, 1.0f));
    }
    writeVectorToFile(blobPath(SDPA_OFFSET_UID), offsets);
    writeVectorToFile(blobPath(SDPA_SEQ_LEN_Q_UID), seqLenQ);
    writeVectorToFile(blobPath(SDPA_SEQ_LEN_KV_UID), seqLenKv);
}

} // namespace

// L9 on Q/O and a different length role on K/V: the loader binds seq_len_q to Q and O and
// seq_len_kv to K and V, and each payload is exactly elementSpace elements.
TEST(TestLoadGraphAndTensors, BindsSeqLenTensorsToRaggedRoles)
{
    const ScopedDirectory dir = claimScratchDirectory("load_ragged_seq_len");
    const auto jsonPath = dir.path() / "RaggedSdpa.json";
    // Q/O: origins rows 5 and 0, lengths {2, 3}: elementSpace 14. K/V: lengths {3, 2}: 16.
    writeRaggedSdpaBundle(jsonPath, {10, 0, 0}, {2, 3}, {3, 2}, 14, 16);

    auto res = loadGraphAndTensors(jsonPath);

    for(const int64_t uid : {SDPA_Q_UID, SDPA_O_UID})
    {
        const auto info = res.tensorMap.at(uid)->raggedIterationInfo();
        ASSERT_TRUE(info.has_value()) << "uid " << uid;
        EXPECT_EQ(info->origins, (std::vector<int64_t>{10, 0})) << "uid " << uid;
        EXPECT_EQ(info->lengths, (std::vector<int64_t>{2, 3})) << "uid " << uid;
        EXPECT_EQ(res.tensorMap.at(uid)->elementSpace(), 14u) << "uid " << uid;
    }
    for(const int64_t uid : {SDPA_K_UID, SDPA_V_UID})
    {
        const auto info = res.tensorMap.at(uid)->raggedIterationInfo();
        ASSERT_TRUE(info.has_value()) << "uid " << uid;
        EXPECT_EQ(info->origins, (std::vector<int64_t>{10, 0})) << "uid " << uid;
        EXPECT_EQ(info->lengths, (std::vector<int64_t>{3, 2})) << "uid " << uid;
        EXPECT_EQ(res.tensorMap.at(uid)->elementSpace(), 16u) << "uid " << uid;
    }

    const auto loadedOutputLayout = res.tensorMap.at(SDPA_O_UID)->raggedIterationInfo();
    auto outputMap = res.extractAndClearOutputTensorData();
    EXPECT_EQ(outputMap.at(SDPA_O_UID)->raggedIterationInfo(), loadedOutputLayout);
    EXPECT_EQ(res.tensorMap.at(SDPA_O_UID)->raggedIterationInfo(), loadedOutputLayout);
}

// L14: with seq_len the offset table's last entry is unused, so a payload sized to it (12) rather
// than to elementSpace (10) does not load.
TEST(TestLoadGraphAndTensors, RejectsRaggedPayloadSizedToOffsetTail)
{
    const ScopedDirectory dir = claimScratchDirectory("load_ragged_trailing_gap");
    const auto jsonPath = dir.path() / "RaggedSdpa.json";

    writeRaggedSdpaBundle(jsonPath, {0, 4, 12}, {2, 3}, {2, 3}, 10, 10);
    EXPECT_NO_THROW(loadGraphAndTensors(jsonPath));

    writeRaggedSdpaBundle(jsonPath, {0, 4, 12}, {2, 3}, {2, 3}, 12, 12);
    try
    {
        loadGraphAndTensors(jsonPath);
        FAIL() << "Expected loadGraphAndTensors to reject a payload larger than elementSpace";
    }
    catch(const std::runtime_error& e)
    {
        EXPECT_NE(std::string(e.what()).find("elementSpace=10"), std::string::npos) << e.what();
    }
}

namespace
{

constexpr int64_t BWD_SINK_UID = 20;
constexpr int64_t BWD_DSINK_UID = 21;
constexpr int64_t BWD_RNG_DUMP_UID = 22;

std::string bwdTensorJson(int64_t uid)
{
    return R"({"name": "", "uid": )" + std::to_string(uid)
           + R"(, "strides": [1, 1, 1, 1], "dims": [1, 1, 1, 1], "data_type": "float", )"
             R"("virtual": false})";
}

// A one-node SdpaBackwardAttributes bundle over [1, 1, 1, 1] float tensors. `newKeys` is the
// JSON the writer emits today (sink, dSink, rng dump, determinism and sequence-length hints
// present); without it the node is a bundle written before those fields existed.
void writeSdpaBwdBundle(const std::filesystem::path& jsonPath, bool newKeys)
{
    std::ofstream out(jsonPath);
    out << R"({"nodes": [{"type": "SdpaBackwardAttributes", "compute_data_type": "float", )"
           R"("name": "", "inputs": {"q_tensor_uid": 0, "k_tensor_uid": 1, "v_tensor_uid": 2, )"
           R"("o_tensor_uid": 3, "do_tensor_uid": 4, "stats_tensor_uid": 5, )"
           R"("scale_tensor_uid": null, "attn_mask_tensor_uid": null, )"
           R"("seq_len_q_tensor_uid": null, "seq_len_kv_tensor_uid": null, )"
           R"("seed_tensor_uid": null, "offset_tensor_uid": null, )"
           R"("dropout_mask_tensor_uid": null, "dropout_scale_tensor_uid": null, )"
           R"("dropout_scale_inv_tensor_uid": null)";
    if(newKeys)
    {
        out << R"(, "sink_token_tensor_uid": 20)";
    }
    out << R"(}, "outputs": {"dq_tensor_uid": 6, "dk_tensor_uid": 7, "dv_tensor_uid": 8, )"
           R"("dbias_tensor_uid": null)";
    if(newKeys)
    {
        out << R"(, "dsink_token_tensor_uid": 21, "rng_dump_tensor_uid": 22)";
    }
    out << R"(}, "parameters": {"alibi_mask": false, "padding_mask": false, )"
           R"("causal_mask": false, "causal_mask_bottom_right": false, )"
           R"("dropout_probability": null, "attn_scale_value": 0.5, "left_bound": null, )"
           R"("right_bound": null, "diagonal_alignment": "TOP_LEFT")";
    if(newKeys)
    {
        out << R"(, "is_deterministic_algorithm": true, "max_total_seq_len_q": 4096, )"
               R"("max_total_seq_len_kv": 8192)";
    }
    out << R"(}}], "tensors": [)";

    std::vector<int64_t> uids{0, 1, 2, 3, 4, 5, 6, 7, 8};
    if(newKeys)
    {
        uids.insert(uids.end(), {BWD_SINK_UID, BWD_DSINK_UID, BWD_RNG_DUMP_UID});
    }
    for(size_t i = 0; i < uids.size(); ++i)
    {
        out << (i == 0 ? "" : ", ") << bwdTensorJson(uids[i]);
    }
    out << R"(], "io_data_type": "float", "compute_data_type": "float", )"
           R"("intermediate_data_type": "float", "name": ""})";
    out.close();

    auto basePath = jsonPath;
    basePath.replace_extension();
    for(const int64_t uid : uids)
    {
        writeVectorToFile(
            std::filesystem::path(basePath.string() + ".tensor" + std::to_string(uid) + ".bin"),
            std::vector<float>(1, 1.0f));
    }
}

} // namespace

TEST(TestLoadGraphAndTensors, LoadsSdpaBwdBundleWithSinkRngDumpDeterministicAndHints)
{
    const ScopedDirectory dir = claimScratchDirectory("load_sdpa_bwd_new_keys");
    const auto jsonPath = dir.path() / "SdpaBwd.json";
    writeSdpaBwdBundle(jsonPath, true);

    const auto res = loadGraphAndTensors(jsonPath);

    const auto* attrs = res.graph().nodes()->Get(0)->attributes_as_SdpaBackwardAttributes();
    ASSERT_NE(attrs, nullptr);
    ASSERT_TRUE(attrs->sink_token_tensor_uid().has_value());
    EXPECT_EQ(attrs->sink_token_tensor_uid().value(), BWD_SINK_UID);
    ASSERT_TRUE(attrs->dsink_token_tensor_uid().has_value());
    EXPECT_EQ(attrs->dsink_token_tensor_uid().value(), BWD_DSINK_UID);
    ASSERT_TRUE(attrs->rng_dump_tensor_uid().has_value());
    EXPECT_EQ(attrs->rng_dump_tensor_uid().value(), BWD_RNG_DUMP_UID);
    EXPECT_TRUE(attrs->is_deterministic_algorithm());
    ASSERT_TRUE(attrs->max_total_seq_len_q().has_value());
    EXPECT_EQ(attrs->max_total_seq_len_q().value(), 4096);
    ASSERT_TRUE(attrs->max_total_seq_len_kv().has_value());
    EXPECT_EQ(attrs->max_total_seq_len_kv().value(), 8192);

    // dSink and the rng dump are outputs the harness compares or hands off; the sink is an input.
    const auto& outputs = res.outputTensorUids;
    EXPECT_NE(std::find(outputs.begin(), outputs.end(), BWD_DSINK_UID), outputs.end());
    EXPECT_NE(std::find(outputs.begin(), outputs.end(), BWD_RNG_DUMP_UID), outputs.end());
    EXPECT_EQ(std::find(outputs.begin(), outputs.end(), BWD_SINK_UID), outputs.end());
}

TEST(TestLoadGraphAndTensors, LoadsSdpaBwdBundleWrittenBeforeTheNewKeys)
{
    const ScopedDirectory dir = claimScratchDirectory("load_sdpa_bwd_old_keys");
    const auto jsonPath = dir.path() / "SdpaBwd.json";
    writeSdpaBwdBundle(jsonPath, false);

    const auto res = loadGraphAndTensors(jsonPath);

    const auto* attrs = res.graph().nodes()->Get(0)->attributes_as_SdpaBackwardAttributes();
    ASSERT_NE(attrs, nullptr);
    EXPECT_FALSE(attrs->sink_token_tensor_uid().has_value());
    EXPECT_FALSE(attrs->dsink_token_tensor_uid().has_value());
    EXPECT_FALSE(attrs->rng_dump_tensor_uid().has_value());
    EXPECT_FALSE(attrs->is_deterministic_algorithm());
    EXPECT_FALSE(attrs->max_total_seq_len_q().has_value());
    EXPECT_FALSE(attrs->max_total_seq_len_kv().has_value());
    EXPECT_EQ(res.tensorMap.size(), 9u);
}

#endif // HIPDNN_FLATBUFFERS_SDK_SKIP_JSON_LIB

TEST(TestLoadGraphAndTensors, FindRaggedLengthsMaterializesCumulativeAndValidates)
{
    using hipdnn_data_sdk::utilities::ITensor;
    using hipdnn_data_sdk::utilities::Tensor;

    // Per-sequence tensor (isCumulative = false) returned directly by both overloads.
    auto seqLen = std::make_shared<Tensor<int32_t>>(std::vector<int64_t>{2, 1, 1, 1});
    seqLen->setHostValue(3, {0, 0, 0, 0});
    seqLen->setHostValue(5, {1, 0, 0, 0});

    // Cumulative tensor with negative diff and oversized diff to exercise [0, maxSeq] clamping.
    auto cuSeqLen = std::make_shared<Tensor<int32_t>>(std::vector<int64_t>{4, 1, 1, 1});
    cuSeqLen->setHostValue(2, {0, 0, 0, 0});
    cuSeqLen->setHostValue(1, {1, 0, 0, 0}); // diff -1 -> clamped to 0
    cuSeqLen->setHostValue(4, {2, 0, 0, 0}); // diff 3  -> kept as 3
    cuSeqLen->setHostValue(20, {3, 0, 0, 0}); // diff 16 -> clamped to maxSeq=6

    auto badFloat = std::make_shared<Tensor<float>>(std::vector<int64_t>{3, 1, 1, 1});
    auto tooShort = std::make_shared<Tensor<int32_t>>(std::vector<int64_t>{1, 1, 1, 1});

    const std::unordered_map<int64_t, std::shared_ptr<ITensor>> tensorMap{
        {10, seqLen},
        {11, cuSeqLen},
        {12, badFloat},
        {13, tooShort},
    };

    // Backward-compatible int64_t overload.
    const std::unordered_map<int64_t, int64_t> legacyUids{{1, 10}, {9, 99}};
    EXPECT_EQ(findRaggedLengths(legacyUids, tensorMap, 1), seqLen);
    EXPECT_EQ(findRaggedLengths(legacyUids, tensorMap, 2), nullptr);
    EXPECT_THROW(findRaggedLengths(legacyUids, tensorMap, 9), std::runtime_error);

    // RaggedLengthUid overload: per-sequence, cumulative with/without maxSeq, and error cases.
    const std::unordered_map<int64_t, RaggedLengthUid> specs{
        {1, {10, false}},
        {2, {11, true}},
        {3, {12, true}},
        {4, {13, true}},
        {5, {99, true}},
    };
    EXPECT_EQ(findRaggedLengths(specs, tensorMap, 1), seqLen);
    EXPECT_EQ(findRaggedLengths(specs, tensorMap, 42), nullptr);

    const auto unclamped = findRaggedLengths(specs, tensorMap, 2);
    ASSERT_NE(unclamped, nullptr);
    auto* unclampedTyped = dynamic_cast<Tensor<int32_t>*>(unclamped.get());
    ASSERT_NE(unclampedTyped, nullptr);
    EXPECT_EQ(unclampedTyped->dims(), (std::vector<int64_t>{3, 1, 1, 1}));
    EXPECT_EQ(unclampedTyped->getHostValue(0, 0, 0, 0), 0);
    EXPECT_EQ(unclampedTyped->getHostValue(1, 0, 0, 0), 3);
    EXPECT_EQ(unclampedTyped->getHostValue(2, 0, 0, 0), 16);

    const auto clamped = findRaggedLengths(specs, tensorMap, 2, int64_t{6});
    ASSERT_NE(clamped, nullptr);
    auto* clampedTyped = dynamic_cast<Tensor<int32_t>*>(clamped.get());
    ASSERT_NE(clampedTyped, nullptr);
    EXPECT_EQ(clampedTyped->getHostValue(0, 0, 0, 0), 0);
    EXPECT_EQ(clampedTyped->getHostValue(1, 0, 0, 0), 3);
    EXPECT_EQ(clampedTyped->getHostValue(2, 0, 0, 0), 6);

    EXPECT_THROW(findRaggedLengths(specs, tensorMap, 3), std::runtime_error);
    EXPECT_THROW(findRaggedLengths(specs, tensorMap, 4), std::runtime_error);
    EXPECT_THROW(findRaggedLengths(specs, tensorMap, 5), std::runtime_error);
}

}
