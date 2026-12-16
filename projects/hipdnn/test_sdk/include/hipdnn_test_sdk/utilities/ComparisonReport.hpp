// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <ostream>
#include <sstream>
#include <string>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_test_sdk/utilities/TensorDiff.hpp>
#include <hipdnn_test_sdk/utilities/VectorLoggingUtils.hpp>

namespace hipdnn_test_sdk::utilities
{

struct ComparisonContext
{
    std::string contextLine;
    std::string tensorLabel;
    std::string dtypeName;
    float atol = 0.0f;
    float rtol = 0.0f;
    /// Set when the verdict came from an aggregate relative-RMS check rather than a
    /// per-element one. atol/rtol did not decide it and are not printed; this threshold
    /// is. Unset means an ordinary allclose comparison.
    std::optional<float> rmsThreshold;
};

inline std::string formatComparisonHeader(const ComparisonContext& ctx,
                                          const hipdnn_data_sdk::utilities::ITensor& tensor)
{
    std::ostringstream os;
    os << "\nComparison FAILED\n"
       << "  " << ctx.contextLine << "\n"
       << "  Tensor: " << ctx.tensorLabel << "\n"
       << "  Shape:  " << StreamVec(tensor.dims()) << "  " << ctx.dtypeName << "\n";
    if(ctx.rmsThreshold.has_value())
    {
        // The element listing below counts every element that differs at all, because an
        // aggregate check has no per-element budget to fail against. Say so, or the
        // counts read as failures.
        os << "  Tolerance: relative RMS <= " << *ctx.rmsThreshold
           << "  (aggregate check — the element counts below are elements that differ at "
              "all, not elements that failed)\n";
    }
    else
    {
        os << "  Tolerance: atol=" << ctx.atol << " rtol=" << ctx.rtol << "\n";
    }
    return os.str();
}

template <typename T>
void appendComparisonDiff(std::ostream& os,
                          const std::string& tensorLabel,
                          hipdnn_data_sdk::utilities::ITensor& expected,
                          hipdnn_data_sdk::utilities::ITensor& actual,
                          float atol,
                          float rtol,
                          MatchingInfinities matchingInfinities = MatchingInfinities::REJECTED)
{
    if(expected.raggedIterationInfo() != actual.raggedIterationInfo())
    {
        printRaggedLayoutMismatch(os, tensorLabel, expected, actual);
        return;
    }
    const auto summary = computeTensorDiff<T>(expected, actual, atol, rtol, 5, matchingInfinities);
    printTensorDiffSummary(os, tensorLabel, summary);
}

inline void appendComparisonDiffByDataType(std::ostream& os,
                                           hipdnn_flatbuffers_sdk::data_objects::DataType dataType,
                                           const std::string& tensorLabel,
                                           hipdnn_data_sdk::utilities::ITensor& expected,
                                           hipdnn_data_sdk::utilities::ITensor& actual,
                                           float atol,
                                           float rtol,
                                           MatchingInfinities matchingInfinities
                                           = MatchingInfinities::REJECTED)
{
    using DT = hipdnn_flatbuffers_sdk::data_objects::DataType;
    using hipdnn_data_sdk::types::bfloat16;
    using hipdnn_data_sdk::types::fp4_e2m1;
    using hipdnn_data_sdk::types::fp6_e2m3;
    using hipdnn_data_sdk::types::fp6_e3m2;
    using hipdnn_data_sdk::types::fp8_e4m3;
    using hipdnn_data_sdk::types::fp8_e4m3_fnuz;
    using hipdnn_data_sdk::types::fp8_e5m2;
    using hipdnn_data_sdk::types::fp8_e5m2_fnuz;
    using hipdnn_data_sdk::types::fp8_e8m0;
    using hipdnn_data_sdk::types::half;

    switch(dataType)
    {
    case DT::FLOAT:
        appendComparisonDiff<float>(
            os, tensorLabel, expected, actual, atol, rtol, matchingInfinities);
        return;
    case DT::HALF:
        appendComparisonDiff<half>(
            os, tensorLabel, expected, actual, atol, rtol, matchingInfinities);
        return;
    case DT::BFLOAT16:
        appendComparisonDiff<bfloat16>(
            os, tensorLabel, expected, actual, atol, rtol, matchingInfinities);
        return;
    case DT::DOUBLE:
        appendComparisonDiff<double>(
            os, tensorLabel, expected, actual, atol, rtol, matchingInfinities);
        return;
    case DT::FP8_E4M3:
        appendComparisonDiff<fp8_e4m3>(
            os, tensorLabel, expected, actual, atol, rtol, matchingInfinities);
        return;
    case DT::FP8_E4M3_FNUZ:
        appendComparisonDiff<fp8_e4m3_fnuz>(
            os, tensorLabel, expected, actual, atol, rtol, matchingInfinities);
        return;
    case DT::FP8_E5M2:
        appendComparisonDiff<fp8_e5m2>(
            os, tensorLabel, expected, actual, atol, rtol, matchingInfinities);
        return;
    case DT::FP8_E5M2_FNUZ:
        appendComparisonDiff<fp8_e5m2_fnuz>(
            os, tensorLabel, expected, actual, atol, rtol, matchingInfinities);
        return;
    case DT::FP8_E8M0:
        appendComparisonDiff<fp8_e8m0>(
            os, tensorLabel, expected, actual, atol, rtol, matchingInfinities);
        return;
    case DT::FP4_E2M1:
        appendComparisonDiff<fp4_e2m1>(
            os, tensorLabel, expected, actual, atol, rtol, matchingInfinities);
        return;
    case DT::FP6_E2M3:
        appendComparisonDiff<fp6_e2m3>(
            os, tensorLabel, expected, actual, atol, rtol, matchingInfinities);
        return;
    case DT::FP6_E3M2:
        appendComparisonDiff<fp6_e3m2>(
            os, tensorLabel, expected, actual, atol, rtol, matchingInfinities);
        return;
    case DT::INT8:
        appendComparisonDiff<int8_t>(
            os, tensorLabel, expected, actual, atol, rtol, matchingInfinities);
        return;
    case DT::UINT8:
        appendComparisonDiff<uint8_t>(
            os, tensorLabel, expected, actual, atol, rtol, matchingInfinities);
        return;
    case DT::INT32:
        appendComparisonDiff<int32_t>(
            os, tensorLabel, expected, actual, atol, rtol, matchingInfinities);
        return;
    case DT::INT64:
        appendComparisonDiff<int64_t>(
            os, tensorLabel, expected, actual, atol, rtol, matchingInfinities);
        return;
    case DT::BOOLEAN:
        appendComparisonDiff<bool>(
            os, tensorLabel, expected, actual, atol, rtol, matchingInfinities);
        return;
    default:
        os << "  (no element-wise diff available for data type: "
           << hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType(dataType) << ")\n";
    }
}

} // namespace hipdnn_test_sdk::utilities
