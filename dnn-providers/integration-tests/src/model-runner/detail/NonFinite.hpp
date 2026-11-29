// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <string>

#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>

#include "model-runner/SplitMix64.hpp"

namespace hipdnn_integration_tests::model_runner::detail
{

// True for float, double, half and bfloat16.
bool holdsNonFinite(hipdnn_flatbuffers_sdk::data_objects::DataType type);

// Writes NaN, +infinity or -infinity to 1 to 3 random elements of the tensor on the host.
// Returns the number of writes. Throws std::invalid_argument for a type that holds no NaN.
std::size_t injectNonFinite(hipdnn_data_sdk::utilities::ITensor& tensor,
                            hipdnn_flatbuffers_sdk::data_objects::DataType type,
                            SplitMix64& rng);

struct NonFiniteMatch
{
    // Elements where both tensors held the same non-finite value.
    std::size_t zeroed = 0;
    // Elements where one tensor held a non-finite value and the other a different value.
    std::size_t disagreements = 0;
    // The first disagreement, for example "storage element 7: engine NaN, reference +inf".
    std::string first;
};

// At each storage element where both tensors hold NaN, both hold +infinity or both hold
// -infinity, writes zero to both, and counts the other elements where a non-finite value is on
// one side only or differs. The tensors must have the same type and storage layout.
NonFiniteMatch zeroMatchingNonFinite(hipdnn_data_sdk::utilities::ITensor& engine,
                                     hipdnn_data_sdk::utilities::ITensor& reference,
                                     hipdnn_flatbuffers_sdk::data_objects::DataType type);

} // namespace hipdnn_integration_tests::model_runner::detail
