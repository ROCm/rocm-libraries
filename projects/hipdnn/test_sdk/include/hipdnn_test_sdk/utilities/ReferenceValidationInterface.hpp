// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// NOLINTBEGIN(portability-template-virtual-member-function)

#include <hipdnn_data_sdk/utilities/MigratableMemory.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <type_traits>

namespace hipdnn_test_sdk::utilities
{

/// Whether a comparison treats same-signed infinities in the reference and the
/// implementation as equal.
///
/// REJECTED is the default: an unexpected infinity is normally a real defect, most often an
/// output element the operation never wrote. ACCEPTED is for outputs whose correct value is
/// infinite on both sides, such as an SDPA forward STATS (log-sum-exp) tensor holding -inf
/// for every fully masked causal row.
enum class MatchingInfinities
{
    REJECTED,
    ACCEPTED
};

class IReferenceValidation
{
public:
    virtual ~IReferenceValidation() = default;

    virtual bool allClose(hipdnn_data_sdk::utilities::ITensor& reference,
                          hipdnn_data_sdk::utilities::ITensor& implementation) const
        = 0;
};

} // namespace hipdnn_test_sdk::utilities

// NOLINTEND(portability-template-virtual-member-function)
