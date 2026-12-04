// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>

namespace miopen_plugin::rmsnorm_fwd_applicability
{

// Throws BAD_PARAM with the first reason the graph cannot be served.
void validate(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph);

// Logs the decline reason and returns false rather than throwing.
bool isSupported(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph);

} // namespace miopen_plugin::rmsnorm_fwd_applicability
