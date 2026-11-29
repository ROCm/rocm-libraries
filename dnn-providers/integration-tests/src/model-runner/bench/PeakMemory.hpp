// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

namespace hipdnn_integration_tests::model_runner::bench
{

// Peak resident memory of this process in kB (VmHWM in /proc/self/status). 0 when unknown.
std::uint64_t peakResidentKb();

} // namespace hipdnn_integration_tests::model_runner::bench
