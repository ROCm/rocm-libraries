// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// In-process compiles for programs that link the compiler library: the tests, and jitkc bir (the front
// end only). Every code-generating compile of the C API library and of jitkc runs in jitkc-worker.
#pragma once

#include "worker/client.h"

#include <memory>
#include <string>

namespace jitkc
{

// This process's code generator.
std::shared_ptr<const worker::LocalCompiler> localCompiler();

} // namespace jitkc
