// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <stdexcept>
#include <string>

namespace TensileLite
{
    namespace RocRoller
    {
        // These launch refusals map to invalid_value in the rocblaslt host.
        // A generic runtime_error would be reported as an internal error.

        // The kernel cannot execute data-parallel tiles.
        class StreamKDataParallelError : public std::runtime_error
        {
        public:
            explicit StreamKDataParallelError(const std::string& what)
                : std::runtime_error(what)
            {
            }
        };

        // The kernargs do not count batch, so only a single batch is supported.
        class StreamKBatchError : public std::runtime_error
        {
        public:
            explicit StreamKBatchError(const std::string& what)
                : std::runtime_error(what)
            {
            }
        };
    }
} // namespace TensileLite
