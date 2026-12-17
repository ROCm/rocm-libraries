// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <utility>

namespace rocisa
{
    struct Item;

    namespace detail
    {
        struct SharedItemFactory
        {
            using Result = std::shared_ptr<Item>;

            template <typename T, typename... Args>
            static Result make(Args&&... args)
            {
                return std::make_shared<T>(std::forward<Args>(args)...);
            }
        };
    } // namespace detail
} // namespace rocisa
