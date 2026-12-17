// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "../python_item_factory.hpp"

namespace rocisa::detail
{
    // Copy inside the binding so nanobind translates exceptions from the copy constructor.
    template <typename T>
    typename PythonItemFactoryFor<T>::Result deepcopyInstruction(const T& self,
                                                                  const nanobind::dict&)
    {
        return PythonItemFactoryFor<T>::template make<T>(self);
    }
} // namespace rocisa::detail
