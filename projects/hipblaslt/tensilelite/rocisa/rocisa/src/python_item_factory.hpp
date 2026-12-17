// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>

#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace rocisa
{
    struct Item;

    namespace detail
    {
        template <typename ReturnType>
        struct PythonItemFactoryFor
        {
#if NB_VERSION_MAJOR == 2 && NB_VERSION_MINOR < 5
            // Older nanobind renders typed<object, T> as object[T].
            using Result = std::shared_ptr<ReturnType>;
#else
            using Result = nanobind::typed<nanobind::object, ReturnType>;
#endif

            template <typename T, typename... Args>
            static Result make(Args&&... args)
            {
                static_assert(std::is_convertible_v<T*, ReturnType*>);
                const auto type = nanobind::type<T>();
                if(!type.is_valid())
                    throw std::runtime_error("rocISA item type is not registered with nanobind");

                auto instance = nanobind::inst_alloc(type);
                std::construct_at(nanobind::inst_ptr<T>(instance), std::forward<Args>(args)...);
                // Until construction succeeds, the instance owns only the uninitialized storage.
                nanobind::inst_mark_ready(instance);
#if NB_VERSION_MAJOR == 2 && NB_VERSION_MINOR < 5
                // The shared_ptr caster returns the existing Python instance on the way out.
                return nanobind::cast<Result>(instance);
#else
                return nanobind::steal<Result>(instance.release());
#endif
            }
        };

        using PythonItemFactory = PythonItemFactoryFor<Item>;
    } // namespace detail
} // namespace rocisa
