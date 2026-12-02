// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Reading an environment variable without std::getenv's MSVC deprecation warning (C4996, also under
// clang-cl): the MSVC runtime gets _dupenv_s, everything else std::getenv. Same result either way.
#pragma once

#include <cstdlib>
#include <optional>
#include <string>

namespace jitkc
{

// The variable's value, or std::nullopt when it is not set.
inline std::optional<std::string> getEnv(const char* name)
{
#if defined(_MSC_VER)
    char* v = nullptr;
    size_t n = 0;
    if(_dupenv_s(&v, &n, name) != 0 || (v == nullptr))
    {
        return std::nullopt;
    }
    std::string s(v);
    std::free(v);
    return s;
#else
    const char* v = std::getenv(name);
    if(v == nullptr)
    {
        return std::nullopt;
    }
    return std::string(v);
#endif
}

} // namespace jitkc
