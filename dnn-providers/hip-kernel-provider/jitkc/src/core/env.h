// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Reading an environment variable: Win32 GetEnvironmentVariableW on Windows (so SetEnvironmentVariable
// and CRT _putenv_s callers both see the same process environment, with UTF-8 fidelity and no MSVC
// C4996), std::getenv elsewhere.
#pragma once

#include <optional>
#include <string>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#define JITKC_ENV_UNDEF_NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#define JITKC_ENV_UNDEF_WIN32_LEAN_AND_MEAN
#endif
#ifndef NOGDI
#define NOGDI
#define JITKC_ENV_UNDEF_NOGDI
#endif
#include <windows.h>
#ifdef JITKC_ENV_UNDEF_NOGDI
#undef NOGDI
#undef JITKC_ENV_UNDEF_NOGDI
#endif
#ifdef JITKC_ENV_UNDEF_WIN32_LEAN_AND_MEAN
#undef WIN32_LEAN_AND_MEAN
#undef JITKC_ENV_UNDEF_WIN32_LEAN_AND_MEAN
#endif
#ifdef JITKC_ENV_UNDEF_NOMINMAX
#undef NOMINMAX
#undef JITKC_ENV_UNDEF_NOMINMAX
#endif
#else
#include <cstdlib>
#endif

namespace jitkc
{

// The variable's value, or std::nullopt when it is not set.
inline std::optional<std::string> getEnv(const char* name)
{
    if(name == nullptr || name[0] == '\0')
    {
        return std::nullopt;
    }
#if defined(_WIN32)
    const int nameLen = MultiByteToWideChar(CP_UTF8, 0, name, -1, nullptr, 0);
    if(nameLen <= 1)
    {
        return std::nullopt;
    }
    std::wstring wname(static_cast<size_t>(nameLen), L'\0');
    if(MultiByteToWideChar(CP_UTF8, 0, name, -1, wname.data(), nameLen) <= 1)
    {
        return std::nullopt;
    }
    // Sizing returns length including NUL (0 with ERROR_ENVVAR_NOT_FOUND when unset; 1 when empty).
    // Clear last error first so an empty value does not read a stale ERROR_ENVVAR_NOT_FOUND, and
    // retry if another thread grows the value between sizing and fetch.
    SetLastError(ERROR_SUCCESS);
    DWORD size = GetEnvironmentVariableW(wname.c_str(), nullptr, 0);
    if(size == 0)
    {
        return GetLastError() == ERROR_ENVVAR_NOT_FOUND ? std::nullopt
                                                        : std::optional<std::string>(std::string{});
    }
    for(;;)
    {
        std::wstring wval(size, L'\0');
        SetLastError(ERROR_SUCCESS);
        const DWORD copied = GetEnvironmentVariableW(wname.c_str(), wval.data(), size);
        if(copied == 0)
        {
            if(GetLastError() == ERROR_ENVVAR_NOT_FOUND)
            {
                return std::nullopt;
            }
            return std::string{};
        }
        if(copied < size)
        {
            const int outLen = WideCharToMultiByte(
                CP_UTF8, 0, wval.data(), static_cast<int>(copied), nullptr, 0, nullptr, nullptr);
            if(outLen <= 0)
            {
                return std::string{};
            }
            std::string out(static_cast<size_t>(outLen), '\0');
            WideCharToMultiByte(CP_UTF8,
                                0,
                                wval.data(),
                                static_cast<int>(copied),
                                out.data(),
                                outLen,
                                nullptr,
                                nullptr);
            return out;
        }
        size = copied;
    }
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
