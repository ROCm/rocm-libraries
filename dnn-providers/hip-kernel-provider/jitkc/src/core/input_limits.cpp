// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "core/input_limits.h"

#include "core/env.h"
#include "core/secure_env.h"

#include <array>
#include <cstdlib>
#include <utility>

namespace jitkc
{

namespace
{

// "123", "4KiB" / "4K", "8MiB" / "8M", "1GiB" / "1G": bytes (binary units). False when malformed.
bool parseSize(const std::string& text, uint64_t& out)
{
    char* end = nullptr;
    const unsigned long long n = std::strtoull(text.c_str(), &end, 10);
    if(end == text.c_str())
    {
        return false;
    }
    const std::string unit(end);
    int shift = 0;
    if(unit.empty())
    {
        shift = 0;
    }
    else if(unit == "K" || unit == "KiB")
    {
        shift = 10;
    }
    else if(unit == "M" || unit == "MiB")
    {
        shift = 20;
    }
    else if(unit == "G" || unit == "GiB")
    {
        shift = 30;
    }
    else
    {
        return false;
    }
    if(shift != 0 && n > (~0ULL >> shift))
    {
        return false;
    }
    out = static_cast<uint64_t>(n) << shift;
    return true;
}

} // namespace

InputLimits inputLimits(std::string& err)
{
    return inputLimits(err, isSecureExecution());
}

InputLimits inputLimits(std::string& err, bool secure)
{
    InputLimits l;
    const auto spec = getSecureEnv("JITKC_INPUT_LIMITS", secure);
    if(!spec || spec->empty())
    {
        return l;
    }
    InputLimits out = l;
    const std::array<std::pair<const char*, uint64_t*>, 8> fields
        = {{{"descriptor", &out.descriptor},
            {"kernel", &out.kernel},
            {"module", &out.module},
            {"modules", &out.modulesTotal},
            {"module_count", &out.moduleCount},
            {"fusion", &out.fusion},
            {"knobs", &out.knobs},
            {"catalog", &out.catalog}}};
    size_t pos = 0;
    while(pos <= spec->size())
    {
        const size_t comma = spec->find(',', pos);
        const std::string item
            = spec->substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        pos = comma == std::string::npos ? spec->size() + 1 : comma + 1;
        if(item.empty())
        {
            continue;
        }
        const size_t eq = item.find('=');
        bool known = false;
        uint64_t value = 0;
        for(const auto& [name, dst] : fields)
        {
            if(eq != std::string::npos && item.substr(0, eq) == name)
            {
                known = true;
                if(!parseSize(item.substr(eq + 1), value))
                {
                    err = "JITKC_INPUT_LIMITS: '" + item
                          + "' is not <kind>=<bytes> (a number, optionally K/KiB, M/MiB or G/GiB)";
                    return l;
                }
                const uint64_t max = dst == &out.moduleCount ? MAX_INPUT_COUNT : MAX_INPUT_BYTES;
                if(value > max)
                {
                    err = "JITKC_INPUT_LIMITS: '" + item + "' is more than the maximum of "
                          + std::to_string(max) + (dst == &out.moduleCount ? "" : " bytes");
                    return l;
                }
                *dst = value;
            }
        }
        if(!known)
        {
            err = "JITKC_INPUT_LIMITS: '" + item
                  + "' names no limit (descriptor, kernel, module, modules, module_count, fusion, "
                    "knobs, "
                    "catalog)";
            return l;
        }
    }
    return out;
}

std::string
    inputLimitDiagnostic(const char* kind, const std::string& what, uint64_t size, uint64_t limit)
{
    return "input limit: " + what + " is " + std::to_string(size)
           + (std::string(kind) == "module_count" ? "" : " bytes") + ", more than the limit of "
           + std::to_string(limit) + " on " + kind + " (JITKC_INPUT_LIMITS=" + kind
           + "=N changes it)";
}

bool isInputLimitDiagnostic(const std::string& msg)
{
    return msg.find("input limit: ") != std::string::npos;
}

std::string jsonNestingError(const std::string& text, const std::string& what, int maxDepth)
{
    int depth = 0;
    bool inString = false;
    bool escaped = false;
    for(const char c : text)
    {
        if(inString)
        {
            if(escaped)
            {
                escaped = false;
            }
            else if(c == '\\')
            {
                escaped = true;
            }
            else if(c == '"')
            {
                inString = false;
            }
            continue;
        }
        if(c == '"')
        {
            inString = true;
        }
        else if(c == '{' || c == '[')
        {
            if(++depth > maxDepth)
            {
                return what + " nests deeper than " + std::to_string(maxDepth) + " levels";
            }
        }
        else if(c == '}' || c == ']')
        {
            --depth;
        }
    }
    return {};
}

} // namespace jitkc
