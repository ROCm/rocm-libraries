// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Line endings of the text jitkc reads (kernel files, modules, std's VERSION): a Windows checkout with
// core.autocrlf, or an editor, hands jitkc "\r\n" where the repository has "\n". jitkc reads both the same:
// every "\r\n" becomes "\n" before the text is parsed or enters the content key, so the two spellings of
// one file compile to the same key and the same code object, and diagnostics name the same lines. A lone
// "\r" is not a line ending and is kept.
#pragma once

#include <string>
#include <string_view>

namespace jitkc
{

inline std::string withLfLineEndings(std::string_view text)
{
    std::string out;
    out.reserve(text.size());
    for(size_t i = 0; i < text.size(); ++i)
    {
        if(text[i] == '\r' && i + 1 < text.size() && text[i + 1] == '\n')
        {
            continue;
        }
        out.push_back(text[i]);
    }
    return out;
}

} // namespace jitkc
