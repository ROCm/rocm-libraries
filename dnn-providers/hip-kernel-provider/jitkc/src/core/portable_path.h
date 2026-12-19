// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Portable output names: every file or folder name jitkc derives from a descriptor or the command line (kernel
// and auxiliary names, module paths, the files of a hipDNN descriptor tree) must be one that every platform can
// create, open and check in. Windows is the strictest: its file APIs and git for Windows cannot open a path
// with a component that is a reserved device name, even where creating it seemed to work. A name that breaks a
// rule here is refused with a diagnostic before anything is written; jitkc never renames it.
//
// A component is portable when it
//   - is not empty, "." or "..";
//   - is not a Windows device name, in any case, alone or before an extension: CON, PRN, AUX, NUL, CONIN$,
//     CONOUT$, COM0-COM9, LPT0-LPT9 and COM / LPT followed by a superscript 1, 2 or 3 (U+00B9, U+00B2, U+00B3);
//     "aux", "Aux.json" and "nul.tar.gz" are all reserved; trailing spaces before the extension do not help;
//   - does not end in a dot or a space;
//   - holds none of < > : " | ? * / \ and no control character (U+0000-U+001F).
// A tree is portable when every component of every path is, and no two of its paths differ only in the case of
// a component (Windows and macOS folders ignore ASCII case, so one file would overwrite the other).
#pragma once

#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace jitkc
{

// Why `component` (one file or folder name) is not portable; empty when it is.
inline std::string portableComponentError(std::string_view component)
{
    const std::string quoted = "'" + std::string(component) + "'";
    if(component.empty() || component == "." || component == "..")
    {
        return "the name " + quoted + " is empty or a relative step";
    }
    for(const char c : component)
    {
        const auto u = static_cast<unsigned char>(c);
        if(u < 0x20)
        {
            return quoted + " holds a control character";
        }
        if(std::string_view(R"(<>:"|?*/\)").find(c) != std::string_view::npos)
        {
            return quoted + " holds '" + std::string(1, c)
                   + "', which Windows does not allow in a file name (< > : \" | ? * / \\)";
        }
    }
    if(component.back() == '.' || component.back() == ' ')
    {
        return quoted + " ends in a " + (component.back() == '.' ? "dot" : "space")
               + ", which Windows drops from a file name";
    }
    // The device name is the part before the first dot, without trailing spaces, in any case.
    std::string_view stem = component.substr(0, component.find('.'));
    while(!stem.empty() && stem.back() == ' ')
    {
        stem.remove_suffix(1);
    }
    std::string upper;
    for(const char c : stem)
    {
        upper.push_back((c >= 'a' && c <= 'z') ? static_cast<char>(c - 'a' + 'A') : c);
    }
    bool reserved = upper == "CON" || upper == "PRN" || upper == "AUX" || upper == "NUL"
                    || upper == "CONIN$" || upper == "CONOUT$";
    if(!reserved && (upper.starts_with("COM") || upper.starts_with("LPT")))
    {
        const std::string_view digit = std::string_view(upper).substr(3);
        reserved = (digit.size() == 1 && digit[0] >= '0' && digit[0] <= '9') || digit == "\xC2\xB9"
                   || digit == "\xC2\xB2" || digit == "\xC2\xB3";
    }
    if(reserved)
    {
        return quoted
               + " is a reserved Windows device name (CON, PRN, AUX, NUL, CONIN$, CONOUT$, COM0-9, "
               + "LPT0-9, COM/LPT plus a superscript 1-3; in any case, with or without an "
                 "extension)";
    }
    return {};
}

// Why a planned file tree is not portable; empty when it is. `paths` are the files one command writes, each
// relative to its output folder with '/' between components. The message names the path.
inline std::string portableTreeError(const std::vector<std::string>& paths)
{
    // Case-folded prefix -> the first spelling seen.
    std::map<std::string, std::string> spelled;
    for(const std::string& path : paths)
    {
        std::string prefix;
        size_t pos = 0;
        while(true)
        {
            const size_t slash = path.find('/', pos);
            const std::string_view component = std::string_view(path).substr(
                pos, slash == std::string::npos ? std::string::npos : slash - pos);
            if(const std::string err = portableComponentError(component); !err.empty())
            {
                return path + ": " + err;
            }
            prefix += (prefix.empty() ? "" : "/") + std::string(component);
            std::string folded;
            for(const char c : prefix)
            {
                folded.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
            }
            if(const auto [it, fresh] = spelled.emplace(folded, prefix);
               !fresh && it->second != prefix)
            {
                return "'" + it->second + "' and '" + prefix
                       + "' differ only in case: on Windows and macOS they are the same file";
            }
            if(slash == std::string::npos)
            {
                break;
            }
            pos = slash + 1;
        }
    }
    return {};
}

} // namespace jitkc
