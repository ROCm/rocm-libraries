// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "core/modules.h"
#include "core/compiler.h"
#include "core/embedded_std.h"
#include "core/input_limits.h"
#include "core/line_endings.h"
#include "worker/process.h"

#include <algorithm>
#include <nlohmann/json.hpp>

#include <cctype>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>

namespace jitkc
{

namespace fs = std::filesystem;
namespace proc = jitkc::worker::proc;

bool ModuleSet::usesStd() const
{
    for(const auto& [name, m] : found)
    {
        if(name.starts_with("std."))
        {
            return true;
        }
    }
    return false;
}

std::string ModuleSet::keyText() const
{
    // Length-prefixed fields, so no name or text can forge another entry. A module enters as its jkl
    // token stream: editing a comment or the layout of a module does not re-key artifacts.
    std::string s;
    const auto field = [&](const std::string& f) { s += std::to_string(f.size()) + ":" + f; };
    for(const auto& [name, m] : found)
    {
        field(name);
        field(jklTokenText(m.text));
    }
    for(const auto& [name, where] : missing)
    {
        field(name);
        field("<missing>");
    }
    if(usesStd())
    {
        field("<std_version>");
        field(stdVersion);
    }
    return s;
}

std::string defaultStdDir()
{
#if defined(JITKC_DEV_STD_DIR)
    std::error_code ec;
    if(fs::is_directory(JITKC_DEV_STD_DIR, ec))
    {
        return JITKC_DEV_STD_DIR;
    }
#endif
    return {}; // the embedded std
}

const std::string* embeddedStdFile(const std::string& rel)
{
    static const std::map<std::string, std::string> s_files = [] {
        std::map<std::string, std::string> m;
        for(const embedded::File& f : embedded::STD)
        {
            m[f.path] = std::string(reinterpret_cast<const char*>(f.data), f.size);
        }
        return m;
    }();
    const auto it = s_files.find(rel);
    return it == s_files.end() ? nullptr : &it->second;
}

std::vector<std::string> embeddedStdFiles()
{
    std::vector<std::string> v;
    v.reserve(embedded::STD.size());
    for(const embedded::File& f : embedded::STD)
    {
        v.emplace_back(f.path);
    }
    std::ranges::sort(v);
    return v;
}

std::string moduleDigest(const std::string& text)
{
    return contentKey({text});
}

std::string jklTokenText(const std::string& c)
{
    // Lua 5.4 lexical structure: comments (-- to end of line, --[==[ ... ]==]), long strings ([==[ ... ]==]),
    // quoted strings with escapes, names, numerals, and operators (longest match). Every token is copied
    // verbatim and followed by one space; comments and whitespace only separate tokens.
    std::string out;
    out.reserve(c.size());
    const size_t n = c.size();
    size_t i = 0;
    // A long bracket at i ("[", "=" * k, "["): returns k, or -1.
    const auto longOpen = [&](size_t at) -> int {
        if(at >= n || c[at] != '[')
        {
            return -1;
        }
        size_t j = at + 1;
        while(j < n && c[j] == '=')
        {
            ++j;
        }
        return j < n && c[j] == '[' ? static_cast<int>(j - at - 1) : -1;
    };
    // End of the long bracket opened at i with level k (index after "]" "=" * k "]"), or n.
    const auto longEnd = [&](size_t at, int k) -> size_t {
        const std::string close = "]" + std::string(static_cast<size_t>(k), '=') + "]";
        const size_t e = c.find(close, at + static_cast<size_t>(k) + 2);
        return e == std::string::npos ? n : e + close.size();
    };
    const auto word
        = [](char ch) { return std::isalnum(static_cast<unsigned char>(ch)) || ch == '_'; };
    static const std::array<const char*, 1> s_ops3 = {"..."};
    static const std::array<const char*, 9> s_ops2
        = {"..", "==", "~=", "<=", ">=", "<<", ">>", "//", "::"};
    while(i < n)
    {
        const char ch = c[i];
        if(std::isspace(static_cast<unsigned char>(ch)) != 0)
        {
            ++i;
            continue;
        }
        if(ch == '-' && i + 1 < n && c[i + 1] == '-')
        {
            const int k = longOpen(i + 2);
            if(k >= 0)
            {
                i = longEnd(i + 2, k);
            }
            else
            {
                while(i < n && c[i] != '\n')
                {
                    ++i;
                }
            }
            continue;
        }
        const size_t start = i;
        if(const int k = longOpen(i); k >= 0)
        {
            i = longEnd(i, k);
        }
        else if(ch == '"' || ch == '\'')
        {
            ++i;
            while(i < n && c[i] != ch)
            {
                i += c[i] == '\\' ? 2 : 1;
            }
            i = std::min(n, i + 1);
        }
        else if((std::isdigit(static_cast<unsigned char>(ch)) != 0)
                || (ch == '.' && i + 1 < n
                    && (std::isdigit(static_cast<unsigned char>(c[i + 1])) != 0)))
        {
            // Numerals: digits, letters (hex, exponent markers), '.', and a sign right after an exponent marker.
            const bool hex = ch == '0' && i + 1 < n && (c[i + 1] == 'x' || c[i + 1] == 'X');
            ++i;
            while(i < n)
            {
                const char d = c[i];
                const bool expo = hex ? (d == 'p' || d == 'P') : (d == 'e' || d == 'E');
                if(expo && i + 1 < n && (c[i + 1] == '+' || c[i + 1] == '-'))
                {
                    i += 2;
                }
                else if(word(d) || d == '.')
                {
                    ++i;
                }
                else
                {
                    break;
                }
            }
        }
        else if(word(ch))
        {
            while(i < n && word(c[i]))
            {
                ++i;
            }
        }
        else
        {
            size_t len = 1;
            for(const char* o : s_ops3)
            {
                if(c.compare(i, 3, o) == 0)
                {
                    len = 3;
                }
            }
            if(len == 1)
            {
                for(const char* o : s_ops2)
                {
                    if(c.compare(i, 2, o) == 0)
                    {
                        len = 2;
                    }
                }
            }
            i += len;
        }
        out.append(c, start, i - start);
        out += ' ';
    }
    return out;
}

std::vector<std::string> scanImports(const std::string& code)
{
    static const std::regex s_re(R"(jitkc\s*\.\s*import\s*\(?\s*["']([A-Za-z0-9_.]+)["'])");
    std::vector<std::string> names;
    for(auto it = std::sregex_iterator(code.begin(), code.end(), s_re);
        it != std::sregex_iterator();
        ++it)
    {
        names.push_back((*it)[1].str());
    }
    return names;
}

bool validModuleName(const std::string& name)
{
    static const std::regex s_re(R"([A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*)");
    return std::regex_match(name, s_re);
}

namespace
{

bool readText(const fs::path& p, std::string& out)
{
    std::error_code ec;
    if(!fs::is_regular_file(p, ec))
    {
        return false;
    }
    const std::ifstream f(p, std::ios::binary);
    if(!f)
    {
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    // A CRLF module (or VERSION) reads as its LF form (core/line_endings.h).
    out = withLfLineEndings(ss.str());
    return true;
}

// "a.b.c" -> "a/b/c.lua"
fs::path relPath(const std::string& dotted)
{
    fs::path p;
    size_t pos = 0;
    while(true)
    {
        const size_t dot = dotted.find('.', pos);
        const std::string part
            = dotted.substr(pos, dot == std::string::npos ? std::string::npos : dot - pos);
        if(dot == std::string::npos)
        {
            return p / (part + ".lua");
        }
        p /= part;
        pos = dot + 1;
    }
}

} // namespace

static std::string trimmed(const std::string& s)
{
    const size_t a = s.find_first_not_of(" \t\r\n");
    const size_t b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

std::string resolveModules(const std::string& code, const ModuleSearch& search, ModuleSet& out)
{
    out = ModuleSet{};
    // Size limits (core/input_limits.h): each module file, all of them together, and their number.
    std::string limitErr;
    const InputLimits limits = inputLimits(limitErr);
    if(!limitErr.empty())
    {
        return limitErr;
    }
    std::string over; // the diagnostic for a module file over its limit
    const auto readModule = [&](const fs::path& p, std::string& text) {
        std::error_code ec;
        if(!fs::is_regular_file(p, ec))
        {
            return false;
        }
        const std::uintmax_t size = fs::file_size(p, ec);
        if(ec)
        {
            return false;
        }
        if(size > limits.module)
        {
            over = inputLimitDiagnostic(
                "module", "module file " + proc::pathToUtf8(p), size, limits.module);
            return false;
        }
        return readText(p, text);
    };
    uint64_t totalBytes = 0;
    const auto admit = [&](const Module& m) -> std::string {
        totalBytes += m.text.size();
        if(out.found.size() + 1 > limits.moduleCount)
        {
            return inputLimitDiagnostic("module_count",
                                        "the number of modules the kernel imports (with " + m.name
                                            + ")",
                                        out.found.size() + 1,
                                        limits.moduleCount);
        }
        if(totalBytes > limits.modulesTotal)
        {
            return inputLimitDiagnostic("modules",
                                        "the modules the kernel imports (with " + m.name + ")",
                                        totalBytes,
                                        limits.modulesTotal);
        }
        return {};
    };
    // Search paths are UTF-8 (the C API's path convention), decoded once.
    const std::string stdDir = search.stdDir.empty() ? defaultStdDir() : search.stdDir;
    const bool embeddedStd = stdDir.empty();
    const fs::path stdRoot = proc::pathFromUtf8(stdDir);
    const fs::path bundleRoot = proc::pathFromUtf8(search.bundleDir);
    if(embeddedStd)
    {
        out.stdVersion
            = (embeddedStdFile("VERSION") != nullptr) ? trimmed(*embeddedStdFile("VERSION")) : "";
    }
    else if(std::string v; readText(stdRoot / "VERSION", v))
    {
        out.stdVersion = trimmed(v);
    }
    // A bundle with digests (jitkc hipdnn): its modules win, and only with their recorded digest.
    std::map<std::string, std::string> pinned;
    if(!search.bundleDir.empty())
    {
        const fs::path dj = bundleRoot / BUNDLE_DIGESTS;
        std::error_code ec;
        if(fs::exists(dj, ec))
        {
            std::string text;
            nlohmann::json j = readModule(dj, text) && jsonNestingError(text, "").empty()
                                   ? nlohmann::json::parse(text, nullptr, false)
                                   : nlohmann::json();
            if(!over.empty())
            {
                return over;
            }
            if(!j.is_object() || !j.contains("modules") || !j["modules"].is_object())
            {
                return "module bundle " + proc::pathToUtf8(dj)
                       + ": not a digest list ({\"modules\": {name: digest}})";
            }
            for(const auto& [name, dg] : j["modules"].items())
            {
                if(!dg.is_string() || !validModuleName(name))
                {
                    return "module bundle " + proc::pathToUtf8(dj) + ": bad entry '" + name + "'";
                }
                pinned[name] = dg.get<std::string>();
            }
            if(j.contains("std_version") && j["std_version"].is_string())
            {
                for(const auto& [name, dg] : pinned)
                {
                    if(name.starts_with("std."))
                    {
                        out.stdVersion = j["std_version"].get<std::string>();
                        break;
                    }
                }
            }
        }
    }
    std::vector<std::string> todo = scanImports(code);
    while(!todo.empty())
    {
        std::string name = todo.back();
        todo.pop_back();
        if(name == "std")
        { // jitkc.import("std") is std/version.lua (the library's version table)
            name = "std.version";
        }
        if((out.found.contains(name)) || (out.missing.contains(name)) || !validModuleName(name))
        {
            continue;
        }
        std::vector<fs::path> candidates;
        std::string embeddedMiss;
        Module m;
        m.name = name;
        if(const auto pin = pinned.find(name); pin != pinned.end())
        {
            const bool isStd = name.starts_with("std.");
            const fs::path rel = isStd ? fs::path("std") / relPath(name.substr(4)) : relPath(name);
            const fs::path file = bundleRoot / rel;
            m.chunk = rel.generic_string();
            if(!readModule(file, m.text))
            {
                if(!over.empty())
                {
                    return over;
                }
                return "module bundle: " + name + " is listed in " + BUNDLE_DIGESTS + " but "
                       + proc::pathToUtf8(file) + " is missing";
            }
            if(moduleDigest(m.text) != pin->second)
            {
                return "module bundle: " + proc::pathToUtf8(file) + " does not have the digest "
                       + BUNDLE_DIGESTS + " records for " + name + " (" + pin->second
                       + ", the file has " + moduleDigest(m.text)
                       + "): the bundle was edited or is torn; rebuild it with jitkc hipdnn";
            }
            m.path = proc::pathToUtf8(file);
            for(const std::string& nm : scanImports(m.text))
            {
                todo.push_back(nm);
            }
            if(auto e = admit(m); !e.empty())
            {
                return e;
            }
            out.found[name] = std::move(m);
            continue;
        }
        if(name.starts_with("std.") && embeddedStd)
        {
            const fs::path rel = relPath(name.substr(4));
            m.chunk = (fs::path("std") / rel).generic_string();
            if(const std::string* t = embeddedStdFile(rel.generic_string()))
            {
                m.text = *t;
                m.path = "embedded:" + m.chunk;
                for(const std::string& nm : scanImports(m.text))
                {
                    todo.push_back(nm);
                }
                if(auto e = admit(m); !e.empty())
                {
                    return e;
                }
                out.found[name] = std::move(m);
                continue;
            }
            // Not in the embedded std: a legacy bundle (without digests) may still have it.
            embeddedMiss = "the embedded std (" + m.chunk + ")";
            if(!search.bundleDir.empty())
            {
                candidates.push_back(bundleRoot / "std" / rel);
            }
        }
        else if(name.starts_with("std."))
        {
            const fs::path rel = relPath(name.substr(4));
            candidates.push_back(stdRoot / rel);
            if(!search.bundleDir.empty())
            {
                candidates.push_back(bundleRoot / "std" / rel);
            }
            m.chunk = (fs::path("std") / rel).generic_string();
        }
        else
        {
            for(const std::string& root : search.roots)
            {
                candidates.push_back(proc::pathFromUtf8(root) / relPath(name));
            }
            if(!search.bundleDir.empty())
            {
                candidates.push_back(bundleRoot / relPath(name));
            }
            m.chunk
                = relPath(name).generic_string(); // short and root-independent: "diagmod/good.lua"
        }
        bool ok = false;
        for(const fs::path& c : candidates)
        {
            if(readModule(c, m.text))
            {
                m.path = proc::pathToUtf8(c);
                ok = true;
                break;
            }
            if(!over.empty())
            {
                return over;
            }
        }
        if(!ok)
        {
            std::string where = embeddedMiss;
            for(const fs::path& c : candidates)
            {
                where += (where.empty() ? "" : ", ") + proc::pathToUtf8(c);
            }
            if(!name.starts_with("std.") && search.roots.empty())
            {
                std::string msg
                    = "no module search roots for non-std names (descriptor \"module_paths\" or "
                      "the context's module paths)";
                if(!where.empty())
                {
                    msg += "; module bundle: ";
                    msg += where;
                }
                where = std::move(msg);
            }
            out.missing[name] = where;
            continue;
        }
        for(const std::string& n : scanImports(m.text))
        {
            todo.push_back(n);
        }
        if(auto e = admit(m); !e.empty())
        {
            return e;
        }
        out.found[name] = std::move(m);
    }
    return {};
}

} // namespace jitkc
