// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "core/modules.h"
#include "core/compiler.h"
#include "core/embedded_std.h"

#include <nlohmann/json.hpp>

#include <cctype>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>

namespace jitkc
{

namespace fs = std::filesystem;

bool ModuleSet::usesStd() const
{
    for(const auto& [name, m] : found)
        if(name.rfind("std.", 0) == 0)
            return true;
    return false;
}

std::string ModuleSet::keyText() const
{
    // Length-prefixed fields, so no name or text can forge another entry. A module enters as its Lua
    // token stream: editing a comment or the layout of a module does not re-key artifacts.
    std::string s;
    auto field = [&](const std::string& f) { s += std::to_string(f.size()) + ":" + f; };
    for(const auto& [name, m] : found)
    {
        field(name);
        field(luaTokenText(m.text));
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
        return JITKC_DEV_STD_DIR;
#endif
    return {}; // the embedded std
}

const std::string* embeddedStdFile(const std::string& rel)
{
    static const std::map<std::string, std::string> files = [] {
        std::map<std::string, std::string> m;
        for(size_t i = 0; i < embedded::kStdCount; ++i)
            m[embedded::kStd[i].path] = std::string(
                reinterpret_cast<const char*>(embedded::kStd[i].data), embedded::kStd[i].size);
        return m;
    }();
    auto it = files.find(rel);
    return it == files.end() ? nullptr : &it->second;
}

std::vector<std::string> embeddedStdFiles()
{
    std::vector<std::string> v;
    for(size_t i = 0; i < embedded::kStdCount; ++i)
        v.push_back(embedded::kStd[i].path);
    std::sort(v.begin(), v.end());
    return v;
}

std::string moduleDigest(const std::string& text)
{
    return contentKey({text});
}

std::string luaTokenText(const std::string& c)
{
    // Lua 5.4 lexical structure: comments (-- to end of line, --[==[ ... ]==]), long strings ([==[ ... ]==]),
    // quoted strings with escapes, names, numerals, and operators (longest match). Every token is copied
    // verbatim and followed by one space; comments and whitespace only separate tokens.
    std::string out;
    out.reserve(c.size());
    const size_t n = c.size();
    size_t i = 0;
    // A long bracket at i ("[", "=" * k, "["): returns k, or -1.
    auto longOpen = [&](size_t at) -> int {
        if(at >= n || c[at] != '[')
            return -1;
        size_t j = at + 1;
        while(j < n && c[j] == '=')
            ++j;
        return j < n && c[j] == '[' ? static_cast<int>(j - at - 1) : -1;
    };
    // End of the long bracket opened at i with level k (index after "]" "=" * k "]"), or n.
    auto longEnd = [&](size_t at, int k) -> size_t {
        std::string close = "]" + std::string(static_cast<size_t>(k), '=') + "]";
        size_t e = c.find(close, at + static_cast<size_t>(k) + 2);
        return e == std::string::npos ? n : e + close.size();
    };
    auto word = [](char ch) { return std::isalnum(static_cast<unsigned char>(ch)) || ch == '_'; };
    static const char* ops3[] = {"..."};
    static const char* ops2[] = {"..", "==", "~=", "<=", ">=", "<<", ">>", "//", "::"};
    while(i < n)
    {
        const char ch = c[i];
        if(std::isspace(static_cast<unsigned char>(ch)))
        {
            ++i;
            continue;
        }
        if(ch == '-' && i + 1 < n && c[i + 1] == '-')
        {
            int k = longOpen(i + 2);
            if(k >= 0)
                i = longEnd(i + 2, k);
            else
                while(i < n && c[i] != '\n')
                    ++i;
            continue;
        }
        size_t start = i;
        if(int k = longOpen(i); k >= 0)
            i = longEnd(i, k);
        else if(ch == '"' || ch == '\'')
        {
            ++i;
            while(i < n && c[i] != ch)
                i += c[i] == '\\' ? 2 : 1;
            i = std::min(n, i + 1);
        }
        else if(std::isdigit(static_cast<unsigned char>(ch))
                || (ch == '.' && i + 1 < n && std::isdigit(static_cast<unsigned char>(c[i + 1]))))
        {
            // Numerals: digits, letters (hex, exponent markers), '.', and a sign right after an exponent marker.
            const bool hex = ch == '0' && i + 1 < n && (c[i + 1] == 'x' || c[i + 1] == 'X');
            ++i;
            while(i < n)
            {
                const char d = c[i];
                const bool expo = hex ? (d == 'p' || d == 'P') : (d == 'e' || d == 'E');
                if(expo && i + 1 < n && (c[i + 1] == '+' || c[i + 1] == '-'))
                    i += 2;
                else if(word(d) || d == '.')
                    ++i;
                else
                    break;
            }
        }
        else if(word(ch))
            while(i < n && word(c[i]))
                ++i;
        else
        {
            size_t len = 1;
            for(const char* o : ops3)
                if(c.compare(i, 3, o) == 0)
                    len = 3;
            if(len == 1)
                for(const char* o : ops2)
                    if(c.compare(i, 2, o) == 0)
                        len = 2;
            i += len;
        }
        out.append(c, start, i - start);
        out += ' ';
    }
    return out;
}

std::vector<std::string> scanImports(const std::string& code)
{
    static const std::regex re(R"(jitkc\s*\.\s*import\s*\(?\s*["']([A-Za-z0-9_.]+)["'])");
    std::vector<std::string> names;
    for(auto it = std::sregex_iterator(code.begin(), code.end(), re); it != std::sregex_iterator();
        ++it)
        names.push_back((*it)[1].str());
    return names;
}

bool validModuleName(const std::string& name)
{
    static const std::regex re(R"([A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*)");
    return std::regex_match(name, re);
}

namespace
{

bool readText(const fs::path& p, std::string& out)
{
    std::error_code ec;
    if(!fs::is_regular_file(p, ec))
        return false;
    std::ifstream f(p, std::ios::binary);
    if(!f)
        return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

// "a.b.c" -> "a/b/c.lua"
fs::path relPath(const std::string& dotted)
{
    fs::path p;
    size_t pos = 0;
    while(true)
    {
        size_t dot = dotted.find('.', pos);
        std::string part
            = dotted.substr(pos, dot == std::string::npos ? std::string::npos : dot - pos);
        if(dot == std::string::npos)
            return p / (part + ".lua");
        p /= part;
        pos = dot + 1;
    }
}

} // namespace

static std::string trimmed(const std::string& s)
{
    size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

std::string resolveModules(const std::string& code, const ModuleSearch& search, ModuleSet& out)
{
    out = ModuleSet{};
    const std::string stdDir = search.stdDir.empty() ? defaultStdDir() : search.stdDir;
    const bool embeddedStd = stdDir.empty();
    if(embeddedStd)
        out.stdVersion = embeddedStdFile("VERSION") ? trimmed(*embeddedStdFile("VERSION")) : "";
    else if(std::string v; readText(fs::path(stdDir) / "VERSION", v))
        out.stdVersion = trimmed(v);
    // A bundle with digests (jitkc hipdnn): its modules win, and only with their recorded digest.
    std::map<std::string, std::string> pinned;
    if(!search.bundleDir.empty())
    {
        const fs::path dj = fs::path(search.bundleDir) / kBundleDigests;
        std::error_code ec;
        if(fs::exists(dj, ec))
        {
            std::string text;
            nlohmann::json j = readText(dj, text) ? nlohmann::json::parse(text, nullptr, false)
                                                  : nlohmann::json();
            if(!j.is_object() || !j.contains("modules") || !j["modules"].is_object())
                return "module bundle " + dj.string()
                       + ": not a digest list ({\"modules\": {name: digest}})";
            for(const auto& [name, dg] : j["modules"].items())
            {
                if(!dg.is_string() || !validModuleName(name))
                    return "module bundle " + dj.string() + ": bad entry '" + name + "'";
                pinned[name] = dg.get<std::string>();
            }
            if(j.contains("std_version") && j["std_version"].is_string())
                for(const auto& [name, dg] : pinned)
                    if(name.rfind("std.", 0) == 0)
                    {
                        out.stdVersion = j["std_version"].get<std::string>();
                        break;
                    }
        }
    }
    std::vector<std::string> todo = scanImports(code);
    while(!todo.empty())
    {
        std::string name = todo.back();
        todo.pop_back();
        if(name == "std") // jitkc.import("std") is std/version.lua (the library's version table)
            name = "std.version";
        if(out.found.count(name) || out.missing.count(name) || !validModuleName(name))
            continue;
        std::vector<fs::path> candidates;
        std::string embeddedMiss;
        Module m;
        m.name = name;
        if(auto pin = pinned.find(name); pin != pinned.end())
        {
            const bool isStd = name.rfind("std.", 0) == 0;
            const fs::path rel = isStd ? fs::path("std") / relPath(name.substr(4)) : relPath(name);
            const fs::path file = fs::path(search.bundleDir) / rel;
            m.chunk = rel.generic_string();
            if(!readText(file, m.text))
                return "module bundle: " + name + " is listed in " + kBundleDigests + " but "
                       + file.string() + " is missing";
            if(moduleDigest(m.text) != pin->second)
                return "module bundle: " + file.string() + " does not have the digest "
                       + kBundleDigests + " records for " + name + " (" + pin->second
                       + ", the file has " + moduleDigest(m.text)
                       + "): the bundle was edited or is torn; rebuild it with jitkc hipdnn";
            m.path = file.string();
            for(const std::string& nm : scanImports(m.text))
                todo.push_back(nm);
            out.found[name] = std::move(m);
            continue;
        }
        if(name.rfind("std.", 0) == 0 && embeddedStd)
        {
            const fs::path rel = relPath(name.substr(4));
            m.chunk = (fs::path("std") / rel).generic_string();
            if(const std::string* t = embeddedStdFile(rel.generic_string()))
            {
                m.text = *t;
                m.path = "embedded:" + m.chunk;
                for(const std::string& nm : scanImports(m.text))
                    todo.push_back(nm);
                out.found[name] = std::move(m);
                continue;
            }
            // Not in the embedded std: a legacy bundle (without digests) may still have it.
            embeddedMiss = "the embedded std (" + m.chunk + ")";
            if(!search.bundleDir.empty())
                candidates.push_back(fs::path(search.bundleDir) / "std" / rel);
        }
        else if(name.rfind("std.", 0) == 0)
        {
            fs::path rel = relPath(name.substr(4));
            candidates.push_back(fs::path(stdDir) / rel);
            if(!search.bundleDir.empty())
                candidates.push_back(fs::path(search.bundleDir) / "std" / rel);
            m.chunk = (fs::path("std") / rel).generic_string();
        }
        else
        {
            for(const std::string& root : search.roots)
                candidates.push_back(fs::path(root) / relPath(name));
            if(!search.bundleDir.empty())
                candidates.push_back(fs::path(search.bundleDir) / relPath(name));
            m.chunk
                = relPath(name).generic_string(); // short and root-independent: "diagmod/good.lua"
        }
        bool ok = false;
        for(const fs::path& c : candidates)
            if(readText(c, m.text))
            {
                m.path = c.string();
                ok = true;
                break;
            }
        if(!ok)
        {
            std::string where = embeddedMiss;
            for(const fs::path& c : candidates)
                where += (where.empty() ? "" : ", ") + c.string();
            if(name.rfind("std.", 0) != 0 && search.roots.empty())
                where = "no module search roots for non-std names (descriptor \"module_paths\" or "
                        "the context's module paths)"
                        + (where.empty() ? std::string() : "; module bundle: " + where);
            out.missing[name] = where;
            continue;
        }
        for(const std::string& n : scanImports(m.text))
            todo.push_back(n);
        out.found[name] = std::move(m);
    }
    return {};
}

} // namespace jitkc
