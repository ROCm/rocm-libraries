// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Bounded ELF64 note + msgpack reader for AMDGPU code object metadata (no LLVM, no comgr).
#include "codegen/amdgpu_metadata.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>

namespace jitkc::codegen
{

namespace
{

constexpr uint16_t ELF_EM_AMDGPU = 224;
constexpr uint32_t ELF_PT_NOTE = 4;
constexpr uint32_t ELF_SHT_NOTE = 7;
constexpr uint32_t ELF_NT_AMDGPU_METADATA = 32;
constexpr int MAX_DEPTH
    = 64; // metadata is map -> kernels array -> kernel map -> args array -> arg map
constexpr size_t MAX_NODES = 1u << 20;

// Little-endian loads; callers check bounds first.
uint64_t le(const uint8_t* p, int n)
{
    uint64_t v = 0;
    for(int i = n - 1; i >= 0; --i)
    {
        v = (v << 8) | p[i];
    }
    return v;
}
uint64_t be(const uint8_t* p, int n)
{
    uint64_t v = 0;
    for(int i = 0; i < n; ++i)
    {
        v = (v << 8) | p[i];
    }
    return v;
}

// [off, off + len) lies inside [0, size), without overflow.
bool inside(uint64_t off, uint64_t len, size_t size)
{
    return off <= size && len <= size - off;
}

// comgr's string for a scalar becomes a JSON integer when it is 1-18 decimal digits
// (jitkc's comgr.cpp toJson rule, kept so artifact metadata is unchanged).
nlohmann::json scalar(std::string s)
{
    if(!s.empty() && s.size() < 19 && s.find_first_not_of("0123456789") == std::string::npos)
    {
        return std::stoll(s);
    }
    return s;
}

// llvm::raw_ostream << double (llvm::write_double, FloatStyle::Exponent, precision 6).
std::string floatString(double d)
{
    if(std::isnan(d))
    {
        return "nan";
    }
    if(std::isinf(d))
    {
        return d < 0 ? "-INF" : "INF";
    }
    std::array<char, 64> buf{};
    std::snprintf(buf.data(), buf.size(), "%.6e", d);
    return buf.data();
}

class MsgPack
{
public:
    MsgPack(const uint8_t* p, size_t n)
        : _p(p)
        , _n(n)
    {
    }

    std::string parse(nlohmann::json& out)
    {
        if(auto e = value(out, 0); !e.empty())
        {
            return e;
        }
        if(_pos != _n)
        {
            return "metadata note: " + std::to_string(_n - _pos)
                   + " trailing bytes after the msgpack document";
        }
        return {};
    }

private:
    bool need(size_t k) const
    {
        return k <= _n - _pos;
    }
    std::string truncated() const
    {
        return "metadata note: msgpack truncated at byte " + std::to_string(_pos);
    }

    // A scalar's comgr string (DocNode::toString, booleans as "1"/"0"), or a container.
    std::string value(nlohmann::json& out, int depth)
    {
        if(depth > MAX_DEPTH)
        {
            return "metadata note: msgpack nested deeper than " + std::to_string(MAX_DEPTH);
        }
        if(++_nodes > MAX_NODES)
        {
            return "metadata note: msgpack has more than " + std::to_string(MAX_NODES) + " nodes";
        }
        if(!need(1))
        {
            return truncated();
        }
        const uint8_t t = _p[_pos++];
        const auto uintOf = [&](int bytes, uint64_t& v) {
            if(!need(bytes))
            {
                return false;
            }
            v = be(_p + _pos, bytes);
            _pos += bytes;
            return true;
        };
        if(t <= 0x7f)
        {
            out = scalar(std::to_string(t));
            return {};
        }
        if(t >= 0xe0)
        {
            out = scalar(std::to_string(static_cast<int>(static_cast<int8_t>(t))));
            return {};
        }
        if(t >= 0x80 && t <= 0x8f)
        {
            return map(t & 0x0f, out, depth);
        }
        if(t >= 0x90 && t <= 0x9f)
        {
            return array(t & 0x0f, out, depth);
        }
        if(t >= 0xa0 && t <= 0xbf)
        {
            return str(t & 0x1f, out);
        }
        uint64_t v = 0;
        switch(t)
        {
        case 0xc0:
            out = scalar("");
            return {};
        case 0xc2:
            out = scalar("0");
            return {};
        case 0xc3:
            out = scalar("1");
            return {};
        case 0xca: // float32
            if(!uintOf(4, v))
            {
                return truncated();
            }
            {
                auto bits = static_cast<uint32_t>(v);
                float f;
                std::memcpy(&f, &bits, 4);
                out = scalar(floatString(f));
            }
            return {};
        case 0xcb: // float64
            if(!uintOf(8, v))
            {
                return truncated();
            }
            {
                double d;
                std::memcpy(&d, &v, 8);
                out = scalar(floatString(d));
            }
            return {};
        case 0xcc:
        case 0xcd:
        case 0xce:
        case 0xcf:
            if(!uintOf(1 << (t - 0xcc), v))
            {
                return truncated();
            }
            out = scalar(std::to_string(v));
            return {};
        case 0xd0:
        case 0xd1:
        case 0xd2:
        case 0xd3:
        {
            const int bytes = 1 << (t - 0xd0);
            if(!uintOf(bytes, v))
            {
                return truncated();
            }
            const int64_t s = bytes == 8 ? static_cast<int64_t>(v)
                                         : static_cast<int64_t>(v << (64 - 8 * bytes))
                                               >> (64 - 8 * bytes); // sign-extend
            out = scalar(std::to_string(s));
            return {};
        }
        case 0xd9:
        case 0xda:
        case 0xdb:
            if(!uintOf(1 << (t - 0xd9), v))
            {
                return truncated();
            }
            return str(v, out);
        case 0xdc:
        case 0xdd:
            if(!uintOf(t == 0xdc ? 2 : 4, v))
            {
                return truncated();
            }
            return array(v, out, depth);
        case 0xde:
        case 0xdf:
            if(!uintOf(t == 0xde ? 2 : 4, v))
            {
                return truncated();
            }
            return map(v, out, depth);
        default:
            // bin, ext, fixext and the reserved 0xc1: AMDGPU metadata uses none of them.
            return "metadata note: unsupported msgpack type 0x" + hex(t) + " at byte "
                   + std::to_string(_pos - 1);
        }
    }

    std::string str(uint64_t len, nlohmann::json& out)
    {
        if(!need(len))
        {
            return truncated();
        }
        out = scalar(
            std::string(reinterpret_cast<const char*>(_p + _pos), static_cast<size_t>(len)));
        _pos += static_cast<size_t>(len);
        return {};
    }

    std::string array(uint64_t count, nlohmann::json& out, int depth)
    {
        if(!need(count))
        { // every element takes at least one byte
            return truncated();
        }
        out = nlohmann::json::array();
        for(uint64_t i = 0; i < count; ++i)
        {
            nlohmann::json e;
            if(auto err = value(e, depth + 1); !err.empty())
            {
                return err;
            }
            out.push_back(std::move(e));
        }
        return {};
    }

    std::string map(uint64_t count, nlohmann::json& out, int depth)
    {
        if(count > (_n - _pos) / 2)
        { // every entry takes at least two bytes
            return truncated();
        }
        out = nlohmann::json::object();
        std::set<std::string> seen;
        for(uint64_t i = 0; i < count; ++i)
        {
            nlohmann::json k;
            nlohmann::json v;
            if(auto err = value(k, depth + 1); !err.empty())
            {
                return err;
            }
            if(k.is_object() || k.is_array())
            {
                return "metadata note: msgpack map key is not a scalar";
            }
            const std::string key = k.is_string() ? k.get<std::string>() : k.dump();
            // LLVM's msgpack reader (and so comgr) rejects a duplicate key; so does this one, also when
            // two keys of different msgpack types share one string.
            if(!seen.insert(key).second)
            {
                return "metadata note: duplicate msgpack map key '" + key + "'";
            }
            if(auto err = value(v, depth + 1); !err.empty())
            {
                return err;
            }
            out[key] = std::move(v);
        }
        return {};
    }

    static std::string hex(uint8_t b)
    {
        const char* d = "0123456789abcdef";
        return {d[b >> 4], d[b & 15]};
    }

    const uint8_t* _p;
    size_t _n;
    size_t _pos = 0;
    size_t _nodes = 0;
};

// Walks the notes in [off, off + len) (bounds-checked by the caller); collects AMDGPU metadata descs.
std::string scanNotes(const uint8_t* data,
                      uint64_t off,
                      uint64_t len,
                      uint64_t align,
                      std::vector<std::pair<uint64_t, uint64_t>>& found)
{
    // ELF note alignment is 4 or 8 (LLVM accepts 0 and 1 as 4).
    if(align <= 1)
    {
        align = 4;
    }
    if(align != 4 && align != 8)
    {
        return "metadata note: note alignment " + std::to_string(align) + " is not 4 or 8";
    }
    const auto alignUp = [&](uint64_t x) { return (x + align - 1) & ~(align - 1); };
    uint64_t pos = 0;
    while(pos < len)
    {
        if(len - pos < 12)
        {
            return "metadata note: truncated note header";
        }
        const uint8_t* h = data + off + pos;
        const uint64_t namesz = le(h, 4);
        const uint64_t descsz = le(h + 4, 4);
        const uint64_t type = le(h + 8, 4);
        const uint64_t nameOff = pos + 12;
        const uint64_t descOff = alignUp(nameOff + namesz);
        const uint64_t next = alignUp(descOff + descsz);
        if(descOff > len || descsz > len - descOff)
        {
            return "metadata note: note extends past its segment";
        }
        const char* name = reinterpret_cast<const char*>(data + off + nameOff);
        if(type == ELF_NT_AMDGPU_METADATA && namesz == 7 && std::memcmp(name, "AMDGPU", 7) == 0)
        {
            found.emplace_back(off + descOff, descsz);
        }
        if(next <= pos)
        {
            break;
        }
        pos = next;
    }
    return {};
}

} // namespace

std::string readElfHeader(const uint8_t* data, size_t size, ElfInfo& info)
{
    if((data == nullptr) || size < 64)
    {
        return "code object: shorter than an ELF64 header";
    }
    if(std::memcmp(data,
                   "\x7f"
                   "ELF",
                   4)
       != 0)
    {
        return "code object: not an ELF file";
    }
    if(data[4] != 2 || data[5] != 1)
    {
        return "code object: not ELF64 little-endian";
    }
    if(le(data + 18, 2) != ELF_EM_AMDGPU)
    {
        return "code object: not an AMDGPU ELF (e_machine " + std::to_string(le(data + 18, 2))
               + ")";
    }
    info.abiVersion = data[8];
    info.type = static_cast<uint16_t>(le(data + 16, 2));
    info.flags = static_cast<uint32_t>(le(data + 48, 4));
    return {};
}

std::string readMetadata(const uint8_t* data, size_t size, nlohmann::json& root)
{
    ElfInfo info;
    if(auto e = readElfHeader(data, size, info); !e.empty())
    {
        return e;
    }
    std::vector<std::pair<uint64_t, uint64_t>> found;
    // Program headers first (a linked code object), then section headers (a relocatable), as comgr does.
    const uint64_t phoff = le(data + 32, 8);
    const uint64_t phentsize = le(data + 54, 2);
    const uint64_t phnum = le(data + 56, 2);
    if(phnum != 0u)
    {
        if(phentsize < 56 || !inside(phoff, phentsize * phnum, size))
        {
            return "code object: program header table out of bounds";
        }
        for(uint64_t i = 0; i < phnum; ++i)
        {
            const uint8_t* ph = data + phoff + i * phentsize;
            if(le(ph, 4) != ELF_PT_NOTE)
            {
                continue;
            }
            const uint64_t off = le(ph + 8, 8);
            const uint64_t filesz = le(ph + 32, 8);
            const uint64_t align = le(ph + 48, 8);
            if(!inside(off, filesz, size))
            {
                return "code object: PT_NOTE segment out of bounds";
            }
            if(auto e = scanNotes(data, off, filesz, align, found); !e.empty())
            {
                return e;
            }
        }
    }
    if(found.empty())
    {
        const uint64_t shoff = le(data + 40, 8);
        const uint64_t shentsize = le(data + 58, 2);
        const uint64_t shnum = le(data + 60, 2);
        if(shnum != 0u)
        {
            if(shentsize < 64 || !inside(shoff, shentsize * shnum, size))
            {
                return "code object: section header table out of bounds";
            }
            for(uint64_t i = 0; i < shnum; ++i)
            {
                const uint8_t* sh = data + shoff + i * shentsize;
                if(le(sh + 4, 4) != ELF_SHT_NOTE)
                {
                    continue;
                }
                const uint64_t off = le(sh + 24, 8);
                const uint64_t sz = le(sh + 32, 8);
                const uint64_t align = le(sh + 48, 8);
                if(!inside(off, sz, size))
                {
                    return "code object: SHT_NOTE section out of bounds";
                }
                if(auto e = scanNotes(data, off, sz, align, found); !e.empty())
                {
                    return e;
                }
            }
        }
    }
    if(found.empty())
    {
        return "code object: no AMDGPU metadata note";
    }
    if(found.size() > 4096)
    {
        return "code object: " + std::to_string(found.size()) + " AMDGPU metadata notes";
    }
    // A linked code object keeps one note per input object. Merged as comgr merges them: the first
    // note is the document; each later one must have the same amdhsa.version (and the same
    // amdhsa.printf, if both have one), and its amdhsa.kernels are appended. A note that does not
    // merge is an error here (comgr silently dropped it).
    for(size_t i = 0; i < found.size(); ++i)
    {
        nlohmann::json doc;
        MsgPack mp(data + found[i].first, static_cast<size_t>(found[i].second));
        if(auto e = mp.parse(doc); !e.empty())
        {
            return e;
        }
        if(!doc.is_object())
        {
            return "metadata note: the document is not a map";
        }
        if(i == 0)
        {
            root = std::move(doc);
            continue;
        }
        const auto from = doc.find("amdhsa.version");
        const auto to = root.find("amdhsa.version");
        const auto fromK = doc.find("amdhsa.kernels");
        const auto toK = root.find("amdhsa.kernels");
        if(from == doc.end() || to == root.end() || !from->is_array() || *from != *to
           || fromK == doc.end() || toK == root.end() || !fromK->is_array() || !toK->is_array())
        {
            return "code object: metadata notes do not merge (amdhsa.version / amdhsa.kernels "
                   "differ or are missing)";
        }
        if(const auto pf = doc.find("amdhsa.printf"); pf != doc.end())
        {
            if(const auto pt = root.find("amdhsa.printf"); pt == root.end())
            {
                root["amdhsa.printf"] = *pf;
            }
            else if(*pt != *pf)
            {
                return "code object: metadata notes have different amdhsa.printf";
            }
        }
        for(nlohmann::json& kernel : *fromK)
        {
            toK->push_back(std::move(kernel));
        }
    }
    return {};
}

std::string kernelsMetadataJson(const std::vector<uint8_t>& codeObject, std::string& out)
{
    out.clear();
    nlohmann::json root;
    if(auto e = readMetadata(codeObject.data(), codeObject.size(), root); !e.empty())
    {
        return e;
    }
    const auto it = root.find("amdhsa.kernels");
    if(it == root.end())
    {
        return {};
    }
    try
    {
        out = it->dump();
    }
    catch(const nlohmann::json::exception&)
    {
        return "metadata note: a string is not valid UTF-8";
    }
    return {};
}

} // namespace jitkc::codegen
