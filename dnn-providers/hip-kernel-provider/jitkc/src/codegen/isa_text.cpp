// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// The ISA side output (isa_text.h): the code object's functions disassembled with LLVM's disassembler
// (llvm-c/Disassembler.h), compared with the compiler's listing, and the text a compile emits.
#include "codegen/isa_text.h"

#include "codegen/amdgpu_metadata.h"
#include "core/env.h"
#include "desc/descriptor.h"

#include <llvm-c/Disassembler.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <map>
#include <set>
#include <string_view>
#include <utility>

namespace jitkc::codegen::isa
{

namespace
{

constexpr uint32_t SHT_SYMTAB = 2;
constexpr uint32_t SHT_DYNSYM = 11;
constexpr uint64_t SHF_EXECINSTR = 0x4;
constexpr unsigned STT_OBJECT = 1;
constexpr unsigned STT_FUNC = 2;
constexpr size_t KD_BYTES = 64;
constexpr size_t MAX_SYMBOLS = 1u << 20;

uint64_t le(const uint8_t* p, int n)
{
    uint64_t v = 0;
    for(int i = n - 1; i >= 0; --i)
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

std::string hex(uint64_t v)
{
    std::array<char, 24> b{};
    const auto r = std::to_chars(b.data(), b.data() + b.size(), v, 16);
    return {b.data(), r.ptr};
}

struct Section
{
    uint32_t type = 0;
    uint64_t flags = 0, addr = 0, offset = 0, size = 0;
    uint32_t link = 0;
    uint64_t entsize = 0;
};

struct ObjectInfo
{
    std::vector<Function> functions;
    std::map<std::string, std::vector<uint8_t>> kernelDescriptors; // "<kernel>" -> its 64 bytes
};

// Function and kernel-descriptor symbols of the code object, with each function's bytes.
std::string readObject(const std::vector<uint8_t>& co,
                       std::vector<std::pair<Function, std::vector<uint8_t>>>& functions,
                       std::map<std::string, std::vector<uint8_t>>& kds)
{
    const uint8_t* d = co.data();
    const size_t n = co.size();
    ElfInfo info;
    if(auto e = readElfHeader(d, n, info); !e.empty())
    {
        return e;
    }
    const uint64_t shoff = le(d + 0x28, 8);
    const uint64_t shentsize = le(d + 0x3A, 2);
    const uint64_t shnum = le(d + 0x3C, 2);
    if(shentsize != 64 || !inside(shoff, shnum * 64, n))
    {
        return "code object: section headers outside the file";
    }
    std::vector<Section> secs(shnum);
    for(uint64_t i = 0; i < shnum; ++i)
    {
        const uint8_t* h = d + shoff + i * 64;
        secs[i] = {.type = static_cast<uint32_t>(le(h + 4, 4)),
                   .flags = le(h + 8, 8),
                   .addr = le(h + 16, 8),
                   .offset = le(h + 24, 8),
                   .size = le(h + 32, 8),
                   .link = static_cast<uint32_t>(le(h + 40, 4)),
                   .entsize = le(h + 56, 8)};
    }
    const Section* symtab = nullptr;
    for(const uint32_t want : {SHT_SYMTAB, SHT_DYNSYM})
    {
        for(const Section& s : secs)
        {
            if(symtab == nullptr && s.type == want)
            {
                symtab = &s;
            }
        }
    }
    if(symtab == nullptr)
    {
        return "code object: no symbol table";
    }
    if(symtab->entsize != 24 || symtab->link >= secs.size()
       || !inside(symtab->offset, symtab->size, n) || symtab->size / 24 > MAX_SYMBOLS)
    {
        return "code object: malformed symbol table";
    }
    const Section& strtab = secs[symtab->link];
    if(!inside(strtab.offset, strtab.size, n))
    {
        return "code object: string table outside the file";
    }
    const auto name = [&](uint64_t off) -> std::string {
        if(off >= strtab.size)
        {
            return {};
        }
        const char* p = reinterpret_cast<const char*>(d + strtab.offset + off);
        const size_t max = strtab.size - off;
        return {p, std::find(p, p + max, '\0')};
    };
    std::set<uint64_t> seen;
    for(uint64_t i = 0; i < symtab->size / 24; ++i)
    {
        const uint8_t* s = d + symtab->offset + i * 24;
        const unsigned type = s[4] & 0xF;
        const uint64_t shndx = le(s + 6, 2);
        const uint64_t value = le(s + 8, 8);
        const uint64_t size = le(s + 16, 8);
        if((type != STT_FUNC && type != STT_OBJECT) || shndx == 0 || shndx >= secs.size()
           || size == 0)
        {
            continue;
        }
        const Section& sec = secs[shndx];
        if(value < sec.addr || value - sec.addr > sec.size || size > sec.size - (value - sec.addr)
           || !inside(sec.offset + (value - sec.addr), size, n))
        {
            return "code object: symbol outside its section";
        }
        const uint8_t* at = d + sec.offset + (value - sec.addr);
        std::string nm = name(le(s, 4));
        if(type == STT_FUNC && (sec.flags & SHF_EXECINSTR) != 0 && seen.insert(value).second)
        {
            Function f;
            f.name = std::move(nm);
            f.address = value;
            functions.emplace_back(std::move(f), std::vector<uint8_t>(at, at + size));
        }
        else if(type == STT_OBJECT && size == KD_BYTES && nm.size() > 3 && nm.ends_with(".kd"))
        {
            kds[nm.substr(0, nm.size() - 3)] = std::vector<uint8_t>(at, at + size);
        }
    }
    std::ranges::sort(
        functions, [](const auto& a, const auto& b) { return a.first.address < b.first.address; });
    return {};
}

// One instruction's text: tabs to spaces, runs of spaces to one, comments ("//", ";") dropped, trimmed.
std::string normalize(std::string_view s)
{
    if(const size_t c = s.find("//"); c != std::string_view::npos)
    {
        s = s.substr(0, c);
    }
    if(const size_t c = s.find(';'); c != std::string_view::npos)
    {
        s = s.substr(0, c);
    }
    std::string out;
    for(const char ch : s)
    {
        const bool space = ch == ' ' || ch == '\t' || ch == '\r';
        if(space)
        {
            if(!out.empty() && out.back() != ' ')
            {
                out += ' ';
            }
        }
        else
        {
            out += ch;
        }
    }
    while(!out.empty() && out.back() == ' ')
    {
        out.pop_back();
    }
    return out;
}

// A SOPP branch: s_branch and s_cbranch_* take one operand, the target.
bool isBranch(std::string_view inst)
{
    return inst.starts_with("s_branch ") || inst.starts_with("s_cbranch_");
}

std::string_view mnemonicOf(std::string_view inst)
{
    return inst.substr(0, inst.find(' '));
}

std::string_view operandOf(std::string_view inst)
{
    const size_t sp = inst.find(' ');
    return sp == std::string_view::npos ? std::string_view() : inst.substr(sp + 1);
}

// The target address of a disassembled branch whose operand is its 16-bit field (the disassembler prints
// the field when it has no symbols): pc + 4 + 4 * simm16.
bool branchTarget(std::string_view operand, uint64_t pc, uint64_t& target)
{
    int64_t v = 0;
    const auto r = std::from_chars(operand.data(), operand.data() + operand.size(), v);
    if(r.ec != std::errc() || r.ptr != operand.data() + operand.size() || v < -32768 || v > 65535)
    {
        return false;
    }
    const int64_t simm = v > 32767 ? v - 65536 : v;
    target = static_cast<uint64_t>(static_cast<int64_t>(pc) + 4 + simm * 4);
    return true;
}

std::string disassembleFunctions(const std::vector<std::pair<Function, std::vector<uint8_t>>>& in,
                                 const std::string& triple,
                                 const std::string& cpu,
                                 std::vector<Function>& out)
{
    LLVMDisasmContextRef dc = LLVMCreateDisasmCPUFeatures(
        triple.c_str(), cpu.c_str(), "", nullptr, 0, nullptr, nullptr);
    if(dc == nullptr)
    {
        return "isa: no disassembler for " + triple + " " + cpu;
    }
    std::array<char, 1024> buf{};
    for(const auto& [proto, bytes] : in)
    {
        Function f = proto;
        std::vector<int64_t> targets; // per instruction: a branch's target address, else -1
        size_t off = 0;
        while(off < bytes.size())
        {
            const uint64_t pc = f.address + off;
            buf[0] = '\0';
            size_t len = LLVMDisasmInstruction(dc,
                                               const_cast<uint8_t*>(bytes.data() + off),
                                               bytes.size() - off,
                                               pc,
                                               buf.data(),
                                               buf.size());
            std::string inst;
            if(len == 0)
            {
                len = std::min<size_t>(4, bytes.size() - off);
                const auto w = static_cast<uint32_t>(le(bytes.data() + off, static_cast<int>(len)));
                f.words.push_back(w);
                inst = ".long 0x" + hex(w);
            }
            else
            {
                inst = normalize(buf.data());
            }
            int64_t t = -1;
            uint64_t target = 0;
            if(isBranch(inst) && branchTarget(operandOf(inst), pc, target))
            {
                t = static_cast<int64_t>(target);
            }
            f.addresses.push_back(pc);
            f.insts.push_back(std::move(inst));
            targets.push_back(t);
            off += len;
        }
        for(size_t i = 0; i < f.insts.size(); ++i)
        {
            if(targets[i] < 0)
            {
                continue;
            }
            const auto it = std::ranges::find(f.addresses, static_cast<uint64_t>(targets[i]));
            const std::string to = it != f.addresses.end()
                                       ? "@" + std::to_string(it - f.addresses.begin())
                                       : "@0x" + hex(static_cast<uint64_t>(targets[i]));
            f.insts[i] = std::string(mnemonicOf(f.insts[i])) + " " + to;
        }
        out.push_back(std::move(f));
    }
    LLVMDisasmDispose(dc);
    return {};
}

std::vector<std::string_view> lines(std::string_view text)
{
    std::vector<std::string_view> out;
    size_t pos = 0;
    while(pos <= text.size())
    {
        const size_t nl = text.find('\n', pos);
        const size_t end = nl == std::string_view::npos ? text.size() : nl;
        out.push_back(text.substr(pos, end - pos));
        if(nl == std::string_view::npos)
        {
            break;
        }
        pos = nl + 1;
    }
    return out;
}

bool identChar(char c)
{
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'
           || c == '.' || c == '$';
}

// "name:" at the start of a line (a label), or empty.
std::string_view labelOf(std::string_view line)
{
    size_t i = 0;
    while(i < line.size() && identChar(line[i]))
    {
        ++i;
    }
    if(i == 0 || i >= line.size() || line[i] != ':')
    {
        return {};
    }
    return line.substr(0, i);
}

// An integer operand token (decimal, 0x hex, either signed) as the value of its field: the listing and the
// disassembler print some fields differently (-1 against 0xffff for a 16-bit field). Other text unchanged.
std::string canonicalInts(std::string_view inst)
{
    std::string out;
    size_t i = 0;
    while(i < inst.size())
    {
        const char c = inst[i];
        if(c == ' ' || c == ',' || c == '[' || c == ']' || c == '(' || c == ')' || c == ':')
        {
            out += c;
            ++i;
            continue;
        }
        size_t j = i;
        while(j < inst.size() && inst[j] != ' ' && inst[j] != ',' && inst[j] != '['
              && inst[j] != ']' && inst[j] != '(' && inst[j] != ')' && inst[j] != ':')
        {
            ++j;
        }
        const std::string_view tok = inst.substr(i, j - i);
        const bool neg = tok.starts_with('-');
        std::string_view digits = neg ? tok.substr(1) : tok;
        int base = 10;
        if(digits.starts_with("0x") || digits.starts_with("0X"))
        {
            base = 16;
            digits = digits.substr(2);
        }
        uint64_t v = 0;
        const auto r = std::from_chars(digits.data(), digits.data() + digits.size(), v, base);
        if(!digits.empty() && r.ec == std::errc() && r.ptr == digits.data() + digits.size()
           && v <= 0xFFFFFFFFull)
        {
            const int64_t sv = neg ? -static_cast<int64_t>(v) : static_cast<int64_t>(v);
            const uint64_t field = (sv >= -32768 && sv <= 65535)
                                       ? static_cast<uint64_t>(sv) & 0xFFFFu
                                       : static_cast<uint64_t>(sv) & 0xFFFFFFFFu;
            out += "#" + std::to_string(field);
        }
        else
        {
            out += tok;
        }
        i = j;
    }
    return out;
}

// Whether an operand names a 16-bit register half (true16: "v9.h", "v10.l").
bool hasRegisterHalf(std::string_view inst)
{
    for(size_t i = 0; i + 1 < inst.size(); ++i)
    {
        if(inst[i] == '.' && (inst[i + 1] == 'h' || inst[i + 1] == 'l')
           && (i + 2 == inst.size() || inst[i + 2] == ',' || inst[i + 2] == ' '))
        {
            return true;
        }
    }
    return false;
}

// The instruction without its op_sel modifier where the register halves already state it: the
// disassembler prints op_sel for a true16 instruction, the listing does not.
std::string withoutRedundantOpSel(std::string inst)
{
    if(!hasRegisterHalf(inst))
    {
        return inst;
    }
    const size_t at = inst.find(" op_sel:[");
    if(at == std::string::npos)
    {
        return inst;
    }
    const size_t end = inst.find(']', at);
    inst.erase(at, end == std::string::npos ? std::string::npos : end + 1 - at);
    return inst;
}

// Two comparable instructions agree token by token; a listing token with a relocation specifier
// ("fn@rel32@lo+4") stands for the value the link resolved.
bool sameInstruction(const std::string& listing, const std::string& object)
{
    if(listing == object)
    {
        return true;
    }
    const auto split = [](const std::string& x) {
        std::vector<std::string> t;
        std::string cur;
        for(const char c : x)
        {
            if(c == ' ' || c == ',')
            {
                if(!cur.empty())
                {
                    t.push_back(cur);
                }
                cur.clear();
            }
            else
            {
                cur += c;
            }
        }
        if(!cur.empty())
        {
            t.push_back(cur);
        }
        return t;
    };
    const std::vector<std::string> a = split(listing);
    const std::vector<std::string> b = split(object);
    if(a.size() != b.size())
    {
        return false;
    }
    for(size_t i = 0; i < a.size(); ++i)
    {
        // An SMEM offset of 0: the listing prints the immediate, the disassembler the null register.
        if((a[i] == "#0" && b[i] == "null") || (a[i] == "null" && b[i] == "#0"))
        {
            continue;
        }
        if(a[i] != b[i]
           && (a[i].find('@') == std::string::npos
               || !(b[i].starts_with('#') || b[i].starts_with("lit("))))
        {
            return false;
        }
    }
    return true;
}

// A function's instructions in the form the comparison uses: without s_nop (alignment padding is
// s_nop in the code object and a .p2align directive in the listing), branch targets renumbered to
// match, integer operands canonical.
std::vector<std::string> comparable(const Function& f)
{
    std::vector<size_t> index(f.insts.size() + 1);
    size_t k = 0;
    for(size_t i = 0; i < f.insts.size(); ++i)
    {
        index[i] = k;
        if(mnemonicOf(f.insts[i]) != "s_nop")
        {
            ++k;
        }
    }
    index[f.insts.size()] = k;
    std::vector<std::string> out;
    for(const std::string& inst : f.insts)
    {
        if(mnemonicOf(inst) == "s_nop")
        {
            continue;
        }
        const std::string_view op = operandOf(inst);
        size_t t = 0;
        if(isBranch(inst) && op.starts_with('@') && !op.starts_with("@0x") && !op.starts_with("@?")
           && std::from_chars(op.data() + 1, op.data() + op.size(), t).ec == std::errc()
           && t < index.size())
        {
            out.push_back(std::string(mnemonicOf(inst)) + " @" + std::to_string(index[t]));
        }
        else
        {
            out.push_back(canonicalInts(withoutRedundantOpSel(inst)));
        }
    }
    return out;
}

// The first difference between the listing and the code object, or empty when they agree.
std::string firstDifference(const std::vector<Function>& listing,
                            const std::vector<Function>& object)
{
    std::map<std::string, const Function*> byName;
    for(const Function& f : listing)
    {
        byName[f.name] = &f;
    }
    if(listing.size() != object.size())
    {
        return "the listing has " + std::to_string(listing.size()) + " functions, the code object "
               + std::to_string(object.size());
    }
    for(const Function& o : object)
    {
        const auto it = byName.find(o.name);
        if(it == byName.end())
        {
            return "function " + o.name + " is not in the listing";
        }
        const std::vector<std::string> l = comparable(*it->second);
        const std::vector<std::string> c = comparable(o);
        const size_t common = std::min(l.size(), c.size());
        for(size_t i = 0; i < common; ++i)
        {
            if(!sameInstruction(l[i], c[i]))
            {
                return o.name + ", instruction " + std::to_string(i)
                       + " (s_nop not counted): listing '" + l[i] + "', code object '" + c[i] + "'";
            }
        }
        if(l.size() != c.size())
        {
            return o.name + ": " + std::to_string(l.size()) + " instructions in the listing, "
                   + std::to_string(c.size()) + " in the code object (s_nop not counted)";
        }
    }
    return {};
}

bool hasAccumOffset(const std::string& cpu)
{
    return cpu == "gfx90a" || cpu.starts_with("gfx94") || cpu == "gfx950"
           || cpu == "gfx9-4-generic";
}

bool isGfx10Plus(const std::string& cpu)
{
    return cpu.starts_with("gfx1") && cpu.size() > 4 && cpu[4] != '-';
}

uint64_t alignUp(uint64_t v, uint64_t a)
{
    return (v + a - 1) / a * a;
}

uint64_t ceilDiv(uint64_t a, uint64_t b)
{
    return (a + b - 1) / b;
}

// The waves per SIMD LLVM's listing reports for a kernel ("; Occupancy: N"), from what the code object
// records: the fewest of the target's maximum and what its VGPRs, SGPRs, and LDS and workgroup size allow.
// The registers are the kernel descriptor's (COMPUTE_PGM_RSRC1 `rsrc1`): LLVM sizes them for occupancy
// (NumVGPRsForWavesPerEU, NumSGPRsForWavesPerEU), which can exceed the metadata's .vgpr_count and
// .sgpr_count. 0 when the target or the wave size is not one jitkc's target table describes.
uint64_t occupancy(const std::string& cpu,
                   const nlohmann::json& k,
                   uint32_t rsrc1,
                   const LaunchBounds& bounds)
{
    const desc::TargetInfo* t = desc::findTarget(cpu);
    const auto num = [&](const char* key) -> uint64_t {
        return k.contains(key) && k[key].is_number_unsigned() ? k[key].get<uint64_t>() : 0;
    };
    const uint64_t waveSize = num(".wavefront_size");
    const uint64_t maxWg = num(".max_flat_workgroup_size");
    if(t == nullptr || std::cmp_not_equal(waveSize, t->waveSize) || maxWg == 0)
    {
        return 0;
    }
    const auto maxWaves = static_cast<uint64_t>(t->maxWaves);
    const bool gfx10Plus = t->gfxMajor >= 10;
    // gfx10+: COMPUTE_PGM_RSRC1 bit 29, WGP_MODE (CU mode when clear)
    const bool wgpMode = gfx10Plus && ((rsrc1 >> 29) & 1) != 0;
    // VGPRs: GRANULATED_WORKITEM_VGPR_COUNT (bits 0-5) in units of 8 registers on gfx90a and later and on
    // gfx10+ in wave32, else 4 (AGPRs included where they share the file), over the register file in
    // allocation granules.
    const uint64_t vgprUnit
        = (std::string_view(t->agpr) == "unified" || (gfx10Plus && waveSize == 32)) ? 8 : 4;
    const uint64_t vgprs = ((rsrc1 & 0x3F) + 1) * vgprUnit;
    const uint64_t vgprWaves = std::min(
        maxWaves,
        static_cast<uint64_t>(t->vgprFile) / alignUp(vgprs, static_cast<uint64_t>(t->vgprGranule)));
    // SGPRs (gfx9 only; gfx10+ give every wave its SGPRs): GRANULATED_WAVEFRONT_SGPR_COUNT (bits 6-9) in
    // units of 8; w waves fit when each has at most 800 / w SGPRs less the trap handler's 16, in granules
    // of 16.
    uint64_t sgprWaves = maxWaves;
    if(!gfx10Plus)
    {
        const uint64_t s = static_cast<uint64_t>(((rsrc1 >> 6) & 0xF) + 1) * 8;
        sgprWaves = 1;
        for(uint64_t w = maxWaves; w >= 1; --w)
        {
            const uint64_t per = 800 / w;
            if(per >= 16 && s <= (per - 16) / 16 * 16)
            {
                sgprWaves = w;
                break;
            }
        }
    }
    // LDS and workgroups (LLVM's getOccupancyWithWorkGroupSizes, its maximum): the workgroups a CU holds
    // (a WGP of four SIMDs on gfx10+ in WGP mode, with twice the LDS and barriers), spread over its SIMDs.
    const uint64_t eus = (gfx10Plus && !wgpMode) ? 2 : 4;
    const uint64_t lds = static_cast<uint64_t>(t->ldsBytes) * (wgpMode ? 2 : 1);
    // LDS per workgroup, in blocks of 1024 bytes on gfx10+ (as LLVM's reports in jitkc's trees round it:
    // 8640 bytes take 9216 of a WGP's 128 KiB); unrounded on gfx9, where no kernel in the trees tells.
    const uint64_t ldsBlock = gfx10Plus ? 1024 : 1;
    const uint64_t maxWgsLds
        = lds / alignUp(std::max<uint64_t>(num(".group_segment_fixed_size"), 1), ldsBlock);
    if(maxWgsLds == 0)
    {
        return 1;
    }
    const uint64_t minWg = (bounds.flatWorkgroupMin != 0)
                               ? std::min<uint64_t>(bounds.flatWorkgroupMin, maxWg)
                               : maxWg;
    const uint64_t slots = maxWaves * eus;
    const uint64_t barriers = wgpMode ? 32 : 16;
    const auto wgsPerCu = [&](uint64_t wgSize) {
        const uint64_t n = ceilDiv(wgSize, waveSize);
        return std::min(n == 1 ? slots : std::min(slots / n, barriers), maxWgsLds);
    };
    const uint64_t minWavesPerWg = ceilDiv(minWg, waveSize);
    const uint64_t maxWgsPerCu = wgsPerCu(minWg);
    uint64_t maxWavesPerCu = minWavesPerWg * maxWgsPerCu;
    const uint64_t minWavesPerCu = ceilDiv(maxWg, waveSize) * wgsPerCu(maxWg);
    if(minWavesPerCu >= maxWavesPerCu)
    {
        maxWavesPerCu = minWavesPerCu;
    }
    else if(const uint64_t leftover = (slots - maxWgsPerCu * minWavesPerWg) / maxWgsPerCu;
            leftover != 0)
    {
        // A workgroup size between the bounds may fill the slots the smallest one leaves.
        maxWavesPerCu
            += maxWgsPerCu * std::min(leftover, (maxWg - 1) / waveSize + 1 - minWavesPerWg);
    }
    uint64_t ldsWaves = std::clamp<uint64_t>(ceilDiv(maxWavesPerCu, eus), 1, maxWaves);
    if(bounds.wavesPerEu != 0)
    {
        ldsWaves = std::min<uint64_t>(ldsWaves, bounds.wavesPerEu);
    }
    return std::min({ldsWaves, vgprWaves, sgprWaves});
}

// A metadata value as YAML: a plain string unquoted (as LLVM prints names), other strings quoted,
// numbers as they are, arrays and maps in flow form.
std::string yamlScalar(const nlohmann::json& v)
{
    if(v.is_string())
    {
        const auto& s = v.get_ref<const std::string&>();
        const bool plain = !s.empty() && std::ranges::all_of(s, [](char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
                   || c == '_' || c == '.';
        });
        return plain ? s : v.dump();
    }
    return v.dump(-1);
}

// The code object as text: its functions disassembled, branch targets as labels, each kernel's resource
// counts (the comment lines LLVM's listing has), kernel descriptor fields and metadata.
std::string render(const std::vector<Function>& fns,
                   const std::map<std::string, std::vector<uint8_t>>& kds,
                   const std::string& cpu,
                   const std::string& metadataJson,
                   const LaunchBounds& bounds,
                   const std::string& targetLine,
                   const std::string& why)
{
    std::map<std::string, nlohmann::json> meta;
    const nlohmann::json root = nlohmann::json::parse(metadataJson, nullptr, false);
    if(root.is_array())
    {
        for(const auto& k : root)
        {
            if(k.is_object() && k.contains(".name") && k[".name"].is_string())
            {
                meta[k[".name"].get<std::string>()] = k;
            }
        }
    }
    std::string s = "; jitkc: the shipped code object, disassembled (" + why
                    + "). Not assembled; the code object was emitted directly.\n";
    if(!targetLine.empty())
    {
        s += targetLine + "\n";
    }
    s += "\t.text\n";
    for(size_t fi = 0; fi < fns.size(); ++fi)
    {
        const Function& f = fns[fi];
        std::set<size_t> targets;
        for(const std::string& i : f.insts)
        {
            const std::string_view op = operandOf(i);
            size_t t = 0;
            if(isBranch(i) && op.starts_with('@') && !op.starts_with("@0x")
               && std::from_chars(op.data() + 1, op.data() + op.size(), t).ec == std::errc())
            {
                targets.insert(t);
            }
        }
        const auto label
            = [&](size_t i) { return ".L" + std::to_string(fi) + "_" + hex(f.addresses[i]); };
        s += "\t.type\t" + f.name + ",@function\n" + f.name + ":\n";
        for(size_t i = 0; i < f.insts.size(); ++i)
        {
            if(targets.contains(i))
            {
                s += label(i) + ":\n";
            }
            std::string inst = f.insts[i];
            const std::string_view op = operandOf(inst);
            size_t t = 0;
            if(isBranch(inst) && op.starts_with('@') && !op.starts_with("@0x")
               && std::from_chars(op.data() + 1, op.data() + op.size(), t).ec == std::errc()
               && t < f.insts.size())
            {
                inst = std::string(mnemonicOf(inst)) + " " + label(t);
            }
            s += "\t" + inst + "\t; 0x" + hex(f.addresses[i]) + "\n";
        }
        s += ".Lfunc_end" + std::to_string(fi) + ":\n";
        const auto m = meta.find(f.name);
        if(m == meta.end())
        {
            continue;
        }
        const nlohmann::json& k = m->second;
        const auto num = [&](const char* key) -> std::string {
            return k.contains(key) ? yamlScalar(k[key]) : std::string("?");
        };
        s += "; Kernel info (from the code object's metadata):\n";
        s += "; NumVgprs: " + num(".vgpr_count") + "\n";
        if(k.contains(".agpr_count"))
        {
            s += "; NumAgprs: " + num(".agpr_count") + "\n";
        }
        s += "; NumSgprs: " + num(".sgpr_count") + "\n";
        s += "; ScratchSize: " + num(".private_segment_fixed_size") + "\n";
        s += "; LDSByteSize: " + num(".group_segment_fixed_size") + "\n";
        const auto kd = kds.find(f.name);
        if(const uint64_t occ
           = (kd == kds.end())
                 ? 0
                 : occupancy(cpu, k, static_cast<uint32_t>(le(kd->second.data() + 48, 4)), bounds);
           occ != 0)
        {
            s += "; Occupancy: " + std::to_string(occ) + "\n";
        }
        if(kd != kds.end())
        {
            const uint8_t* b = kd->second.data();
            const uint64_t rsrc1 = le(b + 48, 4);
            const uint64_t rsrc3 = le(b + 44, 4);
            const uint64_t props = le(b + 56, 2);
            const uint64_t preload = le(b + 58, 2);
            s += "\t.amdhsa_kernel " + f.name + "\n";
            s += "\t\t.amdhsa_group_segment_fixed_size " + std::to_string(le(b, 4)) + "\n";
            s += "\t\t.amdhsa_private_segment_fixed_size " + std::to_string(le(b + 4, 4)) + "\n";
            s += "\t\t.amdhsa_kernarg_size " + std::to_string(le(b + 8, 4)) + "\n";
            if(hasAccumOffset(cpu))
            {
                s += "\t\t.amdhsa_accum_offset " + std::to_string(((rsrc3 & 0x3F) + 1) * 4) + "\n";
            }
            if(preload != 0 || hasAccumOffset(cpu))
            {
                s += "\t\t.amdhsa_user_sgpr_kernarg_preload_length "
                     + std::to_string(preload & 0x7F) + "\n";
                s += "\t\t.amdhsa_user_sgpr_kernarg_preload_offset " + std::to_string(preload >> 7)
                     + "\n";
            }
            if(isGfx10Plus(cpu))
            {
                s += "\t\t.amdhsa_wavefront_size32 " + std::to_string((props >> 10) & 1) + "\n";
                s += "\t\t.amdhsa_workgroup_processor_mode " + std::to_string((rsrc1 >> 29) & 1)
                     + "\n";
            }
            s += "\t.end_amdhsa_kernel\n";
        }
    }
    if(!meta.empty())
    {
        s += "\t.amdgpu_metadata\n---\namdhsa.kernels:\n";
        for(const auto& [name, k] : meta)
        {
            s += "  - .name: " + name + "\n";
            for(const auto& [key, v] : k.items())
            {
                if(key != ".name")
                {
                    s += "    " + key + ": " + yamlScalar(v) + "\n";
                }
            }
        }
        s += "...\n\t.end_amdgpu_metadata\n";
    }
    return s;
}

} // namespace

std::string disassemble(const std::vector<uint8_t>& codeObject,
                        const std::string& triple,
                        const std::string& cpu,
                        std::vector<Function>& out)
{
    std::vector<std::pair<Function, std::vector<uint8_t>>> fns;
    std::map<std::string, std::vector<uint8_t>> kds;
    if(auto e = readObject(codeObject, fns, kds); !e.empty())
    {
        return e;
    }
    return disassembleFunctions(fns, triple, cpu, out);
}

std::vector<Function> listingFunctions(const std::string& listing)
{
    std::vector<Function> out;
    Function* cur = nullptr;
    std::map<std::string, size_t> labels; // label -> index of the next instruction
    std::vector<std::pair<size_t, std::string>> branches; // (instruction, label) to resolve
    const auto finish = [&] {
        if(cur == nullptr)
        {
            return;
        }
        for(const auto& [i, l] : branches)
        {
            const auto it = labels.find(l);
            cur->insts[i] = std::string(mnemonicOf(cur->insts[i])) + " "
                            + (it != labels.end() ? "@" + std::to_string(it->second) : "@?" + l);
        }
        cur = nullptr;
        labels.clear();
        branches.clear();
    };
    bool inMetadata = false; // the .amdgpu_metadata YAML has "key:" lines at column 0
    for(const std::string_view line : lines(listing))
    {
        const std::string trimmed = normalize(line);
        if(trimmed.starts_with(".amdgpu_metadata") || trimmed.starts_with(".end_amdgpu_metadata"))
        {
            finish();
            inMetadata = trimmed.starts_with(".amdgpu_metadata");
            continue;
        }
        if(inMetadata)
        {
            continue;
        }
        const std::string_view label = labelOf(line);
        if(!label.empty())
        {
            if(label.starts_with(".Lfunc_end"))
            {
                finish();
            }
            else if(!label.starts_with('.'))
            {
                finish();
                out.emplace_back();
                cur = &out.back();
                cur->name = std::string(label);
            }
            else if(cur != nullptr)
            {
                labels[std::string(label)] = cur->insts.size();
            }
            continue;
        }
        if(cur == nullptr)
        {
            continue;
        }
        std::string inst = normalize(line);
        if(inst.empty() || inst[0] == '.' || inst[0] == '#')
        {
            continue;
        }
        if(isBranch(inst))
        {
            branches.emplace_back(cur->insts.size(), std::string(operandOf(inst)));
        }
        cur->insts.push_back(std::move(inst));
    }
    finish();
    return out;
}

std::string sideOutput(const std::vector<uint8_t>& codeObject,
                       const std::string& triple,
                       const std::string& cpu,
                       const std::string& metadataJson,
                       const LaunchBounds& bounds,
                       std::string& text)
{
    std::vector<std::pair<Function, std::vector<uint8_t>>> fns;
    std::map<std::string, std::vector<uint8_t>> kds;
    if(const auto e = readObject(codeObject, fns, kds); !e.empty())
    {
        return "isa: " + e;
    }
    std::vector<Function> object;
    if(auto e = disassembleFunctions(fns, triple, cpu, object); !e.empty())
    {
        return e;
    }
    // Debug aid: JITKC_ISA_DISASSEMBLE=1 gives the disassembly whatever the listing (addresses on every line).
    const bool always = getEnv("JITKC_ISA_DISASSEMBLE").value_or("") == "1";
    const std::string diff
        = always ? std::string() : firstDifference(listingFunctions(text), object);
    const std::string why
        = always ? std::string("JITKC_ISA_DISASSEMBLE=1") : "LLVM's listing differed: " + diff;
    if(!always && diff.empty())
    {
        size_t n = 0;
        for(const Function& f : object)
        {
            n += f.insts.size();
        }
        text = "; jitkc: LLVM's listing, checked against the shipped code object's disassembly: "
               "the same "
               + std::to_string(n) + " instructions in " + std::to_string(object.size())
               + " function(s) (s_nop not compared: alignment padding). Not assembled; the code "
                 "object "
                 "was emitted directly.\n"
               + text;
        return {};
    }
    std::string targetLine;
    for(const std::string_view line : lines(text))
    {
        if(normalize(line).starts_with(".amdgcn_target"))
        {
            targetLine = std::string(line);
            break;
        }
    }
    text = render(object, kds, cpu, metadataJson, bounds, targetLine, why);
    return {};
}

} // namespace jitkc::codegen::isa
