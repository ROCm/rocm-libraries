// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "worker/protocol.h"

#include <cstring>
#include <set>

namespace jitkc::worker
{

namespace
{

// Field tags. Unknown tags are errors: the protocol version covers every change.
enum Tag : uint16_t
{
    // Hello
    T_PROTOCOL = 1,
    T_BUILD_ID = 2,
    T_TOOLCHAIN = 3,
    T_PID = 4,
    T_TEST_FAULTS = 5,
    // Compile
    T_ID = 10,
    T_DESCRIPTOR = 11,
    T_KERNEL = 12,
    T_MODULE = 13, // nested: T_MOD_NAME, T_MOD_PATH, T_MOD_CHUNK, T_MOD_TEXT
    T_MISSING = 14, // nested: T_MOD_NAME, T_MOD_SEARCHED
    T_KNOBS = 15,
    T_TARGET = 16,
    T_FUSION = 17,
    T_EMIT = 18,
    T_TEST_FAULT = 19,
    T_STD_VERSION = 20, // the host's std version (part of the content key)
    T_MOD_NAME = 30,
    T_MOD_PATH = 31,
    T_MOD_CHUNK = 32,
    T_MOD_TEXT = 33,
    T_MOD_SEARCHED = 34,
    // Result
    T_STAGE = 40,
    T_FAILURE = 41,
    T_DIAG = 42,
    T_KEY = 43,
    T_METADATA = 44,
    T_CODE_OBJECT = 45,
    T_BIR = 47,
    T_LLVM = 48,
    T_ISA = 49,
    T_WORKER_US = 50,
    T_MAX_RSS = 51,
    T_EXITING = 52,
};

void put32(std::vector<uint8_t>& o, uint32_t v)
{
    for(int i = 0; i < 4; ++i)
        o.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
void put16(std::vector<uint8_t>& o, uint16_t v)
{
    o.push_back(static_cast<uint8_t>(v));
    o.push_back(static_cast<uint8_t>(v >> 8));
}
uint32_t get32(const uint8_t* p)
{
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}
uint16_t get16(const uint8_t* p)
{
    return static_cast<uint16_t>(p[0] | p[1] << 8);
}

class Writer
{
public:
    void bytes(uint16_t tag, const void* p, size_t n)
    {
        put16(out, tag);
        put16(out, 0);
        put32(out, static_cast<uint32_t>(n));
        const auto* b = static_cast<const uint8_t*>(p);
        out.insert(out.end(), b, b + n);
    }
    void str(uint16_t tag, const std::string& s)
    {
        bytes(tag, s.data(), s.size());
    }
    void blob(uint16_t tag, const std::vector<uint8_t>& v)
    {
        bytes(tag, v.data(), v.size());
    }
    void u64(uint16_t tag, uint64_t v)
    {
        uint8_t b[8];
        for(int i = 0; i < 8; ++i)
            b[i] = static_cast<uint8_t>(v >> (8 * i));
        bytes(tag, b, 8);
    }
    std::vector<uint8_t> out;
};

std::vector<uint8_t> frame(FrameType type, const std::vector<uint8_t>& payload)
{
    std::vector<uint8_t> f;
    f.reserve(kHeaderBytes + payload.size());
    putHeader(
        f, type, static_cast<uint32_t>(payload.size()), fnv1a32(payload.data(), payload.size()));
    f.insert(f.end(), payload.begin(), payload.end());
    return f;
}

struct Field
{
    uint16_t tag;
    const uint8_t* p;
    uint32_t n;
};

// Splits a payload into fields; every length is checked against what remains.
std::string fields(const uint8_t* p, size_t n, std::vector<Field>& out)
{
    size_t at = 0;
    while(at < n)
    {
        if(n - at < 8)
            return "protocol: truncated field header at byte " + std::to_string(at);
        uint16_t tag = get16(p + at), reserved = get16(p + at + 2);
        uint32_t len = get32(p + at + 4);
        if(reserved != 0)
            return "protocol: field " + std::to_string(tag) + " has nonzero reserved bits";
        at += 8;
        if(len > n - at)
            return "protocol: field " + std::to_string(tag) + " length " + std::to_string(len)
                   + " exceeds the " + std::to_string(n - at) + " bytes left";
        out.push_back({tag, p + at, len});
        at += len;
    }
    return {};
}

std::string asU64(const Field& f, uint64_t& v)
{
    if(f.n != 8)
        return "protocol: integer field " + std::to_string(f.tag) + " has " + std::to_string(f.n)
               + " bytes, not 8";
    v = 0;
    for(int i = 0; i < 8; ++i)
        v |= uint64_t(f.p[i]) << (8 * i);
    return {};
}

std::string asStr(const Field& f, std::string& s)
{
    if(std::memchr(f.p, 0, f.n))
        return "protocol: text field " + std::to_string(f.tag) + " contains a NUL byte";
    s.assign(reinterpret_cast<const char*>(f.p), f.n);
    return {};
}

void asBlob(const Field& f, std::vector<uint8_t>& v)
{
    v.assign(f.p, f.p + f.n);
}

// Generic decoding of a flat message: each tag at most once, unknown tags rejected.
struct Spec
{
    uint16_t tag;
    enum Kind
    {
        U64,
        Str,
        Blob,
        Skip // handled by the caller (repeated / nested)
    } kind;
    void* dst;
    bool required;
};

std::string
    decodeFlat(const std::vector<Field>& fs, const std::vector<Spec>& spec, const char* what)
{
    std::set<uint16_t> seen;
    for(const Field& f : fs)
    {
        const Spec* s = nullptr;
        for(const Spec& c : spec)
            if(c.tag == f.tag)
                s = &c;
        if(!s)
            return std::string("protocol: unknown field ") + std::to_string(f.tag) + " in " + what;
        if(s->kind == Spec::Skip)
            continue;
        if(!seen.insert(f.tag).second)
            return std::string("protocol: duplicate field ") + std::to_string(f.tag) + " in "
                   + what;
        std::string e;
        if(s->kind == Spec::U64)
            e = asU64(f, *static_cast<uint64_t*>(s->dst));
        else if(s->kind == Spec::Str)
            e = asStr(f, *static_cast<std::string*>(s->dst));
        else
            asBlob(f, *static_cast<std::vector<uint8_t>*>(s->dst));
        if(!e.empty())
            return e;
    }
    for(const Spec& c : spec)
        if(c.required && c.kind != Spec::Skip && !seen.count(c.tag))
            return std::string("protocol: ") + what + " lacks field " + std::to_string(c.tag);
    return {};
}

} // namespace

const char* failureName(Failure f)
{
    switch(f)
    {
    case Failure::None:
        return "none";
    case Failure::Crash:
        return "crash";
    case Failure::Abort:
        return "abort";
    case Failure::Timeout:
        return "timeout";
    case Failure::Memory:
        return "memory";
    case Failure::Lld:
        return "lld";
    case Failure::LlvmFatal:
        return "llvm-fatal";
    case Failure::Protocol:
        return "protocol";
    case Failure::Spawn:
        return "spawn";
    }
    return "unknown";
}

static const char* const kFaultNames[] = {"none",
                                          "segv",
                                          "segv-unrecovered",
                                          "abort",
                                          "abort-unrecovered",
                                          "hang",
                                          "memory",
                                          "llvm-fatal",
                                          "lld-fatal",
                                          "exit",
                                          "stdout-junk",
                                          "bad-magic",
                                          "oversize",
                                          "truncated",
                                          "bad-field",
                                          "bad-checksum",
                                          "wrong-key",
                                          "deep-json"};

const char* testFaultName(TestFault f)
{
    auto i = static_cast<size_t>(f);
    return i < sizeof(kFaultNames) / sizeof(kFaultNames[0]) ? kFaultNames[i] : "unknown";
}

bool parseTestFault(const std::string& name, TestFault& out)
{
    for(size_t i = 0; i < sizeof(kFaultNames) / sizeof(kFaultNames[0]); ++i)
        if(name == kFaultNames[i])
        {
            out = static_cast<TestFault>(i);
            return true;
        }
    return false;
}

uint32_t fnv1a32(const uint8_t* p, size_t n)
{
    uint32_t h = 2166136261u;
    for(size_t i = 0; i < n; ++i)
    {
        h ^= p[i];
        h *= 16777619u;
    }
    return h;
}

void putHeader(std::vector<uint8_t>& out,
               FrameType type,
               uint32_t length,
               uint32_t checksum,
               uint32_t magic,
               uint16_t version)
{
    put32(out, magic);
    put16(out, version);
    put16(out, static_cast<uint16_t>(type));
    put32(out, length);
    put32(out, checksum);
}

std::string decodeHeader(
    const uint8_t* h, size_t maxPayload, FrameType& type, uint32_t& length, uint32_t& checksum)
{
    if(get32(h) != kMagic)
        return "protocol: bad frame magic";
    uint16_t version = get16(h + 4);
    if(version != kProtocolVersion)
        return "protocol: frame version " + std::to_string(version) + ", expected "
               + std::to_string(kProtocolVersion);
    uint16_t t = get16(h + 6);
    if(t < 1 || t > 3)
        return "protocol: unknown frame type " + std::to_string(t);
    type = static_cast<FrameType>(t);
    length = get32(h + 8);
    if(length > maxPayload)
        return "protocol: frame length " + std::to_string(length) + " exceeds the bound "
               + std::to_string(maxPayload);
    checksum = get32(h + 12);
    return {};
}

std::vector<uint8_t> encodeHello(const Hello& h)
{
    Writer w;
    w.u64(T_PROTOCOL, h.protocol);
    w.str(T_BUILD_ID, h.buildId);
    w.str(T_TOOLCHAIN, h.toolchain);
    w.u64(T_PID, h.pid);
    w.u64(T_TEST_FAULTS, h.testFaults);
    return frame(FrameType::Hello, w.out);
}

std::vector<uint8_t> encodeCompile(const CompileMsg& m)
{
    Writer w;
    w.u64(T_ID, m.id);
    w.str(T_DESCRIPTOR, m.descriptorJson);
    w.str(T_KERNEL, m.kernelText);
    for(const Module& mod : m.modules)
    {
        Writer n;
        n.str(T_MOD_NAME, mod.name);
        n.str(T_MOD_PATH, mod.path);
        n.str(T_MOD_CHUNK, mod.chunk);
        n.str(T_MOD_TEXT, mod.text);
        w.blob(T_MODULE, n.out);
    }
    for(const auto& [name, searched] : m.missingModules)
    {
        Writer n;
        n.str(T_MOD_NAME, name);
        n.str(T_MOD_SEARCHED, searched);
        w.blob(T_MISSING, n.out);
    }
    w.str(T_KNOBS, m.knobsJson);
    w.str(T_TARGET, m.target);
    w.str(T_FUSION, m.fusionJson);
    w.u64(T_EMIT, m.emit);
    w.str(T_STD_VERSION, m.stdVersion);
    if(m.testFault)
        w.u64(T_TEST_FAULT, m.testFault);
    return frame(FrameType::Compile, w.out);
}

std::vector<uint8_t> encodeResult(const ResultMsg& m)
{
    Writer w;
    w.u64(T_ID, m.id);
    w.u64(T_STAGE, m.stage);
    w.u64(T_FAILURE, m.failure);
    w.str(T_DIAG, m.diag);
    w.str(T_KEY, m.key);
    w.str(T_METADATA, m.metadataJson);
    w.blob(T_CODE_OBJECT, m.codeObject);
    w.str(T_BIR, m.bir);
    w.str(T_LLVM, m.llvm);
    w.str(T_ISA, m.isa);
    w.u64(T_WORKER_US, m.workerMicros);
    w.u64(T_MAX_RSS, m.maxRssKb);
    w.u64(T_EXITING, m.exiting);
    return frame(FrameType::Result, w.out);
}

std::string decodeHello(const std::vector<uint8_t>& payload, Hello& out)
{
    std::vector<Field> fs;
    if(auto e = fields(payload.data(), payload.size(), fs); !e.empty())
        return e;
    return decodeFlat(fs,
                      {{T_PROTOCOL, Spec::U64, &out.protocol, true},
                       {T_BUILD_ID, Spec::Str, &out.buildId, true},
                       {T_TOOLCHAIN, Spec::Str, &out.toolchain, true},
                       {T_PID, Spec::U64, &out.pid, true},
                       {T_TEST_FAULTS, Spec::U64, &out.testFaults, true}},
                      "hello");
}

std::string decodeCompile(const std::vector<uint8_t>& payload, CompileMsg& out)
{
    std::vector<Field> fs;
    if(auto e = fields(payload.data(), payload.size(), fs); !e.empty())
        return e;
    if(auto e = decodeFlat(fs,
                           {{T_ID, Spec::U64, &out.id, true},
                            {T_DESCRIPTOR, Spec::Str, &out.descriptorJson, true},
                            {T_KERNEL, Spec::Str, &out.kernelText, true},
                            {T_MODULE, Spec::Skip, nullptr, false},
                            {T_MISSING, Spec::Skip, nullptr, false},
                            {T_KNOBS, Spec::Str, &out.knobsJson, true},
                            {T_TARGET, Spec::Str, &out.target, true},
                            {T_FUSION, Spec::Str, &out.fusionJson, true},
                            {T_EMIT, Spec::U64, &out.emit, true},
                            {T_STD_VERSION, Spec::Str, &out.stdVersion, true},
                            {T_TEST_FAULT, Spec::U64, &out.testFault, false}},
                           "compile request");
       !e.empty())
        return e;
    for(const Field& f : fs)
    {
        if(f.tag != T_MODULE && f.tag != T_MISSING)
            continue;
        if(out.modules.size() + out.missingModules.size() >= kMaxModules)
            return "protocol: more than " + std::to_string(kMaxModules) + " modules";
        std::vector<Field> sub;
        if(auto e = fields(f.p, f.n, sub); !e.empty())
            return e;
        if(f.tag == T_MODULE)
        {
            Module m;
            if(auto e = decodeFlat(sub,
                                   {{T_MOD_NAME, Spec::Str, &m.name, true},
                                    {T_MOD_PATH, Spec::Str, &m.path, true},
                                    {T_MOD_CHUNK, Spec::Str, &m.chunk, true},
                                    {T_MOD_TEXT, Spec::Str, &m.text, true}},
                                   "module");
               !e.empty())
                return e;
            out.modules.push_back(std::move(m));
        }
        else
        {
            std::string name, searched;
            if(auto e = decodeFlat(sub,
                                   {{T_MOD_NAME, Spec::Str, &name, true},
                                    {T_MOD_SEARCHED, Spec::Str, &searched, true}},
                                   "missing module");
               !e.empty())
                return e;
            out.missingModules.emplace_back(std::move(name), std::move(searched));
        }
    }
    return {};
}

std::string decodeResult(const std::vector<uint8_t>& payload, ResultMsg& out)
{
    std::vector<Field> fs;
    if(auto e = fields(payload.data(), payload.size(), fs); !e.empty())
        return e;
    if(auto e = decodeFlat(fs,
                           {{T_ID, Spec::U64, &out.id, true},
                            {T_STAGE, Spec::U64, &out.stage, true},
                            {T_FAILURE, Spec::U64, &out.failure, true},
                            {T_DIAG, Spec::Str, &out.diag, true},
                            {T_KEY, Spec::Str, &out.key, true},
                            {T_METADATA, Spec::Str, &out.metadataJson, true},
                            {T_CODE_OBJECT, Spec::Blob, &out.codeObject, true},
                            {T_BIR, Spec::Str, &out.bir, true},
                            {T_LLVM, Spec::Str, &out.llvm, true},
                            {T_ISA, Spec::Str, &out.isa, true},
                            {T_WORKER_US, Spec::U64, &out.workerMicros, true},
                            {T_MAX_RSS, Spec::U64, &out.maxRssKb, true},
                            {T_EXITING, Spec::U64, &out.exiting, true}},
                           "result");
       !e.empty())
        return e;
    if(out.stage > static_cast<uint64_t>(Stage::Internal))
        return "protocol: result stage " + std::to_string(out.stage) + " out of range";
    if(out.failure > static_cast<uint64_t>(Failure::Spawn))
        return "protocol: result failure class " + std::to_string(out.failure) + " out of range";
    if(out.exiting > 1)
        return "protocol: result exiting flag out of range";
    return {};
}

} // namespace jitkc::worker
