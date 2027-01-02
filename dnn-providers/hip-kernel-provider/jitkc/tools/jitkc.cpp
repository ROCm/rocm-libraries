// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jitkc: command-line front of the C API. Every subcommand prints JSON on stdout for agents. Every
// compile runs in jitkc-worker, as it does for any C API host (same limits, same bytes); only `bir`
// (the front end, no code generation) runs in this process.
//   jitkc compile <desc.jitkcd.json> --target gfx1151 [--knob k=v ...] [--knobs '{...}'] [-o out]
//                [--emit bir,llvm,isa] [--cache DIR]      -> out.co + out.json (+ out.bir/.ll/.s)
//                [--debug-lines]: source-line tables in the code object (JITKC_COMPILE_DEBUG_LINES)
//                [--std-dir DIR] [--module-path DIR ...]  (jitkc.import: std location, extra roots)
//   jitkc check   <desc.jitkcd.json> --target T [--knob k=v ...]
//   jitkc enumerate <desc.jitkcd.json> --target T [--limit N]  -> every knob vector passing constraints
//   jitkc schema  <desc.jitkcd.json>
//   jitkc key     <desc.jitkcd.json> --target T [--knobs ...] [--debug-lines]  -> the content key, without compiling
//   jitkc bir     <desc.jitkcd.json> --target T [--knobs ...] [--std-dir D]  -> BIR text (front end only, no LLVM)
//                [--batch [--emit bir]]: knob JSON lines on stdin -> "<fnv1a64>" / "FAIL <status>" lines
//                [--fusion FILE] [--locations]: with a fusion request; BIR with source locations, exact float
//                   constants and the artifact notes
//   jitkc hipdnn  <desc.jitkcd.json> -o DIR [--arch gfx950,gfx1151]   (default: gfx1151)
//                -> hipDNN RFC 0017 descriptor set (UED, KMD, UMD, UHD, UDD, KDP with one
//                   `jitkc` UKD per knob vector valid on at least one listed arch) plus
//                   the kernel's own files. A descriptor `hipdnn.catalog` (a list of
//                   {knob: value | [values]} entries) limits the UKDs to the knob vectors
//                   that match at least one entry; without it every valid vector ships. Two UKDs
//                   of one KDP with the same metadata tuple fail the run before anything is written.
//                   A generic target's JIT UKDs go to `<name>.<generic>.jit.kdp.json`, whose `arch` lists
//                   the members and whose UKDs carry the KMD string field jitkc_target (the generic target).
//                --aot: compile for each listed arch; one `<name>.<arch>.kdp.json` per arch of `hsaco` UKDs naming
//                   content-keyed .co files. --aot-select all (default) compiles the whole shipped set;
//                   defaults compiles the vectors whose tuning knobs are at their defaults and ships the rest
//                   as `jitkc` UKDs in `<name>.kdp.json`. --artifact-fields (default) adds the KMD string
//                   fields jitkc_artifact (launch metadata) and jitkc_descriptor (the bundled descriptor);
//                   --no-artifact-fields leaves them out. A descriptor "catalog" file fixes the variant list
//                   per arch. --manifest F writes the manifest (inputs, files, object sha256) to F, outside
//                   -o (default <dir>/<name>.manifest.json); --depfile writes a Make depfile for it.
//                   --verify checks the output after writing it; --verify-only checks without compiling.
//                   See docs/cli.md.
//   --cache DIR (compile, hipdnn --aot): a disk cache of code object + metadata by content key
//                (jitkcCompileKey), a jitkc convenience; the C API has no disk cache.
//   --walk-budget N (enumerate, hipdnn): the visited-node budget of the knob-space walk (default
//                JITKC_KNOB_WALK_BUDGET, else 2^25; 0: none); at it the run fails with {"stage": "knob space"}.
//   --input-limits SPEC (every command): size limits on the inputs, as JITKC_INPUT_LIMITS
//                ("descriptor=8MiB,kernel=8MiB,module=8MiB,modules=128MiB,module_count=2048,fusion=2MiB,knobs=2MiB,
//                catalog=128MiB"; the defaults are half of those); an input over its limit fails with an
//                "input limit:" diagnostic.
//   --memory-cap-mb N (every command): this process's memory cap in MiB (default JITKC_MEMORY_CAP_MB, else
//                16384; 0: none). At the cap the run ends with a JSON result {"stage": "memory", "memory":
//                {phase, cap, peak RSS, size and what it measures (address space on Linux, private commit on
//                Windows), command, descriptor, target, knobs}} and exit code 86. A cap that cannot be applied
//                is a warning on stderr, not an error.
//                Compiles run in jitkc-worker under the worker's own cap (JITKC_WORKER_MEMORY_MB, 4 GiB).
#include "jitkc/jitkc.h"

#include "api_internal.h"
#include "core/env.h"
#include "core/input_limits.h"
#include "core/line_endings.h"
#include "core/local_compiler.h"
#include "core/modules.h"
#include "core/phase.h"
#include "core/portable_path.h"
#include "core/sanitizers.h"
#include "core/secure_env.h"
#include "desc/knob_space.h"
#include "worker/process.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <unistd.h>
#endif

using json = nlohmann::json;

namespace
{

struct Args
{
    std::string cmd, desc, target = "gfx1151", arch = "gfx1151", out, emit, cache, knobsJson,
                           fusion, depfile, manifest, aotSelect = "all";
    bool aot = false;
    bool aotSelectGiven = false;
    bool artifactFields = true; // hipdnn --aot: --artifact-fields / --no-artifact-fields
    bool artifactFieldsGiven = false;
    bool verify = false; // hipdnn --verify: check the AOT output after writing it
    bool verifyOnly = false; // hipdnn --verify-only: check an existing AOT output, compile nothing
    std::vector<std::string> knobs;
    std::string stdDir;
    std::vector<std::string> modulePaths;
    size_t limit = 100000;
    bool batch = false; // bir --batch
    bool locations = false; // bir --locations
    bool debugLines = false; // compile / key --debug-lines
    std::string memoryCapMb; // --memory-cap-mb N ("" = JITKC_MEMORY_CAP_MB or the default)
    std::string walkBudgetText; // --walk-budget N
    uint64_t walkBudget
        = 0; // visited nodes of a knob-space walk (enumerate, hipdnn); set in runCli
    std::string inputLimitsText; // --input-limits SPEC (as JITKC_INPUT_LIMITS)
    jitkc::InputLimits limits; // set in runCli
};

int usage()
{
    std::fprintf(
        stderr,
        "usage: jitkc {compile|check|enumerate|schema|key|bir} <descriptor.jitkcd.json> "
        "[--target T] [--knob k=v]... "
        "[--knobs JSON] [-o OUT] [--emit bir,llvm,isa] [--cache DIR] [--limit N]\n"
        "            [--std-dir DIR] [--module-path DIR]... [--debug-lines] (compile, key)\n"
        "       jitkc hipdnn <descriptor.jitkcd.json> -o DIR [--arch gfx950,gfx1151] [--aot] "
        "[--depfile F] [--cache DIR]\n"
        "            [--aot-select all|defaults] [--artifact-fields|--no-artifact-fields] "
        "[--manifest F] [--verify|--verify-only]\n"
        "       every command: [--memory-cap-mb N] (default JITKC_MEMORY_CAP_MB, else 16384; 0: "
        "none)\n"
        "            [--input-limits kind=bytes,...] (as JITKC_INPUT_LIMITS)\n"
        "       enumerate, hipdnn: [--walk-budget N] (default JITKC_KNOB_WALK_BUDGET, else "
        "33554432; 0: "
        "none)\n");
    return 2;
}

// The concatenation of `parts`, built in one allocation.
std::string cat(std::initializer_list<std::string_view> parts)
{
    size_t size = 0;
    for(const std::string_view p : parts)
    {
        size += p.size();
    }
    std::string s;
    s.reserve(size);
    for(const std::string_view p : parts)
    {
        s += p;
    }
    return s;
}

// Deterministic UUID-shaped id from a name (FNV-1a 128 over two seeds); stable across runs.
std::string idFor(const std::string& name)
{
    const auto run = [&](uint64_t h) {
        for(const unsigned char c : name)
        {
            h ^= c;
            h *= 1099511628211ull;
        }
        return h;
    };
    std::array<char, 40> b{};
    const unsigned long long a = run(14695981039346656037ull);
    const unsigned long long c = run(0x9e3779b97f4a7c15ull);
    std::snprintf(b.data(),
                  b.size(),
                  "%08llx-%04llx-5%03llx-%04llx-%012llx",
                  a >> 32,
                  (a >> 16) & 0xffff,
                  a & 0xfff,
                  0x8000 | ((c >> 48) & 0x3fff),
                  c & 0xffffffffffffull);
    return b.data();
}

// A file the run reads as input, at most `limit` bytes (core/input_limits.h). err: the input-limit diagnostic, or
// that the file cannot be read.
std::string readInput(const std::string& path, const char* kind, uint64_t limit, std::string& err)
{
    std::error_code ec;
    const std::uintmax_t size = std::filesystem::file_size(path, ec);
    if(ec || !std::filesystem::is_regular_file(path, ec))
    {
        err = "cannot read " + path + " (missing or not a regular file)";
        return {};
    }
    if(size > limit)
    {
        err = jitkc::inputLimitDiagnostic(kind, std::string(kind) + " file " + path, size, limit);
        return {};
    }
    std::ifstream f(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

std::string readText(const std::string& path)
{
    std::ifstream f(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

// A text input `jitkc hipdnn` ships (descriptor, kernel file, module) with LF line endings, the form the
// compiler reads it in (core/line_endings.h): the shipped copy has the source's content key and the bundled
// modules the digests recorded for them, on every OS and checkout.
std::string readTextLf(const std::string& path)
{
    return jitkc::withLfLineEndings(readText(path));
}

int report(bool ok, json j)
{
    j["ok"] = ok;
    std::printf("%s\n", j.dump(2).c_str());
    return ok ? 0 : 1;
}

int failDiag(const char* stage, jitkcStatus_t s, jitkcDiag_t* d)
{
    const json j{{"stage", stage},
                 {"status", jitkcStatusString(s)},
                 {"diagnostic", (d != nullptr) ? jitkcDiagMessage(d) : ""}};
    jitkcDiagDestroy(d);
    return report(false, j);
}

// Parses k=v: integers, true/false, else enum strings.
jitkcStatus_t setKnob(jitkcKnobs_t* kn, const std::string& kv, jitkcDiag_t** d)
{
    const size_t eq = kv.find('=');
    if(eq == std::string::npos)
    {
        return JITKC_STATUS_INVALID_ARGUMENT;
    }
    const std::string k = kv.substr(0, eq);
    const std::string v = kv.substr(eq + 1);
    if(v == "true" || v == "false")
    {
        return jitkcKnobsSetBool(kn, k.c_str(), static_cast<int>(v == "true"), d);
    }
    char* end = nullptr;
    const long long i = std::strtoll(v.c_str(), &end, 0);
    if(!v.empty() && (end != nullptr) && *end == '\0')
    {
        return jitkcKnobsSetInt(kn, k.c_str(), i, d);
    }
    return jitkcKnobsSetEnum(kn, k.c_str(), v.c_str(), d);
}

bool writeFile(const std::string& path, const void* data, size_t n)
{
    std::ofstream f(path, std::ios::binary);
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
    return static_cast<bool>(f);
}

// The filesystem's "now": the mtime of a file this process has just written in `dir`. File times can lag
// the system clock by up to a scheduler tick, so a clock reading is not comparable with them.
bool fsNow(const std::filesystem::path& dir, std::filesystem::file_time_type& t)
{
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(dir, ec);
    const fs::path p = dir / (".jitkc-now.tmp" + std::to_string(jitkc::worker::proc::currentPid()));
    if(!writeFile(p.string(), "", 0))
    {
        return false;
    }
    t = fs::last_write_time(p, ec);
    const bool ok = !ec;
    fs::remove(p, ec);
    return ok;
}

// The jitkc-worker jitkc starts: JITKC_WORKER_PATH (applied by the library) wins; else beside jitkc (the build
// tree), else <prefix>/<libdir> (an install puts jitkc in bin and jitkc-worker beside libjitkc), else the
// build tree's worker (a superbuild may put it elsewhere). Empty: none found, the library's own lookup.
std::string workerPath()
{
    namespace fs = std::filesystem;
    std::error_code ec;
#if defined(_WIN32)
    const char* exeName = "jitkc-worker.exe";
    std::array<wchar_t, 32768> buf{};
    const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    const fs::path self = n != 0 ? fs::path(std::wstring(buf.data(), n)) : fs::path();
#else
    const char* exeName = "jitkc-worker";
    const fs::path self = fs::canonical("/proc/self/exe", ec);
#endif
    std::vector<fs::path> candidates;
    if(!self.empty())
    {
        candidates.push_back(self.parent_path() / exeName);
#ifdef JITKC_INSTALL_LIBDIR
        candidates.push_back(self.parent_path().parent_path() / JITKC_INSTALL_LIBDIR / exeName);
#endif
    }
#ifdef JITKC_WORKER_BUILD_PATH
    candidates.emplace_back(JITKC_WORKER_BUILD_PATH);
#endif
    for(const fs::path& p : candidates)
    {
        if(fs::is_regular_file(p, ec))
        {
            return p.string();
        }
    }
    return {};
}

// --cache DIR: jitkc's disk cache, <key>.co + <key>.json, keyed by jitkcCompileKey. Only requests without
// emitted text use it. An entry whose metadata does not name the key, or whose bytes do not match the
// digest the metadata records, is recompiled and rewritten, never returned.
jitkcArtifact_t* cacheLookup(const std::string& dir, const std::string& key)
{
    namespace fs = std::filesystem;
    const fs::path co = fs::path(dir) / (key + ".co");
    const fs::path md = fs::path(dir) / (key + ".json");
    std::error_code ec;
    if(!fs::is_regular_file(co, ec) || !fs::is_regular_file(md, ec))
    {
        return nullptr;
    }
    const std::string bytes = readText(co.string());
    const std::string meta = readText(md.string());
    jitkcArtifact_t* art = nullptr;
    if(jitkcArtifactLoad(bytes.data(), bytes.size(), meta.c_str(), &art, nullptr)
       != JITKC_STATUS_SUCCESS)
    {
        return nullptr;
    }
    const std::vector<uint8_t> v(bytes.begin(), bytes.end());
    if(key != jitkcArtifactKey(art)
       || jitkc::codeObjectDigest(v) != jitkc::api::artifactOf(art).codeObjectDigest)
    {
        jitkcArtifactDestroy(art);
        return nullptr;
    }
    return art;
}

void cacheStore(const std::string& dir, const std::string& key, const jitkcArtifact_t* art)
{
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(dir, ec);
    // Temp names unique per process and per write, then rename: concurrent writers (several jitkc in
    // one build) never share a temp file, and each entry appears whole.
    static std::atomic<uint64_t> s_seq{0};
    const std::string tag = ".tmp" + std::to_string(jitkc::worker::proc::currentPid()) + "."
                            + std::to_string(s_seq++);
    const fs::path co = fs::path(dir) / (key + ".co");
    const fs::path md = fs::path(dir) / (key + ".json");
    const void* bytes;
    size_t n;
    jitkcArtifactCodeObject(art, &bytes, &n);
    const char* meta = jitkcArtifactMetadataJson(art);
    if(!writeFile(co.string() + tag, bytes, n)
       || !writeFile(md.string() + tag, meta, std::strlen(meta)))
    {
        return;
    }
    fs::rename(co.string() + tag, co, ec);
    fs::rename(md.string() + tag, md, ec);
}

// jitkcCompile, through the --cache directory when one is given.
jitkcStatus_t compileCached(jitkcContext_t* ctx,
                            const jitkcKernel_t* k,
                            const jitkcKnobs_t* kn,
                            const char* target,
                            const jitkcCompileOptions_t* opts,
                            const std::string& cacheDir,
                            jitkcArtifact_t** out,
                            jitkcDiag_t** d)
{
    std::array<char, JITKC_KEY_BYTES> key{};
    const bool cacheable
        = !cacheDir.empty() && opts->emit == 0
          && jitkcCompileKey(ctx, k, kn, target, opts, key.data(), key.size(), nullptr)
                 == JITKC_STATUS_SUCCESS;
    if(cacheable)
    {
        *out = cacheLookup(cacheDir, key.data());
        if(*out != nullptr)
        {
            return JITKC_STATUS_SUCCESS;
        }
    }
    jitkc::setPhase("compile (code generation runs in jitkc-worker)");
    const jitkcStatus_t s = jitkcCompile(ctx, k, kn, target, opts, out, d);
    jitkc::setPhase("compile: results");
    if(s == JITKC_STATUS_SUCCESS && cacheable)
    {
        cacheStore(cacheDir, key.data(), *out);
    }
    return s;
}

struct KernelDeleter
{
    void operator()(jitkcKernel_t* p) const
    {
        jitkcKernelDestroy(p);
    }
};
struct KnobsDeleter
{
    void operator()(jitkcKnobs_t* p) const
    {
        jitkcKnobsDestroy(p);
    }
};
struct ArtifactDeleter
{
    void operator()(jitkcArtifact_t* p) const
    {
        jitkcArtifactDestroy(p);
    }
};
using KernelPtr = std::unique_ptr<jitkcKernel_t, KernelDeleter>;
using KnobsPtr = std::unique_ptr<jitkcKnobs_t, KnobsDeleter>;
using ArtifactPtr = std::unique_ptr<jitkcArtifact_t, ArtifactDeleter>;

// The knob set of `values` for kernel k; null when a value does not fit the knob domain.
KnobsPtr knobsOf(const jitkcKernel_t* k, const json& values)
{
    jitkcKnobs_t* kn = nullptr;
    if(jitkcKnobsCreate(k, &kn) != JITKC_STATUS_SUCCESS)
    {
        return nullptr;
    }
    KnobsPtr p(kn);
    if(jitkcKnobsSetJson(kn, values.dump().c_str(), nullptr) != JITKC_STATUS_SUCCESS)
    {
        return nullptr;
    }
    return p;
}

// Empty when `values` is a knob vector `k` accepts, else jitkc's diagnostic.
std::string knobsError(const jitkcKernel_t* k, const json& values)
{
    jitkcKnobs_t* kn = nullptr;
    if(jitkcKnobsCreate(k, &kn) != JITKC_STATUS_SUCCESS)
    {
        return "no knob vector for the descriptor";
    }
    const KnobsPtr p(kn);
    jitkcDiag_t* d = nullptr;
    const jitkcStatus_t s = jitkcKnobsSetJson(kn, values.dump().c_str(), &d);
    std::string why;
    if(s != JITKC_STATUS_SUCCESS)
    {
        why = (d != nullptr) ? jitkcDiagMessage(d) : jitkcStatusString(s);
    }
    jitkcDiagDestroy(d);
    return why;
}

// Writes `text` unless the file already holds it: unchanged files keep their mtime.
bool writeIfChanged(const std::filesystem::path& p, std::string_view text)
{
    std::error_code ec;
    if(std::filesystem::is_regular_file(p, ec) && std::filesystem::file_size(p, ec) == text.size()
       && readText(p.string()) == text)
    {
        return true;
    }
    return writeFile(p.string(), text.data(), text.size());
}

// SHA-256 (FIPS 180-4) of `data`, lowercase hex: the digest the packer writes into each kpack UKD.
std::string sha256Hex(std::string_view data)
{
    static constexpr std::array<uint32_t, 64> ROUND_CONSTANTS
        = {0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
           0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
           0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
           0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
           0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
           0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
           0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
           0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
           0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
           0xc67178f2};
    std::array<uint32_t, 8> h = {0x6a09e667,
                                 0xbb67ae85,
                                 0x3c6ef372,
                                 0xa54ff53a,
                                 0x510e527f,
                                 0x9b05688c,
                                 0x1f83d9ab,
                                 0x5be0cd19};
    auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    const auto block = [&](const unsigned char* p) {
        std::array<uint32_t, 64> w{};
        for(size_t i = 0; i < 16; ++i)
        {
            w[i] = uint32_t(p[4 * i]) << 24 | uint32_t(p[4 * i + 1]) << 16
                   | uint32_t(p[4 * i + 2]) << 8 | uint32_t(p[4 * i + 3]);
        }
        for(size_t i = 16; i < 64; ++i)
        {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::array<uint32_t, 8> v = h;
        for(int i = 0; i < 64; ++i)
        {
            const uint32_t s1 = rotr(v[4], 6) ^ rotr(v[4], 11) ^ rotr(v[4], 25);
            const uint32_t ch = (v[4] & v[5]) ^ (~v[4] & v[6]);
            const uint32_t t1 = v[7] + s1 + ch + ROUND_CONSTANTS[i] + w[i];
            const uint32_t s0 = rotr(v[0], 2) ^ rotr(v[0], 13) ^ rotr(v[0], 22);
            const uint32_t maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            std::memmove(v.data() + 1, v.data(), 7 * sizeof(uint32_t));
            v[4] += t1;
            v[0] = t1 + s0 + maj;
        }
        for(int i = 0; i < 8; ++i)
        {
            h[i] += v[i];
        }
    };
    const auto* p = reinterpret_cast<const unsigned char*>(data.data());
    const size_t full = data.size() / 64 * 64;
    for(size_t i = 0; i < full; i += 64)
    {
        block(p + i);
    }
    std::array<unsigned char, 128> tail{};
    const size_t rem = data.size() - full;
    if(rem != 0u)
    {
        std::memcpy(tail.data(), p + full, rem);
    }
    tail[rem] = 0x80;
    const size_t tailLen = rem + 1 + 8 <= 64 ? 64 : 128;
    const uint64_t bits = uint64_t(data.size()) * 8;
    for(int i = 0; i < 8; ++i)
    {
        tail[tailLen - 1 - i] = static_cast<unsigned char>(bits >> (8 * i));
    }
    block(tail.data());
    if(tailLen == 128)
    {
        block(tail.data() + 64);
    }
    std::array<char, 65> hex{};
    for(size_t i = 0; i < 8; ++i)
    {
        std::snprintf(hex.data() + 8 * i, 9, "%08x", h[i]);
    }
    return {hex.data(), 64};
}

// The content key in an AOT object's file name "<kernel>-<32 hex>.co"; empty for any other name.
std::string objectKey(const std::string& kernel, const std::string& file)
{
    constexpr size_t KEY_LEN = JITKC_KEY_BYTES - 1;
    if(file.size() != kernel.size() + 1 + KEY_LEN + 3 || !file.starts_with(kernel)
       || file[kernel.size()] != '-' || !file.ends_with(".co"))
    {
        return {};
    }
    const std::string key = file.substr(kernel.size() + 1, KEY_LEN);
    return key.find_first_not_of("0123456789abcdef") == std::string::npos ? key : std::string();
}

// The bundle path of module "a.b": "a/b.lua".
std::string moduleBundleFile(std::string module)
{
    std::ranges::replace(module, '.', '/');
    return module + ".lua";
}

// jitkc_artifact of an AOT UKD: the artifact metadata without build paths (modules[].path), compact,
// keys sorted. Identical inputs give identical text wherever the build ran.
std::string shippedArtifactJson(const char* metadata)
{
    json m = json::parse(metadata);
    if(const auto it = m.find("modules"); it != m.end() && it->is_array())
    {
        for(json& mod : *it)
        {
            if(mod.is_object())
            {
                mod.erase("path");
            }
        }
    }
    return m.dump();
}

// hipDNN's descriptor loader keys each kernel by its metadata tuple, every KMD field with the kernel's value or
// the field's default (KernelIngestorStateManager::completeMetadata, matcher-only fields included), and drops
// the whole engine when two kernels that reach one device at the same arch tier share a tuple. The UKDs of one
// KDP all carry the KDP's arch, so any two of them compete. This tuple leaves out jitkc_artifact and
// jitkc_descriptor: they tell apart only objects compiled from knob vectors the other fields cannot, which the
// kernel matcher and score cannot tell apart either. Returns one line per UKD of `ukds` (KDP `kdpFile`) whose
// tuple an earlier one carries.
std::vector<std::string>
    duplicateTuples(const json& kmdFields, const std::string& kdpFile, const json& ukds)
{
    std::vector<std::string> bad;
    std::map<std::string, std::string> first; // tuple -> the first UKD carrying it
    for(const json& ukd : ukds)
    {
        const json meta = ukd.value("metadata", json::object());
        json tuple = json::object();
        for(const json& f : kmdFields)
        {
            const std::string n = f.value("name", "");
            if(n == "jitkc_artifact" || n == "jitkc_descriptor")
            {
                continue;
            }
            tuple[n] = meta.contains(n) ? meta.at(n) : f.value("default_value", json());
        }
        const std::string ukdName = ukd.value("name", std::string("<unnamed>"));
        const auto [it, fresh] = first.emplace(tuple.dump(), ukdName);
        if(!fresh)
        {
            bad.push_back(cat({kdpFile,
                               " ",
                               ukdName,
                               ": duplicates the metadata tuple of ",
                               it->second,
                               " over the KMD fields ",
                               tuple.dump(),
                               "; hipDNN's loader drops the engine.",
                               " The knobs that tell them apart must be KMD fields",
                               " (hipdnn.metadata_knobs)"}));
        }
    }
    return bad;
}

// The processors a generic target's object runs on: an hsaco UKD and the generic target's JIT KDP list each, so a
// host's packer or stager can place the entry in each member's pack. A JIT entry names its generic target in
// jitkc_target (see jitkc hipdnn).
json targetMembers(const std::string& arch)
{
    if(arch == "gfx11-generic")
    {
        return {
            "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153"};
    }
    if(arch == "gfx12-generic")
    {
        return {"gfx1200", "gfx1201"};
    }
    if(arch == "gfx9-4-generic")
    {
        return {"gfx942", "gfx950"};
    }
    return {arch};
}

// Whether `arch` is a generic target, one whose objects run on other processors (targetMembers).
bool isGenericTarget(const std::string& arch)
{
    return targetMembers(arch) != json::array({arch});
}

// The JIT KDP of the generic target `arch`: its UKDs carry jitkc_target, its `arch` lists the members.
std::string genericJitKdpFile(const std::string& name, const std::string& arch)
{
    return name + "." + arch + ".jit.kdp.json";
}

// What --verify and --verify-only read back.
struct AotLayout
{
    std::string name, descFile, kernelFile;
    std::filesystem::path out, manifest;
    std::vector<std::string> archs;
    // The archs with at least one AOT variant: each has a `<name>.<arch>.kdp.json`; the others have none.
    std::set<std::string> kdpArchs;
    // The full knob vector of each shipped variant, by "<arch>/<UKD name>".
    const std::map<std::string, const json*>* vectors = nullptr;
    bool artifactFields = true;
};

// The drift checks over an AOT output directory, everything read from disk except the object digests when
// `objectDigests` is given (--verify runs before the manifest is written); null reads the manifest's
// `objects`. Returns one line per failure:
//   (a) each AOT UKD's content key, from the shipped descriptor copy (else the source descriptor), its full
//       knob vector, its arch and no fusion, equals the key in its object's file name;
//   (b) each object's sha256 equals its `objects` entry;
//   (c) jitkcArtifact_t, when present, names the file key, the UKD symbol and the KDP arch; the UKD's knob
//       metadata is a subset of the full knob vector (artifact.knobs, else the shipped variant's);
//   (d) every <kernel>-<key>.co in the directory and in the manifest is named by a UKD, every named object
//       exists, and exactly the archs with AOT variants have a KDP;
//   (e) when a UKD references the bundle: the descriptor, the kernel file and every imported module are
//       bundled, and every module digests.json lists is present;
//   (f) no two UKDs of one KDP carry the same metadata tuple (duplicateTuples), over `<kernel>.kmd.json`;
//   (g) a JIT UKD's kernel_source is exactly {"kind": "jitkc", "descriptor": <the bundled descriptor>}: the
//       plugin SDK refuses any other key (a `knobs` key among them);
//   (h) the JIT KDP `<kernel>.kdp.json` names processors only and its UKDs carry no jitkc_target; each generic
//       target's JIT KDP `<kernel>.<generic>.jit.kdp.json` lists the generic target's members, and each of its
//       UKDs carries jitkc_target, the generic target.
//   (i) every JIT UKD's metadata without the jitkc_* fields is a knob vector the descriptor accepts: each
//       field a declared knob with a value of its type and domain.
std::vector<std::string> verifyAot(jitkcContext_t* ctx,
                                   const jitkcKernel_t* source,
                                   const AotLayout& l,
                                   const json* objectDigests)
{
    namespace fs = std::filesystem;
    std::vector<std::string> bad;
    std::error_code ec;
    const auto readJson = [&](const fs::path& p, json& out) {
        if(!fs::is_regular_file(p, ec))
        {
            bad.push_back(p.string() + ": not found");
            return false;
        }
        try
        {
            const std::string text = readText(p.string());
            if(const auto err = jitkc::jsonNestingError(text, "the document"); !err.empty())
            {
                bad.push_back(p.string() + ": " + err);
                return false;
            }
            out = json::parse(text);
            return true;
        }
        catch(const std::exception& e)
        {
            bad.push_back(p.string() + ": " + e.what());
            return false;
        }
    };
    json manifestObjects = json::object();
    if(objectDigests == nullptr)
    {
        json manifest = json::object();
        readJson(l.manifest, manifest);
        if(manifest.is_object())
        {
            manifestObjects = manifest.value("objects", json::object());
        }
    }
    const json& objects = (objectDigests != nullptr) ? *objectDigests : manifestObjects;
    json kmd = json::object();
    readJson(l.out / (l.name + ".kmd.json"), kmd);
    const json kmdFields = kmd.is_object() ? kmd.value("fields", json::array()) : json::array();
    const auto checkTuples = [&](const std::string& kdpFile, const json& kdp) {
        for(std::string& line :
            duplicateTuples(kmdFields, kdpFile, kdp.value("kernelDescriptors", json::array())))
        {
            bad.push_back(std::move(line));
        }
    };

    KernelPtr bundled;
    const jitkcKernel_t* keyKernel = source;
    if(const fs::path copy = l.out / l.descFile; fs::is_regular_file(copy, ec))
    {
        jitkcKernel_t* kk = nullptr;
        jitkcDiag_t* d = nullptr;
        if(jitkcKernelLoadFile(ctx, copy.string().c_str(), &kk, &d) == JITKC_STATUS_SUCCESS)
        {
            bundled.reset(kk);
            keyKernel = kk;
        }
        else
        {
            bad.push_back(l.descFile + ": "
                          + ((d != nullptr) ? jitkcDiagMessage(d) : "cannot load"));
        }
        jitkcDiagDestroy(d);
    }

    const jitkcCompileOptions_t opts{
        .structSize = sizeof(jitkcCompileOptions_t), .emit = 0, .fusionJson = nullptr};
    std::set<std::string> named;
    bool referencesBundle = false;
    for(const std::string& arch : l.archs)
    {
        const std::string kdpFile = l.name + "." + arch + ".kdp.json";
        if(!l.kdpArchs.contains(arch))
        {
            if(fs::exists(l.out / kdpFile, ec))
            {
                bad.push_back(
                    cat({kdpFile, ": ", arch, " has no AOT variant, but the KDP exists"}));
            }
            continue;
        }
        json kdp;
        if(!readJson(l.out / kdpFile, kdp))
        {
            continue;
        }
        checkTuples(kdpFile, kdp); // (f)
        for(const json& ukd : kdp.value("kernelDescriptors", json::array()))
        {
            const std::string where = kdpFile + " " + ukd.value("name", std::string("<unnamed>"));
            try
            {
                const json ks = ukd.value("kernel_source", json::object());
                if(ks.value("kind", "") != "hsaco")
                {
                    bad.push_back(where + ": kernel_source kind is not hsaco");
                    continue;
                }
                const std::string file = ks.value("file", "");
                const std::string symbol = ks.value("symbol", "");
                named.insert(file);
                const std::string fileKey = objectKey(l.name, file);
                if(fileKey.empty())
                {
                    bad.push_back(cat({where,
                                       ": object '",
                                       file,
                                       "' is not named ",
                                       l.name,
                                       "-<32 hex key>.co"}));
                    continue;
                }
                // (b), (d)
                const fs::path obj = l.out / file;
                if(!fs::is_regular_file(obj, ec))
                {
                    bad.push_back(cat({where, ": object ", file, " is missing"}));
                }
                else if(!objects.contains(file))
                {
                    bad.push_back(cat({where, ": the manifest has no sha256 for ", file}));
                }
                else if(objects.at(file) != json(sha256Hex(readText(obj.string()))))
                {
                    bad.push_back(
                        cat({where,
                             ": the sha256 of ",
                             file,
                             " differs from the manifest's (the object changed after the build)"}));
                }

                const json meta = ukd.value("metadata", json::object());
                json knobMeta = json::object();
                for(auto it = meta.begin(); it != meta.end(); ++it)
                {
                    if(!it.key().starts_with("jitkc_"))
                    {
                        knobMeta[it.key()] = it.value();
                    }
                }
                const std::string artText = meta.value("jitkc_artifact", "");
                const std::string descRef = meta.value("jitkc_descriptor", "");
                if(l.artifactFields && (artText.empty() || descRef.empty()))
                {
                    bad.push_back(where + ": jitkc_artifact and jitkc_descriptor must both be set");
                }
                if(!descRef.empty())
                {
                    referencesBundle = true;
                    if(descRef != l.descFile)
                    {
                        bad.push_back(cat({where,
                                           ": jitkc_descriptor '",
                                           descRef,
                                           "' is not '",
                                           l.descFile,
                                           "'"}));
                    }
                }
                // The full knob vector the object was compiled from.
                json knobs = knobMeta;
                if(!artText.empty())
                {
                    // (c)
                    if(const auto err = jitkc::jsonNestingError(artText, "jitkc_artifact");
                       !err.empty())
                    {
                        bad.push_back(std::string(where).append(": ").append(err));
                        continue;
                    }
                    const json art = json::parse(artText);
                    knobs = art.value("knobs", json::object());
                    if(art.value("key", "") != fileKey)
                    {
                        bad.push_back(cat({where,
                                           ": jitkc_artifact key '",
                                           art.value("key", ""),
                                           "' differs from the file key ",
                                           fileKey}));
                    }
                    if(art.value("symbol", "") != symbol)
                    {
                        bad.push_back(cat({where,
                                           ": jitkc_artifact symbol '",
                                           art.value("symbol", ""),
                                           "' differs from kernel_source.symbol '",
                                           symbol,
                                           "'"}));
                    }
                    if(art.value("target", "") != arch)
                    {
                        bad.push_back(cat({where,
                                           ": jitkc_artifact target '",
                                           art.value("target", ""),
                                           "' differs from the KDP arch ",
                                           arch}));
                    }
                }
                else if(l.vectors != nullptr)
                {
                    // Without the artifact, the full vector is the shipped variant's (metadata_knobs may
                    // leave knobs out of the metadata).
                    if(const auto it = l.vectors->find(arch + "/" + ukd.value("name", ""));
                       it != l.vectors->end())
                    {
                        knobs = *it->second;
                    }
                }
                // The metadata the engine matches on is a subset of the vector the object was
                // compiled from: a field that is not one of its knobs names another kernel.
                for(auto it = knobMeta.begin(); it != knobMeta.end(); ++it)
                {
                    if(!knobs.contains(it.key()) || knobs.at(it.key()) != it.value())
                    {
                        bad.push_back(cat({where,
                                           ": metadata ",
                                           it.key(),
                                           "=",
                                           it.value().dump(),
                                           artText.empty() ? " is not in the knob vector "
                                                           : " is not in jitkc_artifact knobs ",
                                           knobs.dump()}));
                    }
                }
                // (a)
                std::array<char, JITKC_KEY_BYTES> key{};
                if(const KnobsPtr kn = knobsOf(keyKernel, knobs); !kn)
                {
                    bad.push_back(
                        cat({where, ": knobs ", knobs.dump(), " do not fit the descriptor"}));
                }
                else if(jitkcCompileKey(ctx,
                                        keyKernel,
                                        kn.get(),
                                        arch.c_str(),
                                        &opts,
                                        key.data(),
                                        key.size(),
                                        nullptr)
                        != JITKC_STATUS_SUCCESS)
                {
                    bad.push_back(
                        cat({where, ": no content key for ", knobs.dump(), " on ", arch}));
                }
                else if(fileKey != key.data())
                {
                    bad.push_back(cat({where,
                                       ": the descriptor gives key ",
                                       key.data(),
                                       ", the object name ",
                                       fileKey,
                                       " (an input changed since the build)"}));
                }
            }
            catch(const std::exception& e)
            {
                bad.push_back(where + ": " + e.what());
            }
        }
    }

    // The JIT KDPs: the processors' one, then one per generic target. `generic` is empty for the processors'.
    std::vector<std::pair<std::string, std::string>> jitKdps = {{l.name + ".kdp.json", ""}};
    for(const std::string& arch : l.archs)
    {
        if(isGenericTarget(arch))
        {
            jitKdps.emplace_back(genericJitKdpFile(l.name, arch), arch);
        }
    }
    for(const auto& [jitFile, generic] : jitKdps)
    {
        json kdp;
        if(!fs::is_regular_file(l.out / jitFile, ec) || !readJson(l.out / jitFile, kdp))
        {
            continue;
        }
        checkTuples(jitFile, kdp); // (f)
        const json arch = kdp.value("arch", json::array());
        if(!generic.empty() && arch != targetMembers(generic)) // (h)
        {
            bad.push_back(
                cat({jitFile, ": arch ", arch.dump(), " is not ", generic, "'s members"}));
        }
        for(const json& a : arch)
        {
            if(generic.empty() && a.is_string() && isGenericTarget(a.get<std::string>())) // (h)
            {
                bad.push_back(cat({jitFile,
                                   ": arch names the generic target ",
                                   a.get<std::string>(),
                                   "; its JIT UKDs belong in ",
                                   genericJitKdpFile(l.name, a.get<std::string>())}));
            }
        }
        for(const json& ukd : kdp.value("kernelDescriptors", json::array()))
        {
            const json ks = ukd.value("kernel_source", json::object());
            const std::string where = jitFile + " " + ukd.value("name", std::string());
            if(ks != json{{"kind", "jitkc"}, {"descriptor", l.descFile}}) // (g)
            {
                bad.push_back(where + R"(: kernel_source is not {"kind": "jitkc", "descriptor": ")"
                              + l.descFile + "\"}");
            }
            const json meta = ukd.value("metadata", json::object());
            // (i) the provider compiles a JIT UKD's metadata without the jitkc_* fields as its knob
            // vector, and refuses a field that is not a knob of the descriptor or a value it does not
            // accept.
            json knobMeta = json::object();
            for(auto it = meta.begin(); it != meta.end(); ++it)
            {
                if(!it.key().starts_with("jitkc_"))
                {
                    knobMeta[it.key()] = it.value();
                }
            }
            if(const std::string why = knobsError(keyKernel, knobMeta); !why.empty())
            {
                bad.push_back(cat({where,
                                   ": metadata knobs ",
                                   knobMeta.dump(),
                                   " do not fit the descriptor: ",
                                   why}));
            }
            const json target = meta.contains("jitkc_target") ? meta.at("jitkc_target") : json();
            if(generic.empty() ? !target.is_null() : target != generic) // (h)
            {
                bad.push_back(cat({where,
                                   ": jitkc_target ",
                                   target.dump(),
                                   ", expected ",
                                   generic.empty() ? std::string("none") : generic}));
            }
            referencesBundle = true;
        }
    }

    // (d)
    for(const auto& e : fs::directory_iterator(l.out, ec))
    {
        const std::string f = e.path().filename().string();
        if(e.is_regular_file(ec) && !objectKey(l.name, f).empty() && (!named.contains(f)))
        {
            bad.push_back(f + ": stray object, named by no UKD");
        }
    }
    for(auto it = objects.begin(); it != objects.end(); ++it)
    {
        if(!named.contains(it.key()))
        {
            bad.push_back("manifest object " + it.key() + " is named by no UKD");
        }
    }

    // (e)
    if(referencesBundle)
    {
        for(const std::string& f : {l.descFile, l.kernelFile})
        {
            if(!fs::is_regular_file(l.out / f, ec))
            {
                bad.push_back(f + ": referenced by a UKD but not bundled");
            }
        }
        const char* mj = nullptr;
        jitkcDiag_t* d = nullptr;
        if(jitkcKernelModulesJson(ctx, source, &mj, &d) == JITKC_STATUS_SUCCESS)
        {
            const json imported = json::parse(mj).value("modules", json::array());
            const fs::path digestsFile = l.out / "jitkc_modules" / jitkc::BUNDLE_DIGESTS;
            json digests = json::object();
            if(!imported.empty() && readJson(digestsFile, digests))
            {
                for(const json& m : imported)
                {
                    if(!digests.value("modules", json::object()).contains(m.value("name", "")))
                    {
                        bad.push_back("jitkc_modules/" + std::string(jitkc::BUNDLE_DIGESTS)
                                      + ": module " + m.value("name", "") + " is not listed");
                    }
                }
            }
        }
        else
        {
            bad.push_back(
                std::string("modules: ")
                + ((d != nullptr) ? jitkcDiagMessage(d) : "cannot resolve the kernel's imports"));
        }
        jitkcDiagDestroy(d);
    }
    if(const fs::path mods = l.out / "jitkc_modules"; fs::is_directory(mods, ec))
    {
        json digests;
        if(readJson(mods / jitkc::BUNDLE_DIGESTS, digests))
        {
            const json listed = digests.value("modules", json::object());
            for(auto it = listed.begin(); it != listed.end(); ++it)
            {
                if(!fs::is_regular_file(mods / moduleBundleFile(it.key()), ec))
                {
                    bad.push_back("jitkc_modules/" + moduleBundleFile(it.key()) + ": module "
                                  + it.key() + " is listed in " + jitkc::BUNDLE_DIGESTS
                                  + " but not bundled");
                }
            }
        }
    }
    return bad;
}

// jitkc hipdnn: the hipDNN descriptor set of a jitkc descriptor (docs/cli.md, docs/hipdnn-integration.md).
// The knob space of a schema's knobs ({name, values} pairs in descriptor order): one axis per knob with a
// non-empty domain (a knob without one keeps its default); dimOf[i] is axis i's position in dims.
struct KnobSpace
{
    std::vector<jitkc::desc::KnobAxis> axes;
    std::vector<size_t> dimOf;
};
KnobSpace knobSpaceOf(const std::vector<std::pair<std::string, json>>& dims)
{
    KnobSpace s;
    for(size_t i = 0; i < dims.size(); ++i)
    {
        const auto& [n, v] = dims[i];
        if(v.empty())
        {
            continue;
        }
        jitkc::desc::KnobAxis ax{.name = n, .values = {}};
        for(const json& x : v)
        {
            if(x.is_boolean())
            {
                ax.values.emplace_back(x.get<bool>());
            }
            else if(x.is_number_integer())
            {
                ax.values.emplace_back(x.get<int64_t>());
            }
            else
            {
                ax.values.emplace_back(x.get<std::string>());
            }
        }
        s.axes.push_back(std::move(ax));
        s.dimOf.push_back(i);
    }
    return s;
}

// hipdnn.auxiliaries: the descriptors (paths relative to this one) of auxiliary kernels the engine
// launches beside this one: pre-passes, transforms, reductions. Each ships as its own bundle (its
// descriptor, kernel file and jitkc_modules/) in <out>/jitkc_aux/<name>/, and every UKD names them all in the
// KMD string field jitkc_auxiliaries: a JSON object {name: path relative to the UKD's directory}.
struct HipdnnAuxiliary
{
    std::string name;
    std::filesystem::path descriptor;
    std::string kernelFile;
    json modules; // jitkcKernelModulesJson: what its bundle's jitkc_modules/ holds
};

int parseHipdnnAuxiliaries(const json& hd,
                           const std::string& descPath,
                           const std::string& name,
                           std::vector<HipdnnAuxiliary>& auxiliaries,
                           json& auxPaths)
{
    namespace fs = std::filesystem;
    const auto fail = [](const std::string& msg) {
        return report(false, {{"stage", "hipdnn"}, {"diagnostic", msg}});
    };
    if(!hd.contains("auxiliaries"))
    {
        return 0;
    }
    const json& list = hd["auxiliaries"];
    if(!list.is_array())
    {
        return fail("hipdnn.auxiliaries must be an array of descriptor paths");
    }
    for(const json& entry : list)
    {
        if(!entry.is_string() || entry.get<std::string>().empty())
        {
            return fail("hipdnn.auxiliaries: " + entry.dump() + " is not a descriptor path");
        }
        const fs::path path = fs::path(descPath).parent_path() / entry.get<std::string>();
        std::error_code ec;
        if(!fs::is_regular_file(path, ec))
        {
            return fail("hipdnn.auxiliaries: no descriptor " + entry.dump());
        }
        const std::string auxText = readText(path.string());
        if(const auto err = jitkc::jsonNestingError(auxText, "the document"); !err.empty())
        {
            return fail("hipdnn.auxiliaries: " + path.string() + ": " + err);
        }
        const json aux = json::parse(auxText, nullptr, false);
        const std::string auxName
            = aux.is_object() && aux.contains("name") && aux["name"].is_string()
                  ? aux["name"].get<std::string>()
                  : std::string();
        // The name is a folder of the output (jitkc_aux/<name>/): one every platform can open.
        if(const std::string err = jitkc::portableComponentError(auxName);
           !auxName.empty() && !err.empty())
        {
            return fail(std::string("hipdnn.auxiliaries: ")
                            .append(entry.dump())
                            .append(" is named '")
                            .append(auxName)
                            .append("', which cannot name an output folder: ")
                            .append(err));
        }
        if(auxName.empty() || auxName.find_first_of("/\\.") != std::string::npos)
        {
            return fail("hipdnn.auxiliaries: " + entry.dump()
                        + " is not a jitkc descriptor with a plain name");
        }
        if(auxName == name)
        {
            return fail("hipdnn.auxiliaries: " + entry.dump() + " has this descriptor's name");
        }
        if(auxPaths.contains(auxName))
        {
            return fail("hipdnn.auxiliaries: two auxiliaries are named '" + auxName + "'");
        }
        const std::string auxKernel = aux.value("kernel", auxName + ".jitkc");
        if(auxKernel.find("..") != std::string::npos || fs::path(auxKernel).is_absolute())
        {
            return fail("hipdnn.auxiliaries: " + entry.dump()
                        + " names a kernel file outside its own directory");
        }
        auxPaths[auxName] = "jitkc_aux/" + auxName + "/" + path.filename().string();
        auxiliaries.push_back({.name = auxName, .descriptor = path, .kernelFile = auxKernel});
    }
    return 0;
}

// The modules each auxiliary imports (HipdnnAuxiliary::modules), resolved as a compile resolves them, before
// anything is written. A module not found is an error: the bundle would not be self-contained.
int resolveHipdnnAuxiliaries(jitkcContext_t* ctx, std::vector<HipdnnAuxiliary>& auxiliaries)
{
    for(HipdnnAuxiliary& aux : auxiliaries)
    {
        jitkcKernel_t* auxKernel = nullptr;
        jitkcDiag_t* d = nullptr;
        if(const jitkcStatus_t st
           = jitkcKernelLoadFile(ctx, aux.descriptor.string().c_str(), &auxKernel, &d);
           st != JITKC_STATUS_SUCCESS)
        {
            return failDiag("hipdnn", st, d);
        }
        const std::unique_ptr<jitkcKernel_t, void (*)(jitkcKernel_t*)> owned(auxKernel,
                                                                             jitkcKernelDestroy);
        const char* mj = nullptr;
        if(const jitkcStatus_t st = jitkcKernelModulesJson(ctx, auxKernel, &mj, &d);
           st != JITKC_STATUS_SUCCESS)
        {
            return failDiag("hipdnn", st, d);
        }
        aux.modules = json::parse(mj);
        if(!aux.modules["missing"].empty())
        {
            return report(false,
                          {{"stage", "hipdnn"},
                           {"diagnostic",
                            "auxiliary " + aux.name
                                + ": imported modules not found, output would not be "
                                  "self-contained"},
                           {"missing", aux.modules["missing"]}});
        }
    }
    return 0;
}

// The auxiliary bundles (hipdnn.auxiliaries): each descriptor and kernel file byte-identical in
// <out>/jitkc_aux/<name>/, and every module it imports in <out>/jitkc_aux/<name>/jitkc_modules/ with its
// digest list, as the main bundle. They ship whatever the main bundle does: an auxiliary always compiles at
// plan build. Files a previous run left under <out>/jitkc_aux/ that this one did not write are removed.
void writeHipdnnAuxiliaries(const std::filesystem::path& outDir,
                            const std::vector<HipdnnAuxiliary>& auxiliaries,
                            std::vector<std::string>& inputs,
                            std::vector<std::string>& written)
{
    namespace fs = std::filesystem;
    const fs::path auxRoot = outDir / "jitkc_aux";
    std::set<std::string> keep;
    const auto putAux = [&](const fs::path& to, const std::string& text) {
        fs::create_directories(to.parent_path());
        writeIfChanged(to, text);
        keep.insert(to.lexically_normal().string());
        written.push_back(to.lexically_relative(outDir).generic_string());
    };
    for(const HipdnnAuxiliary& aux : auxiliaries)
    {
        const fs::path dir = auxRoot / aux.name;
        const fs::path kernelPath = aux.descriptor.parent_path() / aux.kernelFile;
        inputs.push_back(fs::absolute(aux.descriptor).string());
        inputs.push_back(fs::absolute(kernelPath).string());
        putAux(dir / aux.descriptor.filename(), readTextLf(aux.descriptor.string()));
        putAux(dir / aux.kernelFile, readTextLf(kernelPath.string()));
        const json& mods = aux.modules;
        json digests = json::object();
        for(const json& m : mods["modules"])
        {
            const std::string bp = m["bundle_path"].get<std::string>();
            const std::string mpath = m["path"].get<std::string>();
            const bool embedded = mpath.starts_with("embedded:");
            std::string text;
            if(embedded)
            {
                const std::string* t = jitkc::embeddedStdFile(bp.substr(4));
                text = (t != nullptr) ? *t : std::string();
            }
            else
            {
                inputs.push_back(fs::absolute(mpath).string());
                text = readTextLf(mpath);
            }
            putAux(dir / "jitkc_modules" / bp, text);
            digests[m["name"].get<std::string>()] = m["digest"];
        }
        if(!digests.empty())
        {
            putAux(dir / "jitkc_modules" / jitkc::BUNDLE_DIGESTS,
                   json{{"modules", digests}, {"std_version", mods["std_version"]}}.dump(1) + "\n");
        }
    }
    std::error_code ec;
    if(auxiliaries.empty())
    {
        fs::remove_all(auxRoot, ec);
    }
    else if(fs::exists(auxRoot, ec))
    {
        std::vector<fs::path> stale;
        for(const auto& e : fs::recursive_directory_iterator(auxRoot, ec))
        {
            if(e.is_regular_file(ec) && !keep.contains(e.path().lexically_normal().string()))
            {
                stale.push_back(e.path());
            }
        }
        for(const auto& e : fs::directory_iterator(auxRoot, ec))
        {
            const bool declared = std::ranges::any_of(auxiliaries, [&e](const HipdnnAuxiliary& x) {
                return x.name == e.path().filename().string();
            });
            if(!declared)
            {
                stale.push_back(e.path()); // an auxiliary this run no longer ships
            }
        }
        for(const fs::path& p : stale)
        {
            fs::remove_all(p, ec);
        }
    }
}

// Earlier jitkc versions wrote the auxiliary bundles to <out>/aux/<name>/, a folder Windows cannot open (AUX
// is a reserved device name). The files the previous run's manifest lists there are removed, so the output
// does not keep both trees; a listed file that is an input of this run (-o is the source tree) stays, and so
// does anything the manifest does not list. Folders left empty go too.
void removeLegacyAuxiliaries(const std::filesystem::path& outDir,
                             const std::filesystem::path& manifestPath,
                             const std::vector<std::string>& inputs)
{
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path legacy = outDir / "aux";
    if(!fs::is_directory(legacy, ec) || !fs::is_regular_file(manifestPath, ec))
    {
        return;
    }
    const json previous = json::parse(readText(manifestPath.string()), nullptr, false);
    if(!previous.is_object() || !previous.contains("files") || !previous["files"].is_array())
    {
        return;
    }
    for(const json& f : previous["files"])
    {
        if(!f.is_string() || !f.get<std::string>().starts_with("aux/"))
        {
            continue;
        }
        const fs::path p = (outDir / fs::path(f.get<std::string>())).lexically_normal();
        if(std::ranges::any_of(inputs, [&](const std::string& in) {
               std::error_code e;
               return fs::equivalent(p, in, e);
           }))
        {
            continue;
        }
        fs::remove(p, ec);
    }
    // Empty folders, deepest first.
    std::vector<fs::path> dirs;
    for(const auto& e : fs::recursive_directory_iterator(legacy, ec))
    {
        if(e.is_directory(ec))
        {
            dirs.push_back(e.path());
        }
    }
    std::ranges::sort(dirs, [](const fs::path& x, const fs::path& y) {
        return std::distance(x.begin(), x.end()) > std::distance(y.begin(), y.end());
    });
    dirs.push_back(legacy);
    for(const fs::path& d : dirs)
    {
        if(fs::is_empty(d, ec))
        {
            fs::remove(d, ec);
        }
    }
}

int runHipdnn(const Args& a,
              jitkcContext_t* ctx,
              jitkcKernel_t* k,
              bool haveInputsReadAt,
              std::filesystem::file_time_type inputsReadAt)
{
    namespace fs = std::filesystem;
    const auto fail = [](const std::string& msg) {
        return report(false, {{"stage", "hipdnn"}, {"diagnostic", msg}});
    };
    if(a.out.empty())
    {
        return usage();
    }
    const bool aot = a.aot || a.verifyOnly;
    if(!aot && (a.aotSelectGiven || a.artifactFieldsGiven || a.verify))
    {
        return fail("--aot-select, --artifact-fields, --no-artifact-fields and --verify need --aot "
                    "(or --verify-only)");
    }
    if(a.aotSelect != "all" && a.aotSelect != "defaults")
    {
        return fail("--aot-select must be 'all' or 'defaults', not '" + a.aotSelect + "'");
    }
    const bool artifactFields = aot && a.artifactFields;
    const bool selectDefaults = a.aotSelect == "defaults";

    json src = json::parse(readText(a.desc));
    json hd = src.value("hipdnn", json::object());
    const std::string name = src["name"];
    // The name starts every output file's name (<name>.kdp.json, ...): it must be one every platform opens
    // (core/portable_path.h). The whole tree is checked before it is written, below.
    if(const std::string err = jitkc::portableComponentError(name); !err.empty())
    {
        return fail("descriptor name '" + name + "' cannot name the output files: " + err);
    }
    const std::string engine = hd.value("engine", "jitkc:" + name);
    json sym = hd.value("symbols", json::object());
    for(const char* s : {"graph_match", "kernel_match", "score", "dispatch"})
    {
        if(!sym.contains(s))
        {
            return report(
                false,
                {{"diagnostic", std::string("descriptor hipdnn.symbols needs '") + s + "'"}});
        }
    }
    // --arch a,b,c: the archs a UKD must be valid on (at least one). Each must be a target jitkc knows; an
    // unknown one is an error rather than a silently empty catalog.
    std::vector<std::string> archs;
    {
        size_t pos = 0;
        while(pos <= a.arch.size())
        {
            const size_t c = a.arch.find(',', pos);
            archs.push_back(
                a.arch.substr(pos, c == std::string::npos ? std::string::npos : c - pos));
            if(c == std::string::npos)
            {
                break;
            }
            pos = c + 1;
        }
        for(const std::string& arch : archs)
        {
            // A generic target is a target like any other: its objects are compiled for it, and its
            // jitkc_artifact names it, so a host can run the object on any member without recompiling.
            if(jitkcTargetFactsJson(arch.c_str()) == nullptr)
            {
                return fail("--arch: unknown target '" + arch + "'");
            }
        }
    }
    json schema = json::parse(jitkcKernelSchemaJson(k));
    // The jitkc_ prefix is the KMD's: the provider drops jitkc_* keys from every knob vector.
    for(const json& kj : schema["knobs"])
    {
        if(kj["name"].get<std::string>().starts_with("jitkc_"))
        {
            return fail("knob '" + kj["name"].get<std::string>()
                        + "': the jitkc_ prefix is reserved for the KMD fields jitkc_artifact, "
                          "jitkc_descriptor, jitkc_target and jitkc_auxiliaries");
        }
    }
    // An AOT UKD then carries part of its vector; the provider's fused fallback compiles artifact.knobs,
    // the full vector, so the two disagree on what the entry is.
    if(artifactFields && hd.contains("metadata_knobs"))
    {
        return fail("hipdnn.metadata_knobs is not supported with --artifact-fields; pass "
                    "--no-artifact-fields");
    }
    // KMD: one field per metadata knob (hipdnn.metadata_knobs, default every knob). Knobs left out of the
    // metadata are still compile inputs: an AOT code object is compiled from the full vector, so a catalog
    // can mirror another producer's KMD exactly. A JIT UKD carries only its metadata, and the provider
    // compiles the knobs left out at their defaults.
    std::vector<std::string> metaKnobs;
    if(hd.contains("metadata_knobs"))
    {
        for(const json& n : hd["metadata_knobs"])
        {
            metaKnobs.push_back(n.get<std::string>());
        }
    }
    else
    {
        for(const json& kj : schema["knobs"])
        {
            metaKnobs.push_back(kj["name"].get<std::string>());
        }
    }
    json fields = json::array();
    json tuning = json::array();
    std::vector<std::pair<std::string, json>> dims;
    // --aot-select defaults: the tuning knobs with a default, pinned to it.
    std::vector<std::pair<std::string, json>> pinned;
    for(const json& kj : schema["knobs"])
    {
        dims.emplace_back(kj["name"], kj["values"]);
        if(kj["role"] == "tuning" && kj.contains("default"))
        {
            pinned.emplace_back(kj["name"], kj["default"]);
        }
        if(std::ranges::find(metaKnobs, kj["name"].get<std::string>()) == metaKnobs.end())
        {
            continue;
        }
        std::string t = kj["type"] == "enum" ? "string" : kj["type"].get<std::string>();
        json f = {{"name", kj["name"]}, {"type", t}};
        if(kj.contains("default"))
        {
            f["default_value"] = kj["default"];
        }
        fields.push_back(f);
        if(kj["role"] == "tuning")
        {
            tuning.push_back(kj["name"]);
        }
    }
    json matcherOnly = json::array();
    for(const std::string& n : metaKnobs)
    {
        matcherOnly.push_back(n);
    }
    // The launch metadata and the bundled descriptor of an AOT UKD: matcher-only strings, empty on JIT
    // UKDs. The UED's knobs never list them.
    if(artifactFields)
    {
        for(const char* f : {"jitkc_artifact", "jitkc_descriptor"})
        {
            fields.push_back({{"name", f}, {"type", "string"}, {"default_value", ""}});
            matcherOnly.push_back(f);
        }
    }
    // The compile target of a JIT UKD for a generic target: a matcher-only string, never a knob. Declared when an
    // --arch target is generic; a UKD without it compiles for the device's processor.
    if(std::ranges::any_of(archs, isGenericTarget))
    {
        fields.push_back({{"name", "jitkc_target"}, {"type", "string"}, {"default_value", ""}});
        matcherOnly.push_back("jitkc_target");
    }
    std::vector<HipdnnAuxiliary> auxiliaries;
    json auxPaths = json::object();
    if(const int rc = parseHipdnnAuxiliaries(hd, a.desc, name, auxiliaries, auxPaths); rc != 0)
    {
        return rc;
    }
    const std::string auxField = auxPaths.empty() ? std::string() : auxPaths.dump();
    if(!auxField.empty())
    {
        fields.push_back(
            {{"name", "jitkc_auxiliaries"}, {"type", "string"}, {"default_value", ""}});
        matcherOnly.push_back("jitkc_auxiliaries");
    }

    const std::string kmdId = idFor(engine + "/kmd");
    const std::string uedId = idFor(engine + "/ued");
    const std::string umdId = idFor(engine + "/umd");
    const std::string uhdId = idFor(engine + "/uhd");
    const std::string uddId = idFor(engine + "/udd");
    const json kmd
        = {{"version", "1.0"}, {"id", kmdId}, {"name", engine + " knobs"}, {"fields", fields}};
    json ued = {{"version", "1.0"},
                {"id", uedId},
                {"name", engine},
                {"graph_match", {{"native", sym["graph_match"]}}},
                {"sort_kernel_catalog", {{"default", uhdId}}},
                {"metadata", kmdId},
                {"knobs", tuning}};
    // hipdnn.sdk_version: the newest graph schema the native graph matcher gates every field of (RFC 0020
    // §4.2). hipDNN offers the engine no graph that uses a newer schema feature (pass-by-value scalars are
    // 1.2.0), so without it the engine sees only baseline graphs.
    if(hd.contains("sdk_version"))
    {
        ued["sdk_version"] = hd["sdk_version"];
    }
    // hipdnn.revision: the UED's content revision (RFC 0019 Section 8.1). A kernel or catalog change bumps it and
    // keeps the UED id; absent, hipDNN reads revision 1.0.
    if(hd.contains("revision"))
    {
        ued["revision"] = hd["revision"];
    }
    // hipdnn.behavior_notes / hipdnn.numerical_notes: the engine's notes, copied to the UED as written, in
    // hipDNN's vocabulary (plugin SDK DescriptorLoader.hpp, behaviorNoteFromString / numericalNoteFromString),
    // whose loader drops the whole engine on an unknown name, so an unknown name fails here instead. A present
    // numerical_notes, even empty, is the engine's claim (an exact engine says []); absent says nothing.
    static const std::map<std::string, std::vector<std::string>> s_noteVocabulary
        = {{"behavior_notes", {"runtime_compilation", "supports_graph_capture"}},
           {"numerical_notes",
            {"tensor_core",
             "down_convert_inputs",
             "reduced_precision_reduction",
             "fft",
             "nondeterministic",
             "winograd",
             "winograd_tile_4x4",
             "winograd_tile_6x6",
             "winograd_tile_13x13",
             "strict_nan_prop"}}};
    for(const auto& [key, vocabulary] : s_noteVocabulary)
    {
        if(!hd.contains(key))
        {
            continue;
        }
        const json& notes = hd[key];
        if(!notes.is_array())
        {
            return fail("hipdnn." + key + " must be an array of note names");
        }
        std::set<std::string> seen;
        for(const json& note : notes)
        {
            if(!note.is_string()
               || std::ranges::find(vocabulary, note.get<std::string>()) == vocabulary.end())
            {
                return fail("hipdnn." + key + ": unknown note " + note.dump()
                            + " (hipDNN's loader would drop the engine)");
            }
            if(!seen.insert(note.get<std::string>()).second)
            {
                return fail("hipdnn." + key + ": " + note.dump() + " is listed twice");
            }
        }
        ued[key] = notes;
    }
    const json umd = {{"version", "1.0"},
                      {"id", umdId},
                      {"name", engine + " kernel match"},
                      {"scope", "kernel"},
                      {"match_symbol", sym["kernel_match"]}};
    const json uhd = {{"version", "1.0"},
                      {"id", uhdId},
                      {"name", engine + " score"},
                      {"adapter", "native"},
                      {"objective", "max"},
                      {"native", {{"symbol", sym["score"]}}}};
    const json udd = {{"version", "1.0"},
                      {"id", uddId},
                      {"name", engine + " dispatch"},
                      {"dispatch_symbol", sym["dispatch"]}};
    // hipdnn.catalog: the shipped subset of the enumerated vectors. An entry names some knobs, each with
    // one value or a list; a vector ships when every knob an entry names takes an allowed value. The
    // semantic knobs are usually left out, so each entry spans every dtype / mask / bucket. An entry naming
    // an unknown knob is an error, not an empty catalog. (A descriptor-level "catalog" file, below, instead
    // lists the variants per arch.)
    const json filter = hd.value("catalog", json::array());
    if(!filter.is_array())
    {
        return fail("hipdnn.catalog must be an array");
    }
    for(const json& entry : filter)
    {
        if(!entry.is_object())
        {
            return fail("hipdnn.catalog entries must be objects");
        }
        for(auto it = entry.begin(); it != entry.end(); ++it)
        {
            bool known = false;
            for(auto& [n, v] : dims)
            {
                known |= n == it.key();
            }
            if(!known)
            {
                return fail("hipdnn.catalog names unknown knob '" + it.key() + "'");
            }
        }
    }

    const std::string descFile = fs::path(a.desc).filename().string();
    std::vector<std::string> inputs = {fs::absolute(a.desc).string()};
    const std::string kfile = src.value("kernel", name + ".jitkc");
    inputs.push_back(fs::absolute(fs::path(a.desc).parent_path() / kfile).string());
    json catalog;
    if(src.contains("catalog"))
    {
        const fs::path cp = fs::path(a.desc).parent_path() / src["catalog"].get<std::string>();
        inputs.push_back(fs::absolute(cp).string());
        std::string err;
        const std::string text = readInput(cp.string(), "catalog", a.limits.catalog, err);
        if(!err.empty())
        {
            return report(false, {{"stage", "input"}, {"diagnostic", err}});
        }
        if(auto nest = jitkc::jsonNestingError(text, "catalog file " + cp.string()); !nest.empty())
        {
            return report(false, {{"stage", "input"}, {"diagnostic", nest}});
        }
        catalog = json::parse(text);
    }

    // The manifest: -o's <name>.manifest.json, or --manifest outside -o (a hipDNN descriptor tree takes
    // no manifest).
    const fs::path outDir = fs::absolute(a.out).lexically_normal();
    const fs::path inTreeManifest = outDir / (name + ".manifest.json");
    const fs::path manifestPath
        = a.manifest.empty() ? inTreeManifest : fs::absolute(a.manifest).lexically_normal();
    if(!a.manifest.empty())
    {
        const fs::path rel = manifestPath.lexically_relative(outDir);
        if(!rel.empty() && *rel.begin() != "..")
        {
            return fail("--manifest " + manifestPath.string() + " lies inside -o " + outDir.string()
                        + "; it must be written outside the descriptor tree");
        }
    }
    // The variants: the descriptor's catalog file ({"archs": {arch: [{name, priority, knobs}]}}), else
    // every knob vector hipdnn.catalog keeps, in enumeration order. shipped[i] lists, in order, the
    // variants that ship on archs[i]: its catalog rows, else the enumerated vectors valid on it.
    struct Variant
    {
        std::string name;
        int64_t priority = 0;
        json knobs;
        std::string tag; // enumerated vectors: "k=v_k=v", the arch-free UKD id seed
    };
    const auto validOn = [&](const json& knobs, const std::string& arch) {
        const KnobsPtr kn = knobsOf(k, knobs);
        return kn && jitkcCheck(k, kn.get(), arch.c_str(), nullptr) == JITKC_STATUS_SUCCESS;
    };
    std::vector<Variant> variants;
    std::vector<std::vector<size_t>> shipped(archs.size());
    std::optional<size_t> outsideCatalog = size_t(0); // null when the knob product passes a size_t
    if(!catalog.is_null())
    {
        const json rows = catalog.value("archs", json::object());
        for(size_t i = 0; i < archs.size(); ++i)
        {
            if(!rows.contains(archs[i]))
            {
                return fail("catalog has no variant list for '" + archs[i] + "'");
            }
            for(const json& r : rows.at(archs[i]))
            {
                Variant v{.name = r.value("name", ""),
                          .priority = r.value("priority", int64_t(0)),
                          .knobs = r.at("knobs"),
                          .tag = {}};
                if(!validOn(v.knobs, archs[i]))
                {
                    return fail("catalog variant '" + v.name + "' is not valid on " + archs[i]);
                }
                shipped[i].push_back(variants.size());
                variants.push_back(std::move(v));
            }
        }
    }
    else
    {
        // The vectors valid on some listed arch (and, with a hipdnn.catalog filter, inside it), from the shared
        // knob-space walk (desc/knob_space.h): constraints and filter entries prune as soon as the knobs they read
        // are bound, so the walk costs the shipped set, not the knob product. Shipped in the full walk's order
        // (increasing index, the first knob fastest).
        //
        // The product's size, when a size_t counts it. A catalog descriptor's product can pass 2^64 (thirty-odd
        // knobs, each filter entry pinning all of them): the walk still costs the entries, its points are then
        // ordered by their digits (jitkc::desc::knobIndexLess) rather than by index, and outside_catalog is null.
        const KnobSpace space = knobSpaceOf(dims);
        uint64_t total = 0;
        const bool counted = jitkc::desc::knobSpaceSize(space.axes, total) && total <= SIZE_MAX;
        if(!counted && filter.empty())
        {
            return fail("the knob space has more vectors than a size_t counts; add a "
                        "hipdnn.catalog filter");
        }
        jitkc::desc::KnobWalk walk;
        walk.targets = archs;
        walk.indexOrder = false;
        walk.maxVisits = a.walkBudget;
        for(const json& entry : filter)
        {
            std::vector<std::vector<bool>> masks;
            for(const size_t di : space.dimOf)
            {
                const auto& [n, v] = dims[di];
                std::vector<bool> mask;
                if(entry.contains(n))
                {
                    const json& want = entry.at(n);
                    for(const json& value : v)
                    {
                        mask.push_back(want.is_array()
                                           ? std::ranges::find(want, value) != want.end()
                                           : want == value);
                    }
                }
                masks.push_back(std::move(mask));
            }
            walk.filter.push_back(std::move(masks));
        }
        // A point found: its index when the product is counted, else its digits (one per axis).
        struct Found
        {
            uint64_t index = 0;
            std::vector<size_t> digits;
            std::vector<char> validOn; // per arch
        };
        std::vector<Found> found;
        const jitkc::desc::KnobWalkResult r = jitkc::desc::walkKnobSpace(
            jitkc::api::descriptorOf(k),
            space.axes,
            walk,
            [&](uint64_t idx, const std::vector<size_t>& digits, const std::vector<char>& validOn) {
                found.push_back({.index = idx,
                                 .digits = counted ? std::vector<size_t>() : digits,
                                 .validOn = validOn});
                return true;
            });
        if(r.budgetHit)
        {
            const std::optional<uint64_t> product
                = counted ? std::optional<uint64_t>(total) : std::nullopt;
            return report(false,
                          {{"stage", "knob space"},
                           {"diagnostic",
                            jitkc::desc::knobWalkBudgetDiagnostic(
                                jitkc::api::descriptorOf(k), "hipdnn", archs, r.visited, product)},
                           {"visited", r.visited},
                           {"space", counted ? json(total) : json(nullptr)}});
        }
        std::ranges::sort(found, [&](const Found& x, const Found& y) {
            return counted ? x.index < y.index : jitkc::desc::knobIndexLess(x.digits, y.digits);
        });
        if(!filter.empty())
        {
            outsideCatalog = counted ? std::optional<size_t>(
                                           total - jitkc::desc::filterSize(space.axes, walk.filter))
                                     : std::nullopt;
        }
        std::vector<size_t> digit(space.axes.size());
        for(const auto& [idx, digits, validOn] : found)
        {
            if(counted)
            {
                uint64_t rest = idx;
                for(size_t i = 0; i < space.axes.size(); ++i)
                {
                    digit[i] = rest % space.axes[i].values.size();
                    rest /= space.axes[i].values.size();
                }
            }
            const std::vector<size_t>& at = counted ? digit : digits;
            json kv = json::object();
            std::string tag;
            for(size_t i = 0; i < space.axes.size(); ++i)
            {
                const auto& [n, v] = dims[space.dimOf[i]];
                kv[n] = v[at[i]];
                tag += (tag.empty() ? "" : "_") + n + "="
                       + (kv[n].is_string() ? kv[n].get<std::string>() : kv[n].dump());
            }
            for(size_t i = 0; i < archs.size(); ++i)
            {
                if(validOn[i] != 0)
                {
                    shipped[i].push_back(variants.size());
                }
            }
            variants.push_back({.name = cat({name, ".", tag}),
                                .priority = 0,
                                .knobs = std::move(kv),
                                .tag = std::move(tag)});
        }
    }
    // The AOT selection: every shipped variant, or (defaults) those whose pinned knobs take their default.
    const auto selected = [&](const Variant& v) {
        if(!selectDefaults)
        {
            return true;
        }
        for(const auto& [n, def] : pinned)
        {
            if(v.knobs.contains(n) && v.knobs.at(n) != def)
            {
                return false;
            }
        }
        return true;
    };
    // Catalog variants carry no tag to seed a JIT UKD id with, so a catalog descriptor has no JIT
    // remainder: its AOT selection must be its shipped set.
    if(aot && !catalog.is_null())
    {
        for(size_t i = 0; i < archs.size(); ++i)
        {
            for(const size_t idx : shipped[i])
            {
                if(!selected(variants[idx]))
                {
                    return fail("--aot-select defaults: catalog variant '" + variants[idx].name
                                + "' on " + archs[i]
                                + " sets a tuning knob away from its default; a catalog "
                                  "descriptor's AOT selection must equal its catalog");
                }
            }
        }
    }

    std::map<std::string, const json*> shippedVectors;
    // The archs that get an AOT KDP: those with at least one selected variant. A KDP with no UKD is invalid
    // for hipDNN's loader and packer, so an arch whose selection is empty has none.
    std::set<std::string> kdpArchs;
    for(size_t i = 0; i < archs.size(); ++i)
    {
        for(const size_t idx : shipped[i])
        {
            shippedVectors.emplace(archs[i] + "/" + variants[idx].name, &variants[idx].knobs);
            if(selected(variants[idx]))
            {
                kdpArchs.insert(archs[i]);
            }
        }
    }
    const AotLayout layout{.name = name,
                           .descFile = descFile,
                           .kernelFile = kfile,
                           .out = outDir,
                           .manifest = manifestPath,
                           .archs = archs,
                           .kdpArchs = kdpArchs,
                           .vectors = &shippedVectors,
                           .artifactFields = artifactFields};
    const auto verifyReport = [&](const json* objectDigests) {
        const std::vector<std::string> bad = verifyAot(ctx, k, layout, objectDigests);
        if(bad.empty())
        {
            return 0;
        }
        return report(false, {{"stage", "verify"}, {"diagnostic", bad.front()}, {"failures", bad}});
    };
    if(a.verifyOnly)
    {
        if(const int rc = verifyReport(nullptr); rc != 0)
        {
            return rc;
        }
        return report(true,
                      {{"engine", engine},
                       {"archs", archs},
                       {"verified", true},
                       {"dir", a.out},
                       {"manifest", manifestPath.string()}});
    }

    const json provenance = {{"specialization_contract",
                              {{"schema_version", 1},
                               {"consumers",
                                {{{"engine_id", uedId},
                                  {"kmd_id", kmdId},
                                  {"metadata_fields", json::array()},
                                  {"matcher_only_fields", matcherOnly},
                                  {"bindings", json::object()},
                                  {"vocabulary", json::object()}}}}}}};

    // The values of the knobs `names` for a variant: its own, else the knob's default.
    const auto valuesOf = [&](const Variant& v, const std::vector<std::string>& names) {
        json values = json::object();
        for(const std::string& n : names)
        {
            if(v.knobs.contains(n))
            {
                values[n] = v.knobs.at(n);
            }
            else
            {
                for(const json& kj : schema["knobs"])
                {
                    if(kj["name"] == n && kj.contains("default"))
                    {
                        values[n] = kj["default"];
                    }
                }
            }
        }
        return values;
    };
    const auto metaOf = [&](const Variant& v) {
        json meta = valuesOf(v, metaKnobs);
        if(!auxField.empty())
        {
            meta["jitkc_auxiliaries"] = auxField;
        }
        return meta;
    };
    // A JIT UKD: the provider compiles the bundled descriptor with its metadata as the knob vector, for the device's
    // processor, or for `target` when it is a generic target (its jitkc_target).
    const auto jitUkd = [&](const Variant& v, const std::string& id, const std::string& target) {
        json meta = metaOf(v);
        if(isGenericTarget(target))
        {
            meta["jitkc_target"] = target;
        }
        return json{{"version", "1.0"},
                    {"id", id},
                    {"name", v.name},
                    {"kernel_source", {{"kind", "jitkc"}, {"descriptor", descFile}}},
                    {"metadata", std::move(meta)},
                    {"priority", v.priority}};
    };
    const auto kdpOf = [&](const std::string& id, const std::string& kdpName, json ukds) {
        return json{{"version", "1.0"},
                    {"id", id},
                    {"name", kdpName},
                    {"matchers", {umdId}},
                    {"engine", uedId},
                    {"dispatch", uddId},
                    {"kernelDescriptors", std::move(ukds)}};
    };
    // The variants each KDP below lists, checked before anything is compiled or written: two UKDs of one KDP
    // with the same metadata tuple make hipDNN's loader drop the engine (duplicateTuples).
    {
        const auto shippedAnywhere = [&](size_t idx) {
            for(size_t i = 0; i < archs.size(); ++i)
            {
                if(std::binary_search(shipped[i].begin(), shipped[i].end(), idx))
                {
                    return true;
                }
            }
            return false;
        };
        std::vector<std::pair<std::string, std::vector<size_t>>> kdps;
        if(aot || !catalog.is_null())
        {
            for(size_t i = 0; i < archs.size(); ++i)
            {
                std::vector<size_t> listed;
                for(const size_t idx : shipped[i])
                {
                    if(!aot || selected(variants[idx]))
                    {
                        listed.push_back(idx);
                    }
                }
                kdps.emplace_back(name + "." + archs[i] + ".kdp.json", std::move(listed));
            }
        }
        // The JIT remainder (--aot, no catalog), or the one JIT KDP of all targets.
        if(catalog.is_null())
        {
            std::vector<size_t> listed;
            for(size_t idx = 0; idx < variants.size(); ++idx)
            {
                if((!aot || !selected(variants[idx])) && shippedAnywhere(idx))
                {
                    listed.push_back(idx);
                }
            }
            kdps.emplace_back(name + ".kdp.json", std::move(listed));
        }
        std::vector<std::string> bad;
        for(const auto& [file, listed] : kdps)
        {
            json ukds = json::array();
            for(const size_t idx : listed)
            {
                ukds.push_back({{"name", variants[idx].name}, {"metadata", metaOf(variants[idx])}});
            }
            for(std::string& line : duplicateTuples(fields, file, ukds))
            {
                bad.push_back(std::move(line));
            }
        }
        if(!bad.empty())
        {
            return report(false,
                          {{"stage", "hipdnn"}, {"diagnostic", bad.front()}, {"failures", bad}});
        }
    }

    // Every path this run may write, checked before anything is: each name portable to every platform, and no
    // two differing only in case (core/portable_path.h). Code objects are content-keyed (hex), so one stands
    // for all.
    if(const int rc = resolveHipdnnAuxiliaries(ctx, auxiliaries); rc != 0)
    {
        return rc;
    }
    {
        std::vector<std::string> planned = {descFile,
                                            fs::path(kfile).generic_string(),
                                            name + ".kdp.json",
                                            name + "-0.co",
                                            std::string("jitkc_modules/") + jitkc::BUNDLE_DIGESTS};
        if(a.manifest.empty())
        {
            planned.push_back(inTreeManifest.filename().string());
        }
        for(const char* kind : {"kmd", "ued", "umd", "uhd", "udd"})
        {
            planned.push_back(cat({name, ".", kind, ".json"}));
        }
        for(const std::string& arch : archs)
        {
            planned.push_back(cat({name, ".", arch, ".kdp.json"}));
            if(isGenericTarget(arch))
            {
                planned.push_back(genericJitKdpFile(name, arch));
            }
        }
        const char* mj = nullptr;
        jitkcDiag_t* d = nullptr;
        if(const jitkcStatus_t s = jitkcKernelModulesJson(ctx, k, &mj, &d);
           s != JITKC_STATUS_SUCCESS)
        {
            return failDiag("hipdnn", s, d);
        }
        const json mods = json::parse(mj);
        for(const json& m : mods["modules"])
        {
            planned.push_back("jitkc_modules/" + m["bundle_path"].get<std::string>());
        }
        for(const HipdnnAuxiliary& aux : auxiliaries)
        {
            const std::string dir = "jitkc_aux/" + aux.name + "/";
            planned.push_back(dir + aux.descriptor.filename().string());
            planned.push_back(dir + fs::path(aux.kernelFile).generic_string());
            planned.push_back(dir + "jitkc_modules/" + jitkc::BUNDLE_DIGESTS);
            for(const json& m : aux.modules["modules"])
            {
                planned.push_back(dir + "jitkc_modules/" + m["bundle_path"].get<std::string>());
            }
        }
        if(const std::string err = jitkc::portableTreeError(planned); !err.empty())
        {
            return fail("output file " + err
                        + "; every name in the descriptor tree must be one Windows, Linux and "
                          "macOS can all create and open");
        }
    }
    fs::create_directories(a.out);
    std::vector<std::string> written;
    const auto put = [&](const std::string& f, const json& j) {
        writeIfChanged(fs::path(a.out) / f, j.dump(2) + "\n");
        written.push_back(f);
    };
    // The JIT KDPs of the shipped vectors `jit(index)` admits, one per compile target class:
    //  - `<name>.kdp.json`, the processors': one UKD per vector shipped on a listed processor, without
    //    jitkc_target, so a host compiles it for the device's processor. Its `arch` lists those processors.
    //  - `<name>.<generic>.jit.kdp.json` per generic target: one UKD per vector shipped on it, its jitkc_target
    //    the generic target, so a host compiles it for the generic target. Its `arch` lists the members, as the
    //    generic target's AOT KDP does: a host stages it for each member and stamps no pack with a generic name.
    // A KDP lists only what it ships, except that `always` writes the processors' KDP when no JIT KDP would be.
    // Returns the number of UKDs written.
    const auto putJitKdps = [&](const auto& jit, bool always, const json* kdpProvenance) {
        size_t n = 0;
        const auto shippedOn = [&](size_t i, size_t idx) {
            return std::binary_search(shipped[i].begin(), shipped[i].end(), idx);
        };
        const auto putKdp = [&](const std::string& file, json kdp, json arch) {
            kdp["arch"] = std::move(arch);
            if(kdpProvenance != nullptr)
            {
                kdp["provenance"] = *kdpProvenance;
            }
            put(file, kdp);
        };
        std::set<std::string> generics;
        for(const std::string& arch : archs)
        {
            if(!isGenericTarget(arch) || !generics.insert(arch).second)
            {
                continue;
            }
            const size_t i = static_cast<size_t>(std::ranges::find(archs, arch) - archs.begin());
            json ukds = json::array();
            for(size_t idx = 0; idx < variants.size(); ++idx)
            {
                if(jit(idx) && shippedOn(i, idx))
                {
                    ukds.push_back(
                        jitUkd(variants[idx],
                               idFor(cat({engine, "/jit/", arch, "/", variants[idx].tag})),
                               arch));
                }
            }
            if(!ukds.empty())
            {
                n += ukds.size();
                putKdp(genericJitKdpFile(name, arch),
                       kdpOf(idFor(cat({engine, "/jit-kdp/", arch})),
                             cat({engine, " (", arch, ", JIT)"}),
                             std::move(ukds)),
                       targetMembers(arch));
            }
        }
        json ukds = json::array();
        std::vector<bool> archUsed(archs.size(), false);
        for(size_t idx = 0; idx < variants.size(); ++idx)
        {
            if(!jit(idx))
            {
                continue;
            }
            bool any = false;
            for(size_t i = 0; i < archs.size(); ++i)
            {
                if(!isGenericTarget(archs[i]) && shippedOn(i, idx))
                {
                    archUsed[i] = true;
                    any = true;
                }
            }
            if(any)
            {
                ukds.push_back(jitUkd(variants[idx], idFor(engine + "/" + variants[idx].tag), ""));
            }
        }
        json kdpArch = json::array();
        for(size_t i = 0; i < archs.size(); ++i)
        {
            if(archUsed[i] && std::ranges::find(kdpArch, json(archs[i])) == kdpArch.end())
            {
                kdpArch.push_back(archs[i]);
            }
        }
        if(!ukds.empty() || (always && n == 0))
        {
            n += ukds.size();
            putKdp(name + ".kdp.json",
                   kdpOf(idFor(engine + "/kdp"), engine, std::move(ukds)),
                   std::move(kdpArch));
        }
        return n;
    };
    json objectDigests = json::object(); // <name>-<key>.co -> sha256
    size_t nUkd = 0;
    size_t nJit = 0;
    size_t nCompiled = 0;
    double compileMs = 0;
    bool jitKdp = false;
    if(aot)
    {
        // One KDP per arch of hsaco UKDs: the objects differ per arch.
        const jitkcCompileOptions_t opts{
            .structSize = sizeof(jitkcCompileOptions_t), .emit = 0, .fusionJson = nullptr};
        for(size_t i = 0; i < archs.size(); ++i)
        {
            const std::string& arch = archs[i];
            json ukds = json::array();
            for(const size_t idx : shipped[i])
            {
                const Variant& v = variants[idx];
                if(!selected(v))
                {
                    continue;
                }
                const KnobsPtr kv = knobsOf(k, v.knobs);
                if(!kv)
                {
                    return fail("variant '" + v.name + "': knobs " + v.knobs.dump()
                                + " do not fit the descriptor");
                }
                jitkcArtifact_t* raw = nullptr;
                jitkcDiag_t* d = nullptr;
                const auto t0 = std::chrono::steady_clock::now();
                if(const jitkcStatus_t s
                   = compileCached(ctx, k, kv.get(), arch.c_str(), &opts, a.cache, &raw, &d);
                   s != JITKC_STATUS_SUCCESS)
                {
                    return failDiag(("aot " + v.name + " on " + arch).c_str(), s, d);
                }
                const ArtifactPtr art(raw);
                compileMs += std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count();
                ++nCompiled;
                // Content-keyed: the same inputs and compiler give the same name and bytes.
                const std::string co = name + "-" + jitkcArtifactKey(art.get()) + ".co";
                if(!objectDigests.contains(co))
                {
                    const void* bytes;
                    size_t n;
                    jitkcArtifactCodeObject(art.get(), &bytes, &n);
                    const std::string_view obj(static_cast<const char*>(bytes), n);
                    if(!writeIfChanged(fs::path(a.out) / co, obj))
                    {
                        return fail("cannot write " + (fs::path(a.out) / co).string());
                    }
                    objectDigests[co] = sha256Hex(obj);
                    written.push_back(co);
                }
                json meta = metaOf(v);
                if(artifactFields)
                {
                    meta["jitkc_artifact"]
                        = shippedArtifactJson(jitkcArtifactMetadataJson(art.get()));
                    meta["jitkc_descriptor"] = descFile;
                }
                ukds.push_back({{"version", "1.0"},
                                {"id", idFor(cat({engine, "/", arch, "/", v.name}))},
                                {"name", v.name},
                                {"arch", targetMembers(arch)},
                                {"kernel_source",
                                 {{"kind", "hsaco"},
                                  {"file", co},
                                  {"symbol", jitkcArtifactSymbol(art.get())}}},
                                {"metadata", std::move(meta)},
                                {"priority", v.priority}});
                ++nUkd;
            }
            if(ukds.empty())
            {
                continue; // no AOT variant on this arch (see kdpArchs)
            }
            json kdp = kdpOf(idFor(cat({engine, "/kdp/", arch})),
                             cat({engine, " (", arch, ")"}),
                             std::move(ukds));
            kdp["arch"] = targetMembers(arch);
            kdp["provenance"] = provenance;
            put(cat({name, ".", arch, ".kdp.json"}), kdp);
        }
        // The JIT remainder: the shipped vectors outside the AOT selection (putJitKdps). The selection depends
        // on the knobs only, so no vector is both AOT on one arch and JIT on another.
        if(catalog.is_null())
        {
            nJit = putJitKdps(
                [&](size_t idx) { return !selected(variants[idx]); }, false, &provenance);
            nUkd += nJit;
            jitKdp = nJit > 0;
        }
    }
    else if(!catalog.is_null())
    {
        // JIT with a catalog file: one KDP per arch, since the variant list differs per arch.
        for(size_t i = 0; i < archs.size(); ++i)
        {
            json ukds = json::array();
            for(const size_t idx : shipped[i])
            {
                json ukd = jitUkd(variants[idx],
                                  idFor(engine + "/" + archs[i] + "/" + variants[idx].name),
                                  archs[i]);
                ukd["arch"] = targetMembers(archs[i]);
                ukds.push_back(std::move(ukd));
                ++nUkd;
            }
            json kdp = kdpOf(idFor(engine + "/kdp/" + archs[i]),
                             engine + " (" + archs[i] + ")",
                             std::move(ukds));
            kdp["arch"] = targetMembers(archs[i]);
            put(name + "." + archs[i] + ".kdp.json", kdp);
        }
    }
    else
    {
        // JIT: every vector valid on at least one listed arch, as the JIT remainder of --aot (putJitKdps).
        nUkd += putJitKdps([](size_t) { return true; }, true, nullptr);
    }
    // The generic descriptors: every run writes them, whatever the variants. They carry the manifest's mtime
    // (see where it is written).
    const std::array<std::pair<std::string, const json*>, 5> genericDescriptors
        = {{{name + ".kmd.json", &kmd},
            {name + ".ued.json", &ued},
            {name + ".umd.json", &umd},
            {name + ".uhd.json", &uhd},
            {name + ".udd.json", &udd}}};
    for(const auto& [file, doc] : genericDescriptors)
    {
        put(file, *doc);
    }

    // The bundle (the descriptor, its kernel file and jitkc_modules/) ships whenever a UKD compiles from
    // it: every JIT UKD, and every AOT UKD's jitkc_descriptor.
    const bool shipBundle = !aot || artifactFields || jitKdp;
    // Every module the kernel imports, resolved exactly as a compile resolves it. They are inputs of the
    // build (depfile); the bundle ships them in <out>/jitkc_modules/ (std.x -> std/x.lua, a.b -> a/b.lua).
    // The compiler searches that bundle last, so the copied descriptor (byte-identical, same key) compiles
    // without the source tree, while an installed std still wins for std names.
    json bundled = json::array();
    {
        std::set<std::string> seen;
        json digests = json::object();
        std::string bundleStdVersion;
        const fs::path bundle = fs::path(a.out) / "jitkc_modules";
        std::set<std::string> keep;
        const char* mj = nullptr;
        jitkcDiag_t* d = nullptr;
        if(const jitkcStatus_t s = jitkcKernelModulesJson(ctx, k, &mj, &d);
           s != JITKC_STATUS_SUCCESS)
        {
            return failDiag("hipdnn", s, d);
        }
        json mods = json::parse(mj);
        if(!mods["missing"].empty())
        {
            return report(
                false,
                {{"stage", "hipdnn"},
                 {"diagnostic", "imported modules not found, output would not be self-contained"},
                 {"missing", mods["missing"]}});
        }
        for(const json& m : mods["modules"])
        {
            const std::string bp = m["bundle_path"].get<std::string>();
            if(!seen.insert(bp).second)
            {
                continue;
            }
            const std::string mpath = m["path"].get<std::string>();
            const bool embedded = mpath.starts_with("embedded:"); // std compiled into the compiler
            if(!embedded)
            {
                inputs.push_back(fs::absolute(mpath).string());
            }
            bundled.push_back(m["name"]);
            digests[m["name"].get<std::string>()] = m["digest"];
            if(!mods["std_version"].is_null())
            {
                bundleStdVersion = mods["std_version"].get<std::string>();
            }
            if(!shipBundle)
            {
                continue;
            }
            const fs::path dst = bundle / bp;
            fs::create_directories(dst.parent_path());
            std::string text;
            if(embedded)
            {
                const std::string* t
                    = jitkc::embeddedStdFile(bp.substr(4)); // "std/x.lua" -> "x.lua"
                text = (t != nullptr) ? *t : std::string();
            }
            else
            {
                text = readTextLf(mpath);
            }
            writeIfChanged(dst, text);
            keep.insert(fs::path(dst).lexically_normal().string());
            written.push_back("jitkc_modules/" + bp);
        }
        // The digest list: a JIT compile uses these bundled modules only while their text has the recorded
        // digest; they then win over the std compiled into the plugin's compiler, so the catalog keeps
        // compiling against the std it was built with.
        if(shipBundle && !keep.empty())
        {
            const fs::path dj = bundle / jitkc::BUNDLE_DIGESTS;
            writeIfChanged(dj,
                           json{{"modules", digests},
                                {"std_version",
                                 bundleStdVersion.empty() ? json(nullptr) : json(bundleStdVersion)}}
                                   .dump(1)
                               + "\n");
            keep.insert(dj.lexically_normal().string());
            written.push_back(std::string("jitkc_modules/") + jitkc::BUNDLE_DIGESTS);
        }
        // Drop stale bundled modules a previous run left behind.
        if(fs::exists(bundle))
        {
            std::vector<fs::path> stale;
            for(auto& e : fs::recursive_directory_iterator(bundle))
            {
                if(e.is_regular_file()
                   && (!shipBundle || (!keep.contains(e.path().lexically_normal().string()))))
                {
                    stale.push_back(e.path());
                }
            }
            for(const auto& p : stale)
            {
                fs::remove(p);
            }
            if(!shipBundle || keep.empty())
            {
                fs::remove_all(bundle);
            }
        }
    }
    writeHipdnnAuxiliaries(fs::path(a.out), auxiliaries, inputs, written);
    removeLegacyAuxiliaries(outDir, manifestPath, inputs);
    // The descriptor and kernel file, copies with LF line endings (readTextLf: the same content key as the
    // source).
    for(const std::string& f : {descFile, kfile})
    {
        const fs::path from = fs::path(a.desc).parent_path() / f;
        const fs::path to = fs::path(a.out) / f;
        std::error_code ec;
        if(fs::equivalent(from, to, ec))
        {
            continue; // -o is the descriptor's own directory
        }
        if(shipBundle)
        {
            writeIfChanged(to, readTextLf(from.string()));
            written.push_back(f);
        }
        else
        {
            fs::remove(to, ec); // a previous run's bundle
        }
    }
    // Drop this kernel's code objects and KDPs that a previous run wrote and this one did not (an edited
    // kernel gets new content keys; a dropped arch leaves its KDP), and a manifest a previous run left in
    // -o: nothing that globs the directory picks up a stale file, and the directory matches a clean build's.
    {
        const std::set<std::string> now(written.begin(), written.end());
        std::vector<fs::path> stale;
        std::error_code ec;
        for(auto& e : fs::directory_iterator(a.out, ec))
        {
            const std::string f = e.path().filename().string();
            if(!e.is_regular_file(ec) || (now.contains(f)) || !f.starts_with(name))
            {
                continue;
            }
            const std::string rest = f.substr(name.size());
            const bool co = !objectKey(name, f).empty();
            const bool kdp
                = rest == ".kdp.json"
                  || (rest.size() > 10 && rest[0] == '.' && rest.ends_with(".kdp.json")
                      && rest.find('.', 1) == rest.size() - 9)
                  || (rest.size() > 14 && rest[0] == '.' && rest.ends_with(".jit.kdp.json")
                      && rest.find('.', 1) == rest.size() - 13);
            if(co || kdp)
            {
                stale.push_back(e.path());
            }
        }
        if(manifestPath != inTreeManifest && fs::exists(inTreeManifest, ec))
        {
            stale.push_back(inTreeManifest);
        }
        for(const fs::path& p : stale)
        {
            fs::remove(p, ec);
        }
    }
    // The manifest is the build's stamp: written last, so a CMake rule can name it as its OUTPUT and the
    // depfile lists every input that was read. Its mtime, and that of each generic descriptor (the rule's
    // byproducts), is the time the inputs were read from, set on every run even when the bytes did not
    // change. An input edited while jitkc runs is then newer than every output of the rule, and the next build
    // reruns it. CMake's custom commands with byproducts are Ninja restat rules. When every output's mtime
    // changed, Ninja logs the newest of them: this time. When one did not, Ninja 1.12 and later log the
    // command's start, but earlier Ninja logs the newest mtime its inputs and depfile have after the run,
    // which hides an edit made during it for good. Written whole: temp file, mtime, rename. AOT manifests map
    // each object to its sha256, the digest the packer writes into the object's kpack UKD.
    std::ranges::sort(written);
    json manifest = {
        {"engine", engine}, {"archs", archs}, {"aot", aot}, {"inputs", inputs}, {"files", written}};
    if(aot)
    {
        manifest["objects"] = objectDigests;
    }
    const std::string mpath = manifestPath.string();
    // --verify runs before the stamp exists: a failed check leaves no manifest (an earlier run's is removed),
    // so every build system reruns the rule.
    if(a.verify)
    {
        if(const int rc = verifyReport(&objectDigests); rc != 0)
        {
            std::error_code ec;
            fs::remove(manifestPath, ec);
            return rc;
        }
    }
    {
        std::error_code ec;
        fs::create_directories(manifestPath.parent_path(), ec);
        const std::string tmp = mpath + ".tmp" + std::to_string(jitkc::worker::proc::currentPid());
        {
            std::ofstream o(tmp, std::ios::binary);
            o << manifest.dump(2) << "\n";
        }
        if(haveInputsReadAt)
        {
            for(const auto& generic : genericDescriptors)
            {
                fs::last_write_time(fs::path(a.out) / generic.first, inputsReadAt, ec);
            }
            fs::last_write_time(tmp, inputsReadAt, ec);
        }
        fs::rename(tmp, mpath, ec);
        if(ec)
        {
            return fail("cannot write " + mpath + ": " + ec.message());
        }
    }
    if(!a.depfile.empty())
    {
        std::ofstream o(a.depfile, std::ios::binary);
        const auto esc = [](const std::string& s) {
            std::string r;
            for(const char c : s)
            {
                if(c == ' ')
                {
                    r += '\\';
                }
                r += c;
            }
            return r;
        };
        o << esc(mpath) << ":";
        for(const std::string& in : inputs)
        {
            o << " \\\n  " << esc(in);
        }
        o << "\n";
    }
    return report(true,
                  {{"engine", engine},
                   {"archs", archs},
                   {"variants", nUkd},
                   {"jit_variants", nJit},
                   {"aot", aot},
                   {"aot_select", a.aotSelect},
                   {"artifact_fields", artifactFields},
                   {"compiled", nCompiled},
                   {"objects", objectDigests.size()},
                   {"compile_ms_total", compileMs},
                   {"outside_catalog", outsideCatalog ? json(*outsideCatalog) : json(nullptr)},
                   {"modules", bundled},
                   {"verified", a.verify},
                   {"dir", a.out},
                   {"manifest", mpath}});
}

// ---- the jitkc process's own memory cap ----
// Compiles run in jitkc-worker under the worker's cap; this process caps itself too (descriptor work,
// enumerate, catalogs, and `bir`, which runs the front end here), so no input takes the host down. When an
// allocation fails under the cap, the new-handler prints the run's result as JSON (allocation-free, from
// what was recorded below) and ends the process.
constexpr uint64_t DEFAULT_MEMORY_CAP_MB = 16384;
// The largest cap JITKC_MEMORY_CAP_MB sets (1 TiB): the environment relaxes a limit, so it is bounded (0 gives this
// too) and ignored in secure execution. --memory-cap-mb, a command-line choice, is not bounded (0: none).
constexpr uint64_t MAX_ENV_MEMORY_CAP_MB = uint64_t(1) << 20;
constexpr int EXIT_OUT_OF_MEMORY = 86;

struct OomRecord
{
    std::array<char, 32> command{};
    std::array<char, 2048> descriptor{}; // JSON-escaped
    std::array<char, 256> target{}; // JSON-escaped
    std::array<char, 4096> knobs{}; // JSON-escaped
    uint64_t capMb = 0;
};
OomRecord gOom;
void* gOomReserve = nullptr;

// Copies `src` JSON-escaped into `dst` (truncated to fit).
template <size_t N>
void escapeInto(std::array<char, N>& dst, std::string_view src)
{
    size_t o = 0;
    for(const char c : src)
    {
        std::array<char, 8> e{};
        if(c == '"' || c == '\\')
        {
            e = {'\\', c};
        }
        else if(static_cast<unsigned char>(c) < 0x20)
        {
            std::snprintf(e.data(), e.size(), "\\u%04x", static_cast<unsigned>(c));
        }
        else
        {
            e[0] = c;
        }
        const size_t n = std::strlen(e.data());
        if(o + n + 1 > N)
        {
            break;
        }
        std::memcpy(dst.data() + o, e.data(), n);
        o += n;
    }
    dst[o] = 0;
}

[[noreturn]] void outOfMemory()
{
    std::free(gOomReserve); // room for the report
    gOomReserve = nullptr;
    const unsigned long long rss = jitkc::worker::proc::maxRssKb() >> 10;
    const unsigned long long as = jitkc::worker::proc::addressSpaceKb() >> 10;
    const unsigned long long cap = gOom.capMb;
    const char* measure = jitkc::worker::proc::memorySizeName();
    const char* phase = jitkc::currentPhase();
    static std::array<char, 12288> s_out{};
    const int n = std::snprintf(
        s_out.data(),
        s_out.size(),
        "{\n  \"ok\": false,\n  \"stage\": \"memory\",\n  \"failure\": \"memory\",\n"
        "  \"diagnostic\": \"out of memory: the jitkc process reached its %llu MiB memory cap in "
        "phase %s "
        "(peak RSS %llu MiB, %s %llu MiB) running 'jitkc %s' on %s for %s with knobs "
        "%s; a defect to "
        "root-cause (kb/policy/memory.md); --memory-cap-mb N or JITKC_MEMORY_CAP_MB=N changes the "
        "cap "
        "(0: none)\",\n"
        "  \"memory\": {\"process\": \"jitkc\", \"phase\": \"%s\", \"cap_mib\": %llu, "
        "\"peak_rss_mib\": %llu, \"size_mib\": %llu, \"size_measure\": \"%s\", \"command\": "
        "\"%s\", "
        "\"descriptor\": \"%s\", \"target\": \"%s\", \"knobs\": \"%s\"}\n}\n",
        cap,
        phase,
        rss,
        measure,
        as,
        gOom.command.data(),
        gOom.descriptor.data(),
        gOom.target.data(),
        gOom.knobs.data(),
        phase,
        cap,
        rss,
        as,
        measure,
        gOom.command.data(),
        gOom.descriptor.data(),
        gOom.target.data(),
        gOom.knobs.data());
    if(n > 0)
    {
        std::fwrite(
            s_out.data(), 1, std::min<size_t>(static_cast<size_t>(n), s_out.size() - 1), stdout);
        std::fflush(stdout);
    }
    jitkc::worker::proc::quickExit(EXIT_OUT_OF_MEMORY);
}

void oomNewHandler()
{
    outOfMemory();
}

// Applies the cap (--memory-cap-mb, else JITKC_MEMORY_CAP_MB, else 16 GiB; 0: none) and records the run for
// the report. Returns a diagnostic when the cap cannot be applied.
std::string capMemory(const std::string& flag,
                      const std::string& cmd,
                      const std::string& desc,
                      const std::string& target,
                      const std::string& knobs)
{
    uint64_t mb = DEFAULT_MEMORY_CAP_MB;
    if(!flag.empty())
    {
        char* end = nullptr;
        mb = std::strtoull(flag.c_str(), &end, 10);
        if(end == nullptr || *end != 0)
        {
            return "memory cap: '" + flag + "' is not a number of MiB";
        }
    }
    else
    {
        std::string err;
        mb = jitkc::boundedLimitFromEnv(
            "JITKC_MEMORY_CAP_MB", DEFAULT_MEMORY_CAP_MB, MAX_ENV_MEMORY_CAP_MB, err);
        if(!err.empty())
        {
            return "memory cap: " + err;
        }
    }
    // None in a sanitizer build (core/sanitizers.h): its shadow mappings count against the cap.
    mb = jitkc::effectiveMemoryCap(mb);
    escapeInto(gOom.command, cmd);
    escapeInto(gOom.descriptor, desc);
    escapeInto(gOom.target, target);
    escapeInto(gOom.knobs, knobs);
    gOom.capMb = mb;
    if(mb == 0)
    {
        return {};
    }
    if(const auto e = jitkc::worker::proc::capOwnMemory(mb << 20); !e.empty())
    {
        // A runner that forbids nesting Job Objects (Windows) or a refused setrlimit: run uncapped, and say so.
        std::fprintf(stderr,
                     "jitkc: warning: memory cap not applied (%s); running without one\n",
                     e.c_str());
        return {};
    }
    gOomReserve = std::malloc(16u << 20);
    std::set_new_handler(oomNewHandler);
    return {};
}

int runCli(int argc, char** argv)
{
    if(argc < 3)
    {
        return usage();
    }
    Args a;
    a.cmd = argv[1];
    a.desc = argv[2];
    for(int i = 3; i < argc; ++i)
    {
        const std::string s = argv[i];
        const auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if(s == "--target")
        {
            a.target = next();
        }
        else if(s == "--arch")
        {
            a.arch = next();
        }
        else if(s == "--knob")
        {
            a.knobs.push_back(next());
        }
        else if(s == "--knobs")
        {
            a.knobsJson = next();
        }
        else if(s == "-o")
        {
            a.out = next();
        }
        else if(s == "--emit")
        {
            a.emit = next();
        }
        else if(s == "--fusion")
        {
            a.fusion = next();
        }
        else if(s == "--cache")
        {
            a.cache = next();
        }
        else if(s == "--aot")
        {
            a.aot = true;
        }
        else if(s == "--depfile")
        {
            a.depfile = next();
        }
        else if(s == "--limit")
        {
            a.limit = std::stoul(next());
        }
        else if(s == "--std-dir")
        {
            a.stdDir = next();
        }
        else if(s == "--module-path")
        {
            a.modulePaths.push_back(next());
        }
        else if(s == "--batch")
        {
            a.batch = true;
        }
        else if(s == "--locations")
        {
            a.locations = true;
        }
        else if(s == "--debug-lines")
        {
            a.debugLines = true;
        }
        else if(s == "--aot-select")
        {
            a.aotSelect = next();
            a.aotSelectGiven = true;
        }
        else if(s == "--artifact-fields" || s == "--no-artifact-fields")
        {
            a.artifactFields = s == "--artifact-fields";
            a.artifactFieldsGiven = true;
        }
        else if(s == "--manifest")
        {
            a.manifest = next();
        }
        else if(s == "--verify")
        {
            a.verify = true;
        }
        else if(s == "--verify-only")
        {
            a.verifyOnly = true;
        }
        else if(s == "--input-limits")
        {
            a.inputLimitsText = next();
        }
        else if(s == "--walk-budget")
        {
            a.walkBudgetText = next();
            if(a.walkBudgetText.empty())
            {
                a.walkBudgetText = "?";
            }
        }
        else if(s == "--memory-cap-mb")
        {
            a.memoryCapMb = next();
            if(a.memoryCapMb.empty())
            {
                a.memoryCapMb = "?";
            }
        }
        else
        {
            return usage();
        }
    }

    {
        std::string knobText = a.knobsJson;
        for(const std::string& kv : a.knobs)
        {
            knobText += (knobText.empty() ? "" : " ") + kv;
        }
        if(const auto e = capMemory(a.memoryCapMb,
                                    a.cmd,
                                    a.desc,
                                    a.cmd == "hipdnn" ? a.arch : a.target,
                                    knobText.empty() ? "{}" : knobText);
           !e.empty())
        {
            std::fprintf(stderr, "jitkc: %s\n", e.c_str());
            return 2;
        }
    }
    {
        // --input-limits: the same setting as JITKC_INPUT_LIMITS, for this run (the C API reads the variable).
        if(!a.inputLimitsText.empty())
        {
#if defined(_WIN32)
            _putenv_s("JITKC_INPUT_LIMITS", a.inputLimitsText.c_str());
#else
            ::setenv("JITKC_INPUT_LIMITS", a.inputLimitsText.c_str(), 1);
#endif
        }
        std::string err;
        a.limits = jitkc::inputLimits(err);
        if(!err.empty())
        {
            std::fprintf(stderr, "jitkc: %s\n", err.c_str());
            return 2;
        }
    }
    {
        std::string err;
        if(!a.walkBudgetText.empty())
        {
            char* end = nullptr;
            a.walkBudget = std::strtoull(a.walkBudgetText.c_str(), &end, 10);
            if(end == nullptr || *end != 0)
            {
                err = "--walk-budget: '" + a.walkBudgetText + "' is not a number of visited nodes";
            }
        }
        else
        {
            a.walkBudget = jitkc::desc::knobWalkBudget(err);
        }
        if(!err.empty())
        {
            std::fprintf(stderr, "jitkc: %s\n", err.c_str());
            return 2;
        }
    }

    // hipdnn: the time the inputs are read from, taken before anything is read, on the clock of the
    // filesystem that holds the manifest. The manifest (the build's stamp) gets it as its mtime; see where
    // the manifest is written. --verify-only writes nothing.
    std::filesystem::file_time_type inputsReadAt{};
    const bool haveInputsReadAt
        = a.cmd == "hipdnn" && !a.out.empty() && !a.verifyOnly
          && fsNow(a.manifest.empty() ? std::filesystem::path(a.out)
                                      : std::filesystem::absolute(a.manifest).parent_path(),
                   inputsReadAt);

    std::vector<const char*> modPaths;
    modPaths.reserve(a.modulePaths.size());
    for(const std::string& p : a.modulePaths)
    {
        modPaths.push_back(p.c_str());
    }
    const std::string worker = workerPath();
    jitkcContextOptions_t co{};
    co.structSize = sizeof(jitkcContextOptions_t);
    co.stdDir = a.stdDir.empty() ? nullptr : a.stdDir.c_str();
    co.modulePaths = modPaths.data();
    co.modulePathCount = modPaths.size();
    co.workerPath = worker.empty() ? nullptr : worker.c_str();
    jitkcContext_t* ctx = nullptr;
    // Every compile goes through jitkc-worker, as for any C API host. `bir` runs the front end only (no code
    // generation), in this process.
    if(a.cmd == "bir")
    {
        jitkc::api::contextCreate(&co, jitkc::localCompiler(), &ctx);
    }
    else
    {
        jitkcContextCreate(&co, &ctx);
    }
    jitkcKernel_t* k = nullptr;
    jitkcDiag_t* d = nullptr;
    jitkc::setPhase("load descriptor and kernel file");
    if(const jitkcStatus_t s = jitkcKernelLoadFile(ctx, a.desc.c_str(), &k, &d);
       s != JITKC_STATUS_SUCCESS)
    {
        return failDiag("load", s, d);
    }

    if(a.cmd == "schema")
    {
        std::printf("%s\n", jitkcKernelSchemaJson(k));
        return 0;
    }

    jitkcKnobs_t* kn = nullptr;
    jitkcKnobsCreate(k, &kn);
    if(!a.knobsJson.empty())
    {
        if(const jitkcStatus_t s = jitkcKnobsSetJson(kn, a.knobsJson.c_str(), &d);
           s != JITKC_STATUS_SUCCESS)
        {
            return failDiag("knobs", s, d);
        }
    }
    for(const std::string& kv : a.knobs)
    {
        if(const jitkcStatus_t s = setKnob(kn, kv, &d); s != JITKC_STATUS_SUCCESS)
        {
            return failDiag("knobs", s, d);
        }
    }

    if(a.cmd == "hipdnn")
    {
        jitkc::setPhase("hipdnn (descriptor files, catalog)");
        return runHipdnn(a, ctx, k, haveInputsReadAt, inputsReadAt);
    }
    static const std::map<std::string, const char*> s_phases
        = {{"check", "check"},
           {"enumerate", "enumerate"},
           {"key", "key"},
           {"bir", "bir (front end in this process)"},
           {"compile", "compile"}};
    if(const auto it = s_phases.find(a.cmd); it != s_phases.end())
    {
        jitkc::setPhase(it->second);
    }

    if(a.cmd == "check")
    {
        if(const jitkcStatus_t s = jitkcCheck(k, kn, a.target.c_str(), &d);
           s != JITKC_STATUS_SUCCESS)
        {
            return failDiag("check", s, d);
        }
        return report(true, {{"target", a.target}});
    }

    if(a.cmd == "enumerate")
    {
        // Cartesian product of the knob domains, filtered by jitkcCheck.
        json schema = json::parse(jitkcKernelSchemaJson(k));
        std::vector<std::pair<std::string, json>> dims;
        for(const json& kj : schema["knobs"])
        {
            dims.emplace_back(kj["name"].get<std::string>(), kj["values"]);
        }
        // The points valid on the target, in index order (the first knob fastest), up to --limit: the shared
        // knob-space walk (desc/knob_space.h) prunes with each constraint as soon as its knobs are bound, so a
        // target where no point is valid finishes at once whatever the product.
        const KnobSpace space = knobSpaceOf(dims);
        uint64_t total = 0;
        if(!jitkc::desc::knobSpaceSize(space.axes, total) || total > SIZE_MAX)
        {
            return report(false,
                          {{"stage", "enumerate"},
                           {"diagnostic", "the knob space has more vectors than a size_t counts"}});
        }
        json valid = json::array();
        uint64_t last = 0;
        jitkc::desc::KnobWalkResult r;
        if(a.limit > 0)
        {
            jitkc::desc::KnobWalk walk;
            walk.targets = {a.target};
            walk.indexOrder = true;
            walk.maxVisits = a.walkBudget;
            r = jitkc::desc::walkKnobSpace(
                jitkc::api::descriptorOf(k),
                space.axes,
                walk,
                [&](uint64_t idx, const std::vector<size_t>& digits, const std::vector<char>&) {
                    json kv = json::object();
                    for(size_t i = 0; i < space.axes.size(); ++i)
                    {
                        const auto& [n, v] = dims[space.dimOf[i]];
                        kv[n] = v[digits[i]];
                    }
                    valid.push_back(std::move(kv));
                    last = idx;
                    return valid.size() < a.limit;
                });
        }
        if(r.budgetHit)
        {
            return report(
                false,
                {{"stage", "knob space"},
                 {"diagnostic",
                  jitkc::desc::knobWalkBudgetDiagnostic(
                      jitkc::api::descriptorOf(k), "enumerate", {a.target}, r.visited, total)},
                 {"visited", r.visited},
                 {"space", total}});
        }
        // Rejected: the points examined and found invalid. A walk stopped at --limit examined the points up to the
        // last one it kept; otherwise every point.
        uint64_t examined = 0;
        if(r.stopped)
        {
            examined = last + 1;
        }
        else if(a.limit > 0)
        {
            examined = total;
        }
        const uint64_t rejected = examined - valid.size();
        return report(
            true,
            {{"target", a.target}, {"space", total}, {"rejected", rejected}, {"variants", valid}});
    }

    // jitkc key: the content key a compile of this request gets (jitkcCompileKey), without compiling.
    if(a.cmd == "key")
    {
        std::array<char, JITKC_KEY_BYTES> key{};
        const jitkcCompileOptions_t keyOpts{.structSize = sizeof(jitkcCompileOptions_t),
                                            .emit = 0,
                                            .fusionJson = nullptr,
                                            .flags = a.debugLines ? JITKC_COMPILE_DEBUG_LINES : 0u};
        if(const jitkcStatus_t s
           = jitkcCompileKey(ctx, k, kn, a.target.c_str(), &keyOpts, key.data(), key.size(), &d);
           s != JITKC_STATUS_SUCCESS)
        {
            return failDiag("key", s, d);
        }
        return report(true, {{"target", a.target}, {"key", key.data()}});
    }

    // jitkc bir: the front end only. Prints the BIR text; a decline or error prints the JSON
    // report. --batch: one knob JSON object per stdin line; per line "<fnv1a64 of the BIR>" or
    // "FAIL <stage number>" (the byte-identity harness's tier 1), and with --emit bir the text (or the
    // diagnostic) after it, ended by "@@END".
    if(a.cmd == "bir")
    {
        const auto fnv = [](const std::string& t) {
            uint64_t h = 1469598103934665603ull;
            for(const unsigned char c : t)
            {
                h ^= c;
                h *= 1099511628211ull;
            }
            std::array<char, 17> b{};
            std::snprintf(b.data(), b.size(), "%016llx", static_cast<unsigned long long>(h));
            return std::string(b.data());
        };
        // --fusion applies to the front end too; --locations adds source locations, exact float constants
        // and the artifact notes to the BIR text, so two builds' front-end output can be compared exactly.
        std::string birFusion;
        jitkcCompileOptions_t birOpts{
            .structSize = sizeof(jitkcCompileOptions_t), .emit = 0, .fusionJson = nullptr};
        if(!a.fusion.empty())
        {
            std::string err;
            birFusion = readInput(a.fusion, "fusion", a.limits.fusion, err);
            if(!err.empty())
            {
                return report(false, {{"stage", "input"}, {"diagnostic", err}});
            }
            birOpts.fusionJson = birFusion.c_str();
        }
        if(!a.batch)
        {
            std::string bir;
            if(const jitkcStatus_t s
               = jitkc::api::frontEnd(ctx, k, kn, a.target.c_str(), bir, &d, &birOpts, a.locations);
               s != JITKC_STATUS_SUCCESS)
            {
                return failDiag("bir", s, d);
            }
            std::fwrite(bir.data(), 1, bir.size(), stdout);
            return 0;
        }
        std::string line;
        std::array<char, 1 << 16> buf{};
        while(std::fgets(buf.data(), static_cast<int>(buf.size()), stdin) != nullptr)
        {
            line = buf.data();
            while(!line.empty() && (line.back() == '\n' || line.back() == '\r'))
            {
                line.pop_back();
            }
            jitkcKnobs_t* trial = nullptr;
            jitkcKnobsCreate(k, &trial);
            std::string bir;
            std::string diagText;
            int stage = 0;
            jitkcDiag_t* dd = nullptr;
            jitkcStatus_t s = jitkcKnobsSetJson(trial, line.empty() ? "{}" : line.c_str(), &dd);
            if(s == JITKC_STATUS_SUCCESS)
            {
                s = jitkc::api::frontEnd(
                    ctx, k, trial, a.target.c_str(), bir, &dd, &birOpts, a.locations);
            }
            jitkcKnobsDestroy(trial);
            if(s == JITKC_STATUS_SUCCESS)
            {
                std::printf("%s\n", fnv(bir).c_str());
            }
            else
            {
                stage = static_cast<int>(s);
                diagText = (dd != nullptr) ? jitkcDiagMessage(dd) : "";
                std::printf("FAIL %d\n", stage);
            }
            jitkcDiagDestroy(dd);
            if(a.emit.find("bir") != std::string::npos)
            {
                std::printf("%s\n@@END\n",
                            s == JITKC_STATUS_SUCCESS ? bir.c_str() : diagText.c_str());
            }
            std::fflush(stdout);
        }
        return 0;
    }

    if(a.cmd != "compile")
    {
        return usage();
    }
    jitkcCompileOptions_t opts{.structSize = sizeof(jitkcCompileOptions_t),
                               .emit = 0,
                               .fusionJson = nullptr,
                               .flags = a.debugLines ? JITKC_COMPILE_DEBUG_LINES : 0u};
    std::string fusionText;
    if(!a.fusion.empty())
    {
        std::string err;
        fusionText = readInput(a.fusion, "fusion", a.limits.fusion, err);
        if(!err.empty())
        {
            return report(false, {{"stage", "input"}, {"diagnostic", err}});
        }
        opts.fusionJson = fusionText.c_str();
    }
    if(a.emit.find("bir") != std::string::npos)
    {
        opts.emit |= JITKC_EMIT_BIR;
    }
    if(a.emit.find("llvm") != std::string::npos)
    {
        opts.emit |= JITKC_EMIT_LLVM;
    }
    if(a.emit.find("isa") != std::string::npos)
    {
        opts.emit |= JITKC_EMIT_ISA;
    }
    jitkcArtifact_t* art = nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    if(const jitkcStatus_t s
       = compileCached(ctx, k, kn, a.target.c_str(), &opts, a.cache, &art, &d);
       s != JITKC_STATUS_SUCCESS)
    {
        return failDiag("compile", s, d);
    }
    double ms
        = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const std::string out
        = a.out.empty() ? std::string(jitkcKernelName(k)) + "." + a.target : a.out;
    // Without -o the file names come from the kernel's name: names every platform opens (core/portable_path.h).
    if(a.out.empty())
    {
        if(const std::string err = jitkc::portableComponentError(out + ".co"); !err.empty())
        {
            return report(false,
                          {{"stage", "write"},
                           {"diagnostic",
                            "kernel name '" + std::string(jitkcKernelName(k))
                                + "' cannot name the output files: " + err + "; pass -o"}});
        }
    }
    // -o names a path prefix: its directory is created, and a file that cannot be written fails the command
    // instead of being listed as written.
    const auto writeFailed = [](const std::string& path) {
        return report(false, {{"stage", "write"}, {"diagnostic", "cannot write " + path}});
    };
    if(const std::filesystem::path dir = std::filesystem::path(out).parent_path(); !dir.empty())
    {
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
    }
    const void* bytes;
    size_t n;
    jitkcArtifactCodeObject(art, &bytes, &n);
    if(!writeFile(out + ".co", bytes, n))
    {
        return writeFailed(out + ".co");
    }
    std::string md = jitkcArtifactMetadataJson(art);
    if(!writeFile(out + ".json", md.data(), md.size()))
    {
        return writeFailed(out + ".json");
    }
    json files = {out + ".co", out + ".json"};
    for(auto [what, ext] :
        {std::pair{"bir", ".bir"}, std::pair{"llvm", ".ll"}, std::pair{"isa", ".s"}})
    {
        if(const char* t = jitkcArtifactText(art, what))
        {
            if(!writeFile(out + ext, t, std::strlen(t)))
            {
                return writeFailed(out + ext);
            }
            files.push_back(out + ext);
        }
    }
    json meta = json::parse(md);
    return report(true,
                  {{"target", a.target},
                   {"symbol", jitkcArtifactSymbol(art)},
                   {"key", jitkcArtifactKey(art)},
                   {"compile_ms", ms},
                   {"bytes", n},
                   {"resources", meta["resources"]},
                   {"warnings", meta.value("warnings", json::array())},
                   {"knobs", meta["knobs"]},
                   {"files", files}});
}

} // namespace

#ifndef JITKC_WORKER_DLLS
#define JITKC_WORKER_DLLS ""
#endif
#ifndef JITKC_WORKER_REL_DIRS
#define JITKC_WORKER_REL_DIRS ""
#endif

int main(int argc, char** argv)
{
    // Windows: comgr and LLVM-C.dll, delay-loaded, from the SDK by absolute path (a no-op elsewhere).
    if(const auto e
       = jitkc::worker::proc::loadWorkerLibraries(JITKC_WORKER_DLLS, JITKC_WORKER_REL_DIRS);
       !e.empty())
    {
        std::fprintf(stderr, "jitkc: %s\n", e.c_str());
        return 1;
    }
    try
    {
        return runCli(argc, argv);
    }
    catch(const std::exception& e)
    {
        std::fprintf(stderr, "jitkc: %s\n", e.what());
    }
    catch(...)
    {
        std::fprintf(stderr, "jitkc: unknown exception\n");
    }
    return 1;
}
