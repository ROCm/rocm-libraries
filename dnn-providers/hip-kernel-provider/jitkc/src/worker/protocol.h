// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Compile-worker wire protocol.
//
// Length-prefixed binary frames over the worker's channel: one bidirectional descriptor the host creates
// for it (a socket on POSIX, a named pipe handle on Windows), never the worker's stdin or stdout, so a
// stray write to stdout (a library logging) cannot corrupt the stream. Requests go host -> worker,
// replies worker -> host:
//
//   frame   = header payload
//   header  = magic u32 "BKWF" | version u16 | type u16 | length u32 | fnv1a32(payload) u32   (16 bytes, LE)
//   payload = field*
//   field   = tag u16 | reserved u16 (0) | length u32 | bytes[length]
//
// Integers are little-endian; integer fields are exactly 8 bytes. Strings are raw bytes with no NUL.
// A frame with another version, an unknown type or tag, a missing required field, a length over its
// bound, a bad checksum or trailing bytes is a protocol error: the worker answers it with a
// protocol-error result and exits; the host kills the worker. Neither side trusts the other's bytes.
//
// No LLVM here: the host links this without needing the code generator.
#pragma once

#include "core/compiler.h"

#include <cstdint>
#include <string>
#include <vector>

namespace jitkc::worker
{

inline constexpr uint32_t kMagic = 0x46574B42u; // "BKWF" on the wire: 'B','K','W','F'
inline constexpr uint16_t kProtocolVersion
    = 4; // 4: a dedicated channel descriptor instead of stdin/stdout
inline constexpr size_t kHeaderBytes = 16;
// Bounds. Requests carry a descriptor and kernel (16 MiB each at most, the loader's cap) plus module
// text; replies carry a code object and optional IR/ISA text.
inline constexpr uint32_t kMaxRequestBytes = 128u << 20;
inline constexpr uint32_t kMaxReplyBytes = 256u << 20;
inline constexpr uint32_t kMaxHelloBytes = 64u << 10;
inline constexpr size_t kMaxModules = 4096;

enum class FrameType : uint16_t
{
    Hello = 1, // worker -> host, once, first
    Compile = 2, // host -> worker
    Result = 3, // worker -> host, one per Compile
};

// Why an isolated compile failed (the jitkc_failure values of the C API).
enum class Failure : uint32_t
{
    None = 0,
    Crash = 1, // signal (SIGSEGV, SIGBUS, ...) or unexpected exit
    Abort = 2, // abort() / SIGABRT
    Timeout = 3, // the request deadline passed; the host killed the worker
    Memory = 4, // the worker's memory cap was exceeded
    Lld = 5, // lld failed (its diagnostic), or reported itself unusable
    LlvmFatal = 6, // LLVM report_fatal_error, contained by the worker
    Protocol = 7, // malformed frame, version or build mismatch, inconsistent result
    Spawn = 8, // no worker could be started
};
const char* failureName(Failure f);

// Test-only fault injection (tests/worker). Only the test worker build acts on it, and only with
// JITKC_WORKER_TEST_FAULTS=1 in its environment; a production worker answers a request carrying
// one with a protocol error.
enum class TestFault : uint32_t
{
    None = 0,
    Segv, // SIGSEGV inside the recovered compile
    SegvUnrecovered, // SIGSEGV with the default handler: the worker dies without replying
    Abort, // abort() inside the recovered compile
    AbortUnrecovered, // abort() with the default handler
    Hang, // never replies
    Memory, // allocates past the memory cap
    LlvmFatal, // llvm::report_fatal_error
    LldFatal, // a corrupt object handed to lld (lld fatal error -> canRunAgain = false)
    Exit, // exit(1) mid-compile without replying (LLVM's default fatal path)
    StdoutJunk, // writes junk to stdout (stdio and the raw descriptor), then compiles normally
    BadMagic, // reply with a wrong magic
    Oversize, // reply header announcing a length over the bound
    Truncated, // half a reply, then exit
    BadField, // a well-formed header around a malformed field
    BadChecksum, // a reply whose checksum does not match
    WrongKey, // a well-formed OK reply whose key is not the request's
    DeepJson, // a well-formed OK reply whose metadata JSON nests 200,000 levels deep
};
const char* testFaultName(TestFault f);
bool parseTestFault(const std::string& name, TestFault& out);

struct Hello
{
    uint64_t protocol = kProtocolVersion;
    std::string buildId; // jitkc::buildId() of the worker
    std::string toolchain; // codegen::toolchainVersion() of the worker
    uint64_t pid = 0;
    uint64_t testFaults = 0; // 1: the test-fault build, armed
};

struct CompileMsg
{
    uint64_t id = 0;
    std::string descriptorJson;
    std::string kernelText;
    std::vector<Module> modules; // the host's module snapshot (found)
    std::vector<std::pair<std::string, std::string>> missingModules; // name, places searched
    std::string knobsJson; // requested knob values (desc::knobsJson form)
    std::string target;
    std::string fusionJson;
    uint64_t emit = 0; // bit 0 BIR, 1 LLVM, 2 ISA
    std::string stdVersion; // ModuleSet::stdVersion of the host's snapshot
    uint64_t testFault = 0;
};

struct ResultMsg
{
    uint64_t id = 0;
    uint64_t stage = 0; // jitkc::Stage
    uint64_t failure = 0; // Failure
    std::string diag;
    std::string key;
    std::string metadataJson;
    std::vector<uint8_t> codeObject;
    std::string bir, llvm, isa;
    uint64_t workerMicros = 0; // compile time inside the worker
    uint64_t maxRssKb = 0; // worker peak RSS so far
    uint64_t exiting = 0; // 1: the worker exits after this reply (state not trusted)
};

// Frame encoding. encode* returns the whole frame (header + payload).
std::vector<uint8_t> encodeHello(const Hello& h);
std::vector<uint8_t> encodeCompile(const CompileMsg& m);
std::vector<uint8_t> encodeResult(const ResultMsg& m);

// Header check: returns empty and sets type/length, or a protocol diagnostic.
std::string decodeHeader(
    const uint8_t* h, size_t maxPayload, FrameType& type, uint32_t& length, uint32_t& checksum);
uint32_t fnv1a32(const uint8_t* p, size_t n);

// Payload decoding: empty on success, else a protocol diagnostic.
std::string decodeHello(const std::vector<uint8_t>& payload, Hello& out);
std::string decodeCompile(const std::vector<uint8_t>& payload, CompileMsg& out);
std::string decodeResult(const std::vector<uint8_t>& payload, ResultMsg& out);

// Writes a raw header (tests build malformed frames with it).
void putHeader(std::vector<uint8_t>& out,
               FrameType type,
               uint32_t length,
               uint32_t checksum,
               uint32_t magic = kMagic,
               uint16_t version = kProtocolVersion);

} // namespace jitkc::worker
