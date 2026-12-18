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

inline constexpr uint32_t FRAME_MAGIC = 0x46574B42u; // "BKWF" on the wire: 'B','K','W','F'
inline constexpr uint16_t PROTOCOL_VERSION
    = 4; // 4: a dedicated channel descriptor instead of stdin/stdout
inline constexpr size_t HEADER_BYTES = 16;
// Bounds. Requests carry a descriptor and kernel (16 MiB each at most, the loader's cap) plus module
// text; replies carry a code object and optional IR/ISA text.
inline constexpr uint32_t MAX_REQUEST_BYTES = 128u << 20;
inline constexpr uint32_t MAX_REPLY_BYTES = 256u << 20;
inline constexpr uint32_t MAX_HELLO_BYTES = 64u << 10;
inline constexpr size_t MAX_MODULES = 4096;

enum class FrameType : uint16_t
{
    HELLO = 1, // worker -> host, once, first
    COMPILE = 2, // host -> worker
    RESULT = 3, // worker -> host, one per Compile
};

// Why an isolated compile failed (the jitkcFailure_t values of the C API).
enum class Failure : uint32_t
{
    NONE = 0,
    CRASH = 1, // signal (SIGSEGV, SIGBUS, ...) or unexpected exit
    ABORT = 2, // abort() / SIGABRT
    TIMEOUT = 3, // the request deadline passed; the host killed the worker
    MEMORY = 4, // the worker's memory cap was exceeded
    LLD = 5, // lld failed (its diagnostic), or reported itself unusable
    LLVM_FATAL = 6, // LLVM report_fatal_error, contained by the worker
    PROTOCOL = 7, // malformed frame, version or build mismatch, inconsistent result
    SPAWN = 8, // no worker could be started
    INPUT_LIMIT
    = 9, // an input over its size limit (core/input_limits.h); set by the host, never sent by a worker
};
const char* failureName(Failure f);

// Test-only fault injection (tests/worker). Only the test worker build acts on it, and only with
// JITKC_WORKER_TEST_FAULTS=1 in its environment; a production worker answers a request carrying
// one with a protocol error.
enum class TestFault : uint32_t
{
    NONE = 0,
    SEGV, // SIGSEGV inside the recovered compile
    SEGV_UNRECOVERED, // SIGSEGV with the default handler: the worker dies without replying
    ABORT, // abort() inside the recovered compile
    ABORT_UNRECOVERED, // abort() with the default handler
    HANG, // never replies
    MEMORY, // allocates past the memory cap
    LLVM_FATAL, // llvm::report_fatal_error
    LLD_FATAL, // a corrupt object handed to lld (lld fatal error -> canRunAgain = false)
    EXIT, // exit(1) mid-compile without replying (LLVM's default fatal path)
    STDOUT_JUNK, // writes junk to stdout (stdio and the raw descriptor), then compiles normally
    BAD_MAGIC, // reply with a wrong magic
    OVERSIZE, // reply header announcing a length over the bound
    TRUNCATED, // half a reply, then exit
    BAD_FIELD, // a well-formed header around a malformed field
    BAD_CHECKSUM, // a reply whose checksum does not match
    WRONG_KEY, // a well-formed OK reply whose key is not the request's
    DEEP_JSON, // a well-formed OK reply whose metadata JSON nests 200,000 levels deep
    QUIT, // the worker's own exit after a failure (jitkc-worker's EXIT_AFTER_FAILURE) without replying
    MEMORY_UNRECOVERED, // allocates past the cap with the reserve already spent: no reply can be built
};
const char* testFaultName(TestFault f);
bool parseTestFault(const std::string& name, TestFault& out);

struct Hello
{
    uint64_t protocol = PROTOCOL_VERSION;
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
    uint64_t codegenFlags = 0; // bit 0: source-line tables (CompileRequest::debugLines)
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
               uint32_t magic = FRAME_MAGIC,
               uint16_t version = PROTOCOL_VERSION);

} // namespace jitkc::worker
