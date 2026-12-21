// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// The platform half of the compile worker: spawning and supervising `jitkc-worker` from the host,
// and the worker's own process setup. All of it lives in process.cpp, with a POSIX branch
// (posix_spawn, a socketpair as the protocol channel, RLIMIT_AS) and a _WIN32 branch (CreateProcessW,
// an overlapped duplex named pipe as the channel, a Job Object with a memory limit and kill-on-close,
// DLLs loaded from computed directories only). In CI, the Windows branch runs in the hipDNN superbuild's
// Windows job (the `nogpu` worker tests).
#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace jitkc::worker::proc
{

using Clock = std::chrono::steady_clock;

struct SpawnOptions
{
    std::filesystem::path exe;
    uint64_t memoryCapBytes = 0; // 0 = none
};

// Why a worker ended, as far as the host can tell.
struct ExitStatus
{
    bool known = false; // reaped
    bool signaled = false; // POSIX: ended by a signal
    int code = 0; // exit code (POSIX) / process exit code (Windows)
    int signal = 0; // POSIX signal number
    bool abort = false; // SIGABRT / Windows abort() exit code 3
    bool killedByHost = false;
    std::string text; // "exit code 1", "signal 11 (Segmentation fault)", ...
};

class Child
{
public:
    virtual ~Child() = default; // closes the channel, reaps or kills the worker
    virtual uint64_t pid() const = 0;
    enum class Io
    {
        OK,
        TIMEOUT,
        CLOSED, // the worker closed its end (usually: it exited)
        IO_ERROR // not ERROR: wingdi.h (windows.h) defines ERROR as a macro
    };
    virtual Io write(const uint8_t* p, size_t n, Clock::time_point deadline) = 0;
    virtual Io read(uint8_t* p, size_t n, Clock::time_point deadline) = 0;
    // Kills the worker now (SIGKILL / TerminateJobObject) and reaps it.
    virtual ExitStatus kill() = 0;
    // Waits up to `grace` for the worker to exit on its own, then kills it; returns how it ended.
    virtual ExitStatus reap(std::chrono::milliseconds grace) = 0;
};

// Starts `exe` with the protocol channel as its only inherited descriptor besides stdio: stdin is the
// null device, stdout and stderr are the host's stderr. The channel's number (POSIX fd) or value
// (Windows handle) is on the command line. The worker gets workerEnvironment(), not the host's
// environment. The worker dies with the host. Never forks the host.
std::unique_ptr<Child> spawn(const SpawnOptions& opts, std::string& err);

// The worker's environment, as NAME=value entries, built from this process's environment. Only what
// the worker needs passes: a process's essentials (PATH, HOME, temporary directories, locale; on
// Windows also SystemRoot, USERPROFILE and the like), ROCM_PATH and HIP_PATH, every JITKC_* variable
// except JITKC_HOST_ROCM_PATH (which is stripped even if listed in JITKC_WORKER_ENV_PASS and populated
// internally on Windows from the host's loaded HIP runtime), and the names listed in
// JITKC_WORKER_ENV_PASS (comma-separated, for debugging: LD_DEBUG, sanitizer options). On POSIX,
// LD_LIBRARY_PATH passes too: an install outside the SDK prefix finds the ROCm libraries through it.
// Everything else, LD_PRELOAD included, stays in the host: the worker finds its libraries through its
// RUNPATH (Linux) or its computed DLL directories (Windows). Then adjustWorkerEnvironment() applies the
// code generator's own settings. Sorted by name. In secure execution (core/secure_env.h)
// JITKC_WORKER_ENV_PASS is ignored, and LD_LIBRARY_PATH and every name in SECURE_ENV_NAMES (the
// variables getSecureEnv reads) do not pass: the worker is not itself in secure execution and would
// apply them.
std::vector<std::string> workerEnvironment();
// workerEnvironment() from explicit host NAME=value entries; `secure` as isSecureExecution() (tests).
std::vector<std::string> buildWorkerEnvironment(const std::vector<std::string>& host, bool secure);
// The one place for settings the code generator needs in the worker's environment (set or remove
// variables with setEnvironmentEntry); workerEnvironment() calls it last.
void adjustWorkerEnvironment(std::vector<std::string>& env);
// Sets NAME in a NAME=value list (replacing it), or removes it when value is null. Names compare
// case-insensitively on Windows.
void setEnvironmentEntry(std::vector<std::string>& env, const std::string& name, const char* value);

// Directory of the module (shared library or executable) holding this code, or empty.
std::filesystem::path moduleDirectory();
// Directory of the running executable (/proc/self/exe; GetModuleFileNameW(nullptr)), or empty.
std::filesystem::path executableDirectory();
// "jitkc-worker" or "jitkc-worker.exe".
const char* workerFileName();
// Converts a UTF-8 path string (e.g. from jitkc::getEnv) into std::filesystem::path (decoding UTF-8
// on Windows with an ANSI fallback for legacy non-UTF-8 C API callers).
std::filesystem::path pathFromUtf8(const std::string& s);
// Converts std::filesystem::path into a UTF-8 string without throwing on Windows paths outside the
// active ANSI code page.
std::string pathToUtf8(const std::filesystem::path& p);

// Lists of this process's live child processes (tests: leak checks). POSIX only; empty elsewhere.
std::vector<uint64_t> childProcesses();

// ---- worker side --------------------------------------------------------------------------

struct WorkerArgs
{
    uint64_t memoryCapBytes = 0;
    uint64_t channel = 0; // POSIX: the channel's fd; Windows: the channel handle's value
    bool haveChannel = false;
    bool closeInheritedFds = false; // the host could not close them in the spawn
};
// Parses the worker's command line (--channel=N, required; --memory-cap=N; --close-inherited-fds).
// Empty on success.
std::string parseWorkerArgs(int argc, char** argv, WorkerArgs& out);
// Process setup at worker start, before anything else runs. On Windows: restricts DLL loading to the
// computed directories and loads the code generator's DLLs by absolute path (workerDllDirectories).
// Points stdout at stderr, so stray output goes to the log and never near the channel. Closes inherited
// descriptors beyond stdio and the channel (only when asked: normally the spawn already did), applies
// the memory cap, disables core files, and on POSIX starts the watchdog that ends the worker when the
// host closes its end of the channel (the host exited or died; on Windows the host's Job Object
// kill-on-close does it).
void workerSetup(const WorkerArgs& args);
// Whether JITKC_WORKER_CORE=1 asks workerSetup to keep the inherited core-dump limit: read through the
// secure-environment helper, so ignored in secure execution. `secure` is for tests.
bool workerCoreRequested(bool secure);
// Blocking channel I/O for frames. readChannel returns false on EOF or error.
bool readChannel(uint8_t* p, size_t n);
bool writeChannel(const uint8_t* p, size_t n);
// Computes the absolute DLL search directories in priority order:
//   1. selfDir (DLLs shipped beside the executable win);
//   2. each pipe-separated relative path in relativeDirs, resolved against selfDir (relocated installs);
//   3. <sdk>/bin and <sdk>/lib/llvm/bin for each non-empty absolute root in fallbackRoots (host-loaded
//      HIP SDK root for split layouts such as Windows Python wheels);
//   4. <sdk>/bin and <sdk>/lib/llvm/bin for each non-empty absolute root in envRoots (JITKC_ROCM_PATH,
//      ROCM_PATH, HIP_PATH): after the installed and host-resolved directories, so a variable cannot
//      replace what an install ships;
//   5. each pipe-separated absolute path in defaultDirs (build-time SDK DLL directories).
// A relative root is ignored: it would resolve against the current directory.
// Every returned path is an existing, normalized, absolute directory (never CWD-relative), deduplicated.
std::vector<std::filesystem::path>
    resolveWorkerDllDirectories(const std::filesystem::path& selfDir,
                                const std::vector<std::filesystem::path>& envRoots,
                                const char* relativeDirs,
                                const char* defaultDirs,
                                const std::vector<std::filesystem::path>& fallbackRoots = {});
// Derives the ROCm SDK root from an already-loaded Windows HIP runtime DLL path (e.g.
// <sdk>\bin\amdhip64_7.dll -> <sdk>), accepting it only when the DLL sits in a `bin` directory and
// <sdk>\lib\llvm\bin\LLVM-C.dll exists (rejecting System32 and app-local build-staged copies).
std::filesystem::path sdkRootFromHipModulePath(const std::filesystem::path& hipDllPath);
// Windows: where this executable loads its DLLs from (resolveWorkerDllDirectories with this
// executable's directory, JITKC_ROCM_PATH / ROCM_PATH / HIP_PATH from the environment, relativeDirs,
// JITKC_HOST_ROCM_PATH forwarded from the host's loaded HIP runtime, and the build-time SDK DLL
// directories). Empty elsewhere.
std::vector<std::filesystem::path> workerDllDirectories(const char* relativeDirs = nullptr);
// Windows: restricts this process's DLL search to the system directories plus
// workerDllDirectories(relativeDirs) (SetDefaultDllDirectories: no PATH, no current directory), then
// loads each DLL in `names` (comma- or semicolon-separated, e.g. "amd_comgr0713.dll,LLVM-C.dll") that
// the executable delay-imports (its delay-import table; others are skipped) by absolute path from the
// first of those directories that has it, so a delay-loaded import binds to that file and never to an
// older copy elsewhere (System32, PATH). Returns a diagnostic naming the DLL and the directories
// searched when one is missing. Call first thing in main (jitkc-worker, jitkc). Elsewhere a no-op: on
// Linux RUNPATH does this.
std::string loadWorkerLibraries(const char* names, const char* relativeDirs = nullptr);
// Windows: core of loadWorkerLibraries() taking explicit upper-cased delay-import names and
// already-resolved search directories (without modifying process DLL search directories).
// Returns a diagnostic naming the missing DLL and searched directories when one is absent, or
// LoadLibraryExW's error on load failure. Elsewhere a no-op.
std::string loadWorkerLibrariesFrom(const char* names,
                                    const std::vector<std::string>& imported,
                                    const std::vector<std::filesystem::path>& dirs);
// Ends the worker immediately (no static destructors: state may be corrupt after a recovered error).
[[noreturn]] void quickExit(int code);
// Peak resident set of this process in KiB (0 if unknown).
uint64_t maxRssKb();
// The size the memory caps limit, for this process, in KiB (0 if unknown): its address space (virtual size)
// on Linux, its private commit on Windows. Allocation-free: safe in a new-handler.
uint64_t addressSpaceKb();
// What addressSpaceKb() and the caps measure on this OS: "address space" or "private commit".
const char* memorySizeName();
// Caps this process's own memory: the soft RLIMIT_AS on POSIX (an allocation past it fails: std::bad_alloc;
// children inherit it and may set their own up to the hard limit), a Job Object with a per-process memory
// limit on Windows (children it starts are in the job too; their own job's limit also applies). Empty on
// success.
std::string capOwnMemory(uint64_t bytes);
uint64_t currentPid();

} // namespace jitkc::worker::proc
