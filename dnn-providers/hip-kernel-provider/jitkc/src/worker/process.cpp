// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Platform process code for the compile worker (see process.h). One file, two branches:
//   POSIX  : posix_spawn (never fork: hosts run HIP runtime threads); the protocol channel is a
//            socketpair whose worker end is fd 3 (send with MSG_NOSIGNAL on both sides, so a dead
//            peer never raises SIGPIPE); the worker's stdin is /dev/null and its stdout is the host's
//            stderr; nothing else is inherited (O_CLOEXEC everywhere + closefrom in the spawn). The
//            channel doubles as the lifeline: the worker ends when the host's end closes. RLIMIT_AS
//            is the memory cap.
//   _WIN32 : CreateProcessW with an explicit inherited-handle list (the channel, NUL, stderr), an
//            overlapped duplex named pipe as the channel (deadlines), and a Job Object (process
//            memory limit, kill-on-close, TerminateJobObject on timeout). The worker restricts DLL
//            loading to directories computed from its own location and the SDK path. Written against
//            the documented APIs and syntax-checked against the Windows SDK; not run on Windows here.
#include "worker/process.h"

#include "core/env.h"
#include "core/sanitizers.h"
#include "core/secure_env.h"
#include "runtime/hip_runtime.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h> // first: psapi.h needs its types

#include <cwchar>
#include <fcntl.h>
#include <io.h>
#include <psapi.h>
#else
#include <cerrno>
#include <csignal>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#if defined(__linux__)
#include <link.h> // link_map (dladdr1)
#endif
#include <poll.h>
#include <spawn.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#endif

namespace jitkc::worker::proc
{

namespace
{

int remainingMs(Clock::time_point deadline)
{
    const auto left
        = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
    if(left <= 0)
    {
        return 0;
    }
    return left > 1 << 30 ? 1 << 30 : static_cast<int>(left) + 1;
}

#if defined(_WIN32)
constexpr bool ENV_CASE_INSENSITIVE = true;
#else
constexpr bool ENV_CASE_INSENSITIVE = false;
constexpr int CHANNEL_FD = 3; // the worker's end of the channel
#endif

std::string envName(const std::string& entry)
{
    return entry.substr(0, entry.find('='));
}

std::string upper(std::string s)
{
    for(char& c : s)
    {
        if(c >= 'a' && c <= 'z')
        {
            c = static_cast<char>(c - 'a' + 'A');
        }
    }
    return s;
}

bool sameEnvName(const std::string& a, const std::string& b)
{
    return ENV_CASE_INSENSITIVE ? upper(a) == upper(b) : a == b;
}

// JITKC_* switches that relax a check: in secure execution they stay in the host (buildWorkerEnvironment).
constexpr auto SECURE_HOST_ONLY = std::to_array<const char*>(
    {"JITKC_LLVM_ARGS", "JITKC_EXPERIMENT_NO_INTRINSIC_TABLE", "JITKC_WORKER_CORE"});

// The variables a worker keeps from the host's environment (workerEnvironment).
bool keepForWorker(const std::string& name, const std::vector<std::string>& extra)
{
    static const auto s_NAMES = std::to_array<const char*>({
        "PATH",
        "HOME",
        "TMPDIR",
        "TMP",
        "TEMP",
        "LANG",
        "LANGUAGE",
        "TZ",
        "USER",
        "LOGNAME",
        "ROCM_PATH",
        "HIP_PATH",
#if defined(_WIN32)
        "SystemRoot",
        "SystemDrive",
        "windir",
        "USERPROFILE",
        "USERNAME",
        "LOCALAPPDATA",
        "APPDATA",
        "PATHEXT",
        "ComSpec",
        "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE",
        "PROCESSOR_IDENTIFIER",
        "OS",
        "HOMEDRIVE",
        "HOMEPATH",
        "ProgramData",
        "ProgramFiles",
        "ProgramFiles(x86)",
        "CommonProgramFiles",
#endif
    });
    const std::string key = ENV_CASE_INSENSITIVE ? upper(name) : name;
    if(key == "JITKC_HOST_ROCM_PATH")
    {
        return false;
    }
    if(key.starts_with("JITKC_") || key.starts_with("LC_"))
    {
        return true;
    }
    for(const char* n : s_NAMES)
    {
        if(sameEnvName(name, n))
        {
            return true;
        }
    }
    for(const std::string& n : extra)
    {
        if(sameEnvName(name, n))
        {
            return true;
        }
    }
    return false;
}

} // namespace

std::vector<std::string> buildWorkerEnvironment(const std::vector<std::string>& host, bool secure)
{
    std::vector<std::string> extra;
    for(const std::string& e : host)
    {
        // In secure execution the invoker's list is ignored: it could name LD_PRELOAD.
        if(!secure && sameEnvName(envName(e), "JITKC_WORKER_ENV_PASS"))
        {
            const std::string list = e.substr(e.find('=') + 1);
            size_t start = 0;
            while(start <= list.size())
            {
                size_t comma = list.find(',', start);
                if(comma == std::string::npos)
                {
                    comma = list.size();
                }
                if(comma > start)
                {
                    extra.push_back(list.substr(start, comma - start));
                }
                start = comma + 1;
            }
        }
    }
    std::vector<std::string> env;
    for(const std::string& e : host)
    {
        const size_t eq = e.find('=');
        if(eq == std::string::npos || eq == 0)
        { // Windows' "=C:=C:\..." per-drive entries go too
            continue;
        }
        // In secure execution the switches that relax a check stay in the host too (the worker, not itself
        // in secure execution, would apply them): JITKC_LLVM_ARGS sets code generator options outside
        // jitkc.llvm_option's allow-list, JITKC_EXPERIMENT_NO_INTRINSIC_TABLE drops the intrinsic-table
        // check, JITKC_WORKER_CORE lifts the worker's core-dump limit.
        if(secure && std::ranges::any_of(SECURE_HOST_ONLY, [&](const char* n) {
               return sameEnvName(e.substr(0, eq), n);
           }))
        {
            continue;
        }
#if !defined(_WIN32)
        // The library search path passes outside secure execution: an install outside the SDK prefix finds
        // the ROCm libraries through it (RUNPATH holds $ORIGIN-relative paths only). In secure execution
        // it stays in the host, as the dynamic loader ignores it there too.
        if(!secure && e.substr(0, eq) == "LD_LIBRARY_PATH")
        {
            setEnvironmentEntry(env, e.substr(0, eq), e.c_str() + eq + 1);
            continue;
        }
#endif
        if(keepForWorker(e.substr(0, eq), extra))
        {
            setEnvironmentEntry(env, e.substr(0, eq), e.c_str() + eq + 1);
        }
    }
    adjustWorkerEnvironment(env);
    std::ranges::sort(env, [](const std::string& a, const std::string& b) {
        return ENV_CASE_INSENSITIVE ? upper(envName(a)) < upper(envName(b))
                                    : envName(a) < envName(b);
    });
    return env;
}

bool workerCoreRequested(bool secure)
{
    return getSecureEnv("JITKC_WORKER_CORE", secure).value_or("") == "1";
}

std::filesystem::path pathFromUtf8(const std::string& s)
{
    if(s.empty())
    {
        return {};
    }
#if defined(_WIN32)
    const int len = MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if(len <= 0)
    {
        return std::filesystem::path(s);
    }
    std::wstring w(static_cast<size_t>(len), L'\0');
    MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), w.data(), len);
    return {w};
#else
    return {s};
#endif
}

std::string pathToUtf8(const std::filesystem::path& p)
{
#if defined(_WIN32)
    const std::wstring w = p.wstring();
    if(w.empty())
    {
        return {};
    }
    const int len = WideCharToMultiByte(
        CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    if(len <= 0)
    {
        return {};
    }
    std::string out(static_cast<size_t>(len), '\0');
    WideCharToMultiByte(
        CP_UTF8, 0, w.data(), static_cast<int>(w.size()), out.data(), len, nullptr, nullptr);
    return out;
#else
    return p.string();
#endif
}

void setEnvironmentEntry(std::vector<std::string>& env, const std::string& name, const char* value)
{
    std::erase_if(env, [&](const std::string& e) { return sameEnvName(envName(e), name); });
    if(value != nullptr)
    {
        env.push_back(name + "=" + value);
    }
}

void adjustWorkerEnvironment(std::vector<std::string>& env)
{
    // Internal host-to-worker channel only: never inherit from the host environment (even via
    // JITKC_WORKER_ENV_PASS); workerEnvironment() populates it solely from hostHipSdkRoot().
    setEnvironmentEntry(env, "JITKC_HOST_ROCM_PATH", nullptr);
    // comgr (the final link) reads AMD_COMGR_* variables, none of which the host passes: its cache is
    // also switched off explicitly (it is on by default).
    setEnvironmentEntry(env, "AMD_COMGR_CACHE", "0");
#if !defined(_WIN32)
    // comgr's driver looks ld.lld up in PATH on every link (one stat per entry; slow on network or
    // WSL-mounted directories) and never uses the result: lld runs inside comgr. The worker starts
    // no programs and finds its libraries through its RUNPATH.
    setEnvironmentEntry(env, "PATH", nullptr);
#endif
}

std::filesystem::path sdkRootFromHipModulePath(const std::filesystem::path& hipDllPath)
{
    if(hipDllPath.empty() || !hipDllPath.is_absolute())
    {
        return {};
    }
    const std::filesystem::path binDir = hipDllPath.parent_path();
    if(upper(pathToUtf8(binDir.filename())) != "BIN")
    {
        return {};
    }
    const std::filesystem::path sdkRoot = binDir.parent_path();
    if(sdkRoot.empty())
    {
        return {};
    }
    std::error_code ec;
    if(!std::filesystem::is_regular_file(sdkRoot / "lib" / "llvm" / "bin" / "LLVM-C.dll", ec) || ec)
    {
        return {};
    }
    return sdkRoot.lexically_normal();
}

std::vector<std::filesystem::path>
    resolveWorkerDllDirectories(const std::filesystem::path& selfDir,
                                const std::vector<std::filesystem::path>& envRoots,
                                const char* relativeDirs,
                                const char* defaultDirs,
                                const std::vector<std::filesystem::path>& fallbackRoots)
{
    std::vector<std::filesystem::path> dirs;
    const auto add = [&](const std::filesystem::path& p) {
        std::error_code ec;
        if(p.empty() || !p.is_absolute() || !std::filesystem::is_directory(p, ec))
        {
            return;
        }
        const std::filesystem::path norm = p.lexically_normal();
        for(const auto& d : dirs)
        {
            if(std::filesystem::equivalent(d, norm, ec))
            {
                return;
            }
        }
        dirs.push_back(norm);
    };
    // A relative root would resolve against the current directory, where anyone may plant a DLL: refused.
    const auto addSdkRoot = [&](const std::filesystem::path& root) {
        if(root.empty() || !root.is_absolute())
        {
            return;
        }
        add(root / "bin");
        add(root / "lib" / "llvm" / "bin");
    };
    const auto forEachPipe = [](const char* raw, const auto& fn) {
        if(raw == nullptr)
        {
            return;
        }
        const std::string list(raw);
        size_t start = 0;
        while(start < list.size())
        {
            size_t sep = list.find('|', start);
            if(sep == std::string::npos)
            {
                sep = list.size();
            }
            if(sep > start)
            {
                fn(list.substr(start, sep - start));
            }
            start = sep + 1;
        }
    };
    // 1. Executable's own directory first: DLLs shipped beside it (and beside a host plugin) win.
    add(selfDir);
    // 2. Executable-relative SDK directories for relocated installs (Windows equivalent of $ORIGIN).
    if(!selfDir.empty() && selfDir.is_absolute())
    {
        forEachPipe(relativeDirs, [&](const std::string& entry) {
            const std::filesystem::path rel = pathFromUtf8(entry);
            if(!rel.empty() && !rel.has_root_name() && !rel.has_root_directory())
            {
                add(selfDir / rel);
            }
        });
    }
    // 3. Host-loaded HIP SDK roots for split installs (e.g. Windows Python wheels where the worker
    //    ships in _rocm_sdk_libraries while comgr and LLVM-C.dll ship in sibling _rocm_sdk_core).
    for(const auto& r : fallbackRoots)
    {
        addSdkRoot(r);
    }
    // 4. SDK roots from the environment (JITKC_ROCM_PATH, ROCM_PATH, HIP_PATH), absolute ones only: after the
    //    installed and host-resolved directories, so a variable cannot replace the libraries an install ships.
    for(const auto& r : envRoots)
    {
        addSdkRoot(r);
    }
    // 5. Build-time SDK DLL directories (may live in separate stage trees, e.g. TheRock -DROCM_PATH=).
    forEachPipe(defaultDirs, [&](const std::string& entry) {
        const std::filesystem::path d = pathFromUtf8(entry);
        if(d.is_absolute())
        {
            add(d);
        }
    });
    return dirs;
}

#if !defined(_WIN32)
// =============================================================================================
// POSIX
// =============================================================================================

namespace
{

std::string describeWait(int st)
{
    if(WIFEXITED(st))
    {
        return "exit code " + std::to_string(WEXITSTATUS(st));
    }
    if(WIFSIGNALED(st))
    {
        const char* name = strsignal(WTERMSIG(st));
        return "signal " + std::to_string(WTERMSIG(st)) + " (" + ((name != nullptr) ? name : "?")
               + ")";
    }
    return "status " + std::to_string(st);
}

ExitStatus fromWait(int st, bool killed)
{
    ExitStatus s;
    s.known = true;
    s.killedByHost = killed;
    if(WIFEXITED(st))
    {
        s.code = WEXITSTATUS(st);
    }
    if(WIFSIGNALED(st))
    {
        s.signaled = true;
        s.signal = WTERMSIG(st);
        s.abort = s.signal == SIGABRT;
    }
    s.text = describeWait(st);
    return s;
}

class PosixChild final : public Child
{
public:
    PosixChild(pid_t pid, int data)
        : _pid(pid)
        , _data(data)
    {
    }
    ~PosixChild() override
    {
        if(!_reaped)
        {
            reap(std::chrono::milliseconds(1000));
        }
        closeFds();
    }
    uint64_t pid() const override
    {
        return static_cast<uint64_t>(_pid);
    }

    Io write(const uint8_t* p, size_t n, Clock::time_point deadline) override
    {
        while(n > 0)
        {
            pollfd pf{.fd = _data, .events = POLLOUT, .revents = 0};
            const int r = ::poll(&pf, 1, remainingMs(deadline));
            if(r < 0 && errno == EINTR)
            {
                continue;
            }
            if(r < 0)
            {
                return Io::IO_ERROR;
            }
            if(r == 0)
            {
                return Io::TIMEOUT;
            }
            if((pf.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0)
            {
                return Io::CLOSED;
            }
            const ssize_t w = ::send(_data, p, n, MSG_NOSIGNAL);
            if(w < 0)
            {
                if(errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
                {
                    continue;
                }
                return (errno == EPIPE || errno == ECONNRESET) ? Io::CLOSED : Io::IO_ERROR;
            }
            p += w;
            n -= static_cast<size_t>(w);
        }
        return Io::OK;
    }

    Io read(uint8_t* p, size_t n, Clock::time_point deadline) override
    {
        while(n > 0)
        {
            pollfd pf{.fd = _data, .events = POLLIN, .revents = 0};
            const int r = ::poll(&pf, 1, remainingMs(deadline));
            if(r < 0 && errno == EINTR)
            {
                continue;
            }
            if(r < 0)
            {
                return Io::IO_ERROR;
            }
            if(r == 0)
            {
                return Io::TIMEOUT;
            }
            const ssize_t g = ::recv(_data, p, n, 0);
            if(g == 0)
            {
                return Io::CLOSED;
            }
            if(g < 0)
            {
                if(errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
                {
                    continue;
                }
                return errno == ECONNRESET ? Io::CLOSED : Io::IO_ERROR;
            }
            p += g;
            n -= static_cast<size_t>(g);
        }
        return Io::OK;
    }

    ExitStatus kill() override
    {
        if(_reaped)
        {
            return _status;
        }
        ::kill(_pid, SIGKILL);
        return waitBlocking(true);
    }

    ExitStatus reap(std::chrono::milliseconds grace) override
    {
        if(_reaped)
        {
            return _status;
        }
        closeFds(); // the channel closes: a healthy worker exits at once
        const auto until = Clock::now() + grace;
        for(int sleepUs = 200;; sleepUs = std::min(sleepUs * 2, 20000))
        {
            int st = 0;
            const pid_t r = ::waitpid(_pid, &st, WNOHANG);
            if(r == _pid)
            {
                _reaped = true;
                _status = fromWait(st, false);
                return _status;
            }
            if(r < 0 && errno != EINTR)
            {
                // ECHILD: the host set SIGCHLD to SIG_IGN (auto-reap) or reaped it elsewhere.
                _reaped = true;
                _status.known = false;
                _status.text = "exit status unavailable";
                return _status;
            }
            if(Clock::now() >= until)
            {
                break;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(sleepUs));
        }
        ::kill(_pid, SIGKILL);
        return waitBlocking(true);
    }

private:
    ExitStatus waitBlocking(bool killed)
    {
        int st = 0;
        pid_t r;
        do
        {
            r = ::waitpid(_pid, &st, 0);
        } while(r < 0 && errno == EINTR);
        _reaped = true;
        if(r == _pid)
        {
            _status = fromWait(st, killed);
        }
        else
        {
            _status.known = false;
            _status.killedByHost = killed;
            _status.text = "exit status unavailable";
        }
        closeFds();
        return _status;
    }
    void closeFds()
    {
        if(_data >= 0)
        {
            ::close(_data);
        }
        _data = -1;
    }

    pid_t _pid;
    int _data;
    bool _reaped = false;
    ExitStatus _status;
};

} // namespace

std::vector<std::string> workerEnvironment()
{
    std::vector<std::string> host;
    for(char** e = environ; (e != nullptr) && ((*e) != nullptr); ++e)
    {
        host.emplace_back(*e);
    }
    return buildWorkerEnvironment(host, isSecureExecution());
}

std::unique_ptr<Child> spawn(const SpawnOptions& opts, std::string& err)
{
    const std::string exe = opts.exe.string();
    if(::access(exe.c_str(), X_OK) != 0)
    {
        err = "worker executable " + exe + " is not executable: " + std::strerror(errno);
        return nullptr;
    }
    std::array<int, 2> sv{};
    if(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv.data()) != 0)
    {
        err = std::string("socketpair: ") + std::strerror(errno);
        return nullptr;
    }
    // The child's end moves above the descriptor it becomes (3), still close-on-exec; dup2 in the
    // spawned child clears the flag on the target only.
    int cData = ::fcntl(sv[1], F_DUPFD_CLOEXEC, 10);
    ::close(sv[1]);
    int hData = sv[0];
    const auto closeAll = [&] {
        for(const int fd : {cData, hData})
        {
            if(fd >= 0)
            {
                ::close(fd);
            }
        }
    };
    if(cData < 0)
    {
        err = std::string("fcntl: ") + std::strerror(errno);
        closeAll();
        return nullptr;
    }

    posix_spawn_file_actions_t fa;
    posix_spawnattr_t at;
    posix_spawn_file_actions_init(&fa);
    posix_spawnattr_init(&at);
    // stdin: nothing to read. stdout: the host's stderr, so whatever the worker prints lands in the
    // log; the protocol never touches stdio. A host without a stderr gives the worker /dev/null.
    posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
    if(::fcntl(2, F_GETFD) < 0)
    {
        posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0);
    }
    posix_spawn_file_actions_adddup2(&fa, 2, 1);
    posix_spawn_file_actions_adddup2(&fa, cData, CHANNEL_FD);
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 34))
    // Belt and braces for descriptors a host opened without O_CLOEXEC: the worker inherits stdio and
    // the channel only.
    posix_spawn_file_actions_addclosefrom_np(&fa, CHANNEL_FD + 1);
#endif
    // Hosts block or handle signals on their threads (the HIP runtime does); the worker starts
    // with an empty mask and default dispositions.
    sigset_t mask;
    sigset_t defaults;
    sigemptyset(&mask);
    sigemptyset(&defaults);
    for(const int s : {SIGPIPE,
                       SIGINT,
                       SIGTERM,
                       SIGHUP,
                       SIGQUIT,
                       SIGCHLD,
                       SIGALRM,
                       SIGUSR1,
                       SIGUSR2,
                       SIGSEGV,
                       SIGBUS,
                       SIGFPE,
                       SIGILL,
                       SIGABRT,
                       SIGTRAP,
                       SIGXCPU,
                       SIGXFSZ})
    {
        sigaddset(&defaults, s);
    }
    posix_spawnattr_setsigmask(&at, &mask);
    posix_spawnattr_setsigdefault(&at, &defaults);
    posix_spawnattr_setflags(&at, POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF);

    std::vector<std::string> args = {exe,
                                     "--channel=" + std::to_string(CHANNEL_FD),
                                     "--memory-cap=" + std::to_string(opts.memoryCapBytes)};
#if !(defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 34)))
    // No closefrom in the spawn: the worker closes what it inherited itself, first thing.
    args.push_back("--close-inherited-fds");
#endif
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for(std::string& a : args)
    {
        argv.push_back(a.data());
    }
    argv.push_back(nullptr);
    std::vector<std::string> env = workerEnvironment();
    std::vector<char*> envp;
    envp.reserve(env.size() + 1);
    for(std::string& e : env)
    {
        envp.push_back(e.data());
    }
    envp.push_back(nullptr);
    pid_t pid = -1;
    const int rc = ::posix_spawn(&pid, exe.c_str(), &fa, &at, argv.data(), envp.data());
    posix_spawn_file_actions_destroy(&fa);
    posix_spawnattr_destroy(&at);
    ::close(cData);
    cData = -1;
    if(rc != 0)
    {
        err = "posix_spawn " + exe + ": " + std::strerror(rc);
        closeAll();
        return nullptr;
    }
    ::fcntl(hData, F_SETFL, ::fcntl(hData, F_GETFL) | O_NONBLOCK);
#if defined(__linux__)
    if(opts.memoryCapBytes != 0u)
    {
        // The cap is authoritative from the host too (the worker also sets it itself at start).
        const rlimit lim{.rlim_cur = opts.memoryCapBytes, .rlim_max = opts.memoryCapBytes};
        ::prlimit(pid, RLIMIT_AS, &lim, nullptr);
    }
#endif
    return std::make_unique<PosixChild>(pid, hData);
}

std::filesystem::path moduleDirectory()
{
    Dl_info info{};
#if defined(__linux__)
    // Code linked into the main executable (jitkc, a tool or host linking the client statically): dladdr
    // names it by argv[0], which is relative to the start directory or a bare name found on PATH. The
    // kernel's /proc/self/exe is the resolved executable.
    link_map* lm = nullptr;
    if((::dladdr1(reinterpret_cast<void*>(&moduleDirectory),
                  &info,
                  reinterpret_cast<void**>(&lm),
                  RTLD_DL_LINKMAP)
        != 0)
       && (lm != nullptr) && (lm->l_name != nullptr) && ((*lm->l_name) == 0))
    {
        std::error_code ec;
        const std::filesystem::path p = std::filesystem::canonical("/proc/self/exe", ec);
        if(!ec)
        {
            return p.parent_path();
        }
    }
#endif
    if((::dladdr(reinterpret_cast<void*>(&moduleDirectory), &info) != 0)
       && (info.dli_fname != nullptr) && ((*info.dli_fname) != 0))
    {
        std::error_code ec;
        std::filesystem::path p = std::filesystem::canonical(info.dli_fname, ec);
        if(ec)
        {
            p = std::filesystem::absolute(info.dli_fname, ec);
        }
        return p.parent_path();
    }
    return {};
}

std::filesystem::path executableDirectory()
{
#if defined(__linux__)
    std::error_code ec;
    const std::filesystem::path p = std::filesystem::canonical("/proc/self/exe", ec);
    return ec ? std::filesystem::path() : p.parent_path();
#else
    return {};
#endif
}

const char* workerFileName()
{
    return "jitkc-worker";
}

std::vector<uint64_t> childProcesses()
{
    std::vector<uint64_t> out;
#if defined(__linux__)
    const pid_t self = ::getpid();
    DIR* d = ::opendir("/proc");
    if(d == nullptr)
    {
        return out;
    }
    while(dirent* e = ::readdir(d))
    {
        char* end = nullptr;
        long pid = std::strtol(e->d_name, &end, 10);
        if((end == nullptr) || ((*end) != 0) || pid <= 0)
        {
            continue;
        }
        const std::string path = std::string("/proc/") + e->d_name + "/stat";
        FILE* f = std::fopen(path.c_str(), "r");
        if(f == nullptr)
        {
            continue;
        }
        std::array<char, 1024> buf{};
        const size_t n = std::fread(buf.data(), 1, buf.size() - 1, f);
        std::fclose(f);
        buf[n] = 0;
        const char* rp = std::strrchr(buf.data(), ')');
        char state = 0;
        long ppid = 0;
        if((rp != nullptr) && std::sscanf(rp + 1, " %c %ld", &state, &ppid) == 2 && ppid == self)
        {
            out.push_back(static_cast<uint64_t>(pid));
        }
    }
    ::closedir(d);
#endif
    return out;
}

// ---- worker side ----------------------------------------------------------------------------

namespace
{
int gChannel = -1;
}

void workerSetup(const WorkerArgs& args)
{
    const int keep = static_cast<int>(args.channel);
    gChannel = keep;
    // stdout is the log: whatever a library prints there goes where stderr goes. The spawn already
    // made fd 1 a copy of stderr; this also covers a worker started some other way.
    std::fflush(stdout);
    ::dup2(2, 1);
    // Close every inherited descriptor but stdio and the channel, when the host could not do it in
    // the spawn (no posix_spawn closefrom). Not by default: by the time main runs, the worker's own
    // runtime may hold descriptors (ld.so's LD_DEBUG_OUTPUT file, for one), and closing them lets a
    // later file (lld's temp object) reuse the number under the writer's feet.
    if(args.closeInheritedFds)
    {
#if defined(__linux__) && defined(SYS_close_range)
        if(keep > 3)
        {
            ::syscall(SYS_close_range, 3u, static_cast<unsigned>(keep - 1), 0u);
        }
        ::syscall(SYS_close_range, static_cast<unsigned>(std::max(keep + 1, 3)), ~0u, 0u);
#else
        long maxFd = ::sysconf(_SC_OPEN_MAX);
        if(maxFd < 0 || maxFd > 65536)
        {
            maxFd = 65536;
        }
        for(int fd = 3; fd < maxFd; ++fd)
        {
            if(fd != keep)
            {
                ::close(fd);
            }
        }
#endif
    }
    // None in a sanitizer build of the worker (core/sanitizers.h), whatever the host asked for.
    if(const uint64_t cap = effectiveMemoryCap(args.memoryCapBytes); cap != 0u)
    {
        const rlimit lim{.rlim_cur = cap, .rlim_max = cap};
        ::setrlimit(RLIMIT_AS, &lim);
    }
    // No core files from a crashing worker (a JIT host must not fill the disk; dumping also takes
    // hundreds of ms). JITKC_WORKER_CORE=1 keeps the inherited limit for debugging, outside secure execution.
    if(!workerCoreRequested(isSecureExecution()))
    {
        const rlimit none{.rlim_cur = 0, .rlim_max = 0};
        ::setrlimit(RLIMIT_CORE, &none);
    }
    // Host death: the host holds the other end of the channel, and nothing else does. When it closes
    // (the host exited, crashed or was killed, whatever thread spawned us) the worker ends at once,
    // even in the middle of a compile. The watchdog asks only for hang-up, so pending requests never
    // wake it and it never reads. (PR_SET_PDEATHSIG is not used: it fires when the spawning *thread*
    // exits, which in a host's thread pool is not the host dying.)
    std::thread([keep] {
        for(;;)
        {
#if defined(POLLRDHUP)
            pollfd pf{.fd = keep, .events = POLLRDHUP, .revents = 0};
#else
            pollfd pf{keep, 0, 0};
#endif
            const int r = ::poll(&pf, 1, -1);
            if(r < 0 && errno == EINTR)
            {
                continue;
            }
            if(r < 0 || (pf.revents & (POLLHUP | POLLERR | POLLNVAL)))
            {
                ::_exit(0);
            }
#if defined(POLLRDHUP)
            if(pf.revents & POLLRDHUP)
            {
                ::_exit(0);
            }
#endif
        }
    }).detach();
}

bool readChannel(uint8_t* p, size_t n)
{
    while(n > 0)
    {
        const ssize_t g = ::recv(gChannel, p, n, 0);
        if(g == 0)
        {
            return false;
        }
        if(g < 0)
        {
            if(errno == EINTR)
            {
                continue;
            }
            return false;
        }
        p += g;
        n -= static_cast<size_t>(g);
    }
    return true;
}

bool writeChannel(const uint8_t* p, size_t n)
{
    while(n > 0)
    {
        const ssize_t w = ::send(gChannel, p, n, MSG_NOSIGNAL);
        if(w < 0)
        {
            if(errno == EINTR)
            {
                continue;
            }
            return false;
        }
        p += w;
        n -= static_cast<size_t>(w);
    }
    return true;
}

std::vector<std::filesystem::path> workerDllDirectories(const char* relativeDirs)
{
    (void)relativeDirs;
    return {};
}

std::string loadWorkerLibraries(const char* names, const char* relativeDirs)
{
    (void)names; // the dynamic linker finds them through the worker's RUNPATH
    (void)relativeDirs;
    return {};
}

std::string loadWorkerLibrariesFrom(const char* names,
                                    const std::vector<std::string>& imported,
                                    const std::vector<std::filesystem::path>& dirs)
{
    (void)names;
    (void)imported;
    (void)dirs;
    return {};
}

void quickExit(int code)
{
    ::_exit(code);
}

uint64_t maxRssKb()
{
    rusage ru{};
    if(::getrusage(RUSAGE_SELF, &ru) != 0)
    {
        return 0;
    }
    return static_cast<uint64_t>(ru.ru_maxrss); // KiB on Linux
}

const char* memorySizeName()
{
    return "address space";
}

uint64_t addressSpaceKb()
{
#if defined(__linux__)
    // /proc/self/statm: "size resident shared ..." in pages; read without allocating.
    const int fd = ::open("/proc/self/statm", O_RDONLY | O_CLOEXEC);
    if(fd < 0)
    {
        return 0;
    }
    std::array<char, 128> buf{};
    const ssize_t n = ::read(fd, buf.data(), buf.size() - 1);
    ::close(fd);
    if(n <= 0)
    {
        return 0;
    }
    const unsigned long long pages = std::strtoull(buf.data(), nullptr, 10);
    return pages * static_cast<uint64_t>(::sysconf(_SC_PAGESIZE)) / 1024;
#else
    return 0;
#endif
}

std::string capOwnMemory(uint64_t bytes)
{
    rlimit cur{};
    if(::getrlimit(RLIMIT_AS, &cur) != 0)
    {
        return std::string("getrlimit: ") + std::strerror(errno);
    }
    // The soft limit only, and never above the hard one: a child (a compile worker) may still set its own
    // cap above this process's, up to the inherited hard limit.
    const rlim_t cap = (cur.rlim_max != RLIM_INFINITY && cur.rlim_max < bytes)
                           ? cur.rlim_max
                           : static_cast<rlim_t>(bytes);
    const rlimit lim{.rlim_cur = cap, .rlim_max = cur.rlim_max};
    if(::setrlimit(RLIMIT_AS, &lim) != 0)
    {
        return std::string("setrlimit(RLIMIT_AS): ") + std::strerror(errno);
    }
    return {};
}

uint64_t currentPid()
{
    return static_cast<uint64_t>(::getpid());
}

#else
// =============================================================================================
// Windows (syntax-checked against the Windows SDK; not run)
// =============================================================================================

namespace
{

constexpr DWORD KILLED_BY_HOST_CODE = 0xB0C0DEADu;

std::wstring quoteArg(const std::wstring& a)
{
    // CommandLineToArgvW quoting: backslashes double only before a quote.
    std::wstring q = L"\"";
    size_t slashes = 0;
    for(const wchar_t c : a)
    {
        if(c == L'\\')
        {
            ++slashes;
            continue;
        }
        if(c == L'"')
        {
            q.append(slashes * 2 + 1, L'\\');
        }
        else
        {
            q.append(slashes, L'\\');
        }
        slashes = 0;
        q.push_back(c);
    }
    q.append(slashes * 2, L'\\');
    q.push_back(L'"');
    return q;
}

ExitStatus fromExitCode(DWORD code, bool killed)
{
    ExitStatus s;
    s.known = true;
    s.code = static_cast<int>(code);
    s.killedByHost = killed || code == KILLED_BY_HOST_CODE;
    // abort(): the MSVC runtime exits with 3, unless an LLVM in the process has installed its SIGABRT
    // handler (sys::DisableSystemDialogsOnCrash), which traps instead: STATUS_BREAKPOINT.
    constexpr DWORD BREAKPOINT_EXCEPTION_CODE = 0x80000003u;
    s.abort = code == 3 || code == BREAKPOINT_EXCEPTION_CODE;
    const bool exception = code >= 0xC0000000u || code == BREAKPOINT_EXCEPTION_CODE;
    std::array<char, 64> buf{};
    if(exception)
    {
        std::snprintf(
            buf.data(), buf.size(), "exception 0x%08lx", static_cast<unsigned long>(code));
    }
    else
    {
        std::snprintf(buf.data(), buf.size(), "exit code %lu", static_cast<unsigned long>(code));
    }
    s.text = buf.data();
    s.signaled = exception;
    return s;
}

class WinChild final : public Child
{
public:
    WinChild(HANDLE process, DWORD pid, HANDLE job, HANDLE channel)
        : _process(process)
        , _pid(pid)
        , _job(job)
        , _channel(channel)
        , _event(CreateEventW(nullptr, TRUE, FALSE, nullptr))
    {
    }
    ~WinChild() override
    {
        if(!_reaped)
        {
            reap(std::chrono::milliseconds(1000));
        }
        closeChannel();
        if(_event != nullptr)
        {
            CloseHandle(_event);
        }
        if(_process != nullptr)
        {
            CloseHandle(_process);
        }
        if(_job != nullptr)
        {
            CloseHandle(_job); // KILL_ON_JOB_CLOSE ends anything still running
        }
    }
    uint64_t pid() const override
    {
        return _pid;
    }

    Io write(const uint8_t* p, size_t n, Clock::time_point deadline) override
    {
        return transfer(true, const_cast<uint8_t*>(p), n, deadline);
    }
    Io read(uint8_t* p, size_t n, Clock::time_point deadline) override
    {
        return transfer(false, p, n, deadline);
    }

    ExitStatus kill() override
    {
        if(_reaped)
        {
            return _status;
        }
        TerminateJobObject(_job, KILLED_BY_HOST_CODE);
        WaitForSingleObject(_process, INFINITE);
        return finish(true);
    }

    ExitStatus reap(std::chrono::milliseconds grace) override
    {
        if(_reaped)
        {
            return _status;
        }
        closeChannel(); // EOF on the worker's channel: a healthy worker exits at once
        if(WaitForSingleObject(_process, static_cast<DWORD>(grace.count())) == WAIT_OBJECT_0)
        {
            return finish(false);
        }
        return kill();
    }

private:
    // One request or reply at a time (the pool never shares a worker), so one event serves both directions.
    Io transfer(bool writing, uint8_t* p, size_t n, Clock::time_point deadline)
    {
        if(_channel == nullptr || _event == nullptr)
        {
            return Io::CLOSED;
        }
        while(n > 0)
        {
            OVERLAPPED ov{};
            ResetEvent(_event);
            ov.hEvent = _event;
            const DWORD chunk = n > (1u << 30) ? (1u << 30) : static_cast<DWORD>(n);
            DWORD done = 0;
            const BOOL ok = writing ? WriteFile(_channel, p, chunk, nullptr, &ov)
                                    : ReadFile(_channel, p, chunk, nullptr, &ov);
            if(ok == FALSE && GetLastError() != ERROR_IO_PENDING)
            {
                const DWORD e = GetLastError();
                return (e == ERROR_BROKEN_PIPE || e == ERROR_NO_DATA
                        || e == ERROR_PIPE_NOT_CONNECTED)
                           ? Io::CLOSED
                           : Io::IO_ERROR;
            }
            if(WaitForSingleObject(_event, static_cast<DWORD>(remainingMs(deadline)))
               != WAIT_OBJECT_0)
            {
                CancelIoEx(_channel, &ov);
                GetOverlappedResult(_channel, &ov, &done, TRUE);
                return Io::TIMEOUT;
            }
            if(GetOverlappedResult(_channel, &ov, &done, FALSE) == FALSE)
            {
                const DWORD e = GetLastError();
                return (e == ERROR_BROKEN_PIPE || e == ERROR_NO_DATA
                        || e == ERROR_PIPE_NOT_CONNECTED)
                           ? Io::CLOSED
                           : Io::IO_ERROR;
            }
            if(done == 0 && !writing)
            {
                return Io::CLOSED;
            }
            p += done;
            n -= done;
        }
        return Io::OK;
    }
    ExitStatus finish(bool killed)
    {
        DWORD code = 0;
        GetExitCodeProcess(_process, &code);
        _reaped = true;
        _status = fromExitCode(code, killed);
        closeChannel();
        return _status;
    }
    void closeChannel()
    {
        if(_channel != nullptr)
        {
            CloseHandle(_channel);
        }
        _channel = nullptr;
    }

    HANDLE _process;
    DWORD _pid;
    HANDLE _job;
    HANDLE _channel;
    HANDLE _event;
    bool _reaped = false;
    ExitStatus _status;
};

std::string lastError(const char* what)
{
    return std::string(what) + " failed (error " + std::to_string(GetLastError()) + ")";
}

std::string toUtf8(const wchar_t* w, size_t n)
{
    if(n == 0)
    {
        return {};
    }
    const int len
        = WideCharToMultiByte(CP_UTF8, 0, w, static_cast<int>(n), nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<size_t>(len > 0 ? len : 0), '\0');
    if(len > 0)
    {
        WideCharToMultiByte(CP_UTF8, 0, w, static_cast<int>(n), s.data(), len, nullptr, nullptr);
    }
    return s;
}

std::wstring toWide(const std::string& s)
{
    if(s.empty())
    {
        return {};
    }
    const int len
        = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(len > 0 ? len : 0), L'\0');
    if(len > 0)
    {
        MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), len);
    }
    return w;
}

HANDLE gChannel = nullptr; // worker side

// If this host process already loaded the ROCm HIP runtime DLL (never calls LoadLibrary), return
// its SDK root so split-wheel installs can locate comgr and LLVM-C.dll without ROCM_PATH.
std::filesystem::path hostHipSdkRoot()
{
    for(const std::string& name : jitkc::hip::runtimeLibraryNames())
    {
        const std::wstring dll(name.begin(), name.end()); // ASCII
        const HMODULE mod = GetModuleHandleW(dll.c_str());
        if(mod == nullptr)
        {
            continue;
        }
        std::wstring buf(MAX_PATH, L'\0');
        for(;;)
        {
            const DWORD n = GetModuleFileNameW(mod, buf.data(), static_cast<DWORD>(buf.size()));
            if(n == 0)
            {
                buf.clear();
                break;
            }
            if(n < buf.size())
            {
                buf.resize(n);
                break;
            }
            buf.resize(buf.size() * 2);
        }
        if(!buf.empty())
        {
            if(const std::filesystem::path root
               = sdkRootFromHipModulePath(std::filesystem::path(buf));
               !root.empty())
            {
                return root;
            }
        }
    }
    return {};
}

} // namespace

std::vector<std::string> workerEnvironment()
{
    std::vector<std::string> host;
    if(wchar_t* block = GetEnvironmentStringsW())
    {
        for(const wchar_t* e = block; *e != L'\0'; e += wcslen(e) + 1)
        {
            host.push_back(toUtf8(e, wcslen(e)));
        }
        FreeEnvironmentStringsW(block);
    }
    std::vector<std::string> env = buildWorkerEnvironment(host, isSecureExecution());
    if(const std::filesystem::path sdk = hostHipSdkRoot(); !sdk.empty())
    {
        setEnvironmentEntry(env, "JITKC_HOST_ROCM_PATH", pathToUtf8(sdk).c_str());
        std::ranges::sort(env, [](const std::string& a, const std::string& b) {
            return upper(envName(a)) < upper(envName(b));
        });
    }
    return env;
}

std::unique_ptr<Child> spawn(const SpawnOptions& opts, std::string& err)
{
    static volatile LONG s_counter = 0;
    const std::wstring name = L"\\\\.\\pipe\\jitkc-worker-" + std::to_wstring(GetCurrentProcessId())
                              + L"-" + std::to_wstring(InterlockedIncrement(&s_counter)) + L"-"
                              + std::to_wstring(GetTickCount64());
    // The channel: one duplex byte pipe. The host end is overlapped (deadlines) and never inheritable;
    // the worker's end is synchronous and inheritable, and it, NUL (stdin) and the host's stderr
    // (stdout and stderr) are the only handles the worker inherits (PROC_THREAD_ATTRIBUTE_HANDLE_LIST),
    // so no other inheritable host handle leaks into it.
    HANDLE hostEnd = CreateNamedPipeW(
        name.c_str(),
        PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED | FILE_FLAG_FIRST_PIPE_INSTANCE,
        PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
        1,
        1 << 16,
        1 << 16,
        0,
        nullptr);
    SECURITY_ATTRIBUTES sa{.nLength = sizeof(SECURITY_ATTRIBUTES),
                           .lpSecurityDescriptor = nullptr,
                           .bInheritHandle = TRUE};
    HANDLE childEnd = hostEnd != INVALID_HANDLE_VALUE ? CreateFileW(name.c_str(),
                                                                    GENERIC_READ | GENERIC_WRITE,
                                                                    0,
                                                                    &sa,
                                                                    OPEN_EXISTING,
                                                                    FILE_ATTRIBUTE_NORMAL,
                                                                    nullptr)
                                                      : INVALID_HANDLE_VALUE;
    HANDLE nul = CreateFileW(L"NUL",
                             GENERIC_READ | GENERIC_WRITE,
                             FILE_SHARE_READ | FILE_SHARE_WRITE,
                             &sa,
                             OPEN_EXISTING,
                             FILE_ATTRIBUTE_NORMAL,
                             nullptr);
    HANDLE childErr = nullptr;
    HANDLE stdErr = GetStdHandle(STD_ERROR_HANDLE);
    if(stdErr != nullptr && stdErr != INVALID_HANDLE_VALUE)
    {
        DuplicateHandle(GetCurrentProcess(),
                        stdErr,
                        GetCurrentProcess(),
                        &childErr,
                        0,
                        TRUE,
                        DUPLICATE_SAME_ACCESS);
    }
    HANDLE job = nullptr;
    LPPROC_THREAD_ATTRIBUTE_LIST attrs = nullptr;
    PROCESS_INFORMATION pi{};
    const auto cleanup = [&](bool all) {
        for(HANDLE h : {childEnd, nul})
        {
            if(h != INVALID_HANDLE_VALUE)
            {
                CloseHandle(h);
            }
        }
        if(childErr != nullptr)
        {
            CloseHandle(childErr);
        }
        if(attrs != nullptr)
        {
            DeleteProcThreadAttributeList(attrs);
            HeapFree(GetProcessHeap(), 0, attrs);
        }
        if(all)
        {
            if(hostEnd != INVALID_HANDLE_VALUE)
            {
                CloseHandle(hostEnd);
            }
            if(job != nullptr)
            {
                CloseHandle(job);
            }
            if(pi.hProcess != nullptr)
            {
                TerminateProcess(pi.hProcess, KILLED_BY_HOST_CODE);
                CloseHandle(pi.hProcess);
            }
            if(pi.hThread != nullptr)
            {
                CloseHandle(pi.hThread);
            }
        }
    };
    if(hostEnd == INVALID_HANDLE_VALUE || childEnd == INVALID_HANDLE_VALUE
       || nul == INVALID_HANDLE_VALUE)
    {
        err = lastError("CreateNamedPipeW/CreateFileW");
        cleanup(true);
        return nullptr;
    }
    {
        // The worker's end is connected already (it opened the only instance); confirm it on the host end.
        OVERLAPPED ov{};
        ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        const bool ok = ov.hEvent != nullptr && ConnectNamedPipe(hostEnd, &ov) != FALSE;
        const DWORD e = ok ? ERROR_PIPE_CONNECTED : GetLastError();
        if(ov.hEvent != nullptr)
        {
            CloseHandle(ov.hEvent);
        }
        if(e != ERROR_PIPE_CONNECTED)
        {
            SetLastError(e);
            err = lastError("ConnectNamedPipe");
            cleanup(true);
            return nullptr;
        }
    }

    // Job: memory cap per process, kill everything when the host's job handle closes (the host
    // exits or dies), no error dialogs on a crash.
    job = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
    li.BasicLimitInformation.LimitFlags
        = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION;
    if(opts.memoryCapBytes != 0)
    {
        li.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_PROCESS_MEMORY;
        li.ProcessMemoryLimit = static_cast<SIZE_T>(opts.memoryCapBytes);
    }
    if(job == nullptr
       || SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof(li)) == FALSE)
    {
        err = lastError("CreateJobObjectW/SetInformationJobObject");
        cleanup(true);
        return nullptr;
    }

    SIZE_T size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
    attrs = static_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(HeapAlloc(GetProcessHeap(), 0, size));
    // Each handle once (the list rejects duplicates).
    std::array<HANDLE, 3> inherit = {childEnd, nul, childErr};
    const DWORD inheritCount = childErr != nullptr ? 3 : 2;
    if(attrs == nullptr || InitializeProcThreadAttributeList(attrs, 1, 0, &size) == FALSE
       || UpdateProcThreadAttribute(attrs,
                                    0,
                                    PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                    static_cast<void*>(inherit.data()),
                                    inheritCount * sizeof(HANDLE),
                                    nullptr,
                                    nullptr)
              == FALSE)
    {
        err = lastError("InitializeProcThreadAttributeList");
        cleanup(true);
        return nullptr;
    }
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof(si);
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = nul;
    si.StartupInfo.hStdOutput
        = childErr != nullptr ? childErr : nul; // stray output goes to the log
    si.StartupInfo.hStdError = childErr != nullptr ? childErr : nul;
    si.lpAttributeList = attrs;

    // The environment block: UTF-16 NAME=value strings, sorted, double-NUL terminated.
    std::wstring envBlock;
    for(const std::string& e : workerEnvironment())
    {
        envBlock += toWide(e);
        envBlock.push_back(L'\0');
    }
    if(envBlock.empty())
    {
        envBlock.push_back(L'\0');
    }
    envBlock.push_back(L'\0');

    const std::wstring exe = opts.exe.wstring();
    std::wstring cmd = quoteArg(exe) + L" --channel="
                       + std::to_wstring(reinterpret_cast<uintptr_t>(childEnd)) + L" --memory-cap="
                       + std::to_wstring(opts.memoryCapBytes);
    if(CreateProcessW(exe.c_str(),
                      cmd.data(),
                      nullptr,
                      nullptr,
                      TRUE,
                      CREATE_SUSPENDED | EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW
                          | CREATE_UNICODE_ENVIRONMENT,
                      envBlock.data(),
                      nullptr,
                      &si.StartupInfo,
                      &pi)
       == FALSE)
    {
        err = lastError("CreateProcessW");
        cleanup(true);
        return nullptr;
    }
    // Into the job before it runs a single instruction.
    if(AssignProcessToJobObject(job, pi.hProcess) == FALSE)
    {
        err = lastError("AssignProcessToJobObject");
        cleanup(true);
        return nullptr;
    }
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    pi.hThread = nullptr;
    HANDLE process = pi.hProcess;
    pi.hProcess = nullptr;
    cleanup(false);
    return std::make_unique<WinChild>(process, pi.dwProcessId, job, hostEnd);
}

std::filesystem::path moduleDirectory()
{
    HMODULE h = nullptr;
    if(GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                              | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          reinterpret_cast<LPCWSTR>(&moduleDirectory),
                          &h)
       == FALSE)
    {
        return {};
    }
    std::wstring buf(MAX_PATH, L'\0');
    for(;;)
    {
        const DWORD n = GetModuleFileNameW(h, buf.data(), static_cast<DWORD>(buf.size()));
        if(n == 0)
        {
            return {};
        }
        if(n < buf.size())
        {
            buf.resize(n);
            break;
        }
        buf.resize(buf.size() * 2);
    }
    return std::filesystem::path(buf).parent_path();
}

std::filesystem::path executableDirectory()
{
    std::wstring buf(MAX_PATH, L'\0');
    for(;;)
    {
        const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
        if(n == 0)
        {
            return {};
        }
        if(n < buf.size())
        {
            buf.resize(n);
            break;
        }
        buf.resize(buf.size() * 2);
    }
    return std::filesystem::path(buf).parent_path();
}

const char* workerFileName()
{
    return "jitkc-worker.exe";
}

std::vector<uint64_t> childProcesses()
{
    return {};
}

// ---- worker side ----------------------------------------------------------------------------

std::vector<std::filesystem::path> workerDllDirectories(const char* relativeDirs)
{
    std::wstring self(MAX_PATH, L'\0');
    for(;;)
    {
        const DWORD n = GetModuleFileNameW(nullptr, self.data(), static_cast<DWORD>(self.size()));
        if(n == 0)
        {
            self.clear();
            break;
        }
        if(n < self.size())
        {
            self.resize(n);
            break;
        }
        self.resize(self.size() * 2);
    }
    const std::filesystem::path selfDir
        = self.empty() ? std::filesystem::path{} : std::filesystem::path(self).parent_path();
    std::vector<std::filesystem::path> envRoots;
    for(const char* v : {"JITKC_ROCM_PATH", "ROCM_PATH", "HIP_PATH"})
    {
        if(const auto r = jitkc::getEnv(v); r && !r->empty())
        {
            envRoots.emplace_back(pathFromUtf8(*r));
        }
    }
    std::vector<std::filesystem::path> fallbackRoots;
    if(const auto r = jitkc::getEnv("JITKC_HOST_ROCM_PATH"); r && !r->empty())
    {
        fallbackRoots.emplace_back(pathFromUtf8(*r));
    }
#ifdef JITKC_DEFAULT_DLL_DIRS
    const char* const defaultDirs = JITKC_DEFAULT_DLL_DIRS;
#else
    const char* const defaultDirs = "";
#endif
    return resolveWorkerDllDirectories(selfDir, envRoots, relativeDirs, defaultDirs, fallbackRoots);
}

namespace
{
// The DLL names in this executable's delay-import table, upper-cased.
std::vector<std::string> delayImportedDlls()
{
    std::vector<std::string> out;
    const auto* base = reinterpret_cast<const uint8_t*>(GetModuleHandleW(nullptr));
    if(base == nullptr)
    {
        return out;
    }
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    if(dos->e_magic != IMAGE_DOS_SIGNATURE)
    {
        return out;
    }
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
    if(nt->Signature != IMAGE_NT_SIGNATURE
       || nt->OptionalHeader.NumberOfRvaAndSizes <= IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT)
    {
        return out;
    }
    const IMAGE_DATA_DIRECTORY& dir
        = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT];
    if(dir.VirtualAddress == 0 || dir.Size == 0)
    {
        return out;
    }
    for(const auto* d
        = reinterpret_cast<const IMAGE_DELAYLOAD_DESCRIPTOR*>(base + dir.VirtualAddress);
        d->DllNameRVA != 0;
        ++d)
    {
        out.push_back(upper(reinterpret_cast<const char*>(base + d->DllNameRVA)));
    }
    return out;
}
} // namespace

std::string loadWorkerLibrariesFrom(const char* names,
                                    const std::vector<std::string>& imported,
                                    const std::vector<std::filesystem::path>& dirs)
{
    const std::string list = names != nullptr ? names : "";
    size_t start = 0;
    while(start < list.size())
    {
        size_t semi = list.find_first_of(",;", start);
        if(semi == std::string::npos)
        {
            semi = list.size();
        }
        const std::string dll = list.substr(start, semi - start);
        start = semi + 1;
        if(dll.empty() || std::ranges::find(imported, upper(dll)) == imported.end())
        {
            continue;
        }
        bool loaded = false;
        for(const auto& d : dirs)
        {
            const std::filesystem::path full = d / toWide(dll);
            std::error_code ec;
            if(!std::filesystem::is_regular_file(full, ec))
            {
                continue;
            }
            // By absolute path; its own dependencies resolve from its directory, then the default dirs.
            if(LoadLibraryExW(full.wstring().c_str(),
                              nullptr,
                              LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS
                                  | LOAD_LIBRARY_SEARCH_USER_DIRS)
               != nullptr)
            {
                loaded = true;
                break;
            }
            return lastError(("LoadLibraryExW " + pathToUtf8(full)).c_str());
        }
        if(!loaded)
        {
            std::string searched;
            for(const auto& d : dirs)
            {
                searched += (searched.empty() ? "" : "; ") + pathToUtf8(d);
            }
            std::string msg = dll;
            msg.append(" not found (searched: ")
                .append(searched.empty() ? "nothing" : searched)
                .append(
                    "); put it beside this executable or set JITKC_ROCM_PATH / ROCM_PATH to the "
                    "SDK root");
            return msg;
        }
    }
    return {};
}

std::string loadWorkerLibraries(const char* names, const char* relativeDirs)
{
    // No PATH, no current directory, no application-directory-of-the-host: the system directories and
    // the directories added here only, for this process's every later LoadLibrary (delay-load included).
    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_USER_DIRS);
    // Only the listed DLLs this executable really delay-imports are required (one that links no code that
    // calls a listed DLL does not need it present).
    const std::vector<std::string> imported = delayImportedDlls();
    const std::vector<std::filesystem::path> dirs = workerDllDirectories(relativeDirs);
    for(const auto& d : dirs)
    {
        AddDllDirectory(d.wstring().c_str());
    }
    return loadWorkerLibrariesFrom(names, imported, dirs);
}

void workerSetup(const WorkerArgs& args)
{
    // Handles: the host passed exactly the channel, NUL and stderr (PROC_THREAD_ATTRIBUTE_HANDLE_LIST).
    // Host death: the Job Object's kill-on-close. Memory cap: the job (Windows has no per-process
    // self-limit).
    gChannel = std::bit_cast<HANDLE>(static_cast<uintptr_t>(args.channel));
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    // stdout is the log (the host already made it stderr; this covers a worker started otherwise).
    HANDLE err = GetStdHandle(STD_ERROR_HANDLE);
    if(err != nullptr && err != INVALID_HANDLE_VALUE)
    {
        SetStdHandle(STD_OUTPUT_HANDLE, err);
    }
    std::fflush(stdout);
    if(_fileno(stderr) >= 0 && _fileno(stdout) >= 0)
    {
        _dup2(_fileno(stderr), _fileno(stdout));
    }
}

bool readChannel(uint8_t* p, size_t n)
{
    while(n > 0)
    {
        DWORD got = 0;
        if(ReadFile(gChannel, p, n > (1u << 30) ? (1u << 30) : static_cast<DWORD>(n), &got, nullptr)
               == FALSE
           || got == 0)
        {
            return false;
        }
        p += got;
        n -= got;
    }
    return true;
}

bool writeChannel(const uint8_t* p, size_t n)
{
    while(n > 0)
    {
        DWORD put = 0;
        if(WriteFile(
               gChannel, p, n > (1u << 30) ? (1u << 30) : static_cast<DWORD>(n), &put, nullptr)
           == FALSE)
        {
            return false;
        }
        p += put;
        n -= put;
    }
    return true;
}

void quickExit(int code)
{
    TerminateProcess(GetCurrentProcess(), static_cast<UINT>(code));
    for(;;)
    {
    }
}

uint64_t maxRssKb()
{
    PROCESS_MEMORY_COUNTERS pmc{};
    if(!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
    {
        return 0;
    }
    return static_cast<uint64_t>(pmc.PeakWorkingSetSize / 1024);
}

const char* memorySizeName()
{
    return "private commit"; // a Job Object's process memory limit counts committed private memory
}

uint64_t addressSpaceKb()
{
    PROCESS_MEMORY_COUNTERS pmc{};
    if(!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
    {
        return 0;
    }
    return static_cast<uint64_t>(pmc.PagefileUsage / 1024); // private commit
}

std::string capOwnMemory(uint64_t bytes)
{
    // A job of its own with a per-process memory limit (jobs nest: the workers this process starts get
    // their own job with the worker cap inside it). The handle stays open for the process's lifetime.
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
    li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
    li.ProcessMemoryLimit = static_cast<SIZE_T>(bytes);
    if(!job || !SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof(li))
       || !AssignProcessToJobObject(job, GetCurrentProcess()))
    {
        return lastError("capOwnMemory: job object");
    }
    return {};
}

uint64_t currentPid()
{
    return GetCurrentProcessId();
}

#endif

// ---- both ---------------------------------------------------------------------------------

std::string parseWorkerArgs(int argc, char** argv, WorkerArgs& out)
{
    for(int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        const auto num = [&](const char* prefix, uint64_t& v) -> bool {
            const size_t n = std::strlen(prefix);
            if(a.compare(0, n, prefix) != 0)
            {
                return false;
            }
            char* end = nullptr;
            v = std::strtoull(a.c_str() + n, &end, 10);
            return end && *end == 0 && a.size() > n;
        };
        uint64_t v = 0;
        if(num("--memory-cap=", v))
        {
            out.memoryCapBytes = v;
        }
        else if(num("--channel=", v))
        {
#if !defined(_WIN32)
            if(v < 3 || v > 1023)
            { // never stdio: the channel is a descriptor of its own
                return "bad --channel '" + a + "'";
            }
#endif
            out.channel = v;
            out.haveChannel = true;
        }
        else if(a == "--close-inherited-fds")
        {
            out.closeInheritedFds = true;
        }
        else
        {
            return "unknown argument '" + a + "'";
        }
    }
    if(!out.haveChannel)
    {
        return "no --channel";
    }
    return {};
}

} // namespace jitkc::worker::proc
