// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// Process helpers for the worker tests (tests/worker/test_worker.cpp), POSIX and Windows: environment,
// this executable's path, whether a process is gone, this process's live children, spawning a copy of this
// test with its stdout on a pipe, killing a process, and checking that a worker did not inherit a handle.
// The POSIX branch is what the Linux suite always ran; the Windows branch is built and run only on Windows.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <stdlib.h>
#include <tlhelp32.h>
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

#include "worker/process.h"

namespace jitkc_test_platform
{

namespace fs = std::filesystem;

inline void setEnv(const char* name, const char* value)
{
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    ::setenv(name, value, 1);
#endif
}

inline void unsetEnv(const char* name)
{
#if defined(_WIN32)
    _putenv_s(name, ""); // an empty value removes the variable
#else
    ::unsetenv(name);
#endif
}

// "jitkc-worker" -> "jitkc-worker.exe" on Windows.
inline std::string exeName(const std::string& base)
{
#if defined(_WIN32)
    return base + ".exe";
#else
    return base;
#endif
}

inline fs::path selfExe()
{
#if defined(_WIN32)
    std::wstring buf(32768, L'\0');
    DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    buf.resize(n);
    return fs::path(buf);
#else
    return fs::read_symlink("/proc/self/exe");
#endif
}

// True once the process has exited (a zombie not yet reaped counts as exited).
inline bool processGone(uint64_t pid)
{
#if defined(_WIN32)
    HANDLE h = OpenProcess(
        SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
    if(!h)
        return GetLastError() == ERROR_INVALID_PARAMETER; // no such process
    const bool gone = WaitForSingleObject(h, 0) == WAIT_OBJECT_0;
    CloseHandle(h);
    return gone;
#else
    const pid_t p = static_cast<pid_t>(pid);
    if(::kill(p, 0) != 0 && errno == ESRCH)
        return true;
    // A zombie whose parent has not reaped it yet has exited too. The process can be reaped between
    // kill() and this read, which then fails with ESRCH (libstdc++ throws it from the read): that also means it is gone.
    std::string st;
    try
    {
        std::ifstream f("/proc/" + std::to_string(pid) + "/stat", std::ios::binary);
        st.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    catch(const std::ios_base::failure&)
    {
        return true;
    }
    if(st.empty())
        return true;
    const char* rp = std::strrchr(st.c_str(), ')');
    return rp && rp[1] == ' ' && rp[2] == 'Z';
#endif
}

// This process's child processes (leak checks). Linux: the library's own /proc scan, zombies included.
// Windows: live processes whose parent id is this process and that started after it (a parent id can
// be reused once its process is gone).
inline std::vector<uint64_t> childProcesses()
{
#if defined(_WIN32)
    std::vector<uint64_t> out;
    FILETIME selfCreated, x1, x2, x3;
    GetProcessTimes(GetCurrentProcess(), &selfCreated, &x1, &x2, &x3);
    const DWORD self = GetCurrentProcessId();
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if(snap == INVALID_HANDLE_VALUE)
        return out;
    PROCESSENTRY32W e{};
    e.dwSize = sizeof(e);
    for(BOOL ok = Process32FirstW(snap, &e); ok; ok = Process32NextW(snap, &e))
    {
        if(e.th32ParentProcessID != self)
            continue;
        HANDLE h
            = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, e.th32ProcessID);
        if(!h)
            continue;
        FILETIME created, a, b, c;
        const bool mine = GetProcessTimes(h, &created, &a, &b, &c)
                          && CompareFileTime(&created, &selfCreated) >= 0;
        const bool live = WaitForSingleObject(h, 0) == WAIT_TIMEOUT;
        CloseHandle(h);
        if(mine && live)
            out.push_back(e.th32ProcessID);
    }
    CloseHandle(snap);
    return out;
#else
    return jitkc::worker::proc::childProcesses();
#endif
}

inline void killProcess(uint64_t pid)
{
#if defined(_WIN32)
    if(HANDLE h = OpenProcess(PROCESS_TERMINATE, FALSE, static_cast<DWORD>(pid)))
    {
        TerminateProcess(h, 1);
        CloseHandle(h);
    }
#else
    ::kill(static_cast<pid_t>(pid), SIGKILL);
#endif
}

// A copy of this test (argv[0] = this executable) with its stdout on a pipe; the rest inherited.
class SelfChild
{
public:
    // args: the arguments after the program name.
    bool start(const std::vector<std::string>& args, std::string& err)
    {
        const fs::path self = selfExe();
#if defined(_WIN32)
        SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
        HANDLE w = nullptr;
        if(!CreatePipe(&read_, &w, &sa, 0))
        {
            err = "CreatePipe: " + std::to_string(GetLastError());
            return false;
        }
        SetHandleInformation(read_, HANDLE_FLAG_INHERIT, 0);
        std::wstring cmd = L"\"" + self.wstring() + L"\"";
        for(const std::string& a : args)
            cmd += L" \"" + fs::path(a).wstring()
                   + L"\""; // test arguments: no quotes or trailing backslashes
        STARTUPINFOW si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
        si.hStdOutput = w;
        si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
        PROCESS_INFORMATION pi{};
        const BOOL ok = CreateProcessW(self.wstring().c_str(),
                                       cmd.data(),
                                       nullptr,
                                       nullptr,
                                       TRUE,
                                       0,
                                       nullptr,
                                       nullptr,
                                       &si,
                                       &pi);
        CloseHandle(w);
        if(!ok)
        {
            err = "CreateProcessW: " + std::to_string(GetLastError());
            return false;
        }
        CloseHandle(pi.hThread);
        process_ = pi.hProcess;
        pid_ = pi.dwProcessId;
        return true;
#else
        int out[2];
        if(::pipe(out) != 0)
        {
            err = std::strerror(errno);
            return false;
        }
        posix_spawn_file_actions_t fa;
        posix_spawn_file_actions_init(&fa);
        posix_spawn_file_actions_adddup2(&fa, out[1], 1);
        posix_spawn_file_actions_addclose(&fa, out[0]);
        std::vector<std::string> all = {self.string()};
        all.insert(all.end(), args.begin(), args.end());
        std::vector<char*> argv;
        for(auto& s : all)
            argv.push_back(s.data());
        argv.push_back(nullptr);
        pid_t host = -1;
        int rc = ::posix_spawn(&host, all[0].c_str(), &fa, nullptr, argv.data(), environ);
        posix_spawn_file_actions_destroy(&fa);
        ::close(out[1]);
        if(rc != 0)
        {
            ::close(out[0]);
            err = std::strerror(rc);
            return false;
        }
        fd_ = out[0];
        pid_ = static_cast<uint64_t>(host);
        return true;
#endif
    }

    // One line of the child's stdout (without the newline); empty at EOF.
    std::string readLine()
    {
        std::string line;
        char ch;
#if defined(_WIN32)
        DWORD got = 0;
        while(ReadFile(read_, &ch, 1, &got, nullptr) && got == 1 && ch != '\n')
            line += ch;
        if(!line.empty() && line.back() == '\r')
            line.pop_back();
#else
        while(::read(fd_, &ch, 1) == 1 && ch != '\n')
            line += ch;
#endif
        return line;
    }

    // Kills the child the hard way (SIGKILL / TerminateProcess) and reaps it.
    void killAndReap()
    {
#if defined(_WIN32)
        TerminateProcess(process_, 1);
        WaitForSingleObject(process_, INFINITE);
#else
        ::kill(static_cast<pid_t>(pid_), SIGKILL);
        int st = 0;
        ::waitpid(static_cast<pid_t>(pid_), &st, 0);
#endif
    }

    uint64_t pid() const
    {
        return pid_;
    }

    ~SelfChild()
    {
#if defined(_WIN32)
        if(read_)
            CloseHandle(read_);
        if(process_)
            CloseHandle(process_);
#else
        if(fd_ >= 0)
            ::close(fd_);
#endif
    }

private:
    uint64_t pid_ = 0;
#if defined(_WIN32)
    HANDLE read_ = nullptr;
    HANDLE process_ = nullptr;
#else
    int fd_ = -1;
#endif
};

// Handle inheritance. The host opens descriptors / handles a worker must not inherit (POSIX: without
// O_CLOEXEC; Windows: inheritable), starts a worker, and checks what the worker holds.
class LeakProbe
{
public:
    LeakProbe()
    {
#if defined(_WIN32)
        SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
        leak_ = CreateEventW(&sa, TRUE, FALSE, nullptr); // inheritable
        DuplicateHandle(GetCurrentProcess(),
                        GetStdHandle(STD_ERROR_HANDLE),
                        GetCurrentProcess(),
                        &leak2_,
                        0,
                        TRUE,
                        DUPLICATE_SAME_ACCESS); // an inheritable copy of stderr
#else
        leak_ = ::open("/dev/null", O_RDONLY); // deliberately without O_CLOEXEC
        leak2_ = ::dup(2);
#endif
    }
    ~LeakProbe()
    {
#if defined(_WIN32)
        if(leak_)
            CloseHandle(leak_);
        if(leak2_)
            CloseHandle(leak2_);
#else
        ::close(leak_);
        ::close(leak2_);
#endif
    }
    std::string describe() const
    {
#if defined(_WIN32)
        char b[96];
        std::snprintf(b,
                      sizeof(b),
                      "inheritable handles %p (event), %p (stderr copy)",
                      static_cast<void*>(leak_),
                      static_cast<void*>(leak2_));
        return b;
#else
        return "fds " + std::to_string(leak_) + ", " + std::to_string(leak2_)
               + " without O_CLOEXEC";
#endif
    }
    // POSIX: the worker's descriptors must be exactly {0, 1, 2, 3} (stdio + lifeline). Windows: neither
    // probe handle may be open in the worker (the spawn passes an explicit handle list). Fills `what`.
    bool workerClean(uint64_t workerPid, std::string& what) const
    {
#if defined(_WIN32)
        HANDLE w = OpenProcess(PROCESS_DUP_HANDLE, FALSE, static_cast<DWORD>(workerPid));
        if(!w)
        {
            what = "OpenProcess(worker): " + std::to_string(GetLastError());
            return false;
        }
        bool clean = true;
        for(HANDLE mine : {leak_, leak2_})
        {
            // The same handle value in the worker naming the same kernel object = inherited.
            HANDLE dup = nullptr;
            if(DuplicateHandle(w, mine, GetCurrentProcess(), &dup, 0, FALSE, DUPLICATE_SAME_ACCESS))
            {
                const bool same = CompareObjectHandles(dup, mine);
                CloseHandle(dup);
                char b[64];
                std::snprintf(b,
                              sizeof(b),
                              "%p:%s ",
                              static_cast<void*>(mine),
                              same ? "INHERITED" : "other-object");
                what += b;
                clean = clean && !same;
            }
            else
            {
                char b[64];
                std::snprintf(b, sizeof(b), "%p:absent ", static_cast<void*>(mine));
                what += b;
            }
        }
        CloseHandle(w);
        return clean;
#else
        std::vector<int> fds;
        for(const auto& e : fs::directory_iterator("/proc/" + std::to_string(workerPid) + "/fd"))
        {
            int fd = std::atoi(e.path().filename().c_str());
            fds.push_back(fd);
            std::error_code ec;
            what += std::to_string(fd) + "->" + fs::read_symlink(e.path(), ec).string() + " ";
        }
        std::sort(fds.begin(), fds.end());
        return fds == std::vector<int>{0, 1, 2, 3};
#endif
    }

private:
#if defined(_WIN32)
    HANDLE leak_ = nullptr, leak2_ = nullptr;
#else
    int leak_ = -1, leak2_ = -1;
#endif
};

} // namespace jitkc_test_platform
