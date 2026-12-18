// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "gtest_supervisor.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

namespace rocm::gtest_supervisor
{
namespace
{
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

constexpr char child_option[] = "--supervisor=";
constexpr char child_marker[] = "ROCM_GTEST_SUPERVISED";
int progress_fd = -1;
volatile sig_atomic_t interrupt_fd = -1;

[[noreturn]] void finish(int status)
{
    std::fflush(nullptr);
    _exit(status);
}

void check(int error, const char* operation)
{
    if(error)
        throw std::system_error(error, std::generic_category(), operation);
}

class Pipe
{
public:
    explicit Pipe(int flags)
    {
        if(pipe2(fds, O_CLOEXEC | flags) < 0)
            check(errno, "pipe2");
        for(int& fd : fds)
        {
            if(fd > STDERR_FILENO)
                continue;
            const int moved = fcntl(fd, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
            if(moved < 0)
            {
                const int error = errno;
                close(fds[0]);
                close(fds[1]);
                check(error, "move pipe away from standard streams");
            }
            close(fd);
            fd = moved;
        }
    }

    Pipe(const Pipe&) = delete;
    Pipe& operator=(const Pipe&) = delete;

    ~Pipe()
    {
        close(fds[0]);
        close_writer();
    }

    int reader() const { return fds[0]; }
    int writer() const { return fds[1]; }

    void close_writer()
    {
        if(fds[1] >= 0)
            close(fds[1]);
        fds[1] = -1;
    }

private:
    int fds[2];
};

void interrupt_handler(int signal)
{
    const int saved_errno = errno;
    const char byte = static_cast<char>(signal);
    const auto ignored = write(interrupt_fd, &byte, 1);
    (void)ignored;
    errno = saved_errno;
}

void handle_interrupts(int fd)
{
    interrupt_fd = fd;
    struct sigaction action = {};
    action.sa_handler = interrupt_handler;
    sigfillset(&action.sa_mask);
    for(int sig : {SIGINT, SIGTERM})
        if(sigaction(sig, &action, nullptr) < 0)
            check(errno, "sigaction");
}

unsigned timeout_seconds(const char* timeout_env, unsigned default_seconds)
{
    unsigned timeout;
    const char* override = std::getenv(timeout_env);
    if(override && std::sscanf(override, "%u", &timeout) == 1)
        return timeout;

    // Same rule as the installed CTest files in shared/ctest.
    const char* multiplier = std::getenv("ROCM_TEST_TIMEOUT_MULTIPLIER");
    if(multiplier && multiplier[0] >= '1' && multiplier[0] <= '9'
       && std::strlen(multiplier) <= 4 && std::strspn(multiplier, "0123456789") == std::strlen(multiplier))
        return default_seconds * std::atoi(multiplier);
    return default_seconds;
}

void send(std::string line)
{
    line += '\n';
    std::string_view remaining(line);
    while(!remaining.empty())
    {
        const auto written = write(progress_fd, remaining.data(), remaining.size());
        if(written > 0)
            remaining.remove_prefix(written);
        else if(written == 0 || errno != EINTR)
            _exit(1);
    }
}

std::string test_name(const testing::TestInfo& test)
{
    return std::string(test.test_suite_name()) + "." + test.name();
}

class ProgressListener : public testing::EmptyTestEventListener
{
    void OnTestIterationStart(const testing::UnitTest& tests, int) override
    {
        send("C" + std::to_string(tests.test_to_run_count()));
    }

    void OnTestStart(const testing::TestInfo& test) override
    {
        send("S" + test_name(test));
    }

    void OnTestEnd(const testing::TestInfo& test) override
    {
        send("E" + test_name(test));
    }
};

struct Progress
{
    std::string active;
    std::string last;
    int count = 0;
    int completed = 0;

    void event(const std::string& line)
    {
        switch(line[0])
        {
        case 'C':
            count = std::stoi(line.substr(1));
            completed = 0;
            last.clear();
            break;
        case 'S':
            active = line.substr(1);
            break;
        case 'E':
            last = std::move(active);
            active.clear();
            ++completed;
            break;
        }
    }

    std::string phase() const
    {
        if(!active.empty())
            return active;
        if(last.empty())
            return "startup";
        if(completed < count)
            return "after " + last;
        return "exit";
    }
};

// Keep the read end nonblocking, including after pidfd signals exit. A forked
// helper may still hold the write end, so EOF does not indicate child exit.
bool read_progress(int fd, std::string& pending, Progress* progress, bool& advanced)
{
    char buffer[8192];
    const auto size = read(fd, buffer, sizeof(buffer));
    if(size <= 0)
    {
        if(size < 0 && errno == EINTR)
            return true;
        if(size < 0 && errno != EAGAIN)
            check(errno, "read test progress");
        return false;
    }

    if(!progress)
        return true;

    pending.append(buffer, size);
    size_t start = 0;
    for(auto end = pending.find('\n'); end != std::string::npos; end = pending.find('\n', start))
    {
        if(start != end)
        {
            advanced |= pending[start] == 'S' || pending[start] == 'E';
            progress->event(pending.substr(start, end - start));
        }
        start = end + 1;
    }
    pending.erase(0, start);
    return true;
}

pid_t spawn_child(const std::vector<char*>& args, const Pipe& pipe)
{
    // Reuse the number of the read end in the child. dup2 clears FD_CLOEXEC.
    std::string option = child_option + std::to_string(pipe.reader()) + "," + std::to_string(getpid());
    auto child_args = args;
    child_args.push_back(option.data());
    child_args.push_back(nullptr);

    std::string marker = std::string(child_marker) + "=1";
    std::vector<char*> env;
    for(char** current = environ; *current; ++current)
        if(std::strncmp(*current, marker.c_str(), sizeof(child_marker)) != 0)
            env.push_back(*current);
    env.push_back(marker.data());
    env.push_back(nullptr);

    posix_spawn_file_actions_t actions;
    check(posix_spawn_file_actions_init(&actions), "initialize spawn file actions");
    posix_spawnattr_t attributes;
    int error = posix_spawnattr_init(&attributes);
    if(error)
    {
        posix_spawn_file_actions_destroy(&actions);
        check(error, "initialize spawn attributes");
    }

    sigset_t empty_mask;
    sigemptyset(&empty_mask);
    pid_t pid = -1;
    error = posix_spawn_file_actions_adddup2(&actions, pipe.writer(), pipe.reader());
    if(!error)
        error = posix_spawnattr_setsigmask(&attributes, &empty_mask);
    if(!error)
        error = posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGMASK);
    if(!error)
        error = posix_spawn(&pid, "/proc/self/exe", &actions, &attributes, child_args.data(), env.data());
    posix_spawnattr_destroy(&attributes);
    posix_spawn_file_actions_destroy(&actions);
    check(error, "spawn test process");
    return pid;
}

int poll_timeout(Clock::time_point deadline)
{
    return static_cast<int>(std::clamp<long long>(
        std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now()).count(), 0, INT_MAX));
}

enum class Stop
{
    Exited,
    Timeout,
    Interrupted,
    Error,
    Unreaped
};

struct ChildResult
{
    Progress progress;
    Stop stop = Stop::Exited;
    int status = 0;
};

ChildResult run_child(const std::vector<char*>& args, unsigned seconds, int interrupt)
{
    Pipe pipe(0);
    if(fcntl(pipe.reader(), F_SETFL, O_NONBLOCK) < 0)
        check(errno, "set progress reader nonblocking");

    ChildResult result;
    std::string pending;
    const auto limit = std::chrono::seconds(seconds);
    auto deadline = Clock::now() + limit;
    const pid_t pid = spawn_child(args, pipe);
    pipe.close_writer();
    const int pidfd = static_cast<int>(syscall(SYS_pidfd_open, pid, 0));

    try
    {
        if(pidfd < 0)
            check(errno, "pidfd_open");

        pollfd fds[] = {{pipe.reader(), POLLIN, 0}, {interrupt, POLLIN, 0}, {pidfd, POLLIN, 0}};
        for(;;)
        {
            const int ready = poll(fds, 3, poll_timeout(deadline));
            if(ready < 0 && errno != EINTR)
                check(errno, "poll test process");

            if(ready > 0)
            {
                bool advanced = false;
                auto* progress = result.stop == Stop::Exited ? &result.progress : nullptr;
                if(fds[2].revents)
                {
                    while(read_progress(pipe.reader(), pending, progress, advanced))
                        ;
                    if(fds[1].revents && result.stop == Stop::Exited)
                        result.stop = Stop::Interrupted;
                    break;
                }
                if(fds[0].revents)
                {
                    if(!read_progress(pipe.reader(), pending, progress, advanced))
                        fds[0].fd = -1;
                    else if(result.stop == Stop::Exited && advanced)
                        deadline = Clock::now() + limit;
                }
                if(fds[1].revents)
                {
                    if(result.stop == Stop::Exited)
                        deadline = Clock::now() + 60s;
                    result.stop = Stop::Interrupted;
                    kill(-pid, SIGKILL);
                    fds[1].fd = -1;
                }
            }

            if(Clock::now() >= deadline)
            {
                if(result.stop != Stop::Exited)
                {
                    result.stop = Stop::Unreaped;
                    break;
                }
                result.stop = Stop::Timeout;
                kill(-pid, SIGKILL);
                deadline = Clock::now() + 60s;
            }
        }
    }
    catch(const std::exception& error)
    {
        std::fprintf(stderr, "GTest supervisor: %s\n", error.what());
        result.stop = Stop::Error;
    }
    close(pidfd);

    // Keep the process group ID reserved until any surviving helpers are killed.
    if(result.stop != Stop::Exited || !result.progress.active.empty())
        kill(-pid, SIGKILL);
    if(result.stop != Stop::Unreaped)
    {
        const auto reap_deadline = Clock::now() + 60s;
        for(;;)
        {
            const pid_t reaped = waitpid(pid, &result.status, WNOHANG);
            if(reaped == pid)
                break;
            if(reaped < 0 && errno != EINTR)
                check(errno, "reap test process");
            if(Clock::now() >= reap_deadline)
            {
                result.stop = Stop::Unreaped;
                break;
            }
            poll(nullptr, 0, 10);
        }
    }
    return result;
}

void report_not_run(int count)
{
    if(count > 0)
        std::fprintf(stderr, "[ NOT RUN  ] %d tests\n", count);
}

std::string exit_reason(int status)
{
    if(WIFSIGNALED(status))
        return "signal " + std::to_string(WTERMSIG(status));
    return "exit code " + std::to_string(WEXITSTATUS(status));
}

void report_timeout(const Progress& progress, unsigned seconds)
{
    std::fprintf(stderr, "[ TIMEOUT  ] %s did not finish within %u s\n", progress.phase().c_str(), seconds);
}

int run(int argc, char** argv, unsigned seconds)
{
    Pipe interrupts(O_NONBLOCK);
    handle_interrupts(interrupts.writer());
    const auto child = run_child({argv, argv + argc}, seconds, interrupts.reader());

    switch(child.stop)
    {
    case Stop::Timeout:
        report_timeout(child.progress, seconds);
        break;
    case Stop::Interrupted:
        std::fprintf(stderr, "[ STOPPED  ] interrupted during %s\n", child.progress.phase().c_str());
        break;
    case Stop::Unreaped:
        std::fprintf(stderr, "[ STOPPED  ] could not reap test process within 60 s of SIGKILL (%s)\n",
                     child.progress.phase().c_str());
        break;
    case Stop::Exited:
        if(child.progress.active.empty() && WIFEXITED(child.status))
            return WEXITSTATUS(child.status);
        std::fprintf(stderr, "[ CRASHED  ] %s (%s)\n",
                     child.progress.phase().c_str(), exit_reason(child.status).c_str());
        break;
    case Stop::Error:
        break;
    }

    report_not_run(child.progress.count - child.progress.completed - !child.progress.active.empty());
    return 1;
}
}

void initialize_child(int& argc, char** argv)
{
    for(int i = 1; i < argc; ++i)
    {
        const char* arg = argv[i];
        if(std::strncmp(arg, child_option, sizeof(child_option) - 1) != 0)
            continue;

        int fd, parent;
        char trailing;
        if(std::sscanf(arg + sizeof(child_option) - 1, "%d,%d%c", &fd, &parent, &trailing) != 2
           || fd < 0 || parent <= 0 || fcntl(fd, F_SETFD, FD_CLOEXEC) < 0
           || prctl(PR_SET_PDEATHSIG, SIGKILL) < 0 || getppid() != parent)
        {
            std::fprintf(stderr, "GTest supervisor: invalid child setup\n");
            finish(1);
        }

        progress_fd = fd;
        for(; i < argc; ++i)
            argv[i] = argv[i + 1];
        --argc;
        return;
    }
}

void supervise(int& argc, char** argv, const char* timeout_env, unsigned default_seconds)
{
    const char* marker = std::getenv(child_marker);
    if(marker && std::strcmp(marker, "1") == 0)
        return;
    const unsigned seconds = timeout_seconds(timeout_env, default_seconds);
    if(!seconds)
        return;

    try
    {
        finish(run(argc, argv, seconds));
    }
    catch(const std::exception& error)
    {
        std::fprintf(stderr, "GTest supervisor: %s\n", error.what());
        finish(1);
    }
}

void add_listener()
{
    if(progress_fd >= 0)
        testing::UnitTest::GetInstance()->listeners().Append(new ProgressListener);
}
}
