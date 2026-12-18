// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "gtest_supervisor.hpp"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace rocm::gtest_supervisor {
namespace {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

constexpr char child_option[] = "--supervisor=";
constexpr std::string_view retries_option = "--hang_retries=";
constexpr char child_marker[] = "ROCM_GTEST_SUPERVISED";
int progress_fd = -1;
unsigned child_retries = 0;
volatile sig_atomic_t interrupt_fd = -1;

[[noreturn]] void finish(int status) {
    std::fflush(nullptr);
    _exit(status);
}

void check(int error, const char* operation) {
    if (error) throw std::system_error(error, std::generic_category(), operation);
}

class Pipe {
   public:
    explicit Pipe(int flags) {
        if (pipe2(fds, O_CLOEXEC | flags) < 0) check(errno, "pipe2");
        for (int& fd : fds) {
            if (fd > STDERR_FILENO) continue;
            const int moved = fcntl(fd, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
            if (moved < 0) {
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

    ~Pipe() {
        close_writer();
        close(fds[0]);
    }

    int reader() const {
        return fds[0];
    }
    int writer() const {
        return fds[1];
    }

    void close_writer() {
        if (fds[1] >= 0) close(fds[1]);
        fds[1] = -1;
    }

   private:
    int fds[2];
};

void interrupt_handler(int signal) {
    const int saved_errno = errno;
    const char byte = static_cast<char>(signal);
    const auto ignored = write(interrupt_fd, &byte, 1);
    (void)ignored;
    errno = saved_errno;
}

void handle_interrupts(int fd) {
    interrupt_fd = fd;
    struct sigaction action = {};
    action.sa_handler = interrupt_handler;
    sigfillset(&action.sa_mask);
    for (int sig : {SIGINT, SIGTERM})
        if (sigaction(sig, &action, nullptr) < 0) check(errno, "sigaction");
}

unsigned timeout_seconds(const char* timeout_env, unsigned default_seconds) {
    unsigned timeout;
    const char* override = std::getenv(timeout_env);
    if (override && std::sscanf(override, "%u", &timeout) == 1) return timeout;

    // Same rule as the installed CTest files in shared/ctest.
    const char* multiplier = std::getenv("ROCM_TEST_TIMEOUT_MULTIPLIER");
    if (multiplier && multiplier[0] >= '1' && multiplier[0] <= '9' &&
        std::strlen(multiplier) <= 4 &&
        std::strspn(multiplier, "0123456789") == std::strlen(multiplier))
        return default_seconds * std::atoi(multiplier);
    return default_seconds;
}

unsigned take_retries(int& argc, char** argv) {
    unsigned retries = 0;
    int next = 1;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg.substr(0, retries_option.size()) != retries_option && arg != "--hang_retries") {
            argv[next++] = argv[i];
            continue;
        }
        arg.remove_prefix(std::min(arg.size(), retries_option.size()));
        const auto parsed = std::from_chars(arg.data(), arg.data() + arg.size(), retries);
        if (parsed.ec != std::errc{} || parsed.ptr != arg.data() + arg.size())
            throw std::runtime_error("expected --hang_retries=N with a nonnegative integer N");
    }
    argc = next;
    argv[argc] = nullptr;
    return retries;
}

void send(std::string line) {
    line += '\n';
    std::string_view remaining(line);
    while (!remaining.empty()) {
        const auto written = write(progress_fd, remaining.data(), remaining.size());
        if (written > 0)
            remaining.remove_prefix(written);
        else if (written == 0 || errno != EINTR)
            _exit(1);
    }
}

std::string test_name(const testing::TestInfo& test) {
    return std::string(test.test_suite_name()) + "." + test.name();
}

class ProgressListener : public testing::EmptyTestEventListener {
    std::atomic<bool> failure_reported{true};

    void OnTestIterationStart(const testing::UnitTest& tests, int) override {
        if (child_retries) {
            for (int i = 0; i < tests.total_test_suite_count(); ++i) {
                const auto& suite = *tests.GetTestSuite(i);
                for (int j = 0; j < suite.total_test_count(); ++j) {
                    const auto& test = *suite.GetTestInfo(j);
                    if (test.should_run()) send("N" + test_name(test));
                }
            }
        }
        send("C" + std::to_string(tests.test_to_run_count()));
    }

    void OnTestStart(const testing::TestInfo& test) override {
        send("S" + test_name(test));
        failure_reported = false;
    }

    void OnTestPartResult(const testing::TestPartResult& result) override {
        // Assertions can arrive on worker threads. The two-byte event is atomic on the pipe.
        if (child_retries && result.failed() && !failure_reported.exchange(true)) send("A");
    }

    void OnTestEnd(const testing::TestInfo& test) override {
        failure_reported = true;
        const auto& result = *test.result();
        const char outcome = result.Failed() ? 'F' : (result.Skipped() ? 'S' : 'P');
        send("E" + std::string(1, outcome) + test_name(test));
    }
};

enum class TestResult { NotRun, Passed, Skipped, Failed, Crashed, Hung, Flaky };

using TestNames = std::set<std::string>;
using TestResults = std::map<std::string, TestResult>;

struct Progress {
    bool recovery = false;
    const TestNames* expected = nullptr;
    TestNames selected;
    TestResults finished;
    std::string filter;
    bool fail_fast = false;
    bool reported_settings = false;
    bool reported_selection = false;
    bool failed = false;
    bool active_failed = false;
    std::string active;
    std::string last;
    int count = 0;
    int completed = 0;

    void event(const std::string& line) {
        switch (line[0]) {
            case 'X':
                throw std::runtime_error(line.substr(1));
            case 'F':
                fail_fast = line[1] == '1';
                filter = line.substr(2);
                reported_settings = true;
                break;
            case 'N':
                selected.insert(line.substr(1));
                break;
            case 'C':
                if (expected && selected != *expected)
                    throw std::runtime_error("restarted child selected a different set of tests");
                count = std::stoi(line.substr(1));
                reported_selection = true;
                completed = 0;
                last.clear();
                break;
            case 'S':
                active = line.substr(1);
                active_failed = false;
                break;
            case 'A':
                active_failed = true;
                break;
            case 'E':
                failed |= line[1] == 'F';
                if (recovery) {
                    const auto outcome = line[1] == 'F' ? TestResult::Failed
                                                        : (line[1] == 'S' ? TestResult::Skipped
                                                                          : TestResult::Passed);
                    finished.emplace(line.substr(2), outcome);
                }
                last = std::move(active);
                active.clear();
                ++completed;
                break;
        }
    }

    std::string phase() const {
        if (!active.empty()) return active;
        if (last.empty()) return "startup";
        if (completed < count) return "after " + last;
        return "exit";
    }
};

// Keep the read end nonblocking, including after pidfd signals exit. A forked
// helper may still hold the write end, so EOF does not indicate child exit.
bool read_progress(int fd, std::string& pending, Progress* progress, bool& advanced) {
    char buffer[8192];
    const auto size = read(fd, buffer, sizeof(buffer));
    if (size <= 0) {
        if (size < 0 && errno == EINTR) return true;
        if (size < 0 && errno != EAGAIN) check(errno, "read test progress");
        return false;
    }

    if (!progress) return true;

    pending.append(buffer, size);
    size_t start = 0;
    for (auto end = pending.find('\n'); end != std::string::npos; end = pending.find('\n', start)) {
        if (start != end) {
            advanced |= pending[start] == 'S' || pending[start] == 'E';
            progress->event(pending.substr(start, end - start));
        }
        start = end + 1;
    }
    pending.erase(0, start);
    return true;
}

pid_t spawn_child(const std::vector<char*>& args, const Pipe& pipe) {
    // Reuse the number of the read end in the child. dup2 clears FD_CLOEXEC.
    std::string option =
        child_option + std::to_string(pipe.reader()) + "," + std::to_string(getpid());
    auto child_args = args;
    child_args.push_back(option.data());
    child_args.push_back(nullptr);

    std::string marker = std::string(child_marker) + "=1";
    std::vector<char*> env;
    for (char** current = environ; *current; ++current)
        if (std::strncmp(*current, marker.c_str(), sizeof(child_marker)) != 0)
            env.push_back(*current);
    env.push_back(marker.data());
    env.push_back(nullptr);

    posix_spawn_file_actions_t actions;
    check(posix_spawn_file_actions_init(&actions), "initialize spawn file actions");
    posix_spawnattr_t attributes;
    int error = posix_spawnattr_init(&attributes);
    if (error) {
        posix_spawn_file_actions_destroy(&actions);
        check(error, "initialize spawn attributes");
    }

    sigset_t empty_mask;
    sigemptyset(&empty_mask);
    pid_t pid = -1;
    error = posix_spawn_file_actions_adddup2(&actions, pipe.writer(), pipe.reader());
    if (!error) error = posix_spawnattr_setsigmask(&attributes, &empty_mask);
    if (!error)
        error =
            posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGMASK);
    if (!error)
        error = posix_spawn(&pid, "/proc/self/exe", &actions, &attributes, child_args.data(),
                            env.data());
    posix_spawnattr_destroy(&attributes);
    posix_spawn_file_actions_destroy(&actions);
    check(error, "spawn test process");
    return pid;
}

int poll_timeout(Clock::time_point deadline) {
    return static_cast<int>(std::clamp<long long>(
        std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now()).count(), 0, INT_MAX));
}

int open_pidfd([[maybe_unused]] pid_t pid) {
#ifdef SYS_pidfd_open
    return static_cast<int>(syscall(SYS_pidfd_open, pid, 0));
#else
    return -1;
#endif
}

bool child_exited(pid_t pid) {
    siginfo_t info = {};
    if (waitid(P_PID, pid, &info, WEXITED | WNOHANG | WNOWAIT) < 0 && errno != EINTR)
        check(errno, "check test process");
    return info.si_pid == pid;
}

enum class Stop { Exited, Timeout, Interrupted, Error };

struct ChildResult {
    Progress progress;
    Stop stop = Stop::Exited;
    int status = 0;
    bool reaped = false;
    bool timed_out = false;
};

ChildResult run_child(const std::vector<char*>& args, unsigned seconds, int interrupt,
                      bool recovery = false, const TestNames* expected = nullptr) {
    Pipe pipe(0);
    if (fcntl(pipe.reader(), F_SETFL, O_NONBLOCK) < 0)
        check(errno, "set progress reader nonblocking");

    ChildResult result;
    result.progress.recovery = recovery;
    result.progress.expected = expected;
    std::string pending;
    const auto limit = std::chrono::seconds(seconds);
    auto deadline = Clock::now() + limit;
    const pid_t pid = spawn_child(args, pipe);
    pipe.close_writer();
    const int pidfd = open_pidfd(pid);

    try {
        pollfd fds[] = {{pipe.reader(), POLLIN, 0}, {interrupt, POLLIN, 0}, {pidfd, POLLIN, 0}};
        for (;;) {
            const int timeout = poll_timeout(deadline);
            // Older headers, kernels and seccomp profiles can lack pidfds.
            // Observe exit without reaping, so the group ID stays reserved.
            const int ready = poll(fds, 3, pidfd < 0 ? std::min(timeout, 100) : timeout);
            if (ready < 0) {
                if (errno == EINTR) continue;
                check(errno, "poll test process");
            }

            bool advanced = false;
            auto* progress = result.stop == Stop::Exited ? &result.progress : nullptr;
            if (fds[2].revents || (pidfd < 0 && child_exited(pid))) {
                while (read_progress(pipe.reader(), pending, progress, advanced)) {
                }
                if (fds[1].revents) result.stop = Stop::Interrupted;
                break;
            }
            if (fds[0].revents) {
                if (!read_progress(pipe.reader(), pending, progress, advanced))
                    fds[0].fd = -1;
                else if (progress && advanced)
                    deadline = Clock::now() + limit;
            }
            if (fds[1].revents) {
                if (result.stop == Stop::Exited) {
                    kill(-pid, SIGKILL);
                    deadline = Clock::now() + 60s;
                }
                result.stop = Stop::Interrupted;
                fds[1].fd = -1;
            }
            if (Clock::now() >= deadline) {
                if (result.stop != Stop::Exited) {
                    if (pidfd >= 0) close(pidfd);
                    return result;
                }
                result.stop = Stop::Timeout;
                result.timed_out = true;
                kill(-pid, SIGKILL);
                deadline = Clock::now() + 60s;
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "GTest supervisor: %s\n", error.what());
        result.stop = Stop::Error;
    }

    // Kill surviving helpers before reaping an interrupted or incomplete run.
    if (result.stop == Stop::Error || result.stop == Stop::Interrupted ||
        result.progress.completed < result.progress.count)
        kill(-pid, SIGKILL);
    const auto reap_deadline = Clock::now() + 60s;
    if (pidfd >= 0) close(pidfd);
    for (;;) {
        const pid_t reaped = waitpid(pid, &result.status, WNOHANG);
        if (reaped == pid) {
            result.reaped = true;
            break;
        }
        if (reaped < 0 && errno != EINTR) check(errno, "reap test process");
        if (Clock::now() >= reap_deadline) break;
        poll(nullptr, 0, 10);
    }
    return result;
}

void report_not_run(int count) {
    if (count > 0) std::fprintf(stderr, "[ NOT RUN  ] %d tests\n", count);
}

std::string exit_reason(int status) {
    if (WIFSIGNALED(status)) return "signal " + std::to_string(WTERMSIG(status));
    return "exit code " + std::to_string(WEXITSTATUS(status));
}

void report_stop(const ChildResult& child, unsigned seconds) {
    const auto phase = child.progress.phase();
    if (child.timed_out)
        std::fprintf(stderr, "[ TIMEOUT  ] %s did not finish within %u s\n", phase.c_str(),
                     seconds);
    if (child.stop == Stop::Interrupted)
        std::fprintf(stderr, "[ STOPPED  ] interrupted during %s\n", phase.c_str());
    if (!child.reaped)
        std::fprintf(stderr,
                     "[ STOPPED  ] could not reap test process within 60 s of SIGKILL (%s)\n",
                     phase.c_str());
}

int run(int argc, char** argv, unsigned seconds) {
    Pipe interrupts(O_NONBLOCK);
    handle_interrupts(interrupts.writer());
    const auto child = run_child({argv, argv + argc}, seconds, interrupts.reader());

    if (child.stop == Stop::Exited) {
        if (child.progress.active.empty() && WIFEXITED(child.status))
            return WEXITSTATUS(child.status);
        std::fprintf(stderr, "[ CRASHED  ] %s (%s)\n", child.progress.phase().c_str(),
                     exit_reason(child.status).c_str());
    } else {
        report_stop(child, seconds);
    }

    report_not_run(child.progress.count - child.progress.completed -
                   !child.progress.active.empty());
    return 1;
}

class FilterFile {
   public:
    FilterFile(const std::string& filter, const TestNames& selected, const TestNames& wanted) {
        const char* tmpdir = std::getenv("TMPDIR");
        path = std::string(tmpdir && *tmpdir ? tmpdir : "/tmp") + "/rocm-gtest-XXXXXX";
        std::string flag = "--gtest_filter=" + filter;
        char separator = filter.find('-') == std::string::npos ? '-' : ':';
        for (const auto& name : selected) {
            if (wanted.count(name)) continue;
            flag += separator;
            flag += name;
            separator = ':';
        }
        flag += '\n';

        const int fd = mkostemp(path.data(), O_CLOEXEC);
        if (fd < 0) check(errno, "create Google Test flag file");
        const char* data = flag.data();
        size_t size = flag.size();
        while (size > 0) {
            const auto written = write(fd, data, size);
            if (written > 0) {
                data += written;
                size -= written;
            } else if (written == 0 || errno != EINTR) {
                const int error = written == 0 ? EIO : errno;
                close(fd);
                unlink(path.c_str());
                check(error, "write Google Test flag file");
            }
        }
        if (close(fd) < 0) {
            const int error = errno;
            unlink(path.c_str());
            check(error, "close Google Test flag file");
        }
    }

    FilterFile(const FilterFile&) = delete;
    FilterFile& operator=(const FilterFile&) = delete;
    ~FilterFile() {
        unlink(path.c_str());
    }

    std::string argument() const {
        return "--gtest_flagfile=" + path;
    }

   private:
    std::string path;
};

enum class ChildExit { Normal, Hang, Crash, ProcessFailure, StartupFailure, Stopped };

ChildExit classify_child_exit(const ChildResult& child) {
    const auto& progress = child.progress;
    if (!child.reaped || (child.stop != Stop::Exited && child.stop != Stop::Timeout))
        return ChildExit::Stopped;
    if (progress.expected && !progress.reported_selection) return ChildExit::StartupFailure;
    if (!progress.active.empty())
        return child.stop == Stop::Timeout ? ChildExit::Hang : ChildExit::Crash;

    const bool exited = child.stop == Stop::Exited && WIFEXITED(child.status);
    if (progress.completed == progress.count && exited &&
        (WEXITSTATUS(child.status) == 0 || (WEXITSTATUS(child.status) == 1 && progress.failed))) {
        // --help, --gtest_list_tests and empty selections also exit normally.
        if (progress.reported_settings) return ChildExit::Normal;
    }
    return progress.last.empty() ? ChildExit::StartupFailure : ChildExit::ProcessFailure;
}

void record_result(TestResults& results, const std::string& name, TestResult outcome) {
    auto& result = results.at(name);
    if (result == TestResult::Hung) {
        if (outcome == TestResult::Passed) {
            std::fprintf(stderr, "[  FLAKY   ] %s passed after a timeout\n", name.c_str());
            result = TestResult::Flaky;
            return;
        }
        if (outcome == TestResult::Skipped) return;
    }
    result = outcome;
}

int report_summary(const TestResults& results, unsigned killed, bool process_failure) {
    int counts[static_cast<int>(TestResult::Flaky) + 1] = {};
    for (const auto& [name, outcome] : results) {
        ++counts[static_cast<int>(outcome)];
        if (outcome == TestResult::Hung) std::fprintf(stderr, "[ HUNG     ] %s\n", name.c_str());
    }
    auto count = [&](TestResult result) { return counts[static_cast<int>(result)]; };
    std::fprintf(stderr,
                 "[ SUMMARY  ] %d passed, %d skipped, %d flaky, %d failed, %d crashed, %d hung; "
                 "%u children killed\n",
                 count(TestResult::Passed), count(TestResult::Skipped), count(TestResult::Flaky),
                 count(TestResult::Failed), count(TestResult::Crashed), count(TestResult::Hung),
                 killed);
    report_not_run(count(TestResult::NotRun));
    return process_failure || count(TestResult::Failed) || count(TestResult::Crashed) ||
           count(TestResult::Hung) || count(TestResult::NotRun);
}

int recover(int argc, char** argv, unsigned seconds, unsigned retries) {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--data") == 0 && std::strcmp(argv[i + 1], "-") == 0)
            throw std::runtime_error("--hang_retries cannot be used with --data -");

    Pipe interrupts(O_NONBLOCK);
    handle_interrupts(interrupts.writer());
    std::string retry_arg = std::string(retries_option) + std::to_string(retries);
    std::vector<char*> args(argv, argv + argc);
    args.push_back(retry_arg.data());
    auto child = run_child(args, seconds, interrupts.reader(), true);

    const TestNames selected = std::move(child.progress.selected);
    const std::string filter = std::move(child.progress.filter);
    const bool fail_fast = child.progress.fail_fast;
    TestResults results;
    for (const auto& name : selected) results.emplace(name, TestResult::NotRun);
    TestNames remaining = selected;
    TestNames hung;
    unsigned round = 0;
    unsigned killed = 0;
    bool process_failure = false;
    for (;;) {
        const auto& progress = child.progress;
        const auto kind = classify_child_exit(child);
        for (const auto& [name, outcome] : progress.finished) {
            record_result(results, name, outcome);
            remaining.erase(name);
        }

        if (child.stop != Stop::Exited) {
            ++killed;
            report_stop(child, seconds);
        }
        if (child.timed_out && !progress.active.empty()) {
            if (progress.active_failed) {
                record_result(results, progress.active, TestResult::Failed);
            } else {
                record_result(results, progress.active, TestResult::Hung);
                if (kind == ChildExit::Hang) hung.insert(progress.active);
            }
            remaining.erase(progress.active);
        } else if (kind == ChildExit::Crash) {
            std::fprintf(stderr, "[ CRASHED  ] %s (%s)\n", progress.active.c_str(),
                         exit_reason(child.status).c_str());
            record_result(results, progress.active, TestResult::Crashed);
            remaining.erase(progress.active);
        }
        if (kind == ChildExit::ProcessFailure || kind == ChildExit::StartupFailure) {
            process_failure = true;
            if (child.stop == Stop::Exited)
                std::fprintf(stderr, "[ PROCESS  ] %s (%s)\n", progress.phase().c_str(),
                             exit_reason(child.status).c_str());
        } else if (kind == ChildExit::Stopped) {
            process_failure = true;
        }

        if (kind == ChildExit::StartupFailure || kind == ChildExit::Stopped ||
            (fail_fast && kind != ChildExit::Normal))
            break;

        if (remaining.empty()) {
            if (hung.empty() || round == retries) break;
            ++round;
            remaining.swap(hung);
            std::fprintf(stderr, "[  RETRY   ] %zu hung tests (round %u/%u)\n", remaining.size(),
                         round, retries);
        } else
            std::fprintf(stderr, "[  RESUME  ] %zu remaining tests\n", remaining.size());

        try {
            const FilterFile file(filter, selected, remaining);
            auto flag_arg = file.argument();
            auto restart_args = args;
            restart_args.push_back(flag_arg.data());
            child = run_child(restart_args, seconds, interrupts.reader(), true, &remaining);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "GTest supervisor: %s\n", error.what());
            process_failure = true;
            break;
        }
    }

    return report_summary(results, killed, process_failure);
}

}  // namespace

void initialize_child(int& argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (std::strncmp(arg, child_option, sizeof(child_option) - 1) != 0) continue;

        int fd, parent;
        char trailing;
        if (std::sscanf(arg + sizeof(child_option) - 1, "%d,%d%c", &fd, &parent, &trailing) != 2 ||
            fd < 0 || parent <= 0 || fcntl(fd, F_SETFD, FD_CLOEXEC) < 0 ||
            prctl(PR_SET_PDEATHSIG, static_cast<unsigned long>(SIGKILL), 0UL, 0UL, 0UL) < 0 ||
            getppid() != parent) {
            std::fprintf(stderr, "GTest supervisor: invalid child setup\n");
            finish(1);
        }

        progress_fd = fd;
        for (; i < argc; ++i) argv[i] = argv[i + 1];
        --argc;
        return;
    }
}

void supervise(int& argc, char** argv, const char* timeout_env, unsigned default_seconds) {
    try {
        const unsigned retries = take_retries(argc, argv);
        const char* marker = std::getenv(child_marker);
        if (marker && std::strcmp(marker, "1") == 0) {
            if (progress_fd >= 0) child_retries = retries;
            return;
        }
        const unsigned seconds = timeout_seconds(timeout_env, default_seconds);
        if (!seconds) {
            if (retries) throw std::runtime_error("--hang_retries requires a nonzero test timeout");
            return;
        }

        finish(retries ? recover(argc, argv, seconds, retries) : run(argc, argv, seconds));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "GTest supervisor: %s\n", error.what());
        finish(1);
    }
}

void add_listener() {
    if (progress_fd < 0) return;

    if (child_retries) {
        const char* unsupported = nullptr;
        const char* shards = std::getenv("GTEST_TOTAL_SHARDS");
        const auto filter = GTEST_FLAG_GET(filter);
        if (GTEST_FLAG_GET(repeat) != 1)
            unsupported = "--gtest_repeat other than 1";
        else if (!GTEST_FLAG_GET(output).empty())
            unsupported = "--gtest_output";
        else if (shards && std::strtol(shards, nullptr, 10) > 1)
            unsupported = "GTEST_TOTAL_SHARDS > 1";
        else if (GTEST_FLAG_GET(shuffle))
            unsupported = "--gtest_shuffle";
        else if (filter.find_first_of("\r\n") != std::string::npos)
            unsupported = "a Google Test filter containing a line break";

        if (unsupported) {
            send(std::string("X--hang_retries cannot be used with ") + unsupported);
            finish(1);
        }
        send(std::string(GTEST_FLAG_GET(fail_fast) ? "F1" : "F0") + filter);
    }
    testing::UnitTest::GetInstance()->listeners().Append(new ProgressListener);
}
}  // namespace rocm::gtest_supervisor
