/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2025 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/
#include "hipblaslt_test.hpp"
#include "hipblaslt/hipblaslt-ext.hpp"
#include <gtest/gtest-spi.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <csetjmp>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <future>
#include <limits>
#include <regex>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#define strcasecmp(A, B) _stricmp(A, B)
#else
#include <pthread.h>
#include <unistd.h>
#endif

/*********************************************
 * thread pool functions
 *********************************************/
void thread_pool::worker_thread()
{
    std::unique_lock<std::mutex> lock(m_mutex);
    while(!m_done)
    {
        m_cond.wait(lock, [&] { return m_done || !m_work_queue.empty(); });
        if(m_done)
            break;
        auto task    = std::move(m_work_queue.front().first);
        auto promise = std::move(m_work_queue.front().second);
        m_work_queue.pop();
        lock.unlock();
        task();
        promise.set_value();
        lock.lock();
    }
}

thread_pool::thread_pool()
{
    auto thread_count = std::thread::hardware_concurrency();
    do
        m_threads.push_back(std::thread([&] { worker_thread(); }));
    while(thread_count-- > 1);
}

void thread_pool::shutdown()
{
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_done = true;
    }
    m_cond.notify_all();
    for(auto& thread : m_threads)
        if(thread.joinable())
            thread.join();
}

void thread_pool::submit(std::function<void()> func, std::promise<void> promise)
{
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_work_queue.push(std::make_pair(std::move(func), std::move(promise)));
    }
    m_cond.notify_one();
}

thread_pool g_thread_pool;

/*********************************************
 * Signal-handling for detecting test faults *
 *********************************************/

// State of the signal handler
static thread_local struct
{
    // Whether sigjmp_buf is set and catching signals is enabled
    volatile sig_atomic_t enabled = false;

    // sigjmp_buf describing stack frame to go back to
#ifndef _WIN32
    sigjmp_buf sigjmp_buf_;
#else
    jmp_buf sigjmp_buf_;
#endif

    // The signal which was received
    volatile sig_atomic_t signal;
} t_handler;

// Signal handler (must have external "C" linkage)
extern "C" void hipblaslt_test_signal_handler(int sig)
{
    int saved_errno = errno; // Save errno

    // If the signal handler is disabled, because we're not in the middle of
    // running a hipBLASLt test, restore this signal's disposition to default,
    // and reraise the signal
    if(!t_handler.enabled)
    {
        signal(sig, SIG_DFL);
        errno = saved_errno;
        raise(sig);
        return;
    }

#ifndef _WIN32
    // If this is an alarm timeout, we abort
    if(sig == SIGALRM)
    {
        static constexpr char msg[]
            = "\nAborting tests due to an alarm timeout.\n\n"
              "This could be due to a deadlock caused by mutexes being left locked\n"
              "after a previous test's signal was caught and partially recovered from.\n";
        // We must use write() because it's async-signal-safe and other IO might be blocked
        write(STDERR_FILENO, msg, sizeof(msg) - 1);
        hipblaslt_abort();
    }
#endif

    // Jump back to the handler code after setting handler.signal
    // Note: This bypasses stack unwinding, and may lead to memory leaks, but
    // it is better than crashing.
    t_handler.signal = sig;
    errno            = saved_errno;
#ifndef _WIN32
    siglongjmp(t_handler.sigjmp_buf_, true);
#else
    longjmp(t_handler.sigjmp_buf_, true);
#endif
}

// Set up signal handlers
void hipblaslt_test_sigaction()
{
#ifndef _WIN32
    struct sigaction act;
    act.sa_flags = 0;
    sigfillset(&act.sa_mask);
    act.sa_handler = hipblaslt_test_signal_handler;

    // Catch SIGALRM and synchronous signals
    for(int sig : {SIGALRM, SIGABRT, SIGBUS, SIGFPE, SIGILL, SIGSEGV})
        sigaction(sig, &act, nullptr);
#else
    for(int sig : {SIGABRT, SIGFPE, SIGILL, SIGINT, SIGSEGV, SIGTERM})
        signal(sig, hipblaslt_test_signal_handler);
#endif
}

// ROCM_TEST_TIMEOUT_MULTIPLIER: how many times slower than a GPU this runner is (a GPU
// emulator sets it, e.g. 5), so the default watchdog below stretches with ctest's own
// limits (shared/ctest/README.md). Same rule as the installed ctest files: a positive
// integer of up to 4 digits with no leading zero; anything else, or unset, means 1.
static unsigned rocm_test_timeout_multiplier()
{
    const char* env = getenv("ROCM_TEST_TIMEOUT_MULTIPLIER");
    if(!env || env[0] < '1' || env[0] > '9' || strlen(env) > 4
       || strspn(env, "0123456789") != strlen(env))
        return 1;
    return static_cast<unsigned>(atoi(env));
}

static const unsigned test_timeout = [] {
    // Number of seconds each test is allowed to take before all testing is killed.
    // 1200 s (was 600 s): on MI300A the ROCM31016 store-extent FindAllAlgo case
    // (about 150 to 190 s when healthy) hit the old limit in math-ci precheckin; see ROCM-33774.
    // HIPBLASLT_TEST_TIMEOUT overrides this as an absolute value; otherwise the default is
    // multiplied by ROCM_TEST_TIMEOUT_MULTIPLIER.
    constexpr unsigned TEST_TIMEOUT = 1200;
    unsigned           timeout;
    const char*        env = getenv("HIPBLASLT_TEST_TIMEOUT");
    return env && sscanf(env, "%u", &timeout) == 1 ? timeout
                                                   : TEST_TIMEOUT * rocm_test_timeout_multiplier();
}();

// Lambda wrapper which detects signals and exceptions in an invokable function
void catch_signals_and_exceptions_as_failures(std::function<void()> test, bool set_alarm)
{
    // Save the current handler (to allow nested calls to this function)
    auto old_handler = t_handler;

#ifndef _WIN32
    // Set up the return point, and handle siglongjmp returning back to here
    if(sigsetjmp(t_handler.sigjmp_buf_, true))
    {
        FAIL() << "Received " << strsignal(t_handler.signal) << " signal";
    }
#else
    if(setjmp(t_handler.sigjmp_buf_))
    {
        FAIL() << "Received signal";
    }
#endif
    else
    {
#ifndef _WIN32
        // Alarm to detect deadlocks or hangs
        if(set_alarm)
            alarm(test_timeout);
#endif
        // Enable the signal handler
        t_handler.enabled = true;

        // Run the test function, catching signals and exceptions
        try
        {
            test();
        }
        catch(const std::exception& e)
        {
            FAIL() << "Received uncaught exception: " << e.what();
        }
        catch(...)
        {
            FAIL() << "Received uncaught exception";
        }
    }

#ifndef _WIN32
    // Cancel the alarm if it was set
    if(set_alarm)
        alarm(0);
#endif
    // Restore the previous handler
    t_handler = old_handler;
}

void run_test_on_devices(const Arguments& arg, std::function<void(const Arguments&)> test)
{
    const int devices   = std::max<int>(1, arg.devices);
    int       available = 0;
    CHECK_HIP_ERROR(hipGetDeviceCount(&available));
    if(devices > available)
        GTEST_SKIP() << "Requested " << devices << " HIP devices, only " << available
                     << " available";
    if(arg.HMM)
    {
        for(int i = 0; i < devices; ++i)
        {
            int supported = 0;
            CHECK_HIP_ERROR(hipDeviceGetAttribute(&supported, hipDeviceAttributeManagedMemory, i));
            if(!supported)
                GTEST_SKIP() << "HIP device " << i << " does not support managed memory";
        }
    }

    const auto run = [&arg, devices, test = std::move(test)] {
        const int repeats = std::max<int>(1, arg.streams);
        for(int i = 0; i < devices; ++i)
        {
            CHECK_HIP_ERROR(hipSetDevice(i));
            for(int j = 0; j < repeats; ++j)
                catch_signals_and_exceptions_as_failures([&] { test(arg); }, true);
        }
    };
    if(!arg.threads)
        return run();

    std::vector<std::future<void>> workers;
    workers.reserve(arg.threads);
    for(int i = 0; i < arg.threads; ++i)
    {
        std::promise<void> done;
        workers.push_back(done.get_future());
        g_thread_pool.submit(run, std::move(done));
    }
    for(auto& worker : workers)
        worker.get();
}

TEST(TestExecution, smoke_RepeatsOnEachWorker)
{
    int        deviceCount = 0;
    const auto status      = hipGetDeviceCount(&deviceCount);
    if(status == hipErrorNoDevice || (status == hipSuccess && deviceCount == 0))
        GTEST_SKIP() << "No GPU available";
    ASSERT_EQ(status, hipSuccess);

    for(int devices : {0, std::min(2, deviceCount)})
        for(int repeats : {0, 1, 3})
            for(int threads : {0, 3})
            {
                SCOPED_TRACE(::testing::Message() << "devices=" << devices << " repeats=" << repeats
                                                  << " threads=" << threads);
                Arguments arg{};
                arg.devices = devices;
                arg.threads = threads;
                arg.streams = repeats;
                std::atomic<int> calls[2]{};
                run_test_on_devices(arg, [&](const Arguments&) {
                    int device = -1;
                    ASSERT_EQ(hipGetDevice(&device), hipSuccess);
                    ASSERT_GE(device, 0);
                    ASSERT_LT(device, 2);
                    ++calls[device];
                });
                const int expected = std::max(1, repeats) * std::max(1, threads);
                EXPECT_EQ(calls[0].load(), expected);
                EXPECT_EQ(calls[1].load(), devices == 2 ? expected : 0);
            }
}

TEST(TestExecution, smoke_TooFewDevicesSkipsBeforeLaunch)
{
    int        available = 0;
    const auto status    = hipGetDeviceCount(&available);
    if(status == hipErrorNoDevice)
        GTEST_SKIP() << "No GPU available";
    ASSERT_EQ(status, hipSuccess);
    Arguments arg{};
    if(available >= std::numeric_limits<decltype(arg.devices)>::max())
        GTEST_SKIP() << "Every representable device count is available";
    arg.devices = available + 1;

    ::testing::TestPartResultArray results;
    {
        ::testing::ScopedFakeTestPartResultReporter capture(
            ::testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD, &results);
        run_test_on_devices(arg, [](const Arguments&) { ADD_FAILURE() << "Unexpected launch"; });
    }
    ASSERT_EQ(results.size(), 1);
    EXPECT_EQ(results.GetTestPartResult(0).type(), ::testing::TestPartResult::kSkip);
}

// Convert stream to normalized Google Test name
std::string RocBlasLt_TestName_to_string(std::unordered_map<std::string, size_t>& table,
                                         const std::ostringstream&                str)
{
    std::string name{str.str()};

    // Remove trailing underscore
    if(!name.empty() && name.back() == '_')
        name.pop_back();

    // If name is empty, make it 1
    if(name.empty())
        name = "1";

    // Warn about unset letter parameters
    if(name.find('*') != name.npos)
        hipblaslt_cerr << "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
                          "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n"
                          "Warning: Character * found in name."
                          " This means a required letter parameter\n"
                          "(e.g., transA, diag, etc.) has not been set in the YAML file."
                          " Check the YAML file.\n"
                          "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
                          "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
                       << std::endl;

    // Replace non-alphanumeric characters with letters
    std::replace(name.begin(), name.end(), '-', 'n'); // minus
    std::replace(name.begin(), name.end(), '.', 'p'); // decimal point
    std::replace(name.begin(), name.end(), '+', 'P'); // plus (e.g. exponent in 1e+09)

    // Complex (A,B) is replaced with ArBi
    name.erase(std::remove(name.begin(), name.end(), '('), name.end());
    std::replace(name.begin(), name.end(), ',', 'r');
    std::replace(name.begin(), name.end(), ')', 'i');

    // If parameters are repeated, append an incrementing suffix
    auto p = table.find(name);
    if(p != table.end())
        name += "_t" + std::to_string(++p->second);
    else
        table[name] = 1;

    return name;
}

bool hipblaslt_client_global_filters(const Arguments& args)
{
    int             deviceId;
    hipDeviceProp_t deviceProperties;
    static_cast<void>(hipGetDevice(&deviceId));
    static_cast<void>(hipGetDeviceProperties(&deviceProperties, deviceId));
    if(args.gpu_arch[0] && !gpu_arch_match(deviceProperties.gcnArchName, args.gpu_arch))
        return false;
    if(args.gpu_arch_exclude[0]
       && gpu_arch_match(deviceProperties.gcnArchName, args.gpu_arch_exclude))
        return false;

    return true;
}

/********************************************************************************************
 * Returns true when a parameter is a known bug that must not run on the current platform.  *
 ********************************************************************************************/
bool is_known_bug_for_platform(const Arguments& arg)
{
    // Unconditional known-bug entries are tagged category == "known_bug" at
    // gentest time (no known_bug_platforms list).
    if(!strcmp(arg.category, "known_bug"))
        return true;

    // Per-GPU known bugs: the parameter is a known bug only when the current arch
    // is listed in the entry's known_bug_platforms.
    if(*arg.known_bug_platforms)
    {
        // Regular expression for token delimiters
        static const std::regex regex{"[:, \\f\\n\\r\\t\\v]+", std::regex_constants::optimize};

        // The name of the current GPU platform
        char* archName;
        if(hipblasLtGetArchName(&archName) != HIPBLAS_STATUS_SUCCESS)
            return false;
        const std::string platform(archName);
        free(archName);

        // Token iterator
        std::cregex_token_iterator iter{arg.known_bug_platforms,
                                        arg.known_bug_platforms + strlen(arg.known_bug_platforms),
                                        regex,
                                        -1};

        // Iterate across tokens in known_bug_platforms, looking for matches with platform
        for(; iter != std::cregex_token_iterator(); ++iter)
        {
            if(!strcasecmp(iter->str().c_str(), platform.c_str()))
                return true;
        }
    }

    return false;
}

TEST(aux_handle_test, set_sm_count_target_default_is_zero)
{
    hipblasLtHandle_t handle = nullptr;
    ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
    ASSERT_NE(handle, nullptr);

    int32_t value = -42;
    ASSERT_EQ(hipblasLtGetSmCountTarget(handle, &value), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(value, 0);

    ASSERT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
}

TEST(aux_handle_test, set_sm_count_target_round_trip)
{
    hipblasLtHandle_t handle = nullptr;
    ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);

    ASSERT_EQ(hipblasLtSetSmCountTarget(handle, 96), HIPBLAS_STATUS_SUCCESS);
    int32_t value = -1;
    ASSERT_EQ(hipblasLtGetSmCountTarget(handle, &value), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(value, 96);

    // Setting back to 0 (the default sentinel) should round-trip.
    ASSERT_EQ(hipblasLtSetSmCountTarget(handle, 0), HIPBLAS_STATUS_SUCCESS);
    value = -1;
    ASSERT_EQ(hipblasLtGetSmCountTarget(handle, &value), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(value, 0);

    ASSERT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
}

TEST(aux_handle_test, set_sm_count_target_rejects_negative)
{
    hipblasLtHandle_t handle = nullptr;
    ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);

    ASSERT_EQ(hipblasLtSetSmCountTarget(handle, 64), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(hipblasLtSetSmCountTarget(handle, -1), HIPBLAS_STATUS_INVALID_VALUE);

    // Negative input must leave the previously stored value untouched.
    int32_t value = -1;
    ASSERT_EQ(hipblasLtGetSmCountTarget(handle, &value), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(value, 64);

    ASSERT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
}

TEST(aux_handle_test, get_sm_count_target_rejects_null_pointer)
{
    hipblasLtHandle_t handle = nullptr;
    ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);

    ASSERT_EQ(hipblasLtGetSmCountTarget(handle, nullptr), HIPBLAS_STATUS_INVALID_VALUE);

    ASSERT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
}

TEST(aux_handle_test, set_sm_count_target_rejects_null_handle)
{
    // Exercises the rocblaslt_status_invalid_handle branch in
    // rocblaslt_set_sm_count_target.
    ASSERT_EQ(hipblasLtSetSmCountTarget(nullptr, 96), HIPBLAS_STATUS_NOT_INITIALIZED);
}

TEST(aux_handle_test, get_sm_count_target_rejects_null_handle)
{
    // Exercises the rocblaslt_status_invalid_handle branch in
    // rocblaslt_get_sm_count_target.
    int32_t value = 0;
    ASSERT_EQ(hipblasLtGetSmCountTarget(nullptr, &value), HIPBLAS_STATUS_NOT_INITIALIZED);
}

TEST(aux_handle_test, set_uniform_summation_order_default_matches_device)
{
    hipblasLtHandle_t handle = nullptr;
    ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
    ASSERT_NE(handle, nullptr);

    int             device = 0;
    hipDeviceProp_t props;
    ASSERT_EQ(hipGetDevice(&device), hipSuccess);
    ASSERT_EQ(hipGetDeviceProperties(&props, device), hipSuccess);
    const std::string arch = props.gcnArchName;
    const bool        default_off = arch.find("gfx11") != std::string::npos
                             || arch.find("gfx120") != std::string::npos
                             || arch.find("gfx942") != std::string::npos;

    int32_t value = -42;
    ASSERT_EQ(hipblasLtGetUniformSummationOrder(handle, &value), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(value, default_off ? 0 : 1) << arch;

    ASSERT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
}

TEST(aux_handle_test, set_uniform_summation_order_round_trip)
{
    hipblasLtHandle_t handle = nullptr;
    ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);

    ASSERT_EQ(hipblasLtSetUniformSummationOrder(handle, 1), HIPBLAS_STATUS_SUCCESS);
    int32_t value = -1;
    ASSERT_EQ(hipblasLtGetUniformSummationOrder(handle, &value), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(value, 1);

    ASSERT_EQ(hipblasLtSetUniformSummationOrder(handle, 0), HIPBLAS_STATUS_SUCCESS);
    value = -1;
    ASSERT_EQ(hipblasLtGetUniformSummationOrder(handle, &value), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(value, 0);

    ASSERT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
}

TEST(aux_handle_test, set_uniform_summation_order_rejects_out_of_range)
{
    hipblasLtHandle_t handle = nullptr;
    ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);

    ASSERT_EQ(hipblasLtSetUniformSummationOrder(handle, 1), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(hipblasLtSetUniformSummationOrder(handle, 2), HIPBLAS_STATUS_INVALID_VALUE);

    // Out-of-range input must leave the previously stored value untouched.
    int32_t value = -1;
    ASSERT_EQ(hipblasLtGetUniformSummationOrder(handle, &value), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(value, 1);

    ASSERT_EQ(hipblasLtSetUniformSummationOrder(handle, -1), HIPBLAS_STATUS_INVALID_VALUE);
    value = -1;
    ASSERT_EQ(hipblasLtGetUniformSummationOrder(handle, &value), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(value, 1);

    ASSERT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
}

TEST(aux_handle_test, get_uniform_summation_order_rejects_null_pointer)
{
    hipblasLtHandle_t handle = nullptr;
    ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);

    ASSERT_EQ(hipblasLtGetUniformSummationOrder(handle, nullptr), HIPBLAS_STATUS_INVALID_VALUE);

    ASSERT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
}

TEST(aux_handle_test, set_uniform_summation_order_rejects_null_handle)
{
    ASSERT_EQ(hipblasLtSetUniformSummationOrder(nullptr, 1), HIPBLAS_STATUS_NOT_INITIALIZED);
}

TEST(aux_handle_test, get_uniform_summation_order_rejects_null_handle)
{
    int32_t value = 0;
    ASSERT_EQ(hipblasLtGetUniformSummationOrder(nullptr, &value), HIPBLAS_STATUS_NOT_INITIALIZED);
}

TEST(aux_handle_test, set_uniform_summation_order_does_not_mutate_desc)
{
    hipblasLtHandle_t handle = nullptr;
    ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);

    hipblasLtMatmulDesc_t desc = nullptr;
    ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
              HIPBLAS_STATUS_SUCCESS);

    ASSERT_EQ(hipblasLtSetUniformSummationOrder(handle, 1), HIPBLAS_STATUS_SUCCESS);

    int32_t desc_value  = -1;
    size_t  sizeWritten = 0;
    ASSERT_EQ(hipblasLtMatmulDescGetAttribute(desc,
                                              HIPBLASLT_MATMUL_DESC_UNIFORM_SUMMATION_ORDER_EXT,
                                              &desc_value,
                                              sizeof(desc_value),
                                              &sizeWritten),
              HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(desc_value, -1);

    ASSERT_EQ(hipblasLtMatmulDescDestroy(desc), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
}

TEST(aux_ext_test, gemm_preference_streamk_tile_scheduling_mode_default_is_off)
{
    hipblaslt_ext::GemmPreference pref;
    ASSERT_EQ(pref.getStreamKTileSchedulingMode(), HIPBLASLT_STREAMK_TILE_SCHEDULING_OFF);
}

TEST(aux_ext_test, gemm_preference_streamk_tile_scheduling_mode_round_trip)
{
    hipblaslt_ext::GemmPreference pref;

    pref.setStreamKTileSchedulingMode(HIPBLASLT_STREAMK_TILE_SCHEDULING_ON);
    ASSERT_EQ(pref.getStreamKTileSchedulingMode(), HIPBLASLT_STREAMK_TILE_SCHEDULING_ON);

    pref.setStreamKTileSchedulingMode(HIPBLASLT_STREAMK_TILE_SCHEDULING_AUTO);
    ASSERT_EQ(pref.getStreamKTileSchedulingMode(), HIPBLASLT_STREAMK_TILE_SCHEDULING_AUTO);

    pref.setStreamKTileSchedulingMode(HIPBLASLT_STREAMK_TILE_SCHEDULING_OFF);
    ASSERT_EQ(pref.getStreamKTileSchedulingMode(), HIPBLASLT_STREAMK_TILE_SCHEDULING_OFF);
}

TEST(aux_ext_test, gemm_preference_uniform_summation_order_default_is_handle_default)
{
    hipblaslt_ext::GemmPreference pref;
    ASSERT_EQ(pref.getUniformSummationOrder(), -1);
}

TEST(aux_ext_test, gemm_preference_uniform_summation_order_round_trip)
{
    hipblaslt_ext::GemmPreference pref;

    pref.setUniformSummationOrder(1);
    ASSERT_EQ(pref.getUniformSummationOrder(), 1);

    // GemmPreferenceImpl is copied member-wise by the hand-rolled copy
    // constructor and copy assignment, so both have to carry the new member.
    hipblaslt_ext::GemmPreference copy_constructed(pref);
    ASSERT_EQ(copy_constructed.getUniformSummationOrder(), 1);

    hipblaslt_ext::GemmPreference copy_assigned;
    copy_assigned = pref;
    ASSERT_EQ(copy_assigned.getUniformSummationOrder(), 1);

    pref.setUniformSummationOrder(0);
    ASSERT_EQ(pref.getUniformSummationOrder(), 0);
    ASSERT_EQ(copy_constructed.getUniformSummationOrder(), 1);
    ASSERT_EQ(copy_assigned.getUniformSummationOrder(), 1);
}

TEST(aux_attr_test, desc_streamk_tile_scheduling_ext_set_rejects_out_of_range)
{
    hipblasLtMatmulDesc_t desc = nullptr;
    ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
              HIPBLAS_STATUS_SUCCESS);

    for(int32_t valid : {int32_t{0}, int32_t{1}, int32_t{2}})
    {
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(desc,
                                                  HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT,
                                                  &valid,
                                                  sizeof(valid)),
                  HIPBLAS_STATUS_SUCCESS);
    }

    for(int32_t bad : {int32_t{-1}, int32_t{3}, int32_t{100}})
    {
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(desc,
                                                  HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT,
                                                  &bad,
                                                  sizeof(bad)),
                  HIPBLAS_STATUS_INVALID_VALUE);
    }

    ASSERT_EQ(hipblasLtMatmulDescDestroy(desc), HIPBLAS_STATUS_SUCCESS);
}

// Standalone gtests that pin coverage of the invalid-buffer-size branches in
// rocblaslt_auxiliary.cpp's matmul-descriptor and preference attribute
// set/get handlers for the three attributes added by this PR. Equivalent
// assertions exist in the YAML-driven aux_test cases, but those are not
// always exercised by the host-only coverage build.
TEST(aux_attr_test, desc_sm_count_target_set_rejects_undersized_buffer)
{
    hipblasLtMatmulDesc_t desc = nullptr;
    ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
              HIPBLAS_STATUS_SUCCESS);
    const int32_t value = 64;
    ASSERT_EQ(hipblasLtMatmulDescSetAttribute(desc,
                                              HIPBLASLT_MATMUL_DESC_SM_COUNT_TARGET,
                                              &value,
                                              sizeof(int32_t) - 1),
              HIPBLAS_STATUS_INVALID_VALUE);
    ASSERT_EQ(hipblasLtMatmulDescDestroy(desc), HIPBLAS_STATUS_SUCCESS);
}

TEST(aux_attr_test, desc_sm_count_target_get_rejects_undersized_buffer)
{
    hipblasLtMatmulDesc_t desc = nullptr;
    ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
              HIPBLAS_STATUS_SUCCESS);
    int32_t out         = 0;
    size_t  sizeWritten = 0;
    ASSERT_EQ(hipblasLtMatmulDescGetAttribute(desc,
                                              HIPBLASLT_MATMUL_DESC_SM_COUNT_TARGET,
                                              &out,
                                              sizeof(int32_t) - 1,
                                              &sizeWritten),
              HIPBLAS_STATUS_INVALID_VALUE);
    // sizeWritten must still report the required size so callers can resize.
    ASSERT_EQ(sizeWritten, sizeof(int32_t));
    ASSERT_EQ(hipblasLtMatmulDescDestroy(desc), HIPBLAS_STATUS_SUCCESS);
}

TEST(aux_attr_test, desc_streamk_tile_scheduling_ext_set_rejects_undersized_buffer)
{
    hipblasLtMatmulDesc_t desc = nullptr;
    ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
              HIPBLAS_STATUS_SUCCESS);
    const int32_t value = 1;
    ASSERT_EQ(hipblasLtMatmulDescSetAttribute(desc,
                                              HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT,
                                              &value,
                                              sizeof(int32_t) - 1),
              HIPBLAS_STATUS_INVALID_VALUE);
    ASSERT_EQ(hipblasLtMatmulDescDestroy(desc), HIPBLAS_STATUS_SUCCESS);
}

TEST(aux_attr_test, desc_streamk_tile_scheduling_ext_get_rejects_undersized_buffer)
{
    hipblasLtMatmulDesc_t desc = nullptr;
    ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
              HIPBLAS_STATUS_SUCCESS);
    int32_t out         = 0;
    size_t  sizeWritten = 0;
    ASSERT_EQ(hipblasLtMatmulDescGetAttribute(desc,
                                              HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT,
                                              &out,
                                              sizeof(int32_t) - 1,
                                              &sizeWritten),
              HIPBLAS_STATUS_INVALID_VALUE);
    ASSERT_EQ(sizeWritten, sizeof(int32_t));
    ASSERT_EQ(hipblasLtMatmulDescDestroy(desc), HIPBLAS_STATUS_SUCCESS);
}

TEST(aux_attr_test, pref_sm_count_target_set_rejects_undersized_buffer)
{
    hipblasLtMatmulPreference_t pref = nullptr;
    ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
    const int32_t value = 64;
    ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(pref,
                                                    HIPBLASLT_MATMUL_PREF_SM_COUNT_TARGET,
                                                    &value,
                                                    sizeof(int32_t) - 1),
              HIPBLAS_STATUS_INVALID_VALUE);
    ASSERT_EQ(hipblasLtMatmulPreferenceDestroy(pref), HIPBLAS_STATUS_SUCCESS);
}

TEST(aux_attr_test, pref_sm_count_target_get_rejects_undersized_buffer)
{
    hipblasLtMatmulPreference_t pref = nullptr;
    ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
    int32_t out         = 0;
    size_t  sizeWritten = 0;
    ASSERT_EQ(hipblasLtMatmulPreferenceGetAttribute(pref,
                                                    HIPBLASLT_MATMUL_PREF_SM_COUNT_TARGET,
                                                    &out,
                                                    sizeof(int32_t) - 1,
                                                    &sizeWritten),
              HIPBLAS_STATUS_INVALID_VALUE);
    ASSERT_EQ(hipblasLtMatmulPreferenceDestroy(pref), HIPBLAS_STATUS_SUCCESS);
}
