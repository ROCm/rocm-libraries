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

#pragma once

#if defined(__SANITIZE_ADDRESS__)
#define HIPBLASLT_TEST_ASAN_BUILD 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define HIPBLASLT_TEST_ASAN_BUILD 1
#endif
#endif
#ifndef HIPBLASLT_TEST_ASAN_BUILD
#define HIPBLASLT_TEST_ASAN_BUILD 0
#endif

#ifdef GOOGLE_TEST
#include <gtest/gtest.h>
#endif

#include "argument_model.hpp"
#include "hipblaslt_arguments.hpp"
#include "test_cleanup.hpp"
#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <hipblaslt/hipblaslt.h>
#include <initializer_list>
#include <iostream>
#include <mutex>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

// Begins the message of every test that stops because memory is short, so the test summary can
// list those tests.
#define MEMORY_SHORTAGE_STRING "Not enough memory: "

#ifdef GOOGLE_TEST
#define CHECK_SUCCESS(ERROR) ASSERT_EQ((ERROR), true)
// Extra macro so that macro arguments get expanded before calling Google Test
#define CHECK_HIP_ERROR2(ERROR) ASSERT_EQ(ERROR, hipSuccess)
#define CHECK_HIP_ERROR(ERROR) CHECK_HIP_ERROR2(ERROR)

// Whether test `test_name` fails, rather than skips, when memory is short. `setting` is the value
// of HIPBLASLT_TEST_FAIL_ON_MEMORY_SKIP: 0 always skips and any other value always fails. Unset or
// empty, a stop by the memory preflight skips, since the preflight measured the shortage. An
// allocation that fails after the preflight let the case run fails the tests that the quick and
// standard tiers select (smoke, quick and pre_checkin, matched as clients/tests/test_categories.yaml
// matches them), and skips the rest.
inline bool
    hipblaslt_memory_stop_fails(const char* setting, const std::string& test_name, bool preflight)
{
    if(setting && *setting)
        return strcmp(setting, "0") != 0;
    if(preflight)
        return false;
    for(const char* category : {"smoke", "quick", "pre_checkin"})
        if(test_name.find(category) != std::string::npos)
            return true;
    return false;
}

// hipblaslt_memory_stop_fails for the running test.
inline bool hipblaslt_memory_skip_fails(bool preflight)
{
    const auto*       info = ::testing::UnitTest::GetInstance()->current_test_info();
    const std::string name
        = info ? std::string(info->test_suite_name()) + "." + info->name() : std::string();
    return hipblaslt_memory_stop_fails(
        std::getenv("HIPBLASLT_TEST_FAIL_ON_MEMORY_SKIP"), name, preflight);
}

// Ends the test because memory is short, as WHY explains: a failure or a skip, as
// hipblaslt_memory_skip_fails decides.
#define STOP_FOR_MEMORY(WHY, PREFLIGHT)                      \
    do                                                       \
    {                                                        \
        if(hipblaslt_memory_skip_fails(PREFLIGHT))           \
            FAIL() << MEMORY_SHORTAGE_STRING << (WHY);       \
        else                                                 \
            GTEST_SKIP() << MEMORY_SHORTAGE_STRING << (WHY); \
    } while(0)

// Ends the test because the memory preflight found that the case does not fit.
#define SKIP_FOR_MEMORY(WHY) STOP_FOR_MEMORY(WHY, true)

// The tests that stopped because memory was short, for the summary at the end of the run.
class MemoryShortageLog
{
public:
    // Records the test when the message of one of its results contains MEMORY_SHORTAGE_STRING.
    void record(const std::string& test, const char* message)
    {
        const char* why = message ? strstr(message, MEMORY_SHORTAGE_STRING) : nullptr;
        if(!why)
            return;
        std::lock_guard<std::mutex> lock(m_mutex);
        m_entries.emplace_back(test, why + strlen(MEMORY_SHORTAGE_STRING));
    }

    size_t count() const
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_entries.size();
    }

    // One line per test with the reason, or an empty string when no test was short of memory.
    std::string summary() const
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if(m_entries.empty())
            return {};
        std::ostringstream s;
        s << "[ MEMORY   ] " << m_entries.size() << " test" << (m_entries.size() > 1 ? "s" : "")
          << " stopped because memory was short:\n";
        for(const auto& [test, why] : m_entries)
            s << "[ MEMORY   ] " << test << ": " << why << "\n";
        return s.str();
    }

private:
    mutable std::mutex                               m_mutex;
    std::vector<std::pair<std::string, std::string>> m_entries;
};

#define CHECK_DEVICE_ALLOCATION(ERROR)                                           \
    do                                                                           \
    {                                                                            \
        /* Use error__ in case ERROR contains "error" */                         \
        hipError_t error__ = (ERROR);                                            \
        if(error__ == hipErrorOutOfMemory)                                       \
            STOP_FOR_MEMORY("a device allocation failed: out of memory", false); \
        else if(error__ != hipSuccess)                                           \
        {                                                                        \
            FAIL() << hipGetErrorString(error__);                                \
            return;                                                              \
        }                                                                        \
    } while(0)

// This wraps the hipBLASLt call with catch_signals_and_exceptions_as_failures().
// By placing it at the hipBLASLt call site, memory resources are less likely to
// be leaked in the event of a caught signal.
#define EXPECT_HIPBLAS_STATUS(STATUS, EXPECT)                 \
    do                                                        \
    {                                                         \
        volatile bool signal_or_exception = true;             \
        /* Use status__ in case STATUS contains "status" */   \
        hipblasStatus_t status__;                             \
        catch_signals_and_exceptions_as_failures([&] {        \
            status__            = (STATUS);                   \
            signal_or_exception = false;                      \
        });                                                   \
        if(signal_or_exception)                               \
            return;                                           \
        { /* localize status for ASSERT_EQ message */         \
            hipblasStatus_t status_ = status__;               \
            ASSERT_EQ(status_, EXPECT); /* prints "status" */ \
        }                                                     \
    } while(0)

// WHY is empty when the host allocations succeeded, and otherwise says which one failed.
#define CHECK_HOST_ALLOCATION(WHY)         \
    do                                     \
    {                                      \
        std::string why__ = (WHY);         \
        if(!why__.empty())                 \
            STOP_FOR_MEMORY(why__, false); \
    } while(0)

#define CHECK_SOLUTION_FOUND(SOL_COUNT)     \
    do                                      \
    {                                       \
        if(SOL_COUNT == 0)                  \
        {                                   \
            FAIL() << "NO solution found!"; \
            return;                         \
        }                                   \
    } while(0)

#define CHECK_RETURNED_WORKSPACE_SIZE(WORKSPACE_SIZE, MAX_WORKSPACE_SIZE)         \
    do                                                                            \
    {                                                                             \
        if(WORKSPACE_SIZE > MAX_WORKSPACE_SIZE)                                   \
        {                                                                         \
            FAIL() << "Returned workspace size (" << WORKSPACE_SIZE << ") is    \
                    larger than user allocated (" \
                   << MAX_WORKSPACE_SIZE << ")!";                                 \
            return;                                                               \
        }                                                                         \
    } while(0)
#else // GOOGLE_TEST

inline void hipblaslt_expect_status(hipblasStatus_t status, hipblasStatus_t expect)
{
    if(status != expect)
    {
        hipblaslt_cerr << "hipBLASLt status error: Expected " << hipblas_status_to_string(expect)
                       << ", received " << hipblas_status_to_string(status) << std::endl;
        if(expect == HIPBLAS_STATUS_SUCCESS)
            exit(EXIT_FAILURE);
    }
}

#define CHECK_HIP_ERROR(ERROR)                                                           \
    do                                                                                   \
    {                                                                                    \
        /* Use error__ in case ERROR contains "error" */                                 \
        hipError_t error__ = (ERROR);                                                    \
        if(error__ != hipSuccess)                                                        \
        {                                                                                \
            hipblaslt_cerr << "error: " << hipGetErrorString(error__) << " (" << error__ \
                           << ") at " __FILE__ ":" << __LINE__ << std::endl;             \
            exit(EXIT_FAILURE);                                                          \
        }                                                                                \
    } while(0)

#define CHECK_DEVICE_ALLOCATION CHECK_HIP_ERROR

#define SKIP_FOR_MEMORY(WHY)                                                         \
    do                                                                               \
    {                                                                                \
        hipblaslt_cerr << "error: " << MEMORY_SHORTAGE_STRING << (WHY) << std::endl; \
        return;                                                                      \
    } while(0)

#define CHECK_HOST_ALLOCATION(WHY)                                                       \
    do                                                                                   \
    {                                                                                    \
        std::string why__ = (WHY);                                                       \
        if(!why__.empty())                                                               \
        {                                                                                \
            hipblaslt_cerr << "error: " << MEMORY_SHORTAGE_STRING << why__ << std::endl; \
            exit(EXIT_FAILURE);                                                          \
        }                                                                                \
    } while(0)

#define EXPECT_HIPBLAS_STATUS hipblaslt_expect_status

#define CHECK_SUCCESS(ERROR) \
    if(!(ERROR))             \
        exit(EXIT_FAILURE);

#define CHECK_SOLUTION_FOUND(SOL_COUNT)                                                \
    do                                                                                 \
    {                                                                                  \
        if(SOL_COUNT == 0)                                                             \
        {                                                                              \
            hipblaslt_cerr << "error: NO solution found! at " __FILE__ ":" << __LINE__ \
                           << std::endl;                                               \
            return;                                                                    \
        }                                                                              \
    } while(0)
#define CHECK_RETURNED_WORKSPACE_SIZE(WORKSPACE_SIZE, MAX_WORKSPACE_SIZE)                \
    do                                                                                   \
    {                                                                                    \
        if(WORKSPACE_SIZE > MAX_WORKSPACE_SIZE)                                          \
        {                                                                                \
            hipblaslt_cerr << "Returned workspace size (" << WORKSPACE_SIZE << ") is   \
                           larger than user allocated(" \
                           << MAX_WORKSPACE_SIZE << ")!"                                 \
                           << " at " __FILE__ ":" << __LINE__ << std::endl;              \
            return;                                                                      \
        }                                                                                \
    } while(0)
#endif // GOOGLE_TEST

#define CHECK_HIPBLASLT_ERROR2(STATUS) EXPECT_HIPBLAS_STATUS(STATUS, HIPBLAS_STATUS_SUCCESS)
#define CHECK_HIPBLASLT_ERROR(STATUS) CHECK_HIPBLASLT_ERROR2(STATUS)

#ifdef GOOGLE_TEST

/* ============================================================================================ */
// Returns true when a parameter is a known bug that must not run on the current
// GPU platform: either it was tagged unconditionally at gentest time
// (category == "known_bug" from known_bugs.yaml) or the current arch is listed in
// the entry's known_bug_platforms. INSTANTIATE_TEST_CATEGORY (below) uses this to
// drop such parameters before they register as tests.
bool is_known_bug_for_platform(const Arguments& arg);

// freivalds cases in the stress category need tens of GiB, and those in sdc_hunt run for many
// minutes. A run whose filter selects nothing in particular (no filter, "*", or exclusions only,
// as in Math CI's unfiltered precheckin) skips both. A stress case runs under any other filter,
// and a memory shortfall skips it with the amounts. An sdc_hunt case runs only when a positive
// pattern names sdc_hunt: a broad filter such as *matmul* would otherwise spend most of a
// suite's time limit on it.
inline bool hipblaslt_category_needs_a_filter(const char* category)
{
    return !strcmp(category, "stress") || !strcmp(category, "sdc_hunt");
}

inline bool hipblaslt_category_needs_its_name_in_the_filter(const char* category)
{
    return !strcmp(category, "sdc_hunt");
}

inline bool hipblaslt_gtest_filter_given()
{
    const std::string filter   = ::testing::GTEST_FLAG(filter);
    const std::string positive = filter.substr(0, filter.find('-'));
    return !positive.empty() && positive != "*";
}

// A category name has no ':', so finding it in the positive part of the filter means one of
// the ':'-separated positive patterns contains it.
inline bool hipblaslt_gtest_filter_names(const char* category)
{
    const std::string filter   = ::testing::GTEST_FLAG(filter);
    const std::string positive = filter.substr(0, filter.find('-'));
    return positive.find(category) != std::string::npos;
}

inline bool hipblaslt_skip_on_demand_case(const Arguments& arg)
{
    if(!arg.freivalds || !hipblaslt_category_needs_a_filter(arg.category))
        return false;
    if(hipblaslt_category_needs_its_name_in_the_filter(arg.category))
        return !hipblaslt_gtest_filter_names(arg.category);
    return !hipblaslt_gtest_filter_given();
}

#define SKIP_UNLESS_SELECTED_BY_FILTER()                                                     \
    do                                                                                       \
    {                                                                                        \
        const auto& _sf_arg = GetParam();                                                    \
        if(hipblaslt_skip_on_demand_case(_sf_arg))                                           \
            GTEST_SKIP() << "the " << _sf_arg.category                                       \
                         << " freivalds cases run only on request, for example "             \
                            "--gtest_filter=*"                                               \
                         << _sf_arg.category << "*";                                         \
    } while(0)

// The tests are instantiated by filtering through the RocBlasLt_Data stream
// The filter is by category and by the type_filter() and function_filter()
// functions in the testclass
#define INSTANTIATE_TEST_CATEGORY(testclass, category)                         \
    INSTANTIATE_TEST_SUITE_P(                                                  \
        category,                                                              \
        testclass,                                                             \
        testing::ValuesIn(HipBlasLt_TestData::begin([](const Arguments& arg) { \
                              return !is_known_bug_for_platform(arg)           \
                                     && testclass::function_filter(arg)        \
                                     && testclass::type_filter(arg);           \
                          }),                                                  \
                          HipBlasLt_TestData::end()),                          \
        testclass::PrintToStringParamName());

#if !defined(_WIN32) && defined(GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST)
#define HIPBLASLT_ALLOW_UNINSTANTIATED_GTEST(testclass) \
    GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(testclass);
#else
#define HIPBLASLT_ALLOW_UNINSTANTIATED_GTEST(testclass)
#endif

// Instantiate all test categories
#define INSTANTIATE_TEST_CATEGORIES(testclass)      \
    HIPBLASLT_ALLOW_UNINSTANTIATED_GTEST(testclass) \
    INSTANTIATE_TEST_CATEGORY(testclass, _)

// Category based intantiation requires pass of large yaml data for each category
// Using single '_' named category and category name is moved to test name prefix
// gtest_filter should be able to select same test subsets
// INSTANTIATE_TEST_CATEGORY(testclass, quick)       \
// INSTANTIATE_TEST_CATEGORY(testclass, pre_checkin) \
// INSTANTIATE_TEST_CATEGORY(testclass, nightly)     \
// INSTANTIATE_TEST_CATEGORY(testclass, multi_gpu)   \
// INSTANTIATE_TEST_CATEGORY(testclass, HMM)         \
// INSTANTIATE_TEST_CATEGORY(testclass, known_bug)

// Function to catch signals and exceptions as failures
void catch_signals_and_exceptions_as_failures(std::function<void()> test, bool set_alarm = false);

// Macro to call catch_signals_and_exceptions_as_failures() with a lambda expression
#define CATCH_SIGNALS_AND_EXCEPTIONS_AS_FAILURES(test) \
    catch_signals_and_exceptions_as_failures([&] { test; }, true)

// Function to catch signals and exceptions as failures
void launch_test_on_threads(std::function<void()> test,
                            size_t                numThreads,
                            size_t                numStreams,
                            size_t                numDevices);

// Macro to call catch_signals_and_exceptions_as_failures() with a lambda expression
#define LAUNCH_TEST_ON_THREADS(test, threads, streams, devices) \
    launch_test_on_threads([&] { test; }, threads, streams, devices)

// Function to catch signals and exceptions as failures
void launch_test_on_streams(std::function<void()> test, size_t numStreams, size_t numDevices);

// Macro to call catch_signals_and_exceptions_as_failures() with a lambda expression
#define LAUNCH_TEST_ON_STREAMS(test, streams, devices) \
    launch_test_on_streams([&] { test; }, streams, devices)

// Macro to run test across threads
#define RUN_TEST_ON_THREADS_STREAMS(test)                                                    \
    do                                                                                       \
    {                                                                                        \
        const auto& arg          = GetParam();                                               \
        size_t      threads      = arg.threads;                                              \
        size_t      streams      = arg.streams;                                              \
        size_t      devices      = arg.devices;                                              \
        int         availDevices = 0;                                                        \
        bool        HMM          = arg.HMM;                                                  \
        CHECK_HIP_ERROR(hipGetDeviceCount(&availDevices));                                   \
        if(devices > availDevices)                                                           \
        {                                                                                    \
            SUCCEED() << TOO_MANY_DEVICES_STRING;                                            \
            return;                                                                          \
        }                                                                                    \
        else if(HMM)                                                                         \
        {                                                                                    \
            for(int i = 0; i < devices; i++)                                                 \
            {                                                                                \
                int flag = 0;                                                                \
                CHECK_HIP_ERROR(hipDeviceGetAttribute(                                       \
                    &flag, hipDeviceAttribute_t(hipDeviceAttributeManagedMemory), i)); \
                if(!flag)                                                                    \
                {                                                                            \
                    SUCCEED() << HMM_NOT_SUPPORTED;                                          \
                    return;                                                                  \
                }                                                                            \
            }                                                                                \
        }                                                                                    \
        g_stream_pool.reset(devices, streams);                                               \
        if(threads)                                                                          \
            LAUNCH_TEST_ON_THREADS(test, threads, streams, devices);                         \
        else                                                                                 \
            LAUNCH_TEST_ON_STREAMS(test, streams, devices);                                  \
    } while(0)

// Thread worker class
class thread_pool
{
    std::atomic_bool                                                 m_done{false};
    std::queue<std::pair<std::function<void()>, std::promise<void>>> m_work_queue;
    std::vector<std::thread>                                         m_threads;
    std::mutex                                                       m_mutex;
    std::condition_variable                                          m_cond;

    void worker_thread();

public:
    thread_pool();
    ~thread_pool()
    {
        shutdown();
    }

    // Call from the main thread after all submitted tests have completed.
    void shutdown();
    void submit(std::function<void()> func, std::promise<void> promise);
};

class stream_pool
{
    std::vector<std::vector<hipStream_t>> m_streams;

public:
    stream_pool() = default;

    void reset(size_t numDevices = 0, size_t numStreams = 0);

    ~stream_pool()
    {
        reset();
    }

    auto& operator[](size_t deviceId)
    {
        return m_streams.at(deviceId);
    }
};

extern stream_pool g_stream_pool;
extern thread_pool g_thread_pool;

extern thread_local std::unique_ptr<std::function<void(hipblasLtHandle_t)>> t_set_stream_callback;

/* ============================================================================================ */
/*! \brief  Normalized test name to conform to Google Tests */
// The template parameter is only used to generate multiple instantiations with distinct static local variables
template <typename>
class RocBlasLt_TestName
{
    std::ostringstream m_str;

public:
    explicit RocBlasLt_TestName(const char* name)
    {
        m_str << name << '_';
    }

    // Convert stream to normalized Google Test name
    // rvalue reference qualified so that it can only be called once
    // The name should only be generated once before the stream is destroyed
    operator std::string() &&
    {
        // This table is private to each instantation of RocBlasLt_TestName
        // Placed inside function to avoid dependency on initialization order
        static std::unordered_map<std::string, size_t>* table = test_cleanup::allocate(&table);
        std::string RocBlasLt_TestName_to_string(std::unordered_map<std::string, size_t>&,
                                                 const std::ostringstream&);
        return RocBlasLt_TestName_to_string(*table, m_str);
    }

    // Stream output operations
    template <typename U> // Lvalue LHS
    friend RocBlasLt_TestName& operator<<(RocBlasLt_TestName& name, U&& obj)
    {
        name.m_str << std::forward<U>(obj);
        return name;
    }

    template <typename U> // Rvalue LHS
    friend RocBlasLt_TestName&& operator<<(RocBlasLt_TestName&& name, U&& obj)
    {
        name.m_str << std::forward<U>(obj);
        return std::move(name);
    }

    RocBlasLt_TestName()                                     = default;
    RocBlasLt_TestName(const RocBlasLt_TestName&)            = delete;
    RocBlasLt_TestName& operator=(const RocBlasLt_TestName&) = delete;
};

bool hipblaslt_client_global_filters(const Arguments& args);

// ----------------------------------------------------------------------------
// RocBlasLt_Test base class. All non-legacy hipBLASLt Google tests derive from it.
// It defines a type_filter_functor() and a PrintToStringParamName class
// which calls name_suffix() in the derived class to form the test name suffix.
// ----------------------------------------------------------------------------
template <typename TEST, class FILTER>
class RocBlasLt_Test : public testing::TestWithParam<Arguments>
{
protected:
    // This template functor returns true if the type arguments are valid.
    // It converts a FILTER specialization to bool to test type matching.
    struct type_filter_functor
    {
        bool operator()(const Arguments& args)
        {
            // additional global filters applied first
            if(!hipblaslt_client_global_filters(args))
                return false;

            return static_cast<bool>(FILTER{});
        }
    };

public:
    // Wrapper functor class which calls name_suffix()
    struct PrintToStringParamName
    {
        std::string operator()(const testing::TestParamInfo<Arguments>& info) const
        {
            std::string name(info.param.category);
            name += "_";
            name += TEST::name_suffix(info.param);
            return name;
        }
    };
};

// Function to set up signal handlers
void hipblaslt_test_sigaction();

#endif // GOOGLE_TEST

// ----------------------------------------------------------------------------
// Normal tests which return true when converted to bool
// ----------------------------------------------------------------------------
struct hipblaslt_test_valid
{
    // Return true to indicate the type combination is valid, for filtering
    virtual explicit operator bool() final
    {
        return true;
    }

    // Require derived class to define functor which takes (const Arguments &)
    virtual void operator()(const Arguments&) = 0;

    virtual ~hipblaslt_test_valid() = default;
};

// ----------------------------------------------------------------------------
// Error case which returns false when converted to bool. A void specialization
// of the FILTER class template above, should be derived from this class, in
// order to indicate that the type combination is invalid.
// ----------------------------------------------------------------------------
struct hipblaslt_test_invalid
{
    // Return false to indicate the type combination is invalid, for filtering
    virtual explicit operator bool() final
    {
        return false;
    }

    // If this specialization is actually called, print fatal error message
    virtual void operator()(const Arguments& arg) final
    {
        static constexpr char msg[] = "Internal error: Test called with invalid types";

#ifdef GOOGLE_TEST
        FAIL() << msg;
#else
        hipblaslt_cerr << msg << std::endl;
        hipblaslt_cerr << "function: " << arg.function << " types: "
                       << " a: " << hip_datatype_to_string(arg.a_type)
                       << " b: " << hip_datatype_to_string(arg.b_type)
                       << " c: " << hip_datatype_to_string(arg.c_type)
                       << " d: " << hip_datatype_to_string(arg.d_type)
                       << " compute:" << hipblas_computetype_to_string(arg.compute_type)
                       << std::endl;
        hipblaslt_abort();
#endif
    }

    virtual ~hipblaslt_test_invalid() = default;
};
