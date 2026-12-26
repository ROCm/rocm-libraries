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

#include "d_vector.hpp"
#include "hipblaslt_data.hpp"
#include "hipblaslt_init.hpp"
#include "hipblaslt_parse_data.hpp"
#include "hipblaslt_test.hpp"
#include "memory_estimate_check.hpp"
#include "test_cleanup.hpp"
#include "utility.hpp"

#ifdef HIPBLASLT_ENABLE_A2A_SDMA_CLIENTS
namespace hipblaslt_bench
{
    int run_rank_child();
}
#endif

#include <climits>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace testing;

class ConfigurableEventListener : public TestEventListener
{
    TestEventListener* const eventListener;
    MemoryShortageLog        memory_shortages;
    std::string              current_test; // suite.name of the running test

public:
    bool showTestCases      = true; // Show the names of each test case.
    bool showTestNames      = true; // Show the names of each test.
    bool showSuccesses      = true; // Show each success.
    bool showInlineFailures = true; // Show each failure as it occurs.
    bool showEnvironment    = true; // Show the setup of the global environment.

    explicit ConfigurableEventListener(TestEventListener* theEventListener)
        : eventListener(theEventListener)
    {
    }

    ~ConfigurableEventListener() override
    {
        delete eventListener;
    }

    void OnTestProgramStart(const UnitTest& unit_test) override
    {
        eventListener->OnTestProgramStart(unit_test);
    }

    void OnTestIterationStart(const UnitTest& unit_test, int iteration) override
    {
        eventListener->OnTestIterationStart(unit_test, iteration);
    }

    void OnEnvironmentsSetUpStart(const UnitTest& unit_test) override
    {
        if(showEnvironment)
            eventListener->OnEnvironmentsSetUpStart(unit_test);
    }

    void OnEnvironmentsSetUpEnd(const UnitTest& unit_test) override
    {
        if(showEnvironment)
            eventListener->OnEnvironmentsSetUpEnd(unit_test);
    }

    void OnTestCaseStart(const TestCase& test_case) override
    {
        if(showTestCases)
            eventListener->OnTestCaseStart(test_case);
    }

    void OnTestStart(const TestInfo& test_info) override
    {
        // OnTestPartResult runs under the lock that UnitTest::current_test_info() takes, so the
        // name is kept here.
        current_test = std::string(test_info.test_suite_name()) + "." + test_info.name();
        if(showTestNames)
            eventListener->OnTestStart(test_info);
    }

    void OnTestPartResult(const TestPartResult& result) override
    {
        memory_shortages.record(current_test, result.message());
        eventListener->OnTestPartResult(result);
    }

    void OnTestEnd(const TestInfo& test_info) override
    {
        if(test_info.result()->Failed() ? showInlineFailures : showSuccesses)
            eventListener->OnTestEnd(test_info);
    }

    void OnTestCaseEnd(const TestCase& test_case) override
    {
        if(showTestCases)
            eventListener->OnTestCaseEnd(test_case);
    }

    void OnEnvironmentsTearDownStart(const UnitTest& unit_test) override
    {
        if(showEnvironment)
            eventListener->OnEnvironmentsTearDownStart(unit_test);
    }

    void OnEnvironmentsTearDownEnd(const UnitTest& unit_test) override
    {
        if(showEnvironment)
            eventListener->OnEnvironmentsTearDownEnd(unit_test);
    }

    void OnTestIterationEnd(const UnitTest& unit_test, int iteration) override
    {
        eventListener->OnTestIterationEnd(unit_test, iteration);
    }

    void OnTestProgramEnd(const UnitTest& unit_test) override
    {
        hipblaslt_cout << memory_shortages.summary() << std::flush;
        if(auto peak = peak_resident_bytes())
        {
            char gib[32];
            snprintf(gib, sizeof(gib), "%.2f", double(*peak) / double(size_t(1) << 30));
            hipblaslt_cout << "[ PEAK RSS ] " << gib << " GiB of host memory" << std::endl;
        }
        eventListener->OnTestProgramEnd(unit_test);
    }
};

// Set the listener for Google Tests
static void hipblaslt_set_listener()
{
    // remove the default listener
    auto& listeners       = testing::UnitTest::GetInstance()->listeners();
    auto  default_printer = listeners.Release(listeners.default_result_printer());

    // add our listener, by default everything is on (the same as using the default listener)
    // here I am turning everything off so I only see the 3 lines for the result
    // (plus any failures at the end), like:

    // [==========] Running 149 tests from 53 test cases.
    // [==========] 149 tests from 53 test cases ran. (1 ms total)
    // [  PASSED  ] 149 tests.
    //
    auto* listener       = new ConfigurableEventListener(default_printer);
    auto* gtest_listener = getenv("GTEST_LISTENER");

    if(gtest_listener && !strcmp(gtest_listener, "NO_PASS_LINE_IN_LOG"))
    {
        listener->showTestNames      = false;
        listener->showSuccesses      = false;
        listener->showInlineFailures = false;
    }

    listeners.Append(listener);
    listeners.Append(new HostPoolReleaseListener);
}

static void hipblaslt_print_usage_warning()
{
    std::string warning(
        "parsing of test data may take a couple minutes before any test output appears...");

    hipblaslt_cout << "info: " << warning << "\n" << std::endl;
}

static std::string hipblaslt_capture_args(int argc, char** argv)
{
    std::ostringstream cmdLine;
    cmdLine << "command line: ";
    for(int i = 0; i < argc; i++)
    {
        if(argv[i])
            cmdLine << std::string(argv[i]) << " ";
    }
    return cmdLine.str();
}

// Remove host_side_fill_kernel flag so gtest does not reject it
static void hipblaslt_gtest_check_host_side_fill_kernel_flags(int& argc, char** argv)
{
    char** dst = argv + 1;
    for(int i = 1; i < argc; ++i)
    {
        if(!strcmp(argv[i], "--host_side_fill_kernel"))
            set_host_side_fill_kernel_state(true);
        else
            *dst++ = argv[i];
    }
    *dst = nullptr;
    argc = static_cast<int>(dst - argv);
}

static void hipblaslt_print_args(const std::string& args)
{
    hipblaslt_cout << args << std::endl;
    hipblaslt_cout.flush();
}

// Spawned by a test that re-launches this binary, which passes the role as the
// first argument. The process plays that role and exits without reaching
// Google Test.
static void hipblaslt_gtest_run_child(int argc, char** argv)
{
    if(argc < 2 || argv[1] == nullptr)
        return;
#ifdef HIPBLASLT_ENABLE_A2A_SDMA_CLIENTS
    if(!strcmp(argv[1], "--a2a-rank-child"))
        std::exit(hipblaslt_bench::run_rank_child());
#endif
}

// Device Query
static void hipblaslt_set_test_device()
{
    hipDeviceProp_t props;
    int device_id    = 0;
    int device_count = query_device_property(device_id, props);
    if(device_count <= device_id)
    {
        hipblaslt_cerr << "Error: invalid device ID. There may not be such device ID." << std::endl;
        exit(-1);
    }
    set_device(device_id);
}

// Threadsafe death tests start a new copy of this binary with execv(argv[0]),
// which does not search PATH. A binary started by bare name through PATH would
// fail every death test, so give Google Test the binary's own path instead.
static void hipblaslt_gtest_resolve_argv0(char** argv)
{
#ifndef _WIN32
    static char self[PATH_MAX];
    if(argv[0] != nullptr && std::strchr(argv[0], '/') == nullptr
       && realpath("/proc/self/exe", self) != nullptr)
        argv[0] = self;
#endif
}

// hipblaslt_parse_data removes --data and --yaml from argv, but death tests
// start their new copy from the argv Google Test saves. Without this, the copy
// reads the default data file, which may not exist, and exits while
// registering tests. Standard input can't be read a second time.
static std::vector<char*> hipblaslt_gtest_argv_with_data(int argc, char** argv)
{
    static std::string dataOption = "--data";
    static std::string dataFile   = HipBlasLt_TestData::get_filename();

    std::vector<char*> gtestArgv(argv, argv + argc);
    if(dataFile != "/dev/stdin")
    {
        gtestArgv.push_back(dataOption.data());
        gtestArgv.push_back(dataFile.data());
    }
    gtestArgv.push_back(nullptr);
    return gtestArgv;
}

/*****************
 * Main function *
 *****************/
int main(int argc, char** argv)
{
    hipblaslt_gtest_run_child(argc, argv);

    std::string args = hipblaslt_capture_args(argc, argv);

    hipblaslt_gtest_check_host_side_fill_kernel_flags(argc, argv);
    if(host_side_fill_kernel())
        hipblaslt_cout << "info: --host_side_fill_kernel enabled (device matrix init via host + hipMemcpy)\n"
                       << std::endl;

    // Set signal handler
    hipblaslt_test_sigaction();

    hipblaslt_print_version();

    // Set test device
    hipblaslt_set_test_device();

    hipblaslt_print_usage_warning();

    // Set data file path
    hipblaslt_parse_data(argc, argv, hipblaslt_exepath() + "hipblaslt_gtest.data");

    // Initialize Google Tests
    hipblaslt_gtest_resolve_argv0(argv);
    std::vector<char*> gtestArgv = hipblaslt_gtest_argv_with_data(argc, argv);
    int                gtestArgc = static_cast<int>(gtestArgv.size()) - 1;
    testing::InitGoogleTest(&gtestArgc, gtestArgv.data());

    // Free up all temporary data generated during test creation
    test_cleanup::cleanup();

    // Set Google Test listener
    hipblaslt_set_listener();

    // Run the tests
    int status = RUN_ALL_TESTS();

    // Join workers before GoogleTest tears down its thread-local state.
    g_thread_pool.shutdown();

    // Failures printed at end for reporting so repeat version info
    hipblaslt_print_version();

    // end test results with command line
    hipblaslt_print_args(args);

    //hipblaslt_shutdown();

    return status;
}
