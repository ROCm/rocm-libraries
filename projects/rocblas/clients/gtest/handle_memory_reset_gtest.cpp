/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell cop-
 * ies of the Software, and to permit persons to whom the Software is furnished
 * to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IM-
 * PLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
 * FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 * COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
 * IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNE-
 * CTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *
 * ************************************************************************ */

#include "client_utility.hpp"
#include "rocblas.hpp"
#include "rocblas_data.hpp"
#include "rocblas_datatype2string.hpp"
#include "rocblas_test.hpp"
#include "type_dispatch.hpp"
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

// ROCM-34980: rocblas_set_workspace(handle, NULL, 0) and rocblas_set_device_memory_size(handle, 0)
// used to leave the handle with a 0 byte pool for the rest of its life. GEMM takes its workspace
// budget from the pool it already has, so hipBLASLt lost split-K and ran 50-200x slower.
//
// Both calls must instead give back a rocBLAS-managed pool of the same size a fresh handle was
// created with, whatever ROCBLAS_DEVICE_MEMORY_SIZE or the thread-local size holds, and must
// leave a pending thread-local size for the next handle untouched.
namespace
{
    constexpr size_t c_mib = size_t(1) << 20;

    // Sizes that differ from each other, all multiples of 64 bytes so
    // rocblas_set_device_memory_size rounds nothing. They are also far from any default pool
    // size, so a reset that kept one of them would not match the initial size.
    constexpr size_t c_small_size = 1 * c_mib; // perturbs a handle before a reset
    constexpr size_t c_env_size   = 2 * c_mib; // ROCBLAS_DEVICE_MEMORY_SIZE
    constexpr size_t c_thread_local_size
        = 3 * c_mib; // rocblas_device_malloc_set_default_memory_size

    constexpr const char* c_env_memory_size  = "ROCBLAS_DEVICE_MEMORY_SIZE";
    constexpr const char* c_env_stream_order = "ROCBLAS_STREAM_ORDER_ALLOC";

    // rocBLAS reads these on every handle creation, through getenv on Linux and
    // GetEnvironmentVariableA on Windows, so both are set the same way here.
    void set_env_var(const char* name, const char* value)
    {
#ifdef WIN32
        _putenv_s(name, value ? value : "");
#else
        if(value)
            setenv(name, value, 1);
        else
            unsetenv(name);
#endif
    }

    // Restores an environment variable however the test leaves, since every later test in
    // the process creates handles from the same environment.
    class scoped_env
    {
    public:
        explicit scoped_env(const char* name)
            : m_name(name)
        {
            if(const char* old = getenv(name))
            {
                m_had_value = true;
                m_old_value = old;
            }
        }

        ~scoped_env()
        {
            set_env_var(m_name, m_had_value ? m_old_value.c_str() : nullptr);
        }

        scoped_env(const scoped_env&) = delete;
        scoped_env& operator=(const scoped_env&) = delete;

        void set(const char* value) const
        {
            set_env_var(m_name, value);
        }

        void set(size_t value) const
        {
            set_env_var(m_name, std::to_string(value).c_str());
        }

        void unset() const
        {
            set_env_var(m_name, nullptr);
        }

    private:
        const char* m_name;
        bool        m_had_value = false;
        std::string m_old_value;
    };

    // Owns the calling thread's pending one-shot size: clears it on entry so no earlier test
    // leaks into this one, and on exit so a failed expectation cannot leak into the next.
    class scoped_pending_thread_local_size
    {
    public:
        scoped_pending_thread_local_size()
        {
            clear();
        }

        ~scoped_pending_thread_local_size()
        {
            clear();
        }

        scoped_pending_thread_local_size(const scoped_pending_thread_local_size&) = delete;
        scoped_pending_thread_local_size& operator=(const scoped_pending_thread_local_size&)
            = delete;

        void set(size_t size) const
        {
            rocblas_device_malloc_set_default_memory_size(size);
        }

        void clear() const
        {
            rocblas_device_malloc_set_default_memory_size(0);
        }
    };

    struct handle_deleter
    {
        void operator()(rocblas_handle handle) const
        {
            rocblas_destroy_handle(handle);
        }
    };
    using handle_ptr = std::unique_ptr<_rocblas_handle, handle_deleter>;

    // A creation failure throws so it reports as a test failure instead of a null handle
    // being used by the expectations that follow.
    handle_ptr make_handle()
    {
        rocblas_handle handle = nullptr;
        rocblas_status status = rocblas_create_handle(&handle);
        if(status != rocblas_status_success)
            throw std::runtime_error(std::string("rocblas_create_handle failed: ")
                                     + rocblas_status_to_string(status));
        return handle_ptr(handle);
    }

    enum class pool_owner
    {
        rocblas_managed,
        user_managed, // fixed size allocated by rocBLAS
        user_owned, // caller's workspace from rocblas_set_workspace
    };

    void expect_pool(const std::string& what, rocblas_handle handle, size_t size, pool_owner owner)
    {
        SCOPED_TRACE(what);

        size_t actual = ~size_t(0);
        CHECK_ROCBLAS_ERROR(rocblas_get_device_memory_size(handle, &actual));
        EXPECT_EQ(actual, size);

        // user_owned is the one state where neither query is true.
        EXPECT_EQ(rocblas_is_managing_device_memory(handle), owner == pool_owner::rocblas_managed);
        EXPECT_EQ(rocblas_is_user_managing_device_memory(handle),
                  owner == pool_owner::user_managed);
    }

    struct reset_api
    {
        const char* name;
        rocblas_status (*call)(rocblas_handle handle, void* workspace);
    };

    // Everything rocblas_set_workspace documents as returning to rocBLAS-managed memory, plus
    // rocblas_set_device_memory_size(handle, 0).
    const reset_api c_reset_apis[] = {
        {"rocblas_set_device_memory_size(handle, 0)",
         [](rocblas_handle handle, void*) { return rocblas_set_device_memory_size(handle, 0); }},
        {"rocblas_set_workspace(handle, NULL, 0)",
         [](rocblas_handle handle, void*) { return rocblas_set_workspace(handle, nullptr, 0); }},
        {"rocblas_set_workspace(handle, ptr, 0)",
         [](rocblas_handle handle, void* workspace) {
             return rocblas_set_workspace(handle, workspace, 0);
         }},
        {"rocblas_set_workspace(handle, NULL, size)",
         [](rocblas_handle handle, void*) {
             return rocblas_set_workspace(handle, nullptr, c_small_size);
         }},
    };

    // A state to put the handle in before a reset, so the reset has something to undo.
    struct perturbation
    {
        const char* name;
        rocblas_status (*apply)(rocblas_handle handle, void* workspace);
        size_t     size; // 0 means the initial size of a fresh handle
        pool_owner owner;
    };

    const perturbation c_perturbations[] = {
        {"already default", nullptr, 0, pool_owner::rocblas_managed},
        {"user-managed size",
         [](rocblas_handle handle, void*) {
             return rocblas_set_device_memory_size(handle, c_small_size);
         },
         c_small_size,
         pool_owner::user_managed},
        {"user-owned workspace",
         [](rocblas_handle handle, void* workspace) {
             return rocblas_set_workspace(handle, workspace, c_small_size);
         },
         c_small_size,
         pool_owner::user_owned},
    };

    // Every reset, from every starting state, must land on a rocBLAS-managed pool of the
    // initial size.
    void expect_resets_restore_default(const std::string& mode,
                                       rocblas_handle     handle,
                                       void*              workspace,
                                       size_t             initial_size)
    {
        for(const auto& start : c_perturbations)
        {
            for(const auto& reset : c_reset_apis)
            {
                const std::string what
                    = mode + ": " + reset.name + " from " + start.name + " state";
                SCOPED_TRACE(what);

                if(start.apply)
                    CHECK_ROCBLAS_ERROR(start.apply(handle, workspace));
                expect_pool(what + ", before reset",
                            handle,
                            start.size ? start.size : initial_size,
                            start.owner);

                CHECK_ROCBLAS_ERROR(reset.call(handle, workspace));
                expect_pool(
                    what + ", after reset", handle, initial_size, pool_owner::rocblas_managed);
            }
        }
    }

    // Initial pool of a newly created handle: ROCBLAS_DEVICE_MEMORY_SIZE, then the pending
    // thread-local size, then the initial size of a fresh handle.
    void expect_new_handle_precedence(const std::string&                      mode,
                                      const scoped_env&                       env_size,
                                      const scoped_pending_thread_local_size& thread_local_size,
                                      size_t                                  initial_size)
    {
        env_size.unset();
        thread_local_size.clear();

        // Thread-local size alone applies to exactly one handle, then is consumed.
        thread_local_size.set(c_thread_local_size);
        {
            auto first = make_handle();
            expect_pool(mode + ": new handle, thread-local size only",
                        first.get(),
                        c_thread_local_size,
                        pool_owner::rocblas_managed);
            auto second = make_handle();
            expect_pool(mode + ": next handle after the thread-local size was consumed",
                        second.get(),
                        initial_size,
                        pool_owner::rocblas_managed);
        }

        // A positive environment size beats a pending thread-local size and does not consume it.
        thread_local_size.set(c_thread_local_size);
        env_size.set(c_env_size);
        {
            auto handle = make_handle();
            expect_pool(mode + ": new handle, environment size over thread-local size",
                        handle.get(),
                        c_env_size,
                        pool_owner::user_managed);
        }
        env_size.unset();
        {
            auto handle = make_handle();
            expect_pool(mode + ": thread-local size still pending after an environment handle",
                        handle.get(),
                        c_thread_local_size,
                        pool_owner::rocblas_managed);
        }
        thread_local_size.clear();
    }

    // ROCBLAS_DEVICE_MEMORY_SIZE=0 asks for no initial allocation and wins over the
    // thread-local size too.
    void expect_zero_environment_size(const std::string&                      mode,
                                      const scoped_env&                       env_size,
                                      const scoped_pending_thread_local_size& thread_local_size)
    {
        env_size.unset();
        thread_local_size.set(c_thread_local_size);
        env_size.set("0");
        {
            auto handle = make_handle();
            expect_pool(mode + ": new handle, environment size 0 over thread-local size",
                        handle.get(),
                        0,
                        pool_owner::rocblas_managed);
        }
        env_size.unset();
        {
            auto handle = make_handle();
            expect_pool(mode + ": thread-local size still pending after an environment 0 handle",
                        handle.get(),
                        c_thread_local_size,
                        pool_owner::rocblas_managed);
        }
        thread_local_size.clear();
    }

    // The resets must ignore both overrides for the handle they act on, and must not consume
    // a thread-local size that belongs to the next handle created on the thread.
    void expect_resets_ignore_overrides(const std::string&                      mode,
                                        rocblas_handle                          handle,
                                        void*                                   workspace,
                                        const scoped_env&                       env_size,
                                        const scoped_pending_thread_local_size& thread_local_size,
                                        size_t                                  initial_size)
    {
        env_size.unset();
        thread_local_size.set(c_thread_local_size);

        for(int env_set = 0; env_set < 2; ++env_set)
        {
            if(env_set)
                env_size.set(c_env_size);
            else
                env_size.unset();

            for(const auto& start : c_perturbations)
            {
                for(const auto& reset : c_reset_apis)
                {
                    const std::string what = mode + ": " + reset.name + " from " + start.name
                                             + " state, environment size "
                                             + (env_set ? "set" : "unset")
                                             + ", thread-local size pending";
                    SCOPED_TRACE(what);

                    if(start.apply)
                        CHECK_ROCBLAS_ERROR(start.apply(handle, workspace));
                    CHECK_ROCBLAS_ERROR(reset.call(handle, workspace));
                    expect_pool(what, handle, initial_size, pool_owner::rocblas_managed);
                }
            }
        }

        // Not one of the resets above may have taken the pending size.
        env_size.unset();
        {
            auto next = make_handle();
            expect_pool(mode + ": thread-local size still pending after the resets",
                        next.get(),
                        c_thread_local_size,
                        pool_owner::rocblas_managed);
        }
        thread_local_size.clear();
    }

    // One full pass with ROCBLAS_STREAM_ORDER_ALLOC set to stream_ordered. The stream-ordered
    // path allocates through hipMallocAsync / hipFreeAsync instead of hipMalloc / hipFree, and
    // the reset has its own copy of that branch.
    void run_pass(bool                                    stream_ordered,
                  const scoped_env&                       env_size,
                  const scoped_env&                       env_stream_order,
                  const scoped_pending_thread_local_size& thread_local_size)
    {
        const std::string mode = stream_ordered ? "stream-ordered" : "hipMalloc";
        SCOPED_TRACE(mode);

        env_size.unset();
        env_stream_order.set(stream_ordered ? "1" : "0");
        thread_local_size.clear();

        auto handle = make_handle();

        // The size the fresh handle was created with is what every reset must restore. Not
        // zero, which is what ROCM-34980 left behind.
        size_t initial_size = 0;
        CHECK_ROCBLAS_ERROR(rocblas_get_device_memory_size(handle.get(), &initial_size));
        EXPECT_GT(initial_size, size_t(0));
        EXPECT_NE(initial_size, c_small_size);
        EXPECT_NE(initial_size, c_env_size);
        EXPECT_NE(initial_size, c_thread_local_size);

        // A fresh handle is the baseline the resets must match.
        expect_pool(
            mode + ": fresh handle", handle.get(), initial_size, pool_owner::rocblas_managed);

        // Caller-owned workspace for the user-owned starting state. The handle never frees it.
        void* workspace = nullptr;
        CHECK_HIP_ERROR((hipMalloc)(&workspace, c_small_size));

        expect_resets_restore_default(mode, handle.get(), workspace, initial_size);
        expect_resets_ignore_overrides(
            mode, handle.get(), workspace, env_size, thread_local_size, initial_size);

        // Every reset above ended in the rocBLAS-managed pool, so the handle no longer
        // references the workspace.
        EXPECT_EQ((hipFree)(workspace), hipSuccess);

        expect_new_handle_precedence(mode, env_size, thread_local_size, initial_size);

        // Size 0 skips the pool, so the stream-ordered constructor primes a zero byte request
        // that not every HIP version accepts. The zero case does not depend on that mode.
        if(!stream_ordered)
            expect_zero_environment_size(mode, env_size, thread_local_size);
    }

    bool memory_pools_supported()
    {
        int device = 0;
        int value  = 0;
        if(hipGetDevice(&device) != hipSuccess)
            return false;
        return hipDeviceGetAttribute(&value, hipDeviceAttributeMemoryPoolsSupported, device)
                   == hipSuccess
               && value != 0;
    }

    void testing_handle_memory_reset_all()
    {
        scoped_env                       env_size(c_env_memory_size);
        scoped_env                       env_stream_order(c_env_stream_order);
        scoped_pending_thread_local_size thread_local_size;

        run_pass(false, env_size, env_stream_order, thread_local_size);

        if(memory_pools_supported())
            run_pass(true, env_size, env_stream_order, thread_local_size);
        else
            GTEST_LOG_(INFO) << "Device does not support memory pools, "
                                "skipping the stream-ordered allocation pass";
    }

    // By default, this test does not apply to any types.
    // The unnamed second parameter is used for enable_if_t below.
    template <typename, typename = void>
    struct testing_handle_memory_reset : rocblas_test_invalid
    {
    };

    // The test does not use the type; float anchors the YAML precision so the dispatch
    // and the gpu_arch / os_flags filters see a valid case.
    template <typename T>
    struct testing_handle_memory_reset<T, std::enable_if_t<std::is_same_v<T, float>>>
        : rocblas_test_valid
    {
        void operator()(const Arguments&)
        {
            testing_handle_memory_reset_all();
        }
    };

    struct handle_memory_reset : RocBLAS_Test<handle_memory_reset, testing_handle_memory_reset>
    {
        // Filter for which types apply to this suite
        static bool type_filter(const Arguments& arg)
        {
            return rocblas_simple_dispatch<type_filter_functor>(arg);
        }

        // Filter for which functions apply to this suite
        static bool function_filter(const Arguments& arg)
        {
            return !strcmp(arg.function, "handle_memory_reset");
        }

        // Google Test name suffix based on parameters
        static std::string name_suffix(const Arguments& arg)
        {
            return RocBLAS_TestName<handle_memory_reset>(arg.name);
        }
    };

    // The thread-local size and the environment are process state, so this stays on the
    // single-threaded dispatch, which rejects YAML threads > 1.
    TEST_P(handle_memory_reset, auxiliary)
    {
        CATCH_SIGNALS_AND_EXCEPTIONS_AS_FAILURES(
            rocblas_simple_dispatch<testing_handle_memory_reset>(GetParam()));
    }
    INSTANTIATE_TEST_CATEGORIES(handle_memory_reset)

} // namespace
