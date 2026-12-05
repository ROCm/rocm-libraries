/*! \file */
/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights Reserved.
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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

//
// Helper shared by the bad-argument unit tests.
//
// When the library rejects an argument it can also record WHICH argument it
// blamed: the name (the library's own expression for it) and its 0-based
// position in the argument list. A status code alone cannot tell, for example,
// a null csr_val from a null csr_col_ind, as both return
// rocsparse_status_invalid_pointer.
//
// bad_arg_recorder switches that recording on for its lifetime, gives the
// library a fresh record to fill, and reads the record back. Use one recorder
// per call, constructed BEFORE the call under test:
//
//   bad_arg_recorder recorder;
//   const rocsparse_status status = rocsparse_scsrmv(...);
//   ASSERT_EQ(recorder.name(), "csr_val");
//   ASSERT_EQ(recorder.index(), 7);
//
#pragma once

#include "rocsparse-debugging.h"
#include "rocsparse.h"

#include <cstdint>
#include <functional>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <type_traits>

// Entry points of the argument record. They are exported by librocsparse but
// declared in no installed header.
extern "C" {
rocsparse_status rocsparse_argdescr_create(void** argdescr);
rocsparse_status rocsparse_argdescr_free(void* argdescr);
rocsparse_status rocsparse_argdescr_get_name(const void* argdescr, const char**);
rocsparse_status rocsparse_argdescr_get_index(const void* argdescr, int*);
}

namespace bad_arg_ut
{
    // The fake, non-null address that the bad-argument tests pass for arrays and
    // buffers. The library must reject the call before it reads them.
    template <typename P = void*>
    inline P fake_pointer()
    {
        return reinterpret_cast<P>(0x4);
    }

    // One corrupted argument (`Args` is the argument struct of the routine), the
    // status it must produce, and the argument the library must blame for it.
    template <typename Args>
    struct bad_arg_case
    {
        // Name of the argument as the library spells it (not always the name of the
        // member of `Args`, e.g. the library calls alpha "alpha_device_host").
        const char*                name;
        int                        index; // 0 based
        std::function<void(Args&)> corrupt;
        rocsparse_status           expected;
    };

    // ----- type lists and test names --------------------------------------------
    // Precisions of the values: the tests are named Suite/s, /d, /c and /z.
    using all_precisions
        = ::testing::Types<float, double, rocsparse_float_complex, rocsparse_double_complex>;
    using real_precisions    = ::testing::Types<float, double>;
    using complex_precisions = ::testing::Types<rocsparse_float_complex, rocsparse_double_complex>;

    template <typename T>
    inline const char* precision_letter()
    {
        if(std::is_same<T, float>{})
            return "s";
        if(std::is_same<T, double>{})
            return "d";
        if(std::is_same<T, rocsparse_float_complex>{})
            return "c";
        return "z";
    }

    struct precision_name
    {
        template <typename T>
        static std::string GetName(int)
        {
            return precision_letter<T>();
        }
    };

    // The routines that do not depend on a precision are tested once: Suite/all.
    struct no_precision
    {
    };
    using no_precisions = ::testing::Types<no_precision>;

    struct no_precision_name
    {
        template <typename T>
        static std::string GetName(int)
        {
            return "all";
        }
    };

    // The C API enumeration of an index type.
    template <typename I>
    inline rocsparse_indextype index_type_of()
    {
        static_assert(std::is_same<I, int32_t>{} || std::is_same<I, int64_t>{},
                      "the index type must be int32_t or int64_t");
        return std::is_same<I, int32_t>{} ? rocsparse_indextype_i32 : rocsparse_indextype_i64;
    }

    // An index type I and a precision T, for the routines whose descriptors carry both.
    template <typename I, typename T>
    struct index_value_types
    {
        using index = I;
        using value = T;
    };

    // The combinations of the integration suite: Suite/i32_s, /i32_d, ..., /i64_z.
    using all_index_value_types
        = ::testing::Types<index_value_types<int32_t, float>,
                           index_value_types<int32_t, double>,
                           index_value_types<int32_t, rocsparse_float_complex>,
                           index_value_types<int32_t, rocsparse_double_complex>,
                           index_value_types<int64_t, float>,
                           index_value_types<int64_t, double>,
                           index_value_types<int64_t, rocsparse_float_complex>,
                           index_value_types<int64_t, rocsparse_double_complex>>;

    // The index types of the pointers (rows or columns) and of the indices of a
    // compressed matrix (I and J), and a precision T.
    template <typename I, typename J, typename T>
    struct index_pair_value_types
    {
        using index_ptr = I;
        using index_col = J;
        using value     = T;
    };

    // The combinations of the integration suite: Suite/i32_i32_s, ..., i64_i64_z.
    using all_index_pair_value_types
        = ::testing::Types<index_pair_value_types<int32_t, int32_t, float>,
                           index_pair_value_types<int32_t, int32_t, double>,
                           index_pair_value_types<int32_t, int32_t, rocsparse_float_complex>,
                           index_pair_value_types<int32_t, int32_t, rocsparse_double_complex>,
                           index_pair_value_types<int64_t, int32_t, float>,
                           index_pair_value_types<int64_t, int32_t, double>,
                           index_pair_value_types<int64_t, int32_t, rocsparse_float_complex>,
                           index_pair_value_types<int64_t, int32_t, rocsparse_double_complex>,
                           index_pair_value_types<int64_t, int64_t, float>,
                           index_pair_value_types<int64_t, int64_t, double>,
                           index_pair_value_types<int64_t, int64_t, rocsparse_float_complex>,
                           index_pair_value_types<int64_t, int64_t, rocsparse_double_complex>>;

    struct index_pair_value_name
    {
        template <typename Types>
        static std::string GetName(int)
        {
            return std::string(std::is_same<typename Types::index_ptr, int32_t>{} ? "i32_" : "i64_")
                   + (std::is_same<typename Types::index_col, int32_t>{} ? "i32_" : "i64_")
                   + precision_letter<typename Types::value>();
        }
    };

    struct index_value_name
    {
        template <typename Types>
        static std::string GetName(int)
        {
            return std::string(std::is_same<typename Types::index, int32_t>{} ? "i32_" : "i64_")
                   + precision_letter<typename Types::value>();
        }
    };

    // Throws if a HIP call failed. gtest reports an exception thrown by a test as a
    // failure of that test and stops it, so use this where ASSERT_* cannot be used,
    // for example in a constructor. Without it a failed allocation leaves a null
    // pointer, and the library is then called with it.
    inline void hip_check(hipError_t status, const char* what)
    {
        if(status != hipSuccess)
        {
            throw std::runtime_error(std::string(what) + " failed: " + hipGetErrorString(status));
        }
    }

    // A descriptor of a routine, created by a create function of the library that takes a
    // handle, and destroyed with its destroy function when the object goes out of scope.
    // A test that stops early, by a failed ASSERT_* or by an exception, does not leak it.
    // Like rocsparse_local_*, a failed creation throws: gtest reports an exception thrown
    // by a test as a failure of that test and stops it.
    template <typename Descr,
              rocsparse_status (*Create)(rocsparse_handle, Descr*, rocsparse_error*),
              rocsparse_status (*Destroy)(rocsparse_handle, Descr, rocsparse_error*)>
    class local_handle_descr
    {
    public:
        // The handle must outlive the descriptor.
        explicit local_handle_descr(rocsparse_handle handle)
            : m_handle(handle)
        {
            create();
        }

        ~local_handle_descr()
        {
            release();
        }

        local_handle_descr(const local_handle_descr&)            = delete;
        local_handle_descr& operator=(const local_handle_descr&) = delete;

        // Destroys the descriptor and makes a new, empty one.
        void reset()
        {
            release();
            create();
        }

        operator Descr() const
        {
            return m_descr;
        }

    private:
        void create()
        {
            const rocsparse_status status = Create(m_handle, &m_descr, nullptr);
            if(status != rocsparse_status_success)
            {
                m_descr = nullptr;
                throw std::runtime_error(std::string("creating a descriptor failed: ")
                                         + rocsparse_get_status_name(status));
            }
        }

        void release()
        {
            if(m_descr != nullptr)
            {
                (void)Destroy(m_handle, m_descr, nullptr);
                m_descr = nullptr;
            }
        }

        rocsparse_handle m_handle;
        Descr            m_descr{};
    };

    // The same, for the descriptors whose create and destroy functions take no handle.
    template <typename Descr,
              rocsparse_status (*Create)(Descr*),
              rocsparse_status (*Destroy)(Descr)>
    class local_descr
    {
    public:
        local_descr()
        {
            const rocsparse_status status = Create(&m_descr);
            if(status != rocsparse_status_success)
            {
                m_descr = nullptr;
                throw std::runtime_error(std::string("creating a descriptor failed: ")
                                         + rocsparse_get_status_name(status));
            }
        }

        ~local_descr()
        {
            if(m_descr != nullptr)
            {
                (void)Destroy(m_descr);
            }
        }

        local_descr(const local_descr&)            = delete;
        local_descr& operator=(const local_descr&) = delete;

        operator Descr() const
        {
            return m_descr;
        }

    private:
        Descr m_descr{};
    };

    using local_spilu0_descr   = local_handle_descr<rocsparse_spilu0_descr,
                                                    rocsparse_spilu0_descr_create,
                                                    rocsparse_spilu0_descr_destroy>;
    using local_spildlt0_descr = local_handle_descr<rocsparse_spildlt0_descr,
                                                    rocsparse_spildlt0_descr_create,
                                                    rocsparse_spildlt0_descr_destroy>;
    using local_spic0_descr    = local_handle_descr<rocsparse_spic0_descr,
                                                    rocsparse_spic0_descr_create,
                                                    rocsparse_spic0_descr_destroy>;
    using local_sptrsm_descr   = local_descr<rocsparse_sptrsm_descr,
                                             rocsparse_create_sptrsm_descr,
                                             rocsparse_destroy_sptrsm_descr>;
    using local_sptrsv_descr   = local_descr<rocsparse_sptrsv_descr,
                                             rocsparse_create_sptrsv_descr,
                                             rocsparse_destroy_sptrsv_descr>;
    // ROCSPARSE_WITH_SPSORT gates these routines in the library headers.
#ifdef ROCSPARSE_WITH_SPSORT
    using local_spsort_descr = local_handle_descr<rocsparse_spsort_descr,
                                                  rocsparse_spsort_descr_create,
                                                  rocsparse_spsort_descr_destroy>;
#endif

    class bad_arg_recorder
    {
    public:
        bad_arg_recorder()
            : m_was_enabled(rocsparse_state_debug_arguments() != 0)
            , m_was_verbose(rocsparse_state_debug_arguments_verbose() != 0)
        {
            // Enabling the recording also enables verbose logging, which would print
            // every rejected argument to stderr: keep that as it was.
            rocsparse_enable_debug_arguments();
            if(!m_was_verbose)
            {
                rocsparse_disable_debug_arguments_verbose();
            }

            // The library keeps ONE record, overwritten by every rejected argument. A
            // record created for this call alone cannot hold a stale answer left by an
            // earlier call that was rejected without recording anything.
            const rocsparse_status status = rocsparse_argdescr_create(&m_argdescr);
            if(status != rocsparse_status_success)
            {
                // A test cannot go on without a record. A constructor cannot use ASSERT_*,
                // so throw: gtest reports an exception as a failure of the test and stops
                // it. The destructor does not run when the constructor throws, so restore
                // the state here.
                m_argdescr = nullptr;
                restore_state();
                throw std::runtime_error(std::string("rocsparse_argdescr_create failed: ")
                                         + rocsparse_get_status_name(status));
            }
        }

        ~bad_arg_recorder()
        {
            if(m_argdescr != nullptr)
            {
                (void)rocsparse_argdescr_free(m_argdescr);
            }
            restore_state();
        }

        bad_arg_recorder(const bad_arg_recorder&)            = delete;
        bad_arg_recorder& operator=(const bad_arg_recorder&) = delete;

        // Name of the rejected argument, as the library spells it. Empty if the
        // library recorded nothing.
        std::string name() const
        {
            const char* name = nullptr;
            if(m_argdescr == nullptr
               || rocsparse_argdescr_get_name(m_argdescr, &name) != rocsparse_status_success
               || name == nullptr)
            {
                return std::string();
            }
            return std::string(name);
        }

        // 0-based position of the rejected argument. -1 if it cannot be read.
        int index() const
        {
            int index = -1;
            if(m_argdescr == nullptr
               || rocsparse_argdescr_get_index(m_argdescr, &index) != rocsparse_status_success)
            {
                return -1;
            }
            return index;
        }

    private:
        void restore_state()
        {
            if(!m_was_enabled)
            {
                rocsparse_disable_debug_arguments();
            }
            if(m_was_verbose)
            {
                rocsparse_enable_debug_arguments_verbose();
            }
        }

        bool  m_was_enabled;
        bool  m_was_verbose;
        void* m_argdescr = nullptr;
    };
}
