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
//   EXPECT_EQ(recorder.name(), "csr_val");
//   EXPECT_EQ(recorder.index(), 7);
//
#pragma once

#include "rocsparse-debugging.h"
#include "rocsparse.h"

#include <cstdint>
#include <functional>
#include <gtest/gtest.h>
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
                m_argdescr = nullptr;
                ADD_FAILURE() << "rocsparse_argdescr_create failed: "
                              << rocsparse_get_status_name(status);
            }
        }

        ~bad_arg_recorder()
        {
            if(m_argdescr != nullptr)
            {
                (void)rocsparse_argdescr_free(m_argdescr);
            }
            if(!m_was_enabled)
            {
                rocsparse_disable_debug_arguments();
            }
            if(m_was_verbose)
            {
                rocsparse_enable_debug_arguments_verbose();
            }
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
        bool  m_was_enabled;
        bool  m_was_verbose;
        void* m_argdescr = nullptr;
    };
}
