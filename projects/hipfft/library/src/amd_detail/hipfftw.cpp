// Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "hipfft/hipfftw.h"
#include "../../../shared/array_validator.h"
#include "../../../shared/client_data_layout_helpers.h"
#include "../../../shared/environment.h"
#include "../../../shared/rocfft_enums_vs_fft_enums.h"
#include "../../../shared/rocfft_object_wrapper.h"
#include "rocfft/rocfft.h"
#include <algorithm>
#include <array>
#include <cstdint> // std::int64_t
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>

#if defined(__GNUC__) || defined(__clang__)
#define DO_PRAGMA(X) _Pragma(#X)
#define DISABLE_WARNING_PUSH DO_PRAGMA(GCC diagnostic push)
#define DISABLE_WARNING_POP DO_PRAGMA(GCC diagnostic pop)
#define DISABLE_WARNING(warningName) DO_PRAGMA(GCC diagnostic ignored #warningName)

// clang-format off
#define DISABLE_WARNING_IGNORED_ATTRIBUTES DISABLE_WARNING(-Wignored-attributes)
// clang-format on
#else
#define DISABLE_WARNING_PUSH
#define DISABLE_WARNING_POP
#define DISABLE_WARNING_IGNORED_ATTRIBUTES
#endif

DISABLE_WARNING_PUSH
DISABLE_WARNING_IGNORED_ATTRIBUTES
#include <hip/hip_runtime_api.h>
DISABLE_WARNING_POP

// anonymous namespace for implementation details
namespace
{
    struct hipfftw_invalid_arg : public std::runtime_error
    {
        using std::runtime_error::runtime_error;
    };
    struct hipfftw_unsupported : public std::runtime_error
    {
        using std::runtime_error::runtime_error;
    };
    struct hipfftw_internal_logic_error : public std::runtime_error
    {
        using std::runtime_error::runtime_error;
    };
    struct rocfft_failure : public std::runtime_error
    {
        using std::runtime_error::runtime_error;
    };
    struct hipfftw_bad_alloc : public std::runtime_error
    {
        const size_t     attempted_size;
        const hipError_t hip_error;
        hipfftw_bad_alloc(const std::string& info,
                          size_t             alloc_size,
                          hipError_t         hip_status = hipSuccess)
            : std::runtime_error::runtime_error(info)
            , attempted_size(alloc_size)
            , hip_error(hip_status)

        {
        }
    };
    struct hipfftw_bad_gpu_alloc : public hipfftw_bad_alloc
    {
        using hipfftw_bad_alloc::hipfftw_bad_alloc;
    };
    struct hipfftw_runtime_error : public std::runtime_error
    {
        const hipError_t hip_error;
        hipfftw_runtime_error(const std::string& info, hipError_t hip_status)
            : std::runtime_error::runtime_error(info)
            , hip_error(hip_status)

        {
        }
    };

    constexpr bool is_real(rocfft_transform_type dft_type)
    {
        return dft_type == rocfft_transform_type_real_forward
               || dft_type == rocfft_transform_type_real_inverse;
    }

    template <rocfft_precision prec>
    struct hipfftw_scalar_trait;
    template <>
    struct hipfftw_scalar_trait<rocfft_precision_single>
    {
        using complex_t = fftwf_complex;
        using real_t    = float;
    };
    template <>
    struct hipfftw_scalar_trait<rocfft_precision_double>
    {
        using complex_t = fftw_complex;
        using real_t    = double;
    };

    template <rocfft_precision prec>
    using hipfftw_complex_data_t = typename hipfftw_scalar_trait<prec>::complex_t;
    template <rocfft_precision prec>
    using hipfftw_real_data_t = typename hipfftw_scalar_trait<prec>::real_t;
    // template helper struct for data type consistency (compile-time checks)
    template <rocfft_transform_type dft_type, rocfft_precision prec, fft_io io>
    using hipfftw_user_data_t
        = std::conditional_t<!is_real(dft_type)
                                 || (dft_type == rocfft_transform_type_real_forward
                                     ^ io == fft_io::fft_io_in),
                             // user data is complex
                             hipfftw_complex_data_t<prec>,
                             // user data is real
                             hipfftw_real_data_t<prec>>;

    template <rocfft_transform_type dft_type, fft_io io>
    constexpr rocfft_array_type hipfftw_get_array_type()
    {
        if constexpr(!is_real(dft_type))
            return rocfft_array_type_complex_interleaved;
        else if constexpr((dft_type == rocfft_transform_type_real_forward)
                          ^ (io == fft_io::fft_io_in))
            return rocfft_array_type_hermitian_interleaved;
        else
            return rocfft_array_type_real;
    }

    enum class hipfftw_memcpy_kind : std::underlying_type_t<hipMemcpyKind>
    {
        H2D = static_cast<std::underlying_type_t<hipMemcpyKind>>(hipMemcpyHostToDevice),
        D2H = static_cast<std::underlying_type_t<hipMemcpyKind>>(hipMemcpyDeviceToHost),
        NONE
    };
    enum class hipfftw_memcpy_direction
    {
        TO,
        FROM
    };

    // constexpr used for readability
    constexpr bool hipfftw_owns_it = true;

    template <bool owning>
    struct hipfftw_data_ptr_bundle
    {
    private:
        void*                 ptr;
        hipPointerAttribute_t attributes;

        void free_owned_resources()
        {
            if constexpr(!owning)
                return;
            if(!ptr)
                return;
            switch(attributes.type)
            {
            case hipMemoryType::hipMemoryTypeManaged:
            case hipMemoryType::hipMemoryTypeDevice:
                (void)hipFree(ptr);
                break;
            case hipMemoryType::hipMemoryTypeHost:
                (void)hipHostFree(ptr);
                break;
            case hipMemoryType::hipMemoryTypeUnregistered:
#ifdef _WIN32
                _aligned_free(ptr);
#else
                std::free(ptr);
#endif
                break;
            // hipMemoryTypeUnified & hipMemoryTypeArray not set by hipPointerGetAttributes on AMD platforms
            case hipMemoryType::hipMemoryTypeArray:
            case hipMemoryType::hipMemoryTypeUnified:
            default:
                throw hipfftw_internal_logic_error("unexpected type of allocation (supposedly "
                                                   "owned or created by hipfftw) to be freed.");
                break;
            }
            ptr = nullptr;
        }

    public:
        hipfftw_data_ptr_bundle(void* init_ptr = nullptr)
            : ptr(nullptr)
        {
            set(init_ptr);
        }
        void set(void* new_ptr)
        {
            if(ptr == new_ptr)
                return;
            free_owned_resources();
            ptr = new_ptr;
            // hipPointerGetAttributes sets default attributes
            // (with attributes.type == hipMemoryTypeUnregistered) if
            // new_ptr = nullptr or if new_ptr is not to be found in the map
            // that the run-time manages (error possibly reported to a log in
            // the latter case in case of debug runtime version)
            auto hip_status = hipPointerGetAttributes(&attributes, new_ptr);
            if(hip_status != hipSuccess)
            {
                throw hipfftw_runtime_error("pointer attributes could not be determined.",
                                            hip_status);
            }
        }
        ~hipfftw_data_ptr_bundle()
        {
            free_owned_resources();
        }

        template <hipfftw_memcpy_direction dir>
        hipfftw_memcpy_kind get_copy_kind(int plan_device_id) const
        {
            if(attributes.type != hipMemoryType::hipMemoryTypeUnregistered
               && attributes.device != plan_device_id)
            {
                throw hipfftw_invalid_arg(
                    "if using registered data allocation for I/O, hipfftw requires them to be "
                    "visible to the device used at plan creation.");
            }
            static_assert(dir == hipfftw_memcpy_direction::TO
                          || dir == hipfftw_memcpy_direction::FROM);
            switch(attributes.type)
            {
            case hipMemoryType::hipMemoryTypeManaged: // the runtime is supposed to manage it
                [[fallthrough]];
            case hipMemoryType::hipMemoryTypeDevice:
                return hipfftw_memcpy_kind::NONE;
            case hipMemoryType::hipMemoryTypeUnregistered:
            case hipMemoryType::hipMemoryTypeHost:
                // TODO: check if device is APU and return false (systematically?) in that case
                if constexpr(dir == hipfftw_memcpy_direction::TO)
                    return hipfftw_memcpy_kind::H2D;
                else
                    return hipfftw_memcpy_kind::D2H;
            // hipMemoryTypeUnified & hipMemoryTypeArray not set by hipPointerGetAttributes on AMD platforms
            case hipMemoryType::hipMemoryTypeArray:
            case hipMemoryType::hipMemoryTypeUnified:
            default:
                throw hipfftw_internal_logic_error(
                    "unexpected type of memory to deduce (possibly-required) copy kind(s) from.");
            }
            // unreachable
        }

        bool is_host_accessible() const
        {
            return attributes.type == hipMemoryType::hipMemoryTypeUnregistered
                   || attributes.type == hipMemoryType::hipMemoryTypeHost
                   || attributes.type == hipMemoryType::hipMemoryTypeManaged
                   || attributes.type == hipMemoryType::hipMemoryTypeUnified;
        }

        void* get_data_ptr() const
        {
            return ptr;
        }

        bool operator==(const hipfftw_data_ptr_bundle& other) const
        {
            return ptr == other.ptr;
        }
        bool operator!=(const hipfftw_data_ptr_bundle& other) const
        {
            return !(*this == other);
        }
        operator bool() const
        {
            return ptr;
        }

        // disable copies and move
        hipfftw_data_ptr_bundle(const hipfftw_data_ptr_bundle&) = delete;
        hipfftw_data_ptr_bundle& operator=(const hipfftw_data_ptr_bundle&) = delete;
        hipfftw_data_ptr_bundle(hipfftw_data_ptr_bundle&&)                 = delete;
        hipfftw_data_ptr_bundle& operator=(hipfftw_data_ptr_bundle&&) = delete;
    };

    int hipfftw_get_current_device_id()
    {
        auto ret        = hipInvalidDeviceId;
        auto hip_status = hipGetDevice(&ret);
        if(hip_status != hipSuccess)
            throw hipfftw_runtime_error("the current device ID could not be determined.",
                                        hip_status);
        return ret;
    }

    // helper routine for assigning a device allocation to an owning data_ptr_bundle
    // (the current device is used)
    void hipfftw_set_device_allocation(hipfftw_data_ptr_bundle<hipfftw_owns_it>& bundle,
                                       size_t                                    alloc_size,
                                       const std::string&                        buffer_qualifier)
    {
        void* temp = nullptr;
        if(alloc_size > 0)
        {
            const auto hip_status = hipMalloc(&temp, alloc_size);
            if(hip_status != hipSuccess || !temp)
            {
                std::ostringstream info;
                info << "device memory could not be allocated for the " << buffer_qualifier
                     << " buffer.";
                throw hipfftw_bad_gpu_alloc(info.str(), alloc_size, hip_status);
            }
        }
        bundle.set(temp);
    }

    void init_rocfft()
    {
        struct rocfft_initializer
        {
            rocfft_initializer()
            {
                rocfft_setup();
            }
            ~rocfft_initializer()
            {
                rocfft_cleanup();
            }
        };
        // magic static to handle rocfft setup/cleanup
        static rocfft_initializer init;
    }

    template <size_t rank,
              size_t batch_rank,
              std::enable_if_t<(rank > 0 && batch_rank > 0), bool> = true>
    struct hipfftw_general_layout_data
    {
        std::array<ptrdiff_t, rank>       lengths; // row-major
        std::array<ptrdiff_t, rank>       istrides; // row-major
        std::array<ptrdiff_t, rank>       ostrides; // row-major
        std::array<ptrdiff_t, batch_rank> batches;
        std::array<ptrdiff_t, batch_rank> idist;
        std::array<ptrdiff_t, batch_rank> odist;
        // constexpr getters
        constexpr inline size_t get_rank() const
        {
            return rank;
        }
        constexpr inline size_t get_batch_rank() const
        {
            return batch_rank;
        }
        template <rocfft_transform_type dft_type, rocfft_precision prec>
        bool is_compatible_for_inplace() const
        {
            constexpr size_t ielem_sz
                = sizeof(hipfftw_user_data_t<dft_type, prec, fft_io::fft_io_in>);
            constexpr size_t oelem_sz
                = sizeof(hipfftw_user_data_t<dft_type, prec, fft_io::fft_io_out>);
            // Check that the memory location is identical on input an output for the first
            // element of every leading dimension's sub-array. In other words, using row-major
            // convention, check that for every integer arrays
            // {k[0], k[1], ..., k[rank - 2], 0} ":= k" and every
            // {m[0], m[1], .., m[batch_dim-1]} ":= m" (in applicable ranges), the byte offset
            // on input, i.e.,
            // ielem_sz * std::inner_product(m.begin(), m.end(), idist.begin(),
            //                               std::inner_product(k.begin(), k.end(), istrides.begin(), 0))
            // must be equal to the byte offset on output, i.e.,
            // oelem_sz * std::inner_product(m.begin(), m.end(), odist.begin(),
            //                               std::inner_product(k.begin(), k.end(), ostrides.begin(), 0)).
            // This requirement translates into the followng element-wise conditions on
            // idist, odist, istrides, and ostrides.
            for(size_t batch_dim = 0; batch_dim < batch_rank; batch_dim++)
            {
                // 0 <= m[batch_dim] < batches[batch_dim], so the corresponding distance is
                // irrelevant if batches[batch_dim] == 1.
                if(batches[batch_dim] == 1)
                    continue;
                if(idist[batch_dim] * ielem_sz != odist[batch_dim] * oelem_sz)
                    return false;
            }
            for(size_t dim = 0; dim < rank - 1 /* exclude leading dimension */; dim++)
            {
                if(lengths[dim] == 1)
                    continue;
                if(istrides[dim] * ielem_sz != ostrides[dim] * oelem_sz)
                    return false;
            }
            if(lengths.back() == 1)
                return true; // leading dimension's stride is irrelevant
            if constexpr(!is_real(dft_type)) // elementary strides must be equal
                return istrides.back() == ostrides.back();
            else // elementary strides must both be 1
                return istrides.back() == 1 && ostrides.back() == 1;
        }

        bool has_unaliased_output_for(rocfft_transform_type dft_type) const
        {
            std::vector<size_t> generalized_lengths(rank + batch_rank),
                generalized_strides(rank + batch_rank);
            for(size_t dim = 0; dim < rank; dim++)
            {
                generalized_lengths[dim]
                    = dft_type == rocfft_transform_type_real_forward && dim == rank - 1
                          ? lengths[dim] / 2 + 1
                          : lengths[dim];
                generalized_strides[dim] = ostrides[dim];
            }
            for(size_t batch_dim = 0; batch_dim < batch_rank; batch_dim++)
            {
                generalized_lengths[rank + batch_dim] = batches[batch_dim];
                generalized_strides[rank + batch_dim] = odist[batch_dim];
            }
            return array_valid(generalized_lengths, generalized_strides);
        }
    };

    template <rocfft_precision prec,
              // single or double precision only
              std::enable_if_t<prec == rocfft_precision_single || prec == rocfft_precision_double,
                               bool> = true>
    struct hipfftw_plan_internal
    {
        hipfftw_plan_internal()  = default;
        ~hipfftw_plan_internal() = default;

        // disallow copies and moves
        hipfftw_plan_internal(const hipfftw_plan_internal&) = delete;
        hipfftw_plan_internal& operator=(const hipfftw_plan_internal&) = delete;
        hipfftw_plan_internal(hipfftw_plan_internal&&)                 = delete;
        hipfftw_plan_internal& operator=(hipfftw_plan_internal&&) = delete;

        rocfft_plan_wrapper_t             internal_rocfft_plan;
        rocfft_plan_description_wrapper_t internal_rocfft_desc;
        rocfft_execution_info_wrapper_t   internal_rocfft_info;
        rocfft_result_placement           plan_placement;
        rocfft_transform_type             plan_dft_type;
        // Sizes of the buffers so we know how much to copy
        size_t in_bytes         = 0;
        size_t out_bytes        = 0;
        size_t work_buffer_size = 0;
        // true if the output data layout does not cover all of the out_bytes (e.g., holes
        // between strided elements or between dimensions), in which case the content of
        // those holes must be preserved when copying results from a device output buffer
        bool output_has_holes = false;
        // Once initialized, the plan is configured for the device id set when initializing it
        int device_id = hipInvalidDeviceId;
        // bundles for owned data pointers
        hipfftw_data_ptr_bundle<hipfftw_owns_it> work_buffer;
        // possibly allocated in new-array execute paths if not allocated at plan creation
        hipfftw_data_ptr_bundle<hipfftw_owns_it> in_device;
        hipfftw_data_ptr_bundle<hipfftw_owns_it> out_device;
        // bundles for non-owned (user's) data pointers used at plan creation
        hipfftw_data_ptr_bundle<!hipfftw_owns_it> plan_creation_input;
        hipfftw_data_ptr_bundle<!hipfftw_owns_it> plan_creation_output;

        void execute() const
        {
            internal_execute(plan_creation_input, plan_creation_output);
        }

        void new_array_execute(void* new_user_exec_in, void* new_user_exec_out)
        {
            const auto new_exec_placement = new_user_exec_in == new_user_exec_out
                                                ? rocfft_placement_inplace
                                                : rocfft_placement_notinplace;
            if(plan_placement != new_exec_placement)
            {
                throw hipfftw_invalid_arg("I/O data pointers used at execution must use the same "
                                          "placement as defined at plan creation.");
            }
            hipfftw_data_ptr_bundle<!hipfftw_owns_it> new_exec_in(new_user_exec_in);
            hipfftw_data_ptr_bundle<!hipfftw_owns_it> new_exec_out(new_user_exec_out);
            set_io_device_buffers_for_execution(new_exec_in, new_exec_out);
            internal_execute(new_exec_in, new_exec_out);
        }

        template <rocfft_transform_type dft_type, size_t rank, size_t batch_rank>
        void init(const hipfftw_general_layout_data<rank, batch_rank>&     data_layout,
                  hipfftw_user_data_t<dft_type, prec, fft_io::fft_io_in>*  user_in,
                  hipfftw_user_data_t<dft_type, prec, fft_io::fft_io_out>* user_out,
                  unsigned                                                 flags)
        {
            // compile-time validations of template specialization values
            static_assert(1 <= rank && rank <= 3);
            static_assert(1 == batch_rank); // only supported case at the moment
            // assuming no overflow when converting values from ptrdiff_t into size_t below
            static_assert(std::numeric_limits<ptrdiff_t>::max()
                          <= std::numeric_limits<size_t>::max());
            // Validation of input arguments:
            for(size_t dim = 0; dim < rank; dim++)
            {
                if(data_layout.lengths[dim] <= 0)
                    throw hipfftw_invalid_arg("length(s) must be strictly positive.");
                if(data_layout.lengths[dim] > 1)
                {
                    if(data_layout.istrides[dim] == 0 || data_layout.ostrides[dim] == 0)
                        throw hipfftw_invalid_arg(
                            "stride(s) must not be zero for nontrivial dimensions.");
                    if(data_layout.istrides[dim] < 0 || data_layout.ostrides[dim] < 0)
                        throw hipfftw_unsupported("negative stride(s) are not supported.");
                }
            }
            for(size_t batch_dim = 0; batch_dim < batch_rank; batch_dim++)
            {
                if(data_layout.batches[batch_dim] <= 0)
                    throw hipfftw_invalid_arg("batch(es) must be strictly positive.");
                if(data_layout.batches[batch_dim] > 1)
                {
                    if(data_layout.idist[batch_dim] == 0 || data_layout.odist[batch_dim] == 0)
                        throw hipfftw_invalid_arg(
                            "distance(s) must not be zero for nontrivial batching dimensions.");
                    if(data_layout.idist[batch_dim] < 0 || data_layout.odist[batch_dim] < 0)
                        throw hipfftw_unsupported("negative distance(s) are not supported.");
                }
            }
            // Valid flag values are defined as bitwise OR of zero or more (unsigned) power-of-2
            // compile-time constants, (enabling well-defined identification via bitwise manipulations).
            if(flags
               != (flags
                   & (FFTW_WISDOM_ONLY | FFTW_MEASURE | FFTW_DESTROY_INPUT | FFTW_UNALIGNED
                      | FFTW_CONSERVE_MEMORY | FFTW_EXHAUSTIVE | FFTW_PRESERVE_INPUT | FFTW_PATIENT
                      | FFTW_ESTIMATE)))
            {
                throw hipfftw_invalid_arg("flags are ill-defined.");
            }
            if((!user_in || !user_out) && !(flags & FFTW_ESTIMATE) && !(flags & FFTW_WISDOM_ONLY))
            {
                throw hipfftw_invalid_arg(
                    "input/output data pointer(s) cannot be nullptr(s) with the given flags.");
            }
            if(flags & FFTW_WISDOM_ONLY)
            {
                throw hipfftw_unsupported("FFTW_WISDOM_ONLY is not supported.");
            }
            if constexpr(dft_type == rocfft_transform_type_real_inverse && rank > 1)
            {
                if(flags & FFTW_PRESERVE_INPUT)
                {
                    throw hipfftw_unsupported(
                        "FFTW_PRESERVE_INPUT is not supported for multi-dimensional C2R DFTs.");
                }
            }
            plan_creation_input.set(user_in);
            plan_creation_output.set(user_out);
            plan_placement = plan_creation_input == plan_creation_output
                                 ? rocfft_placement_inplace
                                 : rocfft_placement_notinplace;
            plan_dft_type  = dft_type;
            if(!data_layout.has_unaliased_output_for(plan_dft_type))
                throw hipfftw_invalid_arg("aliased output data layouts are not accepted.");
            if(plan_placement == rocfft_placement_inplace)
            {
                if(!data_layout.template is_compatible_for_inplace<dft_type, prec>())
                    throw hipfftw_invalid_arg("data layout rejected for in-place configuration.");
            }

            // Generalized input are validated... Let's initialize the plan!
            init_rocfft(); // "magic" common to all template specializations
            // compute min i/o data sizes via the index of the last relevant i/o element
            // Note: strides and distances (resp. lengths and batch) are non-negative
            // (resp. strictly positive), as verified above
            size_t last_input_element_idx  = 0;
            size_t last_output_element_idx = 0;
            for(size_t dim = 0; dim < rank; dim++)
            {
                const auto last_input_entry_for_dim
                    = dft_type == rocfft_transform_type_real_inverse && dim == rank - 1
                          ? data_layout.lengths[dim] / 2
                          : data_layout.lengths[dim] - 1;
                const auto last_output_entry_for_dim
                    = dft_type == rocfft_transform_type_real_forward && dim == rank - 1
                          ? data_layout.lengths[dim] / 2
                          : data_layout.lengths[dim] - 1;
                last_input_element_idx += last_input_entry_for_dim * data_layout.istrides[dim];
                last_output_element_idx += last_output_entry_for_dim * data_layout.ostrides[dim];
            }
            for(size_t batch_dim = 0; batch_dim < batch_rank; batch_dim++)
            {
                last_input_element_idx
                    += (data_layout.batches[batch_dim] - 1) * data_layout.idist[batch_dim];
                last_output_element_idx
                    += (data_layout.batches[batch_dim] - 1) * data_layout.odist[batch_dim];
            }
            // The output layout is unaliased (validated above), so it is contiguous if and only
            // if the number of output elements equals the span of the output buffer. Otherwise,
            // the output buffer has holes that must be preserved.
            size_t num_output_elements = 1;
            for(size_t dim = 0; dim < rank; dim++)
            {
                num_output_elements *= dft_type == rocfft_transform_type_real_forward
                                               && dim == rank - 1
                                           ? data_layout.lengths[dim] / 2 + 1
                                           : data_layout.lengths[dim];
            }
            for(size_t batch_dim = 0; batch_dim < batch_rank; batch_dim++)
                num_output_elements *= data_layout.batches[batch_dim];
            output_has_holes = num_output_elements != last_output_element_idx + 1;

            in_bytes = sizeof(hipfftw_user_data_t<dft_type, prec, fft_io::fft_io_in>)
                       * (last_input_element_idx + 1);
            out_bytes = sizeof(hipfftw_user_data_t<dft_type, prec, fft_io::fft_io_out>)
                        * (last_output_element_idx + 1);
            if(plan_placement == rocfft_placement_inplace)
            {
                in_bytes = out_bytes = std::max(in_bytes, out_bytes);
            }

            // Change row-major to col-major for all relevant inputs, converting from ptrdiff_t to size_t
            auto reverse = [](const std::array<ptrdiff_t, rank>& in_array) {
                auto ret = std::array<size_t, rank>();
                std::reverse_copy(in_array.begin(), in_array.end(), ret.begin());
                return ret;
            };
            const auto lengths_cm  = reverse(data_layout.lengths);
            const auto istrides_cm = reverse(data_layout.istrides);
            const auto ostrides_cm = reverse(data_layout.ostrides);

            // Create plan description
            if(internal_rocfft_desc.alloc_with_err() != rocfft_status_success)
            {
                throw rocfft_failure(
                    "an error was received from rocfft when creating the plan description.");
            }
            if(rocfft_plan_description_set_data_layout(
                   internal_rocfft_desc,
                   hipfftw_get_array_type<dft_type, fft_io::fft_io_in>(),
                   hipfftw_get_array_type<dft_type, fft_io::fft_io_out>(),
                   nullptr /* in_offsets */,
                   nullptr /* out_offsets */,
                   rank /* in_strides_sizes */,
                   istrides_cm.data(),
                   data_layout.idist[0],
                   rank /* out_strides_size */,
                   ostrides_cm.data(),
                   data_layout.odist[0])
               != rocfft_status_success)
            {
                throw rocfft_failure(
                    "an error was received from rocfft when setting the data layout.");
            }

            if(internal_rocfft_plan.alloc_with_err(plan_placement,
                                                   dft_type,
                                                   prec,
                                                   rank,
                                                   lengths_cm.data(),
                                                   data_layout.batches[0],
                                                   internal_rocfft_desc)
               != rocfft_status_success)
            {
                throw rocfft_failure(
                    "an error was received from rocfft when creating the internal rocfft plan.");
            }

            if(internal_rocfft_info.alloc_with_err() != rocfft_status_success)
            {
                throw rocfft_failure("an error was received from rocfft when creating the "
                                     "execution info structure.");
            }
            if(rocfft_plan_get_work_buffer_size(internal_rocfft_plan, &work_buffer_size)
               != rocfft_status_success)
            {
                throw rocfft_failure("an error was received from rocfft when fetching the size of "
                                     "the internal plan's work area.");
            }
            // set device id
            device_id = hipfftw_get_current_device_id();
            // create and set device work buffer
            if(work_buffer_size > 0)
            {
                hipfftw_set_device_allocation(work_buffer, work_buffer_size, "work");
                if(rocfft_execution_info_set_work_buffer(
                       internal_rocfft_info, work_buffer.get_data_ptr(), work_buffer_size)
                   != rocfft_status_success)
                    throw rocfft_failure(
                        "an error was received from rocfft when setting the plan's work buffer.");
            }
            // default execution uses the I/O data pointer used at creation
            set_io_device_buffers_for_execution(plan_creation_input, plan_creation_output);
            return;
        }

    private:
        // NOTE: new-array execute paths may need to allocate the I/O device buffers if the new
        // I/O require them (and if the I/O from plan creation did not).
        void set_io_device_buffers_for_execution(
            const hipfftw_data_ptr_bundle<!hipfftw_owns_it>& intended_execute_in,
            const hipfftw_data_ptr_bundle<!hipfftw_owns_it>& intended_execute_out)
        {
            // TODO: check if the current device is an APU and simply never use
            // I/O device buffers in that case
            if(in_device && (plan_placement == rocfft_placement_inplace || out_device))
            {
                // buffers are ready to go, nothing to do
                return;
            }
            // set device I/O buffer, if they're needed
            if(!in_device
               && intended_execute_in.get_copy_kind<hipfftw_memcpy_direction::TO>(device_id)
                      != hipfftw_memcpy_kind::NONE)
            {
                hipfftw_set_device_allocation(in_device, in_bytes, "input");
            }

            if(plan_placement != rocfft_placement_inplace && !out_device
               && intended_execute_out.get_copy_kind<hipfftw_memcpy_direction::FROM>(device_id)
                      != hipfftw_memcpy_kind::NONE)
            {
                hipfftw_set_device_allocation(out_device, out_bytes, "output");
            }
            return;
        }

        void internal_execute(const hipfftw_data_ptr_bundle<!hipfftw_owns_it>& exec_in,
                              const hipfftw_data_ptr_bundle<!hipfftw_owns_it>& exec_out) const
        {
            if(!internal_rocfft_plan)
                throw hipfftw_internal_logic_error("the rocfft plan (internal detail to hipfftw) "
                                                   "was uninitialized for execution (unexpected).");
            if(!exec_in || !exec_out)
                throw hipfftw_invalid_arg("nullptr(s) cannot be used for execution data pointers.");
            // in/out may or may not need to be copied to the device
            const auto input_copy_kind
                = exec_in.get_copy_kind<hipfftw_memcpy_direction::TO>(device_id);
            const auto output_copy_kind
                = exec_out.get_copy_kind<hipfftw_memcpy_direction::FROM>(device_id);

            void* exec_in_ptr = exec_in.get_data_ptr();
            if(input_copy_kind != hipfftw_memcpy_kind::NONE)
            {
                const auto hip_status = hipMemcpyAsync(in_device.get_data_ptr(),
                                                       exec_in_ptr,
                                                       in_bytes,
                                                       static_cast<hipMemcpyKind>(input_copy_kind));
                if(hip_status != hipSuccess)
                {
                    throw hipfftw_runtime_error(
                        "the input data could not be copied into the GPU input buffer.",
                        hip_status);
                }
                exec_in_ptr = in_device.get_data_ptr();
            }
            void* exec_out_ptr
                = plan_placement == rocfft_placement_inplace
                      ? exec_in_ptr
                      : (output_copy_kind != hipfftw_memcpy_kind::NONE ? out_device.get_data_ptr()
                                                                       : exec_out.get_data_ptr());
            if(plan_placement != rocfft_placement_inplace && output_has_holes
               && output_copy_kind != hipfftw_memcpy_kind::NONE)
            {
                // the whole device output buffer is copied back to the user's output buffer
                // after execution: initialize it with the user's output buffer's content so that
                // the data in the holes of the output layout is preserved
                const auto hip_status = hipMemcpyAsync(
                    exec_out_ptr,
                    exec_out.get_data_ptr(),
                    out_bytes,
                    static_cast<hipMemcpyKind>(
                        exec_out.get_copy_kind<hipfftw_memcpy_direction::TO>(device_id)));
                if(hip_status != hipSuccess)
                {
                    throw hipfftw_runtime_error(
                        "the initial output data could not be copied into the GPU output buffer.",
                        hip_status);
                }
            }
            rocfft_execute(internal_rocfft_plan, &exec_in_ptr, &exec_out_ptr, internal_rocfft_info);
            if(output_copy_kind != hipfftw_memcpy_kind::NONE)
            {
                const auto hip_status
                    = hipMemcpyAsync(exec_out.get_data_ptr(),
                                     exec_out_ptr,
                                     out_bytes,
                                     static_cast<hipMemcpyKind>(output_copy_kind));
                if(hip_status != hipSuccess)
                {
                    throw hipfftw_runtime_error(
                        "the output data could not be copied from the GPU output buffer.",
                        hip_status);
                }
            }
            if(exec_out.is_host_accessible())
            {
                // results must be accessible from the host upon completion
                hipEvent_t synchronizing_event = nullptr;
                auto       hip_status          = hipEventCreate(&synchronizing_event);
                if(hip_status != hipSuccess)
                    throw hipfftw_runtime_error("an event could not be created.", hip_status);
                hip_status = hipEventRecord(synchronizing_event);
                if(hip_status != hipSuccess)
                    throw hipfftw_runtime_error("an event could not be recorded.", hip_status);
                hip_status = hipEventSynchronize(synchronizing_event);
                if(hip_status != hipSuccess)
                    throw hipfftw_runtime_error("an event synchronization failed.", hip_status);
                hip_status = hipEventDestroy(synchronizing_event);
                if(hip_status != hipSuccess)
                    throw hipfftw_runtime_error("an event could not be destroyed.", hip_status);
            }
            return;
        }
    };

    // default values are consistent with basic plans' data layouts
    template <size_t rank, rocfft_transform_type dft_type>
    hipfftw_general_layout_data<rank, 1> hipfftw_get_data_layout(const int*  n,
                                                                 const void* input_ptr,
                                                                 const void* output_ptr,
                                                                 const int   istride = 1,
                                                                 const int   ostride = 1,
                                                                 const int*  inembed = nullptr,
                                                                 const int*  onembed = nullptr,
                                                                 const int   howmany = 1,
                                                                 const int   idist   = 0,
                                                                 const int   odist   = 0)
    {
        if(!n)
            throw hipfftw_invalid_arg("lengths argument must not be nullptr.");
        const auto placement
            = input_ptr == output_ptr ? fft_placement_inplace : fft_placement_notinplace;

        hipfftw_general_layout_data<rank, 1> ret;
        for(auto dim_idx = rank; dim_idx-- > 0;)
        {
            ret.lengths[dim_idx] = n[dim_idx];
            for(auto io : {fft_io::fft_io_in, fft_io::fft_io_out})
            {
                const int* nembed = io == fft_io::fft_io_in ? inembed : onembed;
                if(!nembed)
                    continue;
                // validate inembed and onembed values:
                int default_embed_val = n[dim_idx];
                if(is_real(dft_type) && dim_idx == rank - 1)
                {
                    if((io == fft_io::fft_io_in)
                       == (dft_type == rocfft_transform_type_real_inverse))
                        default_embed_val = n[dim_idx] / 2 + 1; // hermitian domain
                    else if(placement == fft_placement_inplace)
                        default_embed_val = 2 * (n[dim_idx] / 2 + 1); // padded real domain
                }
                if(nembed[dim_idx] < default_embed_val)
                {
                    std::ostringstream exception_info;
                    exception_info << "the value of "
                                   << (io == fft_io::fft_io_in ? "inembed" : "onembed") << "["
                                   << dim_idx << "], i.e., " << nembed[dim_idx]
                                   << " is invalid (smaller than " << default_embed_val << ").";
                    throw hipfftw_invalid_arg(exception_info.str());
                }
            }
        }

        hipfftw_internal_ionembed_t ionembed(rank, istride, inembed, ostride, onembed);
        ret.istrides = ionembed.as_generalized_strides(
            fft_io::fft_io_in,
            fft_transform_type_from_rocfft_transform_type(dft_type),
            placement,
            ret.lengths);
        ret.ostrides = ionembed.as_generalized_strides(
            fft_io::fft_io_out,
            fft_transform_type_from_rocfft_transform_type(dft_type),
            placement,
            ret.lengths);
        // batch size and distances
        ret.batches[0] = howmany;
        ret.idist[0]   = idist;
        ret.odist[0]   = odist;
        return ret;
    }

    template <size_t rank,
              typename iodim,
              std::enable_if_t<
                  std::is_same_v<iodim, hipfftw_iodim> || std::is_same_v<iodim, hipfftw_iodim64>,
                  bool> = true>
    hipfftw_general_layout_data<rank, 1> hipfftw_get_data_layout(const iodim* dims,
                                                                 const iodim* howmany_dims)
    {
        if(!dims)
            throw hipfftw_invalid_arg("dims argument must not be nullptr.");
        if(!howmany_dims)
            throw hipfftw_invalid_arg("howmany_dims argument must not be nullptr.");

        hipfftw_general_layout_data<rank, 1> ret;
        for(auto dim = rank; dim-- > 0;)
        {
            ret.lengths[dim]  = dims[dim].n;
            ret.istrides[dim] = dims[dim].is;
            ret.ostrides[dim] = dims[dim].os;
        }
        ret.batches[0] = howmany_dims[0].n;
        ret.idist[0]   = howmany_dims[0].is;
        ret.odist[0]   = howmany_dims[0].os;
        return ret;
    }

    inline void hipfftw_validate_sign(int sign)
    {
        if(sign != FFTW_FORWARD && sign != FFTW_BACKWARD)
            throw hipfftw_invalid_arg("sign values must be FFTW_FORWARD or FFTW_BACKWARD.");
    }

    // read the environment variable env_var and convert it to a size_t value.
    // If the environment variable is not set or if the conversion fails, the default value
    // is returned.
    size_t hipfftw_fetch_env_var(const char* env_var, size_t default_val) noexcept
    {
        try
        {
            const std::string tmp = rocfft_getenv(env_var);
            if(tmp.empty())
                return default_val;
            const auto ret = std::stoull(tmp);
            return ret > std::numeric_limits<size_t>::max() ? std::numeric_limits<size_t>::max()
                                                            : static_cast<size_t>(ret);
        }
        catch(...)
        {
            return default_val;
        }
    }

    bool hipfftw_handler_is_verbose() noexcept
    {
        return hipfftw_fetch_env_var("HIPFFTW_LOG_EXCEPTIONS", 0) > 0;
    }

    inline void hipfftw_exception_handler(const char* user_facing_function) noexcept
    try
    {
        if(!hipfftw_handler_is_verbose())
            return;

        // log failure-specific information
        try
        {
            throw;
        }
        catch(const hipfftw_invalid_arg& e)
        {
            std::cerr << "Invalid argument reported by " << user_facing_function
                      << ". Details: " << e.what() << std::endl;
        }
        catch(const hipfftw_unsupported& e)
        {
            std::cerr << "Unsupported usage reported by " << user_facing_function
                      << ". Details: " << e.what() << std::endl;
        }
        catch(const hipfftw_internal_logic_error& e)
        {
            std::cerr << "A logic error internal to hipfftw was detected and reported by "
                      << user_facing_function << ". Details: " << e.what() << std::endl;
        }
        catch(const rocfft_failure& e)
        {
            std::cerr << "A rocfft failure was detected and reported by " << user_facing_function
                      << ". Details: " << e.what() << std::endl;
        }
        catch(const hipfftw_bad_gpu_alloc& e)
        {
            std::cerr << "A GPU allocation failure was detected and reported by "
                      << user_facing_function << ". Details: " << e.what();
            if(e.hip_error != hipSuccess)
                std::cerr << "\nThe hip error code was " << e.hip_error << ".";
            std::cerr << "\nThe attempted size was " << e.attempted_size << " bytes" << std::endl;
        }
        catch(const hipfftw_bad_alloc& e)
        {
            std::cerr << "An allocation failure was detected and reported by "
                      << user_facing_function << ". Details: " << e.what();
            if(e.hip_error != hipSuccess)
                std::cerr << "\nThe hip error code was " << e.hip_error << ".";
            std::cerr << "\nThe attempted size was " << e.attempted_size << " bytes" << std::endl;
        }
        catch(const hipfftw_runtime_error& e)
        {
            std::cerr << "A hip-specific runtime error was detected and reported by "
                      << user_facing_function << ". Details: " << e.what();
            if(e.hip_error != hipSuccess)
                std::cerr << "\nThe hip error code was " << e.hip_error << ".";
            std::cerr << std::endl;
        }
        catch(const std::runtime_error& e)
        {
            std::cerr << "A runtime error was detected and reported by " << user_facing_function
                      << ". Details: " << e.what() << std::endl;
        }
        catch(...)
        {
            std::cerr << "An unidentified exception was detected and reported by "
                      << user_facing_function << "." << std::endl;
        }
    }
    catch(...)
    {
        // one of the above catch blocks threw as it attempted to log failure-related information...
        // ignore (std::terminate invoked otherwise...)
    }

    template <hipMemoryType type>
    size_t hipfftw_alloc_host_limit() noexcept
    {
        static_assert(type == hipMemoryType::hipMemoryTypeHost
                      || type == hipMemoryType::hipMemoryTypeUnregistered);
        constexpr size_t no_limit = std::numeric_limits<size_t>::max();
        if constexpr(type == hipMemoryType::hipMemoryTypeHost)
            return hipfftw_fetch_env_var("HIPFFTW_BYTE_SIZE_LIMIT_PINNED_HOST_ALLOC", no_limit);
        else
            return hipfftw_fetch_env_var("HIPFFTW_BYTE_SIZE_LIMIT_PAGEABLE_HOST_ALLOC", no_limit);
    }

    // possible TODO for hipfftw_alloc_host_accessible: consider using hipMallocManaged,
    // first, if the device supports it [LINUX ONLY].
    // NOTE: a limit may be set for any attempted kind of allocation via a dedicated
    // environment variable. If the requested byte size exceeds that limit, a lesser-ranked
    // kind of allocation is attempted instead.
    // Current ranking:
    // 1. pinned host allocation
    // 2. pageable host allocation
    template <typename element_type = void, hipMemoryType type = hipMemoryType::hipMemoryTypeHost>
    element_type* hipfftw_alloc_host_accessible(size_t num_elements)
    {
        static_assert(type == hipMemoryType::hipMemoryTypeHost
                      || type == hipMemoryType::hipMemoryTypeUnregistered);
        // exception specific to this internal routine:
        struct hipfftw_flow_redirection : public std::runtime_error
        {
            using std::runtime_error::runtime_error;
        };

        void* ret = nullptr;
        try
        {
            const size_t byte_size
                = num_elements
                  * sizeof(
                      std::conditional_t<std::is_same_v<void, element_type>, char, element_type>);
            if(byte_size > 0)
            {
                if(byte_size > hipfftw_alloc_host_limit<type>())
                {
                    throw hipfftw_flow_redirection(
                        "the requested size exceeds the limit set via a dedicated environment "
                        "variable: a lesser-ranked allocation type may be attempted.");
                }
                if constexpr(type == hipMemoryType::hipMemoryTypeHost)
                {
                    auto hip_status = hipHostMalloc(&ret, byte_size);
                    if(hip_status != hipSuccess || !ret)
                    {
                        throw hipfftw_bad_alloc(
                            "allocation for pinned host memory failed.", byte_size, hip_status);
                    }
                }
                else
                {
                    constexpr size_t alignment = 64;
#ifdef _WIN32
                    ret = _aligned_malloc(byte_size, alignment);
#else
                    ret = std::aligned_alloc(alignment, byte_size);
#endif
                    if(!ret)
                        throw hipfftw_bad_alloc("allocation for pageable host memory failed.",
                                                byte_size);
                }
            }
        }
        catch(const hipfftw_flow_redirection& e)
        {
            if(hipfftw_handler_is_verbose())
                std::cerr << "Redirecting execution flow: " << e.what() << std::endl;
            if constexpr(type == hipMemoryType::hipMemoryTypeHost)
            {
                // pinned host allocation was ruled out
                // --> attempt pageable allocation
                return hipfftw_alloc_host_accessible<element_type,
                                                     hipMemoryType::hipMemoryTypeUnregistered>(
                    num_elements);
            }
            else
            {
                // no other fallback
                ret = nullptr;
            }
        }
        catch(...)
        {
            throw;
        }
        return static_cast<element_type*>(ret);
    }

    void hipfftw_free(void* ptr)
    {
        // create an owning data pointer bundle on given pointed to leverage
        // the structure destructor's logic as it goes out of scope
        hipfftw_data_ptr_bundle<hipfftw_owns_it> bundle(ptr);
    }
} // end of implementation details

// definition of the header's precision-specific structures
struct fftwf_plan_s : public hipfftw_plan_internal<rocfft_precision_single>
{
};
struct fftw_plan_s : public hipfftw_plan_internal<rocfft_precision_double>
{
};

template <rocfft_precision prec>
struct hipfftw_plan;
template <>
struct hipfftw_plan<rocfft_precision_single>
{
    using type = fftwf_plan_s;
};
template <>
struct hipfftw_plan<rocfft_precision_double>
{
    using type = fftw_plan_s;
};
template <rocfft_precision prec>
using hipfftw_plan_t = typename hipfftw_plan<prec>::type;

template <rocfft_transform_type dft_type, rocfft_precision prec, size_t rank, size_t batch_rank = 1>
static hipfftw_plan_t<prec>*
    hipfftw_create_plan(const hipfftw_general_layout_data<rank, batch_rank>      layout,
                        hipfftw_user_data_t<dft_type, prec, fft_io::fft_io_in>*  user_in,
                        hipfftw_user_data_t<dft_type, prec, fft_io::fft_io_out>* user_out,
                        unsigned                                                 flags)
{
    auto ret = std::make_unique<hipfftw_plan_t<prec>>();
    ret->template init<dft_type, rank, batch_rank>(layout, user_in, user_out, flags);
    return ret.release();
}

template <rocfft_transform_type dft_type, rocfft_precision prec>
static hipfftw_plan_t<prec>*
    hipfftw_create_basic_plan(int                                                      rank,
                              const int*                                               n,
                              hipfftw_user_data_t<dft_type, prec, fft_io::fft_io_in>*  in,
                              hipfftw_user_data_t<dft_type, prec, fft_io::fft_io_out>* out,
                              unsigned                                                 flags)
{
    if(rank <= 0)
        throw hipfftw_invalid_arg("rank values must be strictly positive.");
    // rank == 1, 2, 3, or unsupported
    switch(rank)
    {
    case 1:
    {
        const auto data_layout = hipfftw_get_data_layout<1, dft_type>(n, in, out);
        return hipfftw_create_plan<dft_type, prec>(data_layout, in, out, flags);
    }
    case 2:
    {
        const auto data_layout = hipfftw_get_data_layout<2, dft_type>(n, in, out);
        return hipfftw_create_plan<dft_type, prec>(data_layout, in, out, flags);
    }
    case 3:
    {
        const auto data_layout = hipfftw_get_data_layout<3, dft_type>(n, in, out);
        return hipfftw_create_plan<dft_type, prec>(data_layout, in, out, flags);
    }
    default:
        throw hipfftw_unsupported("rank values larger than 3 are not supported.");
    }
    // unreachable
}

template <rocfft_precision prec>
static hipfftw_plan_t<prec>* hipfftw_create_basic_complex_plan(int                           rank,
                                                               const int*                    n,
                                                               int                           sign,
                                                               hipfftw_complex_data_t<prec>* in,
                                                               hipfftw_complex_data_t<prec>* out,
                                                               unsigned                      flags)
{
    hipfftw_validate_sign(sign);
    if(sign == FFTW_FORWARD)
        return hipfftw_create_basic_plan<rocfft_transform_type_complex_forward, prec>(
            rank, n, in, out, flags);
    else
        return hipfftw_create_basic_plan<rocfft_transform_type_complex_inverse, prec>(
            rank, n, in, out, flags);
}

template <rocfft_transform_type dft_type, rocfft_precision prec>
static hipfftw_plan_t<prec>*
    hipfftw_create_advanced_plan(int                                                      rank,
                                 const int*                                               n,
                                 int                                                      howmany,
                                 hipfftw_user_data_t<dft_type, prec, fft_io::fft_io_in>*  in,
                                 const int*                                               inembed,
                                 int                                                      istride,
                                 int                                                      idist,
                                 hipfftw_user_data_t<dft_type, prec, fft_io::fft_io_out>* out,
                                 const int*                                               onembed,
                                 int                                                      ostride,
                                 int                                                      odist,
                                 unsigned                                                 flags)
{
    if(rank <= 0)
        throw hipfftw_invalid_arg("rank values must be strictly positive.");
    // rank == 1, 2, 3, or unsupported
    switch(rank)
    {
    case 1:
    {
        const auto data_layout = hipfftw_get_data_layout<1, dft_type>(
            n, in, out, istride, ostride, inembed, onembed, howmany, idist, odist);
        return hipfftw_create_plan<dft_type, prec>(data_layout, in, out, flags);
    }
    case 2:
    {
        const auto data_layout = hipfftw_get_data_layout<2, dft_type>(
            n, in, out, istride, ostride, inembed, onembed, howmany, idist, odist);
        return hipfftw_create_plan<dft_type, prec>(data_layout, in, out, flags);
    }
    case 3:
    {
        const auto data_layout = hipfftw_get_data_layout<3, dft_type>(
            n, in, out, istride, ostride, inembed, onembed, howmany, idist, odist);
        return hipfftw_create_plan<dft_type, prec>(data_layout, in, out, flags);
    }
    default:
        throw hipfftw_unsupported("rank values larger than 3 are not supported.");
    }
    // unreachable
}

template <rocfft_precision prec>
static hipfftw_plan_t<prec>* hipfftw_create_advanced_complex_plan(int        rank,
                                                                  const int* n,
                                                                  int        howmany,
                                                                  hipfftw_complex_data_t<prec>* in,
                                                                  const int* inembed,
                                                                  int        istride,
                                                                  int        idist,
                                                                  hipfftw_complex_data_t<prec>* out,
                                                                  const int* onembed,
                                                                  int        ostride,
                                                                  int        odist,
                                                                  int        sign,
                                                                  unsigned   flags)
{
    hipfftw_validate_sign(sign);
    if(sign == FFTW_FORWARD)
        return hipfftw_create_advanced_plan<rocfft_transform_type_complex_forward, prec>(
            rank, n, howmany, in, inembed, istride, idist, out, onembed, ostride, odist, flags);
    else
        return hipfftw_create_advanced_plan<rocfft_transform_type_complex_inverse, prec>(
            rank, n, howmany, in, inembed, istride, idist, out, onembed, ostride, odist, flags);
}

template <rocfft_transform_type dft_type, rocfft_precision prec, typename iodim>
static hipfftw_plan_t<prec>*
    hipfftw_create_guru_plan(int                                                      rank,
                             const iodim*                                             dims,
                             int                                                      howmany_rank,
                             const iodim*                                             howmany_dims,
                             hipfftw_user_data_t<dft_type, prec, fft_io::fft_io_in>*  in,
                             hipfftw_user_data_t<dft_type, prec, fft_io::fft_io_out>* out,
                             unsigned                                                 flags)
{
    static_assert(std::is_same_v<iodim, hipfftw_iodim> || std::is_same_v<iodim, hipfftw_iodim64>);
    if(rank <= 0 || howmany_rank <= 0)
        throw hipfftw_invalid_arg("rank and howmany_rank values must be strictly positive.");
    if(howmany_rank != 1)
        throw hipfftw_unsupported("howmany_rank values larger than 1 are not supported.");
    // rank == 1, 2, 3, or unsupported
    switch(rank)
    {
    case 1:
    {
        const auto data_layout = hipfftw_get_data_layout<1, iodim>(dims, howmany_dims);
        return hipfftw_create_plan<dft_type, prec>(data_layout, in, out, flags);
    }
    case 2:
    {
        const auto data_layout = hipfftw_get_data_layout<2, iodim>(dims, howmany_dims);
        return hipfftw_create_plan<dft_type, prec>(data_layout, in, out, flags);
    }
    case 3:
    {
        const auto data_layout = hipfftw_get_data_layout<3, iodim>(dims, howmany_dims);
        return hipfftw_create_plan<dft_type, prec>(data_layout, in, out, flags);
    }
    default:
        throw hipfftw_unsupported("rank values larger than 3 are not supported.");
    }
    // unreachable
}

template <rocfft_precision prec, typename iodim>
static hipfftw_plan_t<prec>* hipfftw_create_guru_complex_plan(int          rank,
                                                              const iodim* dims,
                                                              int          howmany_rank,
                                                              const iodim* howmany_dims,
                                                              hipfftw_complex_data_t<prec>* in,
                                                              hipfftw_complex_data_t<prec>* out,
                                                              int                           sign,
                                                              unsigned                      flags)
{
    hipfftw_validate_sign(sign);
    if(sign == FFTW_FORWARD)
        return hipfftw_create_guru_plan<rocfft_transform_type_complex_forward, prec, iodim>(
            rank, dims, howmany_rank, howmany_dims, in, out, flags);
    else
        return hipfftw_create_guru_plan<rocfft_transform_type_complex_inverse, prec, iodim>(
            rank, dims, howmany_rank, howmany_dims, in, out, flags);
}

void* fftw_malloc(size_t n)
try
{
    return hipfftw_alloc_host_accessible(n);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

void* fftwf_malloc(size_t n)
try
{
    return hipfftw_alloc_host_accessible(n);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

double* fftw_alloc_real(size_t n)
try
{
    return hipfftw_alloc_host_accessible<double>(n);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftw_complex* fftw_alloc_complex(size_t n)
try
{
    return hipfftw_alloc_host_accessible<fftw_complex>(n);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

float* fftwf_alloc_real(size_t n)
try
{
    return hipfftw_alloc_host_accessible<float>(n);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftwf_complex* fftwf_alloc_complex(size_t n)
try
{
    return hipfftw_alloc_host_accessible<fftwf_complex>(n);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

void fftw_free(void* p)
try
{
    hipfftw_free(p);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return;
}

void fftwf_free(void* p)
try
{
    hipfftw_free(p);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return;
}

void fftw_destroy_plan(fftw_plan plan)
{
    delete plan;
}

void fftwf_destroy_plan(fftwf_plan plan)
{
    delete plan;
}

void fftw_cleanup() {}

void fftwf_cleanup() {}

/* ------------------------------------------------------------------------- */
/*                          EXECUTION FUNCTIONS                              */
/* ------------------------------------------------------------------------- */

void fftw_execute(const fftw_plan plan)
try
{
    if(!plan)
        throw hipfftw_invalid_arg("plan argument cannot be nullptr.");
    plan->execute();
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return;
}

void fftw_execute_dft(const fftw_plan plan, fftw_complex* in, fftw_complex* out)
try
{
    if(!plan)
        throw hipfftw_invalid_arg("plan argument cannot be nullptr.");
    if(is_real(plan->plan_dft_type))
        throw hipfftw_invalid_arg(
            "this function rejects plans created for real DFT(s), i.e., plans created by any of "
            "the fftw_plan_*_r2c or fftw_plan_*_c2r functions.");
    plan->new_array_execute(in, out);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return;
}

void fftw_execute_dft_r2c(const fftw_plan plan, double* in, fftw_complex* out)
try
{
    if(!plan)
        throw hipfftw_invalid_arg("plan argument cannot be nullptr.");
    if(plan->plan_dft_type != rocfft_transform_type_real_forward)
        throw hipfftw_invalid_arg("this function requires a plan for real forward DFT(s), i.e., a "
                                  "plan created by any of the fftw_plan_*_r2c functions.");
    plan->new_array_execute(in, out);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return;
}

void fftw_execute_dft_c2r(const fftw_plan plan, fftw_complex* in, double* out)
try
{
    if(!plan)
        throw hipfftw_invalid_arg("plan argument cannot be nullptr.");
    if(plan->plan_dft_type != rocfft_transform_type_real_inverse)
        throw hipfftw_invalid_arg("this function requires a plan for real backward DFT(s), i.e., a "
                                  "plan created by any of the fftw_plan_*_c2r functions.");
    plan->new_array_execute(in, out);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return;
}

void fftwf_execute(const fftwf_plan plan)
try
{
    if(!plan)
        throw hipfftw_invalid_arg("plan argument cannot be nullptr.");
    plan->execute();
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return;
}

void fftwf_execute_dft(const fftwf_plan plan, fftwf_complex* in, fftwf_complex* out)
try
{
    if(!plan)
        throw hipfftw_invalid_arg("plan argument cannot be nullptr.");
    if(is_real(plan->plan_dft_type))
        throw hipfftw_invalid_arg(
            "this function rejects plans created for real DFT(s), i.e., plans created by any of "
            "the fftwf_plan_*_r2c or fftwf_plan_*_c2r functions.");
    plan->new_array_execute(in, out);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return;
}

void fftwf_execute_dft_r2c(const fftwf_plan plan, float* in, fftwf_complex* out)
try
{
    if(!plan)
        throw hipfftw_invalid_arg("plan argument cannot be nullptr.");
    if(plan->plan_dft_type != rocfft_transform_type_real_forward)
        throw hipfftw_invalid_arg("this function requires a plan for real forward DFT(s), i.e., a "
                                  "plan created by any of the fftwf_plan_*_r2c functions.");
    plan->new_array_execute(in, out);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return;
}

void fftwf_execute_dft_c2r(const fftwf_plan plan, fftwf_complex* in, float* out)
try
{
    if(!plan)
        throw hipfftw_invalid_arg("plan argument cannot be nullptr.");
    if(plan->plan_dft_type != rocfft_transform_type_real_inverse)
        throw hipfftw_invalid_arg("this function requires a plan for real backward DFT(s), i.e., a "
                                  "plan created by any of the fftwf_plan_*_c2r functions.");
    plan->new_array_execute(in, out);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return;
}

/* ------------------------------------------------------------------------- */
/*                    BASIC PLAN CREATION FUNCTIONS                          */
/* ------------------------------------------------------------------------- */

fftw_plan fftw_plan_dft_1d(int n, fftw_complex* in, fftw_complex* out, int sign, unsigned flags)
try
{
    constexpr int  rank      = 1;
    constexpr auto prec      = rocfft_precision_double;
    const int      len[rank] = {n};
    return hipfftw_create_basic_complex_plan<prec>(rank, len, sign, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftwf_plan fftwf_plan_dft_1d(int n, fftwf_complex* in, fftwf_complex* out, int sign, unsigned flags)
try
{
    constexpr int  rank      = 1;
    constexpr auto prec      = rocfft_precision_single;
    const int      len[rank] = {n};
    return hipfftw_create_basic_complex_plan<prec>(rank, len, sign, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftw_plan
    fftw_plan_dft_2d(int n0, int n1, fftw_complex* in, fftw_complex* out, int sign, unsigned flags)
try
{
    constexpr int  rank      = 2;
    constexpr auto prec      = rocfft_precision_double;
    const int      len[rank] = {n0, n1};
    return hipfftw_create_basic_complex_plan<prec>(rank, len, sign, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftwf_plan fftwf_plan_dft_2d(
    int n0, int n1, fftwf_complex* in, fftwf_complex* out, int sign, unsigned flags)
try
{
    constexpr int  rank      = 2;
    constexpr auto prec      = rocfft_precision_single;
    const int      len[rank] = {n0, n1};
    return hipfftw_create_basic_complex_plan<prec>(rank, len, sign, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftw_plan fftw_plan_dft_3d(
    int n0, int n1, int n2, fftw_complex* in, fftw_complex* out, int sign, unsigned flags)
try
{
    constexpr int  rank      = 3;
    constexpr auto prec      = rocfft_precision_double;
    const int      len[rank] = {n0, n1, n2};
    return hipfftw_create_basic_complex_plan<prec>(rank, len, sign, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftwf_plan fftwf_plan_dft_3d(
    int n0, int n1, int n2, fftwf_complex* in, fftwf_complex* out, int sign, unsigned flags)
try
{
    constexpr int  rank      = 3;
    constexpr auto prec      = rocfft_precision_single;
    const int      len[rank] = {n0, n1, n2};
    return hipfftw_create_basic_complex_plan<prec>(rank, len, sign, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftw_plan fftw_plan_dft(
    int rank, const int* n, fftw_complex* in, fftw_complex* out, int sign, unsigned flags)
try
{
    constexpr auto prec = rocfft_precision_double;
    return hipfftw_create_basic_complex_plan<prec>(rank, n, sign, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftwf_plan fftwf_plan_dft(
    int rank, const int* n, fftwf_complex* in, fftwf_complex* out, int sign, unsigned flags)
try
{
    constexpr auto prec = rocfft_precision_single;
    return hipfftw_create_basic_complex_plan<prec>(rank, n, sign, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftw_plan fftw_plan_dft_r2c_1d(int n, double* in, fftw_complex* out, unsigned flags)
try
{
    constexpr int  rank      = 1;
    constexpr auto dft_type  = rocfft_transform_type_real_forward;
    constexpr auto prec      = rocfft_precision_double;
    const int      len[rank] = {n};
    return hipfftw_create_basic_plan<dft_type, prec>(rank, len, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftwf_plan fftwf_plan_dft_r2c_1d(int n, float* in, fftwf_complex* out, unsigned flags)
try
{
    constexpr int  rank      = 1;
    constexpr auto dft_type  = rocfft_transform_type_real_forward;
    constexpr auto prec      = rocfft_precision_single;
    const int      len[rank] = {n};
    return hipfftw_create_basic_plan<dft_type, prec>(rank, len, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftw_plan fftw_plan_dft_r2c_2d(int n0, int n1, double* in, fftw_complex* out, unsigned flags)
try
{
    constexpr int  rank      = 2;
    constexpr auto dft_type  = rocfft_transform_type_real_forward;
    constexpr auto prec      = rocfft_precision_double;
    const int      len[rank] = {n0, n1};
    return hipfftw_create_basic_plan<dft_type, prec>(rank, len, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftwf_plan fftwf_plan_dft_r2c_2d(int n0, int n1, float* in, fftwf_complex* out, unsigned flags)
try
{
    constexpr int  rank      = 2;
    constexpr auto dft_type  = rocfft_transform_type_real_forward;
    constexpr auto prec      = rocfft_precision_single;
    const int      len[rank] = {n0, n1};
    return hipfftw_create_basic_plan<dft_type, prec>(rank, len, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftw_plan
    fftw_plan_dft_r2c_3d(int n0, int n1, int n2, double* in, fftw_complex* out, unsigned flags)
try
{
    constexpr int  rank      = 3;
    constexpr auto dft_type  = rocfft_transform_type_real_forward;
    constexpr auto prec      = rocfft_precision_double;
    const int      len[rank] = {n0, n1, n2};
    return hipfftw_create_basic_plan<dft_type, prec>(rank, len, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftwf_plan
    fftwf_plan_dft_r2c_3d(int n0, int n1, int n2, float* in, fftwf_complex* out, unsigned flags)
try
{
    constexpr int  rank      = 3;
    constexpr auto dft_type  = rocfft_transform_type_real_forward;
    constexpr auto prec      = rocfft_precision_single;
    const int      len[rank] = {n0, n1, n2};
    return hipfftw_create_basic_plan<dft_type, prec>(rank, len, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftw_plan fftw_plan_dft_r2c(int rank, const int* n, double* in, fftw_complex* out, unsigned flags)
try
{
    constexpr auto dft_type = rocfft_transform_type_real_forward;
    constexpr auto prec     = rocfft_precision_double;
    return hipfftw_create_basic_plan<dft_type, prec>(rank, n, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftwf_plan fftwf_plan_dft_r2c(int rank, const int* n, float* in, fftwf_complex* out, unsigned flags)
try
{
    constexpr auto dft_type = rocfft_transform_type_real_forward;
    constexpr auto prec     = rocfft_precision_single;
    return hipfftw_create_basic_plan<dft_type, prec>(rank, n, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftw_plan fftw_plan_dft_c2r_1d(int n, fftw_complex* in, double* out, unsigned flags)
try
{
    constexpr int  rank      = 1;
    constexpr auto dft_type  = rocfft_transform_type_real_inverse;
    constexpr auto prec      = rocfft_precision_double;
    const int      len[rank] = {n};
    return hipfftw_create_basic_plan<dft_type, prec>(rank, len, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftwf_plan fftwf_plan_dft_c2r_1d(int n, fftwf_complex* in, float* out, unsigned flags)
try
{
    constexpr int  rank      = 1;
    constexpr auto dft_type  = rocfft_transform_type_real_inverse;
    constexpr auto prec      = rocfft_precision_single;
    const int      len[rank] = {n};
    return hipfftw_create_basic_plan<dft_type, prec>(rank, len, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftw_plan fftw_plan_dft_c2r_2d(int n0, int n1, fftw_complex* in, double* out, unsigned flags)
try
{
    constexpr int  rank      = 2;
    constexpr auto dft_type  = rocfft_transform_type_real_inverse;
    constexpr auto prec      = rocfft_precision_double;
    const int      len[rank] = {n0, n1};
    return hipfftw_create_basic_plan<dft_type, prec>(rank, len, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftwf_plan fftwf_plan_dft_c2r_2d(int n0, int n1, fftwf_complex* in, float* out, unsigned flags)
try
{
    constexpr int  rank      = 2;
    constexpr auto dft_type  = rocfft_transform_type_real_inverse;
    constexpr auto prec      = rocfft_precision_single;
    const int      len[rank] = {n0, n1};
    return hipfftw_create_basic_plan<dft_type, prec>(rank, len, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftw_plan
    fftw_plan_dft_c2r_3d(int n0, int n1, int n2, fftw_complex* in, double* out, unsigned flags)
try
{
    constexpr int  rank      = 3;
    constexpr auto dft_type  = rocfft_transform_type_real_inverse;
    constexpr auto prec      = rocfft_precision_double;
    const int      len[rank] = {n0, n1, n2};
    return hipfftw_create_basic_plan<dft_type, prec>(rank, len, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftwf_plan
    fftwf_plan_dft_c2r_3d(int n0, int n1, int n2, fftwf_complex* in, float* out, unsigned flags)
try
{
    constexpr int  rank      = 3;
    constexpr auto dft_type  = rocfft_transform_type_real_inverse;
    constexpr auto prec      = rocfft_precision_single;
    const int      len[rank] = {n0, n1, n2};
    return hipfftw_create_basic_plan<dft_type, prec>(rank, len, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftw_plan fftw_plan_dft_c2r(int rank, const int* n, fftw_complex* in, double* out, unsigned flags)
try
{
    constexpr auto dft_type = rocfft_transform_type_real_inverse;
    constexpr auto prec     = rocfft_precision_double;
    return hipfftw_create_basic_plan<dft_type, prec>(rank, n, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftwf_plan fftwf_plan_dft_c2r(int rank, const int* n, fftwf_complex* in, float* out, unsigned flags)
try
{
    constexpr auto dft_type = rocfft_transform_type_real_inverse;
    constexpr auto prec     = rocfft_precision_single;
    return hipfftw_create_basic_plan<dft_type, prec>(rank, n, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

/* ------------------------------------------------------------------------- */
/*                  ADVANCED PLAN CREATION FUNCTIONS                         */
/* ------------------------------------------------------------------------- */

fftw_plan fftw_plan_many_dft(int           rank,
                             const int*    n,
                             int           howmany,
                             fftw_complex* in,
                             const int*    inembed,
                             int           istride,
                             int           idist,
                             fftw_complex* out,
                             const int*    onembed,
                             int           ostride,
                             int           odist,
                             int           sign,
                             unsigned      flags)
try
{
    constexpr auto prec = rocfft_precision_double;
    return hipfftw_create_advanced_complex_plan<prec>(
        rank, n, howmany, in, inembed, istride, idist, out, onembed, ostride, odist, sign, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftwf_plan fftwf_plan_many_dft(int            rank,
                               const int*     n,
                               int            howmany,
                               fftwf_complex* in,
                               const int*     inembed,
                               int            istride,
                               int            idist,
                               fftwf_complex* out,
                               const int*     onembed,
                               int            ostride,
                               int            odist,
                               int            sign,
                               unsigned       flags)
try
{
    constexpr auto prec = rocfft_precision_single;
    return hipfftw_create_advanced_complex_plan<prec>(
        rank, n, howmany, in, inembed, istride, idist, out, onembed, ostride, odist, sign, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftw_plan fftw_plan_many_dft_r2c(int           rank,
                                 const int*    n,
                                 int           howmany,
                                 double*       in,
                                 const int*    inembed,
                                 int           istride,
                                 int           idist,
                                 fftw_complex* out,
                                 const int*    onembed,
                                 int           ostride,
                                 int           odist,
                                 unsigned      flags)
try
{
    constexpr auto prec     = rocfft_precision_double;
    constexpr auto dft_type = rocfft_transform_type_real_forward;
    return hipfftw_create_advanced_plan<dft_type, prec>(
        rank, n, howmany, in, inembed, istride, idist, out, onembed, ostride, odist, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftwf_plan fftwf_plan_many_dft_r2c(int            rank,
                                   const int*     n,
                                   int            howmany,
                                   float*         in,
                                   const int*     inembed,
                                   int            istride,
                                   int            idist,
                                   fftwf_complex* out,
                                   const int*     onembed,
                                   int            ostride,
                                   int            odist,
                                   unsigned       flags)
try
{
    constexpr auto prec     = rocfft_precision_single;
    constexpr auto dft_type = rocfft_transform_type_real_forward;
    return hipfftw_create_advanced_plan<dft_type, prec>(
        rank, n, howmany, in, inembed, istride, idist, out, onembed, ostride, odist, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftw_plan fftw_plan_many_dft_c2r(int           rank,
                                 const int*    n,
                                 int           howmany,
                                 fftw_complex* in,
                                 const int*    inembed,
                                 int           istride,
                                 int           idist,
                                 double*       out,
                                 const int*    onembed,
                                 int           ostride,
                                 int           odist,
                                 unsigned      flags)
try
{
    constexpr auto prec     = rocfft_precision_double;
    constexpr auto dft_type = rocfft_transform_type_real_inverse;
    return hipfftw_create_advanced_plan<dft_type, prec>(
        rank, n, howmany, in, inembed, istride, idist, out, onembed, ostride, odist, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftwf_plan fftwf_plan_many_dft_c2r(int            rank,
                                   const int*     n,
                                   int            howmany,
                                   fftwf_complex* in,
                                   const int*     inembed,
                                   int            istride,
                                   int            idist,
                                   float*         out,
                                   const int*     onembed,
                                   int            ostride,
                                   int            odist,
                                   unsigned       flags)
try
{
    constexpr auto prec     = rocfft_precision_single;
    constexpr auto dft_type = rocfft_transform_type_real_inverse;
    return hipfftw_create_advanced_plan<dft_type, prec>(
        rank, n, howmany, in, inembed, istride, idist, out, onembed, ostride, odist, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

/* ------------------------------------------------------------------------- */
/*                      GURU PLAN CREATION FUNCTIONS                         */
/* ------------------------------------------------------------------------- */

fftw_plan fftw_plan_guru_dft(int               rank,
                             const fftw_iodim* dims,
                             int               howmany_rank,
                             const fftw_iodim* howmany_dims,
                             fftw_complex*     in,
                             fftw_complex*     out,
                             int               sign,
                             unsigned          flags)
try
{
    constexpr auto prec = rocfft_precision_double;
    return hipfftw_create_guru_complex_plan<prec, hipfftw_iodim>(
        rank, dims, howmany_rank, howmany_dims, in, out, sign, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftwf_plan fftwf_plan_guru_dft(int                rank,
                               const fftwf_iodim* dims,
                               int                howmany_rank,
                               const fftwf_iodim* howmany_dims,
                               fftwf_complex*     in,
                               fftwf_complex*     out,
                               int                sign,
                               unsigned           flags)
try
{
    constexpr auto prec = rocfft_precision_single;
    return hipfftw_create_guru_complex_plan<prec, hipfftw_iodim>(
        rank, dims, howmany_rank, howmany_dims, in, out, sign, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftw_plan fftw_plan_guru_dft_r2c(int               rank,
                                 const fftw_iodim* dims,
                                 int               howmany_rank,
                                 const fftw_iodim* howmany_dims,
                                 double*           in,
                                 fftw_complex*     out,
                                 unsigned          flags)
try
{
    constexpr auto prec = rocfft_precision_double;
    return hipfftw_create_guru_plan<rocfft_transform_type_real_forward, prec, hipfftw_iodim>(
        rank, dims, howmany_rank, howmany_dims, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftwf_plan fftwf_plan_guru_dft_r2c(int                rank,
                                   const fftwf_iodim* dims,
                                   int                howmany_rank,
                                   const fftwf_iodim* howmany_dims,
                                   float*             in,
                                   fftwf_complex*     out,
                                   unsigned           flags)
try
{
    constexpr auto prec = rocfft_precision_single;
    return hipfftw_create_guru_plan<rocfft_transform_type_real_forward, prec, hipfftw_iodim>(
        rank, dims, howmany_rank, howmany_dims, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftw_plan fftw_plan_guru_dft_c2r(int               rank,
                                 const fftw_iodim* dims,
                                 int               howmany_rank,
                                 const fftw_iodim* howmany_dims,
                                 fftw_complex*     in,
                                 double*           out,
                                 unsigned          flags)
try
{
    constexpr auto prec = rocfft_precision_double;
    return hipfftw_create_guru_plan<rocfft_transform_type_real_inverse, prec, hipfftw_iodim>(
        rank, dims, howmany_rank, howmany_dims, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftwf_plan fftwf_plan_guru_dft_c2r(int                rank,
                                   const fftwf_iodim* dims,
                                   int                howmany_rank,
                                   const fftwf_iodim* howmany_dims,
                                   fftwf_complex*     in,
                                   float*             out,
                                   unsigned           flags)
try
{
    constexpr auto prec = rocfft_precision_single;
    return hipfftw_create_guru_plan<rocfft_transform_type_real_inverse, prec, hipfftw_iodim>(
        rank, dims, howmany_rank, howmany_dims, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftw_plan fftw_plan_guru64_dft(int                 rank,
                               const fftw_iodim64* dims,
                               int                 howmany_rank,
                               const fftw_iodim64* howmany_dims,
                               fftw_complex*       in,
                               fftw_complex*       out,
                               int                 sign,
                               unsigned            flags)
try
{
    constexpr auto prec = rocfft_precision_double;
    return hipfftw_create_guru_complex_plan<prec, hipfftw_iodim64>(
        rank, dims, howmany_rank, howmany_dims, in, out, sign, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftwf_plan fftwf_plan_guru64_dft(int                  rank,
                                 const fftwf_iodim64* dims,
                                 int                  howmany_rank,
                                 const fftwf_iodim64* howmany_dims,
                                 fftwf_complex*       in,
                                 fftwf_complex*       out,
                                 int                  sign,
                                 unsigned             flags)
try
{
    constexpr auto prec = rocfft_precision_single;
    return hipfftw_create_guru_complex_plan<prec, hipfftw_iodim64>(
        rank, dims, howmany_rank, howmany_dims, in, out, sign, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftw_plan fftw_plan_guru64_dft_r2c(int                 rank,
                                   const fftw_iodim64* dims,
                                   int                 howmany_rank,
                                   const fftw_iodim64* howmany_dims,
                                   double*             in,
                                   fftw_complex*       out,
                                   unsigned            flags)
try
{
    constexpr auto prec = rocfft_precision_double;
    return hipfftw_create_guru_plan<rocfft_transform_type_real_forward, prec, hipfftw_iodim64>(
        rank, dims, howmany_rank, howmany_dims, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftwf_plan fftwf_plan_guru64_dft_r2c(int                  rank,
                                     const fftwf_iodim64* dims,
                                     int                  howmany_rank,
                                     const fftwf_iodim64* howmany_dims,
                                     float*               in,
                                     fftwf_complex*       out,
                                     unsigned             flags)
try
{
    constexpr auto prec = rocfft_precision_single;
    return hipfftw_create_guru_plan<rocfft_transform_type_real_forward, prec, hipfftw_iodim64>(
        rank, dims, howmany_rank, howmany_dims, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftw_plan fftw_plan_guru64_dft_c2r(int                 rank,
                                   const fftw_iodim64* dims,
                                   int                 howmany_rank,
                                   const fftw_iodim64* howmany_dims,
                                   fftw_complex*       in,
                                   double*             out,
                                   unsigned            flags)
try
{
    constexpr auto prec = rocfft_precision_double;
    return hipfftw_create_guru_plan<rocfft_transform_type_real_inverse, prec, hipfftw_iodim64>(
        rank, dims, howmany_rank, howmany_dims, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

fftwf_plan fftwf_plan_guru64_dft_c2r(int                  rank,
                                     const fftwf_iodim64* dims,
                                     int                  howmany_rank,
                                     const fftwf_iodim64* howmany_dims,
                                     fftwf_complex*       in,
                                     float*               out,
                                     unsigned             flags)
try
{
    constexpr auto prec = rocfft_precision_single;
    return hipfftw_create_guru_plan<rocfft_transform_type_real_inverse, prec, hipfftw_iodim64>(
        rank, dims, howmany_rank, howmany_dims, in, out, flags);
}
catch(...)
{
    hipfftw_exception_handler(__func__);
    return nullptr;
}

/* ------------------------------------------------------------------------- */
/*                           UTILITY FUNCTIONS                               */
/* ------------------------------------------------------------------------- */

void   fftw_print_plan(const fftw_plan) {}
void   fftwf_print_plan(const fftwf_plan) {}
void   fftw_set_timelimit(double) {}
void   fftwf_set_timelimit(double) {}
double fftw_cost(const fftw_plan)
{
    return 0.0;
}
double fftwf_cost(const fftw_plan)
{
    return 0.0;
}
void fftw_flops(const fftw_plan, double*, double*, double*) {}
void fftwf_flops(const fftw_plan, double*, double*, double*) {}
