// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

#pragma once
#ifndef FFTZTRANSFORM_H
#define FFTZTRANSFORM_H

// AOCL-FFTZ (https://github.com/amd/aocl-fftz) as a CPU reference FFT.
//
// This header has two parts:
//
// 1. fftz::plan, a small self-contained C++ wrapper of AOCL-FFTZ's native API.
//    It only depends on <aoclfftz.h> and the C++ standard library, and it is
//    always available.
//
// 2. An implementation of the reference-FFT template layer that the clients
//    use (fftw_trait, fftw_plan_guru64_*, fftw_plan_execute_*, ...) on top of
//    fftz::plan.  It is only enabled if REFERENCE_FFT_AOCL_FFTZ is defined, in
//    which case fftw_transform.h includes this header *instead of* <fftw3.h>.
//    The names of that layer are historical: they are kept as is so that the
//    clients are oblivious to the backend that is used.
//
// AOCL-FFTZ's native API is used rather than its optional FFTW-compatible
// wrapper library because the native API reports setup and execution failures
// (which we want to turn into test failures), and because it can be linked in
// the same executable as FFTW itself.

#include <aoclfftz.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace fftz
{
    // Description of one dimension, following the conventions of FFTW's guru64
    // interface: length and input/output strides (in units of elements), with
    // dimensions listed in row-major order (first dimension varies slowest).
    struct iodim
    {
        std::ptrdiff_t n;
        std::ptrdiff_t is;
        std::ptrdiff_t os;
    };

    enum class transform
    {
        c2c_forward,
        c2c_backward,
        r2c,
        c2r,
    };

    inline const char* to_string(transform kind)
    {
        switch(kind)
        {
        case transform::c2c_forward:
            return "complex forward";
        case transform::c2c_backward:
            return "complex backward";
        case transform::r2c:
            return "real forward";
        case transform::c2r:
            return "real backward";
        }
        return "unknown";
    }

    inline const char* to_string(aoclfftz_error_type status)
    {
        switch(status)
        {
        case AOCLFFTZ_TIME_OUT:
            return "AOCLFFTZ_TIME_OUT";
        case AOCLFFTZ_MEMORY_FAILURE:
            return "AOCLFFTZ_MEMORY_FAILURE";
        case AOCLFFTZ_INVALID_INPUT:
            return "AOCLFFTZ_INVALID_INPUT";
        case AOCLFFTZ_SETUP_FAILURE:
            return "AOCLFFTZ_SETUP_FAILURE";
        case AOCLFFTZ_EXECUTION_FAILURE:
            return "AOCLFFTZ_EXECUTION_FAILURE";
        case AOCLFFTZ_SUCCESS:
            return "AOCLFFTZ_SUCCESS";
        }
        return "unknown AOCL-FFTZ status";
    }

    // Maximum number of threads granted to plans created thereafter.  This
    // only has an effect if AOCL-FFTZ was built with multi-threading support
    // (the library otherwise falls back to a single thread).
    inline std::atomic<int>& plan_num_threads()
    {
        static std::atomic<int> num_threads{1};
        return num_threads;
    }

    inline void set_plan_num_threads(int num_threads)
    {
        plan_num_threads() = std::max(num_threads, 1);
    }

    // An AOCL-FFTZ "solution handle" for a transform of real type Treal
    // (float or double).
    //
    // The arguments of the constructor mirror FFTW's guru64 planners.  As for
    // those, whether the plan is in-place or not is determined by in == out,
    // and either pointer may be null if the buffers are only known at
    // execution time.  Complex data is interleaved.
    template <typename Treal>
    class plan
    {
        static_assert(std::is_same_v<Treal, float> || std::is_same_v<Treal, double>,
                      "AOCL-FFTZ supports single and double precision only");

        using problem_t = std::conditional_t<std::is_same_v<Treal, double>,
                                             aoclfftz_prob_desc_d_64_,
                                             aoclfftz_prob_desc_f_64_>;

        struct handle_deleter
        {
            void operator()(void* handle) const
            {
                aoclfftz_destroy(handle);
            }
        };
        std::unique_ptr<void, handle_deleter> handle;

        static std::string describe(int          rank,
                                    const iodim* dims,
                                    int          howmany_rank,
                                    const iodim* howmany_dims,
                                    bool         inplace,
                                    transform    kind)
        {
            std::string desc
                = std::string(to_string(kind))
                  + (std::is_same_v<Treal, double> ? ", double precision" : ", single precision")
                  + (inplace ? ", in-place" : ", out-of-place");
            auto append_dims = [&desc](const char* name, int count, const iodim* d) {
                desc += std::string(", ") + name + " (n/istride/ostride):";
                for(int i = 0; i < count; ++i)
                    desc += " " + std::to_string(d[i].n) + "/" + std::to_string(d[i].is) + "/"
                            + std::to_string(d[i].os);
            };
            append_dims("dims", rank, dims);
            append_dims("batch dims", howmany_rank, howmany_dims);
            return desc;
        }

    public:
        plan(int          rank,
             const iodim* dims,
             int          howmany_rank,
             const iodim* howmany_dims,
             void*        in,
             void*        out,
             transform    kind)
        {
            if(rank < 1 || dims == nullptr || howmany_rank < 0
               || (howmany_rank > 0 && howmany_dims == nullptr))
                throw std::invalid_argument("Invalid dimensions given to AOCL-FFTZ plan");

            // AOCL-FFTZ lists dimensions from the fastest-varying one to the
            // slowest-varying one, i.e. in reverse order compared to FFTW (and
            // rocFFT's clients).
            std::vector<aoclfftz_dim_t_64_> fftz_dims(rank);
            for(int i = 0; i < rank; ++i)
            {
                const auto& d           = dims[rank - 1 - i];
                fftz_dims[i].n          = d.n;
                fftz_dims[i].in_stride  = d.is;
                fftz_dims[i].out_stride = d.os;
            }

            // AOCL-FFTZ requires at least one batch dimension, and strictly
            // positive strides even where they are irrelevant (batch of 1).
            std::vector<aoclfftz_dim_t_64_> fftz_vecs(std::max(howmany_rank, 1));
            fftz_vecs[0].n          = 1;
            fftz_vecs[0].in_stride  = 1;
            fftz_vecs[0].out_stride = 1;
            for(int i = 0; i < howmany_rank; ++i)
            {
                const auto& d           = howmany_dims[howmany_rank - 1 - i];
                fftz_vecs[i].n          = d.n;
                fftz_vecs[i].in_stride  = d.is == 0 ? 1 : d.is;
                fftz_vecs[i].out_stride = d.os == 0 ? 1 : d.os;
            }

            const bool inplace = in == out;

            problem_t problem{};
            problem.in       = static_cast<Treal*>(in);
            problem.out      = static_cast<Treal*>(out);
            problem.vec_rank = static_cast<FFTZ_INT32>(fftz_vecs.size());
            problem.dim_rank = static_cast<FFTZ_INT32>(fftz_dims.size());
            problem.dims     = fftz_dims.data();
            problem.vecs     = fftz_vecs.data();

            // complex (0) or real (1) transform
            problem.flags.fft_type = (kind == transform::r2c || kind == transform::c2r) ? 1 : 0;
            // forward (0) or backward (1) transform
            problem.flags.fft_direction
                = (kind == transform::c2c_backward || kind == transform::c2r) ? 1 : 0;
            // in-order output
            problem.flags.storage_order = 0;
            // in-place (0) or out-of-place (1)
            problem.flags.fft_placement       = inplace ? 0 : 1;
            problem.flags.transpose_mode      = 0;
            problem.flags.bit_reproducibility = 0;

            // let the library use fewer threads than granted if it sees fit
            problem.pthr_fft.num_threads        = plan_num_threads();
            problem.pthr_fft.dynamic_load_model = 1;

            // highest optimization level: the library restricts itself to the
            // instruction sets that the CPU supports at run time
            problem.cntrl_params.opt_level     = 3;
            problem.cntrl_params.opt_off       = 0;
            problem.cntrl_params.logger_mode   = AOCLFFTZ_LOG_NONE;
            problem.cntrl_params.measure_stats = 0;

            // The problem descriptor (including dims and vecs) is only read
            // during setup.
            if constexpr(std::is_same_v<Treal, double>)
                handle.reset(aoclfftz_setup_d_64_(&problem));
            else
                handle.reset(aoclfftz_setup_f_64_(&problem));

            if(!handle)
                throw std::runtime_error(
                    "AOCL-FFTZ failed to set up a plan for: "
                    + describe(rank, dims, howmany_rank, howmany_dims, inplace, kind));
        }

        // Execute the plan on the given buffers, which must have the same
        // layout and placement (in-place or not) as specified at construction.
        // This may be called concurrently on the same plan.
        void execute(void* in, void* out) const
        {
            const auto status = aoclfftz_execute_io(handle.get(), in, out);
            if(status != AOCLFFTZ_SUCCESS)
                throw std::runtime_error(std::string("AOCL-FFTZ failed to execute a plan: ")
                                         + to_string(status));
        }
    };

    // Quick self-test of the AOCL-FFTZ library that is linked, for a defect
    // that makes its results unfit for use as a reference.  Returns an empty
    // string on success, and a description of the problem otherwise.
    //
    // AOCL-FFTZ 6.0.0 has a mistyped constant (0.50903696045256... instead of
    // 0.50903696045512...) in the double-precision variants of some of its
    // vectorized radix-15 real kernels.  On the CPUs that use them, the
    // relative error of double-precision real forward transforms is up to
    // about 1e-12 for lengths that are odd multiples of 15 (and for some even
    // multiples of 15), i.e. thousands of times more than the error of the
    // transforms that such a reference is meant to validate.  The self-test
    // compares transforms of such lengths with a directly evaluated DFT.
    inline std::string self_test()
    {
        // worst relative L2 error that is tolerated, which is tens of times
        // more than what an accurate library achieves for these lengths
        const double tolerance = 1e-14;
        const double two_pi    = 6.283185307179586476925286766559;

        for(const std::ptrdiff_t n : {45, 75, 105, 135, 225, 375, 675, 1125})
        {
            // deterministic input in [-0.5, 0.5)
            std::vector<double> in(n);
            unsigned long long  state = 0x9e3779b97f4a7c15ULL + static_cast<unsigned long long>(n);
            for(auto& x : in)
            {
                state = state * 6364136223846793005ULL + 1442695040888963407ULL;
                x     = static_cast<double>(state >> 11) / 9007199254740992.0 - 0.5;
            }
            const std::ptrdiff_t nout = n / 2 + 1;
            std::vector<double>  out(2 * nout);

            const iodim dim{n, 1, 1};
            try
            {
                plan<double>(1, &dim, 0, nullptr, in.data(), out.data(), transform::r2c)
                    .execute(in.data(), out.data());
            }
            catch(const std::exception& e)
            {
                return e.what();
            }

            // roots of unity exp(-2 pi i j / n)
            std::vector<long double> root_re(n);
            std::vector<long double> root_im(n);
            for(std::ptrdiff_t j = 0; j < n; ++j)
            {
                const double angle = two_pi * static_cast<double>(j) / static_cast<double>(n);
                root_re[j]         = std::cos(angle);
                root_im[j]         = -std::sin(angle);
            }
            long double diff2 = 0;
            long double norm2 = 0;
            for(std::ptrdiff_t k = 0; k < nout; ++k)
            {
                long double re = 0;
                long double im = 0;
                for(std::ptrdiff_t j = 0; j < n; ++j)
                {
                    const auto idx = (j * k) % n;
                    re += in[j] * root_re[idx];
                    im += in[j] * root_im[idx];
                }
                const long double diff_re = out[2 * k] - re;
                const long double diff_im = out[2 * k + 1] - im;
                diff2 += diff_re * diff_re + diff_im * diff_im;
                norm2 += re * re + im * im;
            }
            const double error = static_cast<double>(std::sqrt(diff2 / norm2));
            if(!(error <= tolerance))
            {
                char error_str[32];
                std::snprintf(error_str, sizeof(error_str), "%.1e", error);
                return "the double-precision real forward transform of length " + std::to_string(n)
                       + " has a relative error of " + error_str
                       + ". This matches a known defect of the radix-15 real kernels of "
                         "AOCL-FFTZ 6.0.0 (mistyped constant 0.50903696045256..., which must be "
                         "0.50903696045512...): this build of AOCL-FFTZ cannot be used as a "
                         "reference for double-precision real transforms.";
            }
        }
        return {};
    }
}

#ifdef REFERENCE_FFT_AOCL_FFTZ

// Implementation of the clients' reference-FFT template layer with AOCL-FFTZ.
// This part must be included via fftw_transform.h, which declares the helpers
// that are common to all backends.

#ifdef FFTW_ESTIMATE
#error "fftw3.h must not be included when AOCL-FFTZ is used as reference FFT"
#endif

// Stand-ins for the few FFTW names that the reference-FFT layer exposes to the
// clients.  AOCL-FFTZ has no notion of planning rigor or wisdom, so the planner
// flags are accepted and ignored.
using fftw_iodim64                      = fftz::iodim;
static constexpr unsigned FFTW_MEASURE  = 0U;
static constexpr unsigned FFTW_ESTIMATE = 1U << 6;

// NOTE: AOCL-FFTZ does not support half-precision: members of
// fftw_trait<rocfft_fp16> are made equivalent to the members of
// fftw_trait<float>.
template <typename Tfloat,
          std::enable_if_t<std::is_same<Tfloat, double>::value || std::is_same<Tfloat, float>::value
                               || std::is_same<Tfloat, rocfft_fp16>::value,
                           bool>
          = true>
struct fftw_trait
{
    using real_t    = std::conditional_t<std::is_same<Tfloat, double>::value, double, float>;
    using complex_t = real_t[2];
    // Plans of different precisions are different types, as the clients rely
    // on that to tell them apart.
    using plan_wrapper_t = std::unique_ptr<fftz::plan<real_t>>;

    static plan_wrapper_t make_wrapper(fftz::plan<real_t>* raw_plan_ptr)
    {
        return plan_wrapper_t{raw_plan_ptr};
    }
};
// External alias templates to avoid verbose syntax thereafter
template <typename T>
using fftw_plan_wrapper_t = typename fftw_trait<T>::plan_wrapper_t;
template <typename T>
using fftw_complex_t = typename fftw_trait<T>::complex_t;
template <typename T>
using fftw_real_t = typename fftw_trait<T>::real_t;

// Name (and version) of the reference FFT library
inline std::string reference_fft_name()
{
    return aoclfftz_version();
}

// Let the reference FFT library use up to the given number of threads.
//
// AOCL-FFTZ is deliberately kept single-threaded, whatever the number of
// threads that is granted: with more than one thread, AOCL-FFTZ 6.0.0 returns
// wrong results for some batched multi-dimensional real transforms (e.g.
// double-precision real forward 3x128, batch of 4, out-of-place).  A reference
// must be correct before it is fast.
inline void reference_fft_init_threads(int /* num_threads */)
{
    fftz::set_plan_num_threads(1);
}

// Check that the reference FFT library is fit for use.  Returns an empty
// string if it is, and a description of the problem otherwise.
inline std::string reference_fft_self_test()
{
    return fftz::self_test();
}

// Release whatever the reference FFT library caches across plans: nothing in
// the case of AOCL-FFTZ, as all resources are owned by the plans themselves.
template <typename Tfloat>
inline void reference_fft_cleanup()
{
}

// c2c planner:
template <typename Tfloat>
inline fftw_plan_wrapper_t<Tfloat> fftw_plan_guru64_dft(int                     rank,
                                                        const fftw_iodim64*     dims,
                                                        int                     howmany_rank,
                                                        const fftw_iodim64*     howmany_dims,
                                                        fftw_complex_t<Tfloat>* in,
                                                        fftw_complex_t<Tfloat>* out,
                                                        int                     sign,
                                                        unsigned /* flags */)
{
    // sign of the exponent, as for FFTW: -1 is a forward transform
    return std::make_unique<fftz::plan<fftw_real_t<Tfloat>>>(
        rank,
        dims,
        howmany_rank,
        howmany_dims,
        in,
        out,
        sign < 0 ? fftz::transform::c2c_forward : fftz::transform::c2c_backward);
}

// r2c planner:
template <typename Tfloat>
inline fftw_plan_wrapper_t<Tfloat> fftw_plan_guru64_r2c(int                     rank,
                                                        const fftw_iodim64*     dims,
                                                        int                     howmany_rank,
                                                        const fftw_iodim64*     howmany_dims,
                                                        Tfloat*                 in,
                                                        fftw_complex_t<Tfloat>* out,
                                                        unsigned /* flags */)
{
    return std::make_unique<fftz::plan<fftw_real_t<Tfloat>>>(
        rank, dims, howmany_rank, howmany_dims, in, out, fftz::transform::r2c);
}

// c2r planner:
template <typename Tfloat>
inline fftw_plan_wrapper_t<Tfloat> fftw_plan_guru64_c2r(int                     rank,
                                                        const fftw_iodim64*     dims,
                                                        int                     howmany_rank,
                                                        const fftw_iodim64*     howmany_dims,
                                                        fftw_complex_t<Tfloat>* in,
                                                        Tfloat*                 out,
                                                        unsigned /* flags */)
{
    return std::make_unique<fftz::plan<fftw_real_t<Tfloat>>>(
        rank, dims, howmany_rank, howmany_dims, in, out, fftz::transform::c2r);
}

// Executor that is common to all kinds of transforms: the kind was set at
// planning time.
template <typename Tfloat>
inline void fftz_plan_execute(const fftw_plan_wrapper_t<Tfloat>& plan,
                              std::vector<hostbuf>&              in,
                              std::vector<hostbuf>&              out)
{
    if(!plan)
        throw std::logic_error("Attempt to execute an AOCL-FFTZ plan that was not created");

    if constexpr(std::is_same<Tfloat, rocfft_fp16>::value)
    {
        // since AOCL-FFTZ does not natively support half precision, convert
        // input to single, execute, then convert output back to half
        auto in_single = half_to_single_copy(in.front());
        plan->execute(in_single.data(), out.front().data());
        single_to_half_inplace(out.front());
    }
    else
    {
        plan->execute(in.front().data(), out.front().data());
    }
}

template <typename Tfloat>
inline void fftw_plan_execute_c2c(const fftw_plan_wrapper_t<Tfloat>& plan,
                                  std::vector<hostbuf>&              in,
                                  std::vector<hostbuf>&              out)
{
    fftz_plan_execute<Tfloat>(plan, in, out);
}

template <typename Tfloat>
inline void fftw_plan_execute_r2c(const fftw_plan_wrapper_t<Tfloat>& plan,
                                  std::vector<hostbuf>&              in,
                                  std::vector<hostbuf>&              out)
{
    fftz_plan_execute<Tfloat>(plan, in, out);
}

template <typename Tfloat>
inline void fftw_plan_execute_c2r(const fftw_plan_wrapper_t<Tfloat>& plan,
                                  std::vector<hostbuf>&              in,
                                  std::vector<hostbuf>&              out)
{
    fftz_plan_execute<Tfloat>(plan, in, out);
}

#endif // REFERENCE_FFT_AOCL_FFTZ

#endif
