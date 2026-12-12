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

/// @file
/// @brief Benchmark of the CPU reference FFT candidates of the accuracy tests.
///
/// rocfft-test compares the results of rocFFT with those of a CPU reference
/// FFT library: FFTW (default) or AOCL-FFTZ.  This stand-alone program (no GPU
/// and no rocFFT needed) runs the same transforms with both libraries, laid
/// out and planned the way rocfft-test plans its reference transforms
/// (out-of-place, contiguous, batch of 1, guru64-style plans; FFTW_ESTIMATE
/// unless requested otherwise), and reports for each transform:
///
///  - the time to create the plan,
///  - the median and minimum execution times,
///  - the relative L2 difference between the outputs of the two libraries,
///  - whether AOCL-FFTZ left its input untouched (which rocfft-test relies on
///    for complex and real-forward transforms).
///
/// Run with --help for the options.

#include <fftw3.h>

// fftz::plan, i.e. the wrapper of AOCL-FFTZ that rocfft-test uses.
#include "../../shared/fftz_transform.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#ifndef _WIN32
#include <sys/mman.h>
#endif

namespace
{
    enum class kind_t
    {
        c2c,
        r2c,
        c2r,
    };

    const char* to_string(kind_t kind)
    {
        switch(kind)
        {
        case kind_t::c2c:
            return "c2c";
        case kind_t::r2c:
            return "r2c";
        case kind_t::c2r:
            return "c2r";
        }
        return "";
    }

    // Host buffer allocated like rocfft-test's (hostbuf.h): aligned to 64
    // bytes, or to 2 MiB with transparent hugepages requested if large.
    class buffer
    {
        void*  ptr   = nullptr;
        size_t bytes = 0;

    public:
        explicit buffer(size_t size_bytes)
            : bytes(size_bytes)
        {
            size_t size = std::max<size_t>(size_bytes, 64);
#ifdef _WIN32
            ptr = _aligned_malloc(size, 64);
#else
            const size_t TWO_MiB = 2 * 1024 * 1024;
            if(size >= TWO_MiB)
            {
                size = (size + TWO_MiB - 1) / TWO_MiB * TWO_MiB;
                ptr  = aligned_alloc(TWO_MiB, size);
                if(ptr)
                    madvise(ptr, size, MADV_HUGEPAGE);
            }
            else
            {
                size = (size + 63) / 64 * 64;
                ptr  = aligned_alloc(64, size);
            }
#endif
            if(!ptr)
                throw std::bad_alloc();
            // touch every page
            std::memset(ptr, 0, size);
        }
        ~buffer()
        {
#ifdef _WIN32
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
        }
        buffer(const buffer&)            = delete;
        buffer& operator=(const buffer&) = delete;

        void* data() const
        {
            return ptr;
        }
        size_t size() const
        {
            return bytes;
        }
    };

    // Minimal precision-generic access to FFTW
    template <typename T>
    struct fftw_api;

    template <>
    struct fftw_api<double>
    {
        using plan_t    = fftw_plan;
        using complex_t = fftw_complex;
        static plan_t plan(kind_t              kind,
                           int                 rank,
                           const fftw_iodim64* dims,
                           const fftw_iodim64* howmany,
                           void*               in,
                           void*               out,
                           unsigned            flags)
        {
            switch(kind)
            {
            case kind_t::c2c:
                return fftw_plan_guru64_dft(rank,
                                            dims,
                                            1,
                                            howmany,
                                            static_cast<complex_t*>(in),
                                            static_cast<complex_t*>(out),
                                            FFTW_FORWARD,
                                            flags);
            case kind_t::r2c:
                return fftw_plan_guru64_dft_r2c(rank,
                                                dims,
                                                1,
                                                howmany,
                                                static_cast<double*>(in),
                                                static_cast<complex_t*>(out),
                                                flags);
            case kind_t::c2r:
                return fftw_plan_guru64_dft_c2r(rank,
                                                dims,
                                                1,
                                                howmany,
                                                static_cast<complex_t*>(in),
                                                static_cast<double*>(out),
                                                flags);
            }
            return nullptr;
        }
        static void execute(kind_t kind, plan_t p, void* in, void* out)
        {
            switch(kind)
            {
            case kind_t::c2c:
                fftw_execute_dft(p, static_cast<complex_t*>(in), static_cast<complex_t*>(out));
                break;
            case kind_t::r2c:
                fftw_execute_dft_r2c(p, static_cast<double*>(in), static_cast<complex_t*>(out));
                break;
            case kind_t::c2r:
                fftw_execute_dft_c2r(p, static_cast<complex_t*>(in), static_cast<double*>(out));
                break;
            }
        }
        static void destroy(plan_t p)
        {
            fftw_destroy_plan(p);
        }
        static void init_threads()
        {
            fftw_init_threads();
        }
        static void plan_with_nthreads(int n)
        {
            fftw_plan_with_nthreads(n);
        }
        static void cleanup()
        {
            fftw_cleanup();
        }
    };

    template <>
    struct fftw_api<float>
    {
        using plan_t    = fftwf_plan;
        using complex_t = fftwf_complex;
        static plan_t plan(kind_t              kind,
                           int                 rank,
                           const fftw_iodim64* dims,
                           const fftw_iodim64* howmany,
                           void*               in,
                           void*               out,
                           unsigned            flags)
        {
            switch(kind)
            {
            case kind_t::c2c:
                return fftwf_plan_guru64_dft(rank,
                                             dims,
                                             1,
                                             howmany,
                                             static_cast<complex_t*>(in),
                                             static_cast<complex_t*>(out),
                                             FFTW_FORWARD,
                                             flags);
            case kind_t::r2c:
                return fftwf_plan_guru64_dft_r2c(rank,
                                                 dims,
                                                 1,
                                                 howmany,
                                                 static_cast<float*>(in),
                                                 static_cast<complex_t*>(out),
                                                 flags);
            case kind_t::c2r:
                return fftwf_plan_guru64_dft_c2r(rank,
                                                 dims,
                                                 1,
                                                 howmany,
                                                 static_cast<complex_t*>(in),
                                                 static_cast<float*>(out),
                                                 flags);
            }
            return nullptr;
        }
        static void execute(kind_t kind, plan_t p, void* in, void* out)
        {
            switch(kind)
            {
            case kind_t::c2c:
                fftwf_execute_dft(p, static_cast<complex_t*>(in), static_cast<complex_t*>(out));
                break;
            case kind_t::r2c:
                fftwf_execute_dft_r2c(p, static_cast<float*>(in), static_cast<complex_t*>(out));
                break;
            case kind_t::c2r:
                fftwf_execute_dft_c2r(p, static_cast<complex_t*>(in), static_cast<float*>(out));
                break;
            }
        }
        static void destroy(plan_t p)
        {
            fftwf_destroy_plan(p);
        }
        static void init_threads()
        {
            fftwf_init_threads();
        }
        static void plan_with_nthreads(int n)
        {
            fftwf_plan_with_nthreads(n);
        }
        static void cleanup()
        {
            fftwf_cleanup();
        }
    };

    struct options_t
    {
        std::vector<int>         ranks      = {1, 2, 3};
        std::vector<int>         threads    = {1};
        std::vector<std::string> precisions = {"single", "double"};
        std::vector<std::string> kinds      = {"c2c", "r2c", "c2r"};
        // user-specified lengths, replacing the built-in ones
        std::vector<std::vector<size_t>> lengths;
        double                           min_time  = 0.5;
        size_t                           min_reps  = 5;
        size_t                           max_reps  = 100000;
        size_t                           rounds    = 3;
        double                           max_gib   = 2.5;
        bool                             measure   = false;
        bool                             like_test = false;
        std::string                      csv;
    };

    struct result_t
    {
        std::vector<size_t> length;
        kind_t              kind;
        std::string         precision;
        int                 threads;
        std::string         size_class;
        double              fftw_plan_s          = 0;
        double              fftz_plan_s          = 0;
        double              fftw_median_s        = 0;
        double              fftw_min_s           = 0;
        double              fftz_median_s        = 0;
        double              fftz_min_s           = 0;
        size_t              fftw_reps            = 0;
        size_t              fftz_reps            = 0;
        double              rel_l2_diff          = 0;
        bool                fftz_input_preserved = true;
    };

    using steady_clock = std::chrono::steady_clock;

    double seconds_since(steady_clock::time_point start)
    {
        return std::chrono::duration<double>(steady_clock::now() - start).count();
    }

    double median(std::vector<double> v)
    {
        std::sort(v.begin(), v.end());
        const size_t n = v.size();
        return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    }

    size_t max_prime_factor(size_t n)
    {
        size_t largest = 1;
        for(size_t p = 2; p * p <= n; ++p)
        {
            while(n % p == 0)
            {
                largest = p;
                n /= p;
            }
        }
        return n > 1 ? n : largest;
    }

    // Class of a problem, based on the largest prime factor of its lengths:
    // those govern which algorithms the libraries can use.
    std::string size_class(const std::vector<size_t>& length)
    {
        size_t largest = 1;
        for(auto n : length)
            largest = std::max(largest, max_prime_factor(n));
        if(largest <= 2)
            return "pow2";
        if(largest <= 7)
            return "smooth7";
        if(largest <= 13)
            return "smooth13";
        return "prime";
    }

    std::string dims_to_string(const std::vector<size_t>& length)
    {
        std::string s;
        for(size_t i = 0; i < length.size(); ++i)
            s += (i ? "x" : "") + std::to_string(length[i]);
        return s;
    }

    template <typename T>
    void fill_random(void* data, size_t count, unsigned seed)
    {
        std::mt19937                      gen(seed);
        std::uniform_real_distribution<T> dist(T(-1), T(1));
        auto*                             p = static_cast<T*>(data);
        for(size_t i = 0; i < count; ++i)
            p[i] = dist(gen);
    }

    // relative L2 norm of the difference between two arrays of reals
    template <typename T>
    double rel_l2_diff(const void* a, const void* ref, size_t count)
    {
        const auto* pa   = static_cast<const T*>(a);
        const auto* pref = static_cast<const T*>(ref);
        long double diff = 0, norm = 0;
        for(size_t i = 0; i < count; ++i)
        {
            const long double d = static_cast<long double>(pa[i]) - pref[i];
            diff += d * d;
            norm += static_cast<long double>(pref[i]) * pref[i];
        }
        return norm > 0 ? static_cast<double>(std::sqrt(diff / norm))
                        : static_cast<double>(std::sqrt(diff));
    }

    // Repeatedly restore the input (untimed) and run exec (timed), for about
    // the given time.
    void time_executions(const std::function<void()>& restore_input,
                         const std::function<void()>& exec,
                         double                       min_time,
                         size_t                       min_reps,
                         size_t                       max_reps,
                         std::vector<double>&         samples)
    {
        double total = 0;
        size_t reps  = 0;
        while(reps < max_reps && (reps < min_reps || total < min_time))
        {
            restore_input();
            const auto start = steady_clock::now();
            exec();
            const double t = seconds_since(start);
            samples.push_back(t);
            total += t;
            ++reps;
        }
    }

    template <typename T>
    result_t
        run_case(const std::vector<size_t>& length, kind_t kind, int threads, const options_t& opts)
    {
        using fftw = fftw_api<T>;

        result_t res;
        res.length     = length;
        res.kind       = kind;
        res.precision  = sizeof(T) == sizeof(double) ? "double" : "single";
        res.threads    = threads;
        res.size_class = size_class(length);

        const int rank = static_cast<int>(length.size());

        // Lengths of the real and of the hermitian (half-complex) arrays
        std::vector<size_t> hlength = length;
        hlength.back()              = length.back() / 2 + 1;
        size_t n_total = 1, n_herm = 1;
        for(int i = 0; i < rank; ++i)
        {
            n_total *= length[i];
            n_herm *= hlength[i];
        }

        // Number of real values in input and output arrays, and their
        // (row-major, contiguous) shapes in units of elements.
        const auto&  ilength   = kind == kind_t::c2r ? hlength : length;
        const auto&  olength   = kind == kind_t::r2c ? hlength : length;
        const size_t in_elems  = kind == kind_t::c2r ? n_herm : n_total;
        const size_t out_elems = kind == kind_t::r2c ? n_herm : n_total;
        const size_t in_reals  = in_elems * (kind == kind_t::r2c ? 1 : 2);
        const size_t out_reals = out_elems * (kind == kind_t::c2r ? 1 : 2);

        std::vector<fftw_iodim64> dims(rank);
        std::vector<fftz::iodim>  zdims(rank);
        std::ptrdiff_t            is = 1, os = 1;
        for(int i = rank - 1; i >= 0; --i)
        {
            dims[i].n  = static_cast<std::ptrdiff_t>(length[i]);
            dims[i].is = is;
            dims[i].os = os;
            zdims[i]   = {dims[i].n, dims[i].is, dims[i].os};
            is *= static_cast<std::ptrdiff_t>(ilength[i]);
            os *= static_cast<std::ptrdiff_t>(olength[i]);
        }
        // batch of 1, as distance between batches
        const fftw_iodim64 howmany{1, is, os};
        const fftz::iodim  zhowmany{1, is, os};

        buffer pristine(in_reals * sizeof(T));
        buffer in(in_reals * sizeof(T));
        buffer out_fftw(out_reals * sizeof(T));
        buffer out_fftz(out_reals * sizeof(T));

        const unsigned flags = opts.measure ? FFTW_MEASURE : FFTW_ESTIMATE;

        if(!opts.like_test)
            fftw::plan_with_nthreads(threads);
        fftz::set_plan_num_threads(threads);

        // Input data: random for c2c and r2c.  For c2r, the forward transform
        // of random real data, so that the input has the symmetries of the
        // transform of a real signal.
        if(kind == kind_t::c2r)
        {
            buffer real(n_total * sizeof(T));
            fill_random<T>(real.data(), n_total, 42);
            std::vector<fftw_iodim64> rdims(rank);
            std::ptrdiff_t            ris = 1, ros = 1;
            for(int i = rank - 1; i >= 0; --i)
            {
                rdims[i] = {static_cast<std::ptrdiff_t>(length[i]), ris, ros};
                ris *= static_cast<std::ptrdiff_t>(length[i]);
                ros *= static_cast<std::ptrdiff_t>(hlength[i]);
            }
            const fftw_iodim64 rhowmany{1, ris, ros};
            auto               p = fftw::plan(kind_t::r2c,
                                rank,
                                rdims.data(),
                                &rhowmany,
                                real.data(),
                                pristine.data(),
                                FFTW_ESTIMATE);
            if(!p)
                throw std::runtime_error("FFTW failed to plan the input generation");
            fftw::execute(kind_t::r2c, p, real.data(), pristine.data());
            fftw::destroy(p);
        }
        else
        {
            fill_random<T>(pristine.data(), in_reals, 42);
        }

        auto restore_input = [&]() { std::memcpy(in.data(), pristine.data(), in.size()); };

        // Plans.  NB: FFTW_MEASURE overwrites the arrays while planning.
        auto start = steady_clock::now();
        auto fftw_plan
            = fftw::plan(kind, rank, dims.data(), &howmany, in.data(), out_fftw.data(), flags);
        res.fftw_plan_s = seconds_since(start);
        if(!fftw_plan)
            throw std::runtime_error("FFTW failed to create a plan");

        start = steady_clock::now();
        const fftz::plan<T> fftz_plan(rank,
                                      zdims.data(),
                                      1,
                                      &zhowmany,
                                      in.data(),
                                      out_fftz.data(),
                                      kind == kind_t::c2c   ? fftz::transform::c2c_forward
                                      : kind == kind_t::r2c ? fftz::transform::r2c
                                                            : fftz::transform::c2r);
        res.fftz_plan_s = seconds_since(start);

        auto exec_fftw = [&]() { fftw::execute(kind, fftw_plan, in.data(), out_fftw.data()); };
        auto exec_fftz = [&]() { fftz_plan.execute(in.data(), out_fftz.data()); };

        // Warm-up, which also provides the outputs to compare.
        restore_input();
        exec_fftw();
        restore_input();
        exec_fftz();
        res.fftz_input_preserved = std::memcmp(in.data(), pristine.data(), in.size()) == 0;
        res.rel_l2_diff          = rel_l2_diff<T>(out_fftz.data(), out_fftw.data(), out_reals);

        // Timing: alternate between the libraries to average out drifts.
        std::vector<double> fftw_samples, fftz_samples;
        const double        round_time = opts.min_time / static_cast<double>(opts.rounds);
        const size_t        round_reps
            = std::max<size_t>(1, (opts.min_reps + opts.rounds - 1) / opts.rounds);
        for(size_t round = 0; round < opts.rounds; ++round)
        {
            time_executions(
                restore_input, exec_fftw, round_time, round_reps, opts.max_reps, fftw_samples);
            time_executions(
                restore_input, exec_fftz, round_time, round_reps, opts.max_reps, fftz_samples);
        }

        fftw::destroy(fftw_plan);
        if(opts.like_test)
        {
            // rocfft-test asks FFTW to fully clean up after every reference
            // transform, and only sets the number of threads at start-up.
            fftw::cleanup();
        }

        res.fftw_reps     = fftw_samples.size();
        res.fftz_reps     = fftz_samples.size();
        res.fftw_median_s = median(fftw_samples);
        res.fftz_median_s = median(fftz_samples);
        res.fftw_min_s    = *std::min_element(fftw_samples.begin(), fftw_samples.end());
        res.fftz_min_s    = *std::min_element(fftz_samples.begin(), fftz_samples.end());
        return res;
    }

    std::vector<std::vector<size_t>> default_lengths(int rank)
    {
        switch(rank)
        {
        case 1:
            return {
                // powers of 2
                {256},
                {4096},
                {65536},
                {1048576},
                {16777216},
                // powers of 3 and 5, and products of small primes
                {1000},
                {59049},
                {1000000},
                {9765625},
                {30030},
                {960960},
                // primes
                {1021},
                {65537},
                {99991},
                {1048573},
            };
        case 2:
            return {
                {64, 64},
                {256, 256},
                {1024, 1024},
                {4096, 4096},
                {100, 100},
                {1000, 1000},
                {243, 243},
                {1080, 1920},
                {210, 330},
                {127, 127},
                {1021, 1021},
            };
        case 3:
            return {
                {32, 32, 32},
                {64, 64, 64},
                {128, 128, 128},
                {256, 256, 256},
                {512, 512, 512},
                {100, 100, 100},
                {200, 200, 200},
                {81, 81, 81},
                {60, 72, 80},
                {42, 66, 78},
                {31, 31, 31},
                {127, 127, 127},
            };
        }
        return {};
    }

    std::vector<std::string> split(const std::string& s, char sep)
    {
        std::vector<std::string> out;
        std::stringstream        ss(s);
        for(std::string item; std::getline(ss, item, sep);)
            if(!item.empty())
                out.push_back(item);
        return out;
    }

    void print_help(const char* argv0)
    {
        std::cout
            << "Usage: " << argv0 << " [options]\n"
            << "Benchmark FFTW against AOCL-FFTZ on the transforms that rocfft-test computes\n"
            << "on the CPU as reference results.\n\n"
            << "  --ranks <list>      dimensions to run, e.g. 1,2,3 (default: 1,2,3)\n"
            << "  --lengths <list>    lengths to run instead of the built-in ones, e.g.\n"
            << "                      4096,128x128,64x64x64 (their ranks must be in --ranks)\n"
            << "  --threads <list>    numbers of threads to run with, e.g. 1,16 (default: 1)\n"
            << "  --precision <list>  single,double (default: both)\n"
            << "  --kinds <list>      c2c,r2c,c2r (default: all)\n"
            << "  --min-time <s>      minimum execution time measured per library and\n"
            << "                      transform (default: 0.5)\n"
            << "  --min-reps <n>      minimum number of executions (default: 5)\n"
            << "  --max-gib <GiB>     skip transforms whose largest array exceeds this size\n"
            << "                      (default: 2.5)\n"
            << "  --measure           plan FFTW with FFTW_MEASURE instead of FFTW_ESTIMATE\n"
            << "  --like-rocfft-test  drive FFTW threading the way rocfft-test does: set the\n"
            << "                      number of threads once at start-up (first value of\n"
            << "                      --threads), and call fftw_cleanup() after each transform\n"
            << "  --csv <file>        also write the results to a CSV file\n"
            << "  --help              print this help\n";
    }

    options_t parse_options(int argc, char** argv)
    {
        options_t opts;
        auto      next = [&](int& i) -> std::string {
            if(i + 1 >= argc)
                throw std::runtime_error(std::string("Missing value for ") + argv[i]);
            return argv[++i];
        };
        for(int i = 1; i < argc; ++i)
        {
            const std::string arg = argv[i];
            if(arg == "--help" || arg == "-h")
            {
                print_help(argv[0]);
                std::exit(EXIT_SUCCESS);
            }
            else if(arg == "--ranks")
            {
                opts.ranks.clear();
                for(const auto& s : split(next(i), ','))
                    opts.ranks.push_back(std::stoi(s));
            }
            else if(arg == "--lengths")
            {
                for(const auto& s : split(next(i), ','))
                {
                    std::vector<size_t> length;
                    for(const auto& n : split(s, 'x'))
                        length.push_back(std::stoull(n));
                    opts.lengths.push_back(length);
                }
            }
            else if(arg == "--threads")
            {
                opts.threads.clear();
                for(const auto& s : split(next(i), ','))
                    opts.threads.push_back(std::max(1, std::stoi(s)));
            }
            else if(arg == "--precision")
                opts.precisions = split(next(i), ',');
            else if(arg == "--kinds")
                opts.kinds = split(next(i), ',');
            else if(arg == "--min-time")
                opts.min_time = std::stod(next(i));
            else if(arg == "--min-reps")
                opts.min_reps = std::stoull(next(i));
            else if(arg == "--max-gib")
                opts.max_gib = std::stod(next(i));
            else if(arg == "--measure")
                opts.measure = true;
            else if(arg == "--like-rocfft-test")
                opts.like_test = true;
            else if(arg == "--csv")
                opts.csv = next(i);
            else
                throw std::runtime_error("Unknown option: " + arg);
        }
        if(opts.ranks.empty() || opts.threads.empty())
            throw std::runtime_error("--ranks and --threads need at least one value");
        return opts;
    }

    double geomean(const std::vector<double>& v)
    {
        double sum = 0;
        for(auto x : v)
            sum += std::log(x);
        return std::exp(sum / static_cast<double>(v.size()));
    }
}

int main(int argc, char** argv)
{
    options_t opts;
    try
    {
        opts = parse_options(argc, argv);
    }
    catch(const std::exception& e)
    {
        std::cerr << e.what() << "\n";
        print_help(argv[0]);
        return EXIT_FAILURE;
    }

    std::cout << "FFTW:      " << fftw_version << "\n";
    std::cout << "AOCL-FFTZ: " << aoclfftz_version() << "\n";
    {
        // the benchmark goes on in case of failure: the rel_diff column shows
        // which transforms are affected
        const auto issue = fftz::self_test();
        std::cout << "AOCL-FFTZ self-test: " << (issue.empty() ? "passed" : "FAILED: " + issue)
                  << "\n";
    }
    std::cout << "FFTW planning rigor: " << (opts.measure ? "FFTW_MEASURE" : "FFTW_ESTIMATE")
              << "\n";
    std::cout << "Hardware threads: " << std::thread::hardware_concurrency() << "\n";

    if(!fftw_init_threads() || !fftwf_init_threads())
    {
        std::cerr << "Failed to initialize FFTW threads\n";
        return EXIT_FAILURE;
    }
    if(opts.like_test)
    {
        std::cout << "FFTW threading as in rocfft-test: " << opts.threads.front()
                  << " thread(s) requested once at start-up, fftw_cleanup() after each transform\n";
        fftw_plan_with_nthreads(opts.threads.front());
        fftwf_plan_with_nthreads(opts.threads.front());
    }

    std::vector<kind_t> kinds;
    for(const auto& k : opts.kinds)
    {
        if(k == "c2c")
            kinds.push_back(kind_t::c2c);
        else if(k == "r2c")
            kinds.push_back(kind_t::r2c);
        else if(k == "c2r")
            kinds.push_back(kind_t::c2r);
        else
        {
            std::cerr << "Unknown kind: " << k << "\n";
            return EXIT_FAILURE;
        }
    }

    std::vector<result_t> results;
    std::printf("\n%-4s %-14s %-4s %-6s %7s %-8s %12s %12s %8s %10s %10s %9s %s\n",
                "rank",
                "length",
                "kind",
                "prec",
                "threads",
                "class",
                "fftw_ms",
                "fftz_ms",
                "speedup",
                "fftw_plan",
                "fftz_plan",
                "rel_diff",
                "fftz_input");

    bool failed = false;
    for(int rank : opts.ranks)
    {
        std::vector<std::vector<size_t>> lengths;
        if(opts.lengths.empty())
            lengths = default_lengths(rank);
        else
            for(const auto& l : opts.lengths)
                if(static_cast<int>(l.size()) == rank)
                    lengths.push_back(l);

        for(const auto& length : lengths)
        {
            size_t n_total = 1;
            for(auto n : length)
                n_total *= n;
            for(const auto& precision : opts.precisions)
            {
                const bool   is_double = precision == "double";
                const double gib       = static_cast<double>(n_total) * 2 * (is_double ? 8 : 4)
                                   / (1024.0 * 1024.0 * 1024.0);
                if(gib > opts.max_gib)
                    continue;
                for(auto kind : kinds)
                {
                    for(int threads : opts.threads)
                    {
                        try
                        {
                            const auto r = is_double ? run_case<double>(length, kind, threads, opts)
                                                     : run_case<float>(length, kind, threads, opts);
                            results.push_back(r);
                            std::printf(
                                "%-4d %-14s %-4s %-6s %7d %-8s %12.5f %12.5f %8.2f %10.5f %10.5f "
                                "%9.2e %s\n",
                                rank,
                                dims_to_string(length).c_str(),
                                to_string(kind),
                                r.precision.c_str(),
                                threads,
                                r.size_class.c_str(),
                                r.fftw_median_s * 1e3,
                                r.fftz_median_s * 1e3,
                                r.fftw_median_s / r.fftz_median_s,
                                r.fftw_plan_s * 1e3,
                                r.fftz_plan_s * 1e3,
                                r.rel_l2_diff,
                                r.fftz_input_preserved ? "preserved" : "MODIFIED");
                            std::fflush(stdout);
                        }
                        catch(const std::exception& e)
                        {
                            failed = true;
                            std::printf("%-4d %-14s %-4s %-6s %7d FAILED: %s\n",
                                        rank,
                                        dims_to_string(length).c_str(),
                                        to_string(kind),
                                        precision.c_str(),
                                        threads,
                                        e.what());
                            std::fflush(stdout);
                        }
                    }
                }
            }
        }
    }

    // Summary: geometric mean of the speedup of AOCL-FFTZ over FFTW (ratio of
    // median execution times; > 1 means that AOCL-FFTZ is faster).
    std::printf(
        "\nGeometric mean of the speedup of AOCL-FFTZ over FFTW (median execution time):\n");
    std::printf("%-4s %7s %-8s %6s %8s %8s %8s\n",
                "rank",
                "threads",
                "class",
                "cases",
                "geomean",
                "min",
                "max");
    std::map<std::tuple<int, int, std::string>, std::vector<double>> groups;
    for(const auto& r : results)
    {
        const double speedup = r.fftw_median_s / r.fftz_median_s;
        groups[{static_cast<int>(r.length.size()), r.threads, r.size_class}].push_back(speedup);
        groups[{static_cast<int>(r.length.size()), r.threads, "all"}].push_back(speedup);
    }
    for(const auto& [key, speedups] : groups)
    {
        std::printf("%-4d %7d %-8s %6zu %8.2f %8.2f %8.2f\n",
                    std::get<0>(key),
                    std::get<1>(key),
                    std::get<2>(key).c_str(),
                    speedups.size(),
                    geomean(speedups),
                    *std::min_element(speedups.begin(), speedups.end()),
                    *std::max_element(speedups.begin(), speedups.end()));
    }

    if(!opts.csv.empty())
    {
        std::ofstream csv(opts.csv);
        csv << "rank,length,kind,precision,threads,size_class,fftw_rigor,"
               "fftw_plan_s,fftz_plan_s,fftw_median_s,fftw_min_s,fftw_reps,"
               "fftz_median_s,fftz_min_s,fftz_reps,speedup_median,rel_l2_diff,"
               "fftz_input_preserved\n";
        csv.precision(9);
        for(const auto& r : results)
        {
            csv << r.length.size() << "," << dims_to_string(r.length) << "," << to_string(r.kind)
                << "," << r.precision << "," << r.threads << "," << r.size_class << ","
                << (opts.measure ? "measure" : "estimate") << "," << r.fftw_plan_s << ","
                << r.fftz_plan_s << "," << r.fftw_median_s << "," << r.fftw_min_s << ","
                << r.fftw_reps << "," << r.fftz_median_s << "," << r.fftz_min_s << ","
                << r.fftz_reps << "," << r.fftw_median_s / r.fftz_median_s << "," << r.rel_l2_diff
                << "," << (r.fftz_input_preserved ? 1 : 0) << "\n";
        }
        std::cout << "\nResults written to " << opts.csv << "\n";
    }

    return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
