/* ************************************************************************
 * Copyright (C) 2019-2026 Advanced Micro Devices, Inc. All rights reserved.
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
 * ************************************************************************/

// The implementation of the rocBLAS<->Tensile interface layer.

#include "rocblas.h"

/*****************************************************************************
 * This is the only file in rocBLAS which should #include Tensile headers    *
 * or reference Tensile identifiers. tensile_host.hpp defines the interface. *
 *****************************************************************************/

#ifdef BUILD_WITH_HIPBLASLT
#include "hipblaslt_host.hpp"
#endif

#include "logging.hpp"
#include "tensile_host.hpp"

#include "blas_ex/rocblas_gemm_ex.hpp"

#ifdef BUILD_WITH_TENSILE
#ifndef ROCBLAS_TENSILE_ARCH_SKIPLIST_C_LITERALS
#define ROCBLAS_TENSILE_ARCH_SKIPLIST_C_LITERALS
#endif
//#include <Tensile/AMDGPU.hpp>
#include <Tensile/Contractions.hpp>
#include <Tensile/EmbeddedLibrary.hpp>
#include <Tensile/MasterSolutionLibrary.hpp>
#include <Tensile/PlaceholderLibrary.hpp>
#include <Tensile/Tensile.hpp>
#include <Tensile/TensorDescriptor.hpp>
#include <Tensile/Utils.hpp>
#include <Tensile/hip/HipHardware.hpp>
#include <Tensile/hip/HipSolutionAdapter.hpp>
#include <Tensile/hip/HipUtils.hpp>
#endif
#include <atomic>
#include <complex>
#include <exception>
#include <future>
#include <iomanip>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#ifdef WIN32
#include <windows.h>

#include <fileapi.h>
#include <io.h>
#include <libloaderapi.h>
#define ROCBLAS_LIB_PATH "C:/hipSDK/rocblas/bin"
#else
#include <glob.h>
#include <libgen.h>
#include <link.h>
#include <unistd.h>
#define ROCBLAS_LIB_PATH "/opt/rocm/lib"
#endif

// cppcheck-suppress preprocessorErrorDirective
#if __has_include(<filesystem>)
#include <filesystem>
namespace fs = std::filesystem;
// cppcheck-suppress preprocessorErrorDirective
#elif __has_include(<experimental/filesystem>)
#include <experimental/filesystem>
namespace fs = std::experimental::filesystem;
#else
#error no filesystem found
#endif

#ifdef BUILD_WITH_TENSILE
namespace
{
#ifndef WIN32
    std::string rocblas_so_path;

    int rocblas_dl_iterate_phdr_callback(struct dl_phdr_info* hdr_info, size_t size, void* data)
    {
        // uncomment to see all dependent .so files
        //fprintf(stderr, "rocblas so file: %s\n", hdr_info->dlpi_name);
        if(hdr_info->dlpi_name && strstr(hdr_info->dlpi_name, "rocblas."))
        {
            rocblas_so_path = hdr_info->dlpi_name;
        }
        return 0;
    }
#endif

    std::string rocblas_exepath()
    {
#ifdef WIN32
        std::vector<TCHAR> result(MAX_PATH + 1);
        // Ensure result is large enough to accommodate the path
        DWORD length = 0;
        for(;;)
        {
            length = GetModuleFileNameA(nullptr, result.data(), result.size());
            if(length < result.size() - 1)
            {
                result.resize(length + 1);
                break;
            }
            result.resize(result.size() * 2);
        }

        fs::path exepath(result.begin(), result.end());
        exepath = exepath.remove_filename();
        // Add trailing "/" to exepath if required
        exepath += exepath.empty() ? "" : "/";
        return exepath.string();
#else
        std::string pathstr;
        char*       path = realpath("/proc/self/exe", 0);
        if(path)
        {
            char* p = strrchr(path, '/');
            if(p)
            {
                p[1]    = 0;
                pathstr = path;
            }
            free(path);
        }
        return pathstr;
#endif
    }

    /******************************************************
     * Map a rocBLAS type to a corresponding Tensile type *
     ******************************************************/
    template <typename T>
    struct rocblas_to_tensile_type
    {
        using tensile_type = T;
    };

    template <>
    struct rocblas_to_tensile_type<rocblas_float_complex>
    {
        using tensile_type = std::complex<float>;
    };

    template <>
    struct rocblas_to_tensile_type<rocblas_double_complex>
    {
        using tensile_type = std::complex<double>;
    };

    template <>
    struct rocblas_to_tensile_type<rocblas_half>
    {
        using tensile_type = Tensile::Half;
    };

    template <>
    struct rocblas_to_tensile_type<rocblas_bfloat16>
    {
        using tensile_type = Tensile::BFloat16;
    };

    template <>
    struct rocblas_to_tensile_type<int8_t>
    {
        using tensile_type = int8_t;
    };

    /********************************************************************
     * Variable template to map a rocBLAS type into a Tensile::DataType *
     ********************************************************************/
    template <typename>
    constexpr auto tensile_datatype = nullptr;

    template <>
    constexpr auto tensile_datatype<int8_t> = Tensile::DataType::Int8;

    template <>
    constexpr auto tensile_datatype<int32_t> = Tensile::DataType::Int32;

    template <>
    constexpr auto tensile_datatype<rocblas_half> = Tensile::DataType::Half;

    template <>
    constexpr auto tensile_datatype<rocblas_bfloat16> = Tensile::DataType::BFloat16;

    template <>
    constexpr auto tensile_datatype<float> = Tensile::DataType::Float;

    template <>
    constexpr auto tensile_datatype<double> = Tensile::DataType::Double;

    template <>
    constexpr auto tensile_datatype<rocblas_float_complex> = Tensile::DataType::ComplexFloat;

    template <>
    constexpr auto tensile_datatype<rocblas_double_complex> = Tensile::DataType::ComplexDouble;

    // The workspace sizes for Tensile are rounded to multiples of HPA_GSU_WORKSPACE_SIZE_GRANULARITY
    // to reduce fragmentation in the Tensile Solution cache
    constexpr size_t HPA_GSU_WORKSPACE_SIZE_GRANULARITY = 256;

    Tensile::PerformanceMetric performanceMetricMap(rocblas_performance_metric metric)
    {
        switch(metric)
        {
        case rocblas_cu_efficiency_performance_metric:
            return Tensile::PerformanceMetric::CUEfficiency;
        case rocblas_device_efficiency_performance_metric:
        default:
            return Tensile::PerformanceMetric::DeviceEfficiency;
        }
    }

    Tensile::LazyLoadingInit getLazyLoadingArch(const std::string& deviceString)
    {
        if(deviceString.find("gfx803") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx803;
        }
        else if(deviceString.find("gfx900") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx900;
        }
        else if(deviceString.find("gfx90c") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx90c;
        }
        else if(deviceString.find("gfx906") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx906;
        }
        else if(deviceString.find("gfx908") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx908;
        }
        else if(deviceString.find("gfx90a") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx90a;
        }
        else if(deviceString.find("gfx942") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx942;
        }
        else if(deviceString.find("gfx950") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx950;
        }
        else if(deviceString.find("gfx1010") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx1010;
        }
        else if(deviceString.find("gfx1011") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx1011;
        }
        else if(deviceString.find("gfx1012") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx1012;
        }
        else if(deviceString.find("gfx1030") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx1030;
        }
        else if(deviceString.find("gfx1031") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx1031;
        }
        else if(deviceString.find("gfx1032") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx1032;
        }
        else if(deviceString.find("gfx1033") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx1033;
        }
        else if(deviceString.find("gfx1034") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx1034;
        }
        else if(deviceString.find("gfx1035") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx1035;
        }
        else if(deviceString.find("gfx1036") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx1036;
        }
        else if(deviceString.find("gfx1100") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx1100;
        }
        else if(deviceString.find("gfx1101") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx1101;
        }
        else if(deviceString.find("gfx1102") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx1102;
        }
        else if(deviceString.find("gfx1103") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx1103;
        }
        else if(deviceString.find("gfx1150") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx1150;
        }
        else if(deviceString.find("gfx1151") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx1151;
        }
        else if(deviceString.find("gfx1152") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx1152;
        }
        else if(deviceString.find("gfx1153") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx1153;
        }
        else if(deviceString.find("gfx1170") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx1170;
        }
        else if(deviceString.find("gfx1171") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx1171;
        }
        else if(deviceString.find("gfx1200") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx1200;
        }
        else if(deviceString.find("gfx1201") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx1201;
        }
        else if(deviceString.find("gfx1250") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx1250;
        }
        else if(deviceString.find("gfx1251") != std::string::npos)
        {
            return Tensile::LazyLoadingInit::gfx1251;
        }
        return Tensile::LazyLoadingInit::None;
    }

    /*************************************************************************
     * Class for converting alpha and beta between rocBLAS and Tensile types *
     * By default, alpha and beta are the same type as Tc compute_type       *
     *************************************************************************/
    template <typename Ti, typename To = Ti, typename Tc = To>
    struct AlphaBeta
    {
        using tensile_type = typename rocblas_to_tensile_type<Tc>::tensile_type;
        static void copy(tensile_type* dst, const Tc* src)
        {
            static_assert(sizeof(*src) == sizeof(*dst),
                          "Tensile and rocBLAS types are not the same size");
            static_assert(std::is_standard_layout<tensile_type>{} && std::is_standard_layout<Tc>{},
                          "Tensile or rocBLAS types are not standard layout types");
            memcpy(dst, src, sizeof(*dst));
        }
    };

    /****************************************************************
     * Construct a Tensile Problem from a RocblasContractionProblem *
     ****************************************************************/
    template <typename Ti, typename To, typename Tc>
    auto ConstructTensileProblem(const RocblasContractionProblem<Ti, To, Tc>& prob)
    {
        // Tensile DataTypes corresponding to rocBLAS data types
        static constexpr Tensile::DataType Tensile_Ti = tensile_datatype<Ti>;
        static constexpr Tensile::DataType Tensile_To = tensile_datatype<To>;
        static constexpr Tensile::DataType Tensile_Tc = tensile_datatype<Tc>;

        // Tensor descriptors for a, b
        Tensile::TensorDescriptor a, b;

        // Tensor ops for matrices, like complex conjugate
        Tensile::TensorOps aops, bops, cops, dops;

        // Tensile Indices for contraction problem
        Tensile::ContractionProblem::FreeIndices  freeIndex(2);
        Tensile::ContractionProblem::BoundIndices boundIndex(1);
        Tensile::ContractionProblem::BatchIndices batchIndex{{2, 2, 2, 2}};

        // Set up GEMM indices
        freeIndex[0].isA = true;
        freeIndex[1].isA = false;
        freeIndex[0].c = freeIndex[0].d = 0;
        freeIndex[1].c = freeIndex[1].d = 1;

        // We set K=0 when alpha==0.
        // This makes alpha==0 a change in the problem, and not just a change in the inputs.
        // It optimizes all problems with alpha==0 into K=0 and alpha=(don't care)
        auto k = prob.k && *prob.alpha ? prob.k : 0;

        // clang-format off

        // If A is transposed, swap the free and bound dimensions and their ranks
        if(prob.trans_a != rocblas_operation_none)
        {
            a = {
                    Tensile_Ti,
                    {k, prob.m, prob.batch_count},
                    {prob.row_stride_a, prob.col_stride_a, prob.batch_stride_a},
                    prob.buffer_offset_a
                };
            freeIndex[0].i  = 1;
            boundIndex[0].a = 0;
        }
        else
        {
            a = {
                    Tensile_Ti,
                    {prob.m, k, prob.batch_count},
                    {prob.row_stride_a, prob.col_stride_a, prob.batch_stride_a},
                    prob.buffer_offset_a
                };
            freeIndex[0].i  = 0;
            boundIndex[0].a = 1;
        }

        // If A is complex and conjugated, add a ComplexConjugate op to aops
        if(rocblas_is_complex<Ti> && prob.trans_a == rocblas_operation_conjugate_transpose)
            aops.push_back(Tensile::TensorOp::Type::ComplexConjugate);

        // If B is transposed, swap the free and bound dimensions and their ranks
        if(prob.trans_b != rocblas_operation_none)
        {
            b = {
                    Tensile_Ti,
                    {prob.n, k, prob.batch_count},
                    {prob.row_stride_b, prob.col_stride_b, prob.batch_stride_b},
                    prob.buffer_offset_b
                };
            freeIndex[1].i  = 0;
            boundIndex[0].b = 1;
        }
        else
        {
            b = {
                    Tensile_Ti,
                    {k, prob.n, prob.batch_count},
                    {prob.row_stride_b, prob.col_stride_b, prob.batch_stride_b},
                    prob.buffer_offset_b
                };
            freeIndex[1].i  = 1;
            boundIndex[0].b = 0;
        }

        // clang-format on

        // If B is complex and conjugated, add a ComplexConjugate op to bops
        if(rocblas_is_complex<Ti> && prob.trans_b == rocblas_operation_conjugate_transpose)
            bops.push_back(Tensile::TensorOp::Type::ComplexConjugate);

        // Descriptor for input matrix C
        Tensile::TensorDescriptor c{Tensile_To,
                                    {prob.m, prob.n, prob.batch_count},
                                    {prob.row_stride_c, prob.col_stride_c, prob.batch_stride_c},
                                    prob.buffer_offset_c};

        // Descriptor for output matrix D
        Tensile::TensorDescriptor d{Tensile_To,
                                    {prob.m, prob.n, prob.batch_count},
                                    {prob.row_stride_d, prob.col_stride_d, prob.batch_stride_d},
                                    prob.buffer_offset_d};

        // Size of GSU workspace. We set it to max size_t if this is a size query.
        size_t workspace_size
            = prob.handle->is_device_memory_size_query()
                  ? ~size_t{0}
                  : (prob.handle->get_available_workspace() / HPA_GSU_WORKSPACE_SIZE_GRANULARITY)
                        * HPA_GSU_WORKSPACE_SIZE_GRANULARITY;

        // The ContractionProblem
        Tensile::ContractionProblem tensileProblem{a,
                                                   aops,
                                                   b,
                                                   bops,
                                                   c,
                                                   cops,
                                                   d,
                                                   dops,
                                                   freeIndex,
                                                   batchIndex,
                                                   boundIndex,
                                                   rocblas_internal_value_category(*prob.beta),
                                                   workspace_size};

        tensileProblem.setAlphaType(Tensile_Tc);
        tensileProblem.setBetaType(Tensile_Tc);

        // HPA is active iff sizeof(compute type) > sizeof(input type)
        tensileProblem.setHighPrecisionAccumulate(sizeof(Tc) > sizeof(Ti));

        // Environment variable to force use of VALU for double precision gemm
        static bool force_valu_for_dgemm = std::getenv("ROCBLAS_INTERNAL_FORCE_VALU_FOR_DGEMM");
        if(std::is_same<Ti, double>::value && std::is_same<To, double>::value
           && std::is_same<Tc, double>::value && force_valu_for_dgemm)
        {
            tensileProblem.setArithmeticUnit(Tensile::ArithmeticUnit::VALU);
        }

        // Pass atomics mode to Tensile interface
        tensileProblem.setDeterministicMode(prob.handle->atomics_mode
                                            == rocblas_atomics_not_allowed);

        // set batch mode
        tensileProblem.setStridedBatched(prob.strided_batch);

        rocblas_performance_metric metric;
        rocblas_get_performance_metric(prob.handle, &metric);
        //If flag is set use CUEfficiency performance metric
        if(prob.flags & rocblas_gemm_flags_use_cu_efficiency)
            tensileProblem.setPerformanceMetric(Tensile::PerformanceMetric::CUEfficiency);
        //Otherwise use handle to determine metric
        else if(metric != rocblas_default_performance_metric)
            tensileProblem.setPerformanceMetric(performanceMetricMap(metric));

        if(std::is_same<Ti, float>() && prob.handle->math_mode == rocblas_xf32_xdl_math_op)
            tensileProblem.setF32XdlMathOp(Tensile::DataType::XFloat32);

        // alpha and beta are stored by value in Tensile::TypedContractionInputs
        // alpha and beta are copied from host to Tensile::TypedContractionInputs
        // If k==0, we do not need to dereference prob.alpha and can set tensileAlpha=0
        // Not positive if this is necessary here as well
        typename AlphaBeta<Ti, To, Tc>::tensile_type tensileAlpha;
        if(prob.k)
            AlphaBeta<Ti, To, Tc>::copy(&tensileAlpha, prob.alpha);
        else
            memset(&tensileAlpha, 0, sizeof(tensileAlpha));
        tensileProblem.setAlphaRestriction(Tensile::toScalarValueEnum(tensileAlpha));

        // Add problem predicates for CEqualsD
        tensileProblem.setCEqualsD(prob.C == prob.D);

        static const char* fp16AltImplEnvStr = std::getenv("ROCBLAS_INTERNAL_FP16_ALT_IMPL");
        static const int   fp16AltImplEnv
            = (fp16AltImplEnvStr == NULL ? -1 : (std::atoi(fp16AltImplEnvStr) == 0 ? 0 : 1));
        if(fp16AltImplEnv != -1)
            tensileProblem.setFp16AltImpl(fp16AltImplEnv);
        else
            tensileProblem.setFp16AltImpl((prob.flags & rocblas_gemm_flags_fp16_alt_impl) == 0 ? 0
                                                                                               : 1);

        static const char* fp16AltImplRoundEnvStr
            = std::getenv("ROCBLAS_INTERNAL_FP16_ALT_IMPL_RNZ");
        static const int fp16AltImplRoundEnv
            = (fp16AltImplRoundEnvStr == NULL ? -1
                                              : (std::atoi(fp16AltImplRoundEnvStr) == 0 ? 0 : 1));
        if(fp16AltImplRoundEnv != -1)
            tensileProblem.setFp16AltImplRound(fp16AltImplRoundEnv);
        else
            tensileProblem.setFp16AltImplRound(
                (prob.flags & rocblas_gemm_flags_fp16_alt_impl_rnz) == 0 ? 0 : 1);

        return tensileProblem;
    }

    /***************************************************************
     * Construct the inputs to a Tensile ContractionProblem        *
     ***************************************************************/
    template <typename Ti, typename To = Ti, typename Tc = To>
    auto GetTensileInputs(const RocblasContractionProblem<Ti, To, Tc>& prob)
    {
        // Tensile types corresponding to Ti, To, Tc
        using Tensile_Ti = typename rocblas_to_tensile_type<Ti>::tensile_type;
        using Tensile_To = typename rocblas_to_tensile_type<To>::tensile_type;
        //TODO verify this
        using Tensile_Talpha_beta = typename AlphaBeta<Ti, To, Tc>::tensile_type;

        // Make sure rocBLAS and Tensile types are compatible
        static_assert(sizeof(Tensile_Ti) == sizeof(Ti) && sizeof(Tensile_To) == sizeof(To),
                      "Tensile and rocBLAS types are not the same size");

        static_assert(std::is_standard_layout<Ti>{} && std::is_standard_layout<Tensile_Ti>{}
                          && std::is_standard_layout<To>{} && std::is_standard_layout<Tensile_To>{},
                      "Tensile or rocBLAS types are not standard layout types");

        // Structure describing the inputs (A, B, C, D, alpha, beta)
        Tensile::TypedContractionInputs<Tensile_Ti,
                                        Tensile_Ti,
                                        Tensile_To,
                                        Tensile_To,
                                        Tensile_Talpha_beta,
                                        Tensile_Talpha_beta>
            inputs;

        // Set the A, B, C, D matrices pointers in Tensile
        inputs.a = reinterpret_cast<const Tensile_Ti*>(prob.A);
        inputs.b = reinterpret_cast<const Tensile_Ti*>(prob.B);
        inputs.c = reinterpret_cast<const Tensile_To*>(prob.C);
        inputs.d = reinterpret_cast<Tensile_To*>(prob.D);

        inputs.batchA = reinterpret_cast<Tensile_Ti const* const*>(prob.batch_A);
        inputs.batchB = reinterpret_cast<Tensile_Ti const* const*>(prob.batch_B);
        inputs.batchC = reinterpret_cast<Tensile_To const* const*>(prob.batch_C);
        inputs.batchD = reinterpret_cast<Tensile_To* const*>(prob.batch_D);

        // Set the GSU workspace
        inputs.ws = prob.handle->gsu_workspace;

        // alpha and beta are stored by value in Tensile::TypedContractionInputs
        // alpha and beta are copied from host to Tensile::TypedContractionInputs
        // If k==0, we do not need to dereference prob.alpha and can set inputs.alpha=0
        if(prob.k)
            AlphaBeta<Ti, To, Tc>::copy(&inputs.alpha, prob.alpha);
        else
            memset(&inputs.alpha, 0, sizeof(inputs.alpha));
        AlphaBeta<Ti, To, Tc>::copy(&inputs.beta, prob.beta);

        return inputs;
    }

    /**********************************************************************************
     * Get the kernels of a Tensile solution, split along n on gfx12 when the grid    *
     * would exceed HIP's y limit (maxGridSize[1], 65535 workgroups). Tensile maps    *
     * the column tiles of C to grid y and launches with hipExtModuleLaunchKernel,    *
     * which does not check that limit. gfx12 delivers the workgroup ID in y in 16    *
     * bits (ttmp7[15:0]), so the tiles past 65536 reran the first tiles and the      *
     * columns past them were never written. Other archs read it from a 32-bit SGPR   *
     * and run such grids correctly, so they keep a single launch. Each part is a     *
     * column range of C solved with the same solution.                               *
     *********************************************************************************/
    template <typename Ti, typename To, typename Tc>
    rocblas_status getTensileKernels(const RocblasContractionProblem<Ti, To, Tc>& prob,
                                     const Tensile::ContractionProblem&           tensile_prob,
                                     const Tensile::ContractionSolution&          solution,
                                     const Tensile::Hardware&                     hardware,
                                     const hipDeviceProp_t&                       deviceProp,
                                     std::vector<Tensile::KernelInvocation>&      kernels)
    {
        auto max_grid_y = [](const std::vector<Tensile::KernelInvocation>& ks) {
            size_t grid_y = 0;
            for(const auto& kernel : ks)
                grid_y = std::max(grid_y, size_t(kernel.numWorkGroups.y));
            return grid_y;
        };

        kernels = solution.solve(tensile_prob, GetTensileInputs(prob), hardware);

        const size_t grid_y_limit = deviceProp.maxGridSize[1];
        const size_t grid_y       = max_grid_y(kernels);
        // Only gfx12 delivers the workgroup ID in y in 16 bits (ttmp7[15:0]); elsewhere it is a
        // full 32-bit SGPR and grids above maxGridSize[1] already run correctly.
        if(grid_y <= grid_y_limit || prob.handle->getArchMajor() != 12)
            return rocblas_status_success;

        // grid y is the number of column tiles times a factor such as GlobalSplitU
        const size_t tile_n         = solution.sizeMapping.macroTile.y;
        const size_t tiles          = (prob.n + tile_n - 1) / tile_n;
        const size_t factor         = (grid_y + tiles - 1) / tiles;
        const size_t tiles_per_part = grid_y_limit / factor;
        if(!tiles_per_part)
            return rocblas_status_not_implemented;
        const size_t parts  = (tiles + tiles_per_part - 1) / tiles_per_part;
        const size_t n_part = (tiles + parts - 1) / parts * tile_n;

        kernels.clear();
        for(size_t n_base = 0; n_base < prob.n; n_base += n_part)
        {
            auto part = prob;
            part.n    = std::min(prob.n - n_base, n_part);
            part.buffer_offset_b += n_base
                                    * (prob.trans_b == rocblas_operation_none ? prob.col_stride_b
                                                                              : prob.row_stride_b);
            part.buffer_offset_c += n_base * prob.col_stride_c;
            part.buffer_offset_d += n_base * prob.col_stride_d;

            // the GSU workspace was allocated for the whole problem, and the math op
            // may have fallen back from XF32 to FP32 when the solution was selected
            auto tensile_part = ConstructTensileProblem(part);
            tensile_part.setWorkspaceSize(tensile_prob.workspaceSize());
            tensile_part.setF32XdlMathOp(tensile_prob.f32XdlMathOp());
            if(!solution.canSolve(tensile_part, hardware))
                return rocblas_status_not_implemented;

            auto part_kernels = solution.solve(tensile_part, GetTensileInputs(part), hardware);
            if(max_grid_y(part_kernels) > grid_y_limit)
                return rocblas_status_not_implemented;

            kernels.insert(kernels.end(), part_kernels.begin(), part_kernels.end());
        }

        return rocblas_status_success;
    }

    inline rocblas_int map_index_rocblas_to_tensile(rocblas_int idx)
    {
        // need to ensure tensile indices not so large as to already be into sign bit

        return -idx - c_rocblas_solutions_reserved - 1; // one based offset negative to zero based
    }

    inline rocblas_int map_index_tensile_to_rocblas(rocblas_int idx)
    {
        return -(idx + 1)
               - c_rocblas_solutions_reserved; //  zero based to one based offset negative
    }

    inline rocblas_int map_index_rocblas_to_hipblaslt(rocblas_int idx)
    {
        return idx < 0 ? 0 : idx; // map -1 and all negatives to default
    }

    static std::optional<int> map_index_override_to_tensile(int idx)
    {
        // Override files hold either the rocblas indices reported by
        // rocblas_gemm_ex_get_solutions, which are biased and negative for Tensile
        // solutions, or raw one based Tensile indices as written by older tuning runs.
        if(rocblas_tensile_index(idx))
            return map_index_rocblas_to_tensile(idx);

        if(idx > 0)
            return idx - 1; // 1 based to 0 based

        // The reserved indices name a rocBLAS kernel rather than a Tensile solution, so
        // there is nothing to override. rocblas-gemm-tune does not emit them, but a
        // hand written file may, and skipping one leaves the rest of the file in place.
        rocblas_cerr << "\nrocBLAS warning: ignoring override file solution index " << idx
                     << ". It names no Tensile solution." << std::endl;

        return std::nullopt;
    }

    /**************************************************************************
    * We normally print error messages only once, to avoid excessive logging *
    **************************************************************************/
    void print_if_verbose(const rocblas_internal_ostream& msg)
    {
        if(rocblas_suppress_tensile_error_messages())
            return;
        static constexpr char varname[] = "ROCBLAS_VERBOSE_TENSILE_ERROR";
        static const char*    verbose   = getenv(varname);
        if(verbose)
        {
            rocblas_cerr << std::endl << msg << std::endl;
        }
    }

    // Tensile initialization failures are reported only for architectures in
    // Tensile::AMDGPU::Processor. Other architectures (for example a GPU reached
    // through an amdgcnspirv build) fall back quietly unless verbose is enabled.
    void print_tensile_init_warning(const rocblas_internal_ostream& msg, const std::string& arch)
    {
        const bool tensile_arch
            = Tensile::AMDGPU(arch, 0, 0, arch).processor != Tensile::AMDGPU::Processor{};
        if(!tensile_arch)
        {
            print_if_verbose(msg);
            return;
        }
        if(rocblas_suppress_tensile_error_messages())
            return;
        rocblas_cerr << std::endl << msg << std::endl;
    }

    // Generated from ROCBLAS_TENSILE_ARCH_SKIPLIST. An entry matches when its part
    // before the first ':' equals the arch's part before the first ':', so gfx90a
    // and gfx90a:xnack+ both match gfx90a, gfx90a:xnack- and gfx90a:xnack+.
    bool rocblas_internal_tensile_arch_skipped(const std::string& arch)
    {
        static constexpr const char* const patterns[]
            = {ROCBLAS_TENSILE_ARCH_SKIPLIST_C_LITERALS nullptr};

        try
        {
            const std::string_view arch_base = std::string_view(arch).substr(0, arch.find(':'));
            if(arch_base.empty())
                return false;
            for(const char* const* p = patterns; *p != nullptr; ++p)
            {
                const std::string_view pat(*p);
                if(pat.substr(0, pat.find(':')) == arch_base)
                {
                    return true;
                }
            }
        }
        catch(...)
        {
        }
        return false;
    }

    /**************************************************
     * The TensileHost struct interfaces with Tensile *
     **************************************************/
    class TensileHost
    {
        // Map of libraries per GPU architecture (e.g., "gfx1030", "gfx906", "gfx908")
        // This allows multi-GPU systems with different architectures to each have their own library
        mutable std::unordered_map<
            std::string,
            std::shared_ptr<Tensile::MasterSolutionLibrary<Tensile::ContractionProblem>>>
                           m_libraryMap;
        mutable std::mutex m_libraryMapMutex; // Protects m_libraryMap during initialization

        std::unordered_map<std::string, std::shared_ptr<hipDeviceProp_t>> m_devicePropMap;

        // The adapter object. mutable is used to allow adapters to be modified
        // even when they are stored in a const vector which is immutable in size
        struct adapter_s
        {
            mutable std::atomic<Tensile::hip::SolutionAdapter*> adapter{nullptr};
            mutable std::mutex                                  mutex;
            mutable std::shared_ptr<Tensile::MasterSolutionLibrary<Tensile::ContractionProblem>>
                library;
        };

        // Each device contains an adapter
        std::vector<adapter_s> const m_adapters;

    public:
        TensileHost()
            : m_adapters(GetDeviceCount())
        {
            // We mark TensileHost as initialized. This is so that CI tests can
            // verify that the initialization occurs in the "multiheaded" tests
            rocblas_internal_tensile_is_initialized() = true;
        }

        // TensileHost is not copyable or assignable
        TensileHost(const TensileHost&) = delete;

        TensileHost& operator=(const TensileHost&) = delete;

        // Get the number of devices
        static int GetDeviceCount()
        {
            int count;
            if(hipGetDeviceCount(&count) != hipSuccess)
            {
                rocblas_cerr
                    << "\nrocBLAS error: Could not initialize Tensile host: No devices found"
                    << std::endl;
                rocblas_abort();
            }
            return count;
        }

        ~TensileHost()
        {
            for(auto& a : m_adapters)
                delete a.adapter;
        }

        auto& get_device_property(const std::string& deviceName) const
        {
            return m_devicePropMap.at(deviceName);
        }

        auto& get_adapters() const
        {
            return m_adapters;
        }

        /*******************************************************
         * Testpath() tests that a path exists and is readable *
         *******************************************************/
        static bool TestPath(const std::string& path)
        {
#ifdef WIN32
            return ((_access(path.c_str(), 4) != -1) || (_access(path.c_str(), 6) != -1));
#else
            return access(path.c_str(), R_OK) == 0;
#endif
        }

        static int determine_tensile_base_path(std::string& base_path)
        {
            // called once from initialize so logging check here to keep clutter down
            const char* str_layer_mode = getenv("ROCBLAS_LAYER");
            if(str_layer_mode)
            {
                rocblas_layer_mode layer_mode
                    = static_cast<rocblas_layer_mode>(strtol(str_layer_mode, 0, 0));

                if(layer_mode
                   & (rocblas_layer_mode_log_trace | rocblas_layer_mode_log_internal
                      | rocblas_layer_mode_log_kernel_select))
                {
                    char buf[256];
                    rocblas_get_version_string(buf, 256);

                    // logs trace differently to rocblas_cerr as no handle here
                    rocblas_cerr << "rocBLAS initialize,version," << buf << std::endl;
                }
            }

            const char* env = getenv("ROCBLAS_TENSILE_LIBPATH");
            if(env)
            {
                base_path = env;
            }
            else
            {
                base_path = ROCBLAS_LIB_PATH;

                // Find the location of librocblas.dll/.so
                // Fall back on hard-coded path if static library or not found

#ifndef ROCBLAS_STATIC_LIB

#ifdef WIN32
                std::vector<TCHAR> dll_path(MAX_PATH + 1);
                if(GetModuleFileNameA(
                       GetModuleHandleA("rocblas.dll"), dll_path.data(), MAX_PATH + 1))
                {
                    std::string           tmp(dll_path.begin(), dll_path.end());
                    std::filesystem::path exepath = tmp;
                    if(exepath.has_filename())
                    {
                        base_path = exepath.remove_filename().string();
                    }
                }
#else
                dl_iterate_phdr(rocblas_dl_iterate_phdr_callback, NULL);
                if(rocblas_so_path.size())
                    base_path = std::string{dirname(&rocblas_so_path[0])};
#endif

                // Find the location of the Tensile libraries relative to shared library
                if(TestPath(base_path + "/../../Tensile/library"))
                    base_path += "/../../Tensile/library";
                else if(TestPath(base_path + "/library"))
                    base_path += "/library";
                else if(TestPath(base_path + "/../rocblas/library"))
                    // For ASAN packaging, library file directory will be lib/asan
                    // so need to prefix ../ to set search base_path to lib/rocblas/library
                    base_path += "/../rocblas/library";
                else if(TestPath(base_path + "/../Tensile/library"))
                    // The build tree can lay out its library directory in this way when Tensile
                    // is added as a subdirectory, but the install tree will never use this form
                    base_path += "/../Tensile/library";
                else
                    base_path += "/rocblas/library";

#else
                // First location relative to standard static library install, then relative to current executable
                if(TestPath(base_path + "/rocblas/library"))
                    base_path += "/rocblas/library";
                else
                {
                    std::string exe_path = rocblas_exepath();
                    if(TestPath(exe_path + "rocblas/library"))
                        base_path = exe_path + "rocblas/library";
                    else if(TestPath(exe_path + "../../Tensile/library"))
                        base_path = exe_path + "../../Tensile/library";
                    else
                        base_path += "/rocblas/library";
                }
#endif // ROCBLAS_STATIC_LIB
            }
            return 0;
        }

        /*********************************************************************
         * Initialize adapter and return library                             *
         * and default paths based on librocblas.so location and GPU         *
         *********************************************************************/
        auto& initialize(Tensile::hip::SolutionAdapter& adapter, rocblas_int deviceId)
        {
            std::string path;
            std::string tensileLibraryPath;
            bool        tensile_lazy_load_enabled = true;

            // Function local static-variables are used to gaurantee thread-safe initialization

            // Map of futures per architecture to handle multi-GPU systems
            static std::unordered_map<
                std::string,
                std::future<std::shared_ptr<Tensile::SolutionLibrary<Tensile::ContractionProblem>>>>
                ftr_lib_map;

            static std::mutex ftr_lib_map_mutex;
            static std::unordered_map<std::string, std::vector<Tensile::LazyLoadingInit>>
                m_tensileLazyLoadInit;

#ifndef WIN32
            path.reserve(PATH_MAX);
#endif

            // The name of the current GPU platform
            std::string processor = rocblas_internal_get_arch_name(deviceId);

            static std::string base_path;
            static int         determined_path{determine_tensile_base_path(base_path)};

            // The device predicate name stays `processor` (matches the physical
            // device for Tensile solution selection); the catalog key may diverge
            // to select the strict device library by GPU revision. The strict
            // variant is the base arch with a "-strict" suffix.
            std::string catalog_key    = processor;
            std::string strict_catalog = processor + "-strict";
            if(rocblas_internal_is_strict_target(deviceId)
               && TestPath(base_path + "/" + strict_catalog))
            {
                catalog_key = strict_catalog;
            }

            path = base_path;
            // Probe subdirectories from most-specific to least-specific so that shard
            // overlays compose correctly regardless of how TheRock splits arch builds:
            //   1. library/<arch>-<xnack>/  – split single-xnack-variant shard
            //   2. library/<arch>/          – combined xnack or no-xnack single-arch shard
            //   3. library/                 – flat multi-arch build (no subdir)
            bool        found_subdir = false;
            std::string xnack_mode   = rocblas_internal_get_xnack_mode();
            if(!xnack_mode.empty())
            {
                std::string processor_xnack = catalog_key + "-" + xnack_mode;
                if(TestPath(path + "/" + processor_xnack))
                {
                    path += "/" + processor_xnack;
                    found_subdir = true;
                }
            }
            if(!found_subdir && TestPath(path + "/" + catalog_key))
                path += "/" + catalog_key;

#ifdef TENSILE_YAML
            tensileLibraryPath = path + "/TensileLibrary_lazy_" + catalog_key + ".yaml";
#else
            tensileLibraryPath = path + "/TensileLibrary_lazy_" + catalog_key + ".dat";
#endif
            if(!TestPath(tensileLibraryPath))
            {
                tensile_lazy_load_enabled = false;

#ifdef TENSILE_YAML
                tensileLibraryPath = path + "/TensileLibrary_" + catalog_key + ".yaml";
#else
                tensileLibraryPath = path + "/TensileLibrary_" + catalog_key + ".dat";
#endif
                if(!TestPath(tensileLibraryPath))
                {
#ifdef TENSILE_YAML
                    tensileLibraryPath = path + "/TensileLibrary.yaml";
#else
                    tensileLibraryPath = path + "/TensileLibrary.dat";
#endif
                    if(!TestPath(tensileLibraryPath))
                    {
                        // A missing library is fatal unless Tensile skipped this architecture.
                        if(rocblas_internal_tensile_arch_skipped(processor)
                           || rocblas_internal_tensile_arch_skipped(strict_catalog))
                        {
                            rocblas_internal_ostream msg;
                            print_if_verbose(msg << "Tensile skipped for GPU architecture '"
                                                 << processor
                                                 << "' (ROCBLAS_TENSILE_ARCH_SKIPLIST); GEMM "
                                                    "will use hipBLASLt or source kernels.");

                            std::lock_guard<std::mutex> lock(m_libraryMapMutex);
                            return m_libraryMap[processor];
                        }

                        rocblas_internal_ostream msg;
                        msg << "\nrocBLAS error: Cannot read " << tensileLibraryPath << ": "
                            << strerror(errno);
#if ROCBLAS_TENSILE_SEPARATE_ARCH
                        msg << " for GPU arch : " << processor;
                        msg << "\n List of available TensileLibrary Files :";
#if ROCBLAS_TENSILE_LAZY_LOAD
                        constexpr bool lazy_load = true;
#else
                        constexpr bool lazy_load = false;
#endif
                        // Best-effort directory listing
                        std::error_code list_ec;
                        for(auto& file_name : fs::directory_iterator(path, list_ec))
                        {
                            // Match by filename prefix.
                            if(rocblas_tensile_is_library_filename(
                                   file_name.path().filename().string(), lazy_load))
                                msg << "\n  " << file_name.path().string();
                        }
#endif
                        // msg << "\nTensile unavailable for GPU architecture '" << processor
                        //     << "'; GEMM will use hipBLASLt or source kernels.";
                        // print_tensile_init_warning(msg, processor);
                        //
                        // std::lock_guard<std::mutex> lock(m_libraryMapMutex);
                        // return m_libraryMap[processor];
                        rocblas_cerr << msg.str() << std::endl;
                        rocblas_abort();
                    }
                }
            }

            // Supports multi architecture configuration
            static int initialize_once = [&] {
                hipDeviceProp_t prop;
                int             count;
                HIP_CHECK_EXC(hipGetDeviceCount(&count));

                // iterate over all devices to determine gfx arch for each
                std::unordered_set<Tensile::LazyLoadingInit> deviceSet;
                for(int devId = 0; devId < count; devId++)
                {
                    // strip out xnack/ecc from name
                    std::string deviceString = rocblas_internal_get_arch_name(devId);

                    auto deviceLazyArch = getLazyLoadingArch(deviceString);
                    if(deviceSet.find(deviceLazyArch) == deviceSet.end())
                    {
                        deviceSet.insert(deviceLazyArch);

                        // populate device property map, used in finding solutions based on arch
                        HIP_CHECK_EXC(hipGetDeviceProperties(&prop, devId));
                        m_devicePropMap[deviceString] = std::make_shared<hipDeviceProp_t>(prop);
                        m_tensileLazyLoadInit[deviceString].push_back(
                            deviceLazyArch); // will have only 1 entry
                    }
                }
                return 0;
            }();

            {
                // Launch async solution library load for gfx specific library
                std::lock_guard<std::mutex> ftrLock(ftr_lib_map_mutex);
                if(ftr_lib_map.find(processor) == ftr_lib_map.end())
                {
                    ftr_lib_map[processor]
                        = std::async(std::launch::async,
                                     Tensile::LoadLibraryFilePreload<Tensile::ContractionProblem>,
                                     tensileLibraryPath,
                                     m_tensileLazyLoadInit[processor]);
                }
            }

            if(!tensile_lazy_load_enabled || rocblas_initialize_called())
            {
                // only load modules for the current architecture
                auto dir = path + "/*" + catalog_key + "*co";

                // Get current xnack mode
                std::string xnack = rocblas_internal_get_xnack_mode();

                // If xnack mode is set, skip loading kernels for the opposite mode
                std::string skip_xnack;
                if(xnack == "xnack+")
                    skip_xnack = "xnack-";
                else if(xnack == "xnack-")
                    skip_xnack = "xnack+";

                bool no_match = false;
#ifdef WIN32
                std::replace(dir.begin(), dir.end(), '/', '\\');
                WIN32_FIND_DATAA finddata;
                HANDLE           hfine = FindFirstFileA(dir.c_str(), &finddata);
                if(hfine != INVALID_HANDLE_VALUE)
                {
                    do
                    {
                        std::string codeObjectFile = path + "\\" + finddata.cFileName;
                        if(!skip_xnack.empty()
                           && codeObjectFile.find(skip_xnack) != std::string::npos)
                            continue;
                        // Skip experimental libraries
                        if(codeObjectFile.find("Experimental") != std::string::npos)
                            continue;
                        THROW_IF_HIP_ERROR_MESSAGE(
                            adapter.loadCodeObjectFile(codeObjectFile.c_str()),
                            "loading code object: " + codeObjectFile);
                    } while(FindNextFileA(hfine, &finddata));
                }
                else
                {
                    no_match = true;
                }
                FindClose(hfine);
#else
                glob_t glob_result{};
                int    g = glob(dir.c_str(), GLOB_NOSORT, nullptr, &glob_result);
                if(!g)
                {
                    for(size_t i = 0; i < glob_result.gl_pathc; ++i)
                    {
                        std::string cofile = glob_result.gl_pathv[i];
                        if(!skip_xnack.empty() && cofile.find(skip_xnack) != std::string::npos)
                            continue;
                        if(cofile.find("Experimental") != std::string::npos)
                            continue;
                        THROW_IF_HIP_ERROR_MESSAGE(adapter.loadCodeObjectFile(cofile),
                                                   "loading code object: " + cofile);
                    }
                }
                else if(g == GLOB_NOMATCH)
                {
                    no_match = true;
                }
                else
                {
                    // clang-format off
                static auto& once = rocblas_cerr
                                    << "\nrocBLAS warning: glob(\"" << dir << "\", ...) returned "
                                    << (g == GLOB_ABORTED ? "GLOB_ABORTED"
                                                          : g == GLOB_NOSPACE ? "GLOB_NOSPACE"
                                                                              : "an unknown error")
                                    << "." << std::endl;
                    // clang-format on
                }
                globfree(&glob_result);
#endif
                if(no_match)
                {
                    static auto& once
                        = rocblas_cerr
                          << "\nrocBLAS warning: No paths matched " << dir
                          << ". Make sure that ROCBLAS_TENSILE_LIBPATH is set correctly."
                          << std::endl;
                }
            }

            {
                // initialize adapter for lazy loading or experimental code objects.
                // Uses catalog_key (not processor) because the helper kernel's on-disk
                // name carries the compiler-target arch, i.e. the -strict variant under strict.
                PRINT_IF_HIP_ERROR(adapter.initializeLazyLoading(catalog_key, path));

                // Load library for this specific architecture if not already loaded

                std::lock_guard<std::mutex> libLock(m_libraryMapMutex);
                if(m_libraryMap.find(processor) == m_libraryMap.end())
                {
                    // Get the future for this architecture
                    std::future<
                        std::shared_ptr<Tensile::SolutionLibrary<Tensile::ContractionProblem>>>*
                        ftr_lib_ptr
                        = nullptr;
                    {
                        std::lock_guard<std::mutex> ftrLock(ftr_lib_map_mutex);
                        auto                        it = ftr_lib_map.find(processor);
                        if(it != ftr_lib_map.end())
                        {
                            ftr_lib_ptr = &(it->second);
                        }
                    }

                    if(ftr_lib_ptr)
                    {
                        auto lib = ftr_lib_ptr->get();
                        if(!lib)
                        {
                            rocblas_internal_ostream msg;
                            print_tensile_init_warning(msg << "rocBLAS warning: Could not load "
                                                           << tensileLibraryPath
                                                           << " for architecture: " << processor,
                                                       processor);
                        }
                        else
                        {
                            auto masterLib = std::dynamic_pointer_cast<
                                Tensile::MasterSolutionLibrary<Tensile::ContractionProblem>>(lib);
                            if(masterLib)
                            {
                                m_libraryMap[processor] = masterLib;
                            }
                        }
                    }
                }

                if(m_libraryMap.find(processor) == m_libraryMap.end())
                {
                    rocblas_internal_ostream msg;
                    print_tensile_init_warning(
                        msg << "rocBLAS warning: Could not initialize Tensile library for "
                               "architecture: "
                            << processor << "; GEMM will use hipBLASLt or source kernels.",
                        processor);
                    return m_libraryMap[processor];
                }
            }

            // Preload problem/solution mappings
            const char* overrideEnv = getenv("ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH");
            if(overrideEnv)
            {
                std::string                        overridePath = overrideEnv;
                std::shared_ptr<Tensile::Hardware> hardware
                    = Tensile::hip::GetDevice(*(get_device_property(processor)));

                std::lock_guard<std::mutex> libLock(m_libraryMapMutex);
                auto                        archLib = m_libraryMap[processor];
                if(archLib)
                {
                    bool success = archLib->setOverridesFromFile(
                        *hardware, overridePath, map_index_override_to_tensile);
                    if(!success)
                    {
                        rocblas_cerr << "\nrocBLAS warning: One or more problem overrides failed "
                                        "to load from: "
                                     << overridePath << std::endl;
                    }
                }
            }

            std::lock_guard<std::mutex> lock(m_libraryMapMutex);
            return m_libraryMap[processor];
        }
    };

    // Return the library and adapter for the device index passed or current HIP device if -1
    auto& get_library_and_adapter(
        std::shared_ptr<Tensile::MasterSolutionLibrary<Tensile::ContractionProblem>>* library
        = nullptr,
        std::shared_ptr<hipDeviceProp_t>* deviceProp = nullptr,
        int                               device     = -1)
    try
    {
        // TensileHost is initialized on the first call
        static TensileHost host;

        if(device == -1)
        {
            PRINT_IF_HIP_ERROR(hipGetDevice(&device));
        }

        // Adapter entry for the current HIP device ID
        auto& a       = host.get_adapters().at(device);
        auto* adapter = a.adapter.load(std::memory_order_acquire);

        // Once set, a.adapter contains the adapter for the current HIP device ID
        if(!adapter)
        {
            // Lock so that only one thread performs initialization of the adapter
            std::lock_guard<std::mutex> lock(a.mutex);

            adapter = a.adapter.load(std::memory_order_relaxed);
            if(!adapter)
            {
                // Hold the new adapter in a unique_ptr so that if initialize()
                // throws (e.g. a HIP error or code-object load failure) the
                // adapter is freed during unwinding rather than leaked.
                // Ownership transfers to a.adapter only after initialize()
                // succeeds.
                auto new_adapter = std::make_unique<Tensile::hip::SolutionAdapter>();

                // Initialize the adapter and get the library (all of the same gfx use the same library).
                // A failure leaves a null library so GEMM falls back to hipBLASLt or source kernels.
                try
                {
                    a.library = host.initialize(*new_adapter, device);
                }
                catch(const std::exception& e)
                {
                    rocblas_internal_ostream msg;
                    print_tensile_init_warning(
                        msg << "rocBLAS warning: Could not initialize Tensile; GEMM will use "
                               "hipBLASLt or source kernels:\n"
                            << e.what(),
                        rocblas_internal_get_arch_name(device));
                    a.library = nullptr;
                }
                catch(const rocblas_status& status)
                {
                    rocblas_internal_ostream msg;
                    print_tensile_init_warning(
                        msg << "rocBLAS warning: Could not initialize Tensile; GEMM will use "
                               "hipBLASLt or source kernels:\n"
                            << rocblas_status_to_string(status),
                        rocblas_internal_get_arch_name(device));
                    a.library = nullptr;
                }

                // Atomically change the adapter stored for this device ID
                adapter = new_adapter.release();
                a.adapter.store(adapter, std::memory_order_release);
            }
        }

        // If an adapter is found, it is assumed that the library is initialized
        // Get the architecture name for the current device
        std::string archName = rocblas_internal_get_arch_name(device);

        if(library)
            *library = a.library;
        if(deviceProp)
        {
            // if skipped architecture then library is nullptr
            if(a.library)
                *deviceProp = host.get_device_property(archName);
            else
                *deviceProp = nullptr;
        }

        return *adapter;
    }
    catch(const std::exception& e)
    {
        rocblas_cerr << "\nrocBLAS error: Could not initialize Tensile host:\n"
                     << e.what() << std::endl;
        rocblas_abort();
    }
    catch(const rocblas_status& status)
    {
        rocblas_cerr << "\nrocBLAS error: Could not initialize Tensile host:\n"
                     << rocblas_status_to_string(status) << std::endl;
        rocblas_abort();
    }
    catch(...)
    {
        rocblas_cerr
            << "\nrocBLAS error: Could not initialize Tensile host:\nUnknown exception thrown"
            << std::endl;
        rocblas_abort();
    }

} // namespace
#else
/******************************************************************************
 * Minimal helpers when Tensile is not compiled in (HipBLASLt-only / stub)    *
 ******************************************************************************/
namespace
{
    void print_if_verbose(const rocblas_internal_ostream& msg)
    {
        if(rocblas_suppress_tensile_error_messages())
            return;
        static constexpr char varname[] = "ROCBLAS_VERBOSE_TENSILE_ERROR";
        static const char*    verbose   = getenv(varname);
        if(verbose)
        {
            rocblas_cerr << std::endl << msg << std::endl;
        }
    }

    inline rocblas_int map_index_rocblas_to_hipblaslt(rocblas_int idx)
    {
        return idx < 0 ? 0 : idx;
    }
} // namespace
#endif

#ifdef BUILD_WITH_TENSILE
inline bool fallbackTensileProblem(Tensile::ContractionProblem& tensile_prob)
{
    //fall back to use fp32 kernel when using xf32 xdl math op but no Tensile sulution found.
    if(tensile_prob.f32XdlMathOp() != Tensile::DataType::Float)
    {
        rocblas_internal_ostream msg;
        print_if_verbose(
            msg << "rocBLAS warning: No Tensile solution found for XF32, fall back to FP32");
        tensile_prob.setF32XdlMathOp(Tensile::DataType::Float);
        return true;
    }
    return false;
}
#endif // BUILD_WITH_TENSILE

template <typename Ti, typename To, typename Tc>
bool useHipBLASLt(const RocblasContractionProblem<Ti, To, Tc>& prob)
{
#ifdef BUILD_WITH_HIPBLASLT
    if(!prob.handle->isHipBLASLtForcedOn())
    {
        int arch = rocblas_internal_get_arch(prob.handle);

        if(arch == 950)
        {
            // Enable hipBLASLt for all types on gfx950
            return prob.handle->tryHipBLASLt();
        }

        // gfx942: the set of types defaulting to hipBLASLt depends on the device.
        //   MI300X (304 CUs) and MI300A (228 CUs):  fp16/bf16/fp64/fp32/int8
        //   228-CU MI300A only:                     complex-fp64, complex-fp32
        //   every other gfx942 configuration:       nothing, Tensile remains the default
        // The CU count is the one reported for the visible device, so a partitioned
        // MI300A or MI300X does not match 228 or 304 and keeps the Tensile default.
        if(arch == 942)
        {
            constexpr bool MI300A_or_MI300X = sizeof(Ti) == 2 || std::is_same<Ti, double>::value
                                              || std::is_same<Ti, float>::value
                                              || std::is_same<Ti, int8_t>::value;

            constexpr bool only_MI300A = std::is_same<Ti, rocblas_double_complex>::value
                                         || std::is_same<Ti, rocblas_float_complex>::value;

            if constexpr(only_MI300A)
            {
                if(prob.handle->device_properties.multiProcessorCount != 228)
                    return false;
            }
            else if constexpr(MI300A_or_MI300X)
            {
                const int cu_count = prob.handle->device_properties.multiProcessorCount;
                if(cu_count != 228 && cu_count != 304)
                    return false;
            }
            else
            {
                return false;
            }
        }
    }

    return prob.handle->tryHipBLASLt();
#else
    return false;
#endif
}

namespace
{
    template <typename Ti, typename To, typename Tc>
    rocblas_internal_gemm_problem
        make_gemm_problem(const RocblasContractionProblem<Ti, To, Tc>& prob,
                          rocblas_gemm_algo                            algo,
                          int32_t                                      solution_index)
    {
        rocblas_internal_gemm_problem p;
        p.trans_a        = prob.trans_a;
        p.trans_b        = prob.trans_b;
        p.m              = prob.m;
        p.n              = prob.n;
        p.k              = prob.k;
        p.alpha          = prob.alpha;
        p.beta           = prob.beta;
        p.input_type     = rocblas_datatype_from_type<Ti>;
        p.output_type    = rocblas_datatype_from_type<To>;
        p.compute_type   = rocblas_datatype_from_type<Tc>;
        p.lda            = prob.col_stride_a;
        p.ldb            = prob.col_stride_b;
        p.ldc            = prob.col_stride_c;
        p.ldd            = prob.col_stride_d;
        p.stride_a       = prob.batch_stride_a;
        p.stride_b       = prob.batch_stride_b;
        p.stride_c       = prob.batch_stride_c;
        p.stride_d       = prob.batch_stride_d;
        p.batch_count    = prob.batch_count;
        p.pointer_array  = !prob.strided_batch;
        p.algo           = algo;
        p.solution_index = solution_index;
        p.flags          = uint32_t(prob.flags);
        return p;
    }
} // namespace

/******************************************************************************
 * runContractionProblem calls Tensile to run a contraction problem described *
 * by RocblasContractionProblem                                               *
 ******************************************************************************/
template <typename Ti, typename To, typename Tc>
rocblas_status runContractionProblem(const RocblasContractionProblem<Ti, To, Tc>& prob,
                                     rocblas_gemm_algo                            algo,
                                     int32_t                                      solution_index)
{
    rocblas_status status            = rocblas_status_internal_error;
    bool           hipblaslt_backend = false;

    // Per-sub-problem kernel-selection state, consumed by rocblas_layer_mode_log_kernel_select (0x10).
    // Capture is gated by the layer bit to avoid the std::string copy of solution->name() when off.
    const bool kernel_select_logging
        = prob.handle->layer_mode & rocblas_layer_mode_log_kernel_select;
    bool        hipblaslt_attempted = false;
    std::string selected_tensile_name;

    bool solutionBased = algo == rocblas_gemm_algo_solution_index;
    bool hipBLASLtOnly = false, TensileOnly = false;
    bool useDefaultSolution = rocblas_default_solution_index(solution_index);
    if(solutionBased)
    {
        hipBLASLtOnly = rocblas_hipblaslt_index(solution_index);
        TensileOnly   = rocblas_tensile_index(solution_index);
    }

    if(!TensileOnly)
    {

#ifdef BUILD_WITH_HIPBLASLT
        if(useHipBLASLt(prob))
        {
            hipblaslt_attempted = true;
            try
            {
                rocblas_int hipblaslt_idx = map_index_rocblas_to_hipblaslt(solution_index);

                rocblas_internal_ostream msg;
                auto hipblasltResult = runContractionProblemHipBlasLT(prob, algo, hipblaslt_idx);

                if(hipblasltResult == rocblas_status_success || (solutionBased && hipBLASLtOnly))
                {

                    status            = hipblasltResult;
                    hipblaslt_backend = true;
                }
                else
                {
                    rocblas_internal_ostream msg;
                    print_if_verbose(
                        msg
                        << "rocBLAS warning: hipBlasLT failed. Fallback to other GEMM backend.");
                }
            }
            catch(...)
            {
                rocblas_internal_ostream msg;
                print_if_verbose(msg << "rocBLAS warning: hipBlasLT exception thrown. Fallback to "
                                        "other GEMM backend.");
            }
        }
#endif
    }

    if(!hipblaslt_backend)
    {
#ifdef BUILD_WITH_TENSILE
        std::shared_ptr<Tensile::ContractionSolution> solution;

        try
        {
            std::shared_ptr<Tensile::MasterSolutionLibrary<Tensile::ContractionProblem>> library;
            std::shared_ptr<hipDeviceProp_t>                                             deviceProp;
            std::shared_ptr<Tensile::Hardware>                                           hardware;

            auto& adapter
                = get_library_and_adapter(&library, &deviceProp, prob.handle->getDevice());

            if(!library)
            {
                status = rocblas_status_not_implemented;
            }
            else
            {
                hardware = Tensile::hip::GetDevice(*deviceProp);

                auto  tensile_prob  = ConstructTensileProblem(prob);
                auto  handle        = prob.handle;
                auto* fitness_query = handle->get_solution_fitness_query();

                if(solutionBased && !useDefaultSolution)
                {
                    rocblas_int tensile_idx = map_index_rocblas_to_tensile(solution_index);
                    solution                = library->getSolutionByIndex(tensile_idx);
                    // load solution if not already loaded
                    if(!solution)
                    {
                        library->findAllSolutions(tensile_prob, *hardware);
                        solution = library->getSolutionByIndex(tensile_idx);
                    }
                }
                else
                {
                    solution = library->findBestSolution(tensile_prob, *hardware, fitness_query);
                }

                if(!solution && fallbackTensileProblem(tensile_prob))
                    solution = library->findBestSolution(tensile_prob, *hardware, fitness_query);

                if(solution && kernel_select_logging)
                    selected_tensile_name = solution->name();

                if(!solution)
                {
                    if(!useDefaultSolution)
                    {
                        status = rocblas_status_invalid_value;
                    }
                    else
                    {
                        rocblas_internal_ostream msg;
                        print_if_verbose(msg << "rocBLAS error: No Tensile solution found for "
                                             << prob);
                        status = rocblas_status_not_implemented;
                    }
                }
                else
                {
                    if(fitness_query)
                    {
                        status = rocblas_status_success;
                    }
                    else if(handle->is_device_memory_size_query())
                    {
                        status = handle->set_optimal_device_memory_size(
                            ((solution->requiredWorkspaceSize(tensile_prob, *hardware)
                              + HPA_GSU_WORKSPACE_SIZE_GRANULARITY - 1)
                             / HPA_GSU_WORKSPACE_SIZE_GRANULARITY)
                            * HPA_GSU_WORKSPACE_SIZE_GRANULARITY);
                    }
                    else
                    {
                        // check if the solution requires workspace for GSU and allocate it.
                        size_t WorkspaceSize
                            = solution->requiredWorkspaceSize(tensile_prob, *hardware);
                        auto gsu_malloc = prob.handle->gsu_malloc_by_size(WorkspaceSize);

                        if(!gsu_malloc)
                        {
                            return rocblas_status_memory_error;
                        }

                        if(solution->canSolve(tensile_prob, *hardware))
                        {
                            if(!(prob.flags & rocblas_gemm_flags_check_solution_index))
                            {
                                std::vector<Tensile::KernelInvocation> kernels;
                                status = getTensileKernels(
                                    prob, tensile_prob, *solution, *hardware, *deviceProp, kernels);
                                if(status == rocblas_status_success)
                                {
                                    hipError_t hip_status
                                        = adapter.launchKernels(kernels,
                                                                handle->get_stream(),
                                                                handle->startEvent,
                                                                handle->stopEvent);
                                    if(hip_status != hipSuccess)
                                        status = rocblas_internal_convert_hip_to_rocblas_status(
                                            hip_status);
                                }
                            }
                            else
                            {
                                status = rocblas_status_success;
                            }
                        }
                        else
                        {
                            status = rocblas_status_invalid_value;
                        }
                    }
                }
            }
        }
        catch(const std::exception& e)
        {
            rocblas_internal_ostream msg;
            print_if_verbose(msg << "rocBLAS error: " << (solution ? "" : "No ")
                                 << "Tensile solution found, but exception thrown for " << prob
                                 << e.what());
        }
        catch(...)
        {
            rocblas_internal_ostream msg;
            print_if_verbose(msg << "rocBLAS error: " << (solution ? "" : "No ")
                                 << "Tensile solution found, but unknown exception thrown for "
                                 << prob);
        }
#else
        status = rocblas_status_not_implemented;
#endif
    }

    bool backend_logging = prob.handle->layer_mode & rocblas_layer_mode_log_internal;
    if(backend_logging && status != rocblas_status_not_implemented)
    {
        const char* backend
            = hipblaslt_backend ? "rocblas_gemm_hipblaslt_backend" : "rocblas_gemm_tensile_backend";

        rocblas_internal_ostream alphass, betass;
        PRINT_IF_ROCBLAS_ERROR((rocblas_internal_log_trace_alpha_beta_ex(
            rocblas_datatype_from_type<Tc>, prob.alpha, prob.beta, alphass, betass)));

        rocblas_internal_logger logger;
        logger.log_trace(prob.handle,
                         c_rocblas_internal,
                         backend,
                         prob.trans_a,
                         prob.trans_b,
                         prob.m,
                         prob.n,
                         prob.k,
                         alphass.str(),
                         (void*)prob.A,
                         prob.col_stride_a,
                         (void*)prob.B,
                         prob.col_stride_b,
                         betass.str(),
                         (void*)prob.C,
                         prob.col_stride_c,
                         (void*)prob.D,
                         prob.col_stride_d);
    }

    if(kernel_select_logging)
    {
        // Queries and check_solution_index return success without launching anything. hipBLASLt
        // honours check_solution_index only for algo == rocblas_gemm_algo_solution_index.
        const bool check_only = (prob.flags & rocblas_gemm_flags_check_solution_index)
                                && (!hipblaslt_backend || solutionBased);
        const bool launched = !check_only && !prob.handle->get_solution_fitness_query()
                              && !prob.handle->is_device_memory_size_query();

        if(launched && status == rocblas_status_success)
        {
            rocblas_internal_log_kernel_select(
                prob.handle,
                make_gemm_problem(prob, algo, solution_index),
                hipblaslt_backend ? "hipblaslt" : "tensile",
                hipblaslt_backend ? nullptr : selected_tensile_name.c_str(),
                hipblaslt_attempted && !hipblaslt_backend ? "hipblaslt" : "none");
        }

        // Tell the source-GEMM fallback which backends rejected this sub-problem.
        const char* rejected = nullptr;
        if(status == rocblas_status_not_implemented)
        {
#ifdef BUILD_WITH_TENSILE
            rejected = hipblaslt_attempted ? "hipblaslt,tensile" : "tensile";
#else
            rejected = hipblaslt_attempted ? "hipblaslt" : nullptr;
#endif
        }
        prob.handle->kernel_select_fallback_from = rejected;
    }

    return status;
}

template <typename Ti, typename To, typename Tc>
rocblas_status getRocblasSolutions(const RocblasContractionProblem<Ti, To, Tc>& prob,
                                   rocblas_tensile_get_solution_option          option,
                                   rocblas_int*                                 list_array,
                                   rocblas_int*                                 list_size,
                                   rocblas_int                                  arrayIdx)
{
    if(option != CAN_SOLVE && option != MATCHES_TYPE)
        return rocblas_status_invalid_value;

    if(!list_size)
        return rocblas_status_invalid_pointer;

    bool batched = !prob.strided_batch;

    // note that RocblasContractionProblem has non-ptr types so forcing non-batched here
    constexpr bool gemv_supported_type = rocblas_is_gemv_supported_types<false, Tc, Ti, To, To>();
    if(gemv_supported_type)
    {
        bool can_use_gemv
            = rocblas_can_use_gemv_in_gemm(prob.trans_a,
                                           prob.trans_b,
                                           prob.m,
                                           prob.n,
                                           prob.k,
                                           (batched ? (void*)prob.batch_C : (void*)prob.C),
                                           prob.buffer_offset_c,
                                           prob.col_stride_c,
                                           prob.batch_stride_c,
                                           (batched ? (void*)prob.batch_D : (void*)prob.D),
                                           prob.buffer_offset_d,
                                           prob.col_stride_d,
                                           prob.batch_stride_d);

        if(option == MATCHES_TYPE || can_use_gemv)
        {
            if(list_array == nullptr)
            {
                // Already included possible tensile solutions,
                // so increment instead of assign
                *list_size += 1;
            }
            else
            {
                if(*list_size > 0 && arrayIdx < *list_size)
                    list_array[arrayIdx] = GEMM_EX_GEMV_SOLUTION_IDX;
            }
        }
        else if(list_array == nullptr)
        {
            // don't add any solutions
        }
    }
    else if(list_array == nullptr)
    {
        // don't add any solutions
    }

    return rocblas_status_continue;
}

template <typename Ti, typename To, typename Tc>
rocblas_status getAllSolutions(const RocblasContractionProblem<Ti, To, Tc>& prob,
                               rocblas_tensile_get_solution_option          option,
                               rocblas_int*                                 list_array,
                               rocblas_int*                                 list_size)
{
    if(list_size == nullptr)
    {
        return rocblas_status_invalid_pointer;
    }

    // if source gemm fallback kernel will exist
    // constexpr bool rocblas_kernel = rocblas_internal_source_gemm<TiA, TiB, Tc, To>();

#ifdef BUILD_WITH_HIPBLASLT
    if(useHipBLASLt(prob))
    {
        // getAllSolutionsHipBlasLT also includes call to getRocblasSolutions() as to not change API
        return getAllSolutionsHipBlasLT(prob, option, list_array, list_size);
    }
#endif

#ifdef BUILD_WITH_TENSILE
    rocblas_int                                             added_sols = 0;
    rocblas_status                                          status = rocblas_status_internal_error;
    std::set<std::shared_ptr<Tensile::ContractionSolution>> solutions;
    try
    {
        std::shared_ptr<Tensile::MasterSolutionLibrary<Tensile::ContractionProblem>> library;
        std::shared_ptr<hipDeviceProp_t>                                             deviceProp;
        std::shared_ptr<Tensile::Hardware>                                           hardware;

        auto& adapter = get_library_and_adapter(&library, &deviceProp, prob.handle->getDevice());
        if(!library)
        {
            if(list_array == nullptr)
                *list_size = 0;
            else
            {
                for(rocblas_int i = 0; i < *list_size; ++i)
                    list_array[i] = c_rocblas_default_solution;
                status = rocblas_status_success;
            }
            status = rocblas_status_success;
        }
        else
        {
            hardware          = Tensile::hip::GetDevice(*deviceProp);
            auto tensile_prob = ConstructTensileProblem(prob);

            if(option == CAN_SOLVE)
            {
                solutions = library->findAllSolutions(tensile_prob, *hardware);
            }
            else if(option == MATCHES_TYPE)
            {
                solutions = library->findAllSolutionsMatchingType(tensile_prob, *hardware);
            }
            else
            {
                return rocblas_status_invalid_value;
            }

            if(list_array == nullptr)
            {
                *list_size = solutions.size();
                status     = rocblas_status_success;
            }
            else
            {
                auto it = solutions.begin();
                while(added_sols < *list_size && it != solutions.end())
                {
                    list_array[added_sols++] = map_index_tensile_to_rocblas(it->get()->index);
                    ++it;
                }
                int i = added_sols;
                while(i < *list_size)
                {
                    list_array[i++] = c_rocblas_default_solution;
                }
                status = rocblas_status_success;
            }
        }

        // inject rocblas source-code gemv if applicable
        rocblas_status rocblasSolStatus
            = getRocblasSolutions(prob, option, list_array, list_size, added_sols);

        if(rocblasSolStatus != rocblas_status_continue)
            return rocblasSolStatus;
    }
    catch(const std::exception& e)
    {
        rocblas_internal_ostream msg;
        print_if_verbose(msg << "rocBLAS error: exception thrown for " << prob << e.what());
    }
    catch(...)
    {
        rocblas_internal_ostream msg;
        print_if_verbose(msg << "rocBLAS error: unknown exception thrown for " << prob);
    }

    return status;
#else
    (void)prob;
    (void)option;
    (void)list_array;
    return rocblas_status_not_implemented;
#endif
}

/***************************************************************
 * ! \brief  Initialize rocBLAS for the current HIP device, to *
 * avoid costly startup time at the first call on that device. *
 ***************************************************************/
extern "C" void rocblas_initialize()
{
    rocblas_initialize_called() = true;
#ifdef BUILD_WITH_TENSILE
    get_library_and_adapter();
#endif
}

/******************************************************************************
 * Intantiate the cases of runContractionProblem which are needed to satisfy  *
 * rocBLAS dependencies. This file's template functions are not defined in a  *
 * header file, in order to keep Tensile and rocBLAS separate.                *
 ******************************************************************************/

// Non-HPA/GEMM types
template rocblas_status runContractionProblem(const RocblasContractionProblem<rocblas_half>&,
                                              rocblas_gemm_algo algo,
                                              int32_t           solution_index);

template rocblas_status runContractionProblem(const RocblasContractionProblem<float>&,
                                              rocblas_gemm_algo algo,
                                              int32_t           solution_index);

template rocblas_status runContractionProblem(const RocblasContractionProblem<double>&,
                                              rocblas_gemm_algo algo,
                                              int32_t           solution_index);

template rocblas_status
    runContractionProblem(const RocblasContractionProblem<rocblas_float_complex>&,
                          rocblas_gemm_algo algo,
                          int32_t           solution_index);

template rocblas_status
    runContractionProblem(const RocblasContractionProblem<rocblas_double_complex>&,
                          rocblas_gemm_algo algo,
                          int32_t           solution_index);

// HPA types
template rocblas_status
    runContractionProblem(const RocblasContractionProblem<rocblas_half, rocblas_half, float>&,
                          rocblas_gemm_algo algo,
                          int32_t           solution_index);

template rocblas_status
    runContractionProblem(const RocblasContractionProblem<rocblas_half, float, float>&,
                          rocblas_gemm_algo algo,
                          int32_t           solution_index);

template rocblas_status runContractionProblem(
    const RocblasContractionProblem<rocblas_bfloat16, rocblas_bfloat16, float>&,
    rocblas_gemm_algo algo,
    int32_t           solution_index);

template rocblas_status
    runContractionProblem(const RocblasContractionProblem<rocblas_bfloat16, float, float>&,
                          rocblas_gemm_algo algo,
                          int32_t           solution_index);

template rocblas_status
    runContractionProblem(const RocblasContractionProblem<int8_t, int32_t, int32_t>&,
                          rocblas_gemm_algo algo,
                          int32_t           solution_index);

// ********** get all solutions explicits ********
// Non-HPA/GEMM types
template rocblas_status getAllSolutions(const RocblasContractionProblem<rocblas_half>&,
                                        rocblas_tensile_get_solution_option option,
                                        rocblas_int*                        list_array,
                                        rocblas_int*                        list_size);

template rocblas_status getRocblasSolutions(const RocblasContractionProblem<rocblas_half>& prob,
                                            rocblas_tensile_get_solution_option            option,
                                            rocblas_int* list_array,
                                            rocblas_int* list_size,
                                            rocblas_int  arrayIdx);

template rocblas_status getAllSolutions(const RocblasContractionProblem<float>&,
                                        rocblas_tensile_get_solution_option option,
                                        rocblas_int*                        list_array,
                                        rocblas_int*                        list_size);

template rocblas_status getRocblasSolutions(const RocblasContractionProblem<float>& prob,
                                            rocblas_tensile_get_solution_option     option,
                                            rocblas_int*                            list_array,
                                            rocblas_int*                            list_size,
                                            rocblas_int                             arrayIdx);

template rocblas_status getAllSolutions(const RocblasContractionProblem<double>&,
                                        rocblas_tensile_get_solution_option option,
                                        rocblas_int*                        list_array,
                                        rocblas_int*                        list_size);

template rocblas_status getRocblasSolutions(const RocblasContractionProblem<double>& prob,
                                            rocblas_tensile_get_solution_option      option,
                                            rocblas_int*                             list_array,
                                            rocblas_int*                             list_size,
                                            rocblas_int                              arrayIdx);

template rocblas_status getAllSolutions(const RocblasContractionProblem<rocblas_float_complex>&,
                                        rocblas_tensile_get_solution_option option,
                                        rocblas_int*                        list_array,
                                        rocblas_int*                        list_size);

template rocblas_status
    getRocblasSolutions(const RocblasContractionProblem<rocblas_float_complex>& prob,
                        rocblas_tensile_get_solution_option                     option,
                        rocblas_int*                                            list_array,
                        rocblas_int*                                            list_size,
                        rocblas_int                                             arrayIdx);

template rocblas_status getAllSolutions(const RocblasContractionProblem<rocblas_double_complex>&,
                                        rocblas_tensile_get_solution_option option,
                                        rocblas_int*                        list_array,
                                        rocblas_int*                        list_size);

template rocblas_status
    getRocblasSolutions(const RocblasContractionProblem<rocblas_double_complex>& prob,
                        rocblas_tensile_get_solution_option                      option,
                        rocblas_int*                                             list_array,
                        rocblas_int*                                             list_size,
                        rocblas_int                                              arrayIdx);

// HPA types
template rocblas_status
    getAllSolutions(const RocblasContractionProblem<rocblas_half, rocblas_half, float>&,
                    rocblas_tensile_get_solution_option option,
                    rocblas_int*                        list_array,
                    rocblas_int*                        list_size);

template rocblas_status
    getRocblasSolutions(const RocblasContractionProblem<rocblas_half, rocblas_half, float>& prob,
                        rocblas_tensile_get_solution_option                                 option,
                        rocblas_int* list_array,
                        rocblas_int* list_size,
                        rocblas_int  arrayIdx);

template rocblas_status
    getAllSolutions(const RocblasContractionProblem<rocblas_half, float, float>&,
                    rocblas_tensile_get_solution_option option,
                    rocblas_int*                        list_array,
                    rocblas_int*                        list_size);

template rocblas_status
    getRocblasSolutions(const RocblasContractionProblem<rocblas_half, float, float>& prob,
                        rocblas_tensile_get_solution_option                          option,
                        rocblas_int*                                                 list_array,
                        rocblas_int*                                                 list_size,
                        rocblas_int                                                  arrayIdx);

template rocblas_status
    getAllSolutions(const RocblasContractionProblem<rocblas_bfloat16, rocblas_bfloat16, float>&,
                    rocblas_tensile_get_solution_option option,
                    rocblas_int*                        list_array,
                    rocblas_int*                        list_size);

template rocblas_status getRocblasSolutions(
    const RocblasContractionProblem<rocblas_bfloat16, rocblas_bfloat16, float>& prob,
    rocblas_tensile_get_solution_option                                         option,
    rocblas_int*                                                                list_array,
    rocblas_int*                                                                list_size,
    rocblas_int                                                                 arrayIdx);

template rocblas_status
    getAllSolutions(const RocblasContractionProblem<rocblas_bfloat16, float, float>&,
                    rocblas_tensile_get_solution_option option,
                    rocblas_int*                        list_array,
                    rocblas_int*                        list_size);

template rocblas_status
    getRocblasSolutions(const RocblasContractionProblem<rocblas_bfloat16, float, float>& prob,
                        rocblas_tensile_get_solution_option                              option,
                        rocblas_int*                                                     list_array,
                        rocblas_int*                                                     list_size,
                        rocblas_int                                                      arrayIdx);

template rocblas_status getAllSolutions(const RocblasContractionProblem<int8_t, int32_t, int32_t>&,
                                        rocblas_tensile_get_solution_option option,
                                        rocblas_int*                        list_array,
                                        rocblas_int*                        list_size);

template rocblas_status
    getRocblasSolutions(const RocblasContractionProblem<int8_t, int32_t, int32_t>& prob,
                        rocblas_tensile_get_solution_option                        option,
                        rocblas_int*                                               list_array,
                        rocblas_int*                                               list_size,
                        rocblas_int                                                arrayIdx);

/***********************************************************************************
 * Whether Tensile has been initialized for at least one device (used for testing) *
 ***********************************************************************************/
ROCBLAS_INTERNAL_EXPORT std::atomic_bool& rocblas_internal_tensile_is_initialized()
{
    static std::atomic_bool init;
    return init;
}

/***********************************************************************************
 * Whether rocblas_initialize() is invoked to load all tensile kernels at startup  *
 ***********************************************************************************/
std::atomic_bool& rocblas_initialize_called()
{
    static std::atomic_bool rocblas_init_called;
    return rocblas_init_called;
}
