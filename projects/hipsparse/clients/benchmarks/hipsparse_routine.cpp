/*! \file */
/* ************************************************************************
* Copyright (C) 2024-2026 Advanced Micro Devices, Inc. All rights Reserved.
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
#include "hipsparse_routine.hpp"
#include "hipsparse_type_dispatch.hpp"
#include "utility.hpp"

constexpr const char* hipsparse_routine::s_routine_names[hipsparse_routine::num_routines];

hipsparse_routine::hipsparse_routine(const char* function)
{
    for(auto routine : all_routines)
    {
        const char* str = s_routine_names[routine];
        if(!strcmp(function, str))
        {
            this->value = routine;
            return;
        }
    }

    std::cerr << "// function " << function << " is invalid, list of valid function is"
              << std::endl;
    for(auto routine : all_routines)
    {
        const char* str = s_routine_names[routine];
        std::cerr << "//    - " << str << std::endl;
    }

    throw_hipsparse_error("hipsparse_routine", HIPSPARSE_STATUS_INVALID_VALUE);
}

hipsparse_routine::hipsparse_routine()
    : value((value_type)-1){};

hipsparse_routine& hipsparse_routine::operator()(const char* function)
{
    for(auto routine : all_routines)
    {
        const char* str = s_routine_names[routine];
        if(!strcmp(function, str))
        {
            this->value = routine;
            return *this;
        }
    }

    std::cerr << "// function " << function << " is invalid, list of valid function is"
              << std::endl;
    for(auto routine : all_routines)
    {
        const char* str = s_routine_names[routine];
        std::cerr << "//    - " << str << std::endl;
    }

    throw_hipsparse_error("hipsparse_routine", HIPSPARSE_STATUS_INVALID_VALUE);
}

constexpr hipsparse_routine::value_type hipsparse_routine::all_routines[];

constexpr const char* hipsparse_routine::to_string() const
{
    // switch for checking inconsistency.
    switch(this->value)
    {
#define HIPSPARSE_DO_ROUTINE(x_)                      \
    case x_:                                          \
    {                                                 \
        if(strcmp(#x_, s_routine_names[this->value])) \
            return nullptr;                           \
        break;                                        \
    }

        HIPSPARSE_FOREACH_ROUTINE;
    }

#undef HIPSPARSE_DO_ROUTINE
    return s_routine_names[this->value];
}

// Level1
#include "testing_axpyi.hpp"
#include "testing_dotci.hpp"
#include "testing_doti.hpp"
#include "testing_gthr.hpp"
#include "testing_gthrz.hpp"
#include "testing_roti.hpp"
#include "testing_sctr.hpp"

// Level2
#include "testing_bsrmv.hpp"
#include "testing_bsrsv2.hpp"
#include "testing_csrsv2.hpp"
#include "testing_gemvi.hpp"
#include "testing_hybmv.hpp"

// Level3
#include "testing_bsrmm.hpp"
#include "testing_bsrsm2.hpp"
#include "testing_gemmi.hpp"

// Extra
#include "testing_csrgeam.hpp"
#include "testing_csrgemm.hpp"

// Precond
#include "testing_bsric02.hpp"
#include "testing_bsrilu02.hpp"
#include "testing_csric02.hpp"
#include "testing_csrilu02.hpp"
#include "testing_gpsv_interleaved_batch.hpp"
#include "testing_gtsv.hpp" // File should be renamed to testing_gtsv2.hpp
#include "testing_gtsv2_nopivot.hpp"
#include "testing_gtsv2_strided_batch.hpp"
#include "testing_gtsv_interleaved_batch.hpp"

// Conversion
#include "testing_bsr2csr.hpp"
#include "testing_coo2csr.hpp"
#include "testing_csr2bsr.hpp"
#include "testing_csr2coo.hpp"
#include "testing_csr2csc.hpp"
#include "testing_csr2csr_compress.hpp"
#include "testing_csr2gebsr.hpp"
#include "testing_csr2hyb.hpp"
#include "testing_gebsr2csr.hpp"
#include "testing_gebsr2gebsc.hpp"
#include "testing_gebsr2gebsr.hpp"
#include "testing_hyb2csr.hpp"

// Generic
#include "testing_dense_to_sparse_coo.hpp"
#include "testing_dense_to_sparse_csc.hpp"
#include "testing_dense_to_sparse_csr.hpp"
#include "testing_sddmm_coo.hpp"
#include "testing_sddmm_coo_aos.hpp"
#include "testing_sddmm_csc.hpp"
#include "testing_sddmm_csr.hpp"
#include "testing_sparse_to_dense_coo.hpp"
#include "testing_sparse_to_dense_csc.hpp"
#include "testing_sparse_to_dense_csr.hpp"
#include "testing_spmm_coo.hpp"
#include "testing_spmm_csc.hpp"
#include "testing_spmm_csr.hpp"
#include "testing_spmv_coo.hpp"
#include "testing_spmv_csr.hpp"
#include "testing_spmv_sell.hpp"
#include "testing_spsm_coo.hpp"
#include "testing_spsm_csc.hpp"
#include "testing_spsm_csr.hpp"
#include "testing_spsv_csc.hpp"
#include "testing_spsv_csr.hpp"

bool hipsparse_routine::is_routine_supported(hipsparse_routine::value_type FNAME)
{
    switch(FNAME)
    {
    // Level 1
    case axpyi:
        return routine_support::is_axpyi_supported();
    case doti:
        return routine_support::is_doti_supported();
    case dotci:
        return routine_support::is_dotci_supported();
    case gthr:
        return routine_support::is_gthr_supported();
    case gthrz:
        return routine_support::is_gthrz_supported();
    case roti:
        return routine_support::is_roti_supported();
    case sctr:
        return routine_support::is_sctr_supported();
    // Level 2
    case bsrsv2:
        return routine_support::is_bsrsv2_supported();
    case coomv:
        return routine_support::is_coomv_supported();
    case csrmv:
        return routine_support::is_csrmv_supported();
    case sellmv:
#if(!defined(CUDART_VERSION) || CUDART_VERSION > 12011)
        return true;
#else
        return false;
#endif
    case csrsv:
        return routine_support::is_csrsv_supported();
    case cscsv:
        return routine_support::is_cscsv_supported();
    case gemvi:
        return routine_support::is_gemvi_supported();
    case hybmv:
        return routine_support::is_hybmv_supported();
    // Level 3
    case bsrmm:
        return routine_support::is_bsrmm_supported();
    case bsrsm2:
        return routine_support::is_bsrsm2_supported();
    case coomm:
        return routine_support::is_coomm_supported();
    case cscmm:
        return routine_support::is_cscmm_supported();
    case csrmm:
        return routine_support::is_csrmm_supported();
    case coosm:
        return routine_support::is_coosm_supported();
    case csrsm:
        return routine_support::is_csrsm_supported();
    case cscsm:
        return routine_support::is_cscsm_supported();
    case gemmi:
        return routine_support::is_gemmi_supported();
    case sddmm_coo:
        return routine_support::is_sddmm_coo_supported();
    case sddmm_coo_aos:
        return routine_support::is_sddmm_coo_aos_supported();
    case sddmm_csc:
        return routine_support::is_sddmm_csc_supported();
    case sddmm_csr:
        return routine_support::is_sddmm_csr_supported();
    // Extra
    case csrgeam:
        return routine_support::is_csrgeam_supported();
    case csrgemm:
        return routine_support::is_csrgemm_supported();
    // Precond
    case bsric02:
        return routine_support::is_bsric02_supported();
    case bsrilu02:
        return routine_support::is_bsrilu02_supported();
    case csric02:
        return routine_support::is_csric02_supported();
    case csrilu02:
        return routine_support::is_csrilu02_supported();
    case gtsv2:
        return routine_support::is_gtsv2_supported();
    case gtsv2_nopivot:
        return routine_support::is_gtsv2_nopivot_supported();
    case gtsv2_strided_batch:
        return routine_support::is_gtsv2_strided_batch_supported();
    case gtsv_interleaved_batch:
        return routine_support::is_gtsv_interleaved_batch_supported();
    case gpsv_interleaved_batch:
        return routine_support::is_gpsv_interleaved_batch_supported();
    // Conversion
    case bsr2csr:
        return routine_support::is_bsr2csr_supported();
    case csr2coo:
        return routine_support::is_csr2coo_supported();
    case csr2csc:
        return routine_support::is_csr2csc_supported();
    case csr2hyb:
        return routine_support::is_csr2hyb_supported();
    case csr2bsr:
        return routine_support::is_csr2bsr_supported();
    case csr2gebsr:
        return routine_support::is_csr2gebsr_supported();
    case csr2csr_compress:
        return routine_support::is_csr2csr_compress_supported();
    case coo2csr:
        return routine_support::is_coo2csr_supported();
    case hyb2csr:
        return routine_support::is_hyb2csr_supported();
    case csr2dense:
        return routine_support::is_csr2dense_supported();
    case csc2dense:
        return routine_support::is_csc2dense_supported();
    case coo2dense:
        return routine_support::is_coo2dense_supported();
    case dense2csr:
        return routine_support::is_dense2csr_supported();
    case dense2csc:
        return routine_support::is_dense2csc_supported();
    case dense2coo:
        return routine_support::is_dense2coo_supported();
    case gebsr2csr:
        return routine_support::is_gebsr2csr_supported();
    case gebsr2gebsc:
        return routine_support::is_gebsr2gebsc_supported();
    case gebsr2gebsr:
        return routine_support::is_gebsr2gebsr_supported();
    }

    return false;
}

void hipsparse_routine::print_routine_support_info(hipsparse_routine::value_type FNAME)
{
    switch(FNAME)
    {
    // Level 1
    case axpyi:
        routine_support::print_axpyi_support_warning();
        break;
    case doti:
        routine_support::print_doti_support_warning();
        break;
    case dotci:
        routine_support::print_dotci_support_warning();
        break;
    case gthr:
        routine_support::print_gthr_support_warning();
        break;
    case gthrz:
        routine_support::print_gthrz_support_warning();
        break;
    case roti:
        routine_support::print_roti_support_warning();
        break;
    case sctr:
        routine_support::print_sctr_support_warning();
        break;
    // Level 2
    case bsrsv2:
        routine_support::print_bsrsv2_support_warning();
        break;
    case coomv:
        routine_support::print_coomv_support_warning();
        break;
    case csrmv:
        routine_support::print_csrmv_support_warning();
        break;
    case sellmv:
        std::cerr << "sellmv requires rocSPARSE or CUDA newer than 12.1.1" << std::endl;
        break;
    case csrsv:
        routine_support::print_csrsv_support_warning();
        break;
    case cscsv:
        routine_support::print_cscsv_support_warning();
        break;
    case gemvi:
        routine_support::print_gemvi_support_warning();
        break;
    case hybmv:
        routine_support::print_hybmv_support_warning();
        break;
    // Level 3
    case bsrmm:
        routine_support::print_bsrmm_support_warning();
        break;
    case bsrsm2:
        routine_support::print_bsrsm2_support_warning();
        break;
    case coomm:
        routine_support::print_coomm_support_warning();
        break;
    case cscmm:
        routine_support::print_cscmm_support_warning();
        break;
    case csrmm:
        routine_support::print_csrmm_support_warning();
        break;
    case coosm:
        routine_support::print_coosm_support_warning();
        break;
    case csrsm:
        routine_support::print_csrsm_support_warning();
        break;
    case cscsm:
        routine_support::print_cscsm_support_warning();
        break;
    case gemmi:
        routine_support::print_gemmi_support_warning();
        break;
    case sddmm_coo:
        routine_support::print_sddmm_coo_support_warning();
        break;
    case sddmm_coo_aos:
        routine_support::print_sddmm_coo_aos_support_warning();
        break;
    case sddmm_csc:
        routine_support::print_sddmm_csc_support_warning();
        break;
    case sddmm_csr:
        routine_support::print_sddmm_csr_support_warning();
        break;
    // Extra
    case csrgeam:
        routine_support::print_csrgeam_support_warning();
        break;
    case csrgemm:
        routine_support::print_csrgemm_support_warning();
        break;
    // Precond
    case bsric02:
        routine_support::print_bsric02_support_warning();
        break;
    case bsrilu02:
        routine_support::print_bsrilu02_support_warning();
        break;
    case csric02:
        routine_support::print_csric02_support_warning();
        break;
    case csrilu02:
        routine_support::print_csrilu02_support_warning();
        break;
    case gtsv2:
        routine_support::print_gtsv2_support_warning();
        break;
    case gtsv2_nopivot:
        routine_support::print_gtsv2_nopivot_support_warning();
        break;
    case gtsv2_strided_batch:
        routine_support::print_gtsv2_strided_batch_support_warning();
        break;
    case gtsv_interleaved_batch:
        routine_support::print_gtsv_interleaved_batch_support_warning();
        break;
    case gpsv_interleaved_batch:
        routine_support::print_gpsv_interleaved_batch_support_warning();
        break;
    // Conversion
    case bsr2csr:
        routine_support::print_bsr2csr_support_warning();
        break;
    case csr2coo:
        routine_support::print_csr2coo_support_warning();
        break;
    case csr2csc:
        routine_support::print_csr2csc_support_warning();
        break;
    case csr2hyb:
        routine_support::print_csr2hyb_support_warning();
        break;
    case csr2bsr:
        routine_support::print_csr2bsr_support_warning();
        break;
    case csr2gebsr:
        routine_support::print_csr2gebsr_support_warning();
        break;
    case csr2csr_compress:
        routine_support::print_csr2csr_compress_support_warning();
        break;
    case coo2csr:
        routine_support::print_coo2csr_support_warning();
        break;
    case hyb2csr:
        routine_support::print_hyb2csr_support_warning();
        break;
    case csr2dense:
        routine_support::print_csr2dense_support_warning();
        break;
    case csc2dense:
        routine_support::print_csc2dense_support_warning();
        break;
    case coo2dense:
        routine_support::print_coo2dense_support_warning();
        break;
    case dense2csr:
        routine_support::print_dense2csr_support_warning();
        break;
    case dense2csc:
        routine_support::print_dense2csc_support_warning();
        break;
    case dense2coo:
        routine_support::print_dense2coo_support_warning();
        break;
    case gebsr2csr:
        routine_support::print_gebsr2csr_support_warning();
        break;
    case gebsr2gebsc:
        routine_support::print_gebsr2gebsc_support_warning();
        break;
    case gebsr2gebsr:
        routine_support::print_gebsr2gebsr_support_warning();
        break;
    }
}

// Select a compiled specialization for the routine's operand types.
template <typename... Ts>
struct hipsparse_routine::select_dispatch
{
    using call_type = bool (hipsparse_routine::*)(const Arguments&) const;

    call_type operator()(const Arguments&) const
    {
        if constexpr(sizeof...(Ts) == 1) // The dispatcher returns TEST<void> for invalid types.
            return nullptr;
        else
            return &hipsparse_routine::dispatch_call<Ts...>;
    }
};

// The benchmark call signature has two index slots, but COO uses only I.
template <typename I, typename A, typename Input, typename Output, typename T>
struct hipsparse_routine::select_dispatch<I, A, Input, Output, T>
    : select_dispatch<I, I, A, Input, Output, T>
{
};

template <typename I, typename J, typename T>
struct hipsparse_routine::select_dispatch<I, J, T> : select_dispatch<I, J, T, T, T, T>
{
};

hipsparseStatus_t hipsparse_routine::dispatch(const Arguments& arg) const
{
    if(!is_routine_supported(value))
    {
        print_routine_support_info(value);
        return HIPSPARSE_STATUS_INVALID_VALUE;
    }

    select_dispatch<void>::call_type call           = nullptr;
    bool                             matrix_product = false;
    switch(value)
    {
    case coomv:
        call = hipsparse_iaxyt_spmv_dispatch<select_dispatch>(arg);
        break;
    case csrmv:
    case sellmv:
        call = hipsparse_ijaxyt_spmv_dispatch<select_dispatch>(arg);
        break;
    case coomm:
        matrix_product = true;
        call           = hipsparse_iabct_spmm_dispatch<select_dispatch>(arg);
        break;
    case cscmm:
    case csrmm:
        matrix_product = true;
        call           = hipsparse_ijabct_spmm_dispatch<select_dispatch>(arg);
        break;
    case sddmm_coo:
    case sddmm_coo_aos:
        matrix_product = true;
        call           = hipsparse_iabct_sddmm_dispatch<select_dispatch>(arg);
        break;
    case sddmm_csc:
    case sddmm_csr:
        matrix_product = true;
        call           = hipsparse_ijabct_sddmm_dispatch<select_dispatch>(arg);
        break;
    default:
        if(arg.a_type == arg.compute_type && arg.x_type == arg.compute_type
           && arg.y_type == arg.compute_type && arg.b_type == arg.compute_type
           && arg.c_type == arg.compute_type)
            call = hipsparse_ijt_dispatch<select_dispatch>(arg);
        break;
    }

    if(call && (this->*call)(arg))
        return HIPSPARSE_STATUS_SUCCESS;

    std::cerr << "Unsupported type combination for " << to_string()
              << ": index_type_I=" << hipsparse_indextype2string(arg.index_type_I)
              << ", index_type_J=" << hipsparse_indextype2string(arg.index_type_J)
              << ", a_type=" << hipsparse_datatype2string(arg.a_type)
              << ", b_type=" << hipsparse_datatype2string(arg.b_type)
              << ", c_type=" << hipsparse_datatype2string(arg.c_type)
              << ", x_type=" << hipsparse_datatype2string(arg.x_type)
              << ", y_type=" << hipsparse_datatype2string(arg.y_type)
              << ", compute_type=" << hipsparse_datatype2string(arg.compute_type) << std::endl;
    if(matrix_product && arg.compute_type == HIP_R_16F)
        std::cerr << "For FP16 storage with FP32 compute, omit --precision and use "
                     "--a_type f16_r --b_type f16_r --c_type f16_r --compute_type f32_r\n";
    return HIPSPARSE_STATUS_INVALID_VALUE;
}

template <typename I, typename J, typename A, typename Input, typename Output, typename T>
bool hipsparse_routine::dispatch_call(const Arguments& arg) const
{
    switch(value)
    {
    case coomv:
        testing_spmv_coo<I, A, Input, Output, T>(arg);
        return true;
    case csrmv:
        testing_spmv_csr<I, J, A, Input, Output, T>(arg);
        return true;
    case sellmv:
        testing_spmv_sell<I, J, A, Input, Output, T>(arg);
        return true;
    default:
        break;
    }

    if constexpr(std::is_same_v<A, Input>)
    {
        using B = Input;
        using C = Output;
        switch(value)
        {
        case coomm:
            testing_spmm_coo<I, A, B, C, T>(arg);
            return true;
        case cscmm:
            testing_spmm_csc<I, J, A, B, C, T>(arg);
            return true;
        case csrmm:
            testing_spmm_csr<I, J, A, B, C, T>(arg);
            return true;
        default:
            break;
        }

        if constexpr(!std::is_same_v<A, int8_t>)
        {
            switch(value)
            {
            case sddmm_coo:
                testing_sddmm_coo<I, A, B, C, T>(arg);
                return true;
            case sddmm_coo_aos:
                testing_sddmm_coo_aos<I, A, B, C, T>(arg);
                return true;
            case sddmm_csc:
                testing_sddmm_csc<I, J, A, B, C, T>(arg);
                return true;
            case sddmm_csr:
                testing_sddmm_csr<I, J, A, B, C, T>(arg);
                return true;
            default:
                break;
            }
        }
    }

    // The remaining routines require uniform data and compute types.
    if constexpr(std::is_same_v<A, T> && std::is_same_v<Input, T> && std::is_same_v<Output, T>)
    {
        switch(value)
        {
        case csrsv:
            testing_spsv_csr<I, J, T>(arg);
            return true;
        case cscsv:
            testing_spsv_csc<I, J, T>(arg);
            return true;
        case coosm:
            testing_spsm_coo<I, T>(arg);
            return true;
        case csrsm:
            testing_spsm_csr<I, J, T>(arg);
            return true;
        case cscsm:
            testing_spsm_csc<I, J, T>(arg);
            return true;
        case csr2dense:
            testing_sparse_to_dense_csr<I, J, T>(arg);
            return true;
        case csc2dense:
            testing_sparse_to_dense_csc<I, J, T>(arg);
            return true;
        case coo2dense:
            testing_sparse_to_dense_coo<I, T>(arg);
            return true;
        case dense2csr:
            testing_dense_to_sparse_csr<I, J, T>(arg);
            return true;
        case dense2csc:
            testing_dense_to_sparse_csc<I, J, T>(arg);
            return true;
        case dense2coo:
            testing_dense_to_sparse_coo<I, T>(arg);
            return true;
        default:
            break;
        }

        // Legacy routines have fixed 32-bit indices.
        if constexpr(std::is_same_v<I, int32_t>)
        {
            switch(value)
            {
            case axpyi:
                testing_axpyi<T>(arg);
                return true;
            case doti:
                testing_doti<T>(arg);
                return true;
            case dotci:
                if constexpr(std::is_same_v<T, float> || std::is_same_v<T, double>)
                    testing_doti<T>(arg);
                else
                    testing_dotci<T>(arg);
                return true;
            case gthr:
                testing_gthr<T>(arg);
                return true;
            case gthrz:
                testing_gthrz<T>(arg);
                return true;
            case roti:
                if constexpr(std::is_same_v<T, float> || std::is_same_v<T, double>)
                {
                    testing_roti<T>(arg);
                    return true;
                }
                return false;
            case sctr:
                testing_sctr<T>(arg);
                return true;
            case bsrsv2:
                testing_bsrsv2<T>(arg);
                return true;
            case gemvi:
                testing_gemvi<T>(arg);
                return true;
            case hybmv:
                testing_hybmv<T>(arg);
                return true;
            case bsrmm:
                testing_bsrmm<T>(arg);
                return true;
            case bsrsm2:
                testing_bsrsm2<T>(arg);
                return true;
            case gemmi:
                testing_gemmi<T>(arg);
                return true;
            case csrgeam:
                testing_csrgeam<T>(arg);
                return true;
            case csrgemm:
                testing_csrgemm<T>(arg);
                return true;
            case bsric02:
                testing_bsric02<T>(arg);
                return true;
            case bsrilu02:
                testing_bsrilu02<T>(arg);
                return true;
            case csric02:
                testing_csric02<T>(arg);
                return true;
            case csrilu02:
                testing_csrilu02<T>(arg);
                return true;
            case gtsv2:
                testing_gtsv2<T>(arg);
                return true;
            case gtsv2_nopivot:
                testing_gtsv2_nopivot<T>(arg);
                return true;
            case gtsv2_strided_batch:
                testing_gtsv2_strided_batch<T>(arg);
                return true;
            case gtsv_interleaved_batch:
                testing_gtsv_interleaved_batch<T>(arg);
                return true;
            case gpsv_interleaved_batch:
                testing_gpsv_interleaved_batch<T>(arg);
                return true;
            case bsr2csr:
                testing_bsr2csr<T>(arg);
                return true;
            case csr2coo:
                testing_csr2coo<T>(arg);
                return true;
            case csr2csc:
                testing_csr2csc<T>(arg);
                return true;
            case csr2hyb:
                testing_csr2hyb<T>(arg);
                return true;
            case csr2bsr:
                testing_csr2bsr<T>(arg);
                return true;
            case csr2gebsr:
                testing_csr2gebsr<T>(arg);
                return true;
            case csr2csr_compress:
                testing_csr2csr_compress<T>(arg);
                return true;
            case coo2csr:
                testing_coo2csr<T>(arg);
                return true;
            case hyb2csr:
                testing_hyb2csr<T>(arg);
                return true;
            case gebsr2csr:
                testing_gebsr2csr<T>(arg);
                return true;
            case gebsr2gebsc:
                testing_gebsr2gebsc<T>(arg);
                return true;
            case gebsr2gebsr:
                testing_gebsr2gebsr<T>(arg);
                return true;
            default:
                break;
            }
        }
    }
    return false;
}
