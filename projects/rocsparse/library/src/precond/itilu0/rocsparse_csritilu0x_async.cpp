/*! \file */
/* ************************************************************************
 * Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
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

#include "../conversion/rocsparse_csr2csc.hpp"
#include "../conversion/rocsparse_identity.hpp"
#include "common.hpp"
#include "rocsparse_common.hpp"
#include "rocsparse_csritilu0x_driver.hpp"
#include <iomanip>

namespace rocsparse
{

    template <int BLOCKSIZE, int WFSIZE, typename T, typename I, typename J>
    // Async (in-place) sweep: L/U/D factor arrays (lval_/uval_/dval_) are read by some
    // threads while written by others within the same launch, so they must NOT be
    // __restrict__ (clang lowers it to LLVM noalias, which excludes other-thread writes
    // and would let the compiler serve stale cross-thread reads).
    // skipped_ (may be null) is set when an update is skipped because it is inf or NaN.
    ROCSPARSE_KERNEL(BLOCKSIZE) void kernel_correction_no_norm(const J m_,
                                                               const I nnz_,
                                                               const I* __restrict__ ptr_begin_,
                                                               const I* __restrict__ ptr_end_,
                                                               const J* __restrict__ ind_,
                                                               const T* __restrict__ val_,
                                                               const rocsparse_index_base base_,

                                                               const I* __restrict__ lptr_begin_,
                                                               const I* __restrict__ lptr_end_,
                                                               const J* __restrict__ lind_,
                                                               T*                         lval_,
                                                               const rocsparse_index_base lbase_,

                                                               const I* __restrict__ uptr_begin_,
                                                               const I* __restrict__ uptr_end_,
                                                               const J* __restrict__ uind_,
                                                               T*                         uval_,
                                                               const rocsparse_index_base ubase_,
                                                               T*                         dval_,
                                                               J*                         skipped_)

    {
        static_assert(WFSIZE > 0 && (WFSIZE & (WFSIZE - 1)) == 0, "WFSIZE must be a power of two.");
        static_assert(BLOCKSIZE > 0, "BLOCKSIZE must be positive.");
        static_assert(BLOCKSIZE % WFSIZE == 0, "BLOCKSIZE must be a multiple of WFSIZE.");
        static constexpr uint32_t nid = BLOCKSIZE / WFSIZE;
        const J                   lid = hipThreadIdx_x & (WFSIZE - 1);
        const J                   wid = hipThreadIdx_x / WFSIZE;

        const J row0 = BLOCKSIZE * hipBlockIdx_x + wid;
        if(row0 < m_)
        {
            for(J row = row0; row < BLOCKSIZE * (hipBlockIdx_x + 1); row += nid)
            {
                if(row < m_)
                {
                    const J nl     = lptr_end_[row] - lptr_begin_[row];
                    const I lshift = lptr_begin_[row] - lbase_;
                    const I begin  = ((ptr_begin_[row] - base_) + lid);
                    const I end    = (ptr_end_[row] - base_);

                    for(I k = begin; k < end; k += WFSIZE)
                    {
                        const J    col    = ind_[k] - base_;
                        const I    ushift = uptr_begin_[col] - ubase_;
                        const bool in_L   = (row > col);
                        const bool in_U   = (row < col);
                        const J    nu     = uptr_end_[col] - uptr_begin_[col];
                        J          i = 0, j = 0;
                        T          sum = rocsparse::sparse_dotproduct(nl,
                                                             lind_ + lshift,
                                                             lval_ + lshift,
                                                             lbase_,
                                                             nu,
                                                             uind_ + ushift,
                                                             uval_ + ushift,
                                                             ubase_,
                                                             i,
                                                             j);

                        T s = val_[k] - sum;
                        if(in_L)
                        {
                            s /= dval_[col];
                        }

                        if(j < nu)
                        {
                            for(J h = j; h < nu; ++h)
                            {
                                if((uind_[ushift + h] - ubase_) == row)
                                {
                                    sum += uval_[ushift + h];
                                    break;
                                }
                            }
                        }
                        else if(i < nl)
                        {
                            for(J h = i; h < nl; ++h)
                            {
                                if((lind_[lshift + h] - lbase_) == col)
                                {
                                    sum += lval_[lshift + h] * dval_[col];
                                    break;
                                }
                            }
                        }

                        if(row == col)
                        {
                            sum += dval_[col];
                        }

                        //
                        // Assign.
                        //
                        auto ss = std::abs(s);
                        if(!std::isinf(ss) && !std::isnan(ss))
                        {
                            if(in_L)
                            {
                                for(J h = i; h < nl; ++h)
                                {
                                    if((lind_[lshift + h] - lbase_) == col)
                                    {
                                        lval_[lshift + h] = s;
                                        break;
                                    }
                                }
                            }
                            else if(in_U)
                            {
                                for(J h = j; h < nu; ++h)
                                {
                                    if((uind_[ushift + h] - ubase_) == row)
                                    {
                                        uval_[ushift + h] = s;
                                        break;
                                    }
                                }
                            }
                            else
                            {
                                dval_[col] = s;
                            }
                        }
                        else if(skipped_ != nullptr)
                        {
                            *skipped_ = 1;
                        }
                    }
                }
            }
        }
    }

    template <uint32_t BLOCKSIZE,
              uint32_t WFSIZE,
              typename T,
              typename I,
              typename J,
              typename... P>
    static void
        kernel_correction_no_norm_launch(dim3& blocks_, dim3& threads_, hipStream_t stream_, P... p)
    {
        THROW_IF_HIPLAUNCHKERNELGGL_ERROR(
            (rocsparse::kernel_correction_no_norm<BLOCKSIZE, WFSIZE, T, I, J>),
            blocks_,
            threads_,
            0,
            stream_,
            p...);
    }

    template <uint32_t BLOCKSIZE, typename T, typename I, typename J, typename... P>
    static void kernel_correction_no_norm_dispatch(
        J m_, J mean_nnz_per_row_, int wavefront_size, hipStream_t stream_, P... p)
    {
        dim3 blocks((m_ - 1) / BLOCKSIZE + 1);
        dim3 threads(BLOCKSIZE);
        if(mean_nnz_per_row_ <= 2)
        {
            rocsparse::kernel_correction_no_norm_launch<BLOCKSIZE, 1, T, I, J>(
                blocks, threads, stream_, p...);
        }
        else if(mean_nnz_per_row_ <= 4)
        {
            rocsparse::kernel_correction_no_norm_launch<BLOCKSIZE, 2, T, I, J>(
                blocks, threads, stream_, p...);
        }
        else if(mean_nnz_per_row_ <= 8)
        {
            rocsparse::kernel_correction_no_norm_launch<BLOCKSIZE, 4, T, I, J>(
                blocks, threads, stream_, p...);
        }
        else if(mean_nnz_per_row_ <= 16)
        {
            rocsparse::kernel_correction_no_norm_launch<BLOCKSIZE, 8, T, I, J>(
                blocks, threads, stream_, p...);
        }
        else if(mean_nnz_per_row_ <= 32)
        {
            rocsparse::kernel_correction_no_norm_launch<BLOCKSIZE, 16, T, I, J>(
                blocks, threads, stream_, p...);
        }
        else if(mean_nnz_per_row_ <= 64)
        {
            rocsparse::kernel_correction_no_norm_launch<BLOCKSIZE, 32, T, I, J>(
                blocks, threads, stream_, p...);
        }
        else
        {
            if(wavefront_size == 32)
            {
                rocsparse::kernel_correction_no_norm_launch<BLOCKSIZE, 32, T, I, J>(
                    blocks, threads, stream_, p...);
            }
            else if(wavefront_size == 64)
            {
                rocsparse::kernel_correction_no_norm_launch<BLOCKSIZE, 64, T, I, J>(
                    blocks, threads, stream_, p...);
            }
        }
    }

    template <int BLOCKSIZE, int WFSIZE, typename T, typename I, typename J>
    // Async (in-place) sweep: see note above kernel_correction_no_norm; lval_/uval_/dval_
    // are exchanged across threads and therefore must not be __restrict__.
    ROCSPARSE_KERNEL(BLOCKSIZE) void kernel_correction(const J m_,
                                                       const I nnz_,
                                                       const I* __restrict__ ptr_begin_,
                                                       const I* __restrict__ ptr_end_,
                                                       const J* __restrict__ ind_,
                                                       const T* __restrict__ val_,
                                                       const rocsparse_index_base base_,

                                                       const I* __restrict__ lptr_begin_,
                                                       const I* __restrict__ lptr_end_,
                                                       const J* __restrict__ lind_,
                                                       T*                         lval_,
                                                       const rocsparse_index_base lbase_,

                                                       const I* __restrict__ uptr_begin_,
                                                       const I* __restrict__ uptr_end_,
                                                       const J* __restrict__ uind_,
                                                       T*                         uval_,
                                                       const rocsparse_index_base ubase_,
                                                       T*                         dval_,
                                                       floating_data_t<T>*        nrm_,
                                                       const floating_data_t<T>*  nrm0_,
                                                       J*                         skipped_)

    {
        static_assert(WFSIZE > 0 && (WFSIZE & (WFSIZE - 1)) == 0, "WFSIZE must be a power of two.");
        static_assert(BLOCKSIZE > 0, "BLOCKSIZE must be positive.");
        static_assert(BLOCKSIZE % WFSIZE == 0, "BLOCKSIZE must be a multiple of WFSIZE.");
        floating_data_t<T> nrm = 0;
        __shared__ floating_data_t<T> sdata[BLOCKSIZE / WFSIZE];

        static constexpr uint32_t nid = BLOCKSIZE / WFSIZE;
        const J                   lid = hipThreadIdx_x & (WFSIZE - 1);
        const J                   wid = hipThreadIdx_x / WFSIZE;

        const J row0 = BLOCKSIZE * hipBlockIdx_x + wid;
        if(row0 < m_)
        {
            for(J row = row0; row < BLOCKSIZE * (hipBlockIdx_x + 1); row += nid)
            {
                if(row < m_)
                {
                    const J nl     = lptr_end_[row] - lptr_begin_[row];
                    const I lshift = lptr_begin_[row] - lbase_;
                    const I begin  = ((ptr_begin_[row] - base_) + lid);
                    const I end    = (ptr_end_[row] - base_);

                    for(I k = begin; k < end; k += WFSIZE)
                    {
                        const J    col    = ind_[k] - base_;
                        const I    ushift = uptr_begin_[col] - ubase_;
                        const bool in_L   = (row > col);
                        const bool in_U   = (row < col);
                        const J    nu     = uptr_end_[col] - uptr_begin_[col];
                        J          i = 0, j = 0;
                        T          sum = rocsparse::sparse_dotproduct(nl,
                                                             lind_ + lshift,
                                                             lval_ + lshift,
                                                             lbase_,
                                                             nu,
                                                             uind_ + ushift,
                                                             uval_ + ushift,
                                                             ubase_,
                                                             i,
                                                             j);

                        T s = val_[k] - sum;
                        if(in_L)
                        {
                            s /= dval_[col];
                        }

                        if(j < nu)
                        {
                            for(J h = j; h < nu; ++h)
                            {
                                if((uind_[ushift + h] - ubase_) == row)
                                {
                                    sum += uval_[ushift + h];
                                    break;
                                }
                            }
                        }
                        else if(i < nl)
                        {
                            for(J h = i; h < nl; ++h)
                            {
                                if((lind_[lshift + h] - lbase_) == col)
                                {
                                    sum += lval_[lshift + h] * dval_[col];
                                    break;
                                }
                            }
                        }

                        if(row == col)
                        {
                            sum += dval_[col];
                        }

                        {
                            auto tmp = std::abs(val_[k] - sum);
                            if(!std::isinf(tmp) && !std::isnan(tmp))
                            {
                                nrm = (nrm > tmp) ? nrm : tmp;
                            }
                        }

                        //
                        // Assign.
                        //
                        auto ss = std::abs(s);
                        if(!std::isinf(ss) && !std::isnan(ss))
                        {
                            if(in_L)
                            {
                                for(J h = i; h < nl; ++h)
                                {
                                    if((lind_[lshift + h] - lbase_) == col)
                                    {
                                        lval_[lshift + h] = s;
                                        break;
                                    }
                                }
                            }
                            else if(in_U)
                            {
                                for(J h = j; h < nu; ++h)
                                {
                                    if((uind_[ushift + h] - ubase_) == row)
                                    {
                                        uval_[ushift + h] = s;
                                        break;
                                    }
                                }
                            }
                            else
                            {
                                dval_[col] = s;
                            }
                        }
                        else if(skipped_ != nullptr)
                        {
                            *skipped_ = 1;
                        }
                    }
                }
            }
        }

        rocsparse::wfreduce_max<WFSIZE>(&nrm);
        if(lid == (WFSIZE - 1))
            sdata[wid] = nrm;
        __syncthreads();
        rocsparse::blockreduce_max<BLOCKSIZE / WFSIZE>(hipThreadIdx_x, sdata);
        if(hipThreadIdx_x == 0)
        {
            rocsparse::atomic_max(nrm_, sdata[0] / nrm0_[0]);
        }
    }

    template <uint32_t BLOCKSIZE,
              uint32_t WFSIZE,
              typename T,
              typename I,
              typename J,
              typename... P>
    static void kernel_correction_launch(dim3& blocks_, dim3& threads_, hipStream_t stream_, P... p)
    {
        THROW_IF_HIPLAUNCHKERNELGGL_ERROR(
            (rocsparse::kernel_correction<BLOCKSIZE, WFSIZE, T, I, J>),
            blocks_,
            threads_,
            0,
            stream_,
            p...);
    }

    template <uint32_t BLOCKSIZE, typename T, typename I, typename J, typename... P>
    static void kernel_correction_dispatch(
        J m_, J mean_nnz_per_row_, int wavefront_size, hipStream_t stream_, P... p)
    {
        dim3 blocks((m_ - 1) / BLOCKSIZE + 1);
        dim3 threads(BLOCKSIZE);
        if(mean_nnz_per_row_ <= 2)
        {
            rocsparse::kernel_correction_launch<BLOCKSIZE, 1, T, I, J>(
                blocks, threads, stream_, p...);
        }
        else if(mean_nnz_per_row_ <= 4)
        {
            rocsparse::kernel_correction_launch<BLOCKSIZE, 2, T, I, J>(
                blocks, threads, stream_, p...);
        }
        else if(mean_nnz_per_row_ <= 8)
        {
            rocsparse::kernel_correction_launch<BLOCKSIZE, 4, T, I, J>(
                blocks, threads, stream_, p...);
        }
        else if(mean_nnz_per_row_ <= 16)
        {
            rocsparse::kernel_correction_launch<BLOCKSIZE, 8, T, I, J>(
                blocks, threads, stream_, p...);
        }
        else if(mean_nnz_per_row_ <= 32)
        {
            rocsparse::kernel_correction_launch<BLOCKSIZE, 16, T, I, J>(
                blocks, threads, stream_, p...);
        }
        else if(mean_nnz_per_row_ <= 64)
        {
            rocsparse::kernel_correction_launch<BLOCKSIZE, 32, T, I, J>(
                blocks, threads, stream_, p...);
        }
        else
        {
            if(wavefront_size == 32)
            {
                rocsparse::kernel_correction_launch<BLOCKSIZE, 32, T, I, J>(
                    blocks, threads, stream_, p...);
            }
            else if(wavefront_size == 64)
            {
                rocsparse::kernel_correction_launch<BLOCKSIZE, 64, T, I, J>(
                    blocks, threads, stream_, p...);
            }
        }
    }
}

template <>
struct rocsparse::csritilu0x_driver_t<rocsparse_itilu0_alg_async_split>
{
private:
    static constexpr int BLOCKSIZE = 1024;

public:
    template <typename T, typename J>
    struct history
    {
        static rocsparse_status run(rocsparse_handle handle_,
                                    J* __restrict__ niter_,
                                    T* __restrict__ data_,
                                    size_t buffer_size_,
                                    void* __restrict__ buffer_)
        {
            RETURN_IF_ROCSPARSE_ERROR((
                rocsparse::csritilu0x_driver_t<rocsparse_itilu0_alg_sync_split>::history<T, J>::run(
                    handle_, niter_, data_, buffer_size_, buffer_)));
            return rocsparse_status_success;
        }
    };

    template <typename I, typename J>
    struct buffer_size
    {
        static rocsparse_status run(rocsparse_handle handle_,
                                    J                options_,
                                    J                nmaxiter_,
                                    J                m_,
                                    I                nnz_,
                                    const I* __restrict__ ptr_begin_,
                                    const I* __restrict__ ptr_end_,
                                    const J* __restrict__ ind_,
                                    rocsparse_index_base base_,
                                    rocsparse_diag_type  ldiag_type_,
                                    rocsparse_direction  ldir_,
                                    rocsparse_diag_type  udiag_type_,
                                    rocsparse_direction  udir_,
                                    rocsparse_datatype   datatype_,
                                    size_t* __restrict__ buffer_size_)
        {

            // Quick return if possible
            if(m_ == 0)
            {
                *buffer_size_ = 0;
                return rocsparse_status_success;
            }

            if(nnz_ == 0)
            {
                *buffer_size_ = 0;
                return rocsparse_status_success;
            }

            //
            //
            // GET OPTIONS.
            //
            //
            size_t buffer_size = 0;
            size_t datasizeof  = 0;

            size_t size_convergence_info;
            switch(datatype_)
            {
            case rocsparse_datatype_f32_c:
            case rocsparse_datatype_f32_r:
            {
                datasizeof = (datatype_ == rocsparse_datatype_f32_c)
                                 ? sizeof(rocsparse_float_complex)
                                 : sizeof(float);
                size_convergence_info
                    = rocsparse::itilu0x_convergence_info_t<float, J>::size(nmaxiter_, options_);
                break;
            }
            case rocsparse_datatype_f64_c:
            case rocsparse_datatype_f64_r:
            {
                datasizeof = (datatype_ == rocsparse_datatype_f64_c)
                                 ? sizeof(rocsparse_double_complex)
                                 : sizeof(double);
                size_convergence_info
                    = rocsparse::itilu0x_convergence_info_t<double, J>::size(nmaxiter_, options_);
                break;
            }
            case rocsparse_datatype_i8_r:
            case rocsparse_datatype_u8_r:
            case rocsparse_datatype_i32_r:
            case rocsparse_datatype_u32_r:
            case rocsparse_datatype_f16_r:
            case rocsparse_datatype_bf16_r:
            {
                RETURN_IF_ROCSPARSE_ERROR(rocsparse_status_not_implemented);
            }
            }
            buffer_size += size_convergence_info;

            //
            // The sweep updates L, U and D in place: the correction norm needs a copy of
            // them from before the sweep. L and U are the strictly triangular parts of A
            // and rocsparse_csritilu0_preprocess requires every diagonal entry, so the copy
            // has nnz entries (the compute checks the actual size).
            //
            if((options_ & rocsparse_itilu0_option_compute_nrm_correction) > 0)
            {
                buffer_size = rocsparse::align_size(buffer_size);
                buffer_size += datasizeof * static_cast<size_t>(nnz_);
            }

            *buffer_size_ = buffer_size;
            return rocsparse_status_success;
        }
    };

    template <typename I, typename J>
    struct preprocess
    {

        static rocsparse_status run(rocsparse_handle handle_,
                                    J                options_,
                                    J                nmaxiter_,
                                    J                m_,
                                    I                nnz_,
                                    const I* __restrict__ ptr_begin_,
                                    const I* __restrict__ ptr_end_,
                                    const J* __restrict__ ind_,
                                    rocsparse_index_base base_,
                                    rocsparse_diag_type  ldiag_type_,
                                    rocsparse_direction  ldir_,
                                    I                    lnnz_,
                                    const I* __restrict__ lptr_begin_,
                                    const I* __restrict__ lptr_end_,
                                    const J* __restrict__ lind_,
                                    rocsparse_index_base lbase_,
                                    rocsparse_diag_type  udiag_type_,
                                    rocsparse_direction  udir_,
                                    I                    unnz_,
                                    const I* __restrict__ uptr_begin_,
                                    const I* __restrict__ uptr_end_,
                                    const J* __restrict__ uind_,

                                    rocsparse_index_base ubase_,
                                    rocsparse_datatype   datatype_,
                                    size_t               buffer_size_,
                                    void* __restrict__ buffer_)
        {
            return rocsparse_status_success;
        };
    };

    template <typename T, typename I, typename J>
    struct compute
    {
        static rocsparse_status run(rocsparse_handle handle_,
                                    J                options_,
                                    J* __restrict__ nmaxiter_,
                                    J                  nfreeiter_,
                                    floating_data_t<T> tol_,
                                    J                  m_,
                                    I                  nnz_,
                                    const I* __restrict__ ptr_begin_,
                                    const I* __restrict__ ptr_end_,
                                    const J* __restrict__ ind_,
                                    const T* __restrict__ val_,
                                    rocsparse_index_base base_,
                                    rocsparse_diag_type  ldiag_type_,
                                    rocsparse_direction  ldir_,
                                    I                    lnnz_,
                                    const I* __restrict__ lptr_begin_,
                                    const I* __restrict__ lptr_end_,
                                    const J* __restrict__ lind_,
                                    T*                   lval_,
                                    rocsparse_index_base lbase_,
                                    rocsparse_diag_type  udiag_type_,
                                    rocsparse_direction  udir_,
                                    I                    unnz_,
                                    const I* __restrict__ uptr_begin_,
                                    const I* __restrict__ uptr_end_,
                                    const J* __restrict__ uind_,

                                    T*                   uval_,
                                    rocsparse_index_base ubase_,
                                    T*                   dval_,
                                    size_t               buffer_size_,
                                    void* __restrict__ buffer_)
        {
            hipStream_t stream  = handle_->stream;
            const bool  verbose = (options_ & rocsparse_itilu0_option_verbose) > 0;
            const bool  compute_nrm_corr
                = (options_ & rocsparse_itilu0_option_compute_nrm_correction) > 0;
            const bool compute_nrm_residual
                = (options_ & rocsparse_itilu0_option_compute_nrm_residual) > 0;
            const bool stopping_criteria
                = (options_ & rocsparse_itilu0_option_stopping_criteria) > 0;
            const bool convergence_history
                = (options_ & rocsparse_itilu0_option_convergence_history) > 0;

            const I nmaxiter = nmaxiter_[0];

            const I mean = rocsparse::max(nnz_ / m_, static_cast<I>(1));

            //
            // The copy of L, U and D for the correction norm follows the convergence info.
            // Check that it fits before the convergence info is written.
            //
            const size_t offset_prev = rocsparse::align_size(
                rocsparse::itilu0x_convergence_info_t<floating_data_t<T>, J>::size(nmaxiter,
                                                                                   options_));
            if(compute_nrm_corr)
            {
                RETURN_WITH_MESSAGE_IF_ROCSPARSE_ERROR(
                    (buffer_size_
                     < offset_prev + sizeof(T) * (static_cast<size_t>(lnnz_) + unnz_ + m_))
                        ? rocsparse_status_invalid_size
                        : rocsparse_status_success,
                    "the buffer is too small for rocsparse_itilu0_option_compute_nrm_correction; "
                    "query the buffer size with the same options");
            }

            //
            // Initialize the convergence info.
            //
            rocsparse::itilu0x_convergence_info_t<floating_data_t<T>, J> setup;

            setup.init(handle_, buffer_, nmaxiter, options_);

            floating_data_t<T>* p_nrm_matrix
                = (compute_nrm_residual || compute_nrm_corr) ? setup.info.nrm_matrix : nullptr;
            floating_data_t<T>* p_nrm_residual
                = (compute_nrm_residual) ? setup.info.nrm_residual : nullptr;
            floating_data_t<T>* p_nrm_corr = (compute_nrm_corr) ? setup.info.nrm_corr : nullptr;
            J*                  p_iter     = setup.info.iter;
            floating_data_t<T>* log_mxcorr = (compute_nrm_corr) ? setup.log_mxcorr : nullptr;
            floating_data_t<T>* log_mxresidual
                = (compute_nrm_residual) ? setup.log_mxresidual : nullptr;

            //
            // A zero correction does not show convergence if the sweep skipped an update
            // (inf or NaN, e.g. a division by a zero pivot).
            //
            J* p_skipped = (stopping_criteria && compute_nrm_corr) ? setup.info.skipped : nullptr;

            //
            // L, U and D before the sweep, for the correction norm.
            //
            T* lval_prev = nullptr;
            T* uval_prev = nullptr;
            T* dval_prev = nullptr;
            if(compute_nrm_corr)
            {
                lval_prev = reinterpret_cast<T*>(static_cast<char*>(buffer_) + offset_prev);
                uval_prev = lval_prev + lnnz_;
                dval_prev = uval_prev + unnz_;
            }

            if(compute_nrm_residual || compute_nrm_corr)
            {
                RETURN_IF_ROCSPARSE_ERROR(rocsparse::nrminf<BLOCKSIZE>(
                    handle_, nnz_, val_, p_nrm_matrix, nullptr, false));
            }

            //
            // Loop over.
            //
            floating_data_t<T> nrm_indicator_previous = static_cast<floating_data_t<T>>(0);
            bool               converged              = false;
            for(J iter = 0; iter < nmaxiter; ++iter)
            {

                for(J freeiter = 0; freeiter < nfreeiter_; ++freeiter)
                {
                    //
                    // CALCULATE CORRECTION.
                    //
                    rocsparse::kernel_correction_no_norm_dispatch<BLOCKSIZE, T, I, J>(
                        m_,
                        mean,
                        handle_->wavefront_size,
                        handle_->stream,
                        m_,
                        nnz_,
                        ptr_begin_,
                        ptr_end_,
                        ind_,
                        val_,
                        base_, //
                        lptr_begin_,
                        lptr_end_,
                        lind_,
                        lval_,
                        lbase_, //
                        uptr_begin_,
                        uptr_end_,
                        uind_,
                        uval_,
                        ubase_, //
                        dval_,
                        static_cast<J*>(nullptr));
                }

                floating_data_t<T> nrm_corr     = static_cast<floating_data_t<T>>(0);
                floating_data_t<T> nrm_residual = static_cast<floating_data_t<T>>(0);
                J                  skipped      = 0;

                if(compute_nrm_corr)
                {
                    RETURN_IF_HIP_ERROR(rocsparse_hipMemcpyAsync(
                        lval_prev, lval_, sizeof(T) * lnnz_, hipMemcpyDeviceToDevice, stream));
                    RETURN_IF_HIP_ERROR(rocsparse_hipMemcpyAsync(
                        uval_prev, uval_, sizeof(T) * unnz_, hipMemcpyDeviceToDevice, stream));
                    RETURN_IF_HIP_ERROR(rocsparse_hipMemcpyAsync(
                        dval_prev, dval_, sizeof(T) * m_, hipMemcpyDeviceToDevice, stream));
                }

                if(p_skipped != nullptr)
                {
                    RETURN_IF_HIP_ERROR(rocsparse_hipMemsetAsync(p_skipped, 0, sizeof(J), stream));
                }

                //
                // CALCULATE CORRECTION.
                //
                if(compute_nrm_residual)
                {
                    //
                    // Compute norm of residual.
                    //
                    RETURN_IF_HIP_ERROR(rocsparse_hipMemsetAsync(
                        p_nrm_residual, 0, sizeof(floating_data_t<T>), handle_->stream));

                    rocsparse::kernel_correction_dispatch<BLOCKSIZE, T, I, J>(
                        m_,
                        mean,
                        handle_->wavefront_size,
                        handle_->stream,
                        m_,
                        nnz_,
                        ptr_begin_,
                        ptr_end_,
                        ind_,
                        val_,
                        base_, //
                        lptr_begin_,
                        lptr_end_,
                        lind_,
                        lval_,
                        lbase_, //
                        uptr_begin_,
                        uptr_end_,
                        uind_,
                        uval_,
                        ubase_, //
                        dval_,
                        p_nrm_residual,
                        p_nrm_matrix,
                        p_skipped);

                    if(convergence_history)
                    {
                        //
                        // Log convergence of residual.
                        //
                        RETURN_IF_HIP_ERROR(rocsparse::stay_on_device(
                            &log_mxresidual[iter], p_nrm_residual, stream));
                    }
                }
                else
                {
                    rocsparse::kernel_correction_no_norm_dispatch<BLOCKSIZE, T, I, J>(
                        m_,
                        mean,
                        handle_->wavefront_size,
                        handle_->stream,
                        m_,
                        nnz_,
                        ptr_begin_,
                        ptr_end_,
                        ind_,
                        val_,
                        base_, //
                        lptr_begin_,
                        lptr_end_,
                        lind_,
                        lval_,
                        lbase_, //
                        uptr_begin_,
                        uptr_end_,
                        uind_,
                        uval_,
                        ubase_, //
                        dval_,
                        p_skipped);
                }

                if(compute_nrm_corr)
                {
                    //
                    // Calculate the norm of the correction.
                    //
                    RETURN_IF_ROCSPARSE_ERROR(rocsparse::nrminf_diff<BLOCKSIZE>(
                        handle_, unnz_, uval_prev, uval_, p_nrm_corr, p_nrm_matrix, false));
                    RETURN_IF_ROCSPARSE_ERROR(rocsparse::nrminf_diff<BLOCKSIZE>(
                        handle_, lnnz_, lval_prev, lval_, p_nrm_corr, p_nrm_matrix, true));
                    RETURN_IF_ROCSPARSE_ERROR(rocsparse::nrminf_diff<BLOCKSIZE>(
                        handle_, m_, dval_prev, dval_, p_nrm_corr, p_nrm_matrix, true));

                    if(convergence_history)
                    {
                        //
                        // Log the norm of the correction.
                        //
                        RETURN_IF_HIP_ERROR(
                            rocsparse::stay_on_device(&log_mxcorr[iter], p_nrm_corr, stream));
                    }
                }

                if((stopping_criteria || verbose) && (compute_nrm_corr || compute_nrm_residual))
                {
                    if(compute_nrm_corr)
                    {
                        //
                        // EXTRACT NORM.
                        //
                        RETURN_IF_HIP_ERROR(rocsparse::on_host(&nrm_corr, p_nrm_corr, stream));
                    }

                    if(compute_nrm_residual)
                    {
                        //
                        // EXTRACT NORM.
                        //
                        RETURN_IF_HIP_ERROR(
                            rocsparse::on_host(&nrm_residual, p_nrm_residual, stream));
                    }

                    if(p_skipped != nullptr)
                    {
                        RETURN_IF_HIP_ERROR(rocsparse::on_host(&skipped, p_skipped, stream));
                    }

                    RETURN_IF_HIP_ERROR(rocsparse_hipStreamSynchronize(stream));
                }

                floating_data_t<T> nrm_indicator;
                if(compute_nrm_residual && compute_nrm_corr)
                {
                    nrm_indicator = rocsparse::max(nrm_residual, nrm_corr);
                }
                else if(compute_nrm_corr)
                {
                    nrm_indicator = nrm_corr;
                }
                else
                {
                    nrm_indicator = nrm_residual;
                }

                //
                //
                //
                if(verbose)
                {
                    std::cout << std::setw(16) << "iter";
                    if(compute_nrm_corr)
                    {
                        std::cout << std::setw(16) << "corr";
                    }
                    if(compute_nrm_residual)
                    {
                        std::cout << std::setw(16) << "residual";
                    }
                    if(compute_nrm_residual || compute_nrm_corr)
                    {
                        std::cout << std::setw(16) << "rate";
                    }
                    std::cout << std::endl;

                    std::cout << std::setw(16) << iter;
                    if(compute_nrm_corr)
                    {
                        std::cout << std::setw(16) << nrm_corr;
                    }
                    if(compute_nrm_residual)
                    {
                        std::cout << std::setw(16) << nrm_residual;
                    }
                    if(compute_nrm_residual || compute_nrm_corr)
                    {
                        const floating_data_t<T> rate
                            = std::abs(nrm_indicator - nrm_indicator_previous) / nrm_indicator;
                        std::cout << std::setw(16) << rate;
                    }
                    std::cout << std::endl;
                }

                if(stopping_criteria)
                {
                    if(std::isinf(nrm_indicator))
                    {

                        nmaxiter_[0] = iter + 1;
                        converged    = false;

                        RETURN_IF_HIP_ERROR(rocsparse::on_device(p_iter, nmaxiter_, stream));
                        RETURN_IF_HIP_ERROR(rocsparse_hipStreamSynchronize(stream));
                        RETURN_IF_ROCSPARSE_ERROR(rocsparse_status_zero_pivot);
                    }
                    else
                    {
                        if((nrm_indicator <= tol_) && (skipped == 0))
                        {
                            nmaxiter_[0] = iter + 1;
                            converged    = true;
                            break;
                        }
                    }

                    {
                        //
                        // To avoid some stagnation.
                        // - if enough iteration
                        // - if rate is slowing down
                        // - if the correction is small enough
                        //
                        static constexpr floating_data_t<T> tol_increment
                            = (sizeof(floating_data_t<T>) == sizeof(float)) ? 1.0e-5 : 1.0e-15;

                        if(compute_nrm_residual || compute_nrm_corr)
                        {
                            if((iter > 3)
                               && (std::abs(nrm_indicator - nrm_indicator_previous)
                                   <= tol_increment * nrm_indicator)
                               && nrm_indicator <= tol_ * 10 && (skipped == 0))
                            {
                                nmaxiter_[0] = iter + 1;
                                converged    = true;
                                break;
                            }
                        }
                    }
                }

                nrm_indicator_previous = nrm_indicator;
            }

            RETURN_IF_HIP_ERROR(
                rocsparse::on_device(p_iter, (converged) ? nmaxiter_ : (&nmaxiter), stream));
            RETURN_IF_HIP_ERROR(rocsparse_hipStreamSynchronize(stream));

            return rocsparse_status_success;
        }
    };
};

#define INSTANTIATE(T, I, J)                        \
    template struct rocsparse::csritilu0x_driver_t< \
        rocsparse_itilu0_alg_async_split>::compute<T, I, J>

INSTANTIATE(float, rocsparse_int, rocsparse_int);
INSTANTIATE(double, rocsparse_int, rocsparse_int);
INSTANTIATE(rocsparse_float_complex, rocsparse_int, rocsparse_int);
INSTANTIATE(rocsparse_double_complex, rocsparse_int, rocsparse_int);

#undef INSTANTIATE

#define INSTANTIATE(I, J)                                    \
    template struct rocsparse::csritilu0x_driver_t<          \
        rocsparse_itilu0_alg_async_split>::preprocess<I, J>; \
    template struct rocsparse::csritilu0x_driver_t<          \
        rocsparse_itilu0_alg_async_split>::buffer_size<I, J>

INSTANTIATE(rocsparse_int, rocsparse_int);

#undef INSTANTIATE

#define INSTANTIATE(T, J) \
    template struct rocsparse::csritilu0x_driver_t<rocsparse_itilu0_alg_async_split>::history<T, J>

INSTANTIATE(float, rocsparse_int);
INSTANTIATE(double, rocsparse_int);

#undef INSTANTIATE
