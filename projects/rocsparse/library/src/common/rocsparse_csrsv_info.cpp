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

#include "rocsparse_csrsv_info.hpp"
#include "rocsparse_control.hpp"
#include "rocsparse_cscsv_info.hpp"
#include "rocsparse_utility.hpp"

void _rocsparse_csrsv_info::copy(const _rocsparse_csrsv_info* that, hipStream_t stream)
{
    this->rocsparse::trm_data_t::copy(that, stream);
    this->m_singularity_numeric_exact.copy_singular_info_async(&that->m_singularity_numeric_exact,
                                                               stream);
    if(that->m_cscsv_info != nullptr)
    {
        this->create_cscsv_info()->copy(that->m_cscsv_info.get(), stream);
    }
    THROW_IF_HIP_ERROR(rocsparse_hipStreamSynchronize(stream));
}

_rocsparse_cscsv_info* _rocsparse_csrsv_info::create_cscsv_info()
{
    if(this->m_cscsv_info == nullptr)
    {
        this->m_cscsv_info = std::make_shared<_rocsparse_cscsv_info>();
    }
    return this->m_cscsv_info.get();
}

rocsparse::pivot_info_t* _rocsparse_csrsv_info::get_symbolic_pivot(rocsparse_operation trans,
                                                                   bool                reproducible)
{
    if(!reproducible && trans != rocsparse_operation_none && this->m_cscsv_info != nullptr)
    {
        return this->m_cscsv_info->get_symbolic_pivot();
    }
    return this;
}

rocsparse::singular_info_t* _rocsparse_csrsv_info::get_exact_pivot(rocsparse_operation trans,
                                                                   bool                reproducible)
{
    if(!reproducible && trans != rocsparse_operation_none && this->m_cscsv_info != nullptr)
    {
        return this->m_cscsv_info->get_exact_pivot();
    }
    return &this->m_singularity_numeric_exact;
}
