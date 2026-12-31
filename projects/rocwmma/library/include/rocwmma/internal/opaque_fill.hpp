/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/
#ifndef ROCWMMA_OPAQUE_FILL_HPP
#define ROCWMMA_OPAQUE_FILL_HPP

#include "io_bearer.hpp"
#include "io_bounds_ctrl.hpp"
#include "io_scheduler.hpp"
#include "types.hpp"
#include "vector.hpp"

namespace rocwmma
{
    namespace detail
    {
        //! @struct FillSource
        //! @brief A pointer-like data source with the same value at every offset.
        //! It takes the place of the memory pointer of a load, so that the IOBearer
        //! can fill a buffer.
        template <typename DataT>
        struct FillSource
        {
            DataT value;

            template <typename OffsetT>
            ROCWMMA_DEVICE constexpr inline FillSource operator+(OffsetT) const
            {
                return *this;
            }
        };

        template <typename DataT, uint32_t VectorWidth>
        struct amdgcn_opaque_fill
        {
            static_assert(VectorWidth > 0, "Vector width must be greater than 0");

            using BufferT = VecT<DataT, VectorWidth>;

            ROCWMMA_HOST_DEVICE constexpr static inline uint32_t size()
            {
                return VectorWidth;
            }

            ROCWMMA_DEVICE static inline void exec(BufferT& data, FillSource<DataT> const& source)
            {
                data = make_vector<DataT, VectorWidth>(source.value);
            }
        };

        template <typename DataT, uint32_t VectorWidth>
        using OpaqueFillBearer = detail::amdgcn_opaque_fill<DataT, VectorWidth>;

    } // namespace detail

    //! @struct OpaqueFill
    //! @brief Fills a buffer as if OpaqueLoad loaded it from a matrix with the same value
    //! everywhere: it visits the same elements and applies the same bounds control. E.g., with
    //! ClipAndReplace2d, elements outside of the bounds are 0.
    template <class DataLayout,
              class MatrixLayout,
              class BoundsCtrl = IOBoundsCtrl::Default,
              class Scheduler  = IOScheduler::Default>
    struct OpaqueFill
        : public IOBearer<DataLayout, MatrixLayout, detail::OpaqueFillBearer, BoundsCtrl, Scheduler>
    {
    private:
        using Base
            = IOBearer<DataLayout, MatrixLayout, detail::OpaqueFillBearer, BoundsCtrl, Scheduler>;

    public:
        using BufferT = typename Base::BufferT;

        template <typename DataT>
        ROCWMMA_DEVICE static inline void exec(BufferT& buffer, DataT value)
        {
            // There is no memory, so there is no leading dimension.
            Base::exec(buffer, detail::FillSource<DataT>{value}, 0u);
        }
    };

} // namespace rocwmma

#endif // ROCWMMA_OPAQUE_FILL_HPP
