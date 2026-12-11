// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <roc/hostnumerics/mx.hpp>

namespace hipblaslt::hostnumerics
{
    // Both clients draw an MX operand in {K, MN} order so changing the transpose flag
    // changes the storage layout while preserving the random problem being validated.
    inline roc::hostnumerics::MxTensor
        storeMxWithKAlongColumns(const roc::hostnumerics::MxTensor& source,
                                 ptrdiff_t                          leadingDimension)
    {
        using namespace roc::hostnumerics;
        const Shape shape{source.data.shape()[1], source.data.shape()[0]};
        // MX generation exposes complete padded columns in its owned backing storage.
        Tensor backing(source.data.type(), Shape{shape[1], static_cast<size_t>(leadingDimension)});
        Tensor data = backing.shareStorageWithLayout(Layout(shape, {1, leadingDimension}, 0));
        const auto transposed = source.data.shareStorageWithLayout(
            Layout(shape, {source.data.layout().stride(1), source.data.layout().stride(0)}, 0));
        data.copyLogicalElementsFrom(transposed);
        return {std::move(data),
                source.scales.copyWithPermutedDimensions(Permutation{1, 0}),
                1,
                source.blockSize};
    }
}
