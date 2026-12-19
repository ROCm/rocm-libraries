// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include <roc/hostnumerics/amd_gpu_layout/mx.hpp>

#include "detail/checked_arithmetic.hpp"

namespace roc::hostnumerics::amd_gpu_layout {
namespace {
size_t roundUp(size_t value, size_t multiple) {
    const size_t remainder = value % multiple;
    return remainder == 0
               ? value
               : ::roc::hostnumerics::detail::checkedAdd(value, multiple - remainder,
                                                         "MX scale storage size overflows size_t.");
}

}  // namespace

MxScaleStoragePlan MxScaleStoragePlan::natural(std::array<size_t, 2> shape) {
    return MxScaleStoragePlan{ReshapePermutation::identity(Shape{shape[0], shape[1]}), 1};
}

MxScaleStoragePlan MxScaleStoragePlan::tile32x8(std::array<size_t, 2> shape) {
    const Shape natural{shape[0], shape[1]};
    const size_t rows = roundUp(shape[0], 32), columns = roundUp(shape[1], 8);
    return MxScaleStoragePlan{
        {natural, Shape{rows, columns}, Shape{rows / 32, 2, 16, columns / 8, 2, 4},
         Permutation{0, 3, 5, 2, 4, 1}},
        3};
}

MxScaleStoragePlan MxScaleStoragePlan::tile128x4(std::array<size_t, 2> shape) {
    const auto [rows, blocks] = shape;
    if (rows % 128 != 0 || blocks % 4 != 0)
        throw std::invalid_argument(
            "MX 128x4 scale tiles require multiples of 128 rows and 4 K blocks.");
    const Shape natural{rows, blocks};
    return MxScaleStoragePlan{
        {natural, natural, Shape{rows / 128, 8, 16, blocks / 4, 4}, Permutation{3, 0, 4, 2, 1}}, 3};
}

MxScaleStoragePlan MxScaleStoragePlan::fastDimensionTiles(std::array<size_t, 2> shape,
                                                          size_t scalesPerTile) {
    if (scalesPerTile == 0) throw std::runtime_error("MX scale tile width must be nonzero.");
    const size_t columns = roundUp(shape[1], scalesPerTile);
    return MxScaleStoragePlan{
        {Shape{shape[0], shape[1]}, Shape{shape[0], columns},
         Shape{shape[0], columns / scalesPerTile, scalesPerTile}, Permutation{1, 0, 2}},
        1};
}

MxScaleStoragePlan::MxScaleStoragePlan(ReshapePermutation transform, size_t firstAxisFactors)
    : m_transform(std::move(transform)), m_firstAxisFactors(firstAxisFactors) {}

MxScaleStoragePlan MxScaleStoragePlan::withTransposedInput() const {
    // Swap the two groups of factors without changing their physical order.
    // For example [r0,r1,r2,k0,k1] becomes [k0,k1,r0,r1,r2], so the physical
    // position that selected r0 (axis 0) must now select axis 2.
    const auto& original = m_transform.order();
    const size_t split = original.size() - m_firstAxisFactors;
    std::vector<size_t> factors(original.size()), order(original.size());
    for (size_t i = 0; i < original.size(); ++i) {
        order[i] = (original[i] + split) % original.size();
        factors[order[i]] = m_transform.reshapedShape()[original[i]];
    }
    const auto transpose = [](const Shape& shape) { return Shape{shape[1], shape[0]}; };
    return MxScaleStoragePlan{
        {transpose(m_transform.naturalShape()), transpose(m_transform.paddedShape()),
         Shape(std::move(factors)), Permutation(std::move(order))},
        split};
}

std::vector<std::byte> copyMxScaleStorageToPhysicalLayout(const std::byte* naturalScaleStorage,
                                                          size_t naturalScaleByteCount,
                                                          const MxScaleStoragePlan& plan) {
    if (naturalScaleStorage == nullptr && naturalScaleByteCount != 0)
        throw std::runtime_error("MX scale layout input storage is null.");
    if (naturalScaleByteCount != plan.naturalByteCount())
        throw std::runtime_error("MX scale storage does not match its plan.");
    std::vector<std::byte> physical(plan.physicalByteCount());
    copyWithReshapePermutation<std::byte>({naturalScaleStorage, naturalScaleByteCount}, physical,
                                          plan.transform());
    return physical;
}

}  // namespace roc::hostnumerics::amd_gpu_layout
