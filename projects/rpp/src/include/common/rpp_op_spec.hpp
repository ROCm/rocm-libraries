/*
MIT License

Copyright (c) 2026 Advanced Micro Devices, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#ifndef RPP_OP_SPEC_HPP
#define RPP_OP_SPEC_HPP

#include <cstdint>
#include <initializer_list>

#include "rppdefs.h"

namespace rpp {

// A constexpr set of small non-negative values (enum values or channel counts below 32).
template <typename E>
class SmallSet {
   public:
    constexpr SmallSet(std::initializer_list<E> values) {
        for (E v : values) bits_ |= bit(v);
    }
    constexpr bool contains(E v) const {
        return (bits_ & bit(v)) != 0;
    }

   private:
    static constexpr std::uint32_t bit(E v) {
        const auto i = static_cast<std::uint32_t>(v);
        return i < 32 ? std::uint32_t{1} << i : 0;
    }
    std::uint32_t bits_ = 0;
};

using DTypeSet = SmallSet<RpptDataType>;
using LayoutSet = SmallSet<RpptLayout>;
using ChannelSet = SmallSet<Rpp32u>;

// Checks a 2D image src/dst descriptor pair against an operator spec and returns the first
// failing rule's status. A Spec provides: dtypes, layouts, channels, layoutToggle, sameDType.
// One-channel NCHW and NHWC describe the same bytes, so a one-channel layout mismatch is not
// a toggle.
template <typename Spec>
RppStatus validate_image_descs(RpptDescPtr src, RpptDescPtr dst, Rpp32u handleBatchSize) {
    if (!Spec::dtypes.contains(src->dataType)) return RPP_ERROR_INVALID_SRC_DATATYPE;
    if (!Spec::dtypes.contains(dst->dataType)) return RPP_ERROR_INVALID_DST_DATATYPE;
    if (Spec::sameDType && src->dataType != dst->dataType)
        return RPP_ERROR_INVALID_SRC_OR_DST_DATATYPE;
    if (!Spec::layouts.contains(src->layout)) return RPP_ERROR_INVALID_SRC_LAYOUT;
    if (!Spec::layouts.contains(dst->layout)) return RPP_ERROR_INVALID_DST_LAYOUT;
    if (!Spec::channels.contains(src->c)) return RPP_ERROR_INVALID_SRC_CHANNELS;
    if (src->c != dst->c) return RPP_ERROR_INVALID_DST_CHANNELS;
    if (src->layout != dst->layout && src->c != 1 && !Spec::layoutToggle)
        return RPP_ERROR_LAYOUT_MISMATCH;
    if (src->n != dst->n || src->n == 0 || src->n > handleBatchSize)
        return RPP_ERROR_INVALID_ARGUMENTS;
    return RPP_SUCCESS;
}

}  // namespace rpp

#endif  // RPP_OP_SPEC_HPP
