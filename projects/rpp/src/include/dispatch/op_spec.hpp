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

/**
 * @file op_spec.hpp
 * @brief Tensor configuration rules and validation for RPP operations.
 *
 * Describes supported data types, layouts, channels and dimensions for each tensor role.
 * Checks relationships between roles and invokes optional operation-specific checks.
 */

#ifndef RPP_DISPATCH_OP_SPEC_HPP
#define RPP_DISPATCH_OP_SPEC_HPP

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <type_traits>
#include <utility>

#include "rppdefs.h"

namespace rpp {

// A constexpr set of small non-negative values (enum values or counts below 32), or "any".
template <typename E>
class SmallSet {
   public:
    constexpr SmallSet() = default;
    constexpr SmallSet(std::initializer_list<E> values) {
        for (E v : values) bits_ |= bit(v);
    }
    static constexpr SmallSet all() {
        SmallSet s;
        s.any_ = true;
        return s;
    }
    constexpr bool contains(E v) const {
        return any_ || (bits_ & bit(v)) != 0;
    }

   private:
    static constexpr std::uint32_t bit(E v) {
        const auto i = static_cast<std::uint32_t>(v);
        return i < 32 ? std::uint32_t{1} << i : 0;
    }
    std::uint32_t bits_ = 0;
    bool any_ = false;
};

// ---- spec data --------------------------------------------------------------------------------

enum class Rel : std::uint8_t { InSet, SameAsSrc };

// Which error codes a role reports: the SRC or DST variant, or INVALID_ARGUMENTS.
enum class Side : std::uint8_t { Src, Dst, Other };

template <typename E>
struct Axis {
    SmallSet<E> set = SmallSet<E>::all();
    Rel rel = Rel::InSet;
};

struct RoleSpec {
    Side side;
    Axis<RpptDataType> dtype;
    Axis<RpptLayout> layout;
    Axis<Rpp32u> channels;
    Axis<Rpp32u> numDims;
};

template <std::size_t R>
struct Config {
    RoleSpec roles[R];
};

template <std::size_t R, std::size_t N>
struct Configs {
    static_assert(N >= 1 && N <= 32, "a spec needs 1 to 32 configurations");
    static constexpr std::size_t kRoles = R;
    static constexpr std::size_t kCount = N;
    Config<R> list[N];
};

// Typed axis values, so a set can only land on its own axis.
struct DTypes {
    SmallSet<RpptDataType> set;
    constexpr DTypes(std::initializer_list<RpptDataType> v) : set(v) {}
};
struct Layouts {
    SmallSet<RpptLayout> set;
    constexpr Layouts(std::initializer_list<RpptLayout> v) : set(v) {}
};
struct Channels {
    SmallSet<Rpp32u> set;
    constexpr Channels(std::initializer_list<Rpp32u> v) : set(v) {}
};
struct NumDims {
    SmallSet<Rpp32u> set;
    constexpr NumDims(std::initializer_list<Rpp32u> v) : set(v) {}
};

// "Same as role 0" relations.
struct SameDType {};
struct SameLayout {};
struct SameChannels {};
struct SameNumDims {};
inline constexpr SameDType kSameDType{};
inline constexpr SameLayout kSameLayout{};
inline constexpr SameChannels kSameChannels{};
inline constexpr SameNumDims kSameNumDims{};

constexpr void set_axis(RoleSpec& r, DTypes v) {
    r.dtype.set = v.set;
}
constexpr void set_axis(RoleSpec& r, Layouts v) {
    r.layout.set = v.set;
}
constexpr void set_axis(RoleSpec& r, Channels v) {
    r.channels.set = v.set;
}
constexpr void set_axis(RoleSpec& r, NumDims v) {
    r.numDims.set = v.set;
}
constexpr void set_axis(RoleSpec& r, SameDType) {
    r.dtype.rel = Rel::SameAsSrc;
}
constexpr void set_axis(RoleSpec& r, SameLayout) {
    r.layout.rel = Rel::SameAsSrc;
}
constexpr void set_axis(RoleSpec& r, SameChannels) {
    r.channels.rel = Rel::SameAsSrc;
}
constexpr void set_axis(RoleSpec& r, SameNumDims) {
    r.numDims.rel = Rel::SameAsSrc;
}

template <typename... A>
constexpr RoleSpec role(Side side, A... axes) {
    RoleSpec r{side};
    (set_axis(r, axes), ...);
    return r;
}
template <typename... A>
constexpr RoleSpec src(A... axes) {
    return role(Side::Src, axes...);
}
template <typename... A>
constexpr RoleSpec dst(A... axes) {
    return role(Side::Dst, axes...);
}
template <typename... A>
constexpr RoleSpec other(A... axes) {
    return role(Side::Other, axes...);
}

template <typename... Rs>
constexpr Config<sizeof...(Rs)> config(Rs... roles) {
    return {{roles...}};
}

template <std::size_t R, typename... Cs>
constexpr Configs<R, 1 + sizeof...(Cs)> configs(Config<R> first, Cs... rest) {
    static_assert((std::is_same_v<Cs, Config<R>> && ...),
                  "every configuration needs the same roles");
    return {{first, rest...}};
}

// ---- validation -------------------------------------------------------------------------------

// The validated fields of a descriptor. pairLayout is the layout used by "same layout" relations:
// one-channel NCHW and NHWC are the same bytes, so they compare equal.
struct DescView {
    RpptDataType dtype;
    RpptLayout layout;
    RpptLayout pairLayout;
    Rpp32u c;
    Rpp32u numDims;
    Rpp32u n;
    bool isNull = false;  // the caller passed no descriptor; the other fields are meaningless
};

inline DescView null_view() {
    DescView v{};
    v.isNull = true;
    return v;
}

inline DescView view(RpptDescPtr d) {
    if (!d) return null_view();
    const RpptLayout pair =
        (d->c == 1 && d->layout == RpptLayout::NHWC) ? RpptLayout::NCHW : d->layout;
    return {d->dataType, d->layout, pair, d->c, static_cast<Rpp32u>(d->numDims), d->n};
}

// c is the channel dim of an image or voxel layout, else 0.
inline DescView view(RpptGenericDescPtr d) {
    if (!d) return null_view();
    const auto nd = static_cast<Rpp32u>(d->numDims);
    Rpp32u c = 0;
    if ((d->layout == RpptLayout::NCHW && nd == 4) || (d->layout == RpptLayout::NCDHW && nd == 5))
        c = d->dims[1];
    else if ((d->layout == RpptLayout::NHWC && nd == 4) ||
             (d->layout == RpptLayout::NDHWC && nd == 5))
        c = d->dims[nd - 1];
    RpptLayout pair = d->layout;
    if (c == 1 && d->layout == RpptLayout::NHWC) pair = RpptLayout::NCHW;
    if (c == 1 && d->layout == RpptLayout::NDHWC) pair = RpptLayout::NCDHW;
    return {d->dataType, d->layout, pair, c, nd, nd ? d->dims[0] : 0};
}

struct AxisErrors {
    RppStatus src, dst, rel;
    constexpr RppStatus of(Side s) const {
        return s == Side::Src ? src : s == Side::Dst ? dst : RPP_ERROR_INVALID_ARGUMENTS;
    }
};

// Drops every live configuration that rejects the descriptors on one axis, role by role. When
// none survive, a value that is legal but not equal to src's reports the relation code.
template <auto RoleAxis, auto Value, auto PairKey, std::size_t R, std::size_t N>
RppStatus narrow(const Configs<R, N>& spec, const DescView (&d)[R], std::uint32_t& alive,
                 AxisErrors err) {
    for (std::size_t r = 0; r < R; r++) {
        std::uint32_t next = 0;
        bool unpaired = false;
        for (std::size_t i = 0; i < N; i++) {
            if (!((alive >> i) & 1u)) continue;
            const auto& ax = spec.list[i].roles[r].*RoleAxis;
            const bool same = ax.rel == Rel::SameAsSrc;
            const auto& set = same ? (spec.list[i].roles[0].*RoleAxis).set : ax.set;
            const bool legal = set.contains(d[r].*Value);
            const bool paired = !same || d[r].*PairKey == d[0].*PairKey;
            if (legal && paired)
                next |= std::uint32_t{1} << i;
            else if (legal)
                unpaired = true;
        }
        if (!next) return unpaired ? err.rel : err.of(spec.list[0].roles[r].side);
        alive = next;
    }
    return RPP_SUCCESS;
}

// Whether some configuration of Spec takes dtypes for its first dts.size() roles.
template <typename Spec>
constexpr bool admits_dtypes(std::initializer_list<RpptDataType> dts) {
    for (const auto& cfg : Spec::supported.list) {
        bool ok = true;
        std::size_t r = 0;
        for (RpptDataType dt : dts) {
            const auto& ax = cfg.roles[r].dtype;
            ok = ok && (ax.rel == Rel::SameAsSrc ? dt == *dts.begin() : ax.set.contains(dt));
            r++;
        }
        if (ok) return true;
    }
    return false;
}

template <typename AlwaysVoid, typename Spec, typename... Args>
struct has_check : std::false_type {};
template <typename Spec, typename... Args>
struct has_check<std::void_t<decltype(Spec::check(std::declval<const DescView*>(),
                                                  std::declval<const Args&>()...))>,
                 Spec, Args...> : std::true_type {};

// Rejects null descriptors, then checks the rest against Spec::supported, then the batch rule, then
// Spec::check(d, args...) if the spec has one. Returns the first failing rule's status; the order
// is part of the contract.
template <typename Spec, std::size_t R, typename... Args>
RppStatus validate(const DescView (&d)[R], Rpp32u handleBatchSize, const Args&... args) {
    using S = std::decay_t<decltype(Spec::supported)>;
    static_assert(R == S::kRoles, "descriptor count does not match the spec's roles");
    for (const DescView& v : d)
        if (v.isNull) return RPP_ERROR_INVALID_ARGUMENTS;

    std::uint32_t alive = S::kCount == 32 ? ~std::uint32_t{0} : (std::uint32_t{1} << S::kCount) - 1;

    RppStatus s = narrow<&RoleSpec::dtype, &DescView::dtype, &DescView::dtype>(
        Spec::supported, d, alive,
        {RPP_ERROR_INVALID_SRC_DATATYPE, RPP_ERROR_INVALID_DST_DATATYPE,
         RPP_ERROR_INVALID_SRC_OR_DST_DATATYPE});
    if (s != RPP_SUCCESS) return s;
    s = narrow<&RoleSpec::layout, &DescView::layout, &DescView::pairLayout>(
        Spec::supported, d, alive,
        {RPP_ERROR_INVALID_SRC_LAYOUT, RPP_ERROR_INVALID_DST_LAYOUT, RPP_ERROR_LAYOUT_MISMATCH});
    if (s != RPP_SUCCESS) return s;
    s = narrow<&RoleSpec::channels, &DescView::c, &DescView::c>(
        Spec::supported, d, alive,
        {RPP_ERROR_INVALID_SRC_CHANNELS, RPP_ERROR_INVALID_DST_CHANNELS,
         RPP_ERROR_INVALID_DST_CHANNELS});
    if (s != RPP_SUCCESS) return s;
    s = narrow<&RoleSpec::numDims, &DescView::numDims, &DescView::numDims>(
        Spec::supported, d, alive,
        {RPP_ERROR_INVALID_SRC_DIMS, RPP_ERROR_INVALID_DST_DIMS, RPP_ERROR_INVALID_DST_DIMS});
    if (s != RPP_SUCCESS) return s;

    for (std::size_t r = 1; r < R; r++)
        if (d[r].n != d[0].n) return RPP_ERROR_INVALID_ARGUMENTS;
    if (d[0].n == 0 || d[0].n > handleBatchSize) return RPP_ERROR_INVALID_ARGUMENTS;

    static_assert(sizeof...(Args) == 0 || has_check<void, Spec, Args...>::value,
                  "arguments passed to validate need a matching Spec::check");
    if constexpr (has_check<void, Spec, Args...>::value) return Spec::check(d, args...);
    return RPP_SUCCESS;
}

}  // namespace rpp

#endif  // RPP_DISPATCH_OP_SPEC_HPP
