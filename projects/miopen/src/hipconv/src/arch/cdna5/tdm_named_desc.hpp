#pragma once

#include "bunnies_mi400.hpp"
#include "tensor_view.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <utility>

namespace bunnies
{

// Passed to tdm_load or tdm_store when the rows of the LDS buffer are padded, that is, when the
// stride of its second mode exceeds the extent of its first. Without it the rows must be dense; a
// mismatch either way fails a static_assert.
struct tdm_pad_t
{
    explicit tdm_pad_t() = default;
};
inline constexpr tdm_pad_t tdm_pad{};

enum class tdm_dir
{
    load,
    store
};

// The gfx1250 TDM descriptor of a transfer between a global named view and a static LDS view
// (static_named_view). The two mode orders pair the modes of the views by position, innermost
// first, one pair per TDM dimension:
//
// auto desc = tdm_load(in_view,     mode_order<C, W, H>{},
//                      in_lds_view, mode_order<Cblock, Wpad, Hring>{},
//                      tdm_pad);
// desc.issue();
//
// Construction fills every field from the views:
// - tensor_dim from the global view's shape. After moved_by that is the extent left past the
//   offset, which is what the TDM measures, so a load zero-fills and a store clips at the edge of
//   the tensor. A negative extent, a view moved past the end, transfers nothing.
// - tensor_stride from the global view's stride. The first global mode must have unit stride.
// - tile_dim from the LDS layout's shape.
// - The padding from the LDS layout: a row is the first mode, and the stride of the second mode
//   is the row pitch. The other modes must lie densely over the padded rows.
//
// A load pads in hardware, inserting the difference after every row. A store does not skip the
// padding, so its tile row spans the pitch and its tensor_dim0 stops at the row, which keeps the
// padding out of global memory.
//
// Iterate mode repeats the transfer in one issue, stepping the LDS and the global address by a
// fixed increment each trip: set_iterate<GlobalMode, LdsMode>(global, trips) takes the steps from
// the strides of the two modes, which are not among the modes of the tile. It shares its fields
// with the fourth mode, so a descriptor that iterates has at most three.
//
// Prefer this over TdmDesc (tdm_desc.h) when both views are named and the LDS layout is constexpr.
// TdmDesc remains for runtime LDS layouts.
//
// Updating a descriptor between issues costs scalar instructions, and the 16-bit halves of the
// group 1 fields cost more, so the setters below each patch only what they name.
template <tdm_dir Dir,
          bool Pad,
          typename T,
          typename GlobalOrder,
          auto const& Layout,
          typename LdsOrder>
class tdm_desc;

template <tdm_dir Dir,
          bool Pad,
          typename T,
          mode_concept... G,
          auto const& Layout,
          mode_concept... L>
class tdm_desc<Dir, Pad, T, mode_order<G...>, Layout, mode_order<L...>>
{
    static constexpr int dims = sizeof...(G);

    template <int I>
    using global_mode = std::tuple_element_t<I, std::tuple<G...>>;
    template <int I>
    using lds_mode = std::tuple_element_t<I, std::tuple<L...>>;

    template <typename M, typename... Ms>
    static constexpr int index_of()
    {
        constexpr bool match[] = {std::is_same_v<M, Ms>...};
        for(int i = 0; i < static_cast<int>(sizeof...(Ms)); ++i)
            if(match[i])
                return i;
        return -1;
    }

    // The index type of the LDS layout.
    using lds_idx_t = typename std::remove_cvref_t<decltype(Layout)>::idx_acc_t;

    static constexpr std::array<lds_idx_t, sizeof...(L)> lds_shape = {
        std::get<L>(Layout.shape()).get()...};
    static constexpr std::array<lds_idx_t, sizeof...(L)> lds_stride = {
        std::get<L>(Layout.stride()).get()...};

    static_assert(sizeof...(G) == sizeof...(L),
                  "the two mode orders pair modes by position, so they must have the same length");
    static_assert(dims >= 1 && dims <= 5, "a TDM transfer has one to five dimensions");
    static_assert(lds_stride[0] == 1, "the innermost LDS mode must have unit stride");

    static constexpr lds_idx_t row   = lds_shape[0];
    static constexpr lds_idx_t pitch = dims > 1 ? lds_stride[dims > 1 ? 1 : 0] : row;

    static_assert(Pad || pitch == row, "the LDS rows are padded: pass bn::tdm_pad");
    static_assert(!Pad || dims > 1, "bn::tdm_pad needs a second mode to pad between rows");
    static_assert(!Pad || pitch > row, "bn::tdm_pad was passed, but the LDS rows are dense");
    static_assert([] {
        for(int i = 2; i < dims; ++i)
            if(lds_stride[i] != lds_shape[i - 1] * lds_stride[i - 1])
                return false;
        return true;
    }(), "the TDM lays out the modes past the first two densely over the padded rows");
    static_assert([] {
        for(int i = 0; i < dims; ++i)
            if(std::cmp_less(lds_shape[i], 0) || std::cmp_greater(lds_shape[i], 0xffff))
                return false;
        return std::cmp_less_equal(pitch, 0xffff);
    }(), "a TDM tile extent is a 16-bit field");

    // A load pads in hardware; configure_padding checks that the row and the pad fit the fields.
    static constexpr bool hw_pad = Dir == tdm_dir::load && Pad;

public:
    template <typename GlobalView, typename LdsPtr>
    __device__ __forceinline__ tdm_desc(GlobalView const& global,
                                        static_named_view<Layout, LdsPtr> const& lds)
    {
        using global_elem = std::remove_pointer_t<typename GlobalView::offset_t>;
        static_assert(std::is_pointer_v<typename GlobalView::offset_t>,
                      "the global view must be a memref");
        static_assert(sizeof(global_elem) == sizeof(T),
                      "the global and the LDS view must have the same element size");

        d1.data_size = ilog2(sizeof(T));
        if constexpr(hw_pad)
            arch_mi400::configure_padding<sizeof(T), row, pitch>(d1);
        [&]<int... I>(std::integer_sequence<int, I...>) {
            (set_tile_dim<I>(static_cast<uint32_t>(I == 0 ? pitch_or_row() : lds_shape[I])), ...);
            (set_tensor_stride<I>(std::get<global_mode<I>>(global.stride()).get()), ...);
        }(std::make_integer_sequence<int, dims>{});
        rebase<G...>(global, lds.offset());
    }

    // Points the descriptor at global's offset and lds, and takes the extents of the modes M from
    // global's shape. The other fields keep what the last setter left.
    template <mode_concept... M, typename GlobalView, typename LdsPtr>
    __device__ __forceinline__ void rebase(GlobalView const& global, LdsPtr lds)
    {
        set_global(global);
        set_lds(lds);
        set_extents<M...>(global);
    }

    template <typename GlobalView>
    __device__ __forceinline__ void set_global(GlobalView const& global)
    {
        d0.set_global_addr(global.offset());
    }
    template <typename LdsPtr>
    __device__ __forceinline__ void set_lds(LdsPtr lds)
    {
        d0.set_lds_addr(lds);
    }

    // The extents of the global modes M, from global's shape.
    template <mode_concept... M, typename GlobalView>
    __device__ __forceinline__ void set_extents(GlobalView const& global)
    {
        (set_extent<M>(std::get<M>(global.shape()).get()), ...);
    }
    // The extent of the global mode M, in the index type of the view. Zero, or less, transfers
    // nothing: a load zero-fills its tile. The field is 32 bits, so a wider extent saturates.
    template <mode_concept M, std::integral Idx>
    __device__ __forceinline__ void set_extent(Idx extent)
    {
        constexpr int i = index_of<M, G...>();
        static_assert(i >= 0, "M is not in the global mode order");
        uint32_t n = static_cast<uint32_t>(extent);
        if constexpr(sizeof(Idx) == 8)
        {
            // Saturate by the high word. A 64-bit comparison against the limits has no scalar
            // form and goes to the VALU, where a TDM wave's request waits behind its WMMAs.
            const auto hi = static_cast<uint32_t>(static_cast<uint64_t>(extent) >> 32);
            if constexpr(std::is_signed_v<Idx>)
                n = static_cast<int32_t>(hi) < 0 ? 0u : hi > 0 ? 0xffffffffu : n;
            else
                n = hi > 0 ? 0xffffffffu : n;
        }
        else if constexpr(std::is_signed_v<Idx>)
        {
            n = extent < 0 ? 0u : n;
        }
        if constexpr(i == 0 && Dir == tdm_dir::store && Pad)
            n = std::min(static_cast<uint32_t>(row), n);
        set_tensor_dim<i>(n);
    }

    // Overrides the tile extent of the LDS mode M, which construction takes from the layout:
    // a request that fills part of a ring, say.
    template <mode_concept M>
    __device__ __forceinline__ void set_tile(int extent)
    {
        constexpr int i = index_of<M, L...>();
        static_assert(i >= 0, "M is not in the LDS mode order");
        static_assert(i > 0, "the LDS layout fixes the first mode, the row");
        set_tile_dim<i>(static_cast<uint32_t>(extent));
    }

    // Repeats the transfer trips times, which must be at least one and at most 65536, advancing
    // the LDS address by lds_inc and the global address by global_inc elements each trip. The
    // extents are applied to every trip, not consumed.
    __device__ __forceinline__ void
    set_iterate(uint32_t lds_inc, uint64_t global_inc, uint32_t trips)
    {
        static_assert(dims <= 3, "iterate mode takes the fields of the fourth mode");
        d1.iterate_enable = trips > 1 ? 1u : 0u;
        d2.set_lds_addr_increment(lds_inc);
        d2.set_global_addr_increment(global_inc);
        d2.set_iterate_count(trips);
    }
    // The same, with the increments the strides of the global mode GM and of the LDS mode LM.
    // Neither is a mode of the tile.
    template <mode_concept GM, mode_concept LM, typename GlobalView>
    __device__ __forceinline__ void set_iterate(GlobalView const& global, uint32_t trips)
    {
        static_assert(index_of<GM, G...>() < 0, "GM is a mode of the tile in the global order");
        static_assert(index_of<LM, L...>() < 0, "LM is a mode of the tile in the LDS order");
        set_iterate(static_cast<uint32_t>(std::get<LM>(Layout.stride()).get()),
                    static_cast<uint64_t>(std::get<GM>(global.stride()).get()),
                    trips);
    }

    // CachePolicy is an arch_mi400::make_cache_flags value. Flush applies to a store, as in
    // arch_mi400::tensor_store_from_lds.
    template <int CachePolicy = arch_mi400::default_cache_policy(), bool Flush = true>
    __device__ __forceinline__ void issue() const
    {
        static_assert(Flush || Dir == tdm_dir::store, "a load always flushes");
        if constexpr(Dir == tdm_dir::load)
            arch_mi400::tensor_load_to_lds<CachePolicy>(d0, d1, d2, d3, d4);
        else
            arch_mi400::tensor_store_from_lds<CachePolicy, Flush>(d0, d1, d2, d3, d4);
    }

private:
    static constexpr auto pitch_or_row() -> lds_idx_t
    {
        return Dir == tdm_dir::store && Pad ? pitch : row;
    }

    template <int I>
    __device__ __forceinline__ void set_tensor_dim(uint32_t extent)
    {
        if constexpr(I == 0)
            d1.set_tensor_dim0(extent);
        else if constexpr(I == 1)
            d1.set_tensor_dim1(extent);
        else if constexpr(I == 2)
            d2.set_tensor_dim2(extent);
        else if constexpr(I == 3)
            d2.set_tensor_dim3(extent);
        else
            d3.set_tensor_dim4(extent);
    }
    template <int I>
    __device__ __forceinline__ void set_tile_dim(uint32_t extent)
    {
        if constexpr(I == 0)
            d1.tile_dim0 = extent;
        else if constexpr(I == 1)
            d1.tile_dim1 = extent;
        else if constexpr(I == 2)
            d1.tile_dim2 = extent;
        else if constexpr(I == 3)
            d2.tile_dim3 = extent;
        else
            d3.tile_dim4 = extent;
    }
    // The first mode's stride is the element itself; the descriptor has no field for it.
    template <int I>
    __device__ __forceinline__ void set_tensor_stride(uint64_t stride)
    {
        if constexpr(I == 1)
            d1.set_tensor_stride1(stride);
        else if constexpr(I == 2)
            d1.set_tensor_stride2(stride);
        else if constexpr(I == 3)
            d2.set_tensor_stride3(stride);
        else if constexpr(I == 4)
            d3.set_tensor_stride4(stride);
    }

    arch_mi400::tdm_group0 d0{};
    arch_mi400::tdm_group1 d1{};
    arch_mi400::tdm_group2 d2{};
    arch_mi400::tdm_group3 d3{};
    arch_mi400::tdm_group4 d4{};
};

namespace detail
{
template <tdm_dir Dir,
          bool Pad,
          typename GlobalView,
          mode_concept... G,
          auto const& Layout,
          typename LdsPtr,
          mode_concept... L>
__device__ __forceinline__ auto make_tdm_desc(GlobalView const& global,
                                              mode_order<G...>,
                                              static_named_view<Layout, LdsPtr> const& lds,
                                              mode_order<L...>)
{
    using T = std::remove_cv_t<std::remove_pointer_t<LdsPtr>>;
    return tdm_desc<Dir, Pad, T, mode_order<G...>, Layout, mode_order<L...>>(global, lds);
}
} // namespace detail

template <typename GlobalView, typename GlobalOrder, typename LdsView, typename LdsOrder>
__device__ __forceinline__ auto
tdm_load(GlobalView const& global, GlobalOrder go, LdsView const& lds, LdsOrder lo)
{
    return detail::make_tdm_desc<tdm_dir::load, false>(global, go, lds, lo);
}
template <typename GlobalView, typename GlobalOrder, typename LdsView, typename LdsOrder>
__device__ __forceinline__ auto
tdm_load(GlobalView const& global, GlobalOrder go, LdsView const& lds, LdsOrder lo, tdm_pad_t)
{
    return detail::make_tdm_desc<tdm_dir::load, true>(global, go, lds, lo);
}
template <typename GlobalView, typename GlobalOrder, typename LdsView, typename LdsOrder>
__device__ __forceinline__ auto
tdm_store(GlobalView const& global, GlobalOrder go, LdsView const& lds, LdsOrder lo)
{
    return detail::make_tdm_desc<tdm_dir::store, false>(global, go, lds, lo);
}
template <typename GlobalView, typename GlobalOrder, typename LdsView, typename LdsOrder>
__device__ __forceinline__ auto
tdm_store(GlobalView const& global, GlobalOrder go, LdsView const& lds, LdsOrder lo, tdm_pad_t)
{
    return detail::make_tdm_desc<tdm_dir::store, true>(global, go, lds, lo);
}

} // namespace bunnies
