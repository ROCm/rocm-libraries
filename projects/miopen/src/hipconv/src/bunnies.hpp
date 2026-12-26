#pragma once

#include "mathutil.h"
#include "packed_ops.h"
#include "tensor_view.hpp"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <array>
#include <concepts>
#include <functional>
#include <tuple>
#include <type_traits>
#include <utility>

namespace bunnies
{

using int16x4   = __attribute__((ext_vector_type(4))) int16_t;
using int32x2   = __attribute__((ext_vector_type(2))) int32_t;
using int32x4   = __attribute__((ext_vector_type(4))) int32_t;
using int32x8   = __attribute__((ext_vector_type(8))) int32_t;
using int32x16  = __attribute__((ext_vector_type(16))) int32_t;
using uint32x2  = __attribute__((ext_vector_type(2))) uint32_t;
using uint32x3  = __attribute__((ext_vector_type(3))) uint32_t;
using uint32x4  = __attribute__((ext_vector_type(4))) uint32_t;
using uint32x8  = __attribute__((ext_vector_type(8))) uint32_t;
using uint32x16 = __attribute__((ext_vector_type(16))) uint32_t;
using floatx2   = __attribute__((ext_vector_type(2))) float;
using floatx4   = __attribute__((ext_vector_type(4))) float;
using floatx8   = __attribute__((ext_vector_type(8))) float;
using fp16x2    = __attribute__((ext_vector_type(2))) _Float16;
using bf16x2    = __attribute__((ext_vector_type(2))) __bf16;
using fp16x4    = __attribute__((ext_vector_type(4))) _Float16;
using bf16x4    = __attribute__((ext_vector_type(4))) __bf16;
using fp16x8    = __attribute__((ext_vector_type(8))) _Float16;
using bf16x8    = __attribute__((ext_vector_type(8))) __bf16;
using fp16x16   = __attribute__((ext_vector_type(16))) _Float16;
using bf16x16   = __attribute__((ext_vector_type(16))) __bf16;

template <int BytesPerLane>
using packed_type = std::conditional_t<
    BytesPerLane == 16,
    uint32x4,
    std::conditional_t<
        BytesPerLane == 12,
        uint32x3,
        std::conditional_t<
            BytesPerLane == 8,
            uint32x2,
            std::conditional_t<BytesPerLane == 4,
                               uint32_t,
                               std::conditional_t<BytesPerLane == 2, uint16_t, uint8_t>>>>>;

enum class use
{
    A,
    B,
    Acc
};

// Structured-sparsity pattern of an operand: live values per group along K.
//
// n1of4 is a staging format -- one non-zero per group, what a depthwise diagonal
// produces; n2of4 is what the sparse MFMA consumes.
enum class sparsity : int
{
    n1of4 = 0x14, // live << 4 | group size
    n2of4 = 0x24
};
constexpr auto live_per_group(sparsity s) -> int
{
    return static_cast<int>(s) >> 4;
}
constexpr auto sparsity_group_size(sparsity s) -> int
{
    return static_cast<int>(s) & 0xF;
}

enum class wmma_flag : uint32_t
{
    A_reuse = 1,
    B_reuse = 2
};
constexpr auto test(uint32_t flags, wmma_flag flag) -> bool
{
    return flags & static_cast<int>(flag);
}

enum class fpfmt : int
{
    e11m52            = 0x400, // fp64
    e8m23             = 0x200, // fp32
    e8m10             = 0x201, // tf32
    e8m10_e8m7x2split = 0x202, // bf16x2
    e5m10             = 0x100, // fp16
    e8m7              = 0x101, // bf16
    e4m3              = 0x80,  // fp8
    e5m2              = 0x81,  // bf8
    e2m3              = 0x60,  // fp6
    e3m2              = 0x61,  // bf6
    e2m1              = 0x40,  // fp4
    // scale layouts (unsigned)
    ue8m0 = 0x1080,
};
// The bunnies format of DT's values; tf32 maps to e8m10 although stored as fp32.
template <hipconv::DataType DT>
constexpr fpfmt fpfmt_of = DT == hipconv::DataType::fp16   ? fpfmt::e5m10
                           : DT == hipconv::DataType::bf16 ? fpfmt::e8m7
                           : DT == hipconv::DataType::tf32 ? fpfmt::e8m10
                           : DT == hipconv::DataType::fp32 ? fpfmt::e8m23
                           : DT == hipconv::DataType::fp8  ? fpfmt::e4m3
                                                           : fpfmt::e5m2;

constexpr auto bits_per_item(fpfmt f)
{
    return (static_cast<int>(f) >> 4) & 0xFF;
}
constexpr auto is_scale_fmt(fpfmt f)
{
    return (static_cast<int>(f) & 0x1000) != 0;
}

// clang-format off
template <fpfmt Fmt, int Bits> constexpr bool is_wide = bits_per_item(Fmt) == Bits;
template <fpfmt Fmt, int Bits> constexpr bool is_wide_notscale = is_wide<Fmt,Bits> && !is_scale_fmt(Fmt);
template <fpfmt Fmt, int Bits> constexpr bool is_wide_scale = is_wide<Fmt,Bits> && is_scale_fmt(Fmt);
template <fpfmt Fmt> constexpr bool is_64bit = is_wide_notscale<Fmt, 64>;
template <fpfmt Fmt> constexpr bool is_32bit = is_wide_notscale<Fmt, 32>;
template <fpfmt Fmt> constexpr bool is_16bit = is_wide_notscale<Fmt, 16>;
template <fpfmt Fmt> constexpr bool is_8bit = is_wide_notscale<Fmt, 8>;
template <fpfmt Fmt> constexpr bool is_6bit = is_wide_notscale<Fmt, 6>;
template <fpfmt Fmt> constexpr bool is_4bit = is_wide_notscale<Fmt, 4>;
template <fpfmt Fmt> constexpr bool is_8bit_scale = is_wide_scale<Fmt, 8>;
// clang-format on

// clang-format off
template <fpfmt Fmt> struct base_storage_type { using type = uint32_t; };
template <> struct base_storage_type<fpfmt::e11m52> { using type = double; };
template <> struct base_storage_type<fpfmt::e8m23> { using type = float; };
template <> struct base_storage_type<fpfmt::e8m10> { using type = float; };
template <> struct base_storage_type<fpfmt::e5m10> { using type = _Float16; };
template <> struct base_storage_type<fpfmt::e8m7> { using type = __bf16; };
template <> struct base_storage_type<fpfmt::ue8m0> { using type = int; };
// clang-format on
template <fpfmt Fmt>
using base_storage_type_t = typename base_storage_type<Fmt>::type;
template <fpfmt Fmt, int NumItems>
constexpr int storage_vector_length =
    NumItems * bits_per_item(Fmt) / (8 * sizeof(base_storage_type_t<Fmt>));
template <fpfmt Fmt, int NumItems>
using storage_type_t =
    __attribute__((ext_vector_type(storage_vector_length<Fmt, NumItems>))) base_storage_type_t<Fmt>;

// Defined in mathutil.h, where host-only code can reach them.
using ::ilog2;
using ::is_power_of_two;

template <std::integral T>
constexpr auto next_power_of_two(T x) -> T
{
    int y = 1;
    while(y < x)
        y *= 2;
    return y;
}

// Calls f with std::integral_constant<int, I>() for each I of the sequence, in order.
//
// Note: what f captures, by reference or by value, reaches its body through the closure, and IPSCCP
// does not propagate through it: a captured LDS pointer or constant stays unknown to the calls in
// f. Inlining runs bottom-up, so those calls are inlined and simplified with it unknown, and the
// shape they take (64-bit generic addresses, say) survives f being inlined into its caller. Where
// that matters, fold over the sequence in a named function that takes the values as arguments;
// see the multi-plane load_tile.
template <typename F, int... Is>
__device__ __forceinline__ constexpr void static_unroll(std::integer_sequence<int, Is...> trips,
                                                        F&& f)
{
    (f(std::integral_constant<int, Is>()), ...);
}

template <int TripCount, typename F>
__device__ __forceinline__ constexpr void static_unroll(F&& f)
{
    static_unroll(std::make_integer_sequence<int, TripCount>{}, std::forward<F>(f));
}

///////////////////////////
////// Architecture ///////
///////////////////////////

template <typename T>
concept device_arch = requires(T t)
{
    {T::wave_size};
};

///////////////////////////
////// Register tile //////
///////////////////////////

template <typename T>
concept reg_tile_concept = requires(T & t, int mb, int nb)
{
    typename T::matrix;
    {
        T::row_blocks
    } -> std::same_as<const int&>;
    {
        T::col_blocks
    } -> std::same_as<const int&>;
    {
        t.block(mb, nb)
    } -> std::same_as<typename T::matrix&>;
};

template <typename Matrix, int RowBlocks, int ColBlocks, int Stride, bool Owner = false>
struct reg_tile_base
{
    using matrix = Matrix;
    using container_t =
        std::conditional_t<Owner, std::array<Matrix, RowBlocks * ColBlocks>, Matrix*>;
    static constexpr int row_blocks = RowBlocks;
    static constexpr int col_blocks = ColBlocks;
    static constexpr int stride     = Stride;

    container_t blocks;

    inline __device__ auto block(int mb, int nb) -> matrix& { return blocks[mb * stride + nb]; }
    inline __device__ auto block(int mb, int nb) const -> matrix const&
    {
        return blocks[mb * stride + nb];
    }

    template <int SubRowBlocks, int SubColBlocks>
    inline __device__ auto sub(int mb0,
                               int nb0) -> reg_tile_base<Matrix, SubRowBlocks, SubColBlocks, Stride>
    {
        static_assert(SubRowBlocks <= RowBlocks);
        static_assert(SubColBlocks <= ColBlocks);
        return {&block(mb0, nb0)};
    }
};

template <typename Matrix, int RowBlocks, int ColBlocks>
struct reg_tile : reg_tile_base<Matrix, RowBlocks, ColBlocks, ColBlocks, true>
{
};

// Zeroes a register tile. Assigns a value-initialized matrix, so nothing writes the tile's
// storage vector through a narrower type than the one it was declared with.
template <reg_tile_concept RegTile>
inline __device__ void zero_tile(RegTile& tile)
{
#pragma unroll
    for(int mb = 0; mb < RegTile::row_blocks; ++mb)
#pragma unroll
        for(int nb = 0; nb < RegTile::col_blocks; ++nb)
            tile.block(mb, nb) = typename RegTile::matrix{};
}

// By default the block loops are left to the compiler, which may keep them rolled; Unroll = true
// unrolls them at compile time. Mode picks how a tf32 split recovers f32(big); anything but the
// default needs an arch whose split casts take a bf16_split_tag.
template <bool Unroll          = false,
          bf16_split_mode Mode = bf16_split_mode::readback,
          typename Dest,
          typename Src>
inline __device__ void tile_cast(Dest& dest, Src const& src)
{
    using arch = typename Dest::matrix::arch;
    static_assert(std::is_same_v<arch, typename Src::matrix::arch>);
    static_assert(Dest::row_blocks == Src::row_blocks);
    static_assert(Dest::col_blocks == Src::col_blocks);
    auto cast = [&](auto mb, auto nb) {
        if constexpr(Mode == bf16_split_mode::readback)
            arch::matrix_cast(dest.block(mb, nb), src.block(mb, nb));
        else
            arch::matrix_cast(dest.block(mb, nb), src.block(mb, nb), bf16_split_tag<Mode>{});
    };
    if constexpr(Unroll)
    {
        static_unroll<Dest::row_blocks>(
            [&](auto mb) { static_unroll<Dest::col_blocks>([&](auto nb) { cast(mb, nb); }); });
    }
    else
    {
        for(int mb = 0; mb < Dest::row_blocks; ++mb)
            for(int nb = 0; nb < Dest::col_blocks; ++nb)
                cast(mb, nb);
    }
}


///////////////////////////
///////// Actions /////////
///////////////////////////

__device__ __forceinline__ auto lane_id() -> int
{
    return threadIdx.x % warpSize;
}

__device__ __forceinline__ auto wave_id() -> int
{
    return __builtin_amdgcn_readfirstlane(threadIdx.x / warpSize);
}

// Lane index within the wave, from mbcnt so v0 (threadIdx.x) can die; LICM cannot hoist the asm.
__device__ __forceinline__ auto volatile_lane_id() -> int
{
    int result;
    asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0\n\t"
                 "v_mbcnt_hi_u32_b32 %0, -1, %0"
                 : "=v"(result));
    return result;
}

// A workgroup barrier that orders LDS accesses only, as OpenCL's barrier(CLK_LOCAL_MEM_FENCE).
//
// s_barrier orders execution only; the release fence before it and the acquire fence after it
// make each wave wait for its outstanding LDS accesses. __syncthreads() also fences global
// memory, which retires outstanding global stores before the barrier.
__device__ __forceinline__ void lds_barrier()
{
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Whether pin_sgpr pins. Its asm takes an SGPR, which holds a value only where the compiler proves
// it uniform: at -O0 values are reloaded from the stack, which is per lane, and where lambdas stay
// out of line, at -Oz or under -fno-inline, their arguments are VGPRs and what they capture lives
// on the stack. -Os defines the same macros as -Oz.
#if defined(__OPTIMIZE__) && !defined(__OPTIMIZE_SIZE__) && !defined(__NO_INLINE__)
constexpr bool enable_pin_sgpr = true;
#else
constexpr bool enable_pin_sgpr = false;
#endif

// x in an SGPR; LICM cannot hoist the asm or what is computed from it. Without enable_pin_sgpr it
// returns x as is.
template <class T>
__device__ __forceinline__ auto pin_sgpr(T x) -> T
{
    if constexpr(enable_pin_sgpr)
        asm volatile("" : "+s"(x));
    return x;
}

// x in a VGPR; LICM cannot hoist the asm or what is computed from it.
template <class T>
__device__ __forceinline__ auto pin_vgpr(T x) -> T
{
    asm volatile("" : "+v"(x));
    return x;
}

// Keeps the instructions that write a's and b's blocks ahead of this point.
//
// One asm statement per pair of blocks: a separate asm for each tile's block raised VGPR use and
// scratch.
template <reg_tile_concept RegTile>
__device__ __forceinline__ void pin(RegTile& a, RegTile& b)
{
#pragma unroll
    for(int mb = 0; mb < RegTile::row_blocks; ++mb)
#pragma unroll
        for(int nb = 0; nb < RegTile::col_blocks; ++nb)
            asm volatile("" : "+v"(a.block(mb, nb).data), "+v"(b.block(mb, nb).data));
}

template <int num_rounds, int num_waves, typename F>
__device__ constexpr void wave_distribute(int wave, F&& f)
{
    constexpr int num_rounds_per_wave = num_rounds / num_waves;
    constexpr int remainder_rounds    = num_rounds - num_rounds_per_wave * num_waves;
#pragma unroll
    for(int i = 0; i < num_rounds_per_wave; ++i)
    {
        f(i + num_rounds_per_wave * wave);
    }
    if constexpr(remainder_rounds > 0)
    {
        if(wave < remainder_rounds)
        {
            f(num_rounds_per_wave * num_waves + wave);
        }
    }
}

// Distribute num_rounds rounds over num_workers workers, where the number of workers is only known
// at runtime, e.g. when the work is shared between the workgroups of a cluster. Unlike
// wave_distribute, which gives each wave a contiguous block of rounds, the rounds are
// interleaved: worker calls f(worker), f(worker + num_workers), and so on. That needs no division
// by num_workers. Workers beyond num_rounds do nothing. worker and num_workers should be
// wave-uniform, with 0 <= worker < num_workers, so that the loop stays scalar.
template <int num_rounds, typename F>
__device__ constexpr void worker_distribute(int worker, int num_workers, F&& f)
{
    for(int round = worker; round < num_rounds; round += num_workers)
    {
        f(round);
    }
}

struct buffer_load_to_lds_config
{
    int rows;
    int cols;
    int bytes_per_lane;
    int num_waves;

    template <device_arch Arch, typename T>
    __device__ constexpr auto num_rounds() const
    {
        return 1 + (rows * cols * sizeof(T) - 1) / (Arch::wave_size * bytes_per_lane);
    }
    template <device_arch Arch, typename T>
    __device__ constexpr auto min_loads_per_wave() const
    {
        return num_rounds<Arch, T>() / num_waves;
    }
    template <device_arch Arch, typename T>
    __device__ constexpr auto max_loads_per_wave() const
    {
        return 1 + (num_rounds<Arch, T>() - 1) / num_waves;
    }
};
template <device_arch Arch, buffer_load_to_lds_config cfg, typename T, typename SwizzleInv>
__device__ __forceinline__ void buffer_load_to_lds(int wave,
                                                   typename Arch::buffer_t global_buffer,
                                                   tensor_view<2> const& global_view,
                                                   std::array<int, 2> global_offset,
                                                   SwizzleInv&& swizzle_inv,
                                                   T* lds_ptr,
                                                   int lds_offset)
{
    using load_inst            = typename Arch::template buffer_load_lds<cfg.bytes_per_lane>;
    const auto lane            = lane_id();
    constexpr int num_rounds   = cfg.num_rounds<Arch, T>();
    constexpr int lane_stride  = cfg.bytes_per_lane / sizeof(T);
    constexpr int round_stride = Arch::wave_size * lane_stride;
    // Byte offsets are unsigned 32-bit (see buffer_load_lds), so compute them as such.
    const auto s_offset = static_cast<uint32_t>(global_view(global_offset[0], global_offset[1])) *
                          static_cast<uint32_t>(sizeof(T));
    wave_distribute<num_rounds, cfg.num_waves>(wave, [&](int round) {
        void* lds_dest      = lds_ptr + lds_offset + round * round_stride;
        const auto [mm, kk] = swizzle_inv(round * round_stride + lane * lane_stride);
        const auto v_offset =
            static_cast<uint32_t>(global_view.delta(mm, kk)) * static_cast<uint32_t>(sizeof(T));
        load_inst::load(global_buffer, lds_dest, v_offset, s_offset);
    });
}
template <device_arch Arch,
          buffer_load_to_lds_config cfg,
          typename VSOffsetMap,
          typename T,
          typename SwizzleInv>
__device__ __forceinline__ void buffer_load_to_lds(int wave,
                                                   typename Arch::buffer_t global_buffer,
                                                   VSOffsetMap&& vsoffset,
                                                   SwizzleInv&& swizzle_inv,
                                                   T* lds_ptr,
                                                   int lds_offset)
{
    using load_inst          = typename Arch::template buffer_load_lds<cfg.bytes_per_lane>;
    const auto lane          = lane_id();
    constexpr int num_rounds = cfg.num_rounds<Arch, T>();
    const int lane_stride    = cfg.bytes_per_lane / sizeof(T);
    const int round_stride   = Arch::wave_size * lane_stride;
    wave_distribute<num_rounds, cfg.num_waves>(wave, [&](int round) {
        void* lds_dest                = lds_ptr + lds_offset + round * round_stride;
        const auto [mm, kk]           = swizzle_inv(round * round_stride + lane * lane_stride);
        const auto [voffset, soffset] = vsoffset(mm, kk);
        load_inst::load(global_buffer, lds_dest, voffset, soffset);
    });
}
// Load round `round` of the LDS block at lds_ptr.
//
// A round is Arch::wave_size × BytesPerLane bytes, each lane loading BytesPerLane bytes at
// v_offset + s_offset.
//
// buffer_load_to_lds assigns rounds to waves with wave_distribute; this form takes the round, the
// buffer and the lanes' offsets from a caller that chooses them at run time.
template <device_arch Arch, int BytesPerLane, typename T>
__device__ __forceinline__ void buffer_load_to_lds_round(typename Arch::buffer_t global_buffer,
                                                         T* lds_ptr,
                                                         int round,
                                                         uint32_t v_offset,
                                                         uint32_t s_offset = 0)
{
    using load_inst            = typename Arch::template buffer_load_lds<BytesPerLane>;
    constexpr int round_stride = Arch::wave_size * BytesPerLane / static_cast<int>(sizeof(T));
    load_inst::load(global_buffer, lds_ptr + round * round_stride, v_offset, s_offset);
}

// CachePolicy is the architecture's cache policy operand, as async_config::cache_policy. It comes
// before the deduced parameters so a caller can set it as buffer_store<BytesPerLane, Policy>.
template <int BytesPerLane, int CachePolicy = 0, reg_tile_concept RegTile, typename VOffsetMap>
__device__ __forceinline__ void buffer_store(typename RegTile::matrix::arch::buffer_t global_buffer,
                                             RegTile& rt,
                                             VOffsetMap&& voffset)
{
    using arch               = typename RegTile::matrix::arch;
    using store_inst         = typename arch::template buffer_store<BytesPerLane, CachePolicy>;
    using type               = packed_type<BytesPerLane>;
    constexpr int bpi        = bits_per_item(RegTile::matrix::fmt);
    constexpr int num_rounds = RegTile::matrix::num_items * bpi / (8 * BytesPerLane);
    constexpr int num_items_per_round = RegTile::matrix::num_items / num_rounds;
    const int lane                    = lane_id();
#pragma unroll
    for(int mb = 0; mb < RegTile::row_blocks; ++mb)
    {
#pragma unroll
        for(int nb = 0; nb < RegTile::col_blocks; ++nb)
        {
#pragma unroll
            for(int rnd = 0; rnd < num_rounds; ++rnd)
            {
                const auto item0 = rnd * num_items_per_round;
                const auto coord = RegTile::matrix::map({lane, item0});
                // Unsigned, as the hardware reads it (see buffer_store).
                const auto v_offset = static_cast<uint32_t>(voffset(mb, nb, coord[0], coord[1]));
                store_inst::store(
                    global_buffer, reinterpret_cast<type*>(&rt.block(mb, nb)) + rnd, v_offset, 0);
            }
        }
    }
}

// As buffer_store, with each block's offset in the store instruction's SGPR offset.
//
// soffset(mb, nb) gives block (mb, nb)'s wave-uniform byte offset and voffset the rest.
// StoresPerClause > 0 puts an s_nop after every StoresPerClause stores, which ends the clause.
template <int BytesPerLane,
          int CachePolicy     = 0,
          int StoresPerClause = 0,
          reg_tile_concept RegTile,
          typename VOffsetMap,
          typename SOffsetMap>
__device__ __forceinline__ void buffer_store(typename RegTile::matrix::arch::buffer_t global_buffer,
                                             RegTile& rt,
                                             VOffsetMap&& voffset,
                                             SOffsetMap&& soffset)
{
    using arch               = typename RegTile::matrix::arch;
    using store_inst         = typename arch::template buffer_store<BytesPerLane, CachePolicy>;
    using type               = packed_type<BytesPerLane>;
    constexpr int bpi        = bits_per_item(RegTile::matrix::fmt);
    constexpr int num_rounds = RegTile::matrix::num_items * bpi / (8 * BytesPerLane);
    constexpr int num_items_per_round = RegTile::matrix::num_items / num_rounds;
    constexpr int num_stores          = RegTile::row_blocks * RegTile::col_blocks * num_rounds;
    const int lane                    = lane_id();
#pragma unroll
    for(int mb = 0; mb < RegTile::row_blocks; ++mb)
    {
#pragma unroll
        for(int nb = 0; nb < RegTile::col_blocks; ++nb)
        {
            const auto s_offset = static_cast<uint32_t>(soffset(mb, nb));
#pragma unroll
            for(int rnd = 0; rnd < num_rounds; ++rnd)
            {
                const auto item0    = rnd * num_items_per_round;
                const auto coord    = RegTile::matrix::map({lane, item0});
                const auto v_offset = static_cast<uint32_t>(voffset(mb, nb, coord[0], coord[1]));
                store_inst::store(global_buffer,
                                  reinterpret_cast<type*>(&rt.block(mb, nb)) + rnd,
                                  v_offset,
                                  s_offset);
                if constexpr(StoresPerClause > 0)
                {
                    const int i = (mb * RegTile::col_blocks + nb) * num_rounds + rnd + 1;
                    if(i % StoresPerClause == 0 && i < num_stores)
                        asm volatile("s_nop 0");
                }
            }
        }
    }
}

struct async_config
{
    int rows;
    int cols;
    int bytes_per_lane;
    int num_waves;
    // The cache policy operand of the memory instruction, in the architecture's own encoding (for
    // cdna5 see arch_mi400::make_cache_flags, for cdna4 the buffer instruction's aux bits). The
    // default 0 is the default policy of both.
    int cache_policy = 0;

    template <device_arch Arch, typename T>
    __device__ constexpr auto num_rounds() const
    {
        return rows * cols * sizeof(T) / (Arch::wave_size * bytes_per_lane);
    }

    template <device_arch Arch, typename T>
    __device__ constexpr auto index(int round, int lane) const -> std::array<int, 2>
    {
        const int items_per_lane  = bytes_per_lane / sizeof(T);
        const int items_per_round = Arch::wave_size * items_per_lane;
        const int lane_offset     = items_per_lane * lane;
        int r, c;
        // The general formula is
        // offset = round * items_per_round + lane_offset;
        // r      = offset / cols;
        // c      = offset % cols;
        //
        // if cols >= items_per_round and cols % items_per_round == 0 then
        // using lane_offset < items_per_round we have
        // r = round * items_per_round / cols + lane_offset / cols
        //   = round / (cols / items_per_round)
        // c = round * items_per_round % cols + lane_offset % cols
        //   = round % (cols / items_per_round) + lane_offset
        if(cols >= items_per_round && cols % items_per_round == 0)
        {
            const int rounds_per_col = cols / items_per_round;
            r                        = round / rounds_per_col;
            c                        = round % rounds_per_col * items_per_round + lane_offset;
        }
        // if items_per_round >= cols and items_per_round % cols == 0 then
        // r = round * items_per_round / cols + lane_offset / cols
        //   = round * (items_per_round / cols) + lane_offset / cols
        // c = round * items_per_round % cols + lane_offset % cols
        //   = lane_offset % cols
        else if(items_per_round >= cols && items_per_round % cols == 0)
        {
            const int cols_per_round = items_per_round / cols;
            r                        = round * cols_per_round + lane_offset / cols;
            c                        = lane_offset % cols;
        }
        else
        {
            const int offset = round * items_per_round + lane_offset;
            r                = offset / cols;
            c                = offset % cols;
        }
        return {r, c};
    }
};
template <device_arch Arch,
          async_config cfg,
          typename VSOffsetMap,
          typename T,
          typename LDSLayoutMap>
__device__ __forceinline__ void buffer_store_from_lds(int wave,
                                                      typename Arch::buffer_t global_buffer,
                                                      VSOffsetMap&& vsoffset,
                                                      T* lds_ptr,
                                                      LDSLayoutMap&& lds_layout)
{
    static_assert(cfg.bytes_per_lane >= sizeof(T) && cfg.bytes_per_lane % sizeof(T) == 0);
    using store_inst         = Arch::template buffer_store<cfg.bytes_per_lane, cfg.cache_policy>;
    using type               = packed_type<cfg.bytes_per_lane>;
    constexpr int num_rounds = cfg.num_rounds<Arch, T>();
    const auto lane          = lane_id();
    wave_distribute<num_rounds, cfg.num_waves>(wave, [&](int round) {
        const auto [r, c]             = cfg.index<Arch, T>(round, lane);
        type* data                    = reinterpret_cast<type*>(lds_ptr + lds_layout(r, c));
        const auto [voffset, soffset] = vsoffset(r, c);
        store_inst::store(global_buffer, data, voffset, soffset);
    });
}

template <device_arch Arch, async_config cfg, typename T, typename VOffsetMap, typename Swizzle>
__device__ __forceinline__ void global_load_async_to_lds(int wave,
                                                         T* global_ptr,
                                                         VOffsetMap&& voffset,
                                                         T* lds_ptr,
                                                         Swizzle&& swizzle)
{
    static_assert(cfg.bytes_per_lane >= sizeof(T) && cfg.bytes_per_lane % sizeof(T) == 0);
    using load_inst =
        typename Arch::template global_load_async_to_lds<cfg.bytes_per_lane, cfg.cache_policy>;
    const auto lane      = lane_id();
    const int num_rounds = cfg.num_rounds<Arch, T>();
    wave_distribute<num_rounds, cfg.num_waves>(wave, [&](int round) {
        const auto [r, c] = cfg.index<Arch, T>(round, lane);
        load_inst::load(global_ptr + voffset(r, c), lds_ptr + swizzle(r, c));
    });
}

template <device_arch Arch, async_config cfg, typename T, typename VOffsetMap, typename Swizzle>
__device__ __forceinline__ void global_store_async_from_lds(int wave,
                                                            T* global_ptr,
                                                            VOffsetMap&& voffset,
                                                            T* lds_ptr,
                                                            Swizzle&& swizzle)
{
    static_assert(cfg.bytes_per_lane >= sizeof(T) && cfg.bytes_per_lane % sizeof(T) == 0);
    using store_inst =
        typename Arch::template global_store_async_from_lds<cfg.bytes_per_lane, cfg.cache_policy>;
    const auto lane      = lane_id();
    const int num_rounds = cfg.num_rounds<Arch, T>();
    wave_distribute<num_rounds, cfg.num_waves>(wave, [&](int round) {
        const auto [r, c] = cfg.index<Arch, T>(round, lane);
        store_inst::store(global_ptr + voffset(r, c), lds_ptr + swizzle(r, c));
    });
}
template <device_arch Arch,
          async_config cfg,
          typename T,
          typename InBoundsMap,
          typename VOffsetMap,
          typename Swizzle>
__device__ __forceinline__ void global_store_async_from_lds_checked(int wave,
                                                                    T* global_ptr,
                                                                    InBoundsMap&& in_bounds,
                                                                    VOffsetMap&& voffset,
                                                                    T* lds_ptr,
                                                                    Swizzle&& swizzle)
{
    static_assert(cfg.bytes_per_lane >= sizeof(T) && cfg.bytes_per_lane % sizeof(T) == 0);
    using store_inst =
        typename Arch::template global_store_async_from_lds<cfg.bytes_per_lane, cfg.cache_policy>;
    const auto lane      = lane_id();
    const int num_rounds = cfg.num_rounds<Arch, T>();
    wave_distribute<num_rounds, cfg.num_waves>(wave, [&](int round) {
        const auto [r, c] = cfg.index<Arch, T>(round, lane);
        if(in_bounds(r, c))
        {
            store_inst::store(global_ptr + voffset(r, c), lds_ptr + swizzle(r, c));
        }
    });
}

// Stores rt to global memory, each store of BytesPerLane bytes issued only when
// in_bounds(mb, nb, m, n) holds at the store's first item. voffset may return a 64-bit offset.
template <int BytesPerLane,
          typename T,
          reg_tile_concept RegTile,
          typename VOffsetMap,
          typename InBoundsMap>
__device__ __forceinline__ void
global_store_checked(T* global_ptr, RegTile& rt, VOffsetMap&& voffset, InBoundsMap&& in_bounds)
{
    using type                        = packed_type<BytesPerLane>;
    constexpr int bpi                 = bits_per_item(RegTile::matrix::fmt);
    constexpr int num_rounds          = RegTile::matrix::num_items * bpi / (8 * BytesPerLane);
    constexpr int num_items_per_round = RegTile::matrix::num_items / num_rounds;
    const int lane                    = lane_id();
#pragma unroll
    for(int mb = 0; mb < RegTile::row_blocks; ++mb)
    {
#pragma unroll
        for(int nb = 0; nb < RegTile::col_blocks; ++nb)
        {
#pragma unroll
            for(int rnd = 0; rnd < num_rounds; ++rnd)
            {
                const auto item0 = rnd * num_items_per_round;
                const auto coord = RegTile::matrix::map({lane, item0});
                if(in_bounds(mb, nb, coord[0], coord[1]))
                    *reinterpret_cast<type*>(global_ptr + voffset(mb, nb, coord[0], coord[1])) =
                        *(reinterpret_cast<type*>(&rt.block(mb, nb)) + rnd);
            }
        }
    }
}

template <int BytesPerLane, typename T, reg_tile_concept RegTile, typename VOffsetMap>
__device__ __forceinline__ void global_store(T* global_ptr, RegTile& rt, VOffsetMap&& voffset)
{
    global_store_checked<BytesPerLane>(
        global_ptr, rt, std::forward<VOffsetMap>(voffset), [](int, int, int, int) { return true; });
}

///////////////////////////
///////// Planes //////////
///////////////////////////

// A multi-plane matrix holds no `.data`, but `planes`, an array of num_planes regular matrices
// whose sum it represents. e8m10_e8m7x2split is two e8m7 planes, x ~ big + small; an Ozaki-style
// format would be more slices of one plane type.
template <typename M>
concept multi_plane_matrix_concept = requires(M & m)
{
    typename M::plane_matrix;
    {
        M::num_planes
    } -> std::convertible_to<int>;
    {
        m.planes[0]
    } -> std::same_as<typename M::plane_matrix&>;
};

namespace detail
{
template <typename X>
constexpr auto num_planes_of() -> int
{
    if constexpr(reg_tile_concept<X>)
        return num_planes_of<std::remove_cv_t<typename X::matrix>>();
    else if constexpr(multi_plane_matrix_concept<X>)
        return X::num_planes;
    else
        return 1;
}
} // namespace detail

// Number of planes of a matrix or of a register tile's blocks. Every matrix that is not
// multi-plane is its single plane 0, so code that walks the planes of an operand handles both.
template <typename X>
constexpr int num_planes = detail::num_planes_of<std::remove_cv_t<X>>();

// The matrix type of plane I of matrix M.
template <int I, typename M>
struct plane_type
{
    static_assert(I == 0, "plane index out of range");
    using type = M;
};
template <int I, multi_plane_matrix_concept M>
struct plane_type<I, M>
{
    static_assert(0 <= I && I < M::num_planes, "plane index out of range");
    using type = typename M::plane_matrix;
};
template <int I, typename M>
using plane_t = typename plane_type<I, M>::type;

// Plane I of a matrix, as a regular matrix of type plane_t.
template <int I, typename M>
requires(!reg_tile_concept<std::remove_cv_t<M>>) __device__ constexpr auto plane(M& m) -> auto&
{
    static_assert(0 <= I && I < num_planes<M>, "plane index out of range");
    if constexpr(multi_plane_matrix_concept<std::remove_cv_t<M>>)
        return m.planes[I];
    else
        return m;
}

// Plane I of every block of a register tile; a reg_tile whose blocks are plane matrices, so it
// goes wherever a tile does (load_tile, store_tile, ...). Refers to the tile, which must outlive
// it.
template <reg_tile_concept RegTile, int I>
struct reg_tile_plane
{
    using matrix                    = plane_t<I, typename RegTile::matrix>;
    static constexpr int row_blocks = RegTile::row_blocks;
    static constexpr int col_blocks = RegTile::col_blocks;

    RegTile* tile;

    inline __device__ auto block(int mb, int nb) const -> matrix&
    {
        return plane<I>(tile->block(mb, nb));
    }
};

template <int I, reg_tile_concept RegTile>
__device__ constexpr auto plane(RegTile& rt) -> reg_tile_plane<RegTile, I>
{
    return {&rt};
}

// Which plane of its matrix a tile's blocks are: I for a plane view, 0 for any other tile.
template <typename RegTile>
constexpr int plane_index = 0;
template <reg_tile_concept RegTile, int I>
constexpr int plane_index<reg_tile_plane<RegTile, I>> = I;

template <typename RegTile>
constexpr bool is_reg_tile_plane = false;
template <reg_tile_concept RegTile, int I>
constexpr bool is_reg_tile_plane<reg_tile_plane<RegTile, I>> = true;

// A forwarding-reference tile argument: any tile as an lvalue, or a plane view, which only refers
// to its tile, as a temporary. A temporary owning tile is rejected, since whatever is written into
// it would be lost.
template <typename T>
concept reg_tile_arg = reg_tile_concept<std::remove_cvref_t<T>> &&
                       (std::is_lvalue_reference_v<T> || is_reg_tile_plane<std::remove_cvref_t<T>>);

// Drives a tiled register load: for each block/round it maps the lane's element
// to a (row,col) coord, asks `map` for the source offset, and issues LoadInst.
// Address-space-agnostic (the LoadInst + `base` pointer decide LDS vs global),
// so despite historical usage it is not LDS-specific.
//
// plane_stride is how far each plane sits past the one before: a view of plane I loads from
// base + I * plane_stride, any other tile from base, so 16-bit and split operands load through the
// same call. (A forwarding overload instead makes some 16-bit direct_wgrad configs spill.)
//
// A plane view only refers to its tile, so unlike a tile it may be a temporary: one plane of a
// split tile loads as load_tile<Inst>(bunnies::plane<1>(rt), ...). An owning tile must be an
// lvalue; a temporary one would take the load and be destroyed with it.
template <typename LoadInst, reg_tile_arg RegTile, typename MemT, typename Map>
requires(num_planes<std::remove_reference_t<RegTile>> == 1) __device__
    void load_tile(RegTile&& rt, MemT* base, Map&& map, int plane_stride = 0)
{
    using tile_t = std::remove_cvref_t<RegTile>;
    using matrix = typename tile_t::matrix;
    if constexpr(plane_index<tile_t> > 0)
        base += plane_index<tile_t> * plane_stride;

    using ld_t                        = typename LoadInst::type;
    constexpr int bpi                 = bits_per_item(matrix::fmt);
    constexpr int num_items_per_round = LoadInst::bits_per_load / bpi;
    constexpr int num_rounds          = matrix::num_items / num_items_per_round;
    const int lane                    = lane_id();
#pragma unroll
    for(int mb = 0; mb < tile_t::row_blocks; ++mb)
    {
#pragma unroll
        for(int nb = 0; nb < tile_t::col_blocks; ++nb)
        {
#pragma unroll
            for(int rnd = 0; rnd < num_rounds; ++rnd)
            {
                const auto laneitem = LoadInst::map(lane, rnd * num_items_per_round, bpi);
                const auto coord    = matrix::map(laneitem);
                const int offset    = map(mb, nb, coord[0], coord[1]);
                LoadInst::load(base + offset,
                               reinterpret_cast<ld_t*>(&rt.block(mb, nb).data) + rnd);
            }
        }
    }
}

namespace detail
{
template <typename LoadInst, typename RegTile, typename MemT, typename Map, int... Ps>
__device__ __forceinline__ void
load_planes(std::integer_sequence<int, Ps...>, RegTile& rt, MemT* base, Map& map, int plane_stride)
{
    (load_tile<LoadInst>(plane<Ps>(rt), base, map, plane_stride), ...);
}
} // namespace detail

// load_tile of a multi-plane tile: plane by plane, each as the regular matrix it is, plane P
// through the same map from base + P * plane_stride. Pass a constant stride so it folds into the
// load's offset field.
//
// The planes fold in a named function, not static_unroll: the loop's lambda would hold base in
// its closure, so IPSCCP could not replace the single-plane load_tile's base with the LDS array,
// and that load_tile's addresses would stay 64-bit generic, making some patch_embed tf32 configs
// spill. Each plane goes to the single-plane overload with plane_stride, which offsets it.
template <typename LoadInst, reg_tile_concept RegTile, typename MemT, typename Map>
requires(num_planes<RegTile> > 1) __device__
    void load_tile(RegTile& rt, MemT* base, Map&& map, int plane_stride)
{
    detail::load_planes<LoadInst>(
        std::make_integer_sequence<int, num_planes<RegTile>>{}, rt, base, map, plane_stride);
}

// Like load_tile, but only the rounds whose representative element is non-zero
// (per `nzmap`) are loaded; the rest keep their pre-zeroed register contents.
// This drives structured-sparse (e.g. block-diagonal grouped) operands where a
// lane covers only a contiguous run of a larger tile. Address-space-agnostic:
// `ptr_base` may point to LDS or global, so it serves both `ds_load*` and
// `global_load*` LoadInsts.
template <typename LoadInst,
          reg_tile_concept RegTile,
          typename MemT,
          typename Map,
          typename NonZeroMap>
__device__ void load_sparse(RegTile& rt, MemT* ptr_base, Map&& map, NonZeroMap&& nzmap)
{
    using ld_t                        = typename LoadInst::type;
    constexpr int bpi                 = bits_per_item(RegTile::matrix::fmt);
    constexpr int num_items_per_round = LoadInst::bits_per_load / bpi;
    constexpr int num_rounds          = RegTile::matrix::num_items / num_items_per_round;
    const int lane                    = lane_id();
#pragma unroll
    for(int mb = 0; mb < RegTile::row_blocks; ++mb)
    {
#pragma unroll
        for(int nb = 0; nb < RegTile::col_blocks; ++nb)
        {
#pragma unroll
            for(int rnd = 0; rnd < num_rounds; ++rnd)
            {
                const auto laneitem = LoadInst::map(lane, rnd * num_items_per_round, bpi);
                const auto coord    = RegTile::matrix::map(laneitem);
                if(nzmap(mb, nb, coord[0], coord[1]))
                {
                    const int offset = map(mb, nb, coord[0], coord[1]);
                    LoadInst::load(ptr_base + offset,
                                   reinterpret_cast<ld_t*>(&rt.block(mb, nb).data) + rnd);
                }
            }
        }
    }
}

// store_tile's body, with the lane from lane_of().
// Calling lane_id inside keeps its range [0, 64) known where store_tile_lane is not inlined.
template <typename StoreInst,
          reg_tile_concept RegTile,
          typename MemT,
          typename Map,
          typename LaneOf>
__device__ void store_tile_lane(RegTile& rt, MemT* base, Map&& map, LaneOf&& lane_of)
{
    using st_t                        = typename StoreInst::type;
    constexpr int bpi                 = bits_per_item(RegTile::matrix::fmt);
    constexpr int num_items_per_round = StoreInst::bits_per_store / bpi;
    constexpr int num_rounds          = RegTile::matrix::num_items / num_items_per_round;
    const int lane                    = lane_of();
#pragma unroll
    for(int mb = 0; mb < RegTile::row_blocks; ++mb)
    {
#pragma unroll
        for(int nb = 0; nb < RegTile::col_blocks; ++nb)
        {
#pragma unroll
            for(int rnd = 0; rnd < num_rounds; ++rnd)
            {
                const auto laneitem = StoreInst::map(lane, rnd * num_items_per_round, bpi);
                const auto coord    = RegTile::matrix::map(laneitem);
                const int offset    = map(mb, nb, coord[0], coord[1]);
                StoreInst::store(base + offset,
                                 reinterpret_cast<st_t*>(&rt.block(mb, nb).data) + rnd);
            }
        }
    }
}

template <typename StoreInst, reg_tile_concept RegTile, typename MemT, typename Map>
__device__ __forceinline__ void store_tile(RegTile& rt, MemT* base, Map&& map)
{
    store_tile_lane<StoreInst>(rt, base, std::forward<Map>(map), [] { return lane_id(); });
}

// lane is a parameter so a caller can pass volatile_lane_id, which keeps LICM from hoisting the
// addresses.
template <typename StoreInst, reg_tile_concept RegTile, typename MemT, typename Map>
__device__ __forceinline__ void store_tile(RegTile& rt, MemT* base, Map&& map, int lane)
{
    store_tile_lane<StoreInst>(rt, base, std::forward<Map>(map), [lane] { return lane; });
}

// Prefetch MxN matrix stored in row-major format, i.e. address calculation is m * stride + n
struct prefetch_config
{
    int rows;
    int cols;
    int num_waves;
};
template <typename PrefetchInst, prefetch_config cfg, typename T>
__device__ static void prefetch_matrix(int wave, T const* base, int64_t stride)
{
    constexpr int cacheline_size       = PrefetchInst::cacheline_size;
    constexpr int cl_per_round         = PrefetchInst::cachelines_per_round;
    constexpr int cl_per_col           = 1 + (cfg.cols * sizeof(T) - 1) / cacheline_size;
    constexpr int num_rounds           = 1 + (cfg.rows - 1) / cl_per_round;
    constexpr bool has_remainder_round = num_rounds * cl_per_round != cfg.rows;

    const auto lane = lane_id();

    wave_distribute<num_rounds, cfg.num_waves>(wave, [&](int round) {
        const int m = round * cl_per_round;
        if(!has_remainder_round || m + lane < cfg.rows)
        {
            uint8_t const* row_ptr = reinterpret_cast<uint8_t const*>(base + stride * m);
            static_unroll<cl_per_col>([&](auto n) {
                constexpr int i_offset = cacheline_size * n;
                PrefetchInst::template fetch<i_offset>(row_ptr, sizeof(T) * stride * lane);
            });
        }
    });
}

// Prefetch an MxN matrix stored in row-major format, with the work distributed over num_workers
// workers. Like prefetch_matrix, the rows are prefetched in rounds of cachelines_per_round rows,
// one row per lane, and distributed with worker_distribute: worker takes the
// rounds worker, worker + num_workers, and so on. Unlike prefetch_matrix, the number of workers is
// a runtime value, so the work can be split across workgroups, e.g. those of a cluster that need
// the same matrix. cfg.num_waves is unused.
//
// Distributing whole rounds keeps the lane-dependent part of the address fixed, so the loop needs
// no VALU instructions (which, e.g., would not co-execute with WMMA). Workers beyond the number
// of rounds have nothing to do. worker and num_workers must be wave-uniform, with
// 0 <= worker < num_workers.
template <typename PrefetchInst, prefetch_config cfg, typename T>
__device__ static void
prefetch_matrix_distributed(int worker, int num_workers, T const* base, int64_t stride)
{
    constexpr int cacheline_size       = PrefetchInst::cacheline_size;
    constexpr int cl_per_round         = PrefetchInst::cachelines_per_round;
    constexpr int cl_per_col           = 1 + (cfg.cols * sizeof(T) - 1) / cacheline_size;
    constexpr int num_rounds           = 1 + (cfg.rows - 1) / cl_per_round;
    constexpr bool has_remainder_round = num_rounds * cl_per_round != cfg.rows;

    // Tell the compiler the rounds are wave-uniform, so that row pointers end up in SGPRs, as
    // PrefetchInst may require (prefetch_gvs takes a scalar base address).
    worker      = __builtin_amdgcn_readfirstlane(worker);
    num_workers = __builtin_amdgcn_readfirstlane(num_workers);

    const auto lane = lane_id();
    worker_distribute<num_rounds>(worker, num_workers, [&](int round) {
        const int m = round * cl_per_round;
        // Only a partial last round needs a lane mask; compare lane against a scalar so that
        // no VALU add is needed.
        if(!has_remainder_round || static_cast<int>(lane) < cfg.rows - m)
        {
            uint8_t const* row_ptr = reinterpret_cast<uint8_t const*>(base + stride * m);
            static_unroll<cl_per_col>([&](auto n) {
                constexpr int i_offset = cacheline_size * n;
                PrefetchInst::template fetch<i_offset>(row_ptr, sizeof(T) * stride * lane);
            });
        }
    });
}

// Sets the mma walk order reuse priority
enum class reuse_priority
{
    a, // Prioritize A-reuse
    b, // Prioritize B-reuse
    c, // Prioritize C-reuse
};

// Sets the mma walk order method.
enum class walk_order : int
{
    linear = 0x0, // Standard triple-nested-loop order
    gray   = 0x1, // Trips are only 1 bit flip apart according to Gray code
    free   = 0x2, // linear, without sched_group_barrier pinning each step's MFMA to the next
};

namespace detail
{
template <typename D, typename A, typename B, typename C>
__device__ void mma_assert()
{
    static_assert(std::is_same_v<typename A::matrix::arch, typename B::matrix::arch>);
    static_assert(std::is_same_v<typename A::matrix::arch, typename C::matrix::arch>);
    static_assert(std::is_same_v<typename A::matrix::arch, typename D::matrix::arch>);
    static_assert(D::matrix::use_ == use::Acc);
    static_assert(A::matrix::use_ == use::A);
    static_assert(B::matrix::use_ == use::B);
    static_assert(C::matrix::use_ == use::Acc);
    static_assert(C::matrix::rows == D::matrix::rows && C::row_blocks == D::row_blocks);
    static_assert(C::matrix::cols == D::matrix::cols && C::col_blocks == D::col_blocks);
    static_assert(C::matrix::rows == A::matrix::rows && C::row_blocks == A::row_blocks);
    static_assert(C::matrix::cols == B::matrix::cols && C::col_blocks == B::col_blocks);
    static_assert(A::matrix::cols == B::matrix::rows && A::col_blocks == B::row_blocks);
}

template <int Mb, int Nb, int Kb, int Mb_up, int Nb_up, int Kb_up, reuse_priority priority>
struct mma_trip
{
    int mb, nb, kb;
    uint32_t reuse;

    static __device__ constexpr auto to3d(int j) -> mma_trip
    {
        if constexpr(priority == reuse_priority::c)
        {
            const int kb = j % Kb_up;
            const int mb = j / Kb_up % Mb_up;
            const int nb = j / (Kb_up * Mb_up);
            return {mb, nb, kb, 0};
        }
        else if constexpr(priority == reuse_priority::a)
        {
            const int nb = j % Nb_up;
            const int mb = j / Nb_up % Mb_up;
            const int kb = j / (Mb_up * Nb_up);
            return {mb, nb, kb, 0};
        }
        const int mb = j % Mb_up;
        const int nb = j / Mb_up % Nb_up;
        const int kb = j / (Mb_up * Nb_up);
        return {mb, nb, kb, 0};
    }

    static __device__ constexpr auto from_linear(int j_1, int j) -> mma_trip
    {
        auto p_1       = to3d(j_1);
        auto p         = to3d(j);
        uint32_t reuse = 0;
        if(j_1 >= 0 && p.kb == p_1.kb)
        {
            if(p.mb == p_1.mb)
                reuse |= static_cast<uint32_t>(wmma_flag::A_reuse);
            if(p.nb == p_1.nb)
                reuse |= static_cast<uint32_t>(wmma_flag::B_reuse);
        }
        return {p.mb, p.nb, p.kb, reuse};
    }

    __device__ constexpr auto in_bounds() const -> bool { return mb < Mb && nb < Nb && kb < Kb; }
    static __device__ constexpr auto count() -> int { return Mb_up * Nb_up * Kb_up; }
};

// Calls f(p, step) for the in-bounds points p of the N-step Gray walk, where step counts the calls
// so far, so that it runs over [0, number of in-bounds points).
template <typename Trip, int I, int N, int Step, int PrevGray, int Gray, typename F>
__device__ constexpr void gray_walk_order_helper(F&& f)
{
    if constexpr(I < N)
    {
        constexpr auto p = Trip::from_linear(PrevGray, Gray);
        if constexpr(p.in_bounds())
            f(std::integral_constant<Trip, p>(), std::integral_constant<int, Step>());
        constexpr auto prev_gray = p.in_bounds() ? Gray : PrevGray;
        constexpr int next_step  = p.in_bounds() ? Step + 1 : Step;
        // Cf. https://stackoverflow.com/questions/17490431/gray-code-increment-function
        constexpr int next_gray = [] {
            if constexpr(I % 2 == 0)
            {
                return Gray ^ 1;
            }
            constexpr int h = Gray & ~(Gray - 1);
            return Gray ^ (h << 1);
        }();
        gray_walk_order_helper<Trip, I + 1, N, next_step, prev_gray, next_gray>(std::forward<F>(f));
    }
}
template <typename Trip, int N, typename F>
__device__ constexpr void gray_walk_order(F&& f)
{
    gray_walk_order_helper<Trip, 0, N, 0, -1, 0>(std::forward<F>(f));
}

// Calls f for each of the Mb * Nb * Kb blocks, and action before the block at step action_pos
// (counted from the end if negative). action runs exactly once, so it may hold a barrier signal.
template <int Mb,
          int Nb,
          int Kb,
          walk_order order,
          reuse_priority priority,
          int action_pos,
          typename F,
          typename Action = decltype([] {})>
__device__ void mma_walk(F&& f, Action&& action)
{
    constexpr int steps    = Mb * Nb * Kb;
    constexpr int action_j = action_pos < 0 ? steps + action_pos : action_pos;
    static_assert(0 <= action_j && action_j < steps, "action_pos outside the walk");
    constexpr bool gray_walk = order == walk_order::gray;
    constexpr bool barrier   = order != walk_order::free;
    if constexpr(gray_walk)
    {
        constexpr int Mb_up = next_power_of_two(Mb);
        constexpr int Nb_up = next_power_of_two(Nb);
        constexpr int Kb_up = next_power_of_two(Kb);
        using trip          = detail::mma_trip<Mb, Nb, Kb, Mb_up, Nb_up, Kb_up, priority>;
        // j counts the in-bounds steps only, which the padded walk of trip::count() steps skips
        // over when Mb, Nb or Kb is not a power of two.
        detail::gray_walk_order<trip, trip::count()>([&](auto p, auto j) {
            if constexpr(j == action_j)
                action();
            f(p);
            if constexpr(barrier)
                __builtin_amdgcn_sched_group_barrier(0x8, 1, 0);
        });
    }
    else
    {
        using trip = detail::mma_trip<Mb, Nb, Kb, Mb, Nb, Kb, priority>;
        static_unroll<trip::count()>([&](auto j) {
            if constexpr(j == action_j)
                action();
            constexpr auto p = trip::from_linear(j - 1, j);
            f(std::integral_constant<trip, p>());
            if constexpr(barrier)
                __builtin_amdgcn_sched_group_barrier(0x8, 1, 0);
        });
    }
}

constexpr auto default_walk_order     = walk_order::linear;
constexpr auto default_reuse_priority = reuse_priority::b;
} // namespace detail

template <walk_order order        = detail::default_walk_order,
          reuse_priority priority = detail::default_reuse_priority,
          int action_pos          = -1,
          typename D,
          typename A,
          typename B,
          typename C,
          typename Action = decltype([] {})>
__device__ void mma(D& d, A& a, B& b, C& c, Action&& action = {})
{
    detail::mma_assert<D, A, B, C>();

    using arch = A::matrix::arch;

    detail::mma_walk<C::row_blocks, C::col_blocks, A::col_blocks, order, priority, action_pos>(
        [&](auto p) {
        arch::template mma<p().reuse>::wmma(d.block(p().mb, p().nb),
                                            a.block(p().mb, p().kb),
                                            b.block(p().kb, p().nb),
                                            c.block(p().mb, p().nb));
    }, std::forward<Action>(action));
}

template <walk_order order        = detail::default_walk_order,
          reuse_priority priority = detail::default_reuse_priority,
          int action_pos          = -1,
          typename C,
          typename A,
          typename B,
          typename Action = decltype([] {})>
__device__ void mma(C& c, A& a, B& b, Action&& action = {})
{
    detail::mma_assert<C, A, B, C>();

    using arch = A::matrix::arch;

    static_assert(order != walk_order::gray, "Gray walk order unsupported for zero init");

    auto zero = typename C::matrix{};
    detail::mma_walk<C::row_blocks, C::col_blocks, A::col_blocks, order, priority, action_pos>(
        [&](auto p) {
        if constexpr(p().kb == 0)
        {
            arch::template mma<p().reuse>::wmma(
                c.block(p().mb, p().nb), a.block(p().mb, p().kb), b.block(p().kb, p().nb), zero);
        }
        else
        {
            arch::template mma<p().reuse>::wmma(c.block(p().mb, p().nb),
                                                a.block(p().mb, p().kb),
                                                b.block(p().kb, p().nb),
                                                c.block(p().mb, p().nb));
        }
    }, std::forward<Action>(action));
}

template <walk_order order        = detail::default_walk_order,
          reuse_priority priority = detail::default_reuse_priority,
          int action_pos          = -1,
          typename D,
          typename A,
          typename B,
          typename C,
          typename AScale,
          typename BScale,
          typename Action = decltype([] {})>
__device__ void
mma_scale(D& d, A& a, B& b, C& c, AScale& ascale, BScale& bscale, Action&& action = {})
{
    detail::mma_assert<D, A, B, C>();

    using arch = A::matrix::arch;

    detail::mma_walk<C::row_blocks, C::col_blocks, A::col_blocks, order, priority, action_pos>(
        [&](auto p) {
        arch::template mma<p().reuse>::wmma_scale(d.block(p().mb, p().nb),
                                                  a.block(p().mb, p().kb),
                                                  b.block(p().kb, p().nb),
                                                  c.block(p().mb, p().nb),
                                                  ascale.block(p().mb, p().kb),
                                                  bscale.block(p().kb, p().nb));
    }, std::forward<Action>(action));
}

} // namespace bunnies
