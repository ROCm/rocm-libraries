#pragma once

// The output transform of Cook-Toom F(1 × 4, Kh × 3) and F(1 × 3, Kh × 4) on CDNA 5, run by the
// transform workgroups: converts the fp32 products of a cluster tile to fp16 y.
// Layouts: docs/algorithms/details/fast/cook-toom-1d-cdna5-layout.md, "Workspace" and
// "LDS of a transform workgroup". Schedule:
// docs/algorithms/details/fast/cook-toom-1d-cdna5-schedule.md, "Transform workgroups".

#include "arch/cdna5/fast/cook_toom_f43/multiply.hpp"

namespace hipconv::cdna5::cook_toom_f43
{

using mat_out = arch::matrix<bunnies::fpfmt::e5m10, 16, 16, bunnies::use::Acc>;

// A unit is one output row × K(64), 4 K(16) blocks, so that each pixel's store is 128 contiguous
// bytes of y.
inline constexpr int out_k16 = 4;
// Units of a cluster tile: P(16) output rows × 8 K(64) blocks.
inline constexpr int output_units = band_p * 512 / (16 * out_k16);
// Each wave stages a unit, at most 64 pixels × K(64) of fp16 y, in its own LDS buffer.
inline constexpr int out_stage  = 64 * 16 * out_k16;
inline constexpr int output_lds = num_waves * out_stage * 2;
// Each wave loads a unit's products by TDM as 2 halves of Comp(6) × K(32), each into its own LDS
// buffer, so that the next unit's halves load while the wave transforms this one. While the
// multiply workgroups issue TDM loads, per-lane global loads of the products are slower.
inline constexpr int out_half_k16        = out_k16 / 2;
inline constexpr int out_products        = f43_components * out_half_k16 * 256;
inline constexpr int output_products_lds = num_waves * 2 * out_products * 4;

struct OutputTile
{
    const float* products;
    fp16_t* y;
    int n_img;
    int p_out;
    int q_out;
    int k;
    // Column tiles per image row, ⌈Q/Out⌉ for output width Q.
    int q_tiles;
    // First output row of the band; indices of the column-tile block and the K(512) block.
    int p0;
    int vb;
    int kb;
    // Units [u_begin, u_end) of this transform workgroup.
    int u_begin;
    int u_end;
    // LDS byte offsets of the waves' stages and of their products buffers.
    int stage_base    = 0;
    int products_base = 0;
    // Of wave w's units u_begin + w + waves × i, those with i in [i_begin, i_end).
    int i_begin = 0;
    int i_end   = output_units;
    // This wave is wave `wave` of the `waves` waves that run the transform; −1 means its index in
    // the workgroup.
    int wave  = -1;
    int waves = num_waves;
};

// One polyphase component of y in the nested scheme (fast/cook_toom_f43_nested.h).
//
// Kept out of OutputTile, because a larger OutputTile could change the register allocation of the
// cluster kernel.
struct NestedOut
{
    // With transform_output's Sum, the second product buffer, added to OutputTile::products in
    // fp32 before Aᵀ.
    const float* products2 = nullptr;
    // Column l of the component is output column 2 l + parity, for l < cols.
    int parity = 0;
    int cols   = 0;
};

// Maps the matrix coordinate (k_mat, vv_mat) of a lane's element to the channel k and column tile
// vv the lane holds in the output transform; x = 1 swaps K(16) block b for block b ^ 1.
//
// With this mapping the y-stage stores take 4-way bank conflicts in place of 16-way; see "LDS of a
// transform workgroup" in docs/algorithms/details/fast/cook-toom-1d-cdna5-layout.md.
struct OutLane
{
    int k, vv, x;
    __device__ constexpr OutLane(int k_mat, int vv_mat)
        : k((vv_mat & 1) * 8 + k_mat % 8)
        , vv((vv_mat >> 1) + k_mat / 8 * 8)
        , x((vv_mat >> 1) & 1)
    {
    }
};

// Applies Aᵀ to the products of the transform workgroup's units and stores y.
//
// Wave w of the group takes units u_begin + w + waves × i for i in [i_begin, i_end). For each half
// of a unit it loads Comp(6) × K(32) of the products into that half's LDS buffer with one TDM load.
// The next unit's halves load while the wave transforms the current unit. The call's first unit
// loads its second half once its first half is in registers. Two loads at once slowed the
// transform workgroup's input waves, which limit the cluster's rate at C(1024) and above.
//
// For each component and K(16) block, a lane holds 8 channels of one column tile, as given by
// OutLane. The wave stages the column tile's Out output columns (4 for F(4, 3), 3 for F(3, 4)) in
// LDS and stores each segment's valid columns with one TDM store. Rows past P, channels past K and
// tiles past the last of N × ⌈Q/Out⌉ are not stored.
//
// With drain false, the last unit's TDM stores may still be in flight on return; the caller waits
// for them before the wave ends.
//
// With Nested, column tiles count the columns of polyphase component no.parity, and the wave
// stores them to every second output column. With Sum, once a half of a unit from ot.products is in
// registers, the wave loads the same half from no.products2 into that LDS buffer. It adds the two
// halves in fp32.
template <int Out = fast::f43_outputs, bool Nested = false, bool Sum = false>
__device__ inline void
transform_output(const OutputTile& ot, bool drain = true, const NestedOut& no = {})
{
    static_assert(Nested || !Sum);
    static_assert(Out == fast::f43_outputs || Out == fast::f34_outputs);
    extern __shared__ __align__(16) unsigned char smem[];
    constexpr int units_per_row = 512 / (16 * out_k16);
    const int wave              = ot.wave < 0 ? bunnies::wave_id() : ot.wave;
    const int waves             = ot.waves;
    fp16_t* stage = reinterpret_cast<fp16_t*>(smem + ot.stage_base) + wave * out_stage;
    float* pbuf   = reinterpret_cast<float*>(smem + ot.products_base) + wave * 2 * out_products;
    const unsigned pbuf_lds = unsigned(ot.products_base + wave * 2 * out_products * 4);

    const int64_t nt     = int64_t{ot.n_img} * ot.q_tiles;
    const int64_t f0     = int64_t{ot.vb} * 16;
    const int64_t f_last = min(f0 + 15, nt - 1);
    const int n_first    = int(f0 / ot.q_tiles);
    const int nseg       = int(f_last / ot.q_tiles) - n_first + 1;

    bunnies::TdmDesc tdm;
    tdm.init(2, 16 * out_k16, 16 * out_k16, int64_t{Nested ? 2 : 1} * ot.k);
    // Half h of a unit: per component, out_half_k16 contiguous K(16) blocks of 256 floats;
    // consecutive components are band_p × 16 blocks apart.
    bunnies::TdmDesc ptdm;
    ptdm.init(4, out_half_k16 * 256, out_half_k16 * 256, int64_t{band_p} * 16 * 256);
    ptdm.set_dim1(f43_components, f43_components);

    const int u_stop = min(ot.u_end, ot.u_begin + wave + waves * ot.i_end);
    auto valid       = [&](int u) {
        return ot.p0 + u / units_per_row < ot.p_out &&
               ot.kb * 512 + u % units_per_row * 16 * out_k16 < ot.k;
    };
    auto next_valid = [&](int u) {
        while(u < u_stop && !valid(u))
            u += waves;
        return u;
    };
    auto load_half_from = [&](const float* products, int u, int h) {
        const int row = u / units_per_row;
        const int k16 = u % units_per_row * out_k16 + h * out_half_k16;
        const float* src =
            products + ((int64_t{k16 / 16} * f43_components * band_p + row) * 16 + k16 % 16) * 256;
        ptdm.load<arch::make_cache_flags<arch::scope::WGP, arch::th::LU>()>(
            reinterpret_cast<uintptr_t>(src), pbuf_lds + h * out_products * 4);
    };
    auto load_half = [&](int u, int h) { load_half_from(ot.products, u, h); };

    // TDM transfers complete in order. Unit u's iteration issues the loads of the next unit's
    // halves, then the stores of u.
    int u = next_valid(ot.u_begin + wave + waves * ot.i_begin);
    if(u < u_stop)
        load_half(u, 0);
    bool first = true;
    // Count of the previous unit's TDM stores, issued after the loads of this unit.
    int stores = 0;
#pragma nounroll
    while(u < u_stop)
    {
        const int row  = u / units_per_row;
        const int kblk = u % units_per_row;
        const int p    = ot.p0 + row;
        const int k0   = ot.kb * 512 + kblk * 16 * out_k16;
        const int un   = next_valid(u + waves);
        const bool ln  = un < u_stop;

        // Block (b, i): K(16) block b of the half, component i.
        bunnies::reg_tile<mat_acc, out_half_k16, f43_components> m[2];
        auto read_half = [&](auto& dst, int h) {
            bunnies::load_tile<arch::ds_load_b128>(
                dst, pbuf + h * out_products, [](int b, int i, int k, int vv) {
                const OutLane l(k, vv);
                return (i * out_half_k16 + (b ^ l.x)) * 256 + l.k % 8 / 4 * 128 +
                       (l.vv + l.k / 8 * 16) * 4 + l.k % 4;
            });
        };
        // Loads q = 0, 1 are the halves from ot.products, q = 2, 3 those from no.products2; load q
        // goes to LDS buffer q mod 2.
        if constexpr(Sum)
            for(int q = 0; q < 4; ++q)
            {
                const int h = q % 2;
                // TDM transfers issued after load q: load 1 and the previous unit's stores (q = 0);
                // the previous unit's stores and load 2 (q = 1); load 3 (q = 2); the next unit's
                // load 0 (q = 3).
                const int after = q == 0   ? (first ? 0 : 1 + stores)
                                  : q == 1 ? stores + 1
                                  : q == 2 ? 1
                                           : int(ln);
                arch::s_wait_tensorcnt_at_most<3>(after);
                __builtin_amdgcn_wave_barrier();
                if(q < 2)
                    read_half(m[h], h);
                else
                {
                    bunnies::reg_tile<mat_acc, out_half_k16, f43_components> m2;
                    read_half(m2, h);
                    llvm_amdgcn_s_wait_dscnt(0);
                    for(int b = 0; b < out_half_k16; ++b)
                        for(int i = 0; i < f43_components; ++i)
                            m[h].block(b, i).data += m2.block(b, i).data;
                }
                llvm_amdgcn_s_wait_dscnt(0);
                if(q == 0 && first)
                    load_half(u, 1);
                if(q < 2)
                    load_half_from(no.products2, u, h);
                else if(ln)
                    load_half(un, h);
            }
        else
            for(int h = 0; h < 2; ++h)
            {
                // Issued after this half's load: for h = 0, the second half's load (not on the
                // first unit); the previous unit's stores; for h = 1, the next unit's first half,
                // if any.
                arch::s_wait_tensorcnt_at_most<3>(h == 0 ? (first ? 0 : 1 + stores)
                                                         : stores + int(ln));
                // s_wait_tensorcnt is no compiler memory barrier for LDS.
                __builtin_amdgcn_wave_barrier();
                bunnies::load_tile<arch::ds_load_b128>(
                    m[h], pbuf + h * out_products, [](int b, int i, int k, int vv) {
                    const OutLane l(k, vv);
                    return (i * out_half_k16 + (b ^ l.x)) * 256 + l.k % 8 / 4 * 128 +
                           (l.vv + l.k / 8 * 16) * 4 + l.k % 4;
                });
                llvm_amdgcn_s_wait_dscnt(0);
                if(h == 0 && first)
                    load_half(u, 1);
                if(ln)
                    load_half(un, h);
            }
        bunnies::reg_tile<mat_acc, out_k16, Out> yf;
        for(int b = 0; b < out_k16; ++b)
            for(int e = 0; e < 8; ++e)
            {
                float mi[6], yj[Out];
                for(int i = 0; i < f43_components; ++i)
                    mi[i] = m[b / out_half_k16].block(b % out_half_k16, i).data[e];
                if constexpr(Out == fast::f43_outputs)
                    fast::f43_output_transform(mi, yj);
                else
                    fast::f34_output_transform(mi, yj);
                for(int j = 0; j < Out; ++j)
                    yf.block(b, j).data[e] = yj[j];
            }
        bunnies::reg_tile<mat_out, out_k16, Out> y;
        bunnies::tile_cast(y, yf);
        // The stage was last read by the previous unit's stores, followed only by the next unit's
        // loads.
        arch::s_wait_tensorcnt_at_most<3>(2 * int(ln));
        __builtin_amdgcn_wave_barrier();
        bunnies::store_tile<arch::ds_store_b128>(y, stage, [](int b, int j, int k, int vv) {
            const OutLane l(k, vv);
            return (Out * l.vv + j) * (16 * out_k16) + (b ^ l.x) * 16 + l.k;
        });

        // Store y with th::NT when K mod 64 = 0, else with the default, th::RT.
        //
        // An RT store of K(64), 128 B, half of a 256 B line, makes GL2 read the line back; an NT
        // store does not. Where K mod 64 is not 0, a pixel's K(64) stores are not aligned to half
        // lines. There NT measured no faster.
        tdm.d1.set_tensor_dim0(min(16 * out_k16, ot.k - k0));
        for(int k = 0; k < nseg; ++k)
        {
            const int n       = n_first + k;
            const int64_t fs  = max(f0, int64_t{n} * ot.q_tiles);
            const int q_start = int(fs - int64_t{n} * ot.q_tiles);
            const int t_start = int(fs - f0);
            const int count   = int(min(f_last + 1, int64_t{n + 1} * ot.q_tiles) - fs);
            fp16_t* dst;
            if constexpr(Nested)
            {
                // The odd component's last column tile may hold no column; a TDM store with a
                // tensor dim1 of 0 writes nothing.
                tdm.set_dim1(no.cols - Out * q_start, Out * count);
                dst = ot.y +
                      ((int64_t{n} * ot.p_out + p) * ot.q_out + 2 * Out * q_start + no.parity) *
                          ot.k +
                      k0;
            }
            else
            {
                tdm.set_dim1(ot.q_out - Out * q_start, Out * count);
                dst = ot.y + ((int64_t{n} * ot.p_out + p) * ot.q_out + Out * q_start) * ot.k + k0;
            }
            const unsigned src = unsigned(
                reinterpret_cast<unsigned char*>(stage + Out * t_start * 16 * out_k16) - smem);
            if(ot.k % 64 == 0)
                tdm.store<arch::make_cache_flags<arch::scope::WGP, arch::th::NT>()>(
                    reinterpret_cast<uintptr_t>(dst), src);
            else
                tdm.store(reinterpret_cast<uintptr_t>(dst), src);
        }
        stores = nseg;
        first  = false;
        u      = un;
    }
    if(drain)
        __builtin_amdgcn_s_wait_tensorcnt(0);
}

} // namespace hipconv::cdna5::cook_toom_f43
