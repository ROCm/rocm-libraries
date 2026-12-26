#pragma once

// The transform workgroups of Cook-Toom F(1 × 4, Kh × 3) on CDNA 5: the input transform, raw NHWC
// input to the input components of one C(128) chunk in the cluster workspace.
// Layouts: docs/algorithms/details/fast/cook-toom-1d-cdna5-layout.md, "Workspace" and
// "LDS of a transform workgroup". Schedule:
// docs/algorithms/details/fast/cook-toom-1d-cdna5-schedule.md, "Transform workgroups".

#include "arch/cdna5/fast/cook_toom_f43/multiply.hpp"

namespace hipconv::cdna5::cook_toom_f43
{

// One row of x in LDS: pixel × C(128), each pixel padded by 16 bytes.
//
// The padding limits the transform's reads to 4-way LDS bank conflicts. With column tiles of
// `outs` output columns (4, or 3 for F(3, 4)), segment k of a column-tile block, a run of `count`
// consecutive column tiles in one image row, covers outs × count + 6 − outs pixels, so a
// column-tile block in nseg segments takes 16 outs + (6 − outs) nseg pixels, at most 96.
inline constexpr int raw_pixels = 96;
inline constexpr int raw_pitch  = chunk_c + 8;
inline constexpr int raw_buf    = raw_pixels * raw_pitch;
// Each transform workgroup loads at most ⌈(P(16) + max_kh − 1) / 4⌉ of the band's input rows.
inline constexpr int transform_rows = (band_p + max_kh - 1 + 3) / 4;
inline constexpr int transform_lds  = transform_rows * raw_buf * 2;
// The cluster kernel double-buffers a chunk's rows when two sets fit.
inline constexpr int transform_lds_double = int(arch::lds_bytes);

// One transform workgroup's rows of one chunk.
struct TransformChunk
{
    const fp16_t* x;
    // The chunk buffer the components go to.
    fp16_t* chunk;
    int n_img;
    int h_img;
    int w_img;
    int c;
    // Left padding at the chunk's input columns: the layer's pad_w − 3m for filter piece m, or
    // pad_w − fast::f43_nested_input_offset(m) for product m of the nested scheme
    // (fast/cook_toom_f43_nested.h).
    int pad_w;
    // Column tiles per image row, ⌈Q/outs⌉ for output width Q.
    int q_tiles;
    // Image row of the band's first input row, and the column-tile block.
    int row0;
    int vb;
    // First channel of the chunk, and its C(32) blocks.
    int c0;
    int c32s;
    // Band input rows [r_begin, r_end) of this transform workgroup, and the band's input rows,
    // P(16) + Kh − 1.
    int r_begin;
    int r_end;
    int brows;
    // The number of output columns of a column tile.
    int outs = fast::f43_outputs;
};

// Rows that the input transform of products 0 and 2 of the nested scheme (Diff) subtracts.
//
// Kept out of TransformChunk, because a larger TransformChunk changes the register allocation of
// the cluster kernel.
struct DiffRows
{
    // LDS element offset of the subtrahend rows from the minuend rows. They hold the input columns
    // one to the right, loaded with pad_w − 1.
    int sub = 0;
    // Number of components written: 5 omits the ∞ component, which product 2 does not use at odd
    // Kw because its weights are zero.
    int comps = f43_components;
};

// m − s in fp32 in one v_fma_mix_f32, for the low (H = 0) or high (H = 1) fp16 halves of m and s.
//
// The result equals float(m) − float(s): the conversion is exact and the fma rounds once. For that
// expression clang emits two v_cvt_f32_f16 per element and one v_pk_add_f32 per pair.
template <int H>
__device__ inline float f16_pair_diff(unsigned m, unsigned s)
{
    float r;
    if constexpr(H == 0)
        asm("v_fma_mix_f32 %0, -%2, 1.0, %1 op_sel_hi:[1,1,1]" : "=v"(r) : "v"(m), "v"(s));
    else
        asm("v_fma_mix_f32 %0, -%2, 1.0, %1 op_sel:[1,0,1] op_sel_hi:[1,1,1]"
            : "=v"(r)
            : "v"(m), "v"(s));
    return r;
}


// The column-tile block of a chunk; the tile with index f in N × ⌈Q/outs⌉ is tile f − f0 of the
// block.
// Segment k of the block is the run of the block's tiles in image n_first + k.
struct ChunkGeom
{
    int64_t nt, f0, f_last;
    int n_first, nseg, pixels, row_buf, rows;

    __device__ explicit ChunkGeom(const TransformChunk& pc)
        : nt(int64_t{pc.n_img} * pc.q_tiles)
        , f0(int64_t{pc.vb} * 16)
        , f_last(min(f0 + 15, nt - 1))
        , n_first(int(f0 / pc.q_tiles))
        , nseg(int(f_last / pc.q_tiles) - n_first + 1)
        , pixels(16 * pc.outs + (6 - pc.outs) * nseg)
        , row_buf(pixels * raw_pitch)
        , rows(pc.r_end - pc.r_begin)
    {
    }
};

__device__ __forceinline__ bool row_active(const TransformChunk& pc, int lr)
{
    const int h = pc.row0 + pc.r_begin + lr;
    return h >= 0 && h < pc.h_img;
}

// Issues the TDM loads of the transform workgroup's rows of one chunk into LDS at element offset
// `base`; wave w of a group of `waves` loads rows w, w + waves, ... The caller waits for them
// (s_wait_tensorcnt in the loading waves, then a barrier).
//
// Step is the input column stride, 2 in the nested scheme: element l of an image row's input
// sequence is column Step × l − pad_w and occupies one LDS pixel. Segment k, tiles t_start to
// t_start + count - 1 of the block, needs elements outs × q to outs × (q + count - 1) + 5 of its
// image row's sequence, where q is its first tile. One 2D load places them at LDS pixels from
// outs × t_start + (6 − outs) × k. Pixels left of the image are zeroed in LDS and those right of it
// zero-filled by the load.
template <int Step = 1>
__device__ inline void
load_chunk_rows(const TransformChunk& pc, const ChunkGeom& g, int base, int wave, int waves)
{
    extern __shared__ __align__(16) unsigned char smem[];
    fp16_t* lds    = reinterpret_cast<fp16_t*>(smem);
    const int lane = bunnies::lane_id();
    if(wave >= g.rows)
        return;
    bunnies::TdmDesc tdm;
    tdm.init(2, min(chunk_c, pc.c - pc.c0), chunk_c, pc.c * Step);
    arch::configure_padding<2, chunk_c, raw_pitch>(tdm.d1);
    for(int r = wave; r < g.rows; r += waves)
    {
        if(!row_active(pc, r))
            continue;
        const int h   = pc.row0 + pc.r_begin + r;
        const int row = base + r * g.row_buf;
        for(int k = 0; k < g.nseg; ++k)
        {
            const int n       = g.n_first + k;
            const int64_t fs  = max(g.f0, int64_t{n} * pc.q_tiles);
            const int q_start = int(fs - int64_t{n} * pc.q_tiles);
            const int t_start = int(fs - g.f0);
            const int count   = int(min(g.f_last + 1, int64_t{n + 1} * pc.q_tiles) - fs);
            int xs            = Step * pc.outs * q_start - pc.pad_w;
            int px            = pc.outs * t_start + (6 - pc.outs) * k;
            int npx           = pc.outs * count + 6 - pc.outs;
            if(xs < 0)
            {
                // At most Kw − 1 pixels, each 16 vectors of 16 bytes.
                const int z = (Step - 1 - xs) / Step;
                for(int e = lane; e < z * chunk_c / 8; e += arch::wave_size)
                    reinterpret_cast<bunnies::fp16x8*>(
                        lds + row + (px + e / (chunk_c / 8)) * raw_pitch)[e % (chunk_c / 8)] =
                        bunnies::fp16x8{};
                px += z;
                npx -= z;
                xs = Step == 1 ? 0 : xs + z * Step;
            }
            // No pixels to load: a one-tile segment at q_start 0 lies in the padding at pad_w 6.
            if(npx <= 0)
                continue;
            tdm.set_dim1(max(0, (pc.w_img - xs + Step - 1) / Step), npx);
            const auto* src = pc.x + ((int64_t{n} * pc.h_img + h) * pc.w_img + xs) * pc.c + pc.c0;
            tdm.load(reinterpret_cast<uintptr_t>(src), unsigned((row + px * raw_pitch) * 2));
        }
    }
}

template <int Step = 1>
__device__ inline void
load_chunk_rows(const TransformChunk& pc, int base, int wave = -1, int waves = num_waves)
{
    load_chunk_rows<Step>(pc, ChunkGeom(pc), base, wave < 0 ? bunnies::wave_id() : wave, waves);
}

// The column tile of a lane in pass p of the input transform.
//
// A half-wave's 4 tiles are adjacent for tiles of 4 output columns (1,088 bytes apart) and every
// fourth tile for tiles of 3 (3,264 bytes apart), which places their 64-byte runs in distinct LDS
// banks; see "Lanes" in docs/algorithms/details/fast/cook-toom-1d-cdna5-input-transform.md.
__device__ __forceinline__ int lane_tile(int lane, int p, int outs)
{
    if(outs == fast::f43_outputs)
        return lane / 4 % 4 + lane / 16 * 4 + p * 8;
    return lane / 4 % 4 * 4 + lane / 16 + p * 2;
}

// Per-lane column tiles of the input transform's two passes.
//
// px0 is the tile's first input pixel in LDS; valid is whether the tile lies within N × ⌈Q/outs⌉. A
// lane takes column tile lane_tile(lane, p, outs) in pass p.
struct TileLanes
{
    int px0[2];
    bool valid[2];
};

__device__ inline TileLanes tile_lanes(const TransformChunk& pc, const ChunkGeom& g)
{
    const int lane = bunnies::lane_id();
    TileLanes tl;
    for(int p = 0; p < 2; ++p)
    {
        const int v     = lane_tile(lane, p, pc.outs);
        const int64_t f = g.f0 + v;
        tl.valid[p]     = f < g.nt;
        tl.px0[p] =
            pc.outs * v + (6 - pc.outs) * (tl.valid[p] ? int(f / pc.q_tiles) - g.n_first : 0);
    }
    return tl;
}

// Transforms the transform workgroup's rows of one chunk, loaded at LDS element offset `base`.
//
// The units are (row, C(32) block); wave w of a group of `waves` takes units w, w + waves, ...
// Rows outside the image are not written. Column tiles past the last of N × ⌈Q/outs⌉ are written
// as zeros; with PastEnd false, all 16 column tiles of the chunk's column-tile block lie within
// N × ⌈Q/outs⌉. With Diff, each input is the fp32 difference of the minuend and subtrahend rows.
template <bool PastEnd, bool Diff>
__device__ void transform_chunk_rows_t(const TransformChunk& pc,
                                       int base,
                                       const ChunkGeom& g,
                                       const TileLanes& tl,
                                       int wave,
                                       int waves,
                                       const DiffRows& dr)
{
    extern __shared__ __align__(16) unsigned char smem[];
    const fp16_t* lds = reinterpret_cast<const fp16_t*>(smem);
    const int lane    = bunnies::lane_id();
    // A lane takes channels 8 kg to 8 kg + 7 of the C(32) block and, in pass p, column tile v (see
    // TileLanes), so that a half-wave reads 4 column tiles × C(32) without bank conflicts.
    const int kg = lane % 4;
    int dst_off[2];
    for(int p = 0; p < 2; ++p)
    {
        const int v = lane_tile(lane, p, pc.outs);
        // f43_tile_offset of row v, channel 8 kg.
        dst_off[p] = kg / 2 * (f43_tile / 2) + (v + kg % 2 * 16) * 8;
    }

#pragma nounroll
    for(int u = wave; u < g.rows * chunk_steps; u += waves)
    {
        const int lr  = u / chunk_steps;
        const int c32 = u % chunk_steps;
        if(!row_active(pc, lr) || c32 >= pc.c32s)
            continue;
        const fp16_t* raw = lds + base + lr * g.row_buf;
        fp16_t* dst       = pc.chunk + (int64_t{c32} * pc.brows + pc.r_begin + lr) * f43_tile;
        const int cc      = c32 * 32 + kg * 8;
        for(int p = 0; p < 2; ++p)
        {
            bunnies::fp16x8 d[6];
            for(int s = 0; s < 6; ++s)
                d[s] = *reinterpret_cast<const bunnies::fp16x8*>(raw + (tl.px0[p] + s) * raw_pitch +
                                                                 cc);
            bunnies::fp16x8 b[6];
            if constexpr(Diff)
                for(int s = 0; s < 6; ++s)
                    b[s] = *reinterpret_cast<const bunnies::fp16x8*>(
                        raw + dr.sub + (tl.px0[p] + s) * raw_pitch + cc);
            bunnies::fp16x8 out[6];
            for(int e = 0; e < 8; ++e)
            {
                float in[6], comp[6];
                for(int s = 0; s < 6; ++s)
                {
                    if constexpr(Diff)
                    {
                        const unsigned dm = __builtin_bit_cast(bunnies::uint32x4, d[s])[e / 2];
                        const unsigned bm = __builtin_bit_cast(bunnies::uint32x4, b[s])[e / 2];
                        in[s] = e % 2 == 0 ? f16_pair_diff<0>(dm, bm) : f16_pair_diff<1>(dm, bm);
                    }
                    else
                        in[s] = float(d[s][e]);
                }
                fast::f43_input_transform(in, comp);
                for(int i = 0; i < f43_components; ++i)
                {
                    // Round to fp32, then fp16, as the host does.
                    //
                    // LLVM selects the fp16 conversion of an fma as one v_fma_mix*_f16, which
                    // rounds once, with or without contract flags (llvm/llvm-project#236759).
                    if constexpr(Diff)
                        out[i][e] = fp16_t(bunnies::pin_vgpr(comp[i]));
                    else
                        out[i][e] = fp16_t(comp[i]);
                }
            }
            if constexpr(PastEnd)
            {
                if(!tl.valid[p])
                    for(int i = 0; i < f43_components; ++i)
                        out[i] = bunnies::fp16x8{};
            }
            const int comps = Diff ? dr.comps : f43_components;
            for(int i = 0; i < comps; ++i)
                *reinterpret_cast<bunnies::fp16x8*>(
                    dst + int64_t{i} * chunk_steps * pc.brows * f43_tile + dst_off[p]) = out[i];
        }
    }
}

// Only the last column-tile block of a band can extend past N × ⌈Q/outs⌉; the other blocks use the
// instantiation without the zero fill.
template <bool Diff = false>
__device__ inline void transform_chunk_rows(const TransformChunk& pc,
                                            const ChunkGeom& g,
                                            const TileLanes& tl,
                                            int base,
                                            int wave,
                                            int waves,
                                            const DiffRows& dr = {})
{
    if(g.f0 + 16 <= g.nt)
        transform_chunk_rows_t<false, Diff>(pc, base, g, tl, wave, waves, dr);
    else
        transform_chunk_rows_t<true, Diff>(pc, base, g, tl, wave, waves, dr);
}

template <bool Diff = false>
__device__ inline void transform_chunk_rows(const TransformChunk& pc,
                                            int base,
                                            int wave           = -1,
                                            int waves          = num_waves,
                                            const DiffRows& dr = {})
{
    const ChunkGeom g(pc);
    transform_chunk_rows<Diff>(
        pc, g, tile_lanes(pc, g), base, wave < 0 ? bunnies::wave_id() : wave, waves, dr);
}

// Writes the input components of the transform workgroup's rows of one chunk: load_chunk_rows (with
// Diff, also for the subtrahend rows), then transform_chunk_rows.
template <int Step = 1, bool Diff = false>
__device__ inline void transform_chunk(const TransformChunk& pc, const DiffRows& dr = {})
{
    load_chunk_rows<Step>(pc, 0);
    if constexpr(Diff)
    {
        TransformChunk sub = pc;
        sub.pad_w -= 1;
        load_chunk_rows<Step>(sub, dr.sub);
    }
    __builtin_amdgcn_s_wait_tensorcnt(0);
    llvm_amdgcn_s_wait_dscnt(0);
    __syncthreads();
    transform_chunk_rows<Diff>(pc, 0, -1, num_waves, dr);
    __syncthreads();
}

} // namespace hipconv::cdna5::cook_toom_f43
